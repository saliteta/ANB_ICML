"""TUNABLE configuration -- the numbers you are allowed to change.

This module is one half of a deliberate two-layer split:

  * `kanshader.constants` holds the STRUCTURAL definition of the method: every on/off branch,
    the tessellation and weld/normal policy, and the network architecture. Those are frozen in
    code because changing one of them makes the run a different method, not a different
    hyperparameter setting, and would invalidate the reported numbers.
  * THIS module holds everything that is legitimately a number: per-scene paths, capacity,
    environment-map sizing and budget, learning rates, the schedule, and eval knobs. All of it
    comes from ONE YAML file.

Resolution order (each layer overrides the previous):

    dataclass defaults below  <-  the YAML at `--config <path>`  <-  dotlist overrides

The dataclass defaults are the values the reported results used, and `configs/default.yaml` is
a commented mirror of them, so a partial user YAML stacks cleanly on top rather than having to
restate everything. `check_defaults_match_yaml()` guards that mirror against drift.

`train` writes the fully resolved config to `<out_dir>/config.yaml`; that dump, not
`configs/default.yaml`, is the ground truth for a completed run, and `eval` reads it back.

Nothing here imports torch -- config must be inspectable without touching CUDA, because
`paths.gpu` has to be applied to CUDA_VISIBLE_DEVICES *before* torch initializes.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field as _field
from pathlib import Path
from typing import Any, Sequence

from omegaconf import OmegaConf

# configs/default.yaml sits next to the package, not inside it.
DEFAULT_CONFIG_PATH = str(Path(__file__).resolve().parent.parent / "configs" / "default.yaml")


@dataclass
class PathsConfig:
    """Per-scene inputs and the run directory. Everything here is a path or a per-scene fact."""

    mesh: str = ""            # .ply: positions + optional uv / vertex normals / vertex colours
    albedo: str = ""          # 8-bit albedo texture; empty -> per-disk diffuse from vertex colours
    scene_dir: str = ""       # transforms_{train,test}.json + images
    partgraph: str = ""       # CoACD part-graph pkl; REQUIRED (the adaptive allocator needs it)
    out_dir: str = "output"   # config.yaml, trained_field{,_best}.pt, adaptive_env.npy, renders/
    gpu: int = 0              # applied as CUDA_VISIBLE_DEVICES before torch touches CUDA
    # Composite renders AND GT over white instead of black. Per-scene and unforgiving: on a
    # scene whose GT is RGB-on-white with no alpha (of the reported scenes, only Ref-NeRF
    # `ball`) getting this wrong costs ~40 dB, because the background dominates the frame.
    white_bg: bool = False


@dataclass
class CapacityConfig:
    """How much appearance field there is. Budget knobs, not structural choices."""

    # Disk spacing = sqrt(total_area / n_disks), so this sets the spatial bandwidth of the
    # diffuse field -- and, through MAX_FACE_SIGMA, the tessellation density as well.
    n_disks: int = 1_000_000
    # Candidate disks gathered per fragment for the partition-of-unity blend. 16 is enough for a
    # smooth blend at this density and much cheaper than more: the per-disk backward scatter
    # dominates step time.
    kmax: int = 16


@dataclass
class EnvConfig:
    """Environment-map sizing and the adaptive allocation budget."""

    res: int = 64          # latitude H; longitude W = 2H, so 64x128
    channels: int = 16     # latent channels per map, decoded by env_mlp (not raw RGB)
    max_maps: int = 5      # total budget; all maps are preallocated at step 0
    interval: int = 5000   # steps between allocations; one map carved per milestone
    # Soft region-border crossover width as a fraction of the mesh bbox diagonal. Hard per-face
    # routing leaves a visible seam at region borders; this replaces it with a blend of width
    # ~tau (see constants.ENV_SOFT_WEIGHT_FORMULA).
    soft_tau: float = 0.03
    # Split-sum style multi-resolution lookup. 1 = the original single-resolution lookup
    # (bitwise identical: no extra parameters, same RNG stream). L > 1 builds an L-level pyramid
    # of every env map with 2x2 averaging kernels (level l is res/2^l x 2res/2^l), samples all
    # levels at the reflection direction, and blends them with per-fragment softmax weights
    # predicted from the stage-2 KAN latent (the same normal-conditioned latent as roughness).
    mip_levels: int = 1
    mip_filter: str = "box"   # "box": fixed 2x2 average | "learned": per-level depthwise 2x2
                              # stride-2 conv, initialized to the box average
    mip_bias0: float = 0.0    # initial logit bonus of the finest level (0 = uniform start)
    # Known environment: a [channels,res,2*res] .npy of log1p(radiance) in the lookup convention
    # (experiments/align_envmap.py). Map 0 is fixed to it; carved part maps start from it and
    # fine-tune a residual. Needs channels=3 for an RGB map.
    init_map: str = ""
    # Relightable shading (needs init_map): the KAN no longer sees the reflection direction
    # (env lookup only) and the diffuse colour is an albedo lit by the map's SH irradiance.
    relight: bool = False
    # "kan": the original (KAN + IDE + env_mlp predict the specular colour) | "mip_sum": the KAN
    # predicts only per-level weights; specular = sum_l w_l * Env_l(omega_r) (needs init_map)
    spec_mode: str = "kan"
    # mip_sum only: camera response ("learned": clip(e * lin^gamma) with 2 learned scalars |
    # "srgb": Blender 'Standard' view transform), fixed env gain (Blender world Background
    # strength), and the step at which the residual-light branch switches on (-1 = never).
    tone: str = "learned"
    tone_lut: str = ""         # tone=lut: [3,N,N,N] .npy (+ *_levels.npy) tabulated by Blender
    strength: float = 1.0
    residual_start: int = -1
    # spec_mode "sbeta": the stage-2 KAN latent predicts a Spherical Beta lobe around the
    # reflection direction, K(theta) = max(0, cos theta)^(4 e^b) (the Deformable-Beta-Splatting
    # spherical beta); the LEARNABLE latent env table is convolved with it by an n x n grid of taps
    # (azimuthal-equidistant around omega_r, support rho = min(3/sqrt(beta), pi/2), solid-angle
    # weighted, normalized), then decoded by env_mlp + head_rgb exactly like spec_mode "kan".
    sbeta_taps: int = 9
    sbeta_b0: float = 3.2      # initial b: beta = 4 e^3.2 ~ 98, i.e. a ~0.1 rad lobe
    # spec_mode "splitsum": TRUE split-sum, nvdiffrec's light model in place of the KAN
    # (shading/splitsum.py): per-region learned RGB cubemaps (ss_res^2 per face), GGX-prefiltered
    # mips indexed by roughness + the BRDF FG LUT; per-disk (occlusion, roughness, metallic).
    ss_res: int = 512
    # spec_mode "diffuse": appearance-field ablation. NO KAN, NO env map, NO reflection: the
    # rendered colour is the field's diffuse colour alone (disks: PoU blend; uvtex: the mipmapped
    # texture sample). Only the field's diffuse parameters train. paths.partgraph may be empty.


@dataclass
class OptimConfig:
    """The optimisation schedule and every learning rate."""

    steps: int = 30_000        # rendered views; with accum_views=8 that is 3750 optimizer steps
    # Views gradient-accumulated per optimizer step -- the effective batch. Raising it is what
    # lets the shared shader and env map reconcile conflicting views instead of chasing one.
    accum_views: int = 8
    ssim_lambda: float = 0.2   # loss = lerp(L1, 1 - SSIM, ssim_lambda)
    ssaa: int = 1              # supersampling for the TRAINING forward pass
    # Masked supervision: the GT alpha is a MASK (e.g. a reconstructed mesh projected into real
    # photos). L1 / SSIM are averaged over mask pixels only, the env allocator's error probe and
    # the evals read only mask pixels, and eval reports PSNR over mask pixels (best-ckpt metric).
    loss_mask: bool = False
    # Mesh refinement (both 0 = the original frozen mesh). lr_verts > 0 makes the rasterized
    # vertex positions trainable (own Adam group, same LR schedule; saved as "verts" in the
    # checkpoint). normal_align adds w * mean_f (1 - <n_face(verts), normalize(sum_v vn_v)>):
    # each face's geometric normal is pulled toward its centre's interpolated vertex normal
    # (the vertex normals themselves stay fixed).
    lr_verts: float = 0.0
    normal_align: float = 0.0

    lr_diffuse: float = 1e-2   # per-disk diffuse logits, and refl_logit (the material gate)
    # Warm boost of the DIFFUSE group only: lr x boost at step 0, cosine-decaying to x1 at
    # diffuse_boost_steps (then the global schedule as usual). 1 = off.
    diffuse_boost: float = 1.0
    diffuse_boost_steps: int = 0
    diag_every: int = 0        # >0: log per-disk diffuse gradient diagnostics every N steps
    lr_neural: float = 1e-3    # every shader parameter: KAN blocks, heads, env_mlp, env tables
    lr_center: float = 5e-3    # bary_logit -- disk centre sliding within its host triangle
    lr_scale: float = 1e-2     # log_scale -- the two anisotropic tangent radii
    lr_rot: float = 1e-2       # theta -- in-plane rotation about the host face normal

    lr_decay: float = 1e-2     # final LR multiplier: anneal to 1% of base by the last step
    # Fraction of training to HOLD at base LR before cosine-annealing (5k of 30k steps, i.e.
    # through the first adaptive env allocation). Holding first matters because the model is
    # still underfitting early; decaying from step 0 freezes in a half-fit env map.
    lr_decay_start: float = 1.0 / 6.0


@dataclass
class EvalConfig:
    """Evaluation cadence and resolution."""

    eval_every: int = 5000   # in-training eval cadence (a frozen 25-frame strided subset)
    # Supersampling for EVERY evaluation render. Defaults to 1 so in-training best-checkpoint
    # selection stays comparable with the reported runs; reproduce the headline SSAA2 table with
    # `kanshader eval <out_dir> <scene_dir> --ssaa 2`. Raising it here also changes which
    # checkpoint is selected as "best".
    eval_ssaa: int = 1
    eval_save: int = 12      # GT|render comparison PNGs the standalone eval writes (-1 = all)


@dataclass
class ViewerConfig:
    """Live viser viewer during training. Off by default; has no effect on the trained model."""

    enabled: bool = False
    host: str = "0.0.0.0"
    port: int = 8080
    every: int = 20           # render for connected clients at most once per this many steps
    jpeg_quality: int = 90
    keep_alive: bool = False  # after training, keep serving the final model until Ctrl-C


@dataclass
class FieldConfig:
    """Which appearance field carries diffuse colour + the material gate (+ opacity)."""

    kind: str = "disks"       # "disks": 2D Gaussian disks (capacity.*) | "uvtex": UV texture
    tex_res: int = 1000       # uvtex: res x res texels (1000^2 = 1M, the disk count)
    uv_atlas: str = ""        # uvtex: npz from experiments/make_uv_atlas.py
    # uvtex sampling: "linear-mipmap-linear" (nvdiffrec: trilinear, footprint-prefiltered) |
    # "linear" (bilinear, no mips) | "nearest" (closest texel, no filtering at all)
    tex_filter: str = "linear-mipmap-linear"
    # disks: screen-space footprint prefilter (the Gaussian analogue of mipmapping / EWA, as in
    # Mip-Splatting's 2D filter). Each disk's tangent covariance is convolved with the pixel
    # footprint on the surface, sigma = aa_sigma * depth / focal_px (stretched by 1/|n.v| along the
    # tilt direction), mass-preserving. 0 = off (the original point-sampled PoU).
    aa_sigma: float = 0.0
    # disks, diffuse: how the K candidate disks of a fragment combine (draw-order ablation).
    #   "pou"   normalized Gaussian partition of unity (order-free, the method)
    #   "fixed" alpha composite, alpha_k = min(G_k, 0.999) (opacity 1), front-to-back in ONE
    #           view-independent pseudo-random order per disk (ties at equal depth -> fixed rank)
    #   "depth" the same composite sorted per fragment by disk-centre depth along the view ray
    #           (the 3DGS/2DGS centre-depth sort, restricted to the fragment's own candidates)
    # Composites are normalized by their accumulated alpha so leftover transmittance does not
    # show the background through the (opaque) mesh.
    blend: str = "pou"
    # Per-disk view-dependent colour, 3DGS-style: degree-1..sh_degree real-SH coefficients
    # (zero init) added to the disk's diffuse colour, evaluated at the camera->surface ray
    # direction. PoU is linear, so the coefficients are PoU-blended with the colour and the SH
    # is evaluated once per fragment. 0 = off (diffuse only). lr = gsplat's shN lr.
    sh_degree: int = 0
    sh_lr: float = 1.25e-4


@dataclass
class AlphaConfig:
    """Learned per-disk opacity with depth-peeled layers (cut-outs, sub-pixel fringes)."""

    enabled: bool = False
    # "learned": per-disk opacity trained against the GT alpha | "material": FIXED per-face
    # opacity from the source materials (alpha x (1 - transmission)) with a Schlick Fresnel
    # floor, alpha = 1 - (1 - op)(1 - F(n.v)); no alpha loss (glass is opaque in the GT alpha)
    mode: str = "learned"
    face_opacity: str = ""     # material: [F_original] float .npy, in the PLY's face order
    fresnel_f0: float = 0.04
    # material mode only: hybrid glass. The model shades the glass REFLECTION; transmission is
    # ray traced (Snell refraction through every glass interface, BVH) to the first opaque surface,
    # which the model shades seen along the bent ray; escaping rays read a learnable background map.
    refract: bool = False
    ior: float = 1.5
    max_bounces: int = 4
    bg_res: int = 64           # background map: bg_res x 2*bg_res lat-long
    layers: int = 2            # depth-peeled layers composited front to back
    init_logit: float = 4.0    # sigmoid(4) = 0.98: start opaque
    loss_weight: float = 1.0   # L1 on the rendered vs GT alpha (added to the RGB loss)


@dataclass
class AdaptConfig:
    """Adaptive disk density, 3DGS-style: a trainable per-disk PoU weight, pruning of
    low-weight disks and densification by splitting the disks with the largest per-view
    gradient (or train-set error). All off by default -> the original fixed 1M field."""

    weight: bool = False       # trainable per-disk log-amplitude a = exp(log_amp), init 0
    lr_weight: float = 1e-2
    prune: bool = False        # drop disks whose weight (median-normalized) < prune_weight
    prune_weight: float = 0.05
    max_prune_frac: float = 0.1   # per round, of the current N
    # weight: low PoU weight | redundancy: leave-one-out residual < redund_tol (the disk is
    # predictable from its k neighbours: low local entropy) | both
    prune_mode: str = "weight"
    redund_tol: float = 0.01      # in colour / gate units ([0,1]); ~2.5/255
    redund_k: int = 16
    densify: bool = False      # split the top `split_frac` disks by score
    score: str = "grad"        # grad: mean per-view |dL/d centre| | color: mean per-view
                               # |dL/d diffuse| | error: train-set PoU-attributed L1
    split_frac: float = 0.05   # per round, of the current N
    max_disks: int = 0         # 0 = no cap
    start: int = 2000          # first round (rendered views)
    stop_frac: float = 0.5     # last round at this fraction of optim.steps
    every: int = 2000          # rendered views between rounds (multiple of accum_views)


@dataclass
class Config:
    paths: PathsConfig = _field(default_factory=PathsConfig)
    capacity: CapacityConfig = _field(default_factory=CapacityConfig)
    env: EnvConfig = _field(default_factory=EnvConfig)
    optim: OptimConfig = _field(default_factory=OptimConfig)
    eval: EvalConfig = _field(default_factory=EvalConfig)
    viewer: ViewerConfig = _field(default_factory=ViewerConfig)
    adapt: AdaptConfig = _field(default_factory=AdaptConfig)
    alpha: AlphaConfig = _field(default_factory=AlphaConfig)
    field: FieldConfig = _field(default_factory=FieldConfig)


def load_config(path: str | None = None, overrides: Sequence[str] | None = None) -> Config:
    """Resolve dataclass defaults <- YAML at `path` <- dotlist `overrides` into a typed Config.

    OmegaConf merges onto the structured schema, so unknown keys and wrong types are rejected
    here rather than surfacing as an AttributeError thirty minutes into a run. `path` may be
    absent (defaults only) or partial (it stacks on the defaults).
    """
    base = OmegaConf.structured(Config)
    if path:
        if not os.path.exists(path):
            raise SystemExit(f"[config] no such config file: {path}")
        base = OmegaConf.merge(base, OmegaConf.load(path))
    if overrides:
        base = OmegaConf.merge(base, OmegaConf.from_dotlist(list(overrides)))
    return OmegaConf.to_object(base)


def save_config(cfg: Config, path: str) -> None:
    """Dump the fully resolved config beside the checkpoints. This is the run's ground truth."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    OmegaConf.save(OmegaConf.structured(cfg), path)


def validate_config(cfg: Config, *, for_training: bool) -> None:
    """Fail fast on a config that cannot possibly run.

    Path checks happen here, before the mesh is tessellated and the field is built, because
    those take minutes; discovering a typo'd partgraph path afterwards is pure waste.
    """
    missing = [f"paths.{k}" for k in ("mesh", "scene_dir") if not getattr(cfg.paths, k)]
    if for_training and not cfg.paths.partgraph and cfg.env.spec_mode != "diffuse":
        # Not optional: the adaptive allocator is always on, so the EnvironmentMap cannot be
        # constructed without a part graph. Generate one with `kanshader partgraph`.
        missing.append("paths.partgraph")
    if missing:
        raise SystemExit(f"[config] required and unset: {', '.join(missing)}")

    for key in ("mesh", "scene_dir", "partgraph"):
        p = getattr(cfg.paths, key)
        if p and not os.path.exists(p):
            raise SystemExit(f"[config] paths.{key} does not exist: {p}")
    if cfg.paths.albedo and not os.path.exists(cfg.paths.albedo):
        raise SystemExit(f"[config] paths.albedo does not exist: {cfg.paths.albedo}")

    if cfg.capacity.n_disks < 1:
        raise SystemExit("[config] capacity.n_disks must be >= 1")
    if cfg.capacity.kmax < 1:
        raise SystemExit("[config] capacity.kmax must be >= 1")
    if cfg.env.res < 2:
        raise SystemExit("[config] env.res must be >= 2")
    if cfg.env.max_maps < 1:
        raise SystemExit("[config] env.max_maps must be >= 1")
    if cfg.env.interval < 1:
        raise SystemExit("[config] env.interval must be >= 1")
    if not 0.0 < cfg.env.soft_tau:
        raise SystemExit("[config] env.soft_tau must be > 0")
    if for_training and cfg.optim.steps < 1:
        raise SystemExit("[config] optim.steps must be >= 1")
    if cfg.optim.accum_views < 1:
        raise SystemExit("[config] optim.accum_views must be >= 1")
    if not 0.0 <= cfg.optim.ssim_lambda <= 1.0:
        raise SystemExit("[config] optim.ssim_lambda must be in [0,1]")
    if not 0.0 <= cfg.optim.lr_decay_start < 1.0:
        raise SystemExit("[config] optim.lr_decay_start must be in [0,1)")
    if not 0.0 < cfg.optim.lr_decay <= 1.0:
        raise SystemExit("[config] optim.lr_decay must be in (0,1]")
    for name in ("ssaa",):
        if getattr(cfg.optim, name) < 1:
            raise SystemExit(f"[config] optim.{name} must be >= 1")
    if cfg.eval.eval_ssaa < 1:
        raise SystemExit("[config] eval.eval_ssaa must be >= 1")
    if cfg.env.mip_levels < 1 or cfg.env.res >> (cfg.env.mip_levels - 1) < 1:
        raise SystemExit(f"[config] env.mip_levels={cfg.env.mip_levels} must be >= 1 and leave "
                         f"the coarsest level >= 1 row (env.res={cfg.env.res})")
    if cfg.env.mip_filter not in ("box", "learned"):
        raise SystemExit(f"[config] env.mip_filter must be 'box' or 'learned', "
                         f"got {cfg.env.mip_filter!r}")
    if cfg.adapt.score not in ("grad", "color", "error"):
        raise SystemExit(f"[config] adapt.score must be grad|color|error, got {cfg.adapt.score!r}")
    if (cfg.adapt.prune or cfg.adapt.densify) and cfg.adapt.every % cfg.optim.accum_views:
        raise SystemExit("[config] adapt.every must be a multiple of optim.accum_views")
    if cfg.adapt.prune_mode not in ("weight", "redundancy", "both"):
        raise SystemExit(f"[config] adapt.prune_mode must be weight|redundancy|both")
    if cfg.adapt.prune and cfg.adapt.prune_mode != "redundancy" and not cfg.adapt.weight:
        raise SystemExit("[config] adapt.prune on the weight needs adapt.weight")
    if cfg.alpha.mode not in ("learned", "material"):
        raise SystemExit("[config] alpha.mode must be learned|material")
    if cfg.alpha.enabled and cfg.alpha.mode == "material" and not cfg.alpha.face_opacity:
        raise SystemExit("[config] alpha.mode=material needs alpha.face_opacity")
    if cfg.field.kind not in ("disks", "uvtex"):
        raise SystemExit(f"[config] field.kind must be 'disks' or 'uvtex', got {cfg.field.kind!r}")
    if cfg.field.blend not in ("pou", "fixed", "depth"):
        raise SystemExit("[config] field.blend must be pou|fixed|depth")
    if not 0 <= int(cfg.field.sh_degree) <= 3:
        raise SystemExit("[config] field.sh_degree must be 0..3")
    if int(cfg.field.sh_degree) > 0 and cfg.field.blend != "pou":
        raise SystemExit("[config] field.sh_degree > 0 is implemented for field.blend=pou only")
    if cfg.field.tex_filter not in ("linear-mipmap-linear", "linear", "nearest"):
        raise SystemExit("[config] field.tex_filter must be linear-mipmap-linear|linear|nearest")
    if cfg.env.tone not in ("learned", "srgb", "lut"):
        raise SystemExit("[config] env.tone must be learned|srgb|lut")
    if cfg.env.tone == "lut" and not cfg.env.tone_lut:
        raise SystemExit("[config] env.tone=lut needs env.tone_lut")
    if cfg.env.spec_mode not in ("kan", "mip_sum", "sbeta", "splitsum", "diffuse"):
        raise SystemExit("[config] env.spec_mode must be kan|mip_sum|sbeta|splitsum|diffuse")
    if cfg.env.spec_mode == "diffuse" and (cfg.env.max_maps != 1 or cfg.env.init_map
                                           or cfg.env.relight or cfg.env.mip_levels != 1):
        raise SystemExit("[config] env.spec_mode=diffuse (no KAN, no env map) needs "
                         "env.max_maps=1, no init_map / relight, env.mip_levels=1")
    if cfg.env.spec_mode == "splitsum" and (cfg.field.kind != "disks" or cfg.env.init_map
                                            or cfg.env.relight or cfg.env.mip_levels != 1):
        raise SystemExit("[config] env.spec_mode=splitsum needs field.kind=disks, no init_map / "
                         "relight, env.mip_levels=1")
    if cfg.env.spec_mode == "sbeta" and (cfg.env.mip_levels != 1 or cfg.env.init_map):
        raise SystemExit("[config] env.spec_mode=sbeta uses the learnable latent table: needs "
                         "env.mip_levels=1 and no env.init_map")
    if cfg.env.spec_mode == "mip_sum" and not (cfg.env.init_map and cfg.env.mip_levels > 1):
        raise SystemExit("[config] env.spec_mode=mip_sum needs env.init_map and env.mip_levels > 1")
    if cfg.env.relight and not cfg.env.init_map:
        raise SystemExit("[config] env.relight needs env.init_map")
    if cfg.viewer.every < 1:
        raise SystemExit("[config] viewer.every must be >= 1")


def check_defaults_match_yaml(path: str | None = None) -> list[str]:
    """Return the keys where configs/default.yaml disagrees with the dataclass defaults.

    The YAML is a human-readable mirror of the defaults, and a silent drift between the two
    would mean `--config configs/default.yaml` and no `--config` at all quietly train different
    models. Cheap to check, so it is checked.
    """
    yaml_path = path or DEFAULT_CONFIG_PATH
    if not os.path.exists(yaml_path):
        return [f"<missing file: {yaml_path}>"]
    defaults = OmegaConf.structured(Config)
    from_yaml = OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.load(yaml_path))

    def _flat(node: Any, prefix: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in OmegaConf.to_container(node, resolve=True).items():
            if isinstance(v, dict):
                out.update(_flat(getattr(node, k), f"{prefix}{k}."))
            else:
                out[f"{prefix}{k}"] = v
        return out

    a, b = _flat(defaults), _flat(from_yaml)
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
