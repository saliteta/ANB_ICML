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


@dataclass
class OptimConfig:
    """The optimisation schedule and every learning rate."""

    steps: int = 30_000        # rendered views; with accum_views=8 that is 3750 optimizer steps
    # Views gradient-accumulated per optimizer step -- the effective batch. Raising it is what
    # lets the shared shader and env map reconcile conflicting views instead of chasing one.
    accum_views: int = 8
    ssim_lambda: float = 0.2   # loss = lerp(L1, 1 - SSIM, ssim_lambda)
    ssaa: int = 1              # supersampling for the TRAINING forward pass

    lr_diffuse: float = 1e-2   # per-disk diffuse logits, and refl_logit (the material gate)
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
class Config:
    paths: PathsConfig = _field(default_factory=PathsConfig)
    capacity: CapacityConfig = _field(default_factory=CapacityConfig)
    env: EnvConfig = _field(default_factory=EnvConfig)
    optim: OptimConfig = _field(default_factory=OptimConfig)
    eval: EvalConfig = _field(default_factory=EvalConfig)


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
    if for_training and not cfg.paths.partgraph:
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
