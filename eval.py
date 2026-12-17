"""Checkpoint (de)serialization, metrics, and the per-disk error probe the env allocator reads.

Three things live here, all shared by training and by the standalone eval entry point:

  * `field_state` / `load_field` -- the checkpoint contract. The first six keys are exactly the
    source's, so existing `trained_field*.pt` stay loadable; `env_regions` and `arch` are
    additions that make a .pt self-sufficient (the source stored the part->map assignment ONLY
    in `adaptive_env.npy`, so a "load ckpt and render" path that forgot it silently kept every
    fragment on env map 0 -- a large, quiet reflective-PSNR loss).
  * `Evaluator` -- PSNR/SSIM/LPIPS over an evenly-strided frame subset, plus the comparison PNGs
    and the per-view CSV.
  * `DiskErrorProbe` -- the single surviving diagnostic: per-disk L1 attribution over the whole
    train set, which is the only input to `EnvironmentMap.grow`.

`torch.compile` note: `field_state` unwraps `_orig_mod` before reading the shader's state_dict,
so a compiled run can never write '_orig_mod.'-prefixed keys.
"""
from __future__ import annotations

import csv
import os
from typing import Any, Callable

import imageio.v2 as imageio
import numpy as np
import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from kanshader.config import Config
from kanshader.constants import (
    ARCH_FINGERPRINT,
    CKPT_KEYS,
    ERROR_PROBE_DW_FLOOR,
    ERROR_PROBE_SSAA,
    FRAMES_DIR,
    LPIPS_NET,
    LPIPS_NORMALIZE,
    METRIC_DATA_RANGE,
    PERVIEW_CSV_NAME,
    REGION_NPY_NAME,
    RENDERS_DIR,
)
from kanshader.data.blender import load_gt, load_mask

_FIELD_KEYS = ("diffuse_logit", "refl_logit", "bary_logit", "theta", "log_scale")


# ---------------------------------------------------------------------------
# checkpoint I/O
# ---------------------------------------------------------------------------
def _raw(module: torch.nn.Module) -> torch.nn.Module:
    """The uncompiled module. torch.compile wraps in an OptimizedModule whose state_dict keys
    gain an '_orig_mod.' prefix; a checkpoint written that way loads NOTHING (silently, because
    load_compat filters unknown keys)."""
    return getattr(module, "_orig_mod", module)


def field_state(field, shader: torch.nn.Module, env, verts=None) -> dict[str, Any]:
    """Trainable state -> a torch.save-able dict of pure tensors (+ the arch fingerprint str),
    so it round-trips under the torch>=2.6 `weights_only=True` default."""
    fs = field.state_dict()                               # cpu tensors, the 5 per-disk params
    if getattr(field, "is_texture", False):               # UV-texture field: texture params
        ck = {"diffuse_logit": fs["diffuse_logit"], "shader": _raw(shader).state_dict(),
              "refl_logit": fs["refl_logit"], "env_regions": env.region_state(),
              "arch": ARCH_FINGERPRINT, "field_kind": "uvtex"}
        if "alpha_logit" in fs:
            ck["alpha_logit"] = fs["alpha_logit"]
        return ck
    missing = [k for k in _FIELD_KEYS if k not in fs]
    if missing:
        raise KeyError(f"field.state_dict() is missing {missing}")
    ck: dict[str, Any] = {
        "diffuse_logit": fs["diffuse_logit"],
        "shader": _raw(shader).state_dict(),
        "refl_logit": fs["refl_logit"],
        "bary_logit": fs["bary_logit"],
        "theta": fs["theta"],
        "log_scale": fs["log_scale"],
        "env_regions": env.region_state(),                # part->map assignment + n_maps
        "arch": ARCH_FINGERPRINT,                         # detects a later edit to constants.py
    }
    assert tuple(ck.keys()) == tuple(CKPT_KEYS), (tuple(ck.keys()), tuple(CKPT_KEYS))
    if getattr(field, "adaptive", False):                 # weight / count changed in training
        ck["layout"] = field.layout_state()
    if getattr(field, "alpha_logit", None) is not None:   # per-disk opacity (cfg.alpha)
        ck["alpha_logit"] = field.alpha_logit.detach().cpu()
    if getattr(field, "sh_rest", None) is not None:       # per-disk SH (field.sh_degree)
        ck["sh_rest"] = field.sh_rest.detach().cpu()
    if verts is not None and verts.requires_grad:         # trained vertex positions (optim.lr_verts)
        ck["verts"] = verts.detach().cpu()
    return ck


def load_field(
    ck: dict,
    field,
    shader: torch.nn.Module,
    env,
    dev: str,
    *,
    strict: bool,
    region_npy: str | None = None,
) -> None:
    """Copy a checkpoint into the live field / shader / env-routing state, in place.

    `strict=True` (eval) requires every field key and a matching architecture; `strict=False`
    (warm start) skips absent keys. `region_npy` is an optional fallback path to the run's
    `adaptive_env.npy` for checkpoints written before `env_regions` existed.
    """
    arch = ck.get("arch")
    if arch is not None and arch != ARCH_FINGERPRINT:
        msg = (f"checkpoint architecture fingerprint {arch} != current {ARCH_FINGERPRINT}; "
               f"constants.py changed since this run was trained")
        if strict:
            raise RuntimeError(msg)
        print(f"[load] WARNING: {msg}", flush=True)

    # ---- explicit disk layout (a `kanshader simplify` checkpoint): rebuild the field first ----
    layout = ck.get("layout")
    if layout is not None:
        la = layout.get("log_amp")
        field.set_layout(layout["disk2face"].cpu().numpy(), layout["bary"].cpu().numpy(),
                         float(layout["s_lo"]), float(layout["s_hi"]),
                         None if la is None else la.cpu().numpy())
        field.to(dev)
        field.attach_params()
        env.face_of_disk = field.face_of_disk
        print(f"[load] explicit layout: {field.N:,} disks", flush=True)

    with torch.no_grad():
        # ---- shader (KAN blocks, heads, env_mlp, env_table) ----
        if "shader" in ck:
            n_loaded, n_expected = _raw(shader).load_compat(ck["shader"])
            if n_loaded == 0:
                raise RuntimeError("shader checkpoint loaded 0 keys -- architecture mismatch")
            # DEVIATION from the spec's exact `n_loaded == n_expected - 1`: the count of dropped
            # legacy keys depends on how load_compat counts `env.head_envw` (1 root vs 4 tensors),
            # so this guards the catastrophic case (a near-empty load) without pinning arithmetic
            # that belongs to another module.
            if n_loaded < n_expected:
                lvl = "WARNING" if n_loaded >= n_expected - 4 else "ERROR"
                msg = f"[load] {lvl}: shader loaded {n_loaded}/{n_expected} keys"
                if lvl == "ERROR" and strict:
                    raise RuntimeError(msg)
                print(msg, flush=True)
        elif strict:
            raise KeyError("checkpoint has no 'shader' entry")
        rs = _raw(shader)
        hw = ck.get("shader", {}).get("head_res.weight")
        if getattr(rs, "res_start", -1) >= 0 and hw is not None and float(hw.abs().sum()) > 0:
            rs.res_on = True                               # trained past env.residual_start
            print("[load] residual light branch ON", flush=True)

        # ---- per-disk opacity ----
        if "alpha_logit" in ck and getattr(field, "alpha_logit", None) is not None:
            field.alpha_logit.copy_(ck["alpha_logit"].to(dev))
        if getattr(field, "sh_rest", None) is not None:
            if "sh_rest" in ck:
                field.sh_rest.copy_(ck["sh_rest"].to(dev))
            elif strict:
                raise KeyError("field.sh_degree > 0 but the checkpoint has no 'sh_rest'")
        # ---- per-disk field params ----
        keys = ("diffuse_logit", "refl_logit") if getattr(field, "is_texture", False) \
            else _FIELD_KEYS
        sd = {k: ck[k].to(dev) for k in keys if k in ck}
        if strict:
            missing = [k for k in keys if k not in sd]
            if missing:
                raise KeyError(f"checkpoint is missing field params {missing}")
        field.load_state_dict(sd, strict=strict)

    # ---- adaptive env-map ROUTING (outside no_grad: rebuilds numpy/scipy soft weights) ----
    restored = False
    if isinstance(ck.get("env_regions"), dict) and ck["env_regions"]:
        env.load_region_state(ck["env_regions"])
        restored = True
    elif region_npy and os.path.exists(region_npy):
        env.load_regions(region_npy)
        print(f"[load] env-map routing from {region_npy}", flush=True)
        restored = True
    if not restored and int(env.max_maps) > 1:
        raise RuntimeError(
            "no env-map region assignment in the checkpoint and no "
            f"{REGION_NPY_NAME} beside it: every fragment would stay on map 0 and the "
            "reflective PSNR would silently collapse. Re-train, or point --ckpt at a run "
            f"directory that still has its {REGION_NPY_NAME}.")


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
class Evaluator:
    """PSNR/SSIM/LPIPS over a strided frame subset. Owns its own metric modules (the training
    loss keeps a separate SSIM instance, as in the source)."""

    def __init__(self, cfg: Config, dev: str, render_fn: Callable[..., torch.Tensor],
                 test_frames: list, train_frames: list) -> None:
        self.cfg = cfg
        self.dev = dev
        self.render_fn = render_fn
        self.test = test_frames
        self.train = train_frames
        self.ssim = StructuralSimilarityIndexMeasure(data_range=METRIC_DATA_RANGE).to(dev)
        self.psnr = PeakSignalNoiseRatio(data_range=METRIC_DATA_RANGE).to(dev)
        self.lpips = LearnedPerceptualImagePatchSimilarity(
            net_type=LPIPS_NET, normalize=LPIPS_NORMALIZE).to(dev)

    def evaluate(self, step: int, frames: list, tag: str, *, nmax: int, save: int, ssaa: int) -> float:
        """Returns the UNWEIGHTED MEAN of the per-frame PSNRs (not a global-MSE PSNR -- that is
        what every reported table used)."""
        cfg = self.cfg
        out_dir = cfg.paths.out_dir
        nmax = max(1, int(nmax))
        sub = frames[::max(1, len(frames) // nmax)][:nmax]   # evenly strided, NOT first-N
        if save < 0:
            save = len(sub)                                  # -1 = write every rendered frame
        rend_dir = os.path.join(out_dir, RENDERS_DIR)
        os.makedirs(rend_dir, exist_ok=True)

        masked = bool(getattr(cfg.optim, "loss_mask", False))
        ps, ss, lp, pm = [], [], [], []
        for j, (c2w, path) in enumerate(sub):
            with torch.no_grad():
                img = self.render_fn(c2w, ssaa=ssaa)
                gt = load_gt(path, self.dev, cfg.paths.white_bg)
                if masked:      # score (render * mask) vs (GT * mask) + PSNR over mask pixels only
                    m = load_mask(path, self.dev)
                    img = img * m
                    mse = ((img - gt) ** 2 * m).sum() / (3 * m.sum().clamp_min(1.0))
                    pm.append(float(-10 * torch.log10(mse)))
                a, b = img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
                ps.append(self.psnr(a, b).item())
                ss.append(self.ssim(a, b).item())
                lp.append(self.lpips(a, b).item())
                if j < save:
                    imageio.imwrite(os.path.join(rend_dir, f"{tag}_s{step}_{j}.png"),
                                    (torch.cat([gt, img], 1).cpu().numpy() * 255).astype(np.uint8))
                if tag == "evalfull":                        # bare render per test view, for comparisons
                    fd = os.path.join(out_dir, FRAMES_DIR)
                    os.makedirs(fd, exist_ok=True)
                    imageio.imwrite(os.path.join(fd, f"frame_{j:04d}.png"),
                                    (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        if tag == "evalfull":
            with open(os.path.join(out_dir, PERVIEW_CSV_NAME), "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["frame", "psnr", "ssim", "lpips"] + (["psnr_in_mask"] if pm else []))
                for j, ((_c2w, path), p, s, l) in enumerate(zip(sub, ps, ss, lp)):
                    wr.writerow([os.path.basename(path), f"{p:.4f}", f"{s:.4f}", f"{l:.4f}"]
                                + ([f"{pm[j]:.4f}"] if pm else []))
        print(f"  [{tag} @ {step}] PSNR={np.mean(ps):.2f} SSIM={np.mean(ss):.4f} "
              f"LPIPS={np.mean(lp):.4f}" + (f" PSNR_in_mask={np.mean(pm):.2f}" if pm else "")
              + f"  ({len(sub)} frames, ssaa={ssaa})", flush=True)
        return float(np.mean(pm if pm else ps))


# ---------------------------------------------------------------------------
# per-disk error attribution (the adaptive env allocator's only input)
# ---------------------------------------------------------------------------
class DiskErrorProbe:
    """Per-disk mean L1 over the whole train set, PoU-weight-normalised.

    Reduced from the source's E0/E1/E2 decomposition to the single 'E2' stage (full model), which
    is all `EnvironmentMap.grow` ever called.
    """

    def __init__(self, *, render_capture_fn: Callable[[np.ndarray], torch.Tensor],
                 capture: dict, load_gt_fn: Callable[[str], torch.Tensor],
                 train_frames: list, n_disks: int, dev: str,
                 load_mask_fn: Callable[[str], torch.Tensor] | None = None) -> None:
        self.load_mask = load_mask_fn                    # optim.loss_mask: error only inside it
        self.render_capture = render_capture_fn
        self.capture = capture
        self.load_gt = load_gt_fn
        self.train = train_frames
        self.N = int(n_disks)
        self.dev = dev

    def disk_error_attrib(self) -> tuple[torch.Tensor, torch.Tensor]:
        de = torch.zeros(self.N, device=self.dev)
        dw = torch.zeros(self.N, device=self.dev)
        with torch.no_grad():
            for c2w, path in self.train:
                gt = self.load_gt(path)
                img = self.render_capture(c2w)               # forced to ssaa=1, see below
                cand = self.capture.get("cand")
                wn = self.capture.get("wn")
                cov = self.capture.get("cov")
                if cand is None or cov is None:              # camera missed the mesh
                    continue
                # The probe indexes an [H,W,*] error image with the rasterizer-order coverage
                # mask, so the render's final flip(0) has to be undone here. It is also why the
                # capture render is pinned to ssaa=1: at ssaa>1 cov is [H*ss,W*ss].
                assert cov.shape == img.shape[:2], (
                    f"coverage {tuple(cov.shape)} != image {tuple(img.shape[:2])}; the capture "
                    f"render must run at ssaa={ERROR_PROBE_SSAA}")
                err = (img - gt).abs().sum(-1)
                if self.load_mask is not None:
                    err = err * self.load_mask(path)[..., 0]
                ef = err.flip(0)[cov]                        # L1 SUMMED over RGB, per fragment
                de.scatter_add_(0, cand.reshape(-1), (wn * ef[:, None]).reshape(-1))
                dw.scatter_add_(0, cand.reshape(-1), wn.reshape(-1))
                self.capture.clear()                         # drop the [Ncov,kmax] tensors
        return de / dw.clamp(min=ERROR_PROBE_DW_FLOOR), (dw > 0)


# ---------------------------------------------------------------------------
# standalone eval entry point
# ---------------------------------------------------------------------------
def run_eval(scene, cfg: Config, ckpt_path: str) -> float:
    """Load `ckpt_path` into an already-built scene and run the full-test metric eval.

    Never writes `config.yaml` -- an eval run must not clobber the config it was rebuilt from.
    """
    from kanshader.scene import make_render_fns                # local: avoids a scene<->eval cycle

    dev = scene.dev
    ck = torch.load(ckpt_path, map_location=dev)
    region_npy = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), REGION_NPY_NAME)
    load_field(ck, scene.field, scene.shader, scene.env, dev, strict=True, region_npy=region_npy)
    if "verts" in ck:                                          # trained mesh (optim.lr_verts > 0)
        scene.verts_t = ck["verts"].to(dev, torch.float32).contiguous()
        print(f"[eval] trained vertex positions loaded ({len(scene.verts_t):,})", flush=True)

    fns = make_render_fns(scene, cfg)
    ev = Evaluator(cfg, dev, fns.render, scene.cameras.test, scene.cameras.train)
    nmax = len(scene.cameras.test)                             # metrics always cover every frame
    print(f"[eval] {ckpt_path} -> {nmax} test frames at ssaa={cfg.eval.eval_ssaa} "
          f"(out {cfg.paths.out_dir})", flush=True)
    os.makedirs(cfg.paths.out_dir, exist_ok=True)
    return ev.evaluate(0, scene.cameras.test, "evalfull",
                       nmax=nmax, save=cfg.eval.eval_save, ssaa=cfg.eval.eval_ssaa)
