"""The only executable entry point: `kanshader train | eval | partgraph`.

Import discipline matters here. `paths.gpu` is applied as CUDA_VISIBLE_DEVICES, and that only
works BEFORE torch initializes CUDA -- so this module imports nothing torch-bearing at module
scope (`kanshader.config` and `kanshader.constants` are both torch-free) and defers
scene/train/eval/partgraph into the command functions.

torch.compile is ON by default and is applied in exactly one place -- `shading.shader.maybe_compile`
wrapping the DeferredShader inside `build_scene`. Set KANSHADER_NO_COMPILE=1 to disable it; set
KANSHADER_EAGER_POU=1 to swap the Triton PoU kernels for the eager reference. Neither is a CLI
flag, because both are reproducibility switches rather than tunables.
"""
from __future__ import annotations

import argparse
import os
import sys

from kanshader.config import DEFAULT_CONFIG_PATH, load_config, validate_config
from kanshader.constants import CKPT_BEST_NAME, CKPT_FINAL_NAME, CONFIG_NAME


def _select_device(gpu: int) -> None:
    """Pin the process to one GPU before CUDA initializes. A CUDA_VISIBLE_DEVICES already set in
    the shell wins; the process then always uses 'cuda' (the first visible device)."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(int(gpu)))


def cmd_train(args) -> int:
    cfg = load_config(args.config, args.overrides)
    validate_config(cfg, for_training=True)
    _select_device(cfg.paths.gpu)

    from kanshader.scene import build_scene                 # after CUDA_VISIBLE_DEVICES
    from kanshader.train import run_training

    scene = build_scene(cfg, "cuda")
    best = run_training(scene, cfg)
    print(f"[train] best PSNR {best:.2f} dB", flush=True)
    return 0


def _resolve_ckpt(model_dir: str, sel: str) -> str:
    if sel == "best":
        return os.path.join(model_dir, CKPT_BEST_NAME)
    if sel == "final":
        return os.path.join(model_dir, CKPT_FINAL_NAME)
    return sel if os.path.isabs(sel) else os.path.join(model_dir, sel)


def cmd_eval(args) -> int:
    model_dir = args.model_dir
    if not os.path.isdir(model_dir):
        print(f"[eval] not a run directory: {model_dir}", file=sys.stderr)
        return 2
    ckpt = _resolve_ckpt(model_dir, args.ckpt)
    if not os.path.exists(ckpt):
        print(f"[eval] checkpoint not found: {ckpt}", file=sys.stderr)
        return 2

    # Rebuild the scene from the RUN'S OWN config.yaml, so the checkpoint is always evaluated
    # against the geometry (mesh, n_disks -> tessellation, kmax, env size) it was trained on.
    cfg_path = args.config or os.path.join(model_dir, CONFIG_NAME)
    if not os.path.exists(cfg_path):
        print(f"[eval] no {CONFIG_NAME} in {model_dir} (pass --config); a checkpoint is only "
              f"meaningful together with the config it was trained under", file=sys.stderr)
        return 2
    cfg = load_config(cfg_path, args.overrides)

    cfg.paths.scene_dir = args.scene_dir                    # eval cameras + GT come from here
    cfg.paths.out_dir = args.out_dir or os.path.join(model_dir, "eval")
    if args.gpu is not None:
        cfg.paths.gpu = args.gpu
    if args.white_bg:
        cfg.paths.white_bg = True
    if args.ssaa is not None:
        cfg.eval.eval_ssaa = args.ssaa
    if args.save is not None:
        cfg.eval.eval_save = args.save
    validate_config(cfg, for_training=False)
    _select_device(cfg.paths.gpu)

    from kanshader.eval import run_eval
    from kanshader.scene import build_scene

    scene = build_scene(cfg, "cuda")
    psnr = run_eval(scene, cfg, ckpt)                       # never writes config.yaml
    print(f"[eval] mean PSNR {psnr:.2f} dB -> {cfg.paths.out_dir}", flush=True)
    return 0


def cmd_partgraph(args) -> int:
    from kanshader.geometry.partgraph import build_partgraph

    kw = {} if args.threshold is None else {"threshold": args.threshold}   # else the frozen 0.10
    pg = build_partgraph(args.mesh, args.out_pkl, **kw)
    print(f"[partgraph] {pg['n_parts']} parts, {len(pg['face_part'])} faces -> {args.out_pkl}",
          flush=True)
    return 0


def cmd_simplify(args) -> int:
    """Manifold NanoGS: merge a trained run's disks and write a new, directly loadable run dir."""
    model_dir = args.model_dir
    ckpt = _resolve_ckpt(model_dir, args.ckpt)
    cfg_path = os.path.join(model_dir, CONFIG_NAME)
    for p in (ckpt, cfg_path):
        if not os.path.exists(p):
            print(f"[simplify] missing {p}", file=sys.stderr)
            return 2
    cfg = load_config(cfg_path, args.overrides)
    if args.gpu is not None:
        cfg.paths.gpu = args.gpu
    _select_device(cfg.paths.gpu)

    import math
    import shutil

    import numpy as np
    import torch

    from kanshader.constants import REGION_NPY_NAME
    from kanshader.eval import load_field
    from kanshader.geometry.simplify import SimplifyParams, simplify_field
    from kanshader.scene import build_scene

    scene = build_scene(cfg, "cuda")
    ck = torch.load(ckpt, map_location="cuda")
    load_field(ck, scene.field, scene.shader, scene.env, "cuda", strict=True,
               region_npy=os.path.join(os.path.dirname(os.path.abspath(ckpt)), REGION_NPY_NAME))
    f = scene.field
    sp = SimplifyParams(ratio=args.ratio, k=args.k, merge_cap=args.merge_cap,
                        lam_geo=args.lam_geo, lam_app=args.lam_app,
                        radius_mult=args.radius_mult, keep_mass=not args.no_keep_mass)
    with torch.no_grad():
        host, bary, theta, log_scale, dlogit, rlogit, log_amp = simplify_field(
            f.mesh.verts, f.mesh.faces, f.face_tangent1, f.face_tangent2, float(f.area.sum()),
            f.disk2face, torch.softmax(f.bary_logit, 1).cpu().numpy(), f.theta.cpu().numpy(),
            f.log_scale.clamp(f.s_lo, f.s_hi).cpu().numpy(), f.diffuse_logit.cpu().numpy(),
            f.refl_logit.cpu().numpy(), sp,
            log_amp=(f.log_amp.detach().clamp(-12, 6).cpu().numpy() if f.log_amp is not None
                     else None if f.amp is None else torch.log(f.amp).cpu().numpy()))

    out_dir = args.out_dir or f"{os.path.normpath(model_dir)}_simp{args.ratio:g}"
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(cfg_path, os.path.join(out_dir, CONFIG_NAME))
    reg = os.path.join(model_dir, REGION_NPY_NAME)
    if os.path.exists(reg):
        shutil.copy(reg, os.path.join(out_dir, REGION_NPY_NAME))
    s_hi = max(f.s_hi, float(log_scale.max()) + 1e-3)
    s_lo = min(f.s_lo, float(log_scale.min()) - 1e-3)
    out = {k: v for k, v in ck.items() if k not in ("diffuse_logit", "refl_logit", "bary_logit",
                                                    "theta", "log_scale")}
    out.update({
        "diffuse_logit": torch.from_numpy(dlogit),
        "refl_logit": torch.from_numpy(rlogit),
        "bary_logit": torch.from_numpy(np.log(bary).astype(np.float32)),
        "theta": torch.from_numpy(theta),
        "log_scale": torch.from_numpy(log_scale),
        "layout": {"disk2face": torch.from_numpy(host), "bary": torch.from_numpy(bary),
                   "s_lo": s_lo, "s_hi": s_hi, "log_amp": torch.from_numpy(log_amp),
                   "source": os.path.abspath(ckpt), "ratio": args.ratio},
    })
    for name in (CKPT_BEST_NAME, CKPT_FINAL_NAME):
        torch.save(out, os.path.join(out_dir, name))
    print(f"[simplify] {f.N:,} -> {len(host):,} disks ({len(host) / f.N:.1%}); radius range "
          f"{math.exp(log_scale.min()):.5f}..{math.exp(log_scale.max()):.5f} -> {out_dir}",
          flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kanshader",
        description="Fixed-mesh KAN deferred specular shader with on-surface 2D Gaussians.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a scene")
    t.add_argument("--config", default=DEFAULT_CONFIG_PATH,
                   help=f"YAML config (default: {DEFAULT_CONFIG_PATH})")
    t.add_argument("overrides", nargs="*", metavar="KEY=VALUE",
                   help="dotlist overrides, e.g. paths.mesh=/data/toaster.ply optim.steps=30000")
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("eval", help="evaluate a trained run on a dataset")
    e.add_argument("model_dir", help=f"run directory (with {CONFIG_NAME} + {CKPT_BEST_NAME})")
    e.add_argument("scene_dir", help="scene dir with transforms_test.json + images")
    e.add_argument("--ckpt", default="best", help="'best' | 'final' | a filename | an abs path")
    e.add_argument("--ssaa", type=int, default=None,
                   help="eval supersampling (2 reproduces the headline SSAA2 protocol)")
    e.add_argument("--save", type=int, default=None, help="how many GT|render PNGs (-1 = all)")
    e.add_argument("--out-dir", default=None, help="where renders go (default: <model_dir>/eval)")
    e.add_argument("--gpu", type=int, default=None)
    e.add_argument("--white-bg", action="store_true",
                   help="composite renders and GT over white (RGB-on-white GT, e.g. Ref-NeRF ball)")
    e.add_argument("--config", default=None, help="override the run's config.yaml path")
    e.add_argument("overrides", nargs="*", metavar="KEY=VALUE", help="dotlist overrides")
    e.set_defaults(fn=cmd_eval)

    p = sub.add_parser("partgraph", help="precompute the CoACD part graph for a mesh")
    p.add_argument("mesh", help="input .ply")
    p.add_argument("out_pkl", help="output .pkl {face_part, adj, n_parts}")
    p.add_argument("threshold", nargs="?", type=float, default=None,
                   help="CoACD concavity threshold (default: the frozen 0.10)")
    p.set_defaults(fn=cmd_partgraph)

    m = sub.add_parser("simplify", help="merge a trained run's disks on the surface (manifold NanoGS)")
    m.add_argument("model_dir", help=f"run directory (with {CONFIG_NAME} + a checkpoint)")
    m.add_argument("-r", "--ratio", type=float, default=0.5, help="fraction of disks to keep")
    m.add_argument("--out-dir", default=None, help="default: <model_dir>_simp<ratio>")
    m.add_argument("--ckpt", default="best", help="'best' | 'final' | a filename | an abs path")
    m.add_argument("--k", type=int, default=16, help="geodesic neighbours per disk")
    m.add_argument("--merge-cap", type=float, default=0.5,
                   help="max merges per pass, as a fraction of the original count")
    m.add_argument("--lam-geo", type=float, default=1.0, help="2D KL term weight")
    m.add_argument("--lam-app", type=float, default=1.0, help="appearance (diffuse + gate) weight")
    m.add_argument("--radius-mult", type=float, default=3.0,
                   help="geodesic search radius in units of the current disk spacing")
    m.add_argument("--no-keep-mass", action="store_true",
                   help="reset merged disks to amplitude 1 (the original, mass-losing merge)")
    m.add_argument("--gpu", type=int, default=None)
    m.add_argument("overrides", nargs="*", metavar="KEY=VALUE", help="dotlist config overrides")
    m.set_defaults(fn=cmd_simplify)

    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
