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

    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
