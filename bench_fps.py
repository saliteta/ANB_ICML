"""Render-speed benchmark: `python -m kanshader.bench_fps <model_dir> <scene_dir>`.

Times ONLY the render call (raster + fragment gather + deferred shading) over the test camera
poses of `<scene_dir>`. No ground truth is loaded, no metric is computed and nothing is written,
so the number is the model's frame rate and nothing else.

Timing uses CUDA events around each render, after `--warmup` untimed passes over the same
poses (the first renders pay torch.compile / Triton JIT and allocator growth). The rendered
image stays on the GPU; device->host readback is excluded.

Like `kanshader.cli`, this module imports nothing torch-bearing at module scope, so
`CUDA_VISIBLE_DEVICES` and `PYTORCH_CUDA_ALLOC_CONF` are set before CUDA initializes.
`expandable_segments` is on by default: every view produces a different fragment count, and
the default allocator fragments until reserved memory exceeds VRAM (on WSL the driver then
spills to system RAM instead of raising OOM, which silently ruins any timing).
"""
from __future__ import annotations

import argparse
import os
import sys

from kanshader.config import load_config
from kanshader.constants import CKPT_BEST_NAME, CKPT_FINAL_NAME, CONFIG_NAME, REGION_NPY_NAME


def _resolve_ckpt(model_dir: str, sel: str) -> str:
    if sel == "best":
        return os.path.join(model_dir, CKPT_BEST_NAME)
    if sel == "final":
        return os.path.join(model_dir, CKPT_FINAL_NAME)
    return sel if os.path.isabs(sel) else os.path.join(model_dir, sel)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kanshader.bench_fps", description=__doc__.splitlines()[0])
    ap.add_argument("model_dir", help="run directory (checkpoint + adaptive_env.npy)")
    ap.add_argument("scene_dir", help="scene dir with transforms_test.json (poses only)")
    ap.add_argument("--config", default=None,
                    help=f"config YAML (default: <model_dir>/{CONFIG_NAME})")
    ap.add_argument("--ckpt", default="best", help="'best' | 'final' | a filename | an abs path")
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--frames", type=int, default=0, help="poses to time (0 = all in the split)")
    ap.add_argument("--repeats", type=int, default=3, help="timed passes over the poses")
    ap.add_argument("--warmup", type=int, default=10, help="untimed renders before timing")
    ap.add_argument("--ssaa", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--cache-shade", action="store_true",
                    help="build the shade callback once instead of per render (valid for a frozen "
                         "model; the stock path re-snapshots the disk pose every render)")
    ap.add_argument("overrides", nargs="*", metavar="KEY=VALUE", help="dotlist config overrides")
    args = ap.parse_args(argv)

    cfg_path = args.config or os.path.join(args.model_dir, CONFIG_NAME)
    if not os.path.exists(cfg_path):
        print(f"[fps] no config at {cfg_path} (pass --config)", file=sys.stderr)
        return 2
    ckpt = _resolve_ckpt(args.model_dir, args.ckpt)
    if not os.path.exists(ckpt):
        print(f"[fps] checkpoint not found: {ckpt}", file=sys.stderr)
        return 2

    cfg = load_config(cfg_path, args.overrides)
    cfg.paths.scene_dir = args.scene_dir
    if args.gpu is not None:
        cfg.paths.gpu = args.gpu
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(int(cfg.paths.gpu)))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import numpy as np
    import torch

    from kanshader.eval import load_field
    from kanshader.scene import build_scene, make_render_fns
    from kanshader.shading.shader import make_shade_fn

    dev = "cuda"
    scene = build_scene(cfg, dev)
    ck = torch.load(ckpt, map_location=dev)
    load_field(ck, scene.field, scene.shader, scene.env, dev, strict=True,
               region_npy=os.path.join(os.path.dirname(os.path.abspath(ckpt)), REGION_NPY_NAME))
    del ck
    torch.cuda.empty_cache()

    frames = scene.cameras.test if args.split == "test" else scene.cameras.train
    poses = [c2w for c2w, _path in frames]
    if args.frames > 0:
        poses = poses[::max(1, len(poses) // args.frames)][:args.frames]

    if args.cache_shade:
        shade = make_shade_fn(scene.field, scene.shader_c, scene.env, scene.verts_t, scene.ops)

        def render(c2w):
            return scene.renderer.render(scene.field, scene.verts_t, c2w, shade, ssaa=args.ssaa)
    else:
        fns = make_render_fns(scene, cfg)

        def render(c2w):
            return fns.render(c2w, ssaa=args.ssaa)

    with torch.inference_mode():
        for i in range(args.warmup):
            render(poses[i % len(poses)])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        ms = []
        for _ in range(args.repeats):
            for c2w in poses:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                render(c2w)
                end.record()
                end.synchronize()
                ms.append(start.elapsed_time(end))

    ms = np.asarray(ms)
    W, H = scene.cameras.W, scene.cameras.H
    compiled = scene.shader_c is not scene.shader
    print(f"[fps] {os.path.basename(os.path.normpath(args.model_dir))}: {W}x{H} ssaa={args.ssaa}, "
          f"{len(poses)} poses x {args.repeats} repeats, compile={'on' if compiled else 'off'}, "
          f"fused={'eager' if os.environ.get('KANSHADER_EAGER_POU') else 'triton'}, "
          f"shade={'cached' if args.cache_shade else 'per-render'}")
    print(f"[fps] mean {ms.mean():.2f} ms  median {np.median(ms):.2f} ms  "
          f"p95 {np.percentile(ms, 95):.2f} ms  ->  {1000.0 / ms.mean():.1f} FPS "
          f"(median {1000.0 / np.median(ms):.1f})")
    print(f"[fps] peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB  "
          f"({torch.cuda.get_device_name(0)})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
