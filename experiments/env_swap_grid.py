"""Relight a known-environment run (env.init_map) under other environment maps.

The run's map 0 is a fixed buffer `env_base` (the aligned HDRI, log1p radiance); its part maps are
`env_base + residual`. Relighting = replacing env_base with another aligned table; the learned
residuals (local corrections) are kept.

Writes
  <out>/grid.png                 rows = environments, cols = test views
  <out>/<env>_rotate.mp4         fixed camera, the new environment rotating 360 deg about world z
                                 (rotates every omega_r the shader sees, i.e. --mode both)

usage (kanshader env):
  python experiments/env_swap_grid.py <run_dir> <out_dir> name=table.npy [name=table.npy ...]
         [--views 0 50 100 150] [--n 120]
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess

os.environ.setdefault("KANSHADER_NO_COMPILE", "1")

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as Fn

from kanshader.config import load_config
from kanshader.constants import CKPT_BEST_NAME, CONFIG_NAME, REGION_NPY_NAME
from kanshader.eval import load_field
from kanshader.scene import build_scene, make_render_fns

FFMPEG = "/home/saliteta/miniconda3/envs/colmap/bin/ffmpeg"


def rot_z(a: float) -> torch.Tensor:
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float32, device="cuda")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("envs", nargs="+", help="name=path/to/table.npy")
    ap.add_argument("--views", type=int, nargs="+", default=[0, 50, 100, 150])
    ap.add_argument("--n", type=int, default=120, help="video frames per 360 deg (0 = no video)")
    ap.add_argument("--video", choices=("envrot", "orbit", "both"), default="envrot",
                    help="envrot: fixed camera, env rotates about world z | orbit: fixed env, "
                         "camera orbits about world z")
    ap.add_argument("--orbit-view", type=int, default=-1,
                    help="test camera to orbit (-1: the one with elevation closest to 25 deg)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cfg = load_config(os.path.join(args.run, CONFIG_NAME), [])
    scene = build_scene(cfg, "cuda")
    ck = torch.load(os.path.join(args.run, CKPT_BEST_NAME), map_location="cuda",
                    weights_only=False)
    load_field(ck, scene.field, scene.shader, scene.env, "cuda", strict=True,
               region_npy=os.path.join(args.run, REGION_NPY_NAME))
    env = scene.env
    if env.env_base is None:
        raise SystemExit("run was not trained with env.init_map: nothing to swap")
    R = {"m": torch.eye(3, device="cuda")}
    fwd = scene.shader.forward
    scene.shader.forward = lambda pe, shn, w, ndv, fe: fwd(pe, shn, w @ R["m"].T, ndv, fe)
    scene.shader_c = scene.shader
    fns = make_render_fns(scene, cfg)
    H, W = scene.cameras.H, scene.cameras.W

    orbit_view = args.orbit_view
    if orbit_view < 0:                               # elevation of each test camera above z=0
        el = [math.degrees(math.asin(float(c[0][2, 3]) / max(1e-9, float(np.linalg.norm(c[0][:3, 3])))))
              for c in scene.cameras.test]
        orbit_view = int(np.argmin([abs(e - 25.0) for e in el]))
        print(f"[swap] orbit camera: test view {orbit_view} (elevation {el[orbit_view]:.1f} deg)",
              flush=True)
    rows = []
    with torch.no_grad():
        for spec in args.envs:
            name, path = spec.split("=", 1)
            env.env_base.copy_(torch.as_tensor(np.load(path), device="cuda")[None])
            R["m"] = torch.eye(3, device="cuda")
            rows.append(torch.cat([fns.render(scene.cameras.test[v][0]) for v in args.views], 1))
            kinds = (["envrot", "orbit"] if args.video == "both" else [args.video]) if args.n else []
            for kind in kinds:
                out = os.path.join(args.out, f"{name}_{'rotate' if kind == 'envrot' else 'orbit'}.mp4")
                enc = subprocess.Popen(
                    [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264",
                     "-pix_fmt", "yuv420p", "-crf", "16", out], stdin=subprocess.PIPE,
                    env={**os.environ, "LD_LIBRARY_PATH":
                         os.path.join(os.path.dirname(os.path.dirname(FFMPEG)), "lib")})
                base = scene.cameras.test[args.views[0] if kind == "envrot" else orbit_view][0]
                for i in range(args.n):
                    a = 2 * math.pi * i / args.n
                    if kind == "envrot":
                        R["m"] = rot_z(-a)
                        c2w = base
                    else:
                        R["m"] = torch.eye(3, device="cuda")
                        Rz = np.eye(4)
                        Rz[:3, :3] = rot_z(a).cpu().numpy().astype(np.float64)
                        c2w = Rz @ base
                    img = fns.render(c2w)
                    enc.stdin.write((img.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy().tobytes())
                enc.stdin.close()
                enc.wait()
                R["m"] = torch.eye(3, device="cuda")
            print(f"[swap] {name} done", flush=True)
    grid = torch.cat(rows, 0)
    grid = Fn.interpolate(grid.permute(2, 0, 1)[None], scale_factor=0.5, mode="area")[0]
    imageio.imwrite(os.path.join(args.out, "grid.png"),
                    (grid.permute(1, 2, 0).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())
    print(f"[swap] grid ({len(rows)} envs x {len(args.views)} views) -> {args.out}/grid.png",
          flush=True)


if __name__ == "__main__":
    main()
