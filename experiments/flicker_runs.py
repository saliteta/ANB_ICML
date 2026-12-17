"""Flicker probe for kanshader runs, identical metric to `surface_2dgs.py flicker`.

10 sweeps (every 20th test view) of `nsteps` orbit steps of `step_deg` about the world z-axis.
Interior pixels only (background dilated by 4 px and occlusion edges of the MESH depth removed,
one mask per sweep shared by every run of the scene). Pop = temporal second difference
|I(k+1) - 2 I(k) + I(k-1)| (max over RGB) > jump.

usage (kanshader env): python experiments/flicker_runs.py --scene car <run_dir> [...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("KANSHADER_NO_COMPILE", "1")
import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import surface_2dgs as S  # noqa: E402
from kanshader.config import load_config  # noqa: E402
from kanshader.constants import CKPT_BEST_NAME, CONFIG_NAME, REGION_NPY_NAME  # noqa: E402
from kanshader.eval import load_field  # noqa: E402
from kanshader.scene import build_scene, make_render_fns  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--step-deg", type=float, default=0.05)
    ap.add_argument("--nsteps", type=int, default=20)
    ap.add_argument("--jump", type=float, default=0.1)
    a = ap.parse_args()
    S.set_scene(a.scene)
    dev = "cuda"
    test_frames, K, W, H = S.cameras("test", dev)
    poses = [[S.orbit(c0, j * a.step_deg) for j in range(a.nsteps + 1)] for c0, _ in test_frames[::20]]
    shim = SimpleNamespace(_mesh_ctx=None, means=torch.zeros(1, device=dev))
    with torch.no_grad():
        edges = []
        for sweep in poses:
            e = None
            for c in sweep:
                vm = torch.tensor(np.linalg.inv(c), dtype=torch.float32, device=dev)
                z = S.mesh_depth(shim, vm, K, W, H)
                z = torch.where(torch.isinf(z), torch.full_like(z, 1e3), z)
                m = S.occlusion_edges(z)
                e = m if e is None else (e | m)
            edges.append(e)
    for run in a.runs:
        cfg = load_config(os.path.join(run, CONFIG_NAME), [])
        sc = build_scene(cfg, dev)
        load_field(torch.load(os.path.join(run, CKPT_BEST_NAME), map_location=dev, weights_only=False),
                   sc.field, sc.shader, sc.env, dev, strict=True,
                   region_npy=os.path.join(run, REGION_NPY_NAME))
        fns = make_render_fns(sc, cfg)
        white = bool(cfg.paths.white_bg)
        d1s, d2s, pops, ratio = [], [], [], []
        with torch.no_grad():
            for sweep, ed in zip(poses, edges):
                seq = torch.stack([fns.render(c, ssaa=1) for c in sweep])
                bgm = (seq > 0.999) if white else (seq < 0.001)
                bg = bgm.all(-1).any(0).float()
                interior = (Fn.max_pool2d(bg[None, None], 9, 1, 4)[0, 0] < 0.5) & ~ed
                d1 = (seq[1:] - seq[:-1]).abs().amax(-1)[:, interior]
                d2 = (seq[2:] - 2 * seq[1:-1] + seq[:-2]).abs().amax(-1)[:, interior]
                d1s.append(float(d1.mean())); d2s.append(float(d2.mean()))
                pops.append(float((d2 > a.jump).float().mean()))
                ratio.append(float(d2.mean() / d1.mean().clamp_min(1e-12)))
        res = {"run": os.path.basename(os.path.normpath(run)), "blend": getattr(cfg.field, "blend", "pou"),
               "step_deg": a.step_deg, "mean_d1": float(np.mean(d1s)), "mean_d2": float(np.mean(d2s)),
               "d2_over_d1": float(np.mean(ratio)), f"pop_frac_d2>{a.jump}": float(np.mean(pops))}
        print(f"[flicker] {res['run']} ({res['blend']}): |d1| {res['mean_d1']:.5f} |d2| {res['mean_d2']:.5f} "
              f"d2/d1 {res['d2_over_d1']:.3f} pops {100 * np.mean(pops):.4f}%", flush=True)
        json.dump(res, open(os.path.join(run, f"flicker_{a.step_deg}deg.json"), "w"), indent=2)
        del sc, fns
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
