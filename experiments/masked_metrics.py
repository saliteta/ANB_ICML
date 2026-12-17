"""Object-only metrics for a trained run: the object fills a small part of each frame, so
full-image PSNR is dominated by trivially matched background. Here:

  PSNR_obj   MSE over pixels where the GT alpha > 0 (the object footprint, edges included)
  SSIM/LPIPS on the tight crop around the GT object footprint (union over all test views is not
             used: each view is cropped to its own footprint, padded by 8 px)

usage (kanshader env):
  python experiments/masked_metrics.py <run_dir> [<run_dir> ...] [--ssaa 2] [--csv out.csv]
"""
from __future__ import annotations

import argparse
import csv
import math
import os

os.environ.setdefault("KANSHADER_NO_COMPILE", "1")

import imageio.v2 as imageio
import numpy as np
import torch
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from kanshader.config import load_config
from kanshader.constants import CKPT_BEST_NAME, CONFIG_NAME, REGION_NPY_NAME
from kanshader.data.blender import load_gt
from kanshader.eval import load_field
from kanshader.scene import build_scene, make_render_fns


def run_one(run: str, ssaa: int, ssim, lpips, overrides=()) -> tuple[float, float, float]:
    cfg = load_config(os.path.join(run, CONFIG_NAME), list(overrides))
    sc = build_scene(cfg, "cuda")
    ck = torch.load(os.path.join(run, CKPT_BEST_NAME), map_location="cuda", weights_only=False)
    load_field(ck, sc.field, sc.shader, sc.env, "cuda", strict=True,
               region_npy=os.path.join(run, REGION_NPY_NAME))
    fns = make_render_fns(sc, cfg)
    se, n, ss_l, lp_l = 0.0, 0, [], []
    with torch.no_grad():
        for c2w, path in sc.cameras.test:
            img = fns.render(c2w, ssaa=ssaa)
            gt = load_gt(path, "cuda", cfg.paths.white_bg)
            a = imageio.imread(path)[..., 3] > 0
            m = torch.tensor(a, device="cuda")
            se += float(((img - gt) ** 2)[m].sum())
            n += int(m.sum()) * 3
            ys, xs = np.nonzero(a)
            y0, y1 = max(0, ys.min() - 8), min(a.shape[0], ys.max() + 9)
            x0, x1 = max(0, xs.min() - 8), min(a.shape[1], xs.max() + 9)
            p = img[y0:y1, x0:x1].permute(2, 0, 1)[None]
            g = gt[y0:y1, x0:x1].permute(2, 0, 1)[None]
            ss_l.append(float(ssim(p, g)))
            lp_l.append(float(lpips(p.clamp(0, 1), g.clamp(0, 1))))
    return -10 * math.log10(se / n), float(np.mean(ss_l)), float(np.mean(lp_l))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ssaa", type=int, default=2)
    ap.add_argument("--csv", default="")
    ap.add_argument("--set", nargs="*", default=[], help="config dotlist overrides, e.g. field.tex_filter=nearest")
    args = ap.parse_args()
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to("cuda")
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to("cuda")
    rows = []
    for r in args.runs:
        p, s, l = run_one(r, args.ssaa, ssim, lpips, args.set)
        rows.append((os.path.basename(os.path.normpath(r)), args.ssaa, p, s, l))
        print(f"[masked] {rows[-1][0]} ssaa={args.ssaa}: PSNR_obj={p:.2f} SSIM_crop={s:.4f} "
              f"LPIPS_crop={l:.4f}", flush=True)
    if args.csv:
        with open(args.csv, "a", newline="") as f:
            csv.writer(f).writerows(rows)


if __name__ == "__main__":
    main()
