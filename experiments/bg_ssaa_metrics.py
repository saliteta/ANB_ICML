"""Full-frame AND object-only metrics of a trained run, over BOTH a white and a black background.

Each test view is rendered once per background (the renderer's bg level is switched in place;
GT RGBA is composited over the same level). Per background:
  full : PSNR / SSIM / LPIPS on the whole frame, averaged per view (same as `kanshader eval`)
  obj  : PSNR over GT alpha > 0 pooled over views; SSIM / LPIPS on the tight per-view crop

usage (kanshader env):
  python experiments/bg_ssaa_metrics.py <run_dir> [...] [--ssaa 2] [--csv out.csv]
--psnr-only skips SSIM / LPIPS (nan in the CSV).
CSV row: run, ssaa, bg, psnr_full, ssim_full, lpips_full, psnr_obj, ssim_crop, lpips_crop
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


def chw(x):
    return x.clamp(0, 1).permute(2, 0, 1)[None]


def run_one(run, ssaa, ssim, lpips, psnr_only=False, overrides=()):
    cfg = load_config(os.path.join(run, CONFIG_NAME), list(overrides))
    sc = build_scene(cfg, "cuda")
    ck = torch.load(os.path.join(run, CKPT_BEST_NAME), map_location="cuda", weights_only=False)
    load_field(ck, sc.field, sc.shader, sc.env, "cuda", strict=True,
               region_npy=os.path.join(run, REGION_NPY_NAME))
    fns = make_render_fns(sc, cfg)
    acc = {bg: dict(pf=[], sf=[], lf=[], se=0.0, n=0, sc=[], lc=[]) for bg in ("white", "black")}
    with torch.no_grad():
        for c2w, path in sc.cameras.test:
            a = imageio.imread(path)[..., 3] > 0
            m = torch.tensor(a, device="cuda")
            ys, xs = np.nonzero(a)
            y0, y1 = max(0, ys.min() - 8), min(a.shape[0], ys.max() + 9)
            x0, x1 = max(0, xs.min() - 8), min(a.shape[1], xs.max() + 9)
            for bg, A in acc.items():
                white = bg == "white"
                sc.renderer.white_bg, sc.renderer._bg = white, (1.0 if white else 0.0)
                img = fns.render(c2w, ssaa=ssaa).clamp(0, 1)
                gt = load_gt(path, "cuda", white)
                d2 = (img - gt) ** 2
                A["pf"].append(-10 * math.log10(max(float(d2.mean()), 1e-12)))
                if not psnr_only:
                    A["sf"].append(float(ssim(chw(img), chw(gt))))
                    A["lf"].append(float(lpips(chw(img), chw(gt))))
                A["se"] += float(d2[m].sum()); A["n"] += int(m.sum()) * 3
                if psnr_only:
                    continue
                p, g = img[y0:y1, x0:x1], gt[y0:y1, x0:x1]
                A["sc"].append(float(ssim(chw(p), chw(g))))
                A["lc"].append(float(lpips(chw(p), chw(g))))
    out = []
    nan = float("nan")
    for bg, A in acc.items():
        if psnr_only:
            A["sf"] = A["lf"] = A["sc"] = A["lc"] = [nan]
        out.append((bg, np.mean(A["pf"]), np.mean(A["sf"]), np.mean(A["lf"]),
                    -10 * math.log10(A["se"] / A["n"]), np.mean(A["sc"]), np.mean(A["lc"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ssaa", type=int, default=2)
    ap.add_argument("--csv", default="")
    ap.add_argument("--set", nargs="*", default=[], help="eval-time config overrides, e.g. field.tex_filter=linear")
    ap.add_argument("--tag", default="", help="suffix appended to the run name in the output")
    ap.add_argument("--psnr-only", action="store_true", help="skip SSIM / LPIPS (written as nan)")
    args = ap.parse_args()
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to("cuda")
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to("cuda")
    for r in args.runs:
        name = os.path.basename(os.path.normpath(r)) + args.tag
        rows = [(name, args.ssaa) + row
                for row in run_one(r, args.ssaa, ssim, lpips, args.psnr_only, args.set)]
        for row in rows:
            print(f"[bgm] {name} ssaa={args.ssaa} bg={row[2]}: full {row[3]:.2f}/{row[4]:.4f}/"
                  f"{row[5]:.4f}  obj {row[6]:.2f}/{row[7]:.4f}/{row[8]:.4f}", flush=True)
        if args.csv:
            with open(args.csv, "a", newline="") as f:
                csv.writer(f).writerows(rows)


if __name__ == "__main__":
    main()
