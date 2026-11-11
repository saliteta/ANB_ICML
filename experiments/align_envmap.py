"""Find how a given lat-long HDRI is oriented in a Shiny Blender scene's world frame, then bake it
into the env-table convention of EnvironmentMap.lookup.

Fit: rasterize the mesh from several train views, take every covered pixel's reflection
direction r = 2(n.v)n - v, sample the HDRI at r under a candidate orientation and correlate
log-luminance with the ground-truth image (sRGB -> linear). Candidates: which world axis is the
map's zenith (+-x/+-y/+-z), a mirror flip of longitude and the yaw (1 deg steps). The truth is
an env convention, not a fit parameter, so the winner should stand out clearly; the margin to
the runner-up is printed.

Bake: for every texel of the table (lookup convention: u = atan2(r_z, r_x)/pi, v = r_y, both in
[-1,1], align_corners) compute its world direction and sample the HDRI with the fitted
orientation (supersampled 4x4 per texel). Output [3,H,2H] float32 = log1p(radiance).

usage (kanshader env):
  python experiments/align_envmap.py <run_dir> <map.exr> <out.npy> [--res 256]
"""
from __future__ import annotations

import argparse
import itertools
import math
import os

import numpy as np
import OpenEXR
import torch
import torch.nn.functional as Fn

from kanshader.config import load_config
from kanshader.constants import CONFIG_NAME
from kanshader.data.blender import load_gt
from kanshader.geometry.mesh import prepare_mesh, vertex_normals_for_raster
from kanshader.render.projection import build_cameras
from kanshader.render.raster import RasterContext, eye_from_c2w

AXES = {"+x": (0, 1.0), "-x": (0, -1.0), "+y": (1, 1.0), "-y": (1, -1.0),
        "+z": (2, 1.0), "-z": (2, -1.0)}


def read_exr(path: str) -> np.ndarray:
    ch = OpenEXR.File(path).channels()
    key = next((k for k in ("RGB", "RGBA") if k in ch), None)
    img = ch[key].pixels if key else np.stack([ch[c].pixels for c in "RGB"], -1)
    return np.clip(img.astype(np.float32)[..., :3], 0, None)


def frame(up: str) -> torch.Tensor:
    """Orthonormal [3,3] rows (e1, e2, up) with the zenith on `up`."""
    i, s = AXES[up]
    z = torch.zeros(3); z[i] = s
    a = torch.zeros(3); a[(i + 1) % 3] = 1.0
    e1 = a - (a @ z) * z; e1 = e1 / e1.norm()
    e2 = torch.linalg.cross(z, e1)
    return torch.stack([e1, e2, z])


def equirect_uv(d: torch.Tensor, up: str, flip: float, yaw: torch.Tensor) -> torch.Tensor:
    """World dirs [N,3] -> grid coords [Y,N,2] in [-1,1] for each yaw [Y] (radians)."""
    loc = d @ frame(up).to(d).T                                     # [N,3] in the map frame
    phi = flip * torch.atan2(loc[:, 1], loc[:, 0])                  # [N]
    theta = torch.acos(loc[:, 2].clamp(-1, 1))                      # 0 = zenith
    u = torch.remainder(phi[None] + yaw[:, None], 2 * math.pi) / math.pi - 1   # [Y,N]
    v = (theta / math.pi * 2 - 1)[None].expand_as(u)                # zenith -> top row
    return torch.stack([u, v], -1)


def sample(env: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """env [1,C,H,W], grid [Y,N,2] -> [Y,N,C]."""
    Y, N, _ = grid.shape
    out = Fn.grid_sample(env.expand(Y, -1, -1, -1), grid[:, :, None], mode="bilinear",
                         padding_mode="border", align_corners=False)          # [Y,C,N,1]
    return out[..., 0].permute(0, 2, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("exr")
    ap.add_argument("out")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--views", type=int, default=12)
    ap.add_argument("--fixed", default="",
                    help="skip the fit, use 'up,flip,yaw_deg' (Blender world w/o mapping: +z,-1,180)")
    args = ap.parse_args()
    dev = "cuda"

    cfg = load_config(os.path.join(args.run, CONFIG_NAME), [])
    mesh = prepare_mesh(cfg.paths.mesh, 20_000, require_uv=False)    # coarse: only n is needed
    verts = torch.tensor(mesh.verts, dtype=torch.float32, device=dev)
    tri = torch.tensor(mesh.faces.astype(np.int32), device=dev)
    vn = torch.tensor(vertex_normals_for_raster(mesh.vnorm_in)[None], dtype=torch.float32,
                      device=dev)
    cams = build_cameras(cfg.paths.scene_dir)
    rc = RasterContext(cams.P, cams.H, cams.W, dev)

    hdr = read_exr(args.exr)
    env_lo = torch.tensor(np.log1p(hdr.mean(-1)), device=dev)[None, None]
    env_lo = Fn.interpolate(env_lo, size=(128, 256), mode="area")   # fit on log-lum, 128x256

    # ---- gather (reflection dir, GT log-luminance) over strided train views ----
    D, G = [], []
    idx = np.linspace(0, len(cams.train) - 1, args.views).astype(int)
    for i in idx:
        c2w, path = cams.train[i]
        rast = rc.rasterize(rc.clip(verts, c2w), tri, cams.H, cams.W)
        fr = rc.fragments(rast, verts, vn, tri, eye_from_c2w(c2w, dev))
        if fr is None:
            continue
        r = 2 * (fr.n * fr.view).sum(-1, keepdim=True) * fr.n - fr.view
        gt = load_gt(path, dev, cfg.paths.white_bg).flip(0)[fr.cov]  # raster order (bottom-up)
        lum = (gt.clamp(1e-4, 1) ** 2.2).mean(-1)
        keep = torch.randperm(len(r), device=dev)[:20_000]
        D.append(r[keep]); G.append(torch.log(lum[keep]))
    D = Fn.normalize(torch.cat(D), dim=-1)
    G = torch.cat(G)
    G = (G - G.mean()) / G.std()

    yaws = torch.arange(360, device=dev, dtype=torch.float32) * math.pi / 180
    res = []
    if args.fixed:
        up_, fl_, yw_ = args.fixed.split(",")
        res = [(float("nan"), up_, float(fl_), int(float(yw_)))]
    for up, flip in ([] if args.fixed else itertools.product(AXES, (1.0, -1.0))):
        s = sample(env_lo, equirect_uv(D, up, flip, yaws))[..., 0]       # [Y,N]
        s = (s - s.mean(1, keepdim=True)) / s.std(1, keepdim=True).clamp(min=1e-6)
        corr = (s * G[None]).mean(1)                                     # Pearson per yaw
        k = int(corr.argmax())
        res.append((float(corr[k]), up, flip, k))
    res.sort(reverse=True)
    best = res[0]
    print(f"[align] {os.path.basename(args.exr)} on {args.run}: best up={best[1]} "
          f"flip={best[2]:+.0f} yaw={best[3]} deg corr={best[0]:.3f}; next: "
          + ", ".join(f"{u}/{f:+.0f}/{y}deg {c:.3f}" for c, u, f, y in res[1:4]), flush=True)

    # ---- bake into the lookup convention (supersampled) ----
    _, up, flip, ydeg = best
    H, W, ss = args.res, 2 * args.res, 4
    # align_corners=True: texel j of n spans coordinate -1 + 2j/(n-1); supersample around it
    gu = torch.linspace(-1, 1, W, device=dev); gv = torch.linspace(-1, 1, H, device=dev)
    du = 2 / (W - 1); dv = 2 / (H - 1)
    off = (torch.arange(ss, device=dev) + 0.5) / ss - 0.5
    U = (gu[None, :, None, None] + off[None, None, None, :] * du)          # [1,W,1,ss]
    V = (gv[:, None, None, None] + off[None, None, :, None] * dv)          # [H,1,ss,1]
    U, V = torch.broadcast_tensors(U, V)                                   # [H,W,ss,ss]
    lon = U * math.pi
    y = V.clamp(-1, 1)
    rxz = torch.sqrt((1 - y * y).clamp(min=0))
    d = torch.stack([rxz * torch.cos(lon), y, rxz * torch.sin(lon)], -1).reshape(-1, 3)
    env = torch.tensor(hdr, device=dev).permute(2, 0, 1)[None]             # [1,3,h,w] linear
    grid = equirect_uv(d, up, flip, torch.tensor([ydeg * math.pi / 180], device=dev))
    rad = sample(env, grid)[0].reshape(H, W, ss * ss, 3).mean(2)           # box average
    tab = torch.log1p(rad).permute(2, 0, 1).contiguous().cpu().numpy().astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, tab)
    np.save(os.path.splitext(args.out)[0] + "_align.npy",
            np.array([best[0], list(AXES).index(up), flip, ydeg], np.float32))
    print(f"[align] baked {H}x{W} log1p table, range {tab.min():.3f}..{tab.max():.2f} "
          f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
