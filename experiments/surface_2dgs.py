"""Surface-attached 2DGS (gsplat) with frozen geometry -- a depth-fighting probe.

    python experiments/surface_2dgs.py train   --out output/ball_2dgs
    python experiments/surface_2dgs.py flicker --out output/ball_2dgs --pou output/ball_full

Setup (the Ref-NeRF ball, a unit sphere):
  * N splats evenly distributed on the mesh: a Fibonacci lattice on the sphere, each point then
    snapped EXACTLY onto the mesh (radial ray -> containing facet). Positions are frozen.
  * Every splat's normal is the mesh's interpolated vertex normal at its point (analytic n = p
    for this mesh). After every optimizer step the rotation is projected back so its normal
    axis equals that original normal (only the in-plane rotation survives), and the normal-axis
    scale is exactly 0: splats can only rotate and stretch within the tangent plane.
  * Opacity is 1 for every splat and is not trained. (gsplat caps a splat's per-pixel alpha at
    0.999, as every 3DGS/2DGS rasterizer does.)
  * Trained: SH colour (degree 3), in-plane rotation (quats, re-projected), 2 in-plane scales.
    Loss = 0.8 * L1 + 0.2 * (1 - SSIM), one random train view per step, white background.

Why this probes depth fighting: every splat lies ON the surface and is opaque, so where
neighbours overlap, the one gsplat sorts first (by CENTRE depth) occludes the others. That order
can flip under tiny camera motions, which shows up as flicker. `flicker` measures frame-to-frame
change over sweeps of tiny camera rotations, for this model and for the order-independent
PoU disk model on identical poses.

--order fixed  (draw-order ablation; Theorem B4 of the appendix)
  The depth sort is replaced by ONE view-independent order: a fixed random rank per splat, drawn
  once at initialisation and stored with the checkpoint. Occlusion between different surfaces is
  left to the mesh: per view the mesh is rasterised (nvdiffrast) and a splat is kept only if its
  centre is not behind the visible surface at its pixel (3x3 max of the mesh depth + a tolerance
  of 2 splat spacings), so every splat that lies ON the visible surface ties in depth with its
  neighbours, and the tie is resolved by the fixed rank, identically in every view. Splats are
  composited front-to-back in rank order. Only the sort key changes; gsplat's ray-splat
  rasterizer, the opacity (= 1), the loss and the schedule are the same as the depth-sorted run.
--sh-degree 0  gives a diffuse (view-independent) colour per splat.

--alpha hard  (alpha = 1 everywhere on the splat; the setting of Lemma 3 / Theorem B)
  Every splat is a hard disk: alpha = 1 inside radius 1 sigma, 0 outside, so at each pixel the
  FIRST splat in the draw order wins outright (no partial blending of overlapping edges).
  The disk radius is fixed (= sample spacing, not trained), only colour/in-plane rotation train.
  Visibility is per pixel and identical for both orders: a ray-splat hit is kept only if its
  depth is within `tol` of the rasterised mesh depth at that pixel. The order among the kept
  hits is the centre depth (--order depth, as 2DGS) or the fixed rank (--order fixed).
  Built on gsplat's projection + tile intersection + rasterize_to_indices_in_range_2dgs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numba as nb
import numpy as np
import torch
import torch.nn.functional as Fn
from scipy.spatial import cKDTree


from kanshader.data.blender import load_gt, load_split  # noqa: E402
from kanshader.data.ply import load_ply  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = "ball"
DATA = "/mnt/z/Dataset/refNeRF/ref/refnerf/ball"
MESH = os.path.join(ROOT, "render_assets/meshes/ball.ply")
WHITE = True                      # background; per scene, from render_assets/configs/<scene>.yaml
SH_DEGREE = 3


def set_scene(scene: str) -> None:
    """Point DATA / MESH / WHITE at a Shiny Blender scene (same assets as the PoU runs)."""
    global SCENE, DATA, MESH, WHITE
    from omegaconf import OmegaConf
    SCENE = scene
    DATA = f"/mnt/z/Dataset/refNeRF/ref/refnerf/{scene}"
    MESH = os.path.join(ROOT, f"render_assets/meshes/{scene}.ply")
    WHITE = bool(OmegaConf.load(os.path.join(ROOT, f"render_assets/configs/{scene}.yaml")).paths.white_bg)
C0 = 0.28209479177387814


# ------------------------------------------------------------------------------ placement
def fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


def snap_to_mesh(dirs: np.ndarray, V: np.ndarray, F: np.ndarray, VN: np.ndarray):
    """Radial ray from the origin -> the facet it hits (the mesh is star-shaped about 0).

    Returns (points [N,3], normals [N,3] = normalized barycentric vertex-normal interpolation).
    """
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cen = (v0 + v1 + v2) / 3
    tree = cKDTree(cen / np.linalg.norm(cen, axis=1, keepdims=True))
    _, cand = tree.query(dirs, k=12, workers=-1)
    pts = np.full((len(dirs), 3), np.nan)
    bary = np.zeros((len(dirs), 3))
    face = -np.ones(len(dirs), np.int64)
    for c in range(cand.shape[1]):
        todo = face < 0
        if not todo.any():
            break
        f = cand[todo, c]
        d = dirs[todo]
        a, b, cc = v0[f], v1[f], v2[f]
        n = np.cross(b - a, cc - a)
        t = (n * a).sum(1) / (n * d).sum(1)
        p = t[:, None] * d
        # barycentrics of p in (a, b, cc)
        e1, e2, ep = b - a, cc - a, p - a
        d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
        dp1, dp2 = (ep * e1).sum(1), (ep * e2).sum(1)
        den = d11 * d22 - d12 * d12
        w1 = (d22 * dp1 - d12 * dp2) / den
        w2 = (d11 * dp2 - d12 * dp1) / den
        w0 = 1 - w1 - w2
        ok = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9) & (t > 0)
        idx = np.flatnonzero(todo)[ok]
        pts[idx], face[idx] = p[ok], f[ok]
        bary[idx] = np.stack([w0, w1, w2], 1)[ok]
    if (face < 0).any():
        raise RuntimeError(f"{int((face < 0).sum())} points found no facet")
    nrm = (bary[:, :, None] * VN[F[face]]).sum(1)
    return pts, nrm / np.linalg.norm(nrm, axis=1, keepdims=True)


@nb.njit(cache=True)
def _dart_throw(P, r, table_size):
    """Greedy Poisson-disk thinning of P (already in random order): keep a point iff no kept point
    lies within r. A 3D grid of cell r/sqrt(3) holds at most one kept point per cell; cells live
    in an open-addressing hash table, so memory is O(kept), not O(bbox)."""
    c = r / math.sqrt(3.0)
    lo = np.array([P[:, 0].min(), P[:, 1].min(), P[:, 2].min()])
    keys = np.full(table_size, -1, np.int64)
    vals = np.empty(table_size, np.int64)
    keep = np.zeros(len(P), np.bool_)
    r2 = r * r
    M = np.int64(1 << 20)
    for i in range(len(P)):
        ci = np.int64((P[i, 0] - lo[0]) / c)
        cj = np.int64((P[i, 1] - lo[1]) / c)
        ck = np.int64((P[i, 2] - lo[2]) / c)
        ok = True
        for di in range(-2, 3):
            for dj in range(-2, 3):
                for dk in range(-2, 3):
                    key = ((ci + di) * M + (cj + dj)) * M + (ck + dk)
                    h = (key * 0x9E3779B97F4A7C15) & (table_size - 1)
                    while keys[h] != -1:
                        if keys[h] == key:
                            q = vals[h]
                            d0 = P[i, 0] - P[q, 0]
                            d1 = P[i, 1] - P[q, 1]
                            d2 = P[i, 2] - P[q, 2]
                            if d0 * d0 + d1 * d1 + d2 * d2 < r2:
                                ok = False
                            break
                        h = (h + 1) & (table_size - 1)
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            keep[i] = True
            key = (ci * M + cj) * M + ck
            h = (key * 0x9E3779B97F4A7C15) & (table_size - 1)
            while keys[h] != -1:
                h = (h + 1) & (table_size - 1)
            keys[h] = key
            vals[h] = i
    return keep


def poisson_disk_on_mesh(V, F, VN, n, seed=0, oversample=8):
    """~n blue-noise points on a general mesh: area-uniform candidates thinned by dart throwing,
    with the radius tuned so ~n survive. Returns (points, interpolated vertex normals)."""
    rng = np.random.default_rng(seed)
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    m = oversample * n
    fi = rng.choice(len(F), size=m, p=area / area.sum())
    s, r2 = np.sqrt(rng.random(m)), rng.random(m)
    b = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    P = (b[:, :, None] * np.stack([v0[fi], v1[fi], v2[fi]], 1)).sum(1)
    table = 1 << int(math.ceil(math.log2(4 * n)))
    r = 0.75 * math.sqrt(area.sum() / n)                   # maximal-PDS density ~ 0.7 / r^2
    for _ in range(6):
        keep = _dart_throw(P, r, table)
        k = int(keep.sum())
        if abs(k - n) <= 0.005 * n:
            break
        r *= math.sqrt(k / n)                               # density ~ 1 / r^2
    nrm = (b[keep][:, :, None] * VN[F[fi[keep]]]).sum(1)
    return P[keep], nrm / np.linalg.norm(nrm, axis=1, keepdims=True), r


def mesh_with_normals():
    """The render mesh with the same smooth normals the PoU model uses: attribute-exact weld,
    then angle-weighted normals baked ONLY if the PLY ships none (car)."""
    from kanshader.geometry.mesh import bake_vertex_normals, weld_mesh
    V, F, vcol, uv, VN = load_ply(MESH)
    V, F, uv, VN, vcol = weld_mesh(V, F, uv, VN, vcol)
    if VN is None:
        VN = bake_vertex_normals(V, F)
    return V.astype(np.float64), F.astype(np.int64), VN.astype(np.float64)


# ------------------------------------------------------------------------------ rotations
def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """[N,3,3] -> [N,4] wxyz (robust branch-free-ish via the largest-diagonal trick)."""
    m = R
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = torch.stack([
        1 + t,
        1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
        1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2],
        1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2],
    ], 1)
    k = q.argmax(1)
    out = torch.empty(len(R), 4, device=R.device, dtype=R.dtype)
    s = torch.sqrt(q.gather(1, k[:, None]).clamp_min(1e-12))[:, 0] * 2
    for kk in range(4):
        sel = k == kk
        if not sel.any():
            continue
        mm, ss = m[sel], s[sel]
        if kk == 0:
            o = torch.stack([0.25 * ss, (mm[:, 2, 1] - mm[:, 1, 2]) / ss,
                             (mm[:, 0, 2] - mm[:, 2, 0]) / ss, (mm[:, 1, 0] - mm[:, 0, 1]) / ss], 1)
        elif kk == 1:
            o = torch.stack([(mm[:, 2, 1] - mm[:, 1, 2]) / ss, 0.25 * ss,
                             (mm[:, 0, 1] + mm[:, 1, 0]) / ss, (mm[:, 0, 2] + mm[:, 2, 0]) / ss], 1)
        elif kk == 2:
            o = torch.stack([(mm[:, 0, 2] - mm[:, 2, 0]) / ss, (mm[:, 0, 1] + mm[:, 1, 0]) / ss,
                             0.25 * ss, (mm[:, 1, 2] + mm[:, 2, 1]) / ss], 1)
        else:
            o = torch.stack([(mm[:, 1, 0] - mm[:, 0, 1]) / ss, (mm[:, 0, 2] + mm[:, 2, 0]) / ss,
                             (mm[:, 1, 2] + mm[:, 2, 1]) / ss, 0.25 * ss], 1)
        out[sel] = o
    return Fn.normalize(out, dim=-1)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = Fn.normalize(q, dim=-1).unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def frame_from(normal: torch.Tensor, tangent_hint: torch.Tensor) -> torch.Tensor:
    """Rotation whose 3rd column is `normal`, 1st is the hint projected onto the tangent plane."""
    a = tangent_hint - (tangent_hint * normal).sum(-1, keepdim=True) * normal
    bad = a.norm(dim=-1) < 1e-8
    if bad.any():                                      # hint parallel to n: pick any tangent
        alt = torch.where(normal[bad, :1].abs() < 0.9,
                          torch.tensor([1.0, 0, 0], device=normal.device),
                          torch.tensor([0, 1.0, 0], device=normal.device))
        a[bad] = alt - (alt * normal[bad]).sum(-1, keepdim=True) * normal[bad]
    a = Fn.normalize(a, dim=-1)
    b = torch.linalg.cross(normal, a)
    return torch.stack([a, b, normal], -1)             # columns: t1, t2, n


# ------------------------------------------------------------------------------ model
class SurfaceSplats:
    def __init__(self, n: int, dev: str, eps: float = 0.0, seed: int = 0, order: str = "depth",
                 alpha: str = "soft"):
        V, F, VN = mesh_with_normals()
        if SCENE == "ball":                                  # sphere: Fibonacci lattice, snapped
            pts, nrm = snap_to_mesh(fibonacci_sphere(n), V, F, VN)
            self.placement = "fibonacci+snap"
        else:                                                # general mesh: Poisson-disk sampling
            # ~4 min per scene and independent of eps (the offset is applied below), so it is
            # computed once per (scene, n) and cached; every eps run then shares one layout.
            cache = os.path.join(ROOT, "render_assets/surface_samples", f"{SCENE}_{n}.npz")
            if os.path.exists(cache):
                z = np.load(cache)
                pts, nrm, r = z["pts"], z["nrm"], float(z["r"])
            else:
                pts, nrm, r = poisson_disk_on_mesh(V, F, VN, n)
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                np.savez(cache, pts=pts, nrm=nrm, r=r)
            self.placement = f"poisson-disk r={r:.6f}"
            n = len(pts)
        area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
        self.spacing = math.sqrt(area / n)
        nn_d = cKDTree(pts).query(pts, k=2, workers=-1)[0][:, 1]
        self.nn_stats = (float(nn_d.min()), float(np.median(nn_d)), float(nn_d.max()))
        # Optional depth-tie breaker: a fixed random offset ALONG THE NORMAL, eps * N(0, 1) per
        # splat, so neighbouring splat planes are no longer coplanar. Frozen like the positions.
        self.eps = float(eps)
        if eps > 0:
            off = np.random.default_rng(seed).standard_normal(len(pts)) * eps
            pts = pts + off[:, None] * nrm
        self.means = torch.tensor(pts, dtype=torch.float32, device=dev)            # frozen
        self.normals = torch.tensor(nrm, dtype=torch.float32, device=dev)          # frozen
        self.opacities = torch.ones(n, device=dev)                                 # frozen, = 1
        R0 = frame_from(self.normals, torch.randn(n, 3, device=dev))
        self.quats = torch.nn.Parameter(rotmat_to_quat(R0))
        self.log_scale = torch.nn.Parameter(torch.full((n, 2), math.log(self.spacing), device=dev))
        self.sh0 = torch.nn.Parameter(torch.zeros(n, 1, 3, device=dev))            # grey 0.5
        self.shN = torch.nn.Parameter(torch.zeros(n, (SH_DEGREE + 1) ** 2 - 1, 3, device=dev))
        self.order = order
        self.alpha = alpha                     # soft: gsplat Gaussian alpha; hard: 0/1 disks
        # fixed draw order: a random permutation, frozen; key = 1 + rank / n (positive fp32)
        g = torch.Generator(device="cpu").manual_seed(1234)
        self.rank_key = (1.0 + torch.randperm(n, generator=g).float() / n).to(dev)
        self._mesh_ctx = None

    def scales(self) -> torch.Tensor:
        s = self.log_scale.exp()
        return torch.cat([s, torch.zeros_like(s[:, :1])], 1)                       # normal axis = 0

    @torch.no_grad()
    def project_to_normal(self) -> None:
        """Keep only the in-plane rotation: rotation's normal axis := the original normal."""
        R = quat_to_rotmat(self.quats)
        self.quats.copy_(rotmat_to_quat(frame_from(self.normals, R[:, :, 0])))

    def state(self) -> dict:
        return {"means": self.means.cpu(), "normals": self.normals.cpu(), "quats": self.quats.detach().cpu(),
                "log_scale": self.log_scale.detach().cpu(), "sh0": self.sh0.detach().cpu(),
                "shN": self.shN.detach().cpu(), "spacing": self.spacing, "order": self.order,
                "sh_degree": SH_DEGREE, "rank_key": self.rank_key.cpu(),
                "alpha": self.alpha}

    def load(self, st: dict) -> None:
        with torch.no_grad():
            for k in ("means", "quats", "log_scale", "sh0", "shN"):          # means: keeps eps
                getattr(self, k).copy_(st[k].to(self.quats.device))
            if "rank_key" in st:
                self.rank_key.copy_(st["rank_key"].to(self.quats.device))
        self.order = st.get("order", self.order)
        self.alpha = st.get("alpha", "soft")


def cameras(split: str, dev: str):
    frames, fov = load_split(DATA, split)
    W = H = 800
    f = 0.5 * W / math.tan(0.5 * fov)
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
    return frames, K, W, H


def render_depth(m: SurfaceSplats, c2w: np.ndarray, K, W, H):
    """Expected depth [H,W] from the 2DGS model (used only to find occlusion edges)."""
    from gsplat import rasterization_2dgs
    vm = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=m.means.device)[None]
    out, *_ = rasterization_2dgs(
        m.means, m.quats, m.scales(), m.opacities, torch.cat([m.sh0, m.shN], 1), vm, K[None],
        W, H, sh_degree=SH_DEGREE, render_mode="RGB+ED")
    return out[0, ..., 3]


def occlusion_edges(depth: torch.Tensor, rel: float = 0.02, grow: int = 4) -> torch.Tensor:
    """Pixels within `grow` px of a depth jump > rel * depth to a 4-neighbour (internal
    silhouettes: handle over body, wheel over fender...). [H,W] bool."""
    d = depth
    j = torch.zeros_like(d, dtype=torch.bool)
    dx = (d[:, 1:] - d[:, :-1]).abs() > rel * torch.minimum(d[:, 1:], d[:, :-1]).clamp_min(1e-6)
    dy = (d[1:] - d[:-1]).abs() > rel * torch.minimum(d[1:], d[:-1]).clamp_min(1e-6)
    j[:, 1:] |= dx; j[:, :-1] |= dx; j[1:] |= dy; j[:-1] |= dy
    k = 2 * grow + 1
    return Fn.max_pool2d(j.float()[None, None], k, 1, grow)[0, 0] > 0.5


def mesh_depth(m: SurfaceSplats, vm: torch.Tensor, K: torch.Tensor, W: int, H: int) -> torch.Tensor:
    """View-space depth z of the visible mesh surface, [H,W] (inf on background). nvdiffrast,
    OpenCV camera (x right, y down, z forward) as gsplat; row 0 = top."""
    import nvdiffrast.torch as dr
    if m._mesh_ctx is None:
        V, F, _ = mesh_with_normals()
        m._mesh_ctx = (dr.RasterizeCudaContext(),
                       torch.tensor(V, dtype=torch.float32, device=m.means.device),
                       torch.tensor(F, dtype=torch.int32, device=m.means.device))
    glctx, V, F = m._mesh_ctx
    pc = V @ vm[:3, :3].T + vm[:3, 3]
    z = pc[:, 2:3]
    n_, f_ = 0.01, 100.0
    x = (K[0, 0] * pc[:, :1] / z + K[0, 2]) / W * 2 - 1
    y = (K[1, 1] * pc[:, 1:2] / z + K[1, 2]) / H * 2 - 1
    clip = torch.cat([x * z, y * z, z * (f_ + n_) / (f_ - n_) - 2 * f_ * n_ / (f_ - n_), z], 1)
    rast, _ = dr.rasterize(glctx, clip[None].contiguous(), F, (H, W))
    zi, _ = dr.interpolate(z[None].contiguous(), rast, F)
    return torch.where(rast[0, ..., 3] > 0, zi[0, ..., 0], torch.full_like(zi[0, ..., 0], float("inf")))


def _raster_fixed(m: SurfaceSplats, vm: torch.Tensor, K: torch.Tensor, W: int, H: int, bg: torch.Tensor):
    """gsplat's 2DGS pipeline with the depth sort key replaced by the fixed rank (see top)."""
    from gsplat.cuda._wrapper import (fully_fused_projection_2dgs, isect_offset_encode,
                                      isect_tiles, rasterize_to_pixels_2dgs, spherical_harmonics)
    tile = 16
    radii, means2d, depths, ray_T, normals = fully_fused_projection_2dgs(
        m.means, m.quats, m.scales(), vm[None], K[None], W, H, 0.0, 0.01, 1e10, 0.0, False, False)
    with torch.no_grad():
        zmesh = mesh_depth(m, vm, K, W, H)
        zmax = Fn.max_pool2d(torch.where(torch.isinf(zmesh), torch.zeros_like(zmesh), zmesh)[None, None],
                             3, 1, 1)[0, 0]
        zmax = torch.where(torch.isinf(zmesh), torch.full_like(zmesh, float("inf")), zmax)
        px = means2d[0].round().long()
        inside = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        zs = zmax[px[:, 1].clamp(0, H - 1), px[:, 0].clamp(0, W - 1)]
        keep = inside & (depths[0] <= zs + 2.0 * m.spacing)
        radii = radii * keep[None, :, None].to(radii.dtype)
        key = m.rank_key[None]                                      # [1,N] view-independent
    tw, th = math.ceil(W / tile), math.ceil(H / tile)
    _, isect_ids, flatten_ids = isect_tiles(means2d, radii, key, tile, tw, th, packed=False)
    offs = isect_offset_encode(isect_ids, 1, tw, th)
    dirs = m.means[None] - torch.linalg.inv(vm)[None, :3, 3][:, None]
    cols = spherical_harmonics(SH_DEGREE, dirs, torch.cat([m.sh0, m.shN], 1)[None],
                               masks=(radii > 0).all(-1))
    cols = torch.clamp_min(cols + 0.5, 0.0)
    densify = torch.zeros_like(means2d, requires_grad=True)
    out = rasterize_to_pixels_2dgs(means2d, ray_T, cols, m.opacities[None], normals, densify,
                                   W, H, tile, offs, flatten_ids, backgrounds=bg)
    return out[0]


def _raster_hard(m: SurfaceSplats, vm: torch.Tensor, K: torch.Tensor, W: int, H: int, bg: torch.Tensor,
                 radius: float = 1.0):
    """Hard 0/1 disks, first-in-order wins, per-pixel mesh visibility (see --alpha hard)."""
    from gsplat.cuda._wrapper import (fully_fused_projection_2dgs, isect_offset_encode,
                                      isect_tiles, rasterize_to_indices_in_range_2dgs)
    tile = 16
    with torch.no_grad():
        radii, means2d, depths, ray_T, _ = fully_fused_projection_2dgs(
            m.means, m.quats, m.scales(), vm[None], K[None], W, H, 0.0, 0.01, 1e10, 0.0, False, False)
        tw, th = math.ceil(W / tile), math.ceil(H / tile)
        _, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, tile, tw, th, packed=False)
        offs = isect_offset_encode(isect_ids, 1, tw, th)
        # opacity 0.01: candidate pairs out to r ~ 1.37 sigma, transmittance never terminates early
        gid, pid, _ = rasterize_to_indices_in_range_2dgs(
            0, 1 << 30, torch.ones(1, H, W, device=vm.device), means2d, ray_T,
            torch.full_like(m.opacities, 0.01)[None], W, H, tile, offs, flatten_ids)
        gid = gid.long(); pid = pid.long()
        # exact ray / splat-plane hit in camera space
        px = (pid % W).float() + 0.5; py = (pid // W).float() + 0.5
        d = torch.stack([(px - K[0, 2]) / K[0, 0], (py - K[1, 2]) / K[1, 1], torch.ones_like(px)], -1)
        Rw = quat_to_rotmat(m.quats[gid])                                  # [P,3,3] cols t1,t2,n
        Rc = vm[:3, :3] @ Rw
        mc = m.means[gid] @ vm[:3, :3].T + vm[:3, 3]
        nrm = Rc[:, :, 2]
        t = (nrm * mc).sum(-1) / (nrm * d).sum(-1)
        off = t[:, None] * d - mc
        s = m.log_scale.exp()[gid]
        u = (off * Rc[:, :, 0]).sum(-1) / s[:, 0]; v = (off * Rc[:, :, 1]).sum(-1) / s[:, 1]
        zmesh = mesh_depth(m, vm, K, W, H).reshape(-1)[pid]
        keep = (u * u + v * v < radius * radius) & (t > 0) & (t <= zmesh + m.spacing)
        gid, pid = gid[keep], pid[keep]
        key = m.rank_key[gid] if m.order == "fixed" else depths[0, gid]
        o = key.argsort()
        o = o[pid[o].argsort(stable=True)]
        gid, pid = gid[o], pid[o]
        first = torch.ones_like(pid, dtype=torch.bool)
        first[1:] = pid[1:] != pid[:-1]
        gid, pid = gid[first], pid[first]
    col = (C0 * m.sh0[gid, 0] + 0.5).clamp_min(0.0)                       # diffuse (SH0) colour
    img = bg.expand(H * W, 3).clone()
    img = img.index_put((pid,), col)
    return img.reshape(1, H, W, 3)


def render(m: SurfaceSplats, c2w: np.ndarray, K, W, H, ssaa: int = 1):
    from gsplat import rasterization_2dgs
    vm = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=m.means.device)[None]
    Kx = K.clone()
    Kx[:2] *= ssaa
    bg = torch.full((1, 3), 1.0 if WHITE else 0.0, device=m.means.device)
    if m.alpha == "hard":
        rgb = _raster_hard(m, vm[0], Kx, W * ssaa, H * ssaa, bg)
    elif m.order == "fixed":
        rgb = _raster_fixed(m, vm[0], Kx, W * ssaa, H * ssaa, bg)
    else:
        rgb, *_ = rasterization_2dgs(
            m.means, m.quats, m.scales(), m.opacities, torch.cat([m.sh0, m.shN], 1), vm, Kx[None],
            W * ssaa, H * ssaa, sh_degree=SH_DEGREE, backgrounds=bg)
    img = rgb[0].clamp(0, 1)
    if ssaa > 1:
        img = Fn.avg_pool2d(img.permute(2, 0, 1)[None], ssaa)[0].permute(1, 2, 0)
    return img


# ------------------------------------------------------------------------------ train / eval
def evaluate(m, frames, K, W, H, dev, ssaa=1, nmax=None, save_dir=None, nsave=8):
    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    import imageio.v2 as imageio
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(dev)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(dev)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(dev)
    sub = frames if nmax is None else frames[::max(1, len(frames) // nmax)][:nmax]
    P, S, L = [], [], []
    with torch.no_grad():
        for j, (c2w, path) in enumerate(sub):
            img = render(m, c2w, K, W, H, ssaa)
            gt = load_gt(path, dev, WHITE)
            a, b = img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
            P.append(psnr(a, b).item()); S.append(ssim(a, b).item()); L.append(lpips(a, b).item())
            if save_dir and j < nsave:
                os.makedirs(save_dir, exist_ok=True)
                imageio.imwrite(os.path.join(save_dir, f"{j:03d}.png"),
                                (torch.cat([gt, img], 1).cpu().numpy() * 255).astype(np.uint8))
    return float(np.mean(P)), float(np.mean(S)), float(np.mean(L))


def train(args):
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    dev = "cuda"
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    m = SurfaceSplats(args.n, dev, eps=args.eps, order=args.order, alpha=args.alpha)
    print(f"[2dgs] draw order: {args.order}, alpha {args.alpha}, SH degree {SH_DEGREE}", flush=True)
    if args.alpha == "hard":
        assert SH_DEGREE == 0, "--alpha hard renders the diffuse (SH0) colour only"
    print(f"[2dgs] normal-offset eps = {args.eps:g} (N(0,1) * eps along the normal)", flush=True)
    print(f"[2dgs] scene {SCENE}, placement {m.placement}, bg {'white' if WHITE else 'black'}", flush=True)
    print(f"[2dgs] {len(m.means):,} splats, spacing {m.spacing:.6f}, nearest-neighbour dist "
          f"min/median/max {m.nn_stats[0]:.6f}/{m.nn_stats[1]:.6f}/{m.nn_stats[2]:.6f}", flush=True)
    train_frames, K, W, H = cameras("train", dev)
    test_frames, _, _, _ = cameras("test", dev)
    gts = [load_gt(p, dev, WHITE) for _, p in train_frames]
    opt = torch.optim.Adam([
        {"params": [m.sh0], "lr": 2.5e-3}, {"params": [m.shN], "lr": 2.5e-3 / 20},
        {"params": [m.quats], "lr": 1e-3}]
        + ([] if args.alpha == "hard" else [{"params": [m.log_scale], "lr": 5e-3}]), eps=1e-15)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(dev)
    rng = np.random.default_rng(0)
    viewer = _viewer(m, dev, args.steps, args.port) if args.viewer else None
    best = -1.0
    t0 = time.time()
    for step in range(args.steps):
        i = int(rng.integers(len(train_frames)))
        img = render(m, train_frames[i][0], K, W, H)
        gt = gts[i]
        l1 = (img - gt).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        m.project_to_normal()
        if (step + 1) % 1000 == 0:
            print(f"step {step + 1}/{args.steps} loss {loss.item():.4f} "
                  f"({(step + 1) / (time.time() - t0):.1f} it/s)", flush=True)
        if (step + 1) % 5000 == 0 or step + 1 == args.steps:
            p, s, l = evaluate(m, test_frames, K, W, H, dev, nmax=25)
            best = max(best, p)
            print(f"  [test @ {step + 1}] PSNR={p:.2f} SSIM={s:.4f} LPIPS={l:.4f} (25 frames)", flush=True)
        if viewer is not None:                     # renders on this thread, after the projection
            viewer.tick(step, loss.item(), best, 1)
    el = time.time() - t0
    print(f"[2dgs] {args.steps} steps in {el / 60:.1f} min", flush=True)
    torch.save(m.state(), os.path.join(args.out, "splats.pt"))

    # constraint audit: normals still equal the originals, opacity still 1
    with torch.no_grad():
        R = quat_to_rotmat(m.quats)
        dev_deg = torch.rad2deg(torch.atan2(torch.linalg.cross(R[:, :, 2], m.normals).norm(dim=-1),
                                            (R[:, :, 2] * m.normals).sum(-1)))
    res = {"steps": args.steps, "minutes": el / 60, "n": args.n, "order": args.order, "alpha": args.alpha,
           "sh_degree": SH_DEGREE,
           "max_normal_dev_deg": float(dev_deg.max()), "opacity_min": float(m.opacities.min())}
    for ss in (1, 2):
        p, s, l = evaluate(m, test_frames, K, W, H, dev, ssaa=ss,
                           save_dir=os.path.join(args.out, f"renders_ssaa{ss}"))
        res[f"ssaa{ss}"] = {"psnr": p, "ssim": s, "lpips": l}
        print(f"  [evalfull ssaa={ss}] PSNR={p:.2f} SSIM={s:.4f} LPIPS={l:.4f} (200 frames)", flush=True)
    json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=2)
    print(json.dumps(res, indent=2), flush=True)


# ------------------------------------------------------------------------------ flicker
def orbit(c2w: np.ndarray, deg: float) -> np.ndarray:
    """Rotate the camera about the world z-axis through the origin (the ball's centre)."""
    a = math.radians(deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0, 0], [math.sin(a), math.cos(a), 0, 0],
                   [0, 0, 1, 0], [0, 0, 0, 1]])
    return Rz @ c2w


def flicker(args):
    """Frame-to-frame change over sweeps of tiny orbit steps, 2DGS vs the PoU disk model."""
    dev = "cuda"
    test_frames, K, W, H = cameras("test", dev)
    starts = [c for c, _ in test_frames[::20]]                      # 10 sweeps
    poses = [[orbit(c, k * args.step_deg) for k in range(args.nsteps + 1)] for c in starts]

    m = SurfaceSplats(args.n, dev)
    m.load(torch.load(os.path.join(args.out, "splats.pt"), map_location=dev))
    print(f"[flicker] draw order: {m.order}, SH degree {SH_DEGREE}", flush=True)
    renderers = {"2dgs": lambda c: render(m, c, K, W, H)}

    if args.pou:
        from kanshader.config import load_config
        from kanshader.eval import load_field
        from kanshader.scene import build_scene, make_render_fns
        cfg = load_config(os.path.join(args.pou, "config.yaml"))
        cfg.paths.scene_dir = DATA
        sc = build_scene(cfg, dev)
        load_field(torch.load(os.path.join(args.pou, "trained_field_best.pt"), map_location=dev),
                   sc.field, sc.shader, sc.env, dev, strict=True,
                   region_npy=os.path.join(args.pou, "adaptive_env.npy"))
        fns = make_render_fns(sc, cfg)
        renderers["pou"] = lambda c: fns.render(c, ssaa=1)

    # Interior-only metrics. The silhouette moves ~1 px per step for ANY model, and a mirror's
    # reflections legitimately slide, so the first difference mixes real motion with popping.
    # The temporal SECOND difference |I(k+1) - 2 I(k) + I(k-1)| is ~0 for smooth motion (sliding
    # reflections included) and spikes when the draw order flips; d2/d1 normalizes out how sharp
    # (and hence how fast-changing) each model's image is.
    # Occlusion edges (internal silhouettes) move sub-pixel per step for ANY model and would read
    # as pops. One mask per sweep, from the 2DGS depth, excludes them for EVERY model alike.
    with torch.no_grad():
        edge_masks = [torch.stack([occlusion_edges(render_depth(m, c, K, W, H)) for c in sweep]).any(0)
                      for sweep in poses]
    res = {}
    for name, fn in renderers.items():
        d1s, d2s, pops, ratio = [], [], [], []
        with torch.no_grad():
            for sweep, edges in zip(poses, edge_masks):
                seq = torch.stack([fn(c) for c in sweep])                          # [T,H,W,3]
                bgmask = (seq > 0.999) if WHITE else (seq < 0.001)                 # per-scene background
                bg = bgmask.all(-1).any(0).float()                                 # bg in ANY frame
                interior = (Fn.max_pool2d(bg[None, None], 9, 1, 4)[0, 0] < 0.5) & ~edges
                d1 = (seq[1:] - seq[:-1]).abs().amax(-1)[:, interior]
                d2 = (seq[2:] - 2 * seq[1:-1] + seq[:-2]).abs().amax(-1)[:, interior]
                d1s.append(float(d1.mean())); d2s.append(float(d2.mean()))
                pops.append(float((d2 > args.jump).float().mean()))
                ratio.append(float(d2.mean() / d1.mean().clamp_min(1e-12)))
        res[name] = {"interior_mean_d1": float(np.mean(d1s)), "interior_mean_d2": float(np.mean(d2s)),
                     f"interior_frac_d2>{args.jump}": float(np.mean(pops)), "d2_over_d1": float(np.mean(ratio))}
        print(f"[flicker] {name}: per {args.step_deg} deg step, interior px -> mean |d1| {np.mean(d1s):.5f}, "
              f"mean |d2| {np.mean(d2s):.5f}, d2/d1 {np.mean(ratio):.3f}, "
              f"pops (|d2| > {args.jump}) {100 * np.mean(pops):.4f}%", flush=True)
    json.dump({"step_deg": args.step_deg, "nsteps": args.nsteps, **res},
              open(os.path.join(args.out, f"flicker_{args.step_deg}deg.json"), "w"), indent=2)


def _viewer(m, dev, total_steps, port):
    """The repo's LiveViewer (viser), driven by the gsplat 2DGS renderer."""
    from types import SimpleNamespace

    from kanshader.config import ViewerConfig
    from kanshader.viewer import LiveViewer
    test_frames, K, W, H = cameras("test", dev)
    cams = SimpleNamespace(test=test_frames, H=H, W=W, focal=float(K[0, 0]))
    return LiveViewer(ViewerConfig(enabled=True, port=port), cams,
                      lambda c2w, ssaa=1: render(m, c2w, K, W, H, ssaa), total_steps)


def view(args):
    """Serve a trained surface-2DGS checkpoint in the browser until Ctrl-C."""
    dev = "cuda"
    m = SurfaceSplats(args.n, dev)
    m.load(torch.load(os.path.join(args.out, "splats.pt"), map_location=dev))
    v = _viewer(m, dev, 1, args.port)
    try:
        while True:
            v._render_clients(0, force=False)      # tick() gates on step deltas; render on camera moves
            time.sleep(0.01)
    except KeyboardInterrupt:
        v.close()


def export(args):
    """Write gsplat's trainer checkpoint format ({"splats": ...}, log scales, logit opacities) so
    gsplat's own examples/simple_viewer_2dgs.py can load the model."""
    st = torch.load(os.path.join(args.out, "splats.pt"), map_location="cpu")
    n = st["means"].shape[0]
    log_s = torch.cat([st["log_scale"], torch.full((n, 1), -30.0)], 1)   # normal axis ~ 0
    splats = {"means": st["means"], "quats": st["quats"], "scales": log_s,
              "opacities": torch.full((n,), 30.0),                        # sigmoid(30) == 1.0 (fp32)
              "sh0": st["sh0"], "shN": st["shN"]}
    path = os.path.join(args.out, "gsplat_ckpt.pt")
    torch.save({"step": 30_000, "splats": splats}, path)
    print(f"[export] {n:,} splats -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", default="output/ball_2dgs")
    t.add_argument("--n", type=int, default=1_000_000)
    t.add_argument("--steps", type=int, default=30_000)
    t.add_argument("--eps", type=float, default=0.0, help="random normal offset scale (0 = on surface)")
    t.add_argument("--viewer", action="store_true", help="live viser viewer during training")
    t.add_argument("--port", type=int, default=8080)
    v = sub.add_parser("view", help="serve a trained checkpoint in the browser")
    v.add_argument("--out", default="output/ball_2dgs")
    v.add_argument("--n", type=int, default=1_000_000)
    v.add_argument("--port", type=int, default=8080)
    x = sub.add_parser("export", help="write gsplat's {'splats': ...} checkpoint for its viewers")
    x.add_argument("--out", default="output/ball_2dgs")
    f = sub.add_parser("flicker")
    f.add_argument("--out", default="output/ball_2dgs")
    f.add_argument("--n", type=int, default=1_000_000)
    f.add_argument("--pou", default="output/ball_full", help="PoU run dir to compare ('' = skip)")
    f.add_argument("--step-deg", type=float, default=0.05)
    f.add_argument("--nsteps", type=int, default=20)
    f.add_argument("--jump", type=float, default=0.1, help="per-step change counted as a pop")
    t.add_argument("--order", choices=["depth", "fixed"], default="depth",
                   help="depth: gsplat's per-view centre-depth sort; fixed: one view-independent rank")
    t.add_argument("--alpha", choices=["soft", "hard"], default="soft",
                   help="soft: gsplat Gaussian alpha; hard: 0/1 disks of fixed radius (see top)")
    for p in (t, v, x, f):
        p.add_argument("--scene", default="ball", help="Shiny Blender scene name")
        p.add_argument("--sh-degree", type=int, default=3, help="0 = diffuse colour per splat")
    a = ap.parse_args()
    global SH_DEGREE
    SH_DEGREE = a.sh_degree
    set_scene(a.scene)
    {"train": train, "flicker": flicker, "view": view, "export": export}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
