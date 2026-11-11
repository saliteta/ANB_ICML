"""Manifold NanoGS: training-free merging of the on-surface disk field.

A port of NanoGS (https://github.com/saliteta/NanoGS) from free 3D Gaussians to this repo's
2D Gaussians welded to a mesh. The greedy structure is NanoGS's, unchanged: candidate edges ->
symmetric merge cost -> sort -> greedily take disjoint pairs -> moment-match each pair -> repeat
until the target count. What changes is WHERE distances live. A disk is a 2D Gaussian on a
2-manifold, so every geometric quantity is intrinsic:

  * Neighbours are found by a geodesic search over the mesh, not a Euclidean kNN. From each
    disk's host face the search walks the face-adjacency graph, UNFOLDING every face it
    reaches into the source disk's tangent plane (each new face is hinged flat about the edge
    it shares with the face it was reached from). Distances are measured in that unfolded
    chart, which is the log map along the unfolded strip: exact on developable pieces, correct
    across creases, and -- unlike a Euclidean kNN -- it can never pair two disks on opposite
    sides of a thin wall, because the walk only crosses shared edges.
  * The merge cost is NanoGS's KL(two-component mixture || moment-matched Gaussian), in 2D
    (k = 2) inside that chart, plus an appearance term on the renderer's per-disk features
    (diffuse RGB after the sigmoid, the material gate) in place of NanoGS's SH L2.
  * The merged disk is moment-matched in the chart and mapped back onto the surface with the
    same unfolding (exp map): the unfolded face containing the merged centre becomes its host
    face, with exact barycentric coordinates and its in-plane angle re-expressed in that face's
    frame. The result is an ordinary layout the renderer loads directly.

Disks carry no opacity (the renderer blends UNNORMALIZED kernels exp(-q) and divides by their
sum), so a disk's mixture mass is its kernel integral 2*pi*s1*s2 -- NanoGS's
(2*pi)^(k/2) * alpha * prod(s) with alpha = 1 and k = 2. Features merge under the renderer's
own blend conventions: diffuse is averaged AFTER the sigmoid, the material logit BEFORE it.

The mesh adjacency is POSITION-welded (the render mesh is attribute-welded, so uv seams and
hard normal creases would otherwise cut the surface into islands the search could not cross).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numba as nb
import numpy as np
import torch

from kanshader.constants import BARY_CLIP, PARTGRAPH_WELD_DECIMALS


@dataclass
class SimplifyParams:
    ratio: float = 0.5           # fraction of disks to keep
    k: int = 16                  # geodesic neighbours per disk (NanoGS --k)
    merge_cap: float = 0.5       # max merges per pass, as a fraction of the ORIGINAL count
    lam_geo: float = 1.0         # KL term weight (NanoGS --lam_geo)
    lam_app: float = 1.0         # appearance term weight (NanoGS --lam_sh)
    radius_mult: float = 3.0     # geodesic search radius, in units of the current disk spacing
    max_faces: int = 4096        # hard cap on faces unfolded per search
    n_mc: int = 1                # MC samples for E_p[log p] (NanoGS default)
    seed: int = 0
    # Conserve kernel MASS through every merge via a per-disk amplitude a (kernel a*exp(-q)).
    # The renderer is a NORMALIZED PoU of unnormalized kernels, so a disk's say in the blend is
    # its mass 2*pi*a*s1*s2; a merged disk reset to a=1 keeps only 2*pi*S1*S2, which is ~0.7x
    # of the pair for typical overlap, so repeatedly merged regions get out-voted by unmerged
    # neighbours. (NanoGS's alpha union a_i+a_j-a_i*a_j is the alpha-COMPOSITING analogue and
    # degenerates to 1 here.) False reproduces the original amplitude-free merge.
    keep_mass: bool = True


# ---------------------------------------------------------------------------------------------
# mesh: position-welded face adjacency
# ---------------------------------------------------------------------------------------------
def face_adjacency(verts: np.ndarray, faces: np.ndarray,
                   decimals: int = PARTGRAPH_WELD_DECIMALS):
    """Edge adjacency of `faces` over POSITION-welded vertices.

    Returns (fw [F,3] welded vertex ids, indptr [F+1], nbr [nnz]) where nbr[indptr[f]:indptr[f+1]]
    are the faces sharing an edge with f (all of them, so non-manifold edges are kept).
    """
    _, inv = np.unique(np.round(verts.astype(np.float64), decimals), axis=0, return_inverse=True)
    fw = np.asarray(inv).reshape(-1)[faces].astype(np.int64)
    F = len(faces)
    e = np.concatenate([fw[:, [0, 1]], fw[:, [1, 2]], fw[:, [2, 0]]])
    e.sort(axis=1)
    f_of_e = np.tile(np.arange(F, dtype=np.int64), 3)
    key = e[:, 0] * (int(fw.max()) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    key, f_of_e = key[order], f_of_e[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]
    a, b = _edge_pairs(starts, ends, f_of_e)
    a, b = np.concatenate([a, b]), np.concatenate([b, a])
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    indptr = np.zeros(F + 1, np.int64)
    np.add.at(indptr, a + 1, 1)
    return fw, np.cumsum(indptr), b


@nb.njit(cache=True)
def _edge_pairs(starts, ends, f_of_e):
    n = 0
    for s, t in zip(starts, ends):
        n += (t - s) * (t - s - 1) // 2
    a = np.empty(n, np.int64)
    b = np.empty(n, np.int64)
    m = 0
    for s, t in zip(starts, ends):
        for x in range(s, t):
            for y in range(x + 1, t):
                if f_of_e[x] != f_of_e[y]:
                    a[m] = f_of_e[x]
                    b[m] = f_of_e[y]
                    m += 1
    return a[:m], b[:m]


# ---------------------------------------------------------------------------------------------
# the unfolding geodesic search (numba)
# ---------------------------------------------------------------------------------------------
@nb.njit(cache=True, inline="always")
def _cross2(ax, ay, bx, by):
    return ax * by - ay * bx


@nb.njit(cache=True)
def _unfold_search(src_face, src_bary, V, faces, fw, indptr, nbr, t1f, t2f,
                   radius, max_faces, U, fid, stamp, slot, tag):
    """Unfold faces around `src_face` into the source chart, nearest (by unfolded centroid) first.

    The chart has its origin at the source point and axes = the source face's (t1, t2) frame.
    Fills U[s] (3 unfolded corners, in the face's own vertex order) and fid[s] for s < return
    value; stamp/slot[f] map a mesh face to its slot for this search (tag = unique search id).
    """
    f0 = src_face
    x0 = np.zeros(3)
    for c in range(3):
        for d in range(3):
            x0[d] += src_bary[c] * V[faces[f0, c], d]
    for c in range(3):
        p = V[faces[f0, c]] - x0
        U[0, c, 0] = p[0] * t1f[f0, 0] + p[1] * t1f[f0, 1] + p[2] * t1f[f0, 2]
        U[0, c, 1] = p[0] * t2f[f0, 0] + p[1] * t2f[f0, 1] + p[2] * t2f[f0, 2]
    fid[0] = f0
    stamp[f0] = tag
    slot[f0] = 0
    n = 1
    heap = [(0.0, 0)]
    order = 0
    while len(heap) > 0:
        d, s = _heappop(heap)
        if d > radius:
            break
        f = fid[s]
        for q in range(indptr[f], indptr[f + 1]):
            g = nbr[q]
            if stamp[g] == tag or n >= max_faces:
                continue
            # shared edge (welded ids) between f and g; c = g's third corner
            ia = -1
            ib = -1
            ic = -1
            for cg in range(3):
                w = fw[g, cg]
                hit = -1
                for cf in range(3):
                    if fw[f, cf] == w:
                        hit = cf
                if hit < 0:
                    ic = cg
                elif ia < 0:
                    ia = cg
                else:
                    ib = cg
            if ia < 0 or ib < 0 or ic < 0:
                continue
            # 2D positions of the shared corners, taken from f's unfolding
            fa = -1
            fb = -1
            ff = -1
            for cf in range(3):
                if fw[f, cf] == fw[g, ia]:
                    fa = cf
                elif fw[f, cf] == fw[g, ib]:
                    fb = cf
                else:
                    ff = cf
            if fa < 0 or fb < 0 or ff < 0:
                continue
            Ax, Ay = U[s, fa, 0], U[s, fa, 1]
            Bx, By = U[s, fb, 0], U[s, fb, 1]
            ex, ey = Bx - Ax, By - Ay
            L = math.sqrt(ex * ex + ey * ey)
            if L < 1e-20:
                continue
            ux, uy = ex / L, ey / L
            pa = V[faces[g, ic]] - V[faces[g, ia]]
            pb = V[faces[g, ic]] - V[faces[g, ib]]
            la2 = pa[0] * pa[0] + pa[1] * pa[1] + pa[2] * pa[2]
            lb2 = pb[0] * pb[0] + pb[1] * pb[1] + pb[2] * pb[2]
            xa = (la2 - lb2 + L * L) / (2.0 * L)
            ya = math.sqrt(max(la2 - xa * xa, 0.0))
            # put c on the opposite side of the hinge from f's third corner
            side = _cross2(ux, uy, U[s, ff, 0] - Ax, U[s, ff, 1] - Ay)
            if side > 0:
                ya = -ya
            m = n
            U[m, ia, 0], U[m, ia, 1] = Ax, Ay
            U[m, ib, 0], U[m, ib, 1] = Bx, By
            U[m, ic, 0] = Ax + xa * ux - ya * uy
            U[m, ic, 1] = Ay + xa * uy + ya * ux
            fid[m] = g
            stamp[g] = tag
            slot[g] = m
            n += 1
            cx = (U[m, 0, 0] + U[m, 1, 0] + U[m, 2, 0]) / 3.0
            cy = (U[m, 0, 1] + U[m, 1, 1] + U[m, 2, 1]) / 3.0
            _heappush(heap, (math.sqrt(cx * cx + cy * cy), m))
        order += 1
    return n


@nb.njit(cache=True)
def _heappush(h, item):
    h.append(item)
    i = len(h) - 1
    while i > 0:
        p = (i - 1) >> 1
        if h[p][0] <= h[i][0]:
            break
        h[p], h[i] = h[i], h[p]
        i = p


@nb.njit(cache=True)
def _heappop(h):
    top = h[0]
    last = h.pop()
    if len(h) > 0:
        h[0] = last
        i = 0
        n = len(h)
        while True:
            l = 2 * i + 1
            r = l + 1
            m = i
            if l < n and h[l][0] < h[m][0]:
                m = l
            if r < n and h[r][0] < h[m][0]:
                m = r
            if m == i:
                break
            h[m], h[i] = h[i], h[m]
            i = m
    return top


@nb.njit(cache=True, inline="always")
def _face_axes(U, s):
    """Chart images of the face's t1 (unit, along corner0->corner1) and signed t2."""
    ex = U[s, 1, 0] - U[s, 0, 0]
    ey = U[s, 1, 1] - U[s, 0, 1]
    L = math.sqrt(ex * ex + ey * ey) + 1e-30
    ax, ay = ex / L, ey / L
    area = _cross2(ex, ey, U[s, 2, 0] - U[s, 0, 0], U[s, 2, 1] - U[s, 0, 1])
    sg = 1.0 if area >= 0 else -1.0           # unfolding preserved (+) or flipped (-) orientation
    return ax, ay, -sg * ay, sg * ax


@nb.njit(parallel=True, cache=True)
def geodesic_neighbors(host, bary, theta, face_ptr, face_disks, V, faces, fw, indptr, nbr,
                       t1f, t2f, radius, k, max_faces):
    """For every disk: its k geodesically nearest disks, their centres in the source chart and
    their first-axis angle in the source chart.

    Returns (nb_idx [N,k] (-1 = none), nb_xy [N,k,2], nb_ang [N,k]).
    """
    N = host.shape[0]
    F = faces.shape[0]
    T = nb.get_num_threads()
    out_j = -np.ones((N, k), np.int64)
    out_xy = np.zeros((N, k, 2))
    out_ang = np.zeros((N, k))
    stamps = np.full((T, F), -1, np.int64)
    slots = np.zeros((T, F), np.int32)
    chunk = (N + T - 1) // T
    for t in nb.prange(T):
        U = np.empty((max_faces, 3, 2))
        fid = np.empty(max_faces, np.int64)
        bd = np.empty(k)
        for i in range(t * chunk, min(N, (t + 1) * chunk)):
            n = _unfold_search(host[i], bary[i], V, faces, fw, indptr, nbr, t1f, t2f,
                               radius, max_faces, U, fid, stamps[t], slots[t], i)
            cnt = 0
            for s in range(n):
                g = fid[s]
                ax, ay, bx, by = _face_axes(U, s)
                for q in range(face_ptr[g], face_ptr[g + 1]):
                    j = face_disks[q]
                    if j == i:
                        continue
                    px = bary[j, 0] * U[s, 0, 0] + bary[j, 1] * U[s, 1, 0] + bary[j, 2] * U[s, 2, 0]
                    py = bary[j, 0] * U[s, 0, 1] + bary[j, 1] * U[s, 1, 1] + bary[j, 2] * U[s, 2, 1]
                    d = math.sqrt(px * px + py * py)
                    if cnt == k and d >= bd[k - 1]:
                        continue
                    # insertion into the sorted top-k
                    p = cnt if cnt < k else k - 1
                    while p > 0 and bd[p - 1] > d:
                        if p < k:
                            bd[p] = bd[p - 1]
                            out_j[i, p] = out_j[i, p - 1]
                            out_xy[i, p, 0] = out_xy[i, p - 1, 0]
                            out_xy[i, p, 1] = out_xy[i, p - 1, 1]
                            out_ang[i, p] = out_ang[i, p - 1]
                        p -= 1
                    bd[p] = d
                    out_j[i, p] = j
                    out_xy[i, p, 0] = px
                    out_xy[i, p, 1] = py
                    c, sn = math.cos(theta[j]), math.sin(theta[j])
                    out_ang[i, p] = math.atan2(c * ay + sn * by, c * ax + sn * bx)
                    if cnt < k:
                        cnt += 1
    return out_j, out_xy, out_ang


@nb.njit(parallel=True, cache=True)
def exp_map(src, host, bary, target_xy, target_ang, V, faces, fw, indptr, nbr, t1f, t2f,
            radius, max_faces):
    """Map chart points (and chart angles) of source disks back onto the surface.

    Returns (face [P], bary [P,3], theta [P]) -- theta is in the returned face's own frame.
    The containing unfolded face wins; if none contains the point, the closest one is used
    with its barycentrics clipped onto the triangle.
    """
    P = src.shape[0]
    F = faces.shape[0]
    T = nb.get_num_threads()
    o_face = np.empty(P, np.int64)
    o_bary = np.empty((P, 3))
    o_theta = np.empty(P)
    stamps = np.full((T, F), -1, np.int64)
    slots = np.zeros((T, F), np.int32)
    chunk = (P + T - 1) // T
    for t in nb.prange(T):
        U = np.empty((max_faces, 3, 2))
        fid = np.empty(max_faces, np.int64)
        for p in range(t * chunk, min(P, (t + 1) * chunk)):
            i = src[p]
            n = _unfold_search(host[i], bary[i], V, faces, fw, indptr, nbr, t1f, t2f,
                               radius, max_faces, U, fid, stamps[t], slots[t], p)
            X, Y = target_xy[p, 0], target_xy[p, 1]
            best_s = 0
            best_err = 1e300
            bb = np.zeros(3)
            for s in range(n):
                x0, y0 = U[s, 0, 0], U[s, 0, 1]
                e1x, e1y = U[s, 1, 0] - x0, U[s, 1, 1] - y0
                e2x, e2y = U[s, 2, 0] - x0, U[s, 2, 1] - y0
                den = _cross2(e1x, e1y, e2x, e2y)
                if abs(den) < 1e-30:
                    continue
                b1 = _cross2(X - x0, Y - y0, e2x, e2y) / den
                b2 = _cross2(e1x, e1y, X - x0, Y - y0) / den
                b0 = 1.0 - b1 - b2
                err = max(0.0, -b0) + max(0.0, -b1) + max(0.0, -b2)
                if err < best_err:
                    best_err = err
                    best_s = s
                    bb[0], bb[1], bb[2] = b0, b1, b2
                    if err == 0.0:
                        break
            for c in range(3):
                bb[c] = max(bb[c], 0.0)
            tot = bb[0] + bb[1] + bb[2]
            for c in range(3):
                o_bary[p, c] = bb[c] / tot
            o_face[p] = fid[best_s]
            ax, ay, bx, by = _face_axes(U, best_s)
            ex, ey = math.cos(target_ang[p]), math.sin(target_ang[p])
            o_theta[p] = math.atan2(ex * bx + ey * by, ex * ax + ey * ay)
    return o_face, o_bary, o_theta


@nb.njit(cache=True)
def greedy_pairs(u, v, order, N, P):
    """NanoGS greedy matching: walk edges by ascending cost, take disjoint pairs, stop at P."""
    used = np.zeros(N, np.bool_)
    out = np.empty((min(P, N // 2), 2), np.int64)
    m = 0
    for e in order:
        a, b = u[e], v[e]
        if used[a] or used[b]:
            continue
        used[a] = True
        used[b] = True
        out[m, 0] = e
        m += 1
        if m >= out.shape[0]:
            break
    return out[:m, 0]


# ---------------------------------------------------------------------------------------------
# 2D Gaussian algebra (torch, batched)
# ---------------------------------------------------------------------------------------------
def _cov2(ang: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """[B] angle of axis 1, [B,2] radii -> [B,2,2] covariance R diag(s^2) R^T."""
    c, sn = torch.cos(ang), torch.sin(ang)
    R = torch.stack([torch.stack([c, -sn], -1), torch.stack([sn, c], -1)], -2)
    return R @ torch.diag_embed(s * s) @ R.transpose(1, 2)


def _moments(mu_j, S_i, S_j, w_i, w_j):
    """Moment-match {(0, S_i, w_i), (mu_j, S_j, w_j)} (disk i sits at the chart origin)."""
    W = (w_i + w_j).clamp_min(1e-30)
    pi = (w_i / W).clamp(1e-12, 1 - 1e-12)
    mu = (1 - pi)[:, None] * mu_j
    di, dj = -mu, mu_j - mu
    S = (pi[:, None, None] * (S_i + di[:, :, None] * di[:, None, :])
         + (1 - pi)[:, None, None] * (S_j + dj[:, :, None] * dj[:, None, :]))
    S = 0.5 * (S + S.transpose(1, 2))
    return mu, S, pi


# Closed-form symmetric 2x2 algebra. Exact, and it avoids cuSOLVER's batched solvers, which
# fail ("device not ready") on ~1e6-batch 2x2 problems under CUDA 13.
def _sym(S):
    return S[:, 0, 0], S[:, 0, 1], S[:, 1, 1]


def _det2(S):
    a, b, c = _sym(S)
    return a * c - b * b


def _inv2(S):
    a, b, c = _sym(S)
    d = a * c - b * b
    return torch.stack([torch.stack([c, -b], -1), torch.stack([-b, a], -1)], -2) / d[:, None, None]


def _chol2(S):
    a, b, c = _sym(S)
    l00 = a.sqrt()
    l10 = b / l00
    l11 = (c - l10 * l10).clamp_min(0).sqrt()
    z = torch.zeros_like(a)
    return torch.stack([torch.stack([l00, z], -1), torch.stack([l10, l11], -1)], -2)


def _eig2(S):
    """-> (major, minor) eigenvalues and the major axis angle."""
    a, b, c = _sym(S)
    m = 0.5 * (a + c)
    r = torch.sqrt((0.5 * (a - c)) ** 2 + b * b)
    return m + r, m - r, 0.5 * torch.atan2(2 * b, a - c)


def _logpdf2(x, mu, S_inv, logdet):
    d = x - mu[:, None, :]
    q = torch.einsum("bsi,bij,bsj->bs", d, S_inv, d)
    return -0.5 * (2 * math.log(2 * math.pi) + logdet[:, None] + q)


def merge_cost(xy, S_i, S_j, w_i, w_j, app_i, app_j, sp: SimplifyParams, eps: float):
    """NanoGS full_cost_pairs in 2D: lam_geo * KL(mixture || merged) + lam_app * ||app||^2."""
    B = xy.shape[0]
    I = torch.eye(2, device=xy.device, dtype=xy.dtype)
    S_i = S_i + eps * I
    S_j = S_j + eps * I
    mu_m, S_m, pi = _moments(xy, S_i, S_j, w_i, w_j)
    logdet_m = torch.log(_det2(S_m + eps * I))
    E_neglogq = 0.5 * (2 * math.log(2 * math.pi) + logdet_m + 2.0)

    g = torch.Generator(device="cpu").manual_seed(sp.seed)
    Z = torch.randn(sp.n_mc, 2, generator=g).to(xy)                     # shared across pairs
    Li, Lj = _chol2(S_i), _chol2(S_j)
    x_i = (Z[None] @ Li.transpose(1, 2))                                  # [B,S,2], mu_i = 0
    x_j = xy[:, None, :] + Z[None] @ Lj.transpose(1, 2)
    Si_inv, Sj_inv = _inv2(S_i), _inv2(S_j)
    ld_i, ld_j = torch.log(_det2(S_i)), torch.log(_det2(S_j))
    zero = torch.zeros_like(xy)
    lpi, lpj = torch.log(pi)[:, None], torch.log1p(-pi)[:, None]

    def logp(x):
        return torch.logaddexp(lpi + _logpdf2(x, zero, Si_inv, ld_i),
                               lpj + _logpdf2(x, xy, Sj_inv, ld_j)).mean(1)

    E_logp = pi * logp(x_i) + (1 - pi) * logp(x_j)
    geo = E_logp + E_neglogq
    app = ((app_i - app_j) ** 2).sum(1)
    return sp.lam_geo * geo + sp.lam_app * app


# ---------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------
def simplify_field(verts, faces, face_t1, face_t2, total_area, host, bary, theta, log_scale,
                   diffuse_logit, refl_logit, sp: SimplifyParams, dev: str = "cuda",
                   log_amp=None):
    """Merge disks until round(N0 * ratio) remain. All inputs/outputs are numpy.

    host [N] subdivided face, bary [N,3] (softmax of bary_logit), theta [N] (face frame),
    log_scale [N,2], diffuse_logit [N,3], refl_logit [N,1].
    log_amp [N] optional per-disk log amplitude (absent = 0, i.e. a = 1).
    Returns the same six arrays for the merged field, plus log_amp [N'] (float32).
    """
    V = np.ascontiguousarray(verts, np.float64)
    faces = np.ascontiguousarray(faces, np.int64)
    t1f = np.ascontiguousarray(face_t1, np.float64)
    t2f = np.ascontiguousarray(face_t2, np.float64)
    t0 = time.time()
    fw, indptr, nbr = face_adjacency(V, faces)
    print(f"[simplify] face adjacency: {len(faces):,} faces, {len(nbr):,} directed edges "
          f"({time.time() - t0:.1f}s)", flush=True)

    host = host.astype(np.int64)
    bary = bary.astype(np.float64)
    theta = theta.astype(np.float64)
    scale = np.exp(log_scale.astype(np.float64))
    diff = 1.0 / (1.0 + np.exp(-diffuse_logit.astype(np.float64)))     # blend space: sigmoid
    refl = refl_logit.astype(np.float64)                                # blend space: logit
    amp = (np.ones(len(host)) if log_amp is None
           else np.exp(np.asarray(log_amp, np.float64).reshape(-1)))
    N0 = len(host)
    target = max(int(math.ceil(N0 * sp.ratio)), 1)
    p_cap = max(1, int(sp.merge_cap * N0))
    F = len(faces)
    eps = float((scale.min() * 1e-3) ** 2)

    it = 0
    while len(host) > target:
        N = len(host)
        tp = time.time()
        radius = sp.radius_mult * math.sqrt(total_area / N)
        order = np.argsort(host, kind="stable")
        face_ptr = np.zeros(F + 1, np.int64)
        np.add.at(face_ptr, host + 1, 1)
        face_ptr = np.cumsum(face_ptr)
        nb_j, nb_xy, nb_ang = geodesic_neighbors(host, bary, theta, face_ptr, order, V, faces,
                                                 fw, indptr, nbr, t1f, t2f, radius, sp.k,
                                                 sp.max_faces)
        # directed candidate edges -> undirected, keeping the chart of the smaller index
        ii = np.repeat(np.arange(N), sp.k)
        jj = nb_j.reshape(-1)
        ok = jj >= 0
        ii, jj = ii[ok], jj[ok]
        xy = nb_xy.reshape(-1, 2)[ok]
        ang_j = nb_ang.reshape(-1)[ok]
        key = np.minimum(ii, jj) * N + np.maximum(ii, jj)
        pref = (ii > jj).astype(np.int64)                  # 0 = found from the smaller index
        o = np.lexsort((pref, key))
        first = np.r_[True, key[o][1:] != key[o][:-1]]
        sel = o[first]
        ii, jj, xy, ang_j = ii[sel], jj[sel], xy[sel], ang_j[sel]

        # costs on the GPU, in edge blocks
        tt = lambda a: torch.as_tensor(a, device=dev, dtype=torch.float64)
        E = len(ii)
        cost = np.empty(E)
        for a in range(0, E, 1_000_000):
            b = min(E, a + 1_000_000)
            i_, j_ = ii[a:b], jj[a:b]
            S_i = _cov2(tt(theta[i_]), tt(scale[i_]))
            S_j = _cov2(tt(ang_j[a:b]), tt(scale[j_]))
            w_i = tt(2 * np.pi * amp[i_] * scale[i_].prod(1))
            w_j = tt(2 * np.pi * amp[j_] * scale[j_].prod(1))
            app_i = tt(np.concatenate([diff[i_], 1 / (1 + np.exp(-refl[i_]))], 1))
            app_j = tt(np.concatenate([diff[j_], 1 / (1 + np.exp(-refl[j_]))], 1))
            cost[a:b] = merge_cost(tt(xy[a:b]), S_i, S_j, w_i, w_j, app_i, app_j, sp,
                                   eps).cpu().numpy()

        need = N - target
        P = min(need, p_cap)
        valid = np.flatnonzero(np.isfinite(cost))
        eorder = valid[np.argsort(cost[valid], kind="mergesort")]
        pe = greedy_pairs(ii, jj, eorder, N, P)
        pi_, pj_ = ii[pe], jj[pe]

        # moment matching in the chart of pi_ (it sits at the origin)
        S_i = _cov2(tt(theta[pi_]), tt(scale[pi_]))
        S_j = _cov2(tt(ang_j[pe]), tt(scale[pj_]))
        w_i = tt(2 * np.pi * amp[pi_] * scale[pi_].prod(1))
        w_j = tt(2 * np.pi * amp[pj_] * scale[pj_].prod(1))
        mu, S, pw = _moments(tt(xy[pe]), S_i, S_j, w_i, w_j)
        l_major, l_minor, ang = _eig2(S)
        new_scale_t = torch.stack([l_major, l_minor], 1).clamp_min(1e-30).sqrt()
        if sp.keep_mass:      # a_m * 2*pi*S1*S2 == w_i + w_j
            new_amp = ((w_i + w_j) / (2 * math.pi * new_scale_t.prod(1))).cpu().numpy()
        else:
            new_amp = np.ones(len(pe))
        new_scale = new_scale_t.cpu().numpy()
        new_ang = ang.cpu().numpy()
        pw = pw.cpu().numpy()[:, None]
        new_diff = pw * diff[pi_] + (1 - pw) * diff[pj_]
        new_refl = pw * refl[pi_] + (1 - pw) * refl[pj_]
        mf, mb, mt = exp_map(pi_, host, bary, mu.cpu().numpy(), new_ang, V, faces, fw, indptr,
                             nbr, t1f, t2f, radius, sp.max_faces)

        keep = np.ones(N, bool)
        keep[pi_] = False
        keep[pj_] = False
        host = np.concatenate([host[keep], mf])
        bary = np.concatenate([bary[keep], mb])
        theta = np.concatenate([theta[keep], mt])
        scale = np.concatenate([scale[keep], new_scale])
        diff = np.concatenate([diff[keep], new_diff])
        refl = np.concatenate([refl[keep], new_refl])
        amp = np.concatenate([amp[keep], new_amp])
        it += 1
        print(f"[simplify] pass {it}: {N:,} -> {len(host):,} disks  (edges {E:,}, "
              f"pairs {len(pe):,}, need {need:,}, radius {radius:.5f})  {time.time() - tp:.1f}s",
              flush=True)
        if len(pe) == 0:
            print("[simplify] no mergeable pairs left; stopping early", flush=True)
            break

    diff = np.clip(diff, 1e-6, 1 - 1e-6)
    bary = np.clip(bary, BARY_CLIP, None)
    bary /= bary.sum(1, keepdims=True)
    return (host, bary, theta.astype(np.float32), np.log(scale).astype(np.float32),
            np.log(diff / (1 - diff)).astype(np.float32), refl.astype(np.float32),
            np.log(amp).astype(np.float32))
