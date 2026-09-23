"""Geometry front end: load -> weld -> bake-if-missing -> tessellate -> normalize.

`prepare_mesh` is the ONLY mesh builder in the repo. Training, evaluation and any offline
tool must all go through it, because the disk field's rng(0) sampling is seeded by the face
array it produces: two builders that disagree by a single face silently mismatch a
checkpoint against its field.

Everything here is numpy/CPU and runs once at startup; nothing in this module is ever
wrapped in torch.compile.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass

import numpy as np

from kanshader.constants import (
    AUTHORED_NORMALS_WIN,
    MAX_FACE_SIGMA,
    MESH_BBOX_DIAG_WARN_RANGE,
    NORMAL_EPS,
    NORMAL_WELD_DECIMALS,
    SUBDIV_MAX_ITER,
    TESSELLATE,
    WELD_ALWAYS,
)
from kanshader.data.ply import load_ply


@dataclass
class Mesh:
    """The tessellated surface every other subsystem is indexed against.

    verts     [V,3] float64 before tessellation, float32 after (the tessellator casts).
    faces     [F,3] int64, in the fan-triangulation order load_ply produced -- LOAD-BEARING:
              the CoACD part graphs and adaptive_env.npy are keyed positionally by it.
    uv        [V,2] float32 or None (v measured from the BOTTOM, see the albedo fetch).
    vnorm_in  [V,3] per-vertex shading normals, possibly NON-unit (authored normals are not
              renormalized until after tessellation -- midpoint averaging is length-weighted).
    face_orig [F] int64, subdivided face -> ORIGINAL (pre-subdivision) face id.
    vcol      [V,3] uint8 0-255 from the PLY, float32 0-255 after tessellation, or None.
    """

    verts: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None
    vnorm_in: np.ndarray | None
    face_orig: np.ndarray
    vcol: np.ndarray | None = None


def surface_area(verts: np.ndarray, faces: np.ndarray) -> float:
    """Total triangle area, accumulated in float64 (it seeds the tessellation criterion)."""
    v = verts.astype(np.float64, copy=False)
    cross = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    return float((0.5 * np.linalg.norm(cross, axis=1)).sum())


def weld_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray | None,
    vnorm: np.ndarray | None,
    vcol: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Attribute-EXACT vertex dedup. Face count and face ORDER are preserved.

    The key concatenates every present attribute unrounded, so this is pure duplicate
    removal: it can never shift a position and can never merge two corners that disagree on
    uv or on normal (hard creases and uv seams survive untouched). It is a verified bit-exact
    no-op on the shipped meshes (toaster 11192 -> 11192, car_welded 77460 -> 77460) and it is
    what makes training on an unwelded triangle soup (car.ply: 417,228 verts = 3x139,076)
    impossible by accident.

    Note np.unique sorts lexicographically, so the welded vertex ORDER is not the file order
    even when nothing merges -- that is inert (every consumer reads per-face corner attributes
    or order-invariant reductions).
    """
    cols = [verts.astype(np.float64, copy=False)]
    if uv is not None:
        cols.append(uv.astype(np.float64, copy=False))
    if vnorm is not None:
        cols.append(vnorm.astype(np.float64, copy=False))
    if vcol is not None:
        cols.append(vcol.astype(np.float64, copy=False))
    key = np.concatenate(cols, axis=1)

    _, newidx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)  # numpy >=2.0 may hand back a column vector here

    out_verts = verts[newidx]
    out_uv = uv[newidx] if uv is not None else None
    out_vnorm = vnorm[newidx] if vnorm is not None else None
    out_vcol = vcol[newidx] if vcol is not None else None
    out_faces = inv[faces].astype(np.int64, copy=False)
    return out_verts, out_faces, out_uv, out_vnorm, out_vcol


def bake_vertex_normals(
    verts: np.ndarray, faces: np.ndarray, weld_decimals: int = NORMAL_WELD_DECIMALS
) -> np.ndarray:
    """Angle-weighted smooth normals accumulated over WELDED POSITION GROUPS.

    Used ONLY when the PLY ships no nx/ny/nz. Accumulating over position groups (rather than
    raw indices) is the fix that produced car_welded.ply: on an unwelded soup every vertex
    belongs to exactly one face, so the "vertex" normal degenerates to the face normal and
    reflections go faceted. Angle weighting (interior angle at the corner, not facet area) is
    what smooth shading means in a DCC and is what the reported runs used.

    Returns float64 [V,3]; degenerate groups stay exactly (0,0,0) under the NORMAL_EPS guard.
    """
    v = verts.astype(np.float64, copy=False)
    f = faces
    _, pgrp = np.unique(np.round(v, weld_decimals), axis=0, return_inverse=True)
    pgrp = np.asarray(pgrp).reshape(-1)
    n_groups = int(pgrp.max()) + 1

    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), NORMAL_EPS)

    nrm = np.zeros((n_groups, 3), np.float64)
    for ia, ib, ic in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        e1 = v[f[:, ib]] - v[f[:, ia]]
        e1 = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), NORMAL_EPS)
        e2 = v[f[:, ic]] - v[f[:, ia]]
        e2 = e2 / np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), NORMAL_EPS)
        ang = np.arccos(np.clip((e1 * e2).sum(1), -1, 1))  # interior angle at corner ia
        np.add.at(nrm, pgrp[f[:, ia]], fn * ang[:, None])
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), NORMAL_EPS)
    return nrm[pgrp]  # scatter back to every coincident copy


def _subdivide_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray | None,
    max_edge: float,
    norms: np.ndarray | None = None,
    cols: np.ndarray | None = None,
    max_iter: int = SUBDIV_MAX_ITER,
):
    """Selective midpoint 1->4 until every face's longest edge <= max_edge.

    Ported verbatim. Three details are load-bearing and must not be "optimized":
      * the split test is the STRICT `>` on float64 edge lengths,
      * the midpoint cache key is the SORTED vertex pair, so neighbouring faces share the
        inserted vertex (otherwise the mesh cracks),
      * split faces are expanded IN PLACE, in face order, as exactly
        [[a,ab,ca],[ab,b,bc],[ca,bc,c],[ab,bc,ca]] -- face order seeds the rng(0) disk
        sampling and indexes face_orig -> CoACD parts.
    Attributes (uv / normal / colour) are plain endpoint averages; normals are NOT
    renormalized here. The resulting T-junctions are intentional and harmless: the midpoint
    is collinear and every attribute equals the neighbour's linear interpolation there.
    """
    V = verts.astype(np.float64).tolist()
    U = uv.astype(np.float64).tolist() if uv is not None else None
    Nl = norms.astype(np.float64).tolist() if norms is not None else None
    Cl = cols.astype(np.float64).tolist() if cols is not None else None
    F = [list(map(int, t)) for t in faces]
    orig = list(range(len(F)))  # subdivided face -> original face id

    for _ in range(max_iter):
        Va = np.asarray(V)
        Fa = np.asarray(F)
        e = np.maximum.reduce([
            np.linalg.norm(Va[Fa[:, 0]] - Va[Fa[:, 1]], axis=1),
            np.linalg.norm(Va[Fa[:, 1]] - Va[Fa[:, 2]], axis=1),
            np.linalg.norm(Va[Fa[:, 2]] - Va[Fa[:, 0]], axis=1),
        ])
        split = e > max_edge
        if not split.any():
            break
        mid: dict[tuple[int, int], int] = {}  # fresh per iteration, keyed by the sorted pair

        def gm(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key not in mid:
                mid[key] = len(V)
                V.append([(V[a][k] + V[b][k]) * 0.5 for k in range(3)])
                if U is not None:
                    U.append([(U[a][k] + U[b][k]) * 0.5 for k in range(len(U[a]))])
                if Nl is not None:
                    Nl.append([(Nl[a][k] + Nl[b][k]) * 0.5 for k in range(3)])
                if Cl is not None:
                    Cl.append([(Cl[a][k] + Cl[b][k]) * 0.5 for k in range(3)])
            return mid[key]

        nf: list[list[int]] = []
        norig: list[int] = []
        for fidx, (a, b, c) in enumerate(F):
            if not split[fidx]:
                nf.append([a, b, c])
                norig.append(orig[fidx])
                continue
            ab, bc, ca = gm(a, b), gm(b, c), gm(c, a)
            nf += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
            norig += [orig[fidx]] * 4
        F = nf
        orig = norig

    return (
        np.asarray(V, np.float32),
        np.asarray(F, np.int64),
        np.asarray(U, np.float32) if U is not None else None,
        np.asarray(Nl, np.float32) if Nl is not None else None,
        np.asarray(Cl, np.float32) if Cl is not None else None,
        np.asarray(orig, np.int64),
    )


def subdivide_mesh(mesh: Mesh, n_disks: int, max_face_sigma: float = MAX_FACE_SIGMA) -> Mesh:
    """Tessellate `mesh` in place and refresh face_orig.

    max_edge = max_face_sigma * sqrt(total_area / n_disks) = 3 x the DISK SPACING (the
    per-face centroid kNN gather is only valid when a face is small relative to that spacing;
    without it big-triangle interiors are under-covered). Note it uses spacing, not sigma:
    SIGMA_MULT must NOT be folded in here. The area is the PRE-subdivision one, in float64.
    """
    if not TESSELLATE:  # frozen True; the field's gather assumes it
        raise RuntimeError("TESSELLATE is frozen True -- the per-face gather requires it")
    verts, faces = mesh.verts, mesh.faces
    area = surface_area(verts, faces)
    max_edge = max_face_sigma * math.sqrt(area / n_disks)
    n_faces0 = len(faces)

    verts, faces, uv, vnorm_in, vcol, face_orig = _subdivide_mesh(
        verts, faces, mesh.uv, max_edge, norms=mesh.vnorm_in, cols=mesh.vcol
    )
    print(
        f"[tessellate] max_edge={max_face_sigma:.1f}s={max_edge:.5f}: "
        f"faces {n_faces0:,} -> {len(faces):,}, verts -> {len(verts):,}",
        flush=True,
    )

    # SUBDIV_MAX_ITER is a silent cap (an edge longer than 4096*max_edge would survive); warn
    # rather than iterate further, because a different cap yields a different mesh.
    longest = np.maximum.reduce([
        np.linalg.norm(verts[faces[:, 0]] - verts[faces[:, 1]], axis=1),
        np.linalg.norm(verts[faces[:, 1]] - verts[faces[:, 2]], axis=1),
        np.linalg.norm(verts[faces[:, 2]] - verts[faces[:, 0]], axis=1),
    ])
    n_bad = int((longest > max_edge).sum())
    if n_bad:
        print(
            f"[tessellate] WARNING: {n_bad:,} faces still exceed max_edge after "
            f"{SUBDIV_MAX_ITER} iterations (longest {longest.max():.6f})",
            flush=True,
        )

    mesh.verts = verts
    mesh.faces = faces
    mesh.uv = uv
    mesh.vnorm_in = vnorm_in
    mesh.vcol = vcol
    mesh.face_orig = face_orig
    return mesh


def vertex_normals_for_raster(vnorm_in: np.ndarray) -> np.ndarray:
    """Per-vertex normalize, ONCE, after tessellation (gmm_init.py:126-128 verbatim).

    Shipped authored normals are non-unit (toaster 1.542233..1.542234, teapot 4.4628, helmet
    1.0687..1.1302), so midpoint averaging during tessellation is length-weighted; normalizing
    any earlier changes every interpolated normal and hence every reflection direction. The
    NORMAL_EPS guard lets degenerate normals stay (0,0,0) instead of exploding.
    """
    n = np.asarray(vnorm_in, np.float64)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), NORMAL_EPS)
    return n.astype(np.float32)


def _cache_path(mesh_path: str, n_disks: int, max_face_sigma: float, cache_dir: str) -> str:
    st = os.stat(mesh_path)
    key = "|".join([
        os.path.abspath(mesh_path),
        str(st.st_size),
        str(st.st_mtime_ns),
        str(int(n_disks)),
        repr(float(max_face_sigma)),
        str(int(SUBDIV_MAX_ITER)),
        str(bool(WELD_ALWAYS)),
        str(bool(AUTHORED_NORMALS_WIN)),
        str(int(NORMAL_WELD_DECIMALS)),
    ])
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    stem = os.path.splitext(os.path.basename(mesh_path))[0]
    return os.path.join(cache_dir, f"{stem}_{int(n_disks)}_{h}.npz")


def _cache_load(path: str) -> Mesh | None:
    if not os.path.isfile(path):
        return None
    try:
        z = np.load(path, allow_pickle=False)
        return Mesh(
            verts=z["verts"],
            faces=z["faces"],
            uv=z["uv"] if "uv" in z.files else None,
            vnorm_in=z["vnorm_in"] if "vnorm_in" in z.files else None,
            face_orig=z["face_orig"],
            vcol=z["vcol"] if "vcol" in z.files else None,
        )
    except Exception as exc:  # a stale/corrupt cache must never block a run
        print(f"[mesh-cache] ignoring {path}: {exc}", flush=True)
        return None


def _cache_save(path: str, mesh: Mesh) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    arrays = {"verts": mesh.verts, "faces": mesh.faces, "face_orig": mesh.face_orig}
    for name in ("uv", "vnorm_in", "vcol"):
        val = getattr(mesh, name)
        if val is not None:
            arrays[name] = val
    np.savez(path, **arrays)


def prepare_mesh(
    mesh_path: str,
    n_disks: int,
    *,
    require_uv: bool = False,
    cache_dir: str | None = None,
) -> Mesh:
    """The single always-on geometry entry point.

    Fixed order, no flags: load -> attribute-exact weld -> bake angle-weighted normals IFF
    the PLY ships none -> selective 1->4 tessellation. Normals are left RAW here; the field
    builder normalizes them once via vertex_normals_for_raster.

    The reported runs baked normals OFFLINE on the ORIGINAL topology (car.ply ->
    car_welded.ply) and carried the result through tessellation as midpoint averages, which
    is why the bake sits before subdivision and why authored normals always win (they encode
    intentional hard creases: drums 78,076 / lego 61,523 / mic 13,096 disagreeing coincident
    positions).
    """
    if cache_dir:
        cpath = _cache_path(mesh_path, n_disks, MAX_FACE_SIGMA, cache_dir)
        cached = _cache_load(cpath)
        if cached is not None:
            print(f"[mesh-cache] hit {cpath}", flush=True)
            _check_mesh(cached, mesh_path, require_uv)
            return cached
    else:
        cpath = None

    verts, faces, vcol, uv, vnorm = load_ply(mesh_path)
    n_verts0, n_faces0 = len(verts), len(faces)

    if WELD_ALWAYS:
        verts, faces, uv, vnorm, vcol = weld_mesh(verts, faces, uv, vnorm, vcol)
        if len(verts) != n_verts0:
            print(f"[weld] {n_verts0:,} -> {len(verts):,} verts (exact attribute key)", flush=True)
        assert len(faces) == n_faces0, "welding must preserve face count and order"

    if vnorm is None or not AUTHORED_NORMALS_WIN:
        vnorm = bake_vertex_normals(verts, faces).astype(np.float32)
        print(f"[normals] baked angle-weighted over round-{NORMAL_WELD_DECIMALS} position "
              f"groups ({len(vnorm):,} verts)", flush=True)
    else:
        print(f"[normals] authored vertex normals ({len(vnorm):,})", flush=True)

    mesh = Mesh(
        verts=verts,
        faces=faces,
        uv=uv,
        vnorm_in=vnorm,
        face_orig=np.arange(len(faces), dtype=np.int64),
        vcol=vcol,
    )
    _check_mesh(mesh, mesh_path, require_uv)
    mesh = subdivide_mesh(mesh, n_disks)

    if cpath:
        _cache_save(cpath, mesh)
        print(f"[mesh-cache] wrote {cpath}", flush=True)
    return mesh


def _check_mesh(mesh: Mesh, mesh_path: str, require_uv: bool) -> None:
    """Non-numeric guards: loud about the data defects the pipeline deliberately preserves."""
    if require_uv and mesh.uv is None:
        raise SystemExit(
            f"[mesh] an albedo texture was configured but {mesh_path} carries no uv "
            f"(the loader only recognizes properties named 's'/'t')"
        )
    if mesh.uv is None and mesh.vcol is None:
        print(
            f"[mesh] WARNING: {mesh_path} has neither uv nor vertex colours -- the per-disk "
            f"diffuse warm-start needs one of them",
            flush=True,
        )

    if mesh.vnorm_in is not None:
        n_zero = int((np.linalg.norm(mesh.vnorm_in, axis=1) <= NORMAL_EPS).sum())
        if n_zero:
            # Preserved, not repaired: those fragments get a garbage reflection direction and
            # the trained checkpoints were fit under exactly that behaviour.
            print(f"[normals] WARNING: {n_zero:,} zero-length vertex normals (kept as-is)", flush=True)

    ext = mesh.verts.max(0) - mesh.verts.min(0)
    diag = float(np.linalg.norm(ext))
    lo, hi = MESH_BBOX_DIAG_WARN_RANGE
    if not (lo <= diag <= hi):
        # The round-5 bake grouping is an ABSOLUTE tolerance, so outside this range it
        # silently under- or over-welds.
        print(
            f"[mesh] WARNING: bbox diagonal {diag:.4g} outside {MESH_BBOX_DIAG_WARN_RANGE}; "
            f"the round-{NORMAL_WELD_DECIMALS} normal bake may mis-group vertices",
            flush=True,
        )
