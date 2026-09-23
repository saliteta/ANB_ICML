"""PLY loading plus the always-on weld / smooth-normal-bake policy.

Three layers live here, deliberately kept separate:

``load_ply``
    A verbatim port of the original loader: sanitize the header, read with
    ``plyfile``, fan-triangulate polygons in polygon order.  It returns exactly
    what the file says, untouched -- non-unit authored normals stay non-unit,
    coincident duplicate vertices stay duplicated.  Downstream index spaces
    (the CoACD part graphs, ``face_orig``, ``adaptive_env.npy``) are keyed by
    the face order this function produces, so nothing here may reorder or drop
    a face.

``weld_mesh`` / ``bake_vertex_normals``
    The geometry hygiene policy.  Welding is ATTRIBUTE-EXACT (positions + uv +
    normals + vertex colours all take part in the key), which makes it a pure
    duplicate removal: it can never shift a position and can never merge two
    corners that disagree on a uv seam or on a hard-crease normal.  Normals are
    baked only when the file ships none, angle-weighted over rounded position
    groups so that a triangle-soup export cannot produce facet normals.

``load_ply_welded``
    The composition of the two, i.e. the single entry point every consumer
    should call.  This is what makes the ``car.ply`` failure mode impossible:
    that file is an unwelded soup (417,228 verts = 3 x 139,076 faces) with no
    authored normals, so per-vertex accumulation on the raw topology gave every
    vertex exactly one incident face -> vertex normal == face normal ->
    faceted, aliased glossy reflections.  Welding first and accumulating over
    welded position groups is the fix that produced ``car_welded.ply``.
"""

from __future__ import annotations

import io

import numpy as np

from kanshader.constants import (
    AUTHORED_NORMALS_WIN,
    MESH_BBOX_DIAG_WARN_RANGE,
    NORMAL_EPS,
    NORMAL_WELD_DECIMALS,
)

__all__ = [
    "sanitize_ply_bytes",
    "load_ply",
    "weld_mesh",
    "bake_vertex_normals",
    "load_ply_welded",
]


def sanitize_ply_bytes(raw: bytes) -> bytes:
    """Rewrite PLY property names that contain spaces or dots.

    Some exporters (Blender in particular) emit ``property float texture u``
    or ``property float col.r``; plyfile rejects both.  Only non-list
    ``property`` lines in the header are touched, and the binary payload after
    ``end_header`` is passed through byte-for-byte.
    """
    for sep in (b"end_header\n", b"end_header\r\n"):
        idx = raw.find(sep)
        if idx != -1:
            break
    else:
        return raw
    header = raw[: idx + len(sep)].decode("latin-1")
    fixed = []
    for line in header.splitlines(keepends=True):
        if line.startswith("property ") and not line.startswith("property list"):
            parts = line.rstrip("\r\n").split(" ", 2)
            if len(parts) == 3:
                parts[2] = parts[2].replace(" ", "_").replace(".", "_")
                line = f"property {parts[1]} {parts[2]}\n"
        fixed.append(line)
    return "".join(fixed).encode("latin-1") + raw[idx + len(sep):]


def _fan_triangulate(face_data) -> np.ndarray:
    """Fan-triangulate polygons as ``[v0, vi, vi+1]``, in polygon order.

    The emitted face order is load-bearing: it seeds the area-weighted rng(0)
    disk sampling and it is the index space every precomputed CoACD part graph
    is keyed by.  The vectorised branch below is a bit-exact fast path for the
    uniform-degree case (all triangles, or all quads); everything else falls
    back to the reference python loop.
    """
    lens = np.fromiter((len(p) for p in face_data), dtype=np.int64,
                       count=len(face_data))
    if len(lens) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    if lens.min() < 3:
        raise ValueError(
            f"PLY contains a face with {int(lens.min())} vertices; "
            "faces must have at least 3 vertices."
        )
    n_poly = len(lens)
    if int(lens.min()) == int(lens.max()):
        L = int(lens.max())
        # [n_poly, L] of vertex indices, then the fan [0, i, i+1] for
        # i = 1 .. L-2 laid out polygon-major (matching the python loop).
        poly = np.vstack([np.asarray(p, dtype=np.int64) for p in face_data])
        poly = poly.reshape(n_poly, L)
        v0 = np.repeat(poly[:, 0:1], L - 2, axis=1)
        faces = np.stack([v0, poly[:, 1:L - 1], poly[:, 2:L]], axis=2)
        return faces.reshape(-1, 3).astype(np.int64, copy=False)

    tri_faces = []
    for poly in face_data:
        verts = list(poly)
        for i in range(1, len(verts) - 1):
            tri_faces.append([verts[0], verts[i], verts[i + 1]])
    return np.array(tri_faces, dtype=np.int64)


def load_ply(
    path: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Load a PLY mesh verbatim.

    Returns
    -------
    vertices       : (V, 3) float64 -- world units, bit-unchanged from the file
                     (camera alignment depends on the exact frame, so these
                     must never be rescaled or recentred here).
    faces          : (F, 3) int64   -- fan-triangulated in polygon order.
    vertex_colors  : (V, 3) uint8  or None -- from ``red``/``green``/``blue``.
    uv             : (V, 2) float32 or None -- from ``s``/``t``; v is measured
                     from the BOTTOM (the albedo lookup flips it).
    vertex_normals : (V, 3) float32 or None -- from ``nx``/``ny``/``nz``, NOT
                     normalized (shipped meshes are non-unit: toaster 1.54225,
                     teapot 4.4628, helmet 1.0687-1.1302, and tessellation
                     averages the raw values, so the length is load-bearing).
    """
    from plyfile import PlyData

    with open(path, "rb") as f:
        raw = f.read()
    data = PlyData.read(io.BytesIO(sanitize_ply_bytes(raw)))

    if "vertex" not in data:
        raise ValueError(f"{path}: PLY has no 'vertex' element "
                         f"(found {[e.name for e in data.elements]}).")
    v = data["vertex"]
    props = tuple(v.data.dtype.names)
    if not all(c in props for c in ("x", "y", "z")):
        raise ValueError(f"{path}: vertex element has no x/y/z; found {props}.")
    vertices = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)

    has_color = all(c in props for c in ("red", "green", "blue"))
    vertex_colors = (
        np.column_stack([v["red"].astype(np.uint8),
                         v["green"].astype(np.uint8),
                         v["blue"].astype(np.uint8)])
        if has_color else None
    )

    # uv is recognised ONLY as s/t (the convention every shipped mesh uses);
    # texture_u/texture_v or u/v would silently load as None, so say so loudly.
    has_uv = all(c in props for c in ("s", "t"))
    uv = np.column_stack([v["s"], v["t"]]).astype(np.float32) if has_uv else None

    has_normals = all(c in props for c in ("nx", "ny", "nz"))
    vertex_normals = (
        np.column_stack([v["nx"], v["ny"], v["nz"]]).astype(np.float32)
        if has_normals else None
    )

    if "face" not in data:
        raise ValueError(f"{path}: PLY has no 'face' element "
                         f"(found {[e.name for e in data.elements]}); "
                         f"vertex properties were {props}.")
    face_props = tuple(data["face"].data.dtype.names)
    if "vertex_indices" not in face_props:
        raise ValueError(
            f"{path}: face element has no 'vertex_indices' property; "
            f"found {face_props}. (Some exporters write 'vertex_index'.)"
        )
    faces = _fan_triangulate(data["face"]["vertex_indices"])

    return vertices, faces, vertex_colors, uv, vertex_normals


def weld_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray | None,
    vnorm: np.ndarray | None,
    vcol: np.ndarray | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Attribute-exact vertex dedup.  Always on; face count and order preserved.

    The key concatenates every present attribute (position, uv, normal, colour)
    at full float64 precision, so this is *pure* duplicate removal:

      * it can never shift a position (no rounding in the key),
      * it can never merge two corners that disagree on uv -> uv SEAMS SURVIVE,
      * it can never merge two corners that disagree on the authored normal ->
        hard creases survive (drums has 78,076 disagreeing coincident
        positions, lego 61,523, mic 13,096 -- averaging those would smooth away
        intentional edges),
      * it is a verified bit-exact no-op on already-clean meshes
        (toaster 11,192 -> 11,192; car_welded 77,460 -> 77,460).

    Face COUNT and ORDER are preserved because the CoACD part graphs and
    ``adaptive_env.npy`` are keyed positionally by the post-triangulation face
    array; dropping or reordering a face orphans them silently.

    Note that ``np.unique(..., axis=0)`` sorts lexicographically, so the welded
    vertex ORDER is not the file order even when nothing merges.  That is inert
    (every consumer reads per-face corner attributes or order-invariant
    reductions), but it means "weld is identity" must be asserted on lengths
    and per-face corner attributes, not on array equality.
    """
    verts = np.ascontiguousarray(verts, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int64)

    cols = [verts]
    if uv is not None:
        cols.append(np.asarray(uv, dtype=np.float64))
    if vnorm is not None:
        cols.append(np.asarray(vnorm, dtype=np.float64))
    if vcol is not None:
        cols.append(np.asarray(vcol, dtype=np.float64))
    key = np.concatenate(cols, axis=1) if len(cols) > 1 else verts

    _, newidx, inv = np.unique(key, axis=0, return_index=True,
                               return_inverse=True)
    inv = np.asarray(inv).reshape(-1)

    out_verts = verts[newidx]
    out_uv = uv[newidx] if uv is not None else None
    out_norm = vnorm[newidx] if vnorm is not None else None
    out_vcol = vcol[newidx] if vcol is not None else None
    out_faces = inv[faces].astype(np.int64, copy=False)
    return out_verts, out_faces, out_uv, out_norm, out_vcol


def bake_vertex_normals(
    verts: np.ndarray,
    faces: np.ndarray,
    weld_decimals: int = NORMAL_WELD_DECIMALS,
) -> np.ndarray:
    """Angle-weighted smooth normals accumulated over welded POSITION groups.

    Used only when the PLY ships no ``nx/ny/nz``.  Two details are frozen:

    * ANGLE weighting (the interior angle at the corner), not area weighting --
      this is what DCC smooth shading means, and area weighting biases the
      result toward large facets.
    * Accumulation happens over ``np.round(verts, weld_decimals)`` position
      groups and the result is scattered back to every coincident copy, so a
      uv-split or soup vertex still receives the full one-ring.  This is
      exactly the arithmetic that produced ``car_welded.ply`` (+4.44 dB on
      car); a different tolerance changes which copies share a normal and
      therefore changes the reflections.

    Degenerate faces contribute a zero face normal and isolated/degenerate
    groups keep a zero normal (guarded by ``NORMAL_EPS`` rather than repaired)
    -- that is the behaviour the trained checkpoints were fit under.
    """
    v = np.ascontiguousarray(verts, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int64)

    _, pgrp = np.unique(np.round(v, weld_decimals), axis=0,
                        return_inverse=True)
    pgrp = np.asarray(pgrp).reshape(-1)
    n_groups = int(pgrp.max()) + 1 if len(pgrp) else 0

    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), NORMAL_EPS)

    nrm = np.zeros((n_groups, 3), dtype=np.float64)
    for ia, ib, ic in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        e1 = v[f[:, ib]] - v[f[:, ia]]
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), NORMAL_EPS)
        e2 = v[f[:, ic]] - v[f[:, ia]]
        e2 /= np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), NORMAL_EPS)
        ang = np.arccos(np.clip((e1 * e2).sum(1), -1.0, 1.0))
        np.add.at(nrm, pgrp[f[:, ia]], fn * ang[:, None])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), NORMAL_EPS)
    return nrm[pgrp]


def load_ply_welded(
    path: str,
    *,
    verbose: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
]:
    """``load_ply`` + the always-on weld / bake policy.  The single entry point.

    Fixed order (load -> weld -> bake-if-missing).  Baking happens on the
    ORIGINAL topology, BEFORE any tessellation, because the reported runs baked
    offline on the original topology and carried the result through
    subdivision as midpoint averages; baking after subdivision uses different
    angle weights and is not equivalent.

    Normals are returned UNNORMALIZED (authored ones verbatim, baked ones unit
    by construction).  Normalization happens once, after tessellation, in the
    geometry layer -- normalizing here would change every midpoint normal and
    hence every reflection direction on the non-unit meshes.

    Returns ``(verts f64[V,3], faces i64[F,3], vcol u8[V,3]|None,
    uv f32[V,2]|None, vnorm f32[V,3])`` -- the same order as ``load_ply``.
    """
    verts, faces, vcol, uv, vnorm = load_ply(path)
    v_in, f_in = len(verts), len(faces)

    verts, faces, uv, vnorm, vcol = weld_mesh(verts, faces, uv, vnorm, vcol)
    v_out = len(verts)

    if verbose and v_out != v_in:
        ratio = v_out / max(v_in, 1)
        msg = (f"[ply] welded {v_in:,} -> {v_out:,} verts "
               f"({ratio:.3f} unique, {f_in:,} faces unchanged)")
        # V == 3*F (or close) means the exporter wrote an unwelded triangle
        # soup: every vertex has exactly one incident face, so any normal
        # accumulated on the raw topology degenerates to the face normal.
        if v_in >= 3 * f_in or ratio < 0.5:
            print("[ply] WARNING: input looks like an unwelded TRIANGLE SOUP "
                  f"({v_in:,} verts for {f_in:,} faces = "
                  f"{v_in / max(f_in, 1):.2f} verts/face). " + msg +
                  ". Smooth normals would have been faceted without welding.",
                  flush=True)
        else:
            print(msg, flush=True)

    if vnorm is None or not AUTHORED_NORMALS_WIN:
        vnorm = bake_vertex_normals(verts, faces).astype(np.float32)
        if verbose:
            print(f"[ply] baked angle-weighted normals over welded position "
                  f"groups (round={NORMAL_WELD_DECIMALS}) for {v_out:,} verts",
                  flush=True)
    elif verbose:
        print(f"[ply] using authored vertex normals ({v_out:,})", flush=True)

    n_zero = int((np.linalg.norm(vnorm, axis=1) <= NORMAL_EPS).sum())
    if verbose and n_zero:
        # Preserved, not repaired: those fragments get a zero normal and a
        # garbage reflection dir, which is what the trained checkpoints saw.
        print(f"[ply] WARNING: {n_zero:,} zero-length vertex normals "
              "(degenerate faces); preserved for fidelity.", flush=True)

    lo, hi = MESH_BBOX_DIAG_WARN_RANGE
    diag = float(np.linalg.norm(verts.max(0) - verts.min(0))) if v_out else 0.0
    if verbose and not (lo <= diag <= hi):
        # The bake's round-5 grouping is an ABSOLUTE tolerance, so it silently
        # under-/over-welds outside a sane scene scale.
        print(f"[ply] WARNING: mesh bbox diagonal {diag:.4g} is outside the "
              f"sane range {MESH_BBOX_DIAG_WARN_RANGE}; the round-"
              f"{NORMAL_WELD_DECIMALS} normal-bake grouping may misbehave.",
              flush=True)

    return verts, faces, vcol, uv, vnorm
