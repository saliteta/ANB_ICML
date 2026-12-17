"""Generate a non-overlapping UV atlas for a kanshader mesh (for the UV-texture field variant).

Runs xatlas on the WELDED, PRE-tessellation mesh (exactly what prepare_mesh starts from, so the
face order is the one `mesh.face_orig` indexes) and stores the result face-varying:

    corner_uv  [F_orig,3,2] float32  uv of each face corner, in [0,1]
    corner_pos [F_orig,3,3] float64  the corner positions, so a tessellated child vertex can be
                                     mapped to the uv chart by its barycentrics in the parent face

Authored uvs are deliberately ignored: they can overlap or tile, which would tie unrelated
surfaces to the same texels; a fresh atlas keeps every scene comparable.

xatlas segfaults on single meshes above ~40k faces, so large meshes are cut into spatial slabs
(added as separate sub-meshes of ONE atlas; slab borders become extra chart seams).

usage (needs xatlas, e.g. the nvdiffrec env):
  python -I make_uv_atlas.py <mesh.ply> <out.npz> [--resolution 1000]
"""
from __future__ import annotations

import argparse

import numpy as np
import xatlas

from kanshader.data.ply import load_ply_welded

CHUNK_FACES = 20_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("out")
    ap.add_argument("--resolution", type=int, default=1000,
                    help="texture resolution the charts are packed for (sets padding in texels)")
    ap.add_argument("--padding", type=int, default=2, help="texels between charts")
    ap.add_argument("--max-cost", type=float, default=2.0,
                    help="xatlas ChartOptions.max_cost (lower = more, less stretched charts)")
    ap.add_argument("--clusters", type=int, default=0,
                    help="if > 0, pre-split into this many k-means patches of face centroids "
                         "instead of axis slabs; small near-flat patches avoid the large area "
                         "distortion xatlas's conformal flattening leaves on smooth closed "
                         "surfaces (e.g. the ball's caps)")
    ap.add_argument("--weld-pos", action="store_true",
                    help="weld vertices by POSITION only before charting (meshes exported with "
                         "split normals / colours are otherwise one chart per face pair)")
    ap.add_argument("--normalize", action="store_true",
                    help="scale the mesh to a ~2-unit bbox before charting: xatlas sizes the atlas "
                         "in world units, so a few-cm asset gets a tiny atlas where the padding "
                         "eats most of the texture (uv semantics are unchanged)")
    args = ap.parse_args()

    verts, faces, _vcol, _uv, _n = load_ply_welded(args.ply, verbose=False)
    verts = np.asarray(verts, np.float64)
    faces = np.asarray(faces, np.int64)

    corner_pos = verts[faces]
    if args.weld_pos:
        q = np.round(verts / (np.ptp(verts, 0).max() * 1e-7)).astype(np.int64)
        _, first, remap = np.unique(q, axis=0, return_index=True, return_inverse=True)
        verts, faces = verts[first], remap.reshape(-1)[faces]
        print(f"[uv] position weld: {len(remap):,} -> {len(verts):,} verts")

    if args.normalize:
        verts = (verts - verts.min(0)) * (2.0 / np.ptp(verts, 0).max())

    cen = verts[faces].mean(1)
    if args.clusters > 0:
        from scipy.cluster.vq import kmeans2
        _, lab = kmeans2(cen, args.clusters, minit="++", seed=0)
        chunks = [np.nonzero(lab == k)[0] for k in range(args.clusters)]
        chunks = [c for c in chunks if len(c)]
    else:
        n_chunks = max(1, int(np.ceil(len(faces) / CHUNK_FACES)))
        axis = int(np.argmax(np.ptp(verts, 0)))
        order = np.argsort(cen[:, axis], kind="stable")
        chunks = np.array_split(order, n_chunks)
    n_chunks = len(chunks)

    atlas = xatlas.Atlas()
    for c in chunks:
        u, inv = np.unique(faces[c], return_inverse=True)
        atlas.add_mesh(np.ascontiguousarray(verts[u], np.float32),
                       np.ascontiguousarray(inv.reshape(-1, 3), np.uint32))
    po = xatlas.PackOptions()
    po.resolution = args.resolution
    po.padding = args.padding
    po.bilinear = True
    co = xatlas.ChartOptions()
    co.max_cost = args.max_cost
    atlas.generate(chart_options=co, pack_options=po)

    corner_uv = np.zeros((len(faces), 3, 2), np.float32)
    for i, c in enumerate(chunks):
        _vm, ff, uv = atlas[i]
        corner_uv[c] = uv[ff.astype(np.int64)]
    np.savez(args.out, corner_uv=corner_uv, corner_pos=corner_pos)

    # Coverage: fraction of the unit square the charts occupy (texels that can ever be used).
    a = corner_uv
    area = 0.5 * np.abs((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1])
                        - (a[:, 2, 0] - a[:, 0, 0]) * (a[:, 1, 1] - a[:, 0, 1]))
    print(f"[uv] {args.ply}: {len(faces):,} faces, {n_chunks} slab(s), {atlas.chart_count} charts, "
          f"atlas {atlas.width}x{atlas.height}, chart coverage {area.sum():.1%} -> {args.out}")


if __name__ == "__main__":
    main()
