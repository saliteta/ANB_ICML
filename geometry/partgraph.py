"""CoACD part graph: the region granularity the adaptive env-map allocator carves.

On-disk schema (shared with the already-generated partgraphs, do not change):
    {"face_part": int64[n_original_faces], "adj": dict[int, sorted list[int]], "n_parts": int}

`face_part` is POSITIONAL: it is keyed by the post-fan-triangulation face order that
load_ply produces. Because welding preserves face count and order, a graph generated from
the unwelded file stays valid -- but any face culling or retriangulation scrambles it
silently, which is why load_partgraph hard-validates against the mesh.
"""

from __future__ import annotations

import os
import pickle
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from kanshader.constants import (
    PARTGRAPH_COACD_MERGE,
    PARTGRAPH_COACD_SEED,
    PARTGRAPH_COACD_THRESHOLD,
    PARTGRAPH_KEYS,
    PARTGRAPH_WELD_DECIMALS,
)
from kanshader.data.ply import load_ply


def load_partgraph(path: str, n_original_faces: int) -> dict:
    """Read the pkl and validate it against the mesh it will be used with.

    Every mismatch here mis-attributes per-disk error to the wrong region and degrades
    quality quietly instead of crashing, so all four invariants are asserted.
    """
    if not path:
        raise SystemExit(
            "[partgraph] paths.partgraph is required: the adaptive env-map allocator cannot "
            "be constructed without a CoACD part graph. Generate one with "
            "`kanshader partgraph <mesh.ply> <out.pkl>`."
        )
    if not os.path.isfile(path):
        raise SystemExit(f"[partgraph] no such file: {path}")
    with open(path, "rb") as f:
        pg = pickle.load(f)

    missing = [k for k in PARTGRAPH_KEYS if k not in pg]
    if missing:
        raise SystemExit(f"[partgraph] {path} is missing key(s) {missing}; keys are {list(pg)}")

    face_part = np.asarray(pg["face_part"], dtype=np.int64)
    n_parts = int(pg["n_parts"])
    adj = {int(k): [int(x) for x in v] for k, v in pg["adj"].items()}

    if len(face_part) != n_original_faces:
        raise SystemExit(
            f"[partgraph] {path} has face_part of length {len(face_part):,} but the mesh has "
            f"{n_original_faces:,} original faces -- the graph was built on a different mesh "
            f"(or a different triangulation)"
        )
    if n_parts != int(face_part.max()) + 1:
        raise SystemExit(
            f"[partgraph] {path}: n_parts={n_parts} but face_part.max()+1="
            f"{int(face_part.max()) + 1}"
        )
    if int(face_part.min()) < 0:
        raise SystemExit(f"[partgraph] {path}: negative part id in face_part")
    if set(adj) != set(range(n_parts)):
        raise SystemExit(
            f"[partgraph] {path}: adj keys must be exactly range({n_parts}); "
            f"got {len(adj)} keys"
        )

    print(f"[partgraph] {os.path.basename(path)}: {n_original_faces:,} faces -> {n_parts} parts",
          flush=True)
    return {"face_part": face_part, "adj": adj, "n_parts": n_parts}


def build_partgraph(
    mesh_path: str, out_pkl: str, threshold: float = PARTGRAPH_COACD_THRESHOLD
) -> dict:
    """Offline generator (needs coacd; training/eval never import it).

    Convex decomposition -> per-original-face part id (owner of the nearest part VERTEX to
    the face centroid) -> undirected adjacency from welded-edge co-incidence. The CoACD args
    (threshold / merge / seed) determine how finely the allocator can carve; regenerating
    with a different threshold changes every allocation.
    """
    # Documented segfault guard in the source generator: matplotlib's libs must be loaded
    # before coacd's.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt  # noqa: F401  (imported for its side effect only)

    try:
        import coacd
    except ImportError as exc:  # a silent single-region fallback would quietly disable the method
        raise SystemExit(
            "[partgraph] coacd is not installed. It is only needed to GENERATE a part graph "
            "(`pip install coacd`); training and evaluation just read the pkl."
        ) from exc

    coacd.set_log_level("error")
    V, F, _, _, _ = load_ply(mesh_path)
    V = V.astype(np.float64)
    F = F.astype(np.int64)
    M = len(F)

    parts = coacd.run_coacd(
        coacd.Mesh(V, F.astype(np.int32)),
        threshold=threshold,
        merge=PARTGRAPH_COACD_MERGE,
        seed=PARTGRAPH_COACD_SEED,
    )
    P = len(parts)
    pv = [np.asarray(v, np.float64) for v, _f in parts]
    allv = np.concatenate(pv)
    owner = np.concatenate([np.full(len(pv[i]), i) for i in range(P)])
    _, nn = cKDTree(allv).query(V[F].mean(1), k=1)      # nearest part VERTEX to each centroid
    face_part = owner[nn].astype(np.int64)

    # Adjacency on the WELDED topology: two parts are neighbours iff they meet at an edge.
    _, inv = np.unique(np.round(V, PARTGRAPH_WELD_DECIMALS), axis=0, return_inverse=True)
    Fw = np.asarray(inv).reshape(-1)[F]
    ef: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi in range(M):
        a, b, c = Fw[fi]
        for u, v in ((a, b), (b, c), (c, a)):
            ef[(min(u, v), max(u, v))].append(fi)
    adj_sets: dict[int, set[int]] = defaultdict(set)
    for fs in ef.values():
        ps = set(int(face_part[f]) for f in fs)
        for x in ps:
            for y in ps:
                if x < y:
                    adj_sets[x].add(y)
                    adj_sets[y].add(x)
    adj = {p: sorted(adj_sets[p]) for p in range(P)}    # isolated parts get []

    pg = {"face_part": face_part, "adj": adj, "n_parts": P}
    os.makedirs(os.path.dirname(os.path.abspath(out_pkl)), exist_ok=True)
    with open(out_pkl, "wb") as f:
        pickle.dump(pg, f)
    n_edges = sum(len(v) for v in adj.values()) // 2
    print(
        f"{os.path.basename(mesh_path)}: {M} faces -> {P} parts, {n_edges} edges -> {out_pkl}",
        flush=True,
    )
    return pg
