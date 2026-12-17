"""Shiny Blender Real -> an ANB scene, on the cropped Ref-GS TSDF mesh (refgs env: open3d + coacd).

    python experiments/refgs_real_prep.py sedan

Inputs (Ref-GS side, ~/workspace/Ref-GS):
  output/ref-real-original/<s>/mesh/mesh_crop.ply              cropped TSDF mesh (eval_real.py / crop_mesh.py)
  output/ref-real-original/<s>/point_cloud/iteration_31000/    the trained ORIGINAL Ref-GS Gaussians
  data/ref_real_masked/<s>/images/                             RGBA, alpha = mesh mask (prep_masked_real.py)
Writes data/ref_real_masked/<s>/anb/:
  mesh.ply        crop mesh, vertex normals = projected Ref-GS normals (see below),
                  vertex colours = the TSDF colours (ANB's diffuse warm start)
  partgraph.pkl   CoACD part graph (ANB rules; CoACD runs on a decimated copy, see build_partgraph)
  transforms_{train,test}.json + images/*.png   Blender-format scene, Ref-GS's split (every 8th
                  name-sorted COLMAP image is test), the same RGBA training-resolution images

Normals: data/ref_real_masked/<s>/anb/vertex_normals.npz from Ref-GS project_normals.py -- the
ORIGINAL Ref-GS normal maps (train views) projected onto every visible vertex, weighted by
max(0, n . view direction), averaged; unseen vertices keep the TSDF normal.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from argparse import Namespace
from collections import defaultdict

import numpy as np
import open3d as o3d
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

REFGS = "/home/saliteta/workspace/Ref-GS"
SRC = "/mnt/z/Dataset/refNeRF/ref_real"


def build_partgraph(V, F, out_pkl, dec_faces=100_000):
    """ANB's build_partgraph (CoACD threshold / merge / seed, nearest-part-VERTEX face rule,
    welded-edge adjacency on the FULL mesh). The only change: CoACD sees a quadric-decimated copy
    (~dec_faces), since the TSDF crop has millions of faces; parts are still assigned to every
    original face by the same nearest-part-vertex rule."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt  # noqa: F401  (ANB: load before coacd)
    import coacd
    from kanshader.constants import (PARTGRAPH_COACD_MERGE, PARTGRAPH_COACD_SEED,
                                     PARTGRAPH_COACD_THRESHOLD, PARTGRAPH_WELD_DECIMALS)
    coacd.set_log_level("error")
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    if len(F) > dec_faces:
        m = m.simplify_quadric_decimation(dec_faces)
    m.remove_degenerate_triangles(); m.remove_unreferenced_vertices()
    parts = coacd.run_coacd(coacd.Mesh(np.asarray(m.vertices), np.asarray(m.triangles).astype(np.int32)),
                            threshold=PARTGRAPH_COACD_THRESHOLD, merge=PARTGRAPH_COACD_MERGE,
                            seed=PARTGRAPH_COACD_SEED)
    P = len(parts)
    pv = [np.asarray(v, np.float64) for v, _f in parts]
    owner = np.concatenate([np.full(len(pv[i]), i) for i in range(P)])
    _, nn = cKDTree(np.concatenate(pv)).query(V[F].mean(1), k=1, workers=-1)
    face_part = owner[nn].astype(np.int64)
    _, inv = np.unique(np.round(V, PARTGRAPH_WELD_DECIMALS), axis=0, return_inverse=True)
    Fw = np.asarray(inv).reshape(-1)[F]
    e = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
    fp = np.tile(face_part, 3)
    e.sort(1)
    key = e[:, 0] * (Fw.max() + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    key, fp = key[o], fp[o]
    same = key[1:] == key[:-1]
    a, b = fp[:-1][same], fp[1:][same]
    adj_sets = defaultdict(set)
    for x, y in zip(a[a != b], b[a != b]):
        adj_sets[int(x)].add(int(y)); adj_sets[int(y)].add(int(x))
    adj = {p: sorted(adj_sets[p]) for p in range(P)}
    pg = {"face_part": face_part, "adj": adj, "n_parts": P}
    with open(out_pkl, "wb") as f:
        pickle.dump(pg, f)
    return P, sum(len(v) for v in adj.values()) // 2, len(m.triangles)


def write_scene(scene, src_imgs, out):
    """transforms_{train,test}.json in the Blender convention ANB reads (c2w_gl = c2w_cv @ FLIP_YZ),
    split exactly as Ref-GS (sorted by image name, idx % 8 == 0 -> test)."""
    import sys
    sys.path.insert(0, REFGS)
    from scene.colmap_loader import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary
    ext = read_extrinsics_binary(os.path.join(SRC, scene, "sparse/0/images.bin"))
    intr = read_intrinsics_binary(os.path.join(SRC, scene, "sparse/0/cameras.bin"))
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    rows = []
    for e in ext.values():
        name = os.path.basename(e.name)
        if "JPG" in name and scene == "sedan":
            name = name.replace("JPG", "jpg")
        stem = name.split(".")[0]
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = qvec2rotmat(e.qvec), e.tvec
        c2w = np.linalg.inv(w2c) @ np.diag([1.0, -1.0, -1.0, 1.0])
        dst = os.path.join(out, "images", stem + ".png")
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(os.path.join(src_imgs, name)), dst)
        rows.append((stem, c2w, intr[e.camera_id]))
    rows.sort(key=lambda r: r[0])
    c = rows[0][2]
    fov = float(2 * np.arctan(c.width / (2 * c.params[0])))
    for split, sel in (("train", lambda i: i % 8 != 0), ("test", lambda i: i % 8 == 0)):
        fr = [{"file_path": f"images/{s}", "transform_matrix": m.tolist()}
              for i, (s, m, _) in enumerate(rows) if sel(i)]
        json.dump({"camera_angle_x": fov, "frames": fr}, open(os.path.join(out, f"transforms_{split}.json"), "w"), indent=1)
    return sum(1 for i in range(len(rows)) if i % 8), sum(1 for i in range(len(rows)) if i % 8 == 0), fov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    a = ap.parse_args()
    run = os.path.join(REFGS, "output/ref-real-original", a.scene)
    data = os.path.join(REFGS, "data/ref_real_masked", a.scene)
    out = os.path.join(data, "anb")
    os.makedirs(out, exist_ok=True)
    res = json.load(open(os.path.join(run, "results.json")))["mesh"]

    m = o3d.io.read_triangle_mesh(os.path.join(run, "mesh", "mesh_crop.ply"))
    m.compute_vertex_normals()
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.triangles, np.int64)
    VN = np.asarray(m.vertex_normals, np.float64)
    C = (np.asarray(m.vertex_colors) * 255).round().astype(np.uint8)

    # per-vertex normals projected from the ORIGINAL Ref-GS normal maps (Ref-GS project_normals.py)
    z = np.load(os.path.join(out, "vertex_normals.npz"))
    VNa = z["normals"].astype(np.float64)
    assert len(VNa) == len(V), (len(VNa), len(V))
    st = json.load(open(os.path.join(out, "vertex_normals.json")))

    vd = np.empty(len(V), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"),
                                 ("nz", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for i, k in enumerate("xyz"):
        vd[k] = V[:, i]
        vd["n" + k] = VNa[:, i]
    vd["red"], vd["green"], vd["blue"] = C.T
    fd = np.empty(len(F), dtype=[("vertex_indices", "i4", (3,))])
    fd["vertex_indices"] = F
    PlyData([PlyElement.describe(vd, "vertex"), PlyElement.describe(fd, "face")], text=False).write(
        os.path.join(out, "mesh.ply"))
    print(f"[{a.scene}] mesh {len(V):,} verts {len(F):,} faces; normals {json.dumps(st)}", flush=True)

    ntr, nte, fov = write_scene(a.scene, os.path.join(data, "images"), out)
    print(f"[{a.scene}] scene: {ntr} train / {nte} test, camera_angle_x {fov:.4f}", flush=True)
    pk = os.path.join(out, "partgraph.pkl")
    if os.path.exists(pk):                                 # depends on the mesh topology only
        with open(pk, "rb") as f:
            pgd = pickle.load(f)
        assert len(pgd["face_part"]) == len(F)
        P = pgd["n_parts"]
        print(f"[{a.scene}] partgraph: kept {pk} ({P} parts)", flush=True)
    else:
        P, E, nd = build_partgraph(V, F, pk)
        print(f"[{a.scene}] partgraph: {P} parts, {E} edges (CoACD on {nd:,} faces)", flush=True)
    json.dump({"normals": st, "train": ntr, "test": nte, "camera_angle_x": fov, "parts": P},
              open(os.path.join(out, "prep.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
