"""Export ONE target of a scenes_multi/scene_<t>.blend as a merged, triangulated world-space PLY
(the frame of output_multi/<t>/transforms.json) with normals and a per-material base-colour
vertex colour (diffuse warm start only).

blender -b scenes_multi/scene_<t>.blend --python export_target.py -- --target <t> --out X.ply
"""
import bpy, sys, argparse
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
p = argparse.ArgumentParser()
p.add_argument("--target", required=True)
p.add_argument("--out", required=True)
args = p.parse_args(argv)
scene = bpy.context.scene
col = bpy.data.collections["Target_" + args.target]
src = [o for o in col.all_objects if o.type == "MESH" and o.visible_camera
       and not any(c.hide_render for c in o.users_collection)]


def mat_opacity(mat):
    """Material opacity in [0,1]: Principled Alpha x (1 - Transmission Weight) (unlinked values;
    a linked alpha texture is reported and treated as its mean)."""
    if mat is None or not mat.use_nodes:
        return 1.0
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return 1.0
    a = bsdf.inputs["Alpha"]
    alpha = float(a.default_value)
    if a.links:
        n = a.links[0].from_node
        if n.type == "TEX_IMAGE" and n.image is not None and n.image.channels == 4:
            px = np.array(n.image.pixels[:], dtype=np.float32).reshape(-1, 4)
            alpha = float(px[::7, 3].mean())
    tk = "Transmission Weight" if "Transmission Weight" in bsdf.inputs else "Transmission"
    t = bsdf.inputs[tk]
    trans = float(t.default_value) if not t.links else 1.0
    return float(np.clip(alpha * (1.0 - trans), 0.0, 1.0))


def mat_color(mat):
    if mat is None or not mat.use_nodes:
        return np.array([0.5, 0.5, 0.5])
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return np.array([0.5, 0.5, 0.5])
    sock = bsdf.inputs["Base Color"]
    col_ = np.array(sock.default_value[:3])
    stack, seen = [l.from_node for l in sock.links], set()
    while stack:
        n = stack.pop()
        if n.name in seen:
            continue
        seen.add(n.name)
        if n.type == "TEX_IMAGE" and n.image is not None and n.image.size[0] > 0:
            px = np.array(n.image.pixels[:], dtype=np.float32).reshape(-1, n.image.channels)
            col_ = px[::7, :3].mean(0)
            break
        for i in n.inputs:
            stack += [l.from_node for l in i.links]
    return np.clip(col_, 0.02, 0.98)


dg = bpy.context.evaluated_depsgraph_get()
V, F, C, N, OP = [], [], [], [], []
report = {}
off = 0
for o in src:
    oe = o.evaluated_get(dg)
    me = oe.to_mesh()
    me.calc_loop_triangles()
    M = np.array(o.matrix_world)
    nv = len(me.vertices)
    co = np.empty(nv * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    vn = np.empty(nv * 3, np.float32); me.vertices.foreach_get("normal", vn); vn = vn.reshape(-1, 3)
    wco = co @ M[:3, :3].T + M[:3, 3]
    nm = np.linalg.inv(M[:3, :3]).T
    wn = vn @ nm.T
    wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-12)
    tri = np.empty(len(me.loop_triangles) * 3, np.int64); me.loop_triangles.foreach_get("vertices", tri)
    mi = np.empty(len(me.loop_triangles), np.int64); me.loop_triangles.foreach_get("material_index", mi)
    cols = [mat_color(s.material) for s in o.material_slots] or [np.array([.5, .5, .5])]
    ops = [mat_opacity(s.material) for s in o.material_slots] or [1.0]
    for s_, op_ in zip(o.material_slots, ops):
        if op_ < 0.999 and s_.material is not None:
            report[s_.material.name] = round(op_, 3)
    OP.append(np.array(ops, np.float32)[np.clip(mi, 0, len(ops) - 1)])
    vc = np.full((nv, 3), 0.5, np.float32)
    t3 = tri.reshape(-1, 3)
    for k, c in enumerate(cols):
        vc[t3[mi == k].ravel()] = c
    if np.linalg.det(M[:3, :3]) < 0:                       # mirrored transform: keep CCW winding
        t3 = t3[:, ::-1]
    V.append(wco); N.append(wn); C.append(vc); F.append(t3 + off); off += nv
    oe.to_mesh_clear()
V = np.concatenate(V); N = np.concatenate(N); C = np.concatenate(C); F = np.concatenate(F)
OP = np.concatenate(OP)
np.save(args.out.replace(".ply", "_face_opacity.npy"), OP)
print(f"OPACITY {args.target}: {int((OP < 0.999).sum())} / {len(OP)} faces semi-transparent; materials {report}")
with open(args.out, "wb") as f:
    f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\n"
             "property float x\nproperty float y\nproperty float z\n"
             "property float nx\nproperty float ny\nproperty float nz\n"
             "property uchar red\nproperty uchar green\nproperty uchar blue\n"
             f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
    vd = np.zeros(len(V), dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)])
    vd["p"] = V; vd["n"] = N
    vd["c"] = np.clip(np.where(C <= 0.0031308, 12.92 * C, 1.055 * np.clip(C, 1e-8, None) ** (1 / 2.4) - 0.055) * 255 + 0.5, 0, 255)
    f.write(vd.tobytes())
    fd = np.zeros(len(F), dtype=[("n", "u1"), ("v", "<i4", 3)]); fd["n"] = 3; fd["v"] = F
    f.write(fd.tobytes())
print(f"EXPORTED {args.out}: {len(src)} meshes, {len(V)} verts, {len(F)} tris")
