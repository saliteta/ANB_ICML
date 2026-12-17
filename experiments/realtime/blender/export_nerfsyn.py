"""Export a NeRF-synthetic .blend as ONE triangulated world-space PLY for kanshader.

Everything the render camera sees: every renderable object instance of the evaluated depsgraph
(modifiers, particle / collection instances included), converted to mesh, baked to world space
(= the frame of transforms_*.json), joined, triangulated. Vertex colour = average base colour of
the face's material (diffuse warm start only).

blender -b scene.blend --python export_nerfsyn.py -- --out X.ply
"""
import bpy, sys, argparse
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--import-model", default="", help="glTF/glb to import first (as render_circle.py)")
args = p.parse_args(argv)
scene = bpy.context.scene
if args.import_model:
    keep = scene.camera
    for o in list(scene.objects):
        if o != keep:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.import_scene.gltf(filepath=args.import_model)
scene.frame_set(scene.frame_start)


def mat_color(mat):
    if mat is None or not mat.use_nodes:
        return np.array(mat.diffuse_color[:3] if mat is not None else [0.5] * 3)
    bsdf = next((n for n in mat.node_tree.nodes
                 if n.type in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE", "BSDF_GLOSSY")), None)
    if bsdf is None:
        return np.array(mat.diffuse_color[:3])
    sock = bsdf.inputs.get("Base Color") or bsdf.inputs.get("Color")
    col = np.array(sock.default_value[:3])
    stack = [l.from_node for l in sock.links]
    seen = set()
    while stack:
        n = stack.pop()
        if n.name in seen:
            continue
        seen.add(n.name)
        if n.type == "TEX_IMAGE" and n.image is not None and n.image.size[0] > 0:
            px = np.array(n.image.pixels[:], dtype=np.float32).reshape(-1, n.image.channels)
            col = px[::7, :3].mean(0)
            break
        if n.type == "RGB":
            col = np.array(n.outputs[0].default_value[:3])
            break
        for i in n.inputs:
            stack += [l.from_node for l in i.links]
    return np.clip(col, 0.02, 0.98)


dg = bpy.context.evaluated_depsgraph_get()
new_objs = []
for inst in dg.object_instances:
    ob = inst.object
    if ob.type not in ("MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES"):
        continue
    orig = ob.original
    if orig.hide_render or not inst.show_self:
        continue
    try:
        me = bpy.data.meshes.new_from_object(ob, preserve_all_data_layers=True, depsgraph=dg)
    except RuntimeError:
        continue
    if me is None or len(me.polygons) == 0:
        continue
    cols = [mat_color(s.material) for s in ob.material_slots] or [np.array([.5, .5, .5])]
    me.transform(inst.matrix_world.copy())
    vc = np.full((len(me.vertices), 4), 1.0, np.float32)
    for poly in me.polygons:
        c = cols[min(poly.material_index, len(cols) - 1)]
        for vi in poly.vertices:
            vc[vi, :3] = c
    for a in list(me.color_attributes):
        me.color_attributes.remove(a)
    attr = me.color_attributes.new("kcol", "FLOAT_COLOR", "POINT")
    attr.data.foreach_set("color", vc.ravel())
    me.color_attributes.active_color = attr
    o = bpy.data.objects.new("exp_" + orig.name, me)
    new_objs.append(o)

for o in list(scene.objects):
    bpy.data.objects.remove(o, do_unlink=True)
for o in new_objs:
    scene.collection.objects.link(o)
bpy.context.view_layer.update()
bpy.ops.object.select_all(action="DESELECT")
for o in new_objs:
    o.select_set(True)
bpy.context.view_layer.objects.active = new_objs[0]
if len(new_objs) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
nt = len(obj.data.polygons)
bpy.ops.wm.ply_export(filepath=args.out, export_selected_objects=True, apply_modifiers=False,
                      export_normals=True, export_colors="LINEAR", export_uv=False,
                      export_triangulated_mesh=True, forward_axis="Y", up_axis="Z", ascii_format=False)
print(f"EXPORTED {args.out}: {len(new_objs)} instances joined, {nt} polygons")
