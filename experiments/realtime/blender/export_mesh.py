"""Import a glTF exactly like render_circle.py does, report the world/colour settings, then export
ONE merged triangulated PLY (world space = the frame of transforms.json) with vertex normals and a
vertex colour = the average base colour of each face's material (diffuse warm start only).

blender -b Untitled.blend --python export_mesh.py -- --import-model X.gltf --out X.ply
"""
import bpy, sys, argparse, json
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
p = argparse.ArgumentParser()
p.add_argument("--import-model", required=True)
p.add_argument("--out", required=True)
args = p.parse_args(argv)
scene = bpy.context.scene

# ---- world / colour management report ----
w = scene.world
info = {"view_transform": scene.view_settings.view_transform, "look": scene.view_settings.look,
        "exposure": scene.view_settings.exposure, "gamma": scene.view_settings.gamma,
        "film_transparent": scene.render.film_transparent,
        "film_transparent_glass": getattr(scene.cycles, "film_transparent_glass", None), "world": []}
for n in w.node_tree.nodes:
    d = {"type": n.type, "name": n.name}
    if n.type == "BACKGROUND":
        d["strength"] = n.inputs["Strength"].default_value
    if n.type == "MAPPING":
        d["rotation"] = list(n.inputs["Rotation"].default_value); d["scale"] = list(n.inputs["Scale"].default_value)
    if n.type == "TEX_ENVIRONMENT":
        d["image"] = n.image.filepath if n.image else None
    info["world"].append(d)
print("WORLDINFO " + json.dumps(info))

# ---- import exactly as render_circle.py ----
keep = scene.camera
for o in list(scene.objects):
    if o != keep:
        bpy.data.objects.remove(o, do_unlink=True)
before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=args.import_model)
new = [o for o in bpy.data.objects if o not in before]
for o in new:
    if o.type in ("CAMERA", "LIGHT"):
        bpy.data.objects.remove(o, do_unlink=True)
scene.frame_set(scene.frame_start)

def mat_color(mat):
    """Average base colour (linear) of a material: its base-colour image if any, else the value."""
    if mat is None or not mat.use_nodes:
        return np.array([0.5, 0.5, 0.5])
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return np.array([0.5, 0.5, 0.5])
    sock = bsdf.inputs["Base Color"]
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
        for i in n.inputs:
            stack += [l.from_node for l in i.links]
    return np.clip(col, 0.02, 0.98)

meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.visible_get()]
for o in meshes:
    me = o.data
    cols = [mat_color(s.material) for s in o.material_slots] or [np.array([.5, .5, .5])]
    attr = me.color_attributes.new("kcol", "FLOAT_COLOR", "POINT")
    vc = np.full((len(me.vertices), 4), 1.0, np.float32)
    for poly in me.polygons:
        c = cols[min(poly.material_index, len(cols) - 1)]
        for vi in poly.vertices:
            vc[vi, :3] = c
    attr.data.foreach_set("color", vc.ravel())
    me.color_attributes.active_color = attr
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
nt = len(obj.data.polygons)
bpy.ops.wm.ply_export(filepath=args.out, export_selected_objects=True, apply_modifiers=True,
                      export_normals=True, export_colors="LINEAR", export_uv=False,
                      export_triangulated_mesh=True, forward_axis="Y", up_axis="Z", ascii_format=False)
print(f"EXPORTED {args.out}: {len(meshes)} meshes joined, {nt} polygons")
