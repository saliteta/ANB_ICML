"""Blender scene for the "paint fine detail" demo: UV texture vs 2D GMM, side by side.

Builds (in the open .blend, replacing its objects):
  Target_GMM / GMM     the training mesh at the origin = the 2D GMM's ray-cast proxy. The ANB
                       Viewport add-on draws the 2D GMM there (gmm_server.py renders it).
  UV_texture / UV      the same mesh with the trained UV texture (uvtex.png, an image texture
                       -> Emission material, so it shows the texture's colour unlit, like the
                       GMM overlay), shifted along +X. Paint it with Blender's own Texture Paint.
  two labels, Standard view transform (both sides then display their stored colours as-is).

Run inside Blender (Scripting > Text Editor > Open > Run Script). Assets: mesh.obj / uvtex.png
next to this script if present, else ASSETS below; or
  blender --python setup_paint_demo.py -- <assets dir> [x offset]
<assets dir> = the output of experiments/realtime/export_paint_assets.py (mesh.obj, uvtex.png);
from Windows Blender a WSL folder is \\\\wsl.localhost\\<distro>\\home\\...
"""
import os
import sys

import bpy

ASSETS = r"\\wsl.localhost\Ubuntu-22.04\home\saliteta\workspace\ANB\render_assets\blender_paint\hotdog"
OFFSET = 2.7                                   # UV copy shifted along +X (scene units)



def _script_dir():
    """Folder of this script, also when run from Blender's Text Editor."""
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:
        pass
    sd = getattr(bpy.context, "space_data", None)
    t = getattr(sd, "text", None)
    return os.path.dirname(bpy.path.abspath(t.filepath)) if t is not None and t.filepath else ""


# assets next to this script (e.g. a copy on the Windows desktop) win over the WSL default
_here = _script_dir()
if _here and os.path.exists(os.path.join(_here, "mesh.obj")):
    ASSETS = _here

if "--" in sys.argv:
    args = sys.argv[sys.argv.index("--") + 1:]
    if args:
        ASSETS = args[0]
    if len(args) > 1:
        OFFSET = float(args[1])


def collection(name):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if c.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(c)
    return c


def import_obj(path, name, coll):
    before = set(bpy.data.objects)
    # raw coordinates: the OBJ is already in the server's (Blender, Z-up) world frame
    bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    o = next(x for x in bpy.data.objects if x not in before)
    o.name = name
    for c in list(o.users_collection):
        c.objects.unlink(o)
    coll.objects.link(o)
    for poly in o.data.polygons:
        poly.use_smooth = True
    return o


def label(text, loc, coll):
    cu = bpy.data.curves.new(text, "FONT")
    cu.body = text
    cu.size = 0.18
    cu.align_x = "CENTER"
    o = bpy.data.objects.new("Label " + text, cu)
    o.location = loc
    o.rotation_euler = (1.5708, 0.0, 0.0)
    coll.objects.link(o)


def main():
    sc = bpy.context.scene
    for o in list(sc.objects):
        if o.type != "CAMERA" and o.type != "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)
    mesh = os.path.join(ASSETS, "mesh.obj")
    tex = os.path.join(ASSETS, "uvtex.png")

    gmm = import_obj(mesh, "GMM", collection("Target_GMM"))
    for s in gmm.material_slots:
        s.material = None

    uv = import_obj(mesh, "UV", collection("UV_texture"))
    uv.location.x += OFFSET
    img = bpy.data.images.load(tex, check_existing=True)
    img.colorspace_settings.name = "sRGB"
    m = bpy.data.materials.new("UV_texture")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    ti = nt.nodes.new("ShaderNodeTexImage")
    ti.image = img
    ti.interpolation = "Linear"                 # bilinear, as trained (field.tex_filter=linear)
    nt.links.new(ti.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    ti.location, em.location, out.location = (-400, 0), (-100, 0), (150, 0)
    nt.nodes.active = ti                        # Texture Paint paints this image
    uv.data.materials.clear()
    uv.data.materials.append(m)

    lab = collection("Labels")
    r = img.size[0]
    label(f"UV texture {r}x{r}", (OFFSET, -1.45, 0.45), lab)
    label("2D GMM (ours)", (0.0, -1.45, 0.45), lab)

    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    if hasattr(sc, "anb_viewport"):            # the add-on is installed: match its colour handling
        sc.anb_viewport.color_mode = "SRGB"
        sc.anb_viewport.originals = "HIDE"
        sc.anb_viewport.scale = 1.0
    for area in bpy.context.screen.areas if bpy.context.screen else []:
        if area.type == "VIEW_3D":
            area.spaces.active.shading.type = "MATERIAL"
    print(f"[setup] GMM proxy + UV copy (x+{OFFSET}) from {ASSETS}, texture {r}x{r}")


main()
