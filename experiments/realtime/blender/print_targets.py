import bpy
from mathutils import Vector
for c in bpy.context.scene.collection.children:
    if not c.name.startswith("Target_"):
        continue
    pts = [o.matrix_world @ Vector(v) for o in c.all_objects if o.type == "MESH" for v in o.bound_box]
    mn = Vector([min(p[i] for p in pts) for i in range(3)]); mx = Vector([max(p[i] for p in pts) for i in range(3)])
    cen = (mn + mx) / 2
    print(f"TARGET {c.name[7:]:22s} center ({cen.x:+.3f}, {cen.y:+.3f}, {cen.z:+.3f}) hidden_render={c.hide_render}")
