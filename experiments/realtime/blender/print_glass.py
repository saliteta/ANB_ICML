import bpy, sys
t = sys.argv[sys.argv.index("--") + 1]
col = bpy.data.collections["Target_" + t]
mats = {s.material for o in col.all_objects if o.type == "MESH" for s in o.material_slots if s.material}
for m in sorted(mats, key=lambda m: m.name):
    b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m.use_nodes else None
    if b is None:
        print(f"MAT {m.name}: no principled"); continue
    g = lambda k: (round(b.inputs[k].default_value, 3) if not hasattr(b.inputs[k].default_value, "__len__") else [round(x, 3) for x in b.inputs[k].default_value][:3], bool(b.inputs[k].links)) if k in b.inputs else None
    print(f"MAT {m.name}: alpha {g('Alpha')} transmission {g('Transmission Weight')} ior {g('IOR')} rough {g('Roughness')} metal {g('Metallic')} base {g('Base Color')} | blend {getattr(m, 'surface_render_method', getattr(m, 'blend_method', '?'))}")
