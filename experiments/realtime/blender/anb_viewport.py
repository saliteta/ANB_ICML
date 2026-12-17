"""ANB real-time viewport: draws the baked (ANB-shader) objects into Blender's 3D viewport.

The baked objects are rendered by the ANB render server (experiments/realtime/anb_server.py,
running in WSL) and composited here with DEPTH, so Blender's own geometry (room, table) and the
baked objects occlude each other correctly. Works in any viewport shading mode (Solid,
Material Preview, Rendered/EEVEE).

Install: Edit > Preferences > Add-ons > Install from Disk... > this file, enable "ANB Viewport".
Use:     3D Viewport > Sidebar (N) > ANB > Start. While running, the original Target_* objects
         become camera-invisible SHADOW PROXIES (Originals = Shadow proxy): the overlay replaces
         them for the camera, but they still cast shadows, bounce light and show in reflections
         in EEVEE / Cycles (hidden in Solid mode). "Bake ANB colours" stores the model's learned
         diffuse colour on their vertices, and the proxies then wear that colour, so indirect
         light matches the overlay. Everything is restored on Stop.

Protocol (see anb_server.py): send length-prefixed JSON {w,h,view,proj}; receive length-prefixed
JSON {w,h,ms} + w*h*4 uint8 premultiplied RGBA + w*h float32 window depth, rows bottom-up.
"""
bl_info = {
    "name": "ANB Viewport",
    "author": "kanshader",
    "version": (0, 3, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar > ANB",
    "description": "Composite ANB-shader baked objects (from a render server) into the viewport",
    "category": "3D View",
}

import json
import socket
import struct
import threading
import time

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

# Blender's AgX grey curve (scene-linear -> display), tabulated from the scene's own colour
# management (kanshader_export/agx_lut.py). Used to UNDO AgX when Blender colour-manages the
# overlay: the baked objects already output final display colours.
AGX_LIN = [0.0, 0.000244141, 0.000399277, 0.000652993, 0.00106793, 0.00174653, 0.00285635,
           0.00467138, 0.00763975, 0.0124943, 0.0204337, 0.0334181, 0.0546533, 0.0893821,
           0.146179, 0.239066, 0.390979, 0.639421, 1.04573, 1.71023, 2.79698, 4.57429, 7.48097,
           12.2347, 20.009]
AGX_DISP = [0.0, 3e-05, 0.00038, 0.0014, 0.0037, 0.00827, 0.01662, 0.0319, 0.05645, 0.08764,
            0.12698, 0.17619, 0.23996, 0.31914, 0.41651, 0.52274, 0.62148, 0.70557, 0.77684,
            0.83521, 0.88379, 0.92409, 0.95744, 0.98571, 1.0]


def _to_overlay(col, mode):
    """col [N,4] display-space premultiplied RGBA in [0,1] -> what to hand to Blender."""
    if mode == "RAW":
        return col
    a = col[:, 3:4]
    rgb = np.where(a > 0, col[:, :3] / np.maximum(a, 1e-6), 0.0)     # un-premultiply
    if mode == "SRGB":
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    else:                                                              # "AGX"
        lin = np.interp(rgb, AGX_DISP, AGX_LIN)
    out = col.copy()
    out[:, :3] = lin * a                                               # re-premultiply
    return out


_state = {
    "handler": None, "timer": False, "thread": None, "stop": False,
    "req": None, "req_event": threading.Event(),
    "frame": None, "new": False, "lock": threading.Lock(),
    "shader": None, "batch": None, "last_key": None, "hidden": [], "ms": 0.0, "err": "",
    "tex_wh": None,
}


# ----------------------------------------------------------------------------- network thread
def _recv_exact(s, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("server closed")
        buf += chunk
    return bytes(buf)


def _bake_over(sock, target, arr):
    """arr [N,6] float32 (world xyz, world normal) -> (rgb [N,3] display 0..1, n_ok, found)."""
    arr = np.ascontiguousarray(arr, np.float32)
    head = json.dumps({"type": "bake", "target": target, "n": len(arr)}).encode()
    sock.sendall(struct.pack("<I", len(head)) + head + arr.tobytes())
    n = struct.unpack("<I", _recv_exact(sock, 4))[0]
    rep = json.loads(_recv_exact(sock, n))
    rgb = np.frombuffer(_recv_exact(sock, rep["n"] * 12), np.float32).reshape(-1, 3)
    return rgb, rep["ok"], rep.get("found", True)


def _json_over(sock, req):
    """A JSON-only request (gmm_server.py: paint / undo / reset / stats) -> the JSON reply."""
    body = json.dumps(req).encode()
    sock.sendall(struct.pack("<I", len(body)) + body)
    n = struct.unpack("<I", _recv_exact(sock, 4))[0]
    return json.loads(_recv_exact(sock, n))


def _client_loop(host, port):
    sock = None
    while not _state["stop"]:
        jobs = _state.setdefault("bake_jobs", [])
        if jobs:                                     # bakes / paint share this connection
            job = jobs.pop(0)
            try:
                if sock is None:
                    sock = socket.create_connection((host, port), timeout=5)
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sock.settimeout(60)
                if "req" in job:                     # paint edit: the model changed -> re-render
                    rep = _json_over(sock, job["req"])
                    job["result"] = rep
                    if "stats" in rep:
                        _state["paint_stats"] = rep["stats"]
                    _state["last_key"] = None
                    _state["new"] = True
                else:
                    job["result"] = _bake_over(sock, job["target"], job["arr"])
            except Exception as e:
                job["error"] = str(e)
                if sock is not None:
                    sock.close()
                sock = None
            job["done"].set()
            continue
        if not _state["req_event"].wait(0.1):
            continue
        _state["req_event"].clear()
        req = _state["req"]
        if req is None:
            continue
        try:
            if sock is None:
                sock = socket.create_connection((host, port), timeout=5)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(30)
            body = json.dumps(req).encode()
            sock.sendall(struct.pack("<I", len(body)) + body)
            n = struct.unpack("<I", _recv_exact(sock, 4))[0]
            head = json.loads(_recv_exact(sock, n))
            w, h = head["w"], head["h"]
            rgba = np.frombuffer(_recv_exact(sock, w * h * 4), np.uint8)
            depth = np.frombuffer(_recv_exact(sock, w * h * 4), np.float32)
            with _state["lock"]:
                _state["frame"] = (w, h, rgba, depth, req["key"], req["vp"])
                _state["n_frames"] = _state.get("n_frames", 0) + 1
                _state["obj_px"] = int((rgba.reshape(-1, 4)[:, 3] > 0).sum())
                _state["new"] = True
                _state["ms"] = head.get("ms", 0.0)
                _state["err"] = ""
        except Exception as e:                       # keep running; retry on the next request
            _state["err"] = str(e)
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
            sock = None
            time.sleep(0.5)
    if sock is not None:
        sock.close()


def _redraw_timer():
    """Main-thread poll: when a new frame arrived, redraw the 3D viewports."""
    if _state["stop"]:
        return None
    _update_proxy_solid()
    settle = bpy.context.scene.anb_viewport.settle if bpy.context.scene else 0.3
    rest = _state.get("low_res") and time.time() - _state.get("moved_at", 0.0) >= settle
    if _state["new"] or rest:                         # rest: redraw once to fetch the full frame
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    return 0.016


# ----------------------------------------------------------------------------- drawing
def _make_shader():
    """Depth-based reprojection ("timewarp"): every pixel of the received frame is a vertex,
    lifted to world space with the camera the frame was RENDERED for, then projected with the
    CURRENT viewport camera. Objects stay locked to the scene while the next frame is in
    flight; rasterized depth is tested against Blender's own geometry."""
    iface = gpu.types.GPUStageInterfaceInfo("anb_iface")
    iface.smooth("VEC2", "v_uv")
    iface.smooth("FLOAT", "v_valid")
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, "VEC2", "uv")
    info.vertex_out(iface)
    info.sampler(0, "FLOAT_2D", "color_tex")
    info.sampler(1, "FLOAT_2D", "depth_tex")
    info.push_constant("MAT4", "old_inv")
    info.push_constant("MAT4", "cur_vp")
    info.push_constant("FLOAT", "rev")
    info.fragment_out(0, "VEC4", "FragColor")
    try:
        info.depth_write("ANY")
    except Exception:
        pass
    info.vertex_source(
        "void main() {\n"
        "  float d = textureLod(depth_tex, uv, 0.0).r;\n"
        "  v_uv = uv;\n"
        "  v_valid = d < 0.99999 ? 1.0 : 0.0;\n"
        "  vec4 w = old_inv * vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);\n"
        "  w /= w.w;\n"
        "  gl_Position = cur_vp * vec4(w.xyz, 1.0);\n"
        "}\n")
    info.fragment_source(
        "void main() {\n"
        "  if (v_valid < 0.999) { discard; }\n"
        "  vec4 c = texture(color_tex, v_uv);\n"
        "  if (c.a <= 0.0) { discard; }\n"
        "  gl_FragDepth = rev > 0.5 ? 1.0 - gl_FragCoord.z : gl_FragCoord.z;\n"
        "  FragColor = c;\n"
        "}\n")
    return gpu.shader.create_from_info(info)


def _make_flat_shader():
    """Fallback without reprojection: fullscreen quad, depth written from the server's depth."""
    iface = gpu.types.GPUStageInterfaceInfo("anb_flat_iface")
    iface.smooth("VEC2", "uv")
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, "VEC2", "pos")
    info.vertex_out(iface)
    info.sampler(0, "FLOAT_2D", "color_tex")
    info.sampler(1, "FLOAT_2D", "depth_tex")
    info.push_constant("FLOAT", "rev")
    info.fragment_out(0, "VEC4", "FragColor")
    try:
        info.depth_write("ANY")
    except Exception:
        pass
    info.vertex_source("void main() { uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }")
    info.fragment_source(
        "void main() {\n"
        "  vec4 c = texture(color_tex, uv);\n"
        "  if (c.a <= 0.0) { discard; }\n"
        "  float d = texture(depth_tex, uv).r;\n"
        "  gl_FragDepth = rev > 0.5 ? 1.0 - d : d;\n"
        "  FragColor = c;\n"
        "}\n")
    sh = gpu.shader.create_from_info(info)
    return sh, batch_for_shader(sh, "TRI_FAN", {"pos": [(-1, -1), (1, -1), (1, 1), (-1, 1)]})


def _grid_batch(shader, w, h):
    """One vertex per pixel centre, two triangles per pixel cell (cached per resolution)."""
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    uv = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)          # row-major, rows bottom-up
    i = np.arange(w * h, dtype=np.int32).reshape(h, w)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]
    tris = np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3),
                           np.stack([a, d, c], -1).reshape(-1, 3)])
    fmt = gpu.types.GPUVertFormat()
    fmt.attr_add(id="uv", comp_type="F32", len=2, fetch_mode="FLOAT")
    vbo = gpu.types.GPUVertBuf(fmt, len(uv))
    vbo.attr_fill("uv", uv)
    ibo = gpu.types.GPUIndexBuf(type="TRIS", seq=tris)
    return gpu.types.GPUBatch(type="TRIS", buf=vbo, elem=ibo)


def _image(name, w, h):
    img = bpy.data.images.get(name)
    if img is None:
        img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True)
        img.colorspace_settings.name = "Non-Color"
    elif tuple(img.size) != (w, h):
        img.scale(w, h)
    return img


def _upload(frame, mode="RAW"):
    w, h, rgba, depth, _key, _vp = frame
    col = _to_overlay(rgba.astype(np.float32).reshape(-1, 4) * (1.0 / 255.0), mode).ravel()
    dep = np.empty((h * w, 4), np.float32)
    dep[:, 0] = depth
    dep[:, 1:] = 0.0
    ci = _image("ANB_color", w, h)
    di = _image("ANB_depth", w, h)
    ci.pixels.foreach_set(col)
    di.pixels.foreach_set(dep.ravel())
    ci.update()
    di.update()
    return gpu.texture.from_image(ci), gpu.texture.from_image(di)


def _draw():
    try:
        _draw_impl()
    except Exception as e:                           # never fail silently: show it in the panel
        import traceback
        _state["err"] = f"draw: {type(e).__name__}: {e}"
        if _state.get("last_tb") != _state["err"]:
            _state["last_tb"] = _state["err"]
            traceback.print_exc()


def _draw_impl():
    ctx = bpy.context
    region, rv3d = ctx.region, ctx.region_data
    if region is None or rv3d is None:
        return
    props = ctx.scene.anb_viewport
    view = [v for row in rv3d.view_matrix for v in row]
    proj = [v for row in rv3d.window_matrix for v in row]
    cam = (region.width, region.height, tuple(round(x, 6) for x in view),
           tuple(round(x, 6) for x in proj))
    now = time.time()
    if cam != _state.get("last_cam"):
        _state["last_cam"] = cam
        _state["moved_at"] = now
    moving = now - _state.get("moved_at", 0.0) < props.settle
    s = max(0.1, min(1.0, props.scale))
    if moving:
        s = max(0.08, s * props.motion_scale)        # cheap preview while the camera moves
    _state["low_res"] = moving
    w, h = max(8, int(region.width * s)), max(8, int(region.height * s))
    key = (w, h) + cam[2:]
    if key != _state["last_key"]:                    # camera moved or resolution changed
        _state["last_key"] = key
        vp = rv3d.window_matrix @ rv3d.view_matrix          # camera this frame is rendered for
        _state["req"] = {"w": w, "h": h, "view": view, "proj": proj, "key": hash(key),
                         "vp": [v for row in vp for v in row]}
        _state["req_event"].set()
    with _state["lock"]:
        frame = _state["frame"]
        new = _state["new"]
        _state["new"] = False
    if frame is None:
        return
    if new or _state.get("tex") is None or _state.get("tex_mode") != props.color_mode:
        _state["tex"] = _upload(frame, props.color_mode)
        _state["tex_mode"] = props.color_mode
    ctex, dtex = _state["tex"]
    mode = props.depth_mode
    if mode == "AUTO":                               # EEVEE (Material / Rendered) uses reversed-Z
        space = ctx.space_data
        shading = getattr(getattr(space, "shading", None), "type", "SOLID")
        mode = "REVERSED" if shading in ("MATERIAL", "RENDERED") else "NORMAL"
    rev = 1.0 if mode == "REVERSED" else 0.0
    gpu.state.depth_test_set({"NORMAL": "LESS_EQUAL", "REVERSED": "GREATER_EQUAL",
                              "OFF": "NONE"}[mode])
    gpu.state.depth_mask_set(mode != "OFF")
    gpu.state.blend_set("ALPHA_PREMULT")
    if not props.reproject:                           # fallback: plain fullscreen composite
        if _state.get("flat") is None:
            _state["flat"] = _make_flat_shader()
        fsh, fb = _state["flat"]
        fsh.bind()
        fsh.uniform_sampler("color_tex", ctex)
        fsh.uniform_sampler("depth_tex", dtex)
        fsh.uniform_float("rev", rev)
        fb.draw(fsh)
    else:
        if _state["shader"] is None:
            _state["shader"] = _make_shader()
        sh = _state["shader"]
        fw, fh = frame[0], frame[1]
        if _state.get("grid_wh") != (fw, fh):
            _state["batch"] = _grid_batch(sh, fw, fh)
            _state["grid_wh"] = (fw, fh)
        from mathutils import Matrix
        old_vp = Matrix([frame[5][r * 4:r * 4 + 4] for r in range(4)])
        sh.bind()
        sh.uniform_sampler("color_tex", ctex)
        sh.uniform_sampler("depth_tex", dtex)
        sh.uniform_float("old_inv", old_vp.inverted())
        sh.uniform_float("cur_vp", rv3d.window_matrix @ rv3d.view_matrix)
        sh.uniform_float("rev", rev)
        _state["batch"].draw(sh)
    gpu.state.blend_set("NONE")
    gpu.state.depth_mask_set(False)
    gpu.state.depth_test_set("NONE")


# ----------------------------------------------------------------------------- originals / proxies
# The overlay is a 2D image, so it cannot cast shadows or appear in reflections. The original
# Target_* meshes therefore stay in the scene as PROXIES: invisible to the camera (the overlay
# replaces them there) but still visible to shadow / diffuse / glossy / transmission rays, so
# EEVEE and Cycles draw their shadows and bounce light. Optionally they wear a material coloured
# with the ANB model's own learned diffuse colour (Bake ANB colours), so that indirect light and
# reflections of them match the overlay. Everything is restored on Stop.
BAKE_ATTR = "ANB_diffuse"
PROXY_MAT = "ANB_proxy"


def _target_meshes(scene):
    for c in scene.collection.children_recursive:
        if c.name.startswith("Target_"):
            for o in c.all_objects:
                if o.type == "MESH":
                    yield c.name[len("Target_"):], o


def _proxy_material():
    m = bpy.data.materials.get(PROXY_MAT)
    if m is not None:
        return m
    m = bpy.data.materials.new(PROXY_MAT)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    attr = nt.nodes.new("ShaderNodeVertexColor")             # "Color Attribute" node
    attr.layer_name = BAKE_ATTR
    bsdf.inputs["Roughness"].default_value = 0.5
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    attr.location, bsdf.location, out.location = (-400, 0), (-150, 0), (200, 0)
    return m


def _set_originals(scene, mode, use_baked, on):
    """mode HIDE: hide the originals (old behaviour, no shadows) | PROXY: camera-invisible
    shadow/light proxies | SHOW: leave them alone. on=False restores everything."""
    if on:
        _state["saved"] = []
        proxy_mat = _proxy_material() if (mode == "PROXY" and use_baked) else None
        for _, o in _target_meshes(scene):
            if o.hide_get() and mode != "SHOW":
                continue                                     # already hidden by the user
            rec = {"name": o.name, "hide": o.hide_get(), "cam": o.visible_camera, "mats": None}
            if mode == "HIDE":
                o.hide_set(True)
            elif mode == "PROXY":
                o.visible_camera = False
                if proxy_mat is not None and BAKE_ATTR in o.data.color_attributes:
                    rec["mats"] = [s.material for s in o.material_slots]
                    if not o.material_slots:
                        o.data.materials.append(proxy_mat)
                    for s in o.material_slots:
                        s.material = proxy_mat
            _state["saved"].append(rec)
        _state["proxy_solid_hidden"] = False
    else:
        for rec in _state.get("saved", []):
            o = bpy.data.objects.get(rec["name"])
            if o is None:
                continue
            o.hide_set(rec["hide"])
            o.visible_camera = rec["cam"]
            if rec["mats"] is not None:
                if not rec["mats"]:
                    o.data.materials.pop()
                for s, m in zip(o.material_slots, rec["mats"]):
                    s.material = m
        _state["saved"] = []


def _update_proxy_solid():
    """Solid shading ignores ray visibility, so a PROXY would draw on top of the overlay there:
    hide the proxies while every 3D viewport is in Solid mode, show them otherwise."""
    if not _state.get("saved") or _state.get("orig_mode") != "PROXY":
        return
    shadings = [getattr(a.spaces.active.shading, "type", "SOLID")
                for w in bpy.context.window_manager.windows for a in w.screen.areas
                if a.type == "VIEW_3D"]
    want = bool(shadings) and all(s in ("SOLID", "WIREFRAME") for s in shadings)
    if want != _state.get("proxy_solid_hidden", False):
        for rec in _state["saved"]:
            o = bpy.data.objects.get(rec["name"])
            if o is not None:
                o.hide_set(want or rec["hide"])
        _state["proxy_solid_hidden"] = want


def _srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class ANB_OT_bake(bpy.types.Operator):
    """Ask the render server for the ANB model's learned diffuse colour at every vertex of the
    Target_* meshes and store it as the colour attribute ANB_diffuse (used by the proxy
    material, so shadows' bounce light and reflections of the objects match the overlay)"""
    bl_idname = "anb.bake"
    bl_label = "Bake ANB colours"

    def execute(self, context):
        p = context.scene.anb_viewport
        sock = None
        n_obj = n_ok = n_all = 0
        missing = set()
        try:
            for target, o in _target_meshes(context.scene):
                me = o.data
                nv = len(me.vertices)
                if nv == 0:
                    continue
                co = np.empty(nv * 3, np.float32)
                me.vertices.foreach_get("co", co)
                nr = np.empty(nv * 3, np.float32)
                me.vertices.foreach_get("normal", nr)
                M = np.array(o.matrix_world, np.float64)
                co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
                nr = nr.reshape(-1, 3) @ np.linalg.inv(M[:3, :3])        # normals: inverse-T
                arr = np.concatenate([co, nr], 1).astype(np.float32)
                if _state["handler"] is not None:                       # viewport running
                    job = {"target": target, "arr": arr, "done": threading.Event()}
                    _state.setdefault("bake_jobs", []).append(job)
                    if not job["done"].wait(120):
                        raise TimeoutError("bake timed out")
                    if "error" in job:
                        raise RuntimeError(job["error"])
                    rgb, ok, found = job["result"]
                else:
                    if sock is None:
                        sock = socket.create_connection((p.host, p.port), timeout=10)
                        sock.settimeout(120)
                    rgb, ok, found = _bake_over(sock, target, arr)
                if not found:
                    missing.add(target)
                    continue
                lin = np.clip(_srgb_to_linear(np.clip(rgb, 0, 1)), 0, 1)
                attr = me.color_attributes.get(BAKE_ATTR)
                if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_COLOR":
                    if attr is not None:
                        me.color_attributes.remove(attr)
                    attr = me.color_attributes.new(BAKE_ATTR, "FLOAT_COLOR", "POINT")
                rgba = np.concatenate([lin, np.ones((nv, 1))], 1).astype(np.float32)
                attr.data.foreach_set("color", rgba.ravel())
                me.update()
                n_obj += 1
                n_ok += ok
                n_all += nv
        except Exception as e:
            self.report({"ERROR"}, f"ANB bake failed: {e}")
            return {"CANCELLED"}
        finally:
            if sock is not None:
                sock.close()
        msg = f"ANB colours baked on {n_obj} meshes ({n_ok:,}/{n_all:,} vertices on the surface)"
        if missing:
            msg += f"; server has no model for: {', '.join(sorted(missing))}"
        self.report({"INFO"}, msg)
        _state["bake_msg"] = msg
        return {"FINISHED"}


# ----------------------------------------------------------------------------- operators / UI


class ANB_OT_start(bpy.types.Operator):
    bl_idname = "anb.start"
    bl_label = "Start ANB viewport"

    def execute(self, context):
        if _state["handler"] is not None:
            return {"CANCELLED"}
        p = context.scene.anb_viewport
        _state.update(stop=False, frame=None, new=False, last_key=None, tex=None, err="",
                      grid_wh=None, batch=None, n_frames=0, obj_px=0, flat=None, shader=None)
        t = threading.Thread(target=_client_loop, args=(p.host, p.port), daemon=True)
        t.start()
        _state["thread"] = t
        _state["handler"] = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")
        bpy.app.timers.register(_redraw_timer, first_interval=0.05)
        _state["orig_mode"] = p.originals
        _set_originals(context.scene, p.originals, p.use_baked, True)
        _update_proxy_solid()
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
        return {"FINISHED"}


class ANB_OT_stop(bpy.types.Operator):
    bl_idname = "anb.stop"
    bl_label = "Stop ANB viewport"

    def execute(self, context):
        _state["stop"] = True
        if _state["handler"] is not None:
            bpy.types.SpaceView3D.draw_handler_remove(_state["handler"], "WINDOW")
            _state["handler"] = None
        _set_originals(context.scene, _state.get("orig_mode", "HIDE"), False, False)
        _state["tex"] = None
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
        return {"FINISHED"}


# ----------------------------------------------------------------------------- 2D GMM paint
# Needs experiments/realtime/gmm_server.py (the 2D-GMM-only server). A stroke is ray-cast onto
# the Target_* meshes (the proxies: same geometry as the model) and streamed to the server,
# which ADDS small disks along it; the overlay then re-renders.

def _paint_job(req):
    if _state["handler"] is None:
        return False
    _state.setdefault("bake_jobs", []).append({"req": req, "done": threading.Event()})
    return True


def _paint_trees(scene):
    """World-space BVH of every Target_* mesh (built from the mesh data: works while hidden)."""
    from mathutils.bvhtree import BVHTree
    trees = []
    for _t, o in _target_meshes(scene):
        me = o.data
        M = o.matrix_world
        verts = [M @ v.co for v in me.vertices]
        polys = [tuple(p.vertices) for p in me.polygons]
        if polys:
            trees.append(BVHTree.FromPolygons(verts, polys))
    return trees


class ANB_OT_paint(bpy.types.Operator):
    """Paint on the 2D GMM: LMB drag adds small disks along the stroke (only there).
    Ctrl+Z undoes the last stroke; Esc / RMB leaves paint mode; MMB / wheel still navigate"""
    bl_idname = "anb.paint"
    bl_label = "Paint 2D GMM"

    def invoke(self, context, event):
        if _state["handler"] is None:
            self.report({"ERROR"}, "Start the ANB viewport first (connected to gmm_server.py)")
            return {"CANCELLED"}
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "Run from a 3D Viewport")
            return {"CANCELLED"}
        self.trees = _paint_trees(context.scene)
        if not self.trees:
            self.report({"ERROR"}, "No mesh in a Target_* collection to paint on")
            return {"CANCELLED"}
        self.area = context.area
        self.down = False
        self.begin = True
        self.pending = []
        self.sent_at = 0.0
        context.window_manager.modal_handler_add(self)
        context.window.cursor_modal_set("PAINT_BRUSH")
        context.workspace.status_text_set(
            "ANB paint: LMB drag = stroke | Ctrl+Z = undo stroke | Esc / RMB = exit")
        return {"RUNNING_MODAL"}

    def _hit(self, event):
        from bpy_extras import view3d_utils
        for region in self.area.regions:
            if region.type != "WINDOW":
                continue
            x, y = event.mouse_x - region.x, event.mouse_y - region.y
            if not (0 <= x < region.width and 0 <= y < region.height):
                continue
            rv3d = self.area.spaces.active.region_3d
            o = view3d_utils.region_2d_to_origin_3d(region, rv3d, (x, y))
            d = view3d_utils.region_2d_to_vector_3d(region, rv3d, (x, y))
            best = None
            for t in self.trees:
                loc, _n, _i, dist = t.ray_cast(o, d)
                if loc is not None and (best is None or dist < best[1]):
                    best = (loc, dist)
            return None if best is None else best[0]
        return None

    def _send(self, context, force=False):
        now = time.time()
        if not self.pending or (not force and now - self.sent_at < 1 / 30):
            return
        p = context.scene.anb_viewport
        _paint_job({"type": "paint", "points": [list(v) for v in self.pending],
                    "width": float(p.paint_width), "color": list(p.paint_color),
                    "begin": self.begin})
        self.begin = False
        self.pending = []
        self.sent_at = now

    def _end(self, context):
        context.window.cursor_modal_restore()
        context.workspace.status_text_set(None)

    def modal(self, context, event):
        if _state["handler"] is None or (event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS"):
            self._send(context, force=True)
            self._end(context)
            return {"FINISHED"}
        if event.type == "Z" and event.ctrl and event.value == "PRESS":
            _paint_job({"type": "undo"})
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                loc = self._hit(event)
                if loc is None:
                    return {"PASS_THROUGH"}
                self.down, self.begin, self.pending = True, True, [loc]
                self._send(context, force=True)
                return {"RUNNING_MODAL"}
            if event.value == "RELEASE" and self.down:
                self.down = False
                self._send(context, force=True)
                return {"RUNNING_MODAL"}
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"} and self.down:
            loc = self._hit(event)
            if loc is None:                          # left the surface: the stroke restarts
                self._send(context, force=True)
                self.begin = True
            else:
                self.pending.append(loc)
                self._send(context)
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}


class ANB_OT_paint_undo(bpy.types.Operator):
    """Remove the last painted stroke (its disks and its candidate updates)"""
    bl_idname = "anb.paint_undo"
    bl_label = "Undo stroke"

    def execute(self, context):
        return {"FINISHED"} if _paint_job({"type": "undo"}) else {"CANCELLED"}


class ANB_OT_paint_clear(bpy.types.Operator):
    """Remove all painted disks: back to the trained model"""
    bl_idname = "anb.paint_clear"
    bl_label = "Clear paint"

    def execute(self, context):
        return {"FINISHED"} if _paint_job({"type": "reset"}) else {"CANCELLED"}


class ANB_Props(bpy.types.PropertyGroup):
    paint_color: bpy.props.FloatVectorProperty(
        name="Colour", subtype="COLOR_GAMMA", size=3, min=0.0, max=1.0, default=(0.85, 0.1, 0.1),
        description="Brush colour (display colour, as the overlay shows it)")
    paint_width: bpy.props.FloatProperty(
        name="Width", default=0.002, min=1e-5, soft_max=0.05, subtype="DISTANCE", precision=4,
        description="Stroke width on the surface (scene units)")
    host: bpy.props.StringProperty(name="Host", default="localhost")
    port: bpy.props.IntProperty(name="Port", default=5577, min=1, max=65535)
    scale: bpy.props.FloatProperty(name="Resolution", default=0.5, min=0.1, max=1.0,
                                   description="Render the baked objects at this fraction of "
                                               "the viewport resolution (upsampled)")
    originals: bpy.props.EnumProperty(
        name="Originals",
        description="What happens to the original Target_* meshes while the overlay runs",
        items=[("PROXY", "Shadow proxy", "Invisible to the camera but still cast shadows, "
                                        "light bounce and reflections (EEVEE / Cycles); "
                                        "hidden in Solid mode"),
               ("HIDE", "Hide", "Hide them (no shadows from the baked objects)"),
               ("SHOW", "Show", "Leave them as they are (diagnostic)")],
        default="PROXY")
    use_baked: bpy.props.BoolProperty(
        name="ANB colours on proxies", default=True,
        description="Proxies wear a material coloured by the ANB model's learned diffuse colour "
                    "(needs Bake ANB colours once), so bounce light and reflections match")
    motion_scale: bpy.props.FloatProperty(name="While moving", default=0.33, min=0.1, max=1.0,
                                          description="Resolution factor while the camera moves")
    settle: bpy.props.FloatProperty(name="Settle (s)", default=0.3, min=0.05, max=2.0,
                                    description="Fetch the full-resolution frame after the "
                                                "camera has been still this long")
    depth_mode: bpy.props.EnumProperty(
        name="Depth",
        description="How the baked objects are depth-tested against Blender's geometry",
        items=[("AUTO", "Auto", "Reversed in Material Preview / Rendered (EEVEE), normal in Solid"),
               ("NORMAL", "Normal", "Standard depth (0 near, 1 far): Solid mode"),
               ("REVERSED", "Reversed", "Reversed depth (1 near, 0 far): try this for EEVEE "
                                        "Material Preview / Rendered"),
               ("OFF", "Off (always on top)", "No occlusion test (diagnostic)")],
        default="AUTO")
    reproject: bpy.props.BoolProperty(name="Reprojection", default=True,
                                      description="Re-project the last frame to the current camera "
                                                  "using its depth (keeps objects locked while moving)")
    color_mode: bpy.props.EnumProperty(
        name="Colour",
        description="The baked objects output final DISPLAY colours (trained on AgX renders). "
                    "If Blender colour-manages the overlay, undo its view transform here",
        items=[("AGX", "Undo AgX", "Invert Blender's AgX view transform (scene uses AgX)"),
               ("SRGB", "Undo sRGB", "Invert the Standard sRGB curve"),
               ("RAW", "As-is", "Hand the colours over unchanged")],
        default="AGX")


class ANB_PT_panel(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ANB"
    bl_label = "ANB Viewport"

    def draw(self, context):
        p = context.scene.anb_viewport
        col = self.layout.column()
        col.prop(p, "host")
        col.prop(p, "port")
        col.prop(p, "scale")
        col.prop(p, "motion_scale")
        col.prop(p, "settle")
        col.prop(p, "originals")
        if p.originals == "PROXY":
            col.prop(p, "use_baked")
        col.operator("anb.bake", icon="BRUSH_DATA")
        if _state.get("bake_msg"):
            col.label(text=_state["bake_msg"][:60], icon="INFO")
        col.prop(p, "color_mode")
        col.prop(p, "reproject")
        col.prop(p, "depth_mode")
        if _state["handler"] is None:
            col.operator("anb.start", icon="PLAY")
        else:
            col.operator("anb.stop", icon="PAUSE")
            col.label(text=f"server {_state['ms']:.0f} ms/frame")
            fr = _state.get("frame")
            col.label(text=f"frames {_state.get('n_frames', 0)}  "
                           f"size {fr[0] if fr else 0}x{fr[1] if fr else 0}  "
                           f"object px {_state.get('obj_px', 0)}")
            box = col.box()
            box.label(text="2D GMM paint (gmm_server.py)", icon="BRUSH_DATA")
            box.prop(p, "paint_color")
            box.prop(p, "paint_width")
            box.operator("anb.paint", icon="BRUSHES_ALL")
            row = box.row()
            row.operator("anb.paint_undo", icon="LOOP_BACK")
            row.operator("anb.paint_clear", icon="TRASH")
            st = _state.get("paint_stats")
            if st:
                box.label(text=f"trained disks {st['base_disks']:,} ({st['base_mb']:.1f} MB)")
                box.label(text=f"painted +{st['painted_disks']:,} disks "
                               f"(+{st['added_kb']:.0f} KB), {st['strokes']} strokes")
        if _state["err"]:
            for k in range(0, min(len(_state["err"]), 180), 60):
                col.label(text=_state["err"][k:k + 60], icon="ERROR" if k == 0 else "BLANK1")


classes = (ANB_Props, ANB_OT_start, ANB_OT_stop, ANB_OT_bake, ANB_OT_paint, ANB_OT_paint_undo,
           ANB_OT_paint_clear, ANB_PT_panel)


def register():
    # re-running this file (Text Editor > Run Script) must replace an older registration cleanly
    for c in classes:
        old = getattr(bpy.types, c.__name__, None)
        if old is not None:
            try:
                bpy.utils.unregister_class(old)
            except Exception:
                pass
    if hasattr(bpy.types.Scene, "anb_viewport"):
        try:
            del bpy.types.Scene.anb_viewport
        except Exception:
            pass
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.anb_viewport = bpy.props.PointerProperty(type=ANB_Props)


def unregister():
    _state["stop"] = True
    if _state["handler"] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_state["handler"], "WINDOW")
        _state["handler"] = None
    del bpy.types.Scene.anb_viewport
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
