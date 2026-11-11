"""ANB real-time viewport: draws the baked (ANB-shader) objects into Blender's 3D viewport.

The baked objects are rendered by the ANB render server (experiments/realtime/anb_server.py,
running in WSL) and composited here with DEPTH, so Blender's own geometry (room, table) and the
baked objects occlude each other correctly. Works in any viewport shading mode (Solid,
Material Preview, Rendered/EEVEE).

Install: Edit > Preferences > Add-ons > Install from Disk... > this file, enable "ANB Viewport".
Use:     3D Viewport > Sidebar (N) > ANB > Start. The original Target_* objects are hidden in the
         viewport while running (restored on Stop) so they do not draw twice.

Protocol (see anb_server.py): send length-prefixed JSON {w,h,view,proj}; receive length-prefixed
JSON {w,h,ms} + w*h*4 uint8 premultiplied RGBA + w*h float32 window depth, rows bottom-up.
"""
bl_info = {
    "name": "ANB Viewport",
    "author": "kanshader",
    "version": (0, 1, 0),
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


def _client_loop(host, port):
    sock = None
    while not _state["stop"]:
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


# ----------------------------------------------------------------------------- operators / UI
def _set_targets_hidden(scene, hide):
    if hide:
        _state["hidden"] = []
        for c in scene.collection.children_recursive:
            if c.name.startswith("Target_"):
                for o in c.all_objects:
                    if o.type == "MESH" and not o.hide_get():
                        o.hide_set(True)
                        _state["hidden"].append(o.name)
    else:
        for n in _state["hidden"]:
            o = bpy.data.objects.get(n)
            if o is not None:
                o.hide_set(False)
        _state["hidden"] = []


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
        if p.hide_originals:
            _set_targets_hidden(context.scene, True)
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
        _set_targets_hidden(context.scene, False)
        _state["tex"] = None
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
        return {"FINISHED"}


class ANB_Props(bpy.types.PropertyGroup):
    host: bpy.props.StringProperty(name="Host", default="localhost")
    port: bpy.props.IntProperty(name="Port", default=5577, min=1, max=65535)
    scale: bpy.props.FloatProperty(name="Resolution", default=0.5, min=0.1, max=1.0,
                                   description="Render the baked objects at this fraction of "
                                               "the viewport resolution (upsampled)")
    hide_originals: bpy.props.BoolProperty(name="Hide Target_* originals", default=True)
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
        col.prop(p, "hide_originals")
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
        if _state["err"]:
            for k in range(0, min(len(_state["err"]), 180), 60):
                col.label(text=_state["err"][k:k + 60], icon="ERROR" if k == 0 else "BLANK1")


classes = (ANB_Props, ANB_OT_start, ANB_OT_stop, ANB_PT_panel)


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
