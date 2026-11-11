import sys, importlib.util, traceback, numpy as np
spec = importlib.util.spec_from_file_location("anb_viewport", sys.argv[sys.argv.index("--") + 1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import gpu
try:
    gpu.init()
except Exception as e:
    print("gpu.init:", e)
from mathutils import Matrix
print("GPU backend:", gpu.platform.backend_type_get() if hasattr(gpu.platform, "backend_type_get") else "?")
try:
    sh = m._make_shader(); print("SHADER OK")
except Exception:
    traceback.print_exc(); sys.exit(1)
try:
    b = m._grid_batch(sh, 64, 36); print("GRID OK")
except Exception:
    traceback.print_exc(); sys.exit(1)
# offscreen draw: a 64x36 frame with a red square at depth 0.5, same camera before/after
w, h = 64, 36
rgba = np.zeros((h, w, 4), np.uint8); rgba[10:26, 20:44] = (255, 0, 0, 255)
depth = np.ones((h, w), np.float32); depth[10:26, 20:44] = 0.99
import bpy
ctex, dtex = m._upload((w, h, rgba.ravel(), depth.ravel(), 0, [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]), "RAW")
off = gpu.types.GPUOffScreen(w, h)
with off.bind():
    fb = gpu.state.active_framebuffer_get(); fb.clear(color=(0, 0, 0, 0), depth=1.0)
    gpu.state.depth_test_set("LESS_EQUAL"); gpu.state.depth_mask_set(True); gpu.state.blend_set("ALPHA_PREMULT")
    sh.bind(); sh.uniform_sampler("color_tex", ctex); sh.uniform_sampler("depth_tex", dtex)
    sh.uniform_float("old_inv", Matrix.Identity(4)); sh.uniform_float("cur_vp", Matrix.Identity(4))
    b.draw(sh)
    px = np.array(fb.read_color(0, 0, w, h, 4, 0, "FLOAT").to_list(), np.float32).reshape(h, w, 4)
print(f"DRAW OK: red pixels drawn {int((px[...,0] > 0.5).sum())} (expected ~{16*24}), other non-black {int(((px[...,:3].sum(-1) > 0.05) & (px[...,0] <= 0.5)).sum())}")
# ---- transposition test: different render/display cameras ----
import math
def persp(fov, aspect, n=0.1, f=100.0):
    t = 1 / math.tan(fov / 2)
    return np.array([[t / aspect, 0, 0, 0], [0, t, 0, 0], [0, 0, (f + n) / (n - f), 2 * f * n / (n - f)], [0, 0, -1, 0]])
def look(eye, tgt):
    eye = np.array(eye, float); f_ = np.array(tgt, float) - eye; f_ /= np.linalg.norm(f_)
    r = np.cross(f_, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f_)
    V = np.eye(4); V[0, :3], V[1, :3], V[2, :3] = r, u, -f_; V[:3, 3] = -V[:3, :3] @ eye; return V
P = persp(math.radians(50), w / h)
VP_old = P @ look([3, -3, 2], [0, 0, 0]); VP_cur = P @ look([3.05, -2.95, 2.0], [0, 0, 0])
# world point at the square centre: unproject old pixel centre (32, 18) at depth 0.5
ndc = np.array([(32 + 0.5) / w * 2 - 1, (18 + 0.5) / h * 2 - 1, 0.99 * 2 - 1, 1.0])
X = np.linalg.inv(VP_old) @ ndc; X /= X[3]
c = VP_cur @ X; c /= c[3]
exp_px = ((c[0] + 1) / 2 * w - 0.5, (c[1] + 1) / 2 * h - 0.5)
with off.bind():
    fb = gpu.state.active_framebuffer_get(); fb.clear(color=(0, 0, 0, 0), depth=1.0)
    gpu.state.depth_test_set("LESS_EQUAL"); gpu.state.depth_mask_set(True); gpu.state.blend_set("ALPHA_PREMULT")
    sh.bind(); sh.uniform_sampler("color_tex", ctex); sh.uniform_sampler("depth_tex", dtex)
    sh.uniform_float("old_inv", Matrix(VP_old.tolist()).inverted()); sh.uniform_float("cur_vp", Matrix(VP_cur.tolist()))
    b.draw(sh)
    px = np.array(fb.read_color(0, 0, w, h, 4, 0, "FLOAT").to_list(), np.float32).reshape(h, w, 4)
ys, xs = np.nonzero(px[..., 0] > 0.5)
print(f"REPROJ: drawn red px {len(xs)}; centroid ({xs.mean() if len(xs) else -1:.1f}, {ys.mean() if len(ys) else -1:.1f}) vs expected ({exp_px[0]:.1f}, {exp_px[1]:.1f}); square-centre source px (32, 18)")
