"""Tabulate the scene's display transform (AgX) exactly: a float image holding a 3D grid of linear
RGB values, saved through the scene's colour management (save_render) as 16-bit PNG.
Grid: N levels per channel, x = 0 and 2^e for e in linspace(-12, 10, N-1) (linear radiance)."""
import bpy, sys, numpy as np
out = sys.argv[sys.argv.index("--") + 1]
N = 33
lev = np.concatenate([[0.0], 2.0 ** np.linspace(-12, 10, N - 1)]).astype(np.float32)
R, G, B = np.meshgrid(lev, lev, lev, indexing="ij")
rgb = np.stack([R, G, B], -1).reshape(-1, 3)          # index = (r*N + g)*N + b
W = N * N; H = N
img = bpy.data.images.new("lut", W, H, alpha=True, float_buffer=True)
px = np.ones((H, W, 4), np.float32)
px[..., :3] = rgb.reshape(N, N * N, 3)                # row = r, col = g*N + b
img.pixels.foreach_set(px.ravel())
img.update()
chk = np.empty(W * H * 4, np.float32); img.pixels.foreach_get(chk)
print("image max", float(chk.max()), "mean", float(chk.mean()))
sc = bpy.context.scene
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_management = "FOLLOW_SCENE" if hasattr(sc.render.image_settings, "color_management") else None
sc.render.image_settings.color_depth = "16"
sc.render.image_settings.color_mode = "RGB"
img.save_render(out, scene=sc)
np.save(out.replace(".png", "_levels.npy"), lev)
print("LUT saved", out, sc.view_settings.view_transform, sc.view_settings.look)
