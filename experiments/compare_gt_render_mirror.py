"""GT | trained render(s) | pure-mirror view of the env map, for a few test views.

The mirror column shows what the env map alone predicts: the aligned table sampled at the exact
reflection direction (finest level, no blur), tone-mapped with the global curve fitted on the
ball's mirror regions (0.71 * L^0.30).
usage: python experiments/compare_gt_render_mirror.py <out_dir> <scene> <run> [<run> ...]
"""
import math, os, sys
os.environ.setdefault("KANSHADER_NO_COMPILE", "1")
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as Fn
from kanshader.config import load_config
from kanshader.data.blender import load_gt
from kanshader.eval import load_field
from kanshader.render.raster import eye_from_c2w
from kanshader.scene import build_scene, make_render_fns

out, scene_name, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
VIEWS = (0, 50, 100, 150)
os.makedirs(out, exist_ok=True)
cols = {}
sc = None
for run in runs:
    cfg = load_config(os.path.join(run, "config.yaml"), [])
    sc = build_scene(cfg, "cuda")
    ck = torch.load(os.path.join(run, "trained_field_best.pt"), map_location="cuda", weights_only=False)
    load_field(ck, sc.field, sc.shader, sc.env, "cuda", strict=True,
               region_npy=os.path.join(run, "adaptive_env.npy"))
    if getattr(sc.shader, "mip_sum", False) and "log_exposure" not in ck["shader"]:
        sc.shader.legacy_srgb = True
    fns = make_render_fns(sc, cfg)
    with torch.no_grad():
        cols[os.path.basename(run)] = [fns.render(sc.cameras.test[v][0]) for v in VIEWS]
    del fns
cam = sc.cameras
tab = torch.tensor(np.load(f"env_maps/table/{scene_name}_256.npy"), device="cuda")[None]
gts, mir = [], []
rc, field, verts = sc.renderer.rc, sc.field, sc.verts_t
for v in VIEWS:
    c2w, path = cam.test[v]
    gts.append(load_gt(path, "cuda", sc.cfg.paths.white_bg))
    rast = rc.rasterize(rc.clip(verts, c2w), field.tri, cam.H, cam.W)
    fr = rc.fragments(rast, verts, field.vn_t, field.tri, eye_from_c2w(c2w, "cuda"))
    r = Fn.normalize(2 * (fr.n * fr.view).sum(-1, keepdim=True) * fr.n - fr.view, dim=-1)
    g = torch.stack([torch.atan2(r[:, 2], r[:, 0]) / math.pi, r[:, 1].clamp(-1, 1)], -1).view(1, -1, 1, 2)
    L = torch.expm1(Fn.grid_sample(tab, g, align_corners=True, padding_mode="border")[0, :, :, 0].T)
    img = torch.full((cam.H, cam.W, 3), 1.0 if sc.cfg.paths.white_bg else 0.0, device="cuda")
    img[fr.cov] = (0.71 * L.clamp(min=1e-6) ** 0.30).clamp(0, 1)
    mir.append(img.flip(0))
names = ["gt"] + list(cols) + ["mirror_env"]
rows = []
for i, v in enumerate(VIEWS):
    ims = [gts[i]] + [cols[k][i] for k in cols] + [mir[i]]
    for n, im in zip(names, ims):
        imageio.imwrite(os.path.join(out, f"view{v:03d}_{n}.png"),
                        (im.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())
    rows.append(torch.cat(ims, 1))
grid = torch.cat(rows, 0)
imageio.imwrite(os.path.join(out, "grid.png"), (grid.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())
half = Fn.interpolate(grid.permute(2, 0, 1)[None], scale_factor=0.4, mode="area")[0].permute(1, 2, 0)
imageio.imwrite(os.path.join(out, "grid_small.png"), (half.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())
print("[compare] columns:", " | ".join(names), "->", out, flush=True)
