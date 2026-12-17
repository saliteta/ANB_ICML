"""Export the assets for the Blender paint demo (blender/setup_paint_demo.py).

  <out>/mesh.obj   the training mesh (welded, pre-tessellation; world frame = the server's)
                   with the UV run's xatlas atlas as face-varying uvs and the authored normals
  <out>/uvtex.png  the trained UV texture, sigmoid(diffuse_logit), 8-bit display colour,
                   flipped so Blender's uv (0,0) = bottom-left reads the same texel as
                   nvdiffrast's uv (0,0) = row 0

The 2D GMM side needs no export: gmm_server.py renders it, the OBJ is only its ray-cast proxy.

usage (kanshader env):
  python experiments/realtime/export_paint_assets.py output/nerfsyn_hotdog_uvtex1730_linear \
      render_assets/blender_paint/hotdog
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from PIL import Image

from kanshader.config import load_config
from kanshader.constants import CKPT_BEST_NAME, CONFIG_NAME
from kanshader.data.ply import load_ply_welded


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("uv_run")
    ap.add_argument("out")
    a = ap.parse_args()
    cfg = load_config(os.path.join(a.uv_run, CONFIG_NAME), [])
    if cfg.field.kind != "uvtex":
        raise SystemExit(f"{a.uv_run} is not a UV-texture run (field.kind={cfg.field.kind})")
    os.makedirs(a.out, exist_ok=True)
    V, F, VN, _, _ = load_ply_welded(cfg.paths.mesh)
    atlas = np.load(cfg.field.uv_atlas)
    cuv = atlas["corner_uv"]
    err = float(np.abs(V[F] - atlas["corner_pos"]).max())
    if len(cuv) != len(F) or err > 1e-6:
        raise SystemExit(f"atlas does not match the mesh ({len(cuv)} vs {len(F)} faces, err {err})")

    ck = torch.load(os.path.join(a.uv_run, CKPT_BEST_NAME), map_location="cpu", weights_only=False)
    tex = torch.sigmoid(ck["diffuse_logit"]).numpy()                     # [R,R,3], row 0 = v=0
    Image.fromarray((tex[::-1] * 255 + 0.5).clip(0, 255).astype(np.uint8)).save(
        os.path.join(a.out, "uvtex.png"))

    with open(os.path.join(a.out, "mesh.obj"), "w") as fh:
        fh.write(f"# {cfg.paths.mesh} + {cfg.field.uv_atlas}\n")
        fh.write("".join(f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in V))
        fh.write("".join(f"vn {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in VN))
        fh.write("".join(f"vt {u:.7f} {v:.7f}\n" for u, v in cuv.reshape(-1, 2)))
        fh.write("s 1\n")
        fh.write("".join(
            f"f {F[i, 0] + 1}/{3 * i + 1}/{F[i, 0] + 1} {F[i, 1] + 1}/{3 * i + 2}/{F[i, 1] + 1} "
            f"{F[i, 2] + 1}/{3 * i + 3}/{F[i, 2] + 1}\n" for i in range(len(F))))
    R = tex.shape[0]
    print(f"[export] {a.out}: {len(V):,} verts, {len(F):,} faces, texture {R}x{R} "
          f"({R * R * 3 / 2**20:.1f} MB at 8 bit)")


if __name__ == "__main__":
    main()
