"""Fixed camera, rotating environment: a 360-degree relighting video of a trained run.

The environment is a function of WORLD direction, so rotating it by R about the env's polar axis
(default world z: the Blender scenes are z-up; any axis works since the query direction is
rotated, not the table) means every direction-of-the-world
query is answered at R^-1 * omega_r. Two places in the shader read omega_r:

  * the latent lat-long env tables (EnvironmentMap.lookup)
  * the integrated directional encoding (IDE, sh_basis(omega_r)) feeding KAN stage 3, which
    also learned part of the distant lighting (Ref-NeRF style)

  --mode both   rotate both (the full environment rotates; default)
  --mode table  rotate only the env-table lookup (what the explicit env maps alone carry)
  --mode ide    rotate only the KAN's directional input (what the network memorised)

Geometry, normals, diffuse, material gate and the camera stay fixed.

usage (kanshader env):
  python experiments/env_rotate_video.py <run_dir> --frame 0 --n 120 --mode both [--out x.mp4]
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess

os.environ.setdefault("KANSHADER_NO_COMPILE", "1")   # the patched forward must not be cached

import numpy as np
import torch

from kanshader.config import load_config
from kanshader.constants import CKPT_BEST_NAME, CONFIG_NAME, REGION_NPY_NAME
from kanshader.eval import load_field
from kanshader.scene import build_scene, make_render_fns

FFMPEG = "/home/saliteta/miniconda3/envs/colmap/bin/ffmpeg"   # the base-env one lacks libiconv


def rot(axis: str, a: float, dev) -> torch.Tensor:
    c, s = math.cos(a), math.sin(a)
    m = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]],
         "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
         "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
    return torch.tensor(m, dtype=torch.float32, device=dev)


def transplant(scene, args) -> str:
    """Copy one donor env map into EVERY slot of this run's table (so all regions see it)."""
    import pickle
    dcfg = load_config(os.path.join(args.env_from, CONFIG_NAME), [])
    dck = torch.load(os.path.join(args.env_from, CKPT_BEST_NAME), map_location="cuda",
                     weights_only=False)
    sd = dck["shader"]
    k = args.env_map
    if k < 0:                                      # the map covering the most donor faces
        with open(dcfg.paths.partgraph, "rb") as fh:
            fpart = np.asarray(pickle.load(fh)["face_part"])
        part_env = dck["env_regions"]["part_env"].cpu().numpy()
        k = int(np.bincount(part_env[fpart], minlength=sd["env.env_table"].shape[0]).argmax())
    env = scene.env
    with torch.no_grad():
        env.env_table[:] = sd["env.env_table"][k].to(env.env_table.device)[None]
        if args.swap == "full":
            env.env_mlp.load_state_dict({kk[len("env.env_mlp."):]: v for kk, v in sd.items()
                                         if kk.startswith("env.env_mlp.")})
    donor = os.path.basename(os.path.normpath(args.env_from)).replace("_full", "")
    print(f"[env-rotate] transplanted {donor} map {k} ({args.swap})", flush=True)
    return f"_{donor}env{k}_{args.swap}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--frame", type=int, default=0, help="test camera index to hold fixed")
    ap.add_argument("--n", type=int, default=120, help="frames per 360 degrees")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--mode", choices=("both", "table", "ide"), default="both")
    ap.add_argument("--ssaa", type=int, default=1)
    ap.add_argument("--axis", choices=("x", "y", "z"), default="z",
                    help="world rotation axis (Shiny Blender is z-up)")
    ap.add_argument("--out", default="")
    ap.add_argument("--env-from", default="",
                    help="transplant the env map of another run (e.g. output/helmet_full)")
    ap.add_argument("--env-map", type=int, default=-1,
                    help="which of the donor's maps (-1: the one covering most donor faces)")
    ap.add_argument("--swap", choices=("table", "full"), default="table",
                    help="table: donor latent map, decoded by this run's env_mlp | "
                         "full: donor map + donor env_mlp decoder")
    args = ap.parse_args()

    cfg = load_config(os.path.join(args.run, CONFIG_NAME), [])
    scene = build_scene(cfg, "cuda")
    ck = torch.load(os.path.join(args.run, CKPT_BEST_NAME), map_location="cuda",
                    weights_only=False)
    load_field(ck, scene.field, scene.shader, scene.env, "cuda", strict=True,
               region_npy=os.path.join(args.run, REGION_NPY_NAME))
    tag = ""
    if args.env_from:
        tag = transplant(scene, args)
    fns = make_render_fns(scene, cfg)
    shader, env = scene.shader, scene.env
    R = {"m": torch.eye(3, device="cuda")}          # current world->env rotation (R^-1)

    if args.mode == "both":                          # every omega_r the shader sees
        fwd = shader.forward
        shader.forward = lambda pe, shn, w, ndv, fe: fwd(pe, shn, w @ R["m"].T, ndv, fe)
        scene.shader_c = shader
    elif args.mode == "ide":                         # only the KAN's directional input (IDE)
        feat = shader.mlp.features
        shader.mlp.features = lambda pe, shn, w, ndv: feat(pe, shn, w @ R["m"].T, ndv)
        scene.shader_c = shader
    else:                                            # only the env-table lookup
        lk = env.lookup
        env.lookup = lambda w, fe, mw=None: lk(w @ R["m"].T, fe, mw)

    c2w = scene.cameras.test[args.frame][0]
    H, W = scene.cameras.H, scene.cameras.W
    out = args.out or os.path.join(args.run, f"env_rotate_{args.mode}{tag}_f{args.frame}.mp4")
    enc = subprocess.Popen(
        [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "16", out], stdin=subprocess.PIPE,
        env={**os.environ,
             "LD_LIBRARY_PATH": os.path.join(os.path.dirname(os.path.dirname(FFMPEG)), "lib")})
    with torch.no_grad():
        for i in range(args.n):
            a = 2 * math.pi * i / args.n
            R["m"] = rot(args.axis, -a, "cuda")               # env rotated by +a  ->  query at R(-a) w
            img = fns.render(c2w, ssaa=args.ssaa)
            enc.stdin.write((img.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy().tobytes())
    enc.stdin.close()
    enc.wait()
    print(f"[env-rotate] {args.n} frames, mode={args.mode}, test frame {args.frame} -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
