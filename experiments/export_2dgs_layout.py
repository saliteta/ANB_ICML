"""Export the mesh-bound 2DGS* splat layout for an external trainer (Ref-GS).

    python experiments/export_2dgs_layout.py --scene car [--n 1000000]

Writes render_assets/surface_samples/<scene>_<n>_layout.npz with exactly the initial state that
`surface_2dgs.py train` starts from (same placement, same seed):
    means [N,3]   frozen positions on the mesh
    normals [N,3] frozen splat normals (interpolated mesh vertex normals)
    quats [N,4]   initial rotation, wxyz, 3rd axis = normal (only the in-plane angle may train)
    spacing       initial in-plane scale sigma (sqrt(area / N)), both tangent axes
    white_bg      background of the scene's GT (ball: RGB-on-white)
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import surface_2dgs as S  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--n", type=int, default=1_000_000)
    a = p.parse_args()
    S.set_scene(a.scene)
    torch.manual_seed(0)                                  # as in surface_2dgs.train
    m = S.SurfaceSplats(a.n, "cuda")
    out = os.path.join(S.ROOT, "render_assets/surface_samples", f"{a.scene}_{a.n}_layout.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, means=m.means.cpu().numpy(), normals=m.normals.cpu().numpy(),
             quats=m.quats.detach().cpu().numpy(), spacing=m.spacing, white_bg=S.WHITE,
             placement=m.placement)
    print(f"[layout] {a.scene}: {len(m.means):,} splats, spacing {m.spacing:.6f}, "
          f"{m.placement}, white_bg={S.WHITE} -> {out}")


if __name__ == "__main__":
    main()
