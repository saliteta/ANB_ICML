"""Browser viewer for surface-2DGS checkpoints, after gsplat's examples/simple_viewer.py
(viser + nerfview: renders on a background thread, progressive resolution while moving).

    python experiments/view_2dgs.py --scene ball --sh-degree 0 \
        output/ball_2dgs_sh0_hard_depth output/ball_2dgs_sh0_hard_fixed [--port 8080]

GUI: "Model" picks the checkpoint; "Auto orbit" spins the camera about the world z-axis by
"deg / frame" so order-flip flicker can be watched without touching the mouse.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import viser
import viser.transforms as vtf
import nerfview

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import surface_2dgs as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--scene", default="ball")
    ap.add_argument("--sh-degree", type=int, default=0)
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    S.SH_DEGREE = a.sh_degree
    S.set_scene(a.scene)
    dev = "cuda"
    test_frames, K0, W0, H0 = S.cameras("test", dev)

    models = {}
    for r in a.runs:
        m = S.SurfaceSplats(a.n, dev)
        m.load(torch.load(os.path.join(r, "splats.pt"), map_location=dev))
        name = f"{os.path.basename(os.path.normpath(r))} [{m.alpha}, {m.order}]"
        models[name] = m
        print(f"[view] loaded {name}", flush=True)
    names = list(models)

    server = viser.ViserServer(port=a.port, verbose=False)
    server.scene.set_up_direction("+z")
    gui_model = server.gui.add_dropdown("Model", names, initial_value=names[0])
    gui_orbit = server.gui.add_checkbox("Auto orbit", False)
    gui_deg = server.gui.add_slider("deg / frame", min=0.01, max=2.0, step=0.01, initial_value=0.05)
    gui_view = server.gui.add_button("Reset to test view 0")

    @torch.no_grad()
    def render_fn(camera_state: nerfview.CameraState, img_wh):
        W, H = img_wh
        K = torch.tensor(camera_state.get_K(img_wh), dtype=torch.float32, device=dev)
        img = S.render(models[gui_model.value], camera_state.c2w, K, W, H)
        return img.cpu().numpy()

    viewer = nerfview.Viewer(server=server, render_fn=render_fn, mode="rendering")

    def set_cam(client, c2w):
        with client.atomic():
            client.camera.wxyz = vtf.SO3.from_matrix(c2w[:3, :3]).wxyz
            client.camera.position = c2w[:3, 3]
            client.camera.fov = float(2 * np.arctan(H0 / 2 / float(K0[1, 1])))

    c2w0 = np.asarray(test_frames[0][0], dtype=np.float64)

    @server.on_client_connect
    def _(client):
        set_cam(client, c2w0)

    @gui_view.on_click
    def _(_):
        for c in server.get_clients().values():
            set_cam(c, c2w0)

    @gui_model.on_update
    def _(_):
        viewer.rerender(None)

    print(f"[view] http://localhost:{a.port}", flush=True)
    while True:
        if gui_orbit.value:
            th = np.deg2rad(gui_deg.value)
            Rz = np.array([[np.cos(th), -np.sin(th), 0, 0], [np.sin(th), np.cos(th), 0, 0],
                           [0, 0, 1, 0], [0, 0, 0, 1]])
            for c in server.get_clients().values():
                c2w = np.eye(4)
                c2w[:3, :3] = vtf.SO3(np.asarray(c.camera.wxyz)).as_matrix()
                c2w[:3, 3] = np.asarray(c.camera.position)
                set_cam(c, Rz @ c2w)
            time.sleep(1 / 30)
        else:
            time.sleep(0.05)


if __name__ == "__main__":
    main()
