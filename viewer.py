"""Opt-in live viser viewer: `kanshader train ... viewer.enabled=true`, then open the printed URL.

The viewer never renders on its own thread. The training loop calls `LiveViewer.tick(step, ...)`
once per iteration, and the viewer renders for each connected client ON THE TRAINING THREAD, at
most once every `viewer.every` iterations and only when that client's camera moved or the model
changed since its last frame. Rendering in-loop means the viewer can never observe a
half-applied optimizer step, never races torch.compile's guards, and never touches the view
sampling rng -- so a run with the viewer on trains the same model as one with it off.

Frames use the scene's own intrinsics (the dataset's H x W and focal length); the browser's fov
and aspect are ignored so what you see is exactly what the evaluator renders. viser's camera is
OpenCV-style (+z forward, -y up), which is the same c2w convention `data.blender.load_split`
produces, so the client pose is used as-is.

viser is an optional dependency (`pip install -e ".[viewer]"`); it is imported only here, and
this module is imported only when the viewer is enabled.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
import viser
import viser.transforms as vtf

from kanshader.config import ViewerConfig
from kanshader.render.projection import Cameras


class LiveViewer:
    def __init__(self, vcfg: ViewerConfig, cameras: Cameras,
                 render_fn: Callable[..., torch.Tensor], total_steps: int) -> None:
        self.vcfg = vcfg
        self.render_fn = render_fn
        self.total_steps = total_steps
        self.cameras = cameras
        self.server = viser.ViserServer(host=vcfg.host, port=vcfg.port, verbose=False)
        self.server.scene.set_up_direction("+z")               # Blender scenes are z-up

        # Per-client state: (camera_timestamp_rendered, step_rendered).
        self._last: dict[int, tuple[float, int]] = {}
        self._last_render_step = -(10 ** 9)
        self._t0 = time.time()

        gui = self.server.gui
        self._status = gui.add_markdown("**step** 0")
        self._every = gui.add_slider("Render every (steps)", min=1, max=500, step=1,
                                     initial_value=int(vcfg.every))
        self._pause = gui.add_checkbox("Pause training", initial_value=False)
        self._snap = gui.add_dropdown(
            "Snap to test view", options=["-"] + [str(i) for i in range(len(cameras.test))])
        self._snap.on_update(self._on_snap)

        self.server.on_client_connect(self._on_connect)
        self.server.on_client_disconnect(lambda c: self._last.pop(c.client_id, None))
        print(f"[viewer] http://localhost:{self.server.get_port()}  "
              f"(renders every {vcfg.every} steps on the training thread)", flush=True)

    # -- client setup --------------------------------------------------------------------------
    def _set_client_pose(self, client: viser.ClientHandle, c2w: np.ndarray) -> None:
        R = vtf.SO3.from_matrix(np.asarray(c2w[:3, :3], np.float64))
        with client.atomic():
            client.camera.wxyz = R.wxyz
            client.camera.position = np.asarray(c2w[:3, 3], np.float64)
            # Match the dataset's vertical fov so the browser's navigation feels right.
            client.camera.fov = float(2.0 * np.arctan(0.5 * self.cameras.H / self.cameras.focal))

    def _on_connect(self, client: viser.ClientHandle) -> None:
        self._set_client_pose(client, self.cameras.test[0][0])
        self._last[client.client_id] = (-1.0, -1)

    def _on_snap(self, _event) -> None:
        if self._snap.value == "-":
            return
        c2w = self.cameras.test[int(self._snap.value)][0]
        for client in self.server.get_clients().values():
            self._set_client_pose(client, c2w)

    # -- per-iteration hook ----------------------------------------------------------------------
    @staticmethod
    def _c2w(client: viser.ClientHandle) -> np.ndarray:
        c2w = np.eye(4)
        c2w[:3, :3] = vtf.SO3(np.asarray(client.camera.wxyz)).as_matrix()
        c2w[:3, 3] = np.asarray(client.camera.position)
        return c2w

    def _render_clients(self, step: int, force: bool) -> None:
        for cid, client in list(self.server.get_clients().items()):
            ts = client.camera.update_timestamp
            last_ts, last_step = self._last.get(cid, (-1.0, -1))
            if not force and ts == last_ts and step == last_step:
                continue                                       # nothing changed for this client
            with torch.no_grad():
                img = self.render_fn(self._c2w(client), ssaa=1)
            frame = (img.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
            client.scene.set_background_image(frame, format="jpeg",
                                              jpeg_quality=int(self.vcfg.jpeg_quality))
            self._last[cid] = (ts, step)

    def tick(self, step: int, loss: float, best_psnr: float, n_maps: int) -> None:
        """Called once per training iteration, after the optimizer update for `step`."""
        if not self.server.get_clients():
            return
        el = time.time() - self._t0
        self._status.content = (f"**step** {step + 1:,} / {self.total_steps:,}  \n"
                                f"**loss** {loss:.4f} &nbsp; **best** {best_psnr:.2f} dB &nbsp; "
                                f"**env maps** {n_maps}  \n"
                                f"**elapsed** {el / 60:.1f} min ({(step + 1) / max(el, 1e-6):.1f} it/s)")

        if step - self._last_render_step >= int(self._every.value):
            self._render_clients(step, force=False)
            self._last_render_step = step

        # Paused: keep serving camera moves at the current model until un-paused.
        while self._pause.value and self.server.get_clients():
            self._render_clients(step, force=False)
            time.sleep(0.03)

    def close(self) -> None:
        self.server.stop()
