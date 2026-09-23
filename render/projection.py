"""Camera convention: the +z-forward projection matrix and the per-scene camera bundle.

THE CONVENTION, stated once (three negations that only make sense together):

  1. `data.blender.load_split` right-multiplies every pose by FLIP_YZ = diag(1,-1,-1,1), which
     changes the CAMERA BASIS from Blender/OpenGL (x right, y up, z backward) to OpenCV
     (x right, y DOWN, z FORWARD). Right multiplication leaves the eye translation untouched.
  2. `projection` sets P[3,2] = +1 (so w_clip = +z_cam, i.e. the camera looks down +z, an
     OpenCV frame) and P[3,3] = 0. Given an OpenCV pixel-space K = [[fx,0,cx],[0,fy,cy],[0,0,1]]
     and w2c = inv(c2w), P is the complete camera->clip transform; no extra sign flips exist
     anywhere else in the pipeline:
         ndc_x = 2*u/W - 1   with u = fx*x/z + cx     (OpenCV pixel COLUMN)
         ndc_y = 1 - 2*v/H   with v = fy*y/z + cy     (OpenCV pixel ROW, down-positive)
         ndc_z = -1 at z = near, +1 at z = far
  3. P[1,1] = -2*fy/H is NEGATIVE, so image row 0 (top) maps to ndc_y = +1, while nvdiffrast
     writes its buffer bottom-up. The single `.flip(0)` at the end of `MeshRenderer.render` is
     the only place that is reconciled with the top-down GT PNGs.

Any half-fix (dropping the flip, "correcting" P[3,2] to -1, normalizing only P[1,1]) renders
black or mirrored. Intrinsics are equally frozen: `camera_angle_x` is the HORIZONTAL fov and
fx == fy == 0.5*W/tan(0.5*fov) is derived from the WIDTH only, with the principal point at the
exact image centre (no half-pixel offset) -- the NeRF-synthetic convention the poses were
generated with.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import imageio.v2 as imageio
import numpy as np

from kanshader.constants import CAM_FAR, CAM_NEAR
from kanshader.data.blender import load_split


def projection(fx: float, fy: float, cx: float, cy: float,
               W: int, H: int, n: float, f: float) -> np.ndarray:
    """OpenCV-frame camera -> OpenGL clip cube [-1,1]^3, as a (4,4) float64 matrix.

    Every entry not written below is exactly ZERO, including P[3,3] (a perspective divide by
    +z_cam, not by 1).
    """
    P = np.zeros((4, 4), np.float64)
    P[0, 0] = 2 * fx / W;  P[0, 2] = 2 * cx / W - 1
    P[1, 1] = -2 * fy / H; P[1, 2] = 1 - 2 * cy / H      # negative: row 0 -> ndc_y = +1
    P[2, 2] = (f + n) / (f - n); P[2, 3] = -2 * f * n / (f - n)
    P[3, 2] = 1.0                                         # w_clip = +z_cam (camera looks down +z)
    return P


@dataclass
class Cameras:
    """Everything the renderer needs about a scene's cameras.

    train/test are `[(c2w float64[4,4], image_path), ...]` in FILE ORDER (the strided eval
    subsets depend on it). `P` is shared by both splits.
    """

    train: list[tuple[np.ndarray, str]]
    test: list[tuple[np.ndarray, str]]
    H: int
    W: int
    focal: float
    P: np.ndarray


def build_cameras(scene_dir: str, near: float = CAM_NEAR, far: float = CAM_FAR) -> Cameras:
    """Load both splits and derive the intrinsics exactly as the reported runs did.

    Resolution is DISCOVERED from the first TRAIN image (never configured) and the fov comes
    from transforms_train.json only -- the test file's `camera_angle_x` is read and discarded,
    which is why a test split with different intrinsics would be silently mis-rendered.
    """
    train, fov = load_split(scene_dir, "train")
    test, _ = load_split(scene_dir, "test")               # test fov deliberately discarded
    img0 = imageio.imread(train[0][1])
    H, W = int(img0.shape[0]), int(img0.shape[1])
    if H != W:
        # fy is derived from W (square pixels, horizontal fov); on a non-square image that is
        # only correct if the dataset was authored that way. Warn rather than guess.
        warnings.warn(
            f"{scene_dir}: non-square image {W}x{H}; the frozen focal convention derives "
            "fx == fy from the WIDTH and the horizontal camera_angle_x only.",
            RuntimeWarning, stacklevel=2,
        )
    foc = 0.5 * W / math.tan(0.5 * fov)
    P = projection(foc, foc, W / 2, H / 2, W, H, near, far)
    return Cameras(train=train, test=test, H=H, W=W, focal=float(foc), P=P)
