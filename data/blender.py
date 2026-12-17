"""Blender / NeRF-synthetic camera and ground-truth image I/O.

CAMERA CONVENTION (stated once, because three separate sign flips have to
agree or the render comes out black, mirrored, or upside-down):

  * ``transforms_{split}.json`` stores a Blender/OpenGL camera-to-world matrix:
    the camera's local axes are x=right, y=UP, z=BACKWARD (it looks down -z).
  * ``load_split`` returns ``c2w = raw @ FLIP_YZ`` with
    ``FLIP_YZ = diag(1, -1, -1, 1)``.  This is a RIGHT multiplication, i.e. a
    change of the CAMERA basis into the OpenCV frame (x=right, y=DOWN,
    z=FORWARD).  Because the fourth diagonal entry is +1, the translation
    column ``c2w[:3, 3]`` -- the eye position -- is left exactly as authored.
  * The projection matrix built downstream is therefore the +z-forward variant
    (``P[3,2] = +1``) with a negative ``P[1,1]`` mapping image row 0 to
    ``ndc_y = +1``; the renderer's final ``flip(0)`` reconciles nvdiffrast's
    bottom-up buffer with the top-down GT images this module returns.

  * ``camera_angle_x`` is the HORIZONTAL field of view in radians; the focal
    length is derived from the image WIDTH only (square pixels).

Frame ORDER is preserved verbatim from the JSON: the evenly-strided evaluation
subsets (``frames[::len//nmax][:nmax]``) are defined on it.
"""

from __future__ import annotations

import json
import os

import imageio.v2 as imageio
import numpy as np
import torch

from kanshader.constants import FLIP_YZ

__all__ = ["load_split", "load_gt", "load_mask"]


def load_split(
    scene_dir: str,
    split: str,
) -> tuple[list[tuple[np.ndarray, str]], float]:
    """Parse ``<scene_dir>/transforms_<split>.json``.

    Returns ``([(c2w float64[4,4], image_path), ...], camera_angle_x)`` with
    ``camera_angle_x`` in radians.  ``c2w`` stays float64 numpy on the CPU
    forever: the renderer inverts it in float64 on every call and only then
    casts to float32, which is the reference numerics of the clip transform.
    """
    meta_path = os.path.join(scene_dir, f"transforms_{split}.json")
    with open(meta_path) as f:
        meta = json.load(f)
    if "camera_angle_x" not in meta:
        raise ValueError(f"{meta_path}: no 'camera_angle_x' field.")
    fov = float(meta["camera_angle_x"])

    frames: list[tuple[np.ndarray, str]] = []
    for fr in meta["frames"]:
        c2w = np.array(fr["transform_matrix"], np.float64) @ FLIP_YZ
        frames.append((c2w, os.path.join(scene_dir, fr["file_path"] + ".png")))
    if not frames:
        raise ValueError(f"{meta_path}: 'frames' is empty.")
    return frames, fov


def load_gt(path: str, dev, white_bg: bool = False) -> torch.Tensor:
    """Load a ground-truth image as ``[H, W, 3]`` float32 on ``dev``, row 0 = TOP.

    RGBA is composited straight-alpha over white or black:
    ``rgb * a + ((1 - a) if white_bg else 0)``.  Note the RGB is multiplied by
    alpha even in the black case.

    A 3-channel PNG is returned UNCHANGED, so ``white_bg`` has no effect on
    already-composited datasets -- which is precisely why the Ref-NeRF ``ball``
    scene must point at the plain RGB-on-white directory together with
    ``white_bg=True`` (the RGBA variant reads ~39.9 dB instead of ~43.4).

    No sRGB conversion, no resize, no clamp: the value is the raw 8-bit texel
    divided by 255.
    """
    g = imageio.imread(path)
    if g.dtype != np.uint8:
        # /255 assumes 8-bit; a 16-bit or float image would be ~257x off (and
        # then silently saturate), so fail loudly instead.
        raise ValueError(
            f"{path}: expected an 8-bit image, got dtype {g.dtype}. "
            "Convert the dataset to 8-bit PNG."
        )
    g = g.astype(np.float32) / 255.0
    if g.ndim == 2:
        g = np.repeat(g[..., None], 3, axis=-1)
    if g.shape[-1] == 4:
        a = g[..., 3:4]
        g = g[..., :3] * a + ((1.0 - a) if white_bg else 0.0)
    elif g.shape[-1] != 3:
        raise ValueError(f"{path}: expected 1, 3 or 4 channels, got "
                         f"{g.shape[-1]}.")
    return torch.tensor(g, device=dev)


def load_mask(path: str, dev) -> torch.Tensor:
    """The GT alpha as a ``[H, W, 1]`` float32 mask (all ones for a 3-channel image)."""
    g = imageio.imread(path)
    if g.ndim == 3 and g.shape[-1] == 4:
        return torch.tensor(g[..., 3:4].astype(np.float32) / 255.0, device=dev)
    return torch.ones(g.shape[0], g.shape[1], 1, device=dev)
