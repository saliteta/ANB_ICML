"""Full-frame renderer: rasterize -> fragments -> shade -> composite -> SSAA downsample.

This is the top of the render layer and the only place the frame is assembled. Shading is a
callback (`shade_fn: Fragments -> [Ncov,3]`) so `render/` never imports `shading/` -- the disk
gather, the encodings and the KAN decoder all live behind that one call.

The op ORDER below is load-bearing and is ported verbatim from the source driver
(`driver._composite` / `driver.render`):

    fill bg at (H*ss, W*ss) -> img[cov] = col -> antialias -> box downsample -> flip(0) -> clamp

Two consequences that are easy to break: (1) `dr.antialias` runs on the buffer that ALREADY
contains the background fill, so silhouette pixels are an analytic blend of object colour and
background -- antialiasing after the downsample, or before the fill, changes every edge pixel;
(2) the single `flip(0)` at the very end is the only place the rasterizer's bottom-up buffer is
reconciled with the top-down GT PNGs. Anything that indexes a pixel-space image with the
rasterizer-order coverage mask (the per-disk error probe) must flip it back itself.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from kanshader.constants import ANTIALIAS_ALWAYS_ON, OUTPUT_CLAMP, SSAA_FILTER
from kanshader.geometry.field import DiskField
from kanshader.render.raster import Fragments, RasterContext, box_downsample, eye_from_c2w

# The reported SSAA2 numbers use the exact box reconstruction (avg_pool2d, kernel=stride=ss).
# The gaussian/blackman/bilinear reconstruction filters of the source were benchmarking-only
# alternatives and are deleted, so a different value here would silently be ignored.
assert SSAA_FILTER == "box", f"only the frozen box SSAA filter is implemented, got {SSAA_FILTER!r}"


class MeshRenderer:
    """Renders one frame of a FIXED mesh through the nvdiffrast raster context.

    Never compiled: it calls nvdiffrast's CUDA extensions, does a data-dependent
    `int(cov.sum())` sync inside `RasterContext.fragments`, and boolean-mask-indexes with
    data-dependent shapes. Only the shader module is wrapped by `torch.compile`.
    """

    def __init__(self, rc: RasterContext, white_bg: bool) -> None:
        self.rc = rc
        self.white_bg = bool(white_bg)
        self._bg = 1.0 if self.white_bg else 0.0        # per-scene background level, in [0,1]

    @property
    def H(self) -> int:
        return int(self.rc.H)

    @property
    def W(self) -> int:
        return int(self.rc.W)

    def render(
        self,
        field: DiskField,
        verts: torch.Tensor,
        c2w: np.ndarray,
        shade_fn: Callable[[Fragments], torch.Tensor],
        *,
        ssaa: int = 1,
    ) -> torch.Tensor:
        """[H,W,3] float32 in [0,1], row 0 = TOP. Differentiable w.r.t. `verts` and everything
        `shade_fn` touches."""
        ss = max(1, int(ssaa))
        rc = self.rc
        tri = field.tri                                   # int32 [F,3], subdivided face space
        dev = verts.device

        clip = rc.clip(verts, c2w)                        # [V,4] float32; w2c inverted in f64 per call
        Hh, Ww = self.H * ss, self.W * ss
        rast = rc.rasterize(clip, tri, Hh, Ww)            # [1,Hh,Ww,4]; chan 3 = 1-based triangle id

        eye = eye_from_c2w(c2w, dev)                      # [3] camera centre in world space
        frag = rc.fragments(rast, verts, field.vn_t, tri, eye)

        # Background fill happens at the SUPERSAMPLED resolution so AA'd edges mix object colour
        # with the bg before the box filter sees them.
        img = torch.full((Hh, Ww, 3), self._bg, device=dev, dtype=torch.float32)
        if frag is not None:
            img[frag.cov] = shade_fn(frag)
            if ANTIALIAS_ALWAYS_ON:                       # analytic silhouette AA, IN ADDITION TO SSAA
                img = self._antialias(img, rast, clip, tri)
        # Empty coverage (camera missing the mesh): skip antialias and return the constant,
        # gradient-free background rather than crashing -- the source's behaviour for such frames.

        if ss > 1:
            img = box_downsample(img, ss)                 # exact ss x ss mean; Hh,Ww divide evenly
        return img.flip(0).clamp(*OUTPUT_CLAMP)           # clamp is part of the trained forward

    def _antialias(
        self, img: torch.Tensor, rast: torch.Tensor, clip: torch.Tensor, tri: torch.Tensor
    ) -> torch.Tensor:
        out = self.rc.antialias(img, rast, clip, tri)
        # RasterContext.antialias takes/returns the unbatched [Hh,Ww,3] buffer; tolerate a
        # batched return so a nvdiffrast-shaped [1,Hh,Ww,3] never silently propagates.
        if out.dim() == 4:
            out = out[0]
        return out
