"""nvdiffrast plumbing: clip transform, rasterize, fragment extraction, antialias, downsample.

This module is NEVER compiled. It calls nvdiffrast's CUDA extensions (which carry their own
autograd Functions and an opaque `RasterizeCudaContext`), performs a data-dependent
device->host sync (`int(cov.sum())`), boolean-mask-indexes with data-dependent output shapes,
and builds a fresh `np.linalg.inv(c2w)` on the CPU every call. Only the shader module is
wrapped by `torch.compile`.

Fragment extraction convention: nvdiffrast stores the triangle id 1-BASED in channel 3 of the
raster output (0 = background), and boolean-mask indexing flattens row-major, so every
downstream `[Ncov, *]` tensor -- and the coverage mask handed to the per-disk error probe --
shares that ordering. The face ids index the SUBDIVIDED face array directly (tessellation is
always on and no triangle subset is ever rasterized), which is the same index space as
`field.face_cand` and `env.face_envw`; remapping through `mesh.face_orig` here would
mis-index both.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as Fn


@dataclass
class Fragments:
    """The covered fragments of one rasterized frame, in row-major raster order.

    cov  [Hh,Ww] bool   coverage mask over the (possibly supersampled) buffer
    fid  [Ncov]  int64  subdivided-face id per covered fragment
    pc   [Ncov,3] f32   perspective-correct world position
    n    [Ncov,3] f32   interpolated shading normal, unit (except at degenerate normals)
    view [Ncov,3] f32   OUTGOING view direction, normalize(eye - pc)
    """

    cov: torch.Tensor
    fid: torch.Tensor
    pc: torch.Tensor
    n: torch.Tensor
    view: torch.Tensor
    # Filled only for a UV-texture field (render/composite.py): the texture-sampled appearance.
    diff: torch.Tensor | None = None      # [Ncov,3] diffuse in (0,1)
    refl: torch.Tensor | None = None      # [Ncov,1] material-gate LOGIT
    alpha: torch.Tensor | None = None     # [Ncov,1] opacity LOGIT (learned opacity only)
    # Filled only for a disk field with field.aa_sigma > 0: world-space size of one (supersampled)
    # pixel at the fragment, depth / focal_px.
    foot: torch.Tensor | None = None      # [Ncov]


class RasterContext:
    """Owns the CUDA raster context and the projection matrix for one output resolution."""

    def __init__(self, P: np.ndarray, H: int, W: int, dev: str) -> None:
        self.H = int(H)
        self.W = int(W)
        self.dev = dev
        # The float64 projection is downcast to float32 exactly ONCE, here.
        self.P_t = torch.tensor(P, dtype=torch.float32, device=dev)      # [4,4]
        # The CUDA rasterizer (not the OpenGL one) produced every reported result: it has
        # different edge/tie-break behaviour and needs no display. Built once per process.
        self.ctx = dr.RasterizeCudaContext()

    def clip(self, verts: torch.Tensor, c2w: np.ndarray) -> torch.Tensor:
        """[V,3] world -> [V,4] clip, differentiable w.r.t. `verts`.

        `c2w` is inverted in float64 on the CPU on EVERY call and only then cast to float32,
        and the transform stays TWO separate matmuls (world->camera, camera->clip). Caching a
        float32 w2c or pre-folding the MVP is visibly different at large scene scale.
        """
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=self.dev)
        ones = torch.ones(verts.shape[0], 1, device=self.dev, dtype=verts.dtype)
        return (torch.cat([verts, ones], 1) @ w2c.T) @ self.P_t.T        # [V,4]

    def rasterize(self, clip: torch.Tensor, tri: torch.Tensor, Hh: int, Ww: int,
                  with_db: bool = False):
        """[1,Hh,Ww,4] = (u, v, z/w, triangle_id+1). `tri` must be int32 [F,3].
        `with_db=True` also returns the image-space barycentric derivatives (mipmapped textures)."""
        rast, db = dr.rasterize(self.ctx, clip[None], tri, resolution=[Hh, Ww])
        return (rast, db) if with_db else rast

    def fragments(
        self,
        rast: torch.Tensor,
        verts: torch.Tensor,
        vn_t: torch.Tensor,
        tri: torch.Tensor,
        eye: torch.Tensor,
    ) -> Fragments | None:
        """Extract the covered fragments, or None when the camera misses the mesh.

        `verts` is [V,3] (batched internally) and `vn_t` is the field's [1,V,3] per-vertex
        shading normals. Positions and normals are both interpolated with the same `rast`, so
        both are perspective-correct; the normal is re-normalized PER FRAGMENT afterwards and
        is deliberately NOT re-oriented toward the viewer -- back-facing fragments keep a
        negative n.v and the shader sees ndv < 0, which is what the checkpoints were fit under.
        """
        pos, _ = dr.interpolate(verts[None], rast, tri)                  # [1,Hh,Ww,3] world pos
        t = rast[0, ..., 3].long()
        cov = t > 0                                                      # triangle id is 1-based
        if int(cov.sum()) == 0:                                          # data-dependent D2H sync
            return None
        fid = (t - 1).clamp(min=0)[cov]                                  # [Ncov] subdivided face id
        pc = pos[0][cov]                                                 # [Ncov,3]
        nrm, _ = dr.interpolate(vn_t, rast, tri)                         # [1,Hh,Ww,3]
        n = Fn.normalize(nrm[0][cov], dim=-1)                            # zero normals stay zero
        view = Fn.normalize(eye - pc, dim=-1)                            # OUTGOING: surface -> camera
        return Fragments(cov=cov, fid=fid, pc=pc, n=n, view=view)

    def antialias(
        self, img: torch.Tensor, rast: torch.Tensor, clip: torch.Tensor, tri: torch.Tensor
    ) -> torch.Tensor:
        """Analytic silhouette AA on the [Hh,Ww,3] buffer that ALREADY holds the bg fill.

        Part of the forward model (and the only gradient path to vertex positions), applied in
        addition to SSAA. `topology_hash` is left at None (rebuilt per call) exactly as in the
        source; precomputing it would be a behaviour-neutral optimisation only if verified
        bitwise.
        """
        return dr.antialias(img[None], rast, clip[None], tri)[0]


def eye_from_c2w(c2w: np.ndarray, dev) -> torch.Tensor:
    """[3] float32 camera centre. FLIP_YZ is a right multiplication, so the translation column
    of `c2w` is the raw Blender eye position."""
    return torch.tensor(c2w[:3, 3], dtype=torch.float32, device=dev)


def box_downsample(img: torch.Tensor, ss: int) -> torch.Tensor:
    """[H*ss, W*ss, 3] -> [H, W, 3] by the exact box filter (kernel = stride = ss).

    The reported SSAA2 numbers use this exact reconstruction; gaussian/blackman/bilinear were
    benchmarking-only alternatives and are deleted.
    """
    return Fn.avg_pool2d(img.permute(2, 0, 1)[None], ss)[0].permute(1, 2, 0)
