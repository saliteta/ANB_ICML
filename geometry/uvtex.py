"""UV-texture appearance field: a drop-in replacement for the on-surface disk field.

Same per-surface-point properties as the disk field, stored on a res x res texture instead of
on N Gaussian disks:

    diffuse_logit [res,res,3]  -> sampled as sigmoid(diffuse_logit)  (sigmoid BEFORE the filter,
                                  the disk field's diffuse convention)
    refl_logit    [res,res,1]  -> sampled raw, sigmoid AFTER the filter (the disk field's
                                  material-gate convention)

Sampling is nvdiffrec-style: per-corner uv interpolated perspective-correctly by nvdiffrast,
then `dr.texture(..., filter_mode='linear-mipmap-linear')` with the screen-space uv derivatives,
so minification is prefiltered. The disk POSE parameters (bary_logit / theta / log_scale) have no
texture counterpart and do not exist here.

The uv atlas comes from `experiments/make_uv_atlas.py` (per ORIGINAL face corner). Tessellated
child faces get their corner uv from the child vertex's barycentrics inside its parent face,
which is exact because midpoint subdivision keeps every child vertex on the parent plane. The
mesh itself (positions, faces, normals, tessellation) is untouched, so the KAN encodings, the env
maps, the CoACD routing and the raster are identical to the disk-field runs.

Env-map growth needs per-element error attribution; with no disks, the elements are the
(tessellated) FACES: N = n_faces and face_of_disk = arange(F).
"""
from __future__ import annotations

import math

import numpy as np
import nvdiffrast.torch as dr
import torch

from kanshader.config import Config, OptimConfig
from kanshader.constants import (
    COLOR_CLAMP,
    P_SCALE_EPS,
    REFL_LOGIT_INIT,
    VCOL_AUTOSCALE_THRESHOLD,
    WEIGHT_DECAY,
)
from kanshader.geometry.mesh import Mesh, vertex_normals_for_raster

_CKPT_KEYS = ("diffuse_logit", "refl_logit")
ALPHA_KEY = "alpha_logit"
TEX_MAX_MIP_LEVEL = 3          # 1000 -> 500 -> 250 -> 125: nvdiffrast cannot halve an odd extent


def _child_corner_uv(mesh: Mesh, corner_uv: np.ndarray, corner_pos: np.ndarray) -> np.ndarray:
    """[F_tess,3,2] uv per tessellated face corner, via barycentrics in the parent face."""
    fo = mesh.face_orig
    A, B, C = (corner_pos[fo, i] for i in range(3))                  # [F,3] parent corners
    P = mesh.verts[mesh.faces].astype(np.float64)                    # [F,3,3] child corners
    v0, v1 = (B - A)[:, None], (C - A)[:, None]
    v2 = P - A[:, None]
    d00 = (v0 * v0).sum(-1); d01 = (v0 * v1).sum(-1); d11 = (v1 * v1).sum(-1)
    d20 = (v2 * v0).sum(-1); d21 = (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) > 1e-30, den, 1e-30)                  # degenerate parents
    b1 = (d11 * d20 - d01 * d21) / den
    b2 = (d00 * d21 - d01 * d20) / den
    b0 = 1.0 - b1 - b2
    puv = corner_uv[fo].astype(np.float64)                           # [F,3(parent corner),2]
    uv = (b0[..., None] * puv[:, None, 0] + b1[..., None] * puv[:, None, 1]
          + b2[..., None] * puv[:, None, 2])
    return uv.astype(np.float32)


class TextureField:
    """res x res UV texture of diffuse / material-gate logits, duck-typed to DiskField."""

    is_texture = True

    def __init__(self, mesh: Mesh, res: int, uv_atlas: str) -> None:
        self.mesh = mesh
        self.res = int(res)
        atlas = np.load(uv_atlas)
        n_orig = int(mesh.face_orig.max()) + 1
        if len(atlas["corner_uv"]) != n_orig:
            raise SystemExit(f"[uvtex] atlas {uv_atlas} has {len(atlas['corner_uv'])} faces but "
                             f"the mesh has {n_orig} original faces; regenerate it")
        self.corner_uv = _child_corner_uv(mesh, atlas["corner_uv"], atlas["corner_pos"])
        F = len(mesh.faces)
        self.N = F                                   # error-attribution elements = faces
        self.kmax = 1
        self.vnorm = vertex_normals_for_raster(mesh.vnorm_in)
        self.device = None
        self.train_alpha = False
        self.alpha_init = 4.0
        self.alpha_logit = None
        self.tex_filter = "linear-mipmap-linear"

    # ------------------------------------------------------------------ GPU upload
    def to(self, device: str) -> "TextureField":
        self.device = device
        mesh = self.mesh
        F = len(mesh.faces)
        self.tri = torch.tensor(mesh.faces.astype(np.int32), device=device)
        self.vn_t = torch.tensor(self.vnorm[None], dtype=torch.float32, device=device)
        # face-varying uv: corner k of face f is attribute row 3f+k
        self.uv_attr = torch.tensor(self.corner_uv.reshape(1, F * 3, 2), device=device)
        self.uv_tri = torch.arange(F * 3, dtype=torch.int32, device=device).reshape(F, 3)
        self.face_of_disk = torch.arange(F, dtype=torch.int64, device=device)
        verts = mesh.verts
        bb_lo, bb_hi = verts.min(0), verts.max(0)
        self.p_center = torch.tensor((bb_lo + bb_hi) / 2, dtype=torch.float32, device=device)
        self.p_scale = float(np.max(bb_hi - bb_lo) / 2 + P_SCALE_EPS)
        return self

    # ------------------------------------------------------------------ parameters
    def attach_params(self) -> None:
        if self.device is None:
            raise RuntimeError("call to(device) before attach_params()")
        dev = self.device
        col = self._bake_vertex_colors()                                  # [res,res,3] in clamp
        self.diffuse_logit = torch.nn.Parameter(torch.log(col / (1 - col)))
        self.refl_logit = torch.nn.Parameter(
            torch.full((self.res, self.res, 1), float(REFL_LOGIT_INIT), device=dev))
        self.alpha_logit = (torch.nn.Parameter(
            torch.full((self.res, self.res, 1), float(self.alpha_init), device=dev))
            if self.train_alpha else None)

    def _bake_vertex_colors(self) -> torch.Tensor:
        """Diffuse warm start: rasterize the mesh IN UV SPACE and interpolate the (tessellated)
        vertex colours -- the texture analogue of the disks' barycentric vertex-colour init.
        Texels outside every chart are never sampled except by bilinear/mip footprints at chart
        borders; they get the mean colour."""
        mesh, dev, R = self.mesh, self.device, self.res
        if mesh.vcol is None:
            raise SystemExit("[uvtex] the mesh carries no vertex colours to initialise from")
        vcol = np.asarray(mesh.vcol, np.float32)
        if vcol.max() > VCOL_AUTOSCALE_THRESHOLD:
            vcol = vcol / 255.0
        F = len(mesh.faces)
        ccol = torch.tensor(vcol[mesh.faces].reshape(1, F * 3, 3), device=dev)
        uv = self.uv_attr[0]
        clip = torch.cat([uv * 2 - 1, torch.zeros_like(uv[:, :1]), torch.ones_like(uv[:, :1])], 1)
        ctx = dr.RasterizeCudaContext()
        with torch.no_grad():
            rast, _ = dr.rasterize(ctx, clip[None].contiguous(), self.uv_tri, resolution=[R, R])
            col, _ = dr.interpolate(ccol, rast, self.uv_tri)
            col = col[0]
            cov = rast[0, ..., 3] > 0
            fill = col[cov].mean(0) if bool(cov.any()) else torch.full((3,), 0.5, device=dev)
            col = torch.where(cov[..., None], col, fill)
        lo, hi = COLOR_CLAMP
        print(f"[uvtex] {R}x{R} texture, {float(cov.float().mean()):.1%} texels inside charts, "
              f"vertex-colour init", flush=True)
        return col.clamp(lo, hi).contiguous()

    def param_groups(self, optim: OptimConfig, shader_params: list) -> list[dict]:
        """Same lrs as the disk field's appearance params; no pose groups exist."""
        g = [
            {"params": [self.diffuse_logit], "lr": float(optim.lr_diffuse), "weight_decay": WEIGHT_DECAY},
            {"params": list(shader_params), "lr": float(optim.lr_neural), "weight_decay": WEIGHT_DECAY},
            {"params": [self.refl_logit], "lr": float(optim.lr_diffuse), "weight_decay": WEIGHT_DECAY},
        ]
        if self.alpha_logit is not None:
            g.append({"params": [self.alpha_logit], "lr": float(optim.lr_diffuse),
                      "weight_decay": WEIGHT_DECAY})
        return g

    # ------------------------------------------------------------------ sampling
    def sample(self, rast: torch.Tensor, rast_db: torch.Tensor, cov: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (diffuse [Ncov,3] in (0,1), refl_logit [Ncov,1]) for the covered fragments."""
        uv, uv_da = dr.interpolate(self.uv_attr, rast, self.uv_tri, rast_db=rast_db,
                                   diff_attrs="all")
        chans = [torch.sigmoid(self.diffuse_logit), self.refl_logit]
        if self.alpha_logit is not None:                 # opacity logit, sigmoid AFTER the filter
            chans.append(self.alpha_logit)
        tex = torch.cat(chans, -1)[None]
        if self.tex_filter == "linear-mipmap-linear":
            out = dr.texture(tex.contiguous(), uv, uv_da, filter_mode="linear-mipmap-linear",
                             boundary_mode="clamp", max_mip_level=TEX_MAX_MIP_LEVEL)[0]
        else:                                            # no mips: bilinear or closest texel
            out = dr.texture(tex.contiguous(), uv, filter_mode=self.tex_filter,
                             boundary_mode="clamp")[0]
        out = out[cov]
        self._last_alpha_logit = out[:, 4:5] if self.alpha_logit is not None else None
        return out[:, :3], out[:, 3:4]

    # ------------------------------------------------------------------ checkpoint
    def state_dict(self) -> dict[str, torch.Tensor]:
        sd = {k: getattr(self, k).detach().cpu() for k in _CKPT_KEYS}
        if self.alpha_logit is not None:
            sd[ALPHA_KEY] = self.alpha_logit.detach().cpu()
        return sd

    def load_state_dict(self, sd: dict, *, strict: bool = True) -> None:
        with torch.no_grad():
            for k in _CKPT_KEYS:
                if k not in sd:
                    if strict:
                        raise KeyError(f"checkpoint is missing texture key '{k}'")
                    continue
                dst = getattr(self, k)
                if tuple(sd[k].shape) != tuple(dst.shape):
                    raise ValueError(f"texture key '{k}' shape {tuple(sd[k].shape)} vs "
                                     f"{tuple(dst.shape)} (field.tex_res must match)")
                dst.copy_(sd[k].to(dst.device))


def build_texture_field(mesh: Mesh, cfg: Config, dev: str) -> TextureField:
    if not cfg.field.uv_atlas:
        raise SystemExit("[uvtex] field.kind=uvtex needs field.uv_atlas (make_uv_atlas.py)")
    f = TextureField(mesh, cfg.field.tex_res, cfg.field.uv_atlas).to(dev)
    f.tex_filter = str(cfg.field.tex_filter)
    if getattr(cfg, "alpha", None) is not None and cfg.alpha.enabled:
        f.train_alpha = True
        f.alpha_init = float(cfg.alpha.init_logit)
    f.attach_params()
    print(f"[field] uv texture {f.res}x{f.res} ({f.res * f.res:,} texels), "
          f"{f.N:,} faces as error-attribution elements", flush=True)
    return f
