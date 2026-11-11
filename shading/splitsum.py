"""True split-sum specular (env.spec_mode = "splitsum"): nvdiffrec's light model, no KAN.

Per fragment (the disk field gives the materials by the usual PoU blend):
    kd                 = srgb2lin( PoU(sigmoid(diffuse_logit)) )       albedo, linear
    (occ, rough, metal) = PoU(ks)                                       per-disk [N,3], nvdiffrec's
                                                                        ks_min/ks_max = [0,.08,0]/[1,1,1]
    spec_col = 0.04 (1 - metal) + kd metal,   diff_col = kd (1 - metal)
    diffuse  = Irr(n) * diff_col                                        Irr = ru.diffuse_cubemap
    (A, B)   = FG_LUT(n.v, rough)                                       nvdiffrec's bsdf_256_256.bin
    specular = Pre(omega_r, mip(rough)) * (spec_col A + B)              GGX-prefiltered mip chain
    colour   = lin2srgb( (diffuse + specular) * (1 - occ) )

Light: one LEARNED RGB cubemap 6 x R x R per adaptive region map (the same per-part routing and
soft borders as every other mode: frag_env weights blend the K lookups). Every render rebuilds
each active map's mip chain (box 2x2 down to 16^2) and prefilters it with renderutils'
specular_cubemap (roughness 0.08 .. 0.5 over the levels, 1.0 on the last) and diffuse_cubemap,
exactly nvdiffrec's EnvironmentLight.build_mips; gradients reach the base cubemaps.

renderutils is nvdiffrec's CUDA extension, loaded straight from the nvdiffrec checkout
(JIT-built once into the torch extension cache).
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn as nn
import torch.nn.functional as Fn

NVDIFFREC = os.environ.get("NVDIFFREC_DIR", "/home/saliteta/workspace/nvdiffrec")
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FG_LUT_PATH = os.path.join(_HERE, "render_assets", "bsdf_256_256.bin")
LIGHT_MIN_RES = 16
MIN_ROUGHNESS, MAX_ROUGHNESS = 0.08, 0.5
KS_MIN = (0.0, 0.08, 0.0)
KS_MAX = (1.0, 1.0, 1.0)
LIGHT_REG = 0.005               # nvdiffrec: reg_loss += lgt.regularizer() * 0.005

_ru = None


def renderutils():
    """nvdiffrec's renderutils package, imported by path (its CUDA plugin JIT-builds once)."""
    global _ru
    if _ru is not None:
        return _ru
    env = sys.prefix
    os.environ.setdefault("CUDA_HOME", env)
    inc = os.path.join(env, "targets", "x86_64-linux", "include")
    os.environ["CPATH"] = inc + (":" + os.environ["CPATH"] if os.environ.get("CPATH") else "")
    libs = [os.path.join(_HERE, "render_assets", "cuda_link"),
            os.path.join(env, "targets", "x86_64-linux", "lib"), os.path.join(env, "lib"),
            "/usr/lib/wsl/lib"]
    os.environ["LIBRARY_PATH"] = ":".join(libs + [os.environ.get("LIBRARY_PATH", "")])
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
    path = os.path.join(NVDIFFREC, "render", "renderutils")
    spec = importlib.util.spec_from_file_location("nvdr_renderutils", os.path.join(path, "__init__.py"),
                                                  submodule_search_locations=[path])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["nvdr_renderutils"] = mod
    spec.loader.exec_module(mod)
    _ru = mod
    return mod


def _srgb_to_lin(c):
    c = c.clamp(0, 1)
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c):
    c = c.clamp(0, 1)
    return torch.where(c <= 0.0031308, 12.92 * c, 1.055 * c.clamp(min=1e-8) ** (1 / 2.4) - 0.055)


def _avg_pool_nhwc(x):
    return Fn.avg_pool2d(x.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1).contiguous()


class SplitSumLight(nn.Module):
    """K learnable cubemaps [K,6,R,R,3] (linear radiance, init 0.5 like nvdiffrec) + per-disk ks."""

    def __init__(self, n_maps: int, res: int, n_disks: int) -> None:
        super().__init__()
        self.ss_cube = nn.Parameter(torch.full((n_maps, 6, res, res, 3), 0.5))
        g = torch.Generator().manual_seed(0)
        occ = torch.rand(n_disks, 1, generator=g) * 0.01                       # nvdiffrec ksR init
        rough = KS_MIN[1] + torch.rand(n_disks, 1, generator=g) * (KS_MAX[1] - KS_MIN[1])
        metal = torch.rand(n_disks, 1, generator=g) * (KS_MAX[2] - KS_MIN[2])
        self.ss_ks = nn.Parameter(torch.cat([occ, rough, metal], 1))
        self.register_buffer("ks_lo", torch.tensor(KS_MIN), persistent=False)
        self.register_buffer("ks_hi", torch.tensor(KS_MAX), persistent=False)
        lut = np.fromfile(FG_LUT_PATH, dtype=np.float32).reshape(1, 256, 256, 2)
        self.register_buffer("fg_lut", torch.from_numpy(lut), persistent=False)

    # ---- optimisation helpers (called by train.py) ----
    @torch.no_grad()
    def clamp_(self) -> None:
        self.ss_cube.clamp_(min=0.0)
        self.ss_ks.copy_(torch.maximum(torch.minimum(self.ss_ks, self.ks_hi), self.ks_lo))

    def regularizer(self, n_active: int) -> torch.Tensor:
        b = self.ss_cube[:n_active]
        white = b.mean(-1, keepdim=True)
        return LIGHT_REG * (b - white).abs().mean()

    @torch.no_grad()
    def copy_map(self, dst: int, src: int) -> None:
        self.ss_cube.data[dst].copy_(self.ss_cube.data[src])

    # ---- per render ----
    def build(self, n_active: int, cutoff: float = 0.99):
        """-> list over the active maps of (specular mip list, diffuse cubemap).

        Training rebuilds every render (gradients reach the base cubemaps). Without grad (eval,
        FPS bench, viewer) the prefiltered maps are cached until the cubemaps change, as any
        renderer would prefilter a fixed light once."""
        if not torch.is_grad_enabled():
            key = (int(n_active), self.ss_cube._version, self.ss_cube.data_ptr())
            if getattr(self, "_cache_key", None) == key:
                return self._cache
            self._cache = self._build(n_active, cutoff)
            self._cache_key = key
            return self._cache
        return self._build(n_active, cutoff)

    def _build(self, n_active: int, cutoff: float):
        ru = renderutils()
        out = []
        for k in range(n_active):
            spec = [self.ss_cube[k]]
            while spec[-1].shape[1] > LIGHT_MIN_RES:
                spec.append(_avg_pool_nhwc(spec[-1]))
            diffuse = ru.diffuse_cubemap(spec[-1])
            L = len(spec)
            for i in range(L - 1):
                r = (i / (L - 2)) * (MAX_ROUGHNESS - MIN_ROUGHNESS) + MIN_ROUGHNESS
                spec[i] = ru.specular_cubemap(spec[i], r, cutoff)
            spec[-1] = ru.specular_cubemap(spec[-1], 1.0, cutoff)
            out.append((spec, diffuse))
        return out

    @staticmethod
    def _mip(rough: torch.Tensor, L: int) -> torch.Tensor:
        return torch.where(
            rough < MAX_ROUGHNESS,
            (rough.clamp(MIN_ROUGHNESS, MAX_ROUGHNESS) - MIN_ROUGHNESS)
            / (MAX_ROUGHNESS - MIN_ROUGHNESS) * (L - 2),
            (rough.clamp(MAX_ROUGHNESS, 1.0) - MAX_ROUGHNESS) / (1.0 - MAX_ROUGHNESS) + L - 2)

    def shade(self, maps, kd_srgb: torch.Tensor, ks: torch.Tensor, n: torch.Tensor,
              view: torch.Tensor, frag_env: torch.Tensor) -> torch.Tensor:
        """kd_srgb [N,3] (0..1 display albedo), ks [N,3] (occ, rough, metal), n / view [N,3] unit
        (view = surface -> camera), frag_env [N,K] region weights -> [N,3] display colour."""
        N = n.shape[0]
        kd = _srgb_to_lin(kd_srgb)
        occ, rough, metal = ks[:, 0:1], ks[:, 1:2], ks[:, 2:3]
        spec_col = (1.0 - metal) * 0.04 + kd * metal
        diff_col = kd * (1.0 - metal)
        nv = (n * view).sum(-1, keepdim=True)
        refl = Fn.normalize(2 * nv * n - view, dim=-1)
        ndv = nv.clamp(min=1e-4)
        fg = dr.texture(self.fg_lut, torch.cat([ndv, rough], -1).view(1, N, 1, 2).contiguous(),
                        filter_mode="linear", boundary_mode="clamp").view(N, 2)
        refl_t = refl.view(1, N, 1, 3).contiguous()
        nrm_t = n.view(1, N, 1, 3).contiguous()
        diff_l = 0.0
        spec_l = 0.0
        for k, (spec, diffuse) in enumerate(maps):
            wk = frag_env[:, k:k + 1]
            d = dr.texture(diffuse[None], nrm_t, filter_mode="linear", boundary_mode="cube").view(N, 3)
            lvl = self._mip(rough, len(spec)).view(1, N, 1)
            s = dr.texture(spec[0][None], refl_t, mip=[m[None] for m in spec[1:]],
                           mip_level_bias=lvl, filter_mode="linear-mipmap-linear",
                           boundary_mode="cube").view(N, 3)
            diff_l = diff_l + wk * d
            spec_l = spec_l + wk * s
        reflectance = spec_col * fg[:, 0:1] + fg[:, 1:2]
        lin = (diff_l * diff_col + spec_l * reflectance) * (1.0 - occ)
        return _lin_to_srgb(lin)
