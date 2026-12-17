"""The staged KAN decoder, the composed shader module, the fragment appearance model, and the
torch.compile wrapper.

Pipeline (all dimensions frozen in constants.py):

    s1: Fourier(xyz)                      39 -> 128 -> 128
    heads OFF THE STAGE-2 LATENT: rough = softplus(head_rough(h)) + 1e-3, tint = sigmoid(head_tint(h))
    s2: + SH(normal)                     153 -> 128 -> 128
    IDE: sh_basis(omega_r, 4) * exp(-l(l+1)/2 * rough)
    s3: + IDE + n.v                      154 -> 128 -> 128
    env: h = env_mlp(cat([h, env_lookup(omega_r)]))   (Linear+ReLU, 144 -> 128 -> 128)
    head_rgb (zero-initialised)          128 -> 3     -> specular in LOGIT space

and the per-fragment composition, with the explicit per-disk material gate:

    col = sigmoid( logit(diff.clamp(1e-4, 1-1e-4)) + m * tint * head_rgb(fused) )
    m   = sigmoid( PoU-blend(refl_logit) )            <- sigmoid AFTER the blend
    diff=              PoU-blend(sigmoid(diffuse_logit))  <- sigmoid BEFORE the blend

The two sigmoid conventions are deliberately opposite; do NOT make them consistent.
Ported from mesh_texture_sg/neural_shader.py:110-141,428-473 and mesh_texture_sg/driver.py:143-221.
"""
from __future__ import annotations

import math

import os
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as Fn

from kanshader.config import EnvConfig
from kanshader.constants import (
    COMPILE_DEFAULT_ON,
    COMPILE_DYNAMIC,
    DIFF_CLAMP_HI,
    DIFF_CLAMP_LO,
    DYNAMO_CACHE_SIZE_LIMIT,
    IDE_DEG,
    NO_COMPILE_ENV_VAR,
    PE_FREQS,
    ROUGH_FLOOR,
    S1_IN,
    S1_LAYERS,
    S2_IN,
    S2_LAYERS,
    S3_IN,
    S3_LAYERS,
    SHADER_CHUNK,
    SH_DEG,
    WIDTH,
)
from kanshader.geometry.field import DiskField
from kanshader.geometry.mesh import Mesh
from kanshader.render.gather import DiskPose, blend_pou, disk_pose, gather_candidates, gather_pou
from kanshader.render.raster import Fragments
from kanshader.shading.encodings import fourier_encode, sh_basis, sh_deg_vec
from kanshader.shading.envmap import EnvironmentMap
from kanshader.shading.kan import kan_block

# Set by maybe_compile(); mark_dynamic_fragments() is a no-op while this is False.
COMPILE_ACTIVE: bool = False


class StagedKAN(nn.Module):
    """Ref-NeRF-style staged deferred network built from FastKAN blocks."""

    def __init__(self) -> None:
        super().__init__()
        # Construction order fixes the state_dict key order; keep it for checkpoint compatibility
        # (and for the parameter-init RNG stream of a fresh run).
        self.s1 = kan_block(S1_IN, WIDTH, S1_LAYERS)
        self.head_rough = nn.Linear(WIDTH, 1)
        self.head_tint = nn.Linear(WIDTH, 3)
        self.s2 = kan_block(S2_IN, WIDTH, S2_LAYERS)
        self.s3 = kan_block(S3_IN, WIDTH, S3_LAYERS)
        self.head_rgb = nn.Linear(WIDTH, 3)
        # Specular is exactly 0 at step 0 so training begins as pure PoU diffuse; this pairs with
        # refl_logit's init of 4.0 (m ~= 0.982) to start at the un-gated additive model.
        nn.init.zeros_(self.head_rgb.weight)
        nn.init.zeros_(self.head_rgb.bias)
        self.ide_deg = IDE_DEG
        self.register_buffer("ide_l", sh_deg_vec(IDE_DEG))
        # Relightable mode (env.relight): stage 3 must not see the reflection DIRECTION, or it
        # memorises the training environment and ignores the env map. It keeps the roughness
        # attenuation (same 25 inputs, so the architecture is unchanged).
        self.no_dir = False
        self.zero_dir = False

    def features(self, pe: torch.Tensor, shn: torch.Tensor, omega_r: torch.Tensor,
                 ndotv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(pe [N,39], shn [N,25], omega_r [N,3], ndotv [N,1])
        -> (h [N,128], tint [N,3], h_s2 [N,128] the stage-2 latent)."""
        h = self.s1(pe)
        h = self.s2(torch.cat([h, shn], -1))
        h_s2 = h
        # LOAD-BEARING: roughness and tint are read off the STAGE-2 latent, before s3 overwrites h.
        # Computing them after s3 would silently make them view-conditioned instead of
        # normal-conditioned, with plausible-looking results.
        rough = Fn.softplus(self.head_rough(h)) + ROUGH_FLOOR
        tint = torch.sigmoid(self.head_tint(h))
        # Ref-NeRF's integrated directional encoding: kappa = 1/rough -> exp(-l(l+1)/(2 kappa)).
        # The l=0 row is exactly 1 (unattenuated DC).
        atten = torch.exp(-self.ide_l * (self.ide_l + 1) * 0.5 * rough)
        # omega_r is unit by construction from unit n and unit view; it is deliberately NOT
        # renormalized here.
        if self.zero_dir:                                # mip_sum: no direction, no roughness
            ide = torch.zeros_like(atten)
        elif self.no_dir:
            ide = atten
        else:
            ide = sh_basis(omega_r, self.ide_deg) * atten
        h = self.s3(torch.cat([h, ide, ndotv], -1))      # concat order [h(128), ide(25), n.v(1)]
        return h, tint, h_s2

    def to_rgb(self, h: torch.Tensor) -> torch.Tensor:
        """Env-fused feature -> [N,3] specular in LOGIT space (not a colour)."""
        return self.head_rgb(h)


@torch.compiler.disable
def _sb_lookup_eager(env, omega_r, frag_env, h_s2):
    """Spherical Beta lookup OUTSIDE torch.compile: inside a compiled graph the activation
    checkpoint is not honoured and the n*n taps x K maps x C features of every fragment are kept
    for backward (~26 KB/fragment, >20 GB on ball). Eager, sb_lookup checkpoints per tap row."""
    return env.sb_lookup(omega_r, frag_env, h_s2)        # checkpoints each tap row itself


class DeferredShader(nn.Module):
    """StagedKAN + EnvironmentMap. This is the ONLY module wrapped by torch.compile."""

    def __init__(self, mesh: Mesh, field: DiskField, partgraph: dict, env_cfg: EnvConfig,
                 dev: str) -> None:
        super().__init__()
        # mlp BEFORE env: the parameter-init RNG stream of the reported runs depends on the order.
        self.mlp = StagedKAN()
        self.env = EnvironmentMap(mesh, field, partgraph, res=env_cfg.res,
                                  channels=env_cfg.channels, max_maps=env_cfg.max_maps,
                                  interval=env_cfg.interval, soft_tau_frac=env_cfg.soft_tau,
                                  width=WIDTH, dev=dev, mip_levels=env_cfg.mip_levels,
                                  mip_filter=env_cfg.mip_filter, mip_bias0=env_cfg.mip_bias0,
                                  init_map=env_cfg.init_map,
                                  sbeta_taps=(int(env_cfg.sbeta_taps)
                                              if env_cfg.spec_mode == "sbeta" else 0),
                                  sbeta_b0=float(env_cfg.sbeta_b0))
        # spec_mode "splitsum": nvdiffrec's split-sum light model replaces the KAN specular
        # (created here, after env, so the other modes keep their RNG stream untouched)
        self.splitsum = env_cfg.spec_mode == "splitsum"
        if self.splitsum:
            from kanshader.shading.splitsum import SplitSumLight
            self.ss = SplitSumLight(int(env_cfg.max_maps), int(env_cfg.ss_res), int(field.N))
        # spec_mode "diffuse": the colour is the field's diffuse alone (KAN / env never run)
        self.diffuse_only = env_cfg.spec_mode == "diffuse"
        self.mlp.no_dir = bool(env_cfg.relight)
        self.env.relight = bool(env_cfg.relight)
        # spec_mode "mip_sum": the KAN predicts ONLY 6 level logits (softmax weights); the specular
        # colour is sum_l w_l * Env_l(omega_r) in linear radiance. Stage 3 sees no direction.
        self.mip_sum = env_cfg.spec_mode == "mip_sum"
        if self.mip_sum:
            self.mlp.zero_dir = True
            self.head_lvl = nn.Linear(WIDTH, int(env_cfg.mip_levels))
            # plain Linear init: 6 logits, softmax over the levels (uniform-ish at step 0)
            # Camera response: two GLOBAL scalars (not a colour), out = clip(e * lin^gamma).
            # Init e = 1, gamma = 1/2.4 (close to sRGB); the reference renders are far more
            # compressive (ball: ~0.71 * L^0.30), so both are learned.
            self.log_exposure = nn.Parameter(torch.zeros(()))
            self.log_gamma = nn.Parameter(torch.tensor(math.log(1 / 2.4)))
            self.tone = str(env_cfg.tone)              # "learned" | "srgb" | "lut" (e.g. AgX)
            if self.tone == "lut":
                lut = torch.as_tensor(np.load(env_cfg.tone_lut), dtype=torch.float32)  # [3,N,N,N]
                lev = np.load(env_cfg.tone_lut.replace(".npy", "_levels.npy").replace(
                    "agx_lut_levels", "agx_lut_levels"))
                self.register_buffer("tone_lut", lut[None].contiguous())             # [1,3,r,g,b]
                self.lut_n = int(lut.shape[-1])
                self.lut_lo = float(np.log2(lev[1]))
                self.lut_hi = float(np.log2(lev[-1]))
            self.strength = float(env_cfg.strength)    # world Background strength (fixed gain)
            # Residual light (switched on at env.residual_start): from the stage-3 latent and the
            # reflection direction, an RGB linear-light term added to diffuse + env specular.
            # Zero-init output, so switching it on does not change the image.
            self.res_start = int(env_cfg.residual_start)
            self.res_on = False
            if self.res_start >= 0:
                self.res_net = kan_block(WIDTH + (IDE_DEG + 1) ** 2 + 1, WIDTH, 2)
                self.head_res = nn.Linear(WIDTH, 3)
                nn.init.zeros_(self.head_res.weight)
                nn.init.zeros_(self.head_res.bias)
        self.to(dev)

    def forward(self, pe: torch.Tensor, shn: torch.Tensor, omega_r: torch.Tensor,
                ndotv: torch.Tensor, frag_env: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (spec_logit [N,3] BEFORE the tint multiply, tint [N,3] in (0,1))."""
        h, tint, h_s2 = self.mlp.features(pe, shn, omega_r, ndotv)
        if self.mip_sum:
            w = torch.softmax(self.head_lvl(h), dim=-1)               # [N,L], sums to 1
            lv = self.env.level_radiance(omega_r, frag_env)            # [N,L,3] linear radiance
            spec = self.strength * (w.unsqueeze(-1) * lv).sum(1)
            if self.res_on:                                            # 2nd output = residual
                ide = sh_basis(omega_r, self.mlp.ide_deg)
                res = self.head_res(self.res_net(torch.cat([h, ide, ndotv], -1)))
            else:
                res = torch.zeros_like(spec)
            return spec, res
        # Split-sum style level weights, read off the stage-2 latent like roughness/tint
        # (None when env.mip_levels == 1, which keeps the original single-resolution lookup).
        mip_w = self.env.mip_weights(h_s2)
        # frag_env arrives as an ARGUMENT, never as an attribute read: env.face_envw is replaced by
        # a fresh tensor on every growth, and a compiled graph would keep the stale one.
        if self.env.sbeta_taps:                  # Spherical Beta convolution of the latent table
            env_feat = _sb_lookup_eager(self.env, omega_r, frag_env, h_s2)
        else:
            env_feat = self.env.lookup(omega_r, frag_env, mip_w)
        h = self.env.fuse(h, env_feat)
        return self.mlp.to_rgb(h), tint

    def load_compat(self, state_dict: dict) -> tuple[int, int]:
        """Load a shader checkpoint, tolerating a different env-map count.

        Returns (n_loaded, n_expected) where n_expected = len(self.state_dict()): plain
        load_state_dict(strict=False) silently tolerates loading NOTHING, so the caller must be
        able to assert the count. Keys present in the checkpoint but not in this module (notably
        `env.head_envw.*`, the deleted K-basis blend head that every reported checkpoint carries)
        are reported and dropped.
        """
        sd = dict(state_dict)
        if "env.env_table" in sd:                       # env maps may have grown between ckpts
            cur = self.env.env_table
            old = sd["env.env_table"]
            if tuple(old.shape) != tuple(cur.shape):
                if tuple(old.shape[1:]) != tuple(cur.shape[1:]):
                    raise SystemExit(
                        f"[shader] env table {tuple(old.shape)} vs {tuple(cur.shape)}: only the "
                        f"map count may differ; rebuild the scene from the run's config.yaml")
                old = old.to(cur.device)
                new = cur.data.clone()
                ne = min(old.shape[0], new.shape[0])
                new[:ne] = old[:ne]
                for e in range(ne, new.shape[0]):
                    new[e] = old[0]                     # extra maps warm-start from map 0
                sd["env.env_table"] = new
        ref = self.state_dict()
        keep = {k: v for k, v in sd.items()
                if k in ref and tuple(v.shape) == tuple(ref[k].shape)}
        dropped = sorted(k for k in sd if k not in keep)
        if dropped:
            print(f"[shader] load_compat dropped {len(dropped)} unused/mismatched key(s): "
                  f"{', '.join(dropped)}", flush=True)
        self.load_state_dict(keep, strict=False)
        return len(keep), len(ref)


@dataclass
class ShadeContext:
    """Everything shade_fragments needs that does not change per fragment batch."""
    field: DiskField
    shader: nn.Module            # the (possibly compiled) forward handle
    env: EnvironmentMap          # the RAW env module (face_envw is read here, not in forward)
    pose: DiskPose
    ops: Any                     # fused Triton or eager PoU primitives
    capture: dict | None         # None = no capture; a dict receives cand / wn / cov
    ss_maps: Any = None          # splitsum: per-render prefiltered cubemaps of the active maps


def shade_fragments(frag: Fragments, ctx: ShadeContext) -> torch.Tensor:
    """[Ncov] fragments -> [Ncov,3] final colour in [0,1] (pre-composite)."""
    field = ctx.field
    if frag.diff is not None:                                       # UV-texture field
        # Appearance already sampled from the texture (same conventions: sigmoid before the
        # filter for diffuse, after it for the gate). Error attribution is per FACE.
        w = wsum = cand = None
        if ctx.capture is not None:
            ctx.capture["cand"] = frag.fid[:, None]
            ctx.capture["wn"] = torch.ones_like(frag.pc[:, :1])
            ctx.capture["cov"] = frag.cov
        diff = frag.diff
    else:
        cand = gather_candidates(field, frag.fid)                   # [Ncov,kmax] int64
        if frag.foot is not None:                                   # footprint prefilter (aa_sigma)
            from kanshader.render.gather import gather_pou_aa
            w, wsum = gather_pou_aa(frag.pc, cand, ctx.pose, frag.foot, frag.n, frag.view,
                                    float(field.aa_sigma))
        else:
            w, wsum = gather_pou(ctx.ops, frag.pc, cand, ctx.pose, field.sig2, n=frag.n)
        if ctx.capture is not None:                                 # adaptive-env error probe hook
            ctx.capture["cand"] = cand
            ctx.capture["wn"] = w / wsum
            ctx.capture["cov"] = frag.cov
        # Diffuse: sigmoid BEFORE the PoU blend (opposite convention to the material gate below).
        blend = getattr(field, "blend", "pou")
        if blend != "pou":                                          # draw-order ablation
            from kanshader.render.gather import composite_ordered
            diff = composite_ordered(w, cand, torch.sigmoid(field.diffuse_logit), blend,
                                     ctx.pose, frag.pc, frag.view)
        else:
            shr = getattr(field, "sh_rest", None)
            if shr is None:
                diff = blend_pou(ctx.ops, w, wsum, cand, torch.sigmoid(field.diffuse_logit))  # [Ncov,3]
            else:                                                   # field.sh_degree > 0
                nb = shr.shape[1]
                feat = torch.cat([torch.sigmoid(field.diffuse_logit), shr.reshape(shr.shape[0], -1)], 1)
                b = blend_pou(ctx.ops, w, wsum, cand, feat)          # [Ncov,3+3*nb]
                Y = sh_basis(-frag.view, field.sh_degree)[:, 1:]     # camera->surface dir
                diff = (b[:, :3] + (b[:, 3:].reshape(-1, nb, 3) * Y[:, :, None]).sum(1)).clamp(0, 1)
    if getattr(ctx.env, "relight", False):
        # Relightable: the blended disk colour is an ALBEDO lit by the env map's Lambertian
        # irradiance at the shading normal (normalized so the training env averages to 1).
        diff = diff * ctx.env.irradiance(frag.n, ctx.env.face_envw[frag.fid])

    if getattr(_raw_shader(ctx.shader), "diffuse_only", False):     # field ablation: diffuse only
        return _with_alpha(diff, ctx, w, wsum, cand, frag)

    if ctx.ss_maps is not None:                                     # TRUE split-sum (no KAN)
        ss = _raw_shader(ctx.shader).ss
        ks = blend_pou(ctx.ops, w, wsum, cand, ss.ss_ks)                # [Ncov,3] occ/rough/metal
        out = ss.shade(ctx.ss_maps, diff, ks, frag.n, frag.view, ctx.env.face_envw[frag.fid])
        return _with_alpha(out, ctx, w, wsum, cand, frag)

    n = frag.n
    view = frag.view                                                # outgoing (surface -> camera)
    ndv = (n * view).sum(-1, keepdim=True)                          # UNCLAMPED; negative on backfaces
    omega_r = 2 * ndv * n - view                                    # reflection of the view dir
    frag_env = ctx.env.face_envw[frag.fid]                          # [Ncov,K] soft region weights
    pe = fourier_encode((frag.pc - field.p_center) / field.p_scale, PE_FREQS)
    shn = sh_basis(n, SH_DEG)

    # Chunk the decoder over fragments: the KAN RBF expansion is O(Ncov * din * grids) and OOMs at
    # SSAA / video resolution. Per-fragment independence makes this numerically exact.
    Ncov = pe.shape[0]
    if Ncov <= SHADER_CHUNK:
        mark_dynamic_fragments(pe, shn, omega_r, ndv, frag_env)
        c_s, tint = ctx.shader(pe, shn, omega_r, ndv, frag_env)
    else:
        _cs, _ti = [], []
        for a in range(0, Ncov, SHADER_CHUNK):
            b = min(a + SHADER_CHUNK, Ncov)
            mark_dynamic_fragments(pe[a:b], shn[a:b], omega_r[a:b], ndv[a:b], frag_env[a:b])
            cc, tt = ctx.shader(pe[a:b], shn[a:b], omega_r[a:b], ndv[a:b], frag_env[a:b])
            _cs.append(cc)
            _ti.append(tt)
        c_s = torch.cat(_cs, 0)
        tint = torch.cat(_ti, 0)

    if getattr(_raw_shader(ctx.shader), "mip_sum", False):
        # linear-light composite: diffuse (baked) + gate * env radiance, then the learned global
        # camera response clip(e * lin^gamma)
        sh = _raw_shader(ctx.shader)
        g = torch.sigmoid(_gate_logit(frag, ctx, w, wsum, cand))
        d_lin = _srgb_to_lin(diff)
        s_lin = g * c_s
        r_lin = tint                                    # mip_sum: the residual light [N,3]
        if DECOMP is not None:                          # decomposition probe (analysis only)
            DECOMP.setdefault("diffuse", []).append(d_lin.detach())
            DECOMP.setdefault("env_spec", []).append(s_lin.detach())
            DECOMP.setdefault("residual", []).append(r_lin.detach())
            DECOMP.setdefault("gate", []).append(g.detach())
        lin = (d_lin + s_lin + r_lin).clamp(min=0)
        if getattr(sh, "legacy_srgb", False) or getattr(sh, "tone", "learned") == "srgb":
            out = _lin_to_srgb(lin.clamp(0, 1))
        elif getattr(sh, "tone", "learned") == "lut":
            out = apply_tone_lut(sh, lin)
        else:
            out = (sh.log_exposure.exp() * lin.clamp(min=1e-6) ** sh.log_gamma.exp()).clamp(0, 1)
        return _with_alpha(out, ctx, w, wsum, cand, frag)
    spec = tint * c_s                                               # Ref-NeRF specular colour cap
    # Material gate: sigmoid AFTER the PoU blend of the LOGITS. Blending logits then squashing is a
    # different function from blending sigmoids, and the difference is largest exactly at material
    # boundaries -- which is where the inspectability claim lives.
    refl_gate = torch.sigmoid(_gate_logit(frag, ctx, w, wsum, cand))   # [Ncov,1]
    spec_eff = refl_gate * spec
    base = torch.logit(diff.clamp(DIFF_CLAMP_LO, DIFF_CLAMP_HI))    # additive base in logit space
    return _with_alpha(torch.sigmoid(base + spec_eff), ctx, w, wsum, cand, frag)


DECOMP: dict | None = None      # set to {} by analysis tools to capture the light components


def _raw_shader(m):
    return getattr(m, "_orig_mod", m)


def _gate_logit(frag, ctx, w, wsum, cand):
    """Material-gate LOGIT per fragment: texture sample or PoU blend of the disks."""
    if frag.refl is not None:
        return frag.refl
    return blend_pou(ctx.ops, w, wsum, cand, ctx.field.refl_logit)


def _with_alpha(rgb, ctx, w, wsum, cand, frag=None):
    """Append the opacity (sigmoid AFTER the PoU blend / texture filter, like the gate)."""
    fo = getattr(ctx.field, "face_opacity", None)
    if fo is not None and frag is not None:                         # fixed material opacity
        op = fo[frag.fid][:, None]
        ndv = (frag.n * frag.view).sum(-1, keepdim=True).abs().clamp(0, 1)
        f0 = ctx.field.fresnel_f0
        fr = f0 + (1 - f0) * (1 - ndv) ** 5                         # Schlick
        return torch.cat([rgb, 1 - (1 - op) * (1 - fr)], -1)
    al = getattr(ctx.field, "alpha_logit", None)
    if al is None:
        return rgb
    if frag is not None and frag.alpha is not None:                 # UV texture
        return torch.cat([rgb, torch.sigmoid(frag.alpha)], -1)
    a = torch.sigmoid(blend_pou(ctx.ops, w, wsum, cand, al))
    return torch.cat([rgb, a], -1)


def apply_tone_lut(sh, lin: torch.Tensor) -> torch.Tensor:
    """Exact display transform tabulated by Blender (agx_lut.py): [N,3] linear -> [N,3] display.
    Grid levels per channel: 0, then 2^e for e evenly spaced in [lut_lo, lut_hi]; trilinear in
    that (log) index space, differentiable through grid_sample."""
    n = sh.lut_n
    x = lin.clamp(min=0)
    lo = 2.0 ** sh.lut_lo
    idx = torch.where(x <= lo, x / lo,
                      1 + (torch.log2(x.clamp(min=lo)) - sh.lut_lo) * (n - 2) / (sh.lut_hi - sh.lut_lo))
    g = (idx.clamp(0, n - 1) / (n - 1) * 2 - 1)                    # [N,3] in (r,g,b) order
    grid = g[:, [2, 1, 0]].view(1, -1, 1, 1, 3)                    # grid (x,y,z) = (b,g,r)
    out = Fn.grid_sample(sh.tone_lut, grid, mode="bilinear", padding_mode="border",
                         align_corners=True)                        # [1,3,N,1,1]
    return out[0, :, :, 0, 0].T.clamp(0, 1)


def _srgb_to_lin(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp(0, 1)
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c: torch.Tensor) -> torch.Tensor:
    return torch.where(c <= 0.0031308, 12.92 * c, 1.055 * c.clamp(min=1e-8) ** (1 / 2.4) - 0.055)


def make_shade_fn(field: DiskField, shader: nn.Module, env: EnvironmentMap,
                  verts: torch.Tensor, ops, *,
                  capture: dict | None = None) -> Callable[[Fragments], torch.Tensor]:
    """Bind the per-render state and return the callback the renderer invokes per layer.

    `shader` is the forward handle (compiled or raw); `env` must be the RAW module so face_envw
    growth is visible immediately. The disk pose is built ONCE per render from the live verts, so
    image gradients reach the mesh vertices through the barycentric weights.
    """
    pose = None if getattr(field, "is_texture", False) else disk_pose(field, verts)
    ss = getattr(_raw_shader(shader), "ss", None)
    ss_maps = ss.build(int(env.n)) if getattr(_raw_shader(shader), "splitsum", False) else None
    ctx = ShadeContext(field=field, shader=shader, env=env, pose=pose, ops=ops, capture=capture,
                       ss_maps=ss_maps)

    def _shade(frag: Fragments, layer: int = 0) -> torch.Tensor:
        if layer == 0:
            return shade_fragments(frag, ctx)
        # deeper peeled layers: same shading, but never overwrite the error-probe capture
        cap, ctx.capture = ctx.capture, None
        try:
            return shade_fragments(frag, ctx)
        finally:
            ctx.capture = cap

    return _shade


def maybe_compile(module: nn.Module) -> nn.Module:
    """Wrap the DeferredShader in torch.compile unless KANSHADER_NO_COMPILE is set.

    A WRAPPER, never a rewrite: the same python forward runs either way, with default mode (no
    max-autotune, no cudagraphs -- neither survives the per-frame-varying fragment count or
    nvdiffrast's allocator) and no autocast. dynamic=True is mandatory rather than an
    optimisation: Ncov changes every view and the SHADER_CHUNK loop adds a tail-sized bucket, so
    static shapes would recompile until the cache limit and then silently fall back to eager.
    """
    global COMPILE_ACTIVE
    if not COMPILE_DEFAULT_ON or os.environ.get(NO_COMPILE_ENV_VAR):
        COMPILE_ACTIVE = False
        return module
    try:
        import torch._dynamo as _dynamo
        _dynamo.config.cache_size_limit = max(int(_dynamo.config.cache_size_limit),
                                              DYNAMO_CACHE_SIZE_LIMIT)
    except Exception as exc:                        # a Dynamo API change must never block training
        print(f"[compile] could not raise the dynamo cache limit ({exc})", flush=True)
    COMPILE_ACTIVE = True
    print(f"[compile] shader wrapped in torch.compile(dynamic={COMPILE_DYNAMIC}); "
          f"set {NO_COMPILE_ENV_VAR}=1 to disable", flush=True)
    return torch.compile(module, dynamic=COMPILE_DYNAMIC)


def mark_dynamic_fragments(*tensors: torch.Tensor) -> None:
    """Belt-and-braces dim-0 dynamism for the five shader inputs.

    dynamic=True already covers this; the explicit marks stop a shape bucket from being
    specialised. Wrapped in try/except so a Dynamo API change can never break training.
    """
    if not COMPILE_ACTIVE:
        return
    try:
        from torch._dynamo import mark_dynamic
        for t in tensors:
            mark_dynamic(t, 0)
    except Exception:
        pass
