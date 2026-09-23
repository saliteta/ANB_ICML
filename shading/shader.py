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

import os
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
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

    def features(self, pe: torch.Tensor, shn: torch.Tensor, omega_r: torch.Tensor,
                 ndotv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(pe [N,39], shn [N,25], omega_r [N,3], ndotv [N,1]) -> (h [N,128], tint [N,3])."""
        h = self.s1(pe)
        h = self.s2(torch.cat([h, shn], -1))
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
        ide = sh_basis(omega_r, self.ide_deg) * atten
        h = self.s3(torch.cat([h, ide, ndotv], -1))      # concat order [h(128), ide(25), n.v(1)]
        return h, tint

    def to_rgb(self, h: torch.Tensor) -> torch.Tensor:
        """Env-fused feature -> [N,3] specular in LOGIT space (not a colour)."""
        return self.head_rgb(h)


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
                                  width=WIDTH, dev=dev)
        self.to(dev)

    def forward(self, pe: torch.Tensor, shn: torch.Tensor, omega_r: torch.Tensor,
                ndotv: torch.Tensor, frag_env: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (spec_logit [N,3] BEFORE the tint multiply, tint [N,3] in (0,1))."""
        h, tint = self.mlp.features(pe, shn, omega_r, ndotv)
        # frag_env arrives as an ARGUMENT, never as an attribute read: env.face_envw is replaced by
        # a fresh tensor on every growth, and a compiled graph would keep the stale one.
        env_feat = self.env.lookup(omega_r, frag_env)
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


def shade_fragments(frag: Fragments, ctx: ShadeContext) -> torch.Tensor:
    """[Ncov] fragments -> [Ncov,3] final colour in [0,1] (pre-composite)."""
    field = ctx.field
    cand = gather_candidates(field, frag.fid)                       # [Ncov,kmax] int64
    w, wsum = gather_pou(ctx.ops, frag.pc, cand, ctx.pose, field.sig2)
    if ctx.capture is not None:                                     # adaptive-env error probe hook
        ctx.capture["cand"] = cand
        ctx.capture["wn"] = w / wsum
        ctx.capture["cov"] = frag.cov
    # Diffuse: sigmoid BEFORE the PoU blend (opposite convention to the material gate below).
    diff = blend_pou(ctx.ops, w, wsum, cand, torch.sigmoid(field.diffuse_logit))   # [Ncov,3]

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

    spec = tint * c_s                                               # Ref-NeRF specular colour cap
    # Material gate: sigmoid AFTER the PoU blend of the LOGITS. Blending logits then squashing is a
    # different function from blending sigmoids, and the difference is largest exactly at material
    # boundaries -- which is where the inspectability claim lives.
    refl_gate = torch.sigmoid(blend_pou(ctx.ops, w, wsum, cand, field.refl_logit))   # [Ncov,1]
    spec_eff = refl_gate * spec
    base = torch.logit(diff.clamp(DIFF_CLAMP_LO, DIFF_CLAMP_HI))    # additive base in logit space
    return torch.sigmoid(base + spec_eff)


def make_shade_fn(field: DiskField, shader: nn.Module, env: EnvironmentMap,
                  verts: torch.Tensor, ops, *,
                  capture: dict | None = None) -> Callable[[Fragments], torch.Tensor]:
    """Bind the per-render state and return the callback the renderer invokes per layer.

    `shader` is the forward handle (compiled or raw); `env` must be the RAW module so face_envw
    growth is visible immediately. The disk pose is built ONCE per render from the live verts, so
    image gradients reach the mesh vertices through the barycentric weights.
    """
    pose = disk_pose(field, verts)
    ctx = ShadeContext(field=field, shader=shader, env=env, pose=pose, ops=ops, capture=capture)

    def _shade(frag: Fragments) -> torch.Tensor:
        return shade_fragments(frag, ctx)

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
