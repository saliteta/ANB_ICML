"""Module B -- the generic fused PoU gather-blend (Triton forward + backward).

    out[f, :] = sum_k  w[f, k] * feat[cand[f, k], :]           (UNNORMALIZED)

The forward never materializes the eager [Ncov, K, C] gather; the backward replaces the
sort-based `indexing_backward` with a `tl.atomic_add` scatter into `grad_feat`. That scatter's
floating-point accumulation order is non-deterministic -- for bit-exact reproduction use the
eager reference (KANSHADER_EAGER_POU=1). `grad_w` is dense and IS deterministic.

Called twice per frame in the frozen configuration: once with `sigmoid(diffuse_logit)` [N,3]
(the diffuse PoU average) and once with `refl_logit` [N,1] (the per-disk material logit, which
is squashed AFTER the blend). Adding a per-disk feature later is one more call, not a kernel.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kanshader.constants import (
    BLEND_BLOCK_F_BUDGET,
    BLEND_BLOCK_F_MAX,
    BLEND_BLOCK_F_MIN,
    BLEND_MAX_CHANNELS,
)

_TL_DT = {torch.float32: tl.float32, torch.float64: tl.float64}


def _block_f(block_c: int) -> int:
    """Fragment-block size, shrunk as the channel tile grows (keeps the register tile ~8192)."""
    return max(BLEND_BLOCK_F_MIN, min(BLEND_BLOCK_F_MAX, BLEND_BLOCK_F_BUDGET // block_c))


@triton.jit
def _blend_fwd(w_ptr, cand_ptr, feat_ptr, out_ptr, F, K, C,
               BLOCK_F: tl.constexpr, BLOCK_C: tl.constexpr, DT: tl.constexpr):
    offs_f = tl.program_id(0) * BLOCK_F + tl.arange(0, BLOCK_F)
    mf = offs_f < F
    offs_c = tl.arange(0, BLOCK_C)                                       # channels are ONE tile
    mc = offs_c < C
    m2 = mf[:, None] & mc[None, :]
    acc = tl.zeros((BLOCK_F, BLOCK_C), dtype=DT)
    for k in range(0, K):
        idx = tl.load(cand_ptr + offs_f * K + k, mask=mf, other=0)          # [BF] disk ids
        wk = tl.load(w_ptr + offs_f * K + k, mask=mf, other=0.0)            # [BF]
        fk = tl.load(feat_ptr + idx[:, None] * C + offs_c[None, :], mask=m2, other=0.0)  # [BF,BC]
        acc += wk[:, None] * fk
    tl.store(out_ptr + offs_f[:, None] * C + offs_c[None, :], acc, mask=m2)


@triton.jit
def _blend_bwd(go_ptr, w_ptr, cand_ptr, feat_ptr, gw_ptr, gfeat_ptr, F, K, C,
               NEED_GW: tl.constexpr, NEED_GFEAT: tl.constexpr,
               BLOCK_F: tl.constexpr, BLOCK_C: tl.constexpr):
    offs_f = tl.program_id(0) * BLOCK_F + tl.arange(0, BLOCK_F)
    mf = offs_f < F
    offs_c = tl.arange(0, BLOCK_C)
    mc = offs_c < C
    m2 = mf[:, None] & mc[None, :]
    go = tl.load(go_ptr + offs_f[:, None] * C + offs_c[None, :], mask=m2, other=0.0)  # [BF,BC]
    for k in range(0, K):
        idx = tl.load(cand_ptr + offs_f * K + k, mask=mf, other=0)
        if NEED_GW:   # grad_w[f,k] = <grad_out[f,:], feat[cand[f,k],:]>
            fk = tl.load(feat_ptr + idx[:, None] * C + offs_c[None, :], mask=m2, other=0.0)
            tl.store(gw_ptr + offs_f * K + k, tl.sum(go * fk, axis=1), mask=mf)
        if NEED_GFEAT:  # grad_feat[cand[f,k],:] += w[f,k] * grad_out[f,:]   (atomic, no sort)
            wk = tl.load(w_ptr + offs_f * K + k, mask=mf, other=0.0)
            tl.atomic_add(gfeat_ptr + idx[:, None] * C + offs_c[None, :], wk[:, None] * go, mask=m2)


class _Blend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, cand, feat):
        assert w.dtype == feat.dtype and w.dtype in _TL_DT, (w.dtype, feat.dtype)
        # int64 is asserted, not cast: the kernels compute byte offsets as idx*C with the
        # loaded index dtype, so an int32 table silently overflows past 2^31 elements.
        assert cand.dtype == torch.int64
        # feat.shape[1] is read directly, so a [N] feature must be unsqueezed by the caller.
        assert feat.dim() == 2, f"feat must be [N,C], got {tuple(feat.shape)}"
        w = w.contiguous(); cand = cand.contiguous(); feat = feat.contiguous()
        F_, K = w.shape
        C = feat.shape[1]
        # The channel dim is a SINGLE register tile (offs_c = arange(0, BLOCK_C)); a wider
        # feature would need a channel loop rather than silently mis-tiling.
        assert C <= BLEND_MAX_CHANNELS, f"blend supports C <= {BLEND_MAX_CHANNELS}, got {C}"
        ctx.save_for_backward(w, cand, feat)
        out = torch.empty(F_, C, device=w.device, dtype=w.dtype)
        if F_ > 0:                                                       # a zero-size grid is an error
            BC = triton.next_power_of_2(C)
            BF = _block_f(BC)
            _blend_fwd[(triton.cdiv(F_, BF),)](w, cand, feat, out, F_, K, C,
                                               BLOCK_F=BF, BLOCK_C=BC, DT=_TL_DT[w.dtype])
        return out

    @staticmethod
    def backward(ctx, go):
        w, cand, feat = ctx.saved_tensors
        need_gw, _, need_gfeat = ctx.needs_input_grad
        F_, K = w.shape
        C = feat.shape[1]
        go = go.contiguous()
        # grad_w is fully written by the kernel -> empty_like; grad_feat is an atomic target
        # and MUST start at zero.
        gw = torch.empty_like(w) if need_gw else None
        gfeat = torch.zeros_like(feat) if need_gfeat else None
        if F_ > 0 and (need_gw or need_gfeat):
            BC = triton.next_power_of_2(C)
            BF = _block_f(BC)
            _blend_bwd[(triton.cdiv(F_, BF),)](go, w, cand, feat,
                                               gw if need_gw else w,           # dummy ptrs are
                                               gfeat if need_gfeat else feat,  # dead when NEED_*=0
                                               F_, K, C, NEED_GW=need_gw, NEED_GFEAT=need_gfeat,
                                               BLOCK_F=BF, BLOCK_C=BC)
        return gw, None, gfeat


def blend(w, cand, feat):
    """Fused `out[f] = sum_k w[f,k] * feat[cand[f,k]]` -> [Ncov,C], UNNORMALIZED.

    See `kanshader.render.fused.reference_blend` for the normative contract.
    """
    return _Blend.apply(w, cand, feat)
