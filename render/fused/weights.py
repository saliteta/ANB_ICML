"""Module A -- Gaussian PoU weights (Triton forward + backward).

    w[f, k] = exp(-q)                                       fragment f, candidate k
    iso   : q = (dt1^2 + dt2^2) / sig2                      sig2 = 2*sigma^2, a python float
    aniso : q = 0.5 * ((dt1*is1)^2 + (dt2*is2)^2)           the trained (TRAIN_GEOM) path
    dt_i  = <pc[f] - cen[c], t_i[c]>                        tangent-plane coordinates

The iso branch survives ONLY as the numerical anchor: at init s == sigma, so
0.5*(dt/s)^2 == dt^2/sig2 exactly and step 0 is identical either way. It also gives the
gradcheck a second branch to cover. The opacity factor of the source (`HAS_OP`) is deleted
along with `train_opacity`.

Backward writes a DENSE grad to `pc` (register-accumulated over k, hence deterministic) and
ATOMIC scatter-adds to `cen / t1e / t2e [N,3]` and `is1 / is2 [N]`. The atomic accumulation
order varies run to run, so the fused backward is NOT bit-reproducible -- use the eager
reference (KANSHADER_EAGER_POU=1) when bit-exactness matters.

The iso `sig2` scalar is applied at fp32 precision inside the kernel regardless of the tensor
dtype; the float64 tests therefore use an exactly-representable sig2 (2.0).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kanshader.constants import POU_BLOCK_F

# Only fp32 (the pipeline) and fp64 (the gradcheck oracle) are supported; the kernels index
# with `idx * 3`, so anything else would need a different load path anyway.
_TL_DT = {torch.float32: tl.float32, torch.float64: tl.float64}
_BF = POU_BLOCK_F


@triton.jit
def _pou_fwd(pc_ptr, cand_ptr, cen_ptr, t1_ptr, t2_ptr, is1_ptr, is2_ptr, w_ptr,
             F, K, sig2, ANISO: tl.constexpr, BLOCK_F: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_F + tl.arange(0, BLOCK_F)
    mf = offs < F
    px = tl.load(pc_ptr + offs * 3 + 0, mask=mf, other=0.0)
    py = tl.load(pc_ptr + offs * 3 + 1, mask=mf, other=0.0)
    pz = tl.load(pc_ptr + offs * 3 + 2, mask=mf, other=0.0)
    for k in range(0, K):
        idx = tl.load(cand_ptr + offs * K + k, mask=mf, other=0)
        ppx = px - tl.load(cen_ptr + idx * 3 + 0, mask=mf, other=0.0)
        ppy = py - tl.load(cen_ptr + idx * 3 + 1, mask=mf, other=0.0)
        ppz = pz - tl.load(cen_ptr + idx * 3 + 2, mask=mf, other=0.0)
        dt1 = (ppx * tl.load(t1_ptr + idx * 3 + 0, mask=mf, other=0.0)
               + ppy * tl.load(t1_ptr + idx * 3 + 1, mask=mf, other=0.0)
               + ppz * tl.load(t1_ptr + idx * 3 + 2, mask=mf, other=0.0))
        dt2 = (ppx * tl.load(t2_ptr + idx * 3 + 0, mask=mf, other=0.0)
               + ppy * tl.load(t2_ptr + idx * 3 + 1, mask=mf, other=0.0)
               + ppz * tl.load(t2_ptr + idx * 3 + 2, mask=mf, other=0.0))
        if ANISO:
            a1 = dt1 * tl.load(is1_ptr + idx, mask=mf, other=0.0)
            a2 = dt2 * tl.load(is2_ptr + idx, mask=mf, other=0.0)
            q = 0.5 * (a1 * a1 + a2 * a2)
        else:
            q = (dt1 * dt1 + dt2 * dt2) / sig2
        g = tl.exp(-q)                                                # no truncation, no cutoff
        tl.store(w_ptr + offs * K + k, g, mask=mf)


@triton.jit
def _pou_bwd(go_ptr, w_ptr, pc_ptr, cand_ptr, cen_ptr, t1_ptr, t2_ptr, is1_ptr, is2_ptr,
             gpc_ptr, gcen_ptr, gt1_ptr, gt2_ptr, gis1_ptr, gis2_ptr,
             F, K, sig2, ANISO: tl.constexpr,
             NEED_PC: tl.constexpr, NEED_CEN: tl.constexpr, NEED_TAN: tl.constexpr,
             NEED_SC: tl.constexpr, BLOCK_F: tl.constexpr, DT: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_F + tl.arange(0, BLOCK_F)
    mf = offs < F
    px = tl.load(pc_ptr + offs * 3 + 0, mask=mf, other=0.0)
    py = tl.load(pc_ptr + offs * 3 + 1, mask=mf, other=0.0)
    pz = tl.load(pc_ptr + offs * 3 + 2, mask=mf, other=0.0)
    gpx = tl.zeros((BLOCK_F,), dtype=DT)
    gpy = tl.zeros((BLOCK_F,), dtype=DT)
    gpz = tl.zeros((BLOCK_F,), dtype=DT)
    for k in range(0, K):
        idx = tl.load(cand_ptr + offs * K + k, mask=mf, other=0)
        ppx = px - tl.load(cen_ptr + idx * 3 + 0, mask=mf, other=0.0)
        ppy = py - tl.load(cen_ptr + idx * 3 + 1, mask=mf, other=0.0)
        ppz = pz - tl.load(cen_ptr + idx * 3 + 2, mask=mf, other=0.0)
        t1x = tl.load(t1_ptr + idx * 3 + 0, mask=mf, other=0.0)
        t1y = tl.load(t1_ptr + idx * 3 + 1, mask=mf, other=0.0)
        t1z = tl.load(t1_ptr + idx * 3 + 2, mask=mf, other=0.0)
        t2x = tl.load(t2_ptr + idx * 3 + 0, mask=mf, other=0.0)
        t2y = tl.load(t2_ptr + idx * 3 + 1, mask=mf, other=0.0)
        t2z = tl.load(t2_ptr + idx * 3 + 2, mask=mf, other=0.0)
        dt1 = ppx * t1x + ppy * t1y + ppz * t1z
        dt2 = ppx * t2x + ppy * t2y + ppz * t2z
        G = tl.load(go_ptr + offs * K + k, mask=mf, other=0.0)
        wk = tl.load(w_ptr + offs * K + k, mask=mf, other=0.0)
        gq = -G * wk                                                  # dw/dq = -w
        if ANISO:
            i1 = tl.load(is1_ptr + idx, mask=mf, other=0.0)
            i2 = tl.load(is2_ptr + idx, mask=mf, other=0.0)
            g_dt1 = gq * dt1 * i1 * i1                                # dq/ddt1 = dt1*is1^2
            g_dt2 = gq * dt2 * i2 * i2
            if NEED_SC:                                               # dq/dis_i = dt_i^2 * is_i
                tl.atomic_add(gis1_ptr + idx, gq * dt1 * dt1 * i1, mask=mf)
                tl.atomic_add(gis2_ptr + idx, gq * dt2 * dt2 * i2, mask=mf)
        else:
            g_dt1 = gq * 2.0 * dt1 / sig2
            g_dt2 = gq * 2.0 * dt2 / sig2
        gppx = g_dt1 * t1x + g_dt2 * t2x                              # d dt_i / d pp = t_i
        gppy = g_dt1 * t1y + g_dt2 * t2y
        gppz = g_dt1 * t1z + g_dt2 * t2z
        if NEED_PC:                                                   # pp = pc - cen[cand]
            gpx += gppx; gpy += gppy; gpz += gppz
        if NEED_CEN:
            tl.atomic_add(gcen_ptr + idx * 3 + 0, -gppx, mask=mf)
            tl.atomic_add(gcen_ptr + idx * 3 + 1, -gppy, mask=mf)
            tl.atomic_add(gcen_ptr + idx * 3 + 2, -gppz, mask=mf)
        if NEED_TAN:                                                  # d dt_i / d t_i = pp
            tl.atomic_add(gt1_ptr + idx * 3 + 0, g_dt1 * ppx, mask=mf)
            tl.atomic_add(gt1_ptr + idx * 3 + 1, g_dt1 * ppy, mask=mf)
            tl.atomic_add(gt1_ptr + idx * 3 + 2, g_dt1 * ppz, mask=mf)
            tl.atomic_add(gt2_ptr + idx * 3 + 0, g_dt2 * ppx, mask=mf)
            tl.atomic_add(gt2_ptr + idx * 3 + 1, g_dt2 * ppy, mask=mf)
            tl.atomic_add(gt2_ptr + idx * 3 + 2, g_dt2 * ppz, mask=mf)
    if NEED_PC:
        tl.store(gpc_ptr + offs * 3 + 0, gpx, mask=mf)
        tl.store(gpc_ptr + offs * 3 + 1, gpy, mask=mf)
        tl.store(gpc_ptr + offs * 3 + 2, gpz, mask=mf)


class _PouWeights(torch.autograd.Function):
    """autograd wiring for the PoU weight kernels.

    `sig2` rides on `ctx` as a plain python float (it is not a tensor and gets no gradient),
    and every gradient output that the caller does not need is skipped via a `NEED_*`
    constexpr with a DUMMY POINTER in its slot -- Triton still requires a valid pointer for
    the dead branch, so `cen` (always present) is reused.
    """

    @staticmethod
    def forward(ctx, pc, cand, cen, t1e, t2e, sig2, is1, is2):
        assert pc.dtype == cen.dtype == t1e.dtype == t2e.dtype and pc.dtype in _TL_DT, \
            (pc.dtype, cen.dtype, t1e.dtype, t2e.dtype)
        # int64 is asserted, not cast: the kernels compute byte offsets as idx*3 with the
        # loaded index dtype, so an int32 table silently overflows past 2^31 elements.
        assert cand.dtype == torch.int64
        aniso = is1 is not None
        pc = pc.contiguous(); cand = cand.contiguous(); cen = cen.contiguous()
        t1e = t1e.contiguous(); t2e = t2e.contiguous()
        is1 = is1.contiguous() if aniso else None
        is2 = is2.contiguous() if aniso else None
        F_, K = cand.shape
        w = torch.empty(F_, K, device=pc.device, dtype=pc.dtype)
        if F_ > 0:                                                     # a zero-size grid is an error
            _pou_fwd[(triton.cdiv(F_, _BF),)](
                pc, cand, cen, t1e, t2e,
                is1 if aniso else cen, is2 if aniso else cen,          # dummy ptrs: dead when ANISO=0
                w, F_, K, float(sig2) if sig2 is not None else 0.0,
                ANISO=aniso, BLOCK_F=_BF)
        ctx.save_for_backward(pc, cand, cen, t1e, t2e, is1, is2, w)
        ctx.sig2 = sig2
        return w

    @staticmethod
    def backward(ctx, go):
        pc, cand, cen, t1e, t2e, is1, is2, w = ctx.saved_tensors
        aniso = is1 is not None
        need = ctx.needs_input_grad                                    # (pc,cand,cen,t1e,t2e,sig2,is1,is2)
        need_pc, need_cen = need[0], need[2]
        need_tan = need[3] or need[4]
        need_sc = aniso and (need[6] or need[7])
        F_, K = cand.shape
        go = go.contiguous()
        # grad_pc is fully written (register-accumulated over k) so empty_like is correct and
        # cheaper; every atomic-scatter target MUST be zeroed first or it accumulates garbage.
        gpc = torch.empty_like(pc) if need_pc else None
        gcen = torch.zeros_like(cen) if need_cen else None
        gt1 = torch.zeros_like(t1e) if need_tan else None
        gt2 = torch.zeros_like(t2e) if need_tan else None
        gis1 = torch.zeros_like(is1) if need_sc else None
        gis2 = torch.zeros_like(is2) if need_sc else None
        if F_ > 0 and (need_pc or need_cen or need_tan or need_sc):
            _pou_bwd[(triton.cdiv(F_, _BF),)](
                go, w, pc, cand, cen, t1e, t2e,
                is1 if aniso else cen, is2 if aniso else cen,
                gpc if need_pc else pc,                                # dummy ptrs are dead code
                gcen if need_cen else cen,                             # when their NEED_* flag is 0
                gt1 if need_tan else cen, gt2 if need_tan else cen,
                gis1 if need_sc else cen, gis2 if need_sc else cen,
                F_, K, float(ctx.sig2) if ctx.sig2 is not None else 0.0,
                ANISO=aniso,
                NEED_PC=need_pc, NEED_CEN=need_cen, NEED_TAN=need_tan, NEED_SC=need_sc,
                BLOCK_F=_BF, DT=_TL_DT[pc.dtype])
        return gpc, None, gcen, gt1, gt2, None, gis1, gis2


def pou_weights(pc, cand, cen, t1e, t2e, sig2, is1=None, is2=None):
    """Fused Gaussian PoU weights [Ncov,K], UNNORMALIZED.

    See `kanshader.render.fused.reference_pou_weights` for the normative contract; the caller
    divides by `wsum = w.sum(1).clamp(min=WSUM_CLAMP)`.
    """
    return _PouWeights.apply(pc, cand, cen, t1e, t2e, sig2, is1, is2)
