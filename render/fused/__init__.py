"""The two PoU primitives, in both an eager and a Triton implementation.

    pou_weights(pc, cand, cen, t1e, t2e, sig2, is1, is2) -> w   [Ncov,K]
    blend(w, cand, feat)                                 -> out [Ncov,C]

Both return the UNNORMALIZED weighted sum -- the caller divides by
`wsum = w.sum(1, keepdim=True).clamp(min=WSUM_CLAMP)`. Keeping the normalization outside the
kernel is reference numerics: folding the division in changes the rounding and the behaviour
of the 1e-8 floor at silhouette fragments.

The eager functions in this module are simultaneously (a) the normative contract, (b) the
gradcheck oracle, and (c) the bit-exact fallback. They are importable WITHOUT triton, which is
why triton is only pulled in by `ops(True)`.

WHICH PATH RAN THE REPORTED NUMBERS: the Triton one. The source hard-coded `fused_ops(True)`
and its `cfg.train.fused` key was inert, so `FUSED_DEFAULT` is frozen True here and the eager
path is selected by the environment variable `KANSHADER_EAGER_POU=1` rather than by a config
key -- it is a reproducibility switch, not a tunable.

NON-DETERMINISM: the fused backward accumulates grad_feat / grad_cen / grad_t1e / grad_t2e /
grad_is1 / grad_is2 with `tl.atomic_add`, so identical seeds do NOT produce identical
checkpoints (measured ~0.01 dB drift over 600 chair steps). grad_pc and grad_w are
register-accumulated / densely written and ARE deterministic.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import torch

from kanshader.constants import EAGER_POU_ENV_VAR, FUSED_DEFAULT

_triton_ns: SimpleNamespace | None = None
_eager_ns: SimpleNamespace | None = None


def reference_pou_weights(pc, cand, cen, t1e, t2e, sig2, is1=None, is2=None):
    """Gaussian partition-of-unity weights of the K candidate disks per fragment.

    pc   [Ncov,3]  fragment positions        cand [Ncov,K] int64 candidate disk ids (all valid)
    cen  [N,3]     disk centres              t1e/t2e [N,3] rotated tangent-plane axes
    sig2 float     iso 2*sigma^2 (used iff is1 is None)
    is1/is2 [N]    anisotropic INVERSE scales (the trained path) or None
    -> w [Ncov,K]  unnormalized, no truncation and no distance cutoff: every one of the kmax
                   candidates contributes.
    """
    pp = pc[:, None, :] - cen[cand]                                  # [Ncov,K,3]
    dt1 = (pp * t1e[cand]).sum(-1); dt2 = (pp * t2e[cand]).sum(-1)   # tangent-plane coords
    if is1 is None:
        q = (dt1 * dt1 + dt2 * dt2) / sig2                           # iso: the numerical anchor
    else:
        a1 = dt1 * is1[cand]; a2 = dt2 * is2[cand]
        q = 0.5 * (a1 * a1 + a2 * a2)
    return torch.exp(-q)


def reference_blend(w, cand, feat):
    """Generic PoU gather-blend: `out[f] = sum_k w[f,k] * feat[cand[f,k]]`.

    w [Ncov,K], cand [Ncov,K] int64, feat [N,C]  ->  [Ncov,C]  (unnormalized).
    """
    return (w[..., None] * feat[cand]).sum(1)


def ops(fused: bool) -> SimpleNamespace:
    """Namespace with `.pou_weights` / `.blend`; triton is imported only on the fused path."""
    global _triton_ns, _eager_ns
    if not fused:
        if _eager_ns is None:
            _eager_ns = SimpleNamespace(pou_weights=reference_pou_weights, blend=reference_blend)
        return _eager_ns
    if _triton_ns is None:
        from kanshader.render.fused.blend import blend
        from kanshader.render.fused.weights import pou_weights
        _triton_ns = SimpleNamespace(pou_weights=pou_weights, blend=blend)
    return _triton_ns


def default_ops() -> SimpleNamespace:
    """The path the process should use: Triton unless KANSHADER_EAGER_POU is set non-empty."""
    if os.environ.get(EAGER_POU_ENV_VAR):
        return ops(False)
    return ops(FUSED_DEFAULT)
