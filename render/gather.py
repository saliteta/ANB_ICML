"""The PoU gather layer: live disk pose, candidate expansion, weights, normalized blend.

Thin explicit wrappers over the fused (or eager) primitives so the normalization convention --
the primitives return UNNORMALIZED sums and the caller divides by `wsum` -- exists in exactly
one place. Never compiled: `gather_pou` / `blend_pou` call the Triton autograd Functions, which
launch raw `@triton.jit` kernels with python-int constexprs and pass dummy pointers for
disabled gradient outputs; Dynamo would either graph-break or capture them with the wrong
mutation semantics.

Two conventions that must NOT be made consistent with each other (both are load-bearing):
  * diffuse  -- sigmoid BEFORE the blend:  diff = blend(w, cand, sigmoid(diffuse_logit)) / wsum
  * material -- sigmoid AFTER the blend:   m    = sigmoid(blend(w, cand, refl_logit) / wsum)
Blending logits then squashing is a different function from blending sigmoids, and the
difference is largest exactly at material boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from kanshader.constants import TRAIN_GEOM, WSUM_CLAMP

# Clamp of the trainable per-disk log-amplitude (inside autograd, like log_scale's). Kept here,
# not in constants.py, because constants.py is hashed into the checkpoint arch fingerprint.
LOG_AMP_MIN, LOG_AMP_MAX = -12.0, 6.0

if TYPE_CHECKING:  # geometry never imports render, but keeping this out of runtime keeps the
    from kanshader.geometry.field import DiskField  # render layer importable on its own.

# On-surface pose training (barycentric centre + in-plane rotation + anisotropic scale) is part
# of the method; the isotropic PoU branch survives only inside the kernel as the numerical
# anchor (at init s == sigma, so 0.5*(dt/s)^2 == dt^2/sig2 exactly).
assert TRAIN_GEOM, "the anisotropic PoU branch is frozen on; the iso branch is kernel-only"


@dataclass
class DiskPose:
    """The live per-disk pose for one frame.

    cen/t1e/t2e [N,3] float32, is1/is2 [N] float32 INVERSE tangent radii.
    """

    cen: torch.Tensor
    t1e: torch.Tensor
    t2e: torch.Tensor
    is1: torch.Tensor
    is2: torch.Tensor
    amp: torch.Tensor | None = None    # [N] kernel amplitude (simplified layouts only)
    dn: torch.Tensor | None = None     # [N,3] disk normal (normal-aware simplified layouts only)


def disk_pose(field: "DiskField", verts: torch.Tensor) -> DiskPose:
    """Rebuild every disk's centre and tangent frame from the trainable parameters.

    The centre is a barycentric point on the LIVE face, so a disk's image gradient projects
    back onto its 3 face vertices through the barycentric weights; because the sampled weights
    sum to 1, `softmax(bary_logit) == bary` at init and the disk starts exactly where it was
    sampled and can only slide within its own triangle.
    """
    b = torch.softmax(field.bary_logit, dim=1)                     # [N,3] stays on the surface
    vf = verts[field.disk_vidx]                                    # [N,3,3] the disk's 3 face verts
    cen = (b[..., None] * vf).sum(1)                               # [N,3]
    cth = torch.cos(field.theta)[:, None]
    sth = torch.sin(field.theta)[:, None]
    # Note the sign placement: swapping it mirrors every trained in-plane rotation.
    t1e = cth * field.tangent1 + sth * field.tangent2
    t2e = -sth * field.tangent1 + cth * field.tangent2
    # The clamp is INSIDE autograd on purpose: its hard zero gradient at [0.25, 4]*sigma is
    # part of the trained dynamics.
    s = field.log_scale.clamp(field.s_lo, field.s_hi).exp()        # [N,2] tangent radii
    # Per-disk kernel amplitude a*exp(-q): trainable (adaptive weight) or a fixed buffer
    # (simplified layouts). In the normalized PoU only RELATIVE amplitudes matter.
    la = getattr(field, "log_amp", None)
    amp = (la.clamp(LOG_AMP_MIN, LOG_AMP_MAX).exp() if la is not None
           else getattr(field, "amp", None))
    return DiskPose(cen=cen, t1e=t1e, t2e=t2e, is1=1.0 / s[:, 0], is2=1.0 / s[:, 1],
                    amp=amp, dn=getattr(field, "dnorm", None))


def gather_candidates(field: "DiskField", fid: torch.Tensor) -> torch.Tensor:
    """Per-face candidate table -> per-fragment: [Ncov, kmax] int64.

    Every slot is a valid disk id (the kNN always returns kmax ids -- there is no padding
    sentinel and no masking anywhere downstream).
    """
    return field.face_cand[fid]


def gather_pou(
    ops: Any,
    pc: torch.Tensor,
    cand: torch.Tensor,
    pose: DiskPose,
    sig2: float,
    n: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unnormalized Gaussian PoU weights and their clamped denominator.

    Returns `(w [Ncov,K], wsum [Ncov,1])`. The 1e-8 floor is the only guard against an
    all-zero PoU (a fragment with no nearby disk) and the exact value affects
    silhouette-adjacent pixels.
    """
    w = ops.pou_weights(pc, cand, pose.cen, pose.t1e, pose.t2e, sig2, pose.is1, pose.is2)
    if pose.amp is not None:                       # a * exp(-q): mass-conserving merged disks
        w = w * pose.amp[cand]
    if pose.dn is not None and n is not None:      # normal-aware: no leaking through thin walls
        w = w * (n[:, None, :] * pose.dn[cand]).sum(-1).clamp_min(1e-4)
    wsum = w.sum(1, keepdim=True).clamp(min=WSUM_CLAMP)
    return w, wsum


def blend_pou(
    ops: Any,
    w: torch.Tensor,
    wsum: torch.Tensor,
    cand: torch.Tensor,
    feat: torch.Tensor,
) -> torch.Tensor:
    """Normalized PoU average of a per-disk feature: [Ncov, C]."""
    return ops.blend(w, cand, feat) / wsum


AA_MIN_COS = 0.2      # footprint elongation cap at grazing angles (1/0.2 = 5x)


def gather_pou_aa(
    pc: torch.Tensor,
    cand: torch.Tensor,
    pose: DiskPose,
    foot: torch.Tensor,
    n: torch.Tensor,
    view: torch.Tensor,
    aa_sigma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Footprint-prefiltered PoU weights (eager, differentiable): the mipmapping analogue.

    Each candidate disk's tangent covariance diag(s1^2, s2^2) is convolved with the pixel
    footprint F on the surface, S = diag(s^2) + F, and the weight keeps the disk's mass:
        w = s1 s2 / sqrt(det S) * exp(-0.5 d^T S^-1 d)
    F = f^2 (I + (1/c^2 - 1) u u^T): f = aa_sigma * foot (isotropic part), stretched by 1/c,
    c = |n.v|, along u = the view direction projected into the disk plane. foot -> 0 recovers
    the original weights exactly.
    """
    pp = pc[:, None, :] - pose.cen[cand]                               # [Ncov,K,3]
    t1 = pose.t1e[cand]; t2 = pose.t2e[cand]
    dt1 = (pp * t1).sum(-1); dt2 = (pp * t2).sum(-1)
    s1 = 1.0 / pose.is1[cand]; s2 = 1.0 / pose.is2[cand]
    f2 = (aa_sigma * foot)[:, None] ** 2                               # [Ncov,1]
    c = (n * view).sum(-1).abs().clamp(AA_MIN_COS, 1.0)[:, None]       # [Ncov,1]
    v1 = (view[:, None, :] * t1).sum(-1); v2 = (view[:, None, :] * t2).sum(-1)
    r = torch.sqrt(v1 * v1 + v2 * v2).clamp_min(1e-6)
    u1 = v1 / r; u2 = v2 / r
    e = 1.0 / (c * c) - 1.0
    S11 = s1 * s1 + f2 * (1 + e * u1 * u1)
    S22 = s2 * s2 + f2 * (1 + e * u2 * u2)
    S12 = f2 * e * u1 * u2
    det = (S11 * S22 - S12 * S12).clamp_min(1e-30)
    q = 0.5 * (S22 * dt1 * dt1 - 2 * S12 * dt1 * dt2 + S11 * dt2 * dt2) / det
    w = (s1 * s2) / torch.sqrt(det) * torch.exp(-q)
    if pose.amp is not None:
        w = w * pose.amp[cand]
    if pose.dn is not None:
        w = w * (n[:, None, :] * pose.dn[cand]).sum(-1).clamp_min(1e-4)
    wsum = w.sum(1, keepdim=True).clamp(min=WSUM_CLAMP)
    return w, wsum


def composite_ordered(w: torch.Tensor, cand: torch.Tensor, feat: torch.Tensor, mode: str,
                      pose: DiskPose | None = None, pc: torch.Tensor | None = None,
                      view: torch.Tensor | None = None) -> torch.Tensor:
    """Front-to-back alpha composite of the fragment's candidate disks (draw-order ablation).

    alpha_k = min(w_k, 0.999) (opacity 1, as a 3DGS/2DGS rasterizer caps it). Order:
      fixed  one view-independent pseudo-random rank per disk id (Knuth multiplicative hash)
      depth  disk-centre depth along the fragment's view ray, nearest first (changes with view)
    The result is divided by the accumulated alpha (the mesh is opaque, so leftover
    transmittance must not reveal the background). [Ncov,K] -> [Ncov,C].
    """
    if mode == "fixed":
        key = (cand * 2654435761) % 4294967296
    else:
        key = ((pose.cen[cand] - pc[:, None, :]) * (-view[:, None, :])).sum(-1)
    idx = key.argsort(dim=1)
    a = w.gather(1, idx).clamp(0.0, 0.999)
    c = feat[cand.gather(1, idx)]                                   # [Ncov,K,C]
    T = torch.cumprod(torch.cat([torch.ones_like(a[:, :1]), 1 - a[:, :-1]], 1), 1)
    wt = T * a                                                      # [Ncov,K]
    return (wt[..., None] * c).sum(1) / wt.sum(1, keepdim=True).clamp_min(1e-8)
