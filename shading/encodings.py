"""Positional / directional encodings feeding the staged shader.

Three frozen tables and three functions, ported digit-for-digit from the source
(`mesh_texture_sg/macro.py:16-22,34-38` and `mesh_texture_sg/neural_shader.py:57-74`).
Every channel order here is baked into the trained first-layer weights, so nothing in
this module may be "tidied": not the identity-first Fourier layout, not the sin-before-cos
pairing, and not the deg-4 SH polynomials (which deliberately differ from textbook real SH).
"""
from __future__ import annotations

import math

import torch

from kanshader.constants import SH_MAX_DEG

# Real-SH normalization constants per degree (0..4), verbatim from macro.py:16-22.
# Signs are load-bearing: the hardcoded deg<=4 path only equals the recurrence form up to sign,
# and the trained weights absorbed THIS sign convention.
SH_COEF: list[list[float]] = [
    [0.28209479177387814],
    [-0.4886025119029199, 0.4886025119029199, -0.4886025119029199],
    [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792,
     0.5462742152960396],
    [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
     -0.4570457994644658, 1.445305721320277, -0.5900435899266435],
    [2.5033429417967046, -1.7701307697799304, 0.9461746957575601, -0.6690465435572892,
     0.10578554691520431, -0.6690465435572892, 0.47308734787878004, -1.7701307697799304,
     0.6258357354491761],
]


def fourier_encode(p: torch.Tensor, L: int) -> torch.Tensor:
    """[...,3] normalized position -> [...,3+6L] Fourier features.

    Channel order is [p, sin(pi p), cos(pi p), sin(2pi p), cos(2pi p), ...]: identity FIRST,
    sin before cos, frequency-major. The ladder is (2**k)*pi (NOT 2**k and NOT 2**k*2pi).
    """
    e = [p]
    for k in range(L):
        f = (2.0 ** k) * math.pi
        e += [torch.sin(f * p), torch.cos(f * p)]
    return torch.cat(e, -1)


def sh_basis(d: torch.Tensor, deg: int) -> torch.Tensor:
    """[...,3] unit direction -> [...,(deg+1)^2] real spherical harmonics.

    Only the hardcoded deg<=4 path exists: both live degrees (SH_DEG, IDE_DEG) are 4, so the
    assoc-Legendre recurrence in the source was unreachable and is deleted. The deg-4 block's
    (7*zz-1) / (7*zz-3) terms are NOT the textbook constants -- "correcting" them invalidates
    every trained weight.
    """
    if deg > SH_MAX_DEG:
        raise ValueError(f"sh_basis: deg={deg} > SH_MAX_DEG={SH_MAX_DEG} (recurrence path removed)")
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    xx, yy, zz = x * x, y * y, z * z
    o = [torch.full_like(x, SH_COEF[0][0])]
    if deg >= 1:
        c = SH_COEF[1]
        o += [c[0] * y, c[1] * z, c[2] * x]
    if deg >= 2:
        c = SH_COEF[2]
        o += [c[0] * x * y, c[1] * y * z, c[2] * (2 * zz - xx - yy), c[3] * x * z, c[4] * (xx - yy)]
    if deg >= 3:
        c = SH_COEF[3]
        o += [c[0] * y * (3 * xx - yy), c[1] * x * y * z, c[2] * y * (4 * zz - xx - yy),
              c[3] * z * (2 * zz - 3 * xx - 3 * yy), c[4] * x * (4 * zz - xx - yy),
              c[5] * z * (xx - yy), c[6] * x * (xx - 3 * yy)]
    if deg >= 4:
        c = SH_COEF[4]
        o += [c[0] * x * y * (xx - yy), c[1] * y * z * (3 * xx - yy), c[2] * x * y * (7 * zz - 1),
              c[3] * y * z * (7 * zz - 3), c[4] * (35 * zz * zz - 30 * zz + 3),
              c[5] * x * z * (7 * zz - 3), c[6] * (xx - yy) * (7 * zz - 1),
              c[7] * x * z * (xx - 3 * yy), c[8] * (xx * (xx - 3 * yy) - yy * (3 * xx - yy))]
    return torch.stack(o, -1)


def sh_deg_vec(deg: int) -> torch.Tensor:
    """float32 [(deg+1)^2] holding l for every SH coefficient -> [0, 1,1,1, 2x5, 3x7, 4x9].

    Registered as the `ide_l` buffer so .to(dev) relocates it; it drives the per-degree vMF
    attenuation exp(-l(l+1)/2 * rough) of the integrated directional encoding.
    """
    return torch.tensor(sum([[l] * (2 * l + 1) for l in range(deg + 1)], []), dtype=torch.float32)
