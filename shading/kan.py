"""FastKAN (RBF) layer and the two block builders.

`KANLayer` is the single highest-fidelity-risk port in the repo. Three independent ways to
get it silently wrong, all documented inline below:

  1. the RBF exponent has NO 1/2 factor -- phi = exp(-((x-g)/h)**2);
  2. `h` is a grid SPACING (a width), not a variance, and is DERIVED from (gmax-gmin)/(grids-1);
  3. `phi.flatten(-2)` makes the GRID index fastest-varying, which is the column order the
     trained Linear weights assume.

None of the three crash if you get them wrong -- they just change the meaning of every trained
weight. Ported from mesh_texture_sg/neural_shader.py:77-104.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from kanshader.constants import KAN_GMAX, KAN_GMIN, KAN_GRIDS, KAN_LN_EPS


class KANLayer(nn.Module):
    """LayerNorm -> Gaussian-RBF expansion on a fixed grid -> Linear.

    Each input feature is expanded into `grids` Gaussian bumps and linearly recombined, giving a
    learnable per-edge activation (the KAN idea) at the cost of one dense GEMM. The LayerNorm is
    functional, not cosmetic: it is what maps the inputs into the fixed [gmin, gmax] grid range.
    Submodule/buffer names ('ln', 'grid', 'lin') are fixed for checkpoint compatibility.
    """

    def __init__(self, din: int, dout: int, grids: int = KAN_GRIDS,
                 gmin: float = KAN_GMIN, gmax: float = KAN_GMAX) -> None:
        super().__init__()
        # eps/affine are nn.LayerNorm's defaults (weight 1, bias 0); passed explicitly so the
        # frozen value is visible rather than implied.
        self.ln = nn.LayerNorm(din, eps=KAN_LN_EPS)
        self.register_buffer("grid", torch.linspace(gmin, gmax, grids))
        # DERIVED, never typed by hand: the RBF *width* (grid spacing), not a variance.
        self.h = (gmax - gmin) / (grids - 1)
        # fan_in = din * grids, which is what sets nn.Linear's default kaiming_uniform scale.
        self.lin = nn.Linear(din * grids, dout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln(x)
        # NO 1/2 in the exponent. flatten(-2) lays the basis out as
        # [feat0_g0..feat0_g{G-1}, feat1_g0, ...] -- grid fastest-varying.
        phi = torch.exp(-((x.unsqueeze(-1) - self.grid) / self.h) ** 2)   # [..., din, grids]
        return self.lin(phi.flatten(-2))


def kan_block(din: int, width: int, nl: int) -> nn.Sequential:
    """Stack of `nl` KANLayers: din->width, then width->width.

    No activation, normalization or residual between layers -- each KANLayer already carries its
    own LayerNorm and its own learnable activation.
    """
    layers: list[nn.Module] = []
    d = din
    for _ in range(nl):
        layers.append(KANLayer(d, width))
        d = width
    return nn.Sequential(*layers)


def mlp_block(din: int, width: int, nl: int) -> nn.Sequential:
    """Linear+ReLU stack. Used ONLY for the env-fusion MLP.

    The reported KAN result replaced the staged s1/s2/s3 blocks only; env_mlp stays a plain
    ReLU MLP and keeps its TRAILING ReLU (so the feature entering head_rgb is non-negative).
    """
    layers: list[nn.Module] = []
    d = din
    for _ in range(nl):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    return nn.Sequential(*layers)
