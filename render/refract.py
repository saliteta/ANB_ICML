"""Hybrid glass: the ANB model shades the REFLECTION, refraction is traced "the traditional way".

For every front-surface fragment on a glass face (material opacity < 1):

  reflection   R  = the model's colour at the glass point (glass disks start with a near-black
                    diffuse, so this is the view-dependent reflection the model learns)
  transmission    refract the view ray (Snell, alpha.ior), trace it with the BVH, refract again at
                  every further glass surface (TIR -> mirror bounce), up to alpha.max_bounces;
                  T = prod (1 - Fresnel_k)  (Schlick, F0 = ((ior-1)/(ior+1))^2)
                  - first OPAQUE hit: shaded by the model with view = -(refracted ray), i.e. the
                    surface is seen along the bent ray (gradients flow into those disks)
                  - ray escapes the object: the learnable background map `bg_env` (what is seen
                    through the glass, lat-long in world directions, z up)
  colour       lin2srgb( srgb2lin(R) + T * srgb2lin(C_t) )

Opaque fragments are returned unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as Fn


@dataclass
class HitFrag:
    """Duck-typed Fragments for ray-traced hit points (no coverage / no capture)."""
    fid: torch.Tensor
    pc: torch.Tensor
    n: torch.Tensor
    view: torch.Tensor
    cov: torch.Tensor | None = None
    diff: torch.Tensor | None = None
    refl: torch.Tensor | None = None
    alpha: torch.Tensor | None = None


def _s2l(c):
    c = c.clamp(0, 1)
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _l2s(c):
    c = c.clamp(min=0)
    return torch.where(c <= 0.0031308, 12.92 * c, 1.055 * c.clamp(min=1e-8) ** (1 / 2.4) - 0.055)


def bg_lookup(bg_logit: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """bg_logit [1,3,H,W] (display-space logits), d [N,3] world dirs (z up) -> [N,3] display."""
    u = torch.atan2(d[:, 1], d[:, 0]) / math.pi
    v = -d[:, 2].clamp(-1, 1)                                     # +z (up) -> top row
    g = torch.stack([u, v], -1).view(1, -1, 1, 2)
    s = Fn.grid_sample(bg_logit, g, mode="bilinear", padding_mode="border", align_corners=True)
    return torch.sigmoid(s[0, :, :, 0].T)


def _interp_normal(field, face, bary):
    vn = field.vn_t[0]
    tri = field.tri[face].long()
    n = (bary[:, :, None] * vn[tri]).sum(1)
    return Fn.normalize(n, dim=-1)


def _refract(d, n, eta):
    """d incident (unit, towards surface), n facing against d; returns (t, tir)."""
    cosi = -(d * n).sum(-1, keepdim=True)
    k = 1 - eta * eta * (1 - cosi * cosi)
    tir = k[:, 0] < 0
    t = eta * d + (eta * cosi - torch.sqrt(k.clamp(min=0))) * n
    return Fn.normalize(t, dim=-1), tir


def shade_with_refraction(field, shade_fn, frag, colors: torch.Tensor, bg_logit: torch.Tensor,
                          ior: float = 1.5, max_bounces: int = 4, eps: float = 1e-5) -> torch.Tensor:
    """colors [N,3] = the model's colour of `frag` (front surface). Returns [N,3] with glass
    fragments replaced by reflection + traced transmission."""
    op = field.face_opacity[frag.fid]
    glass = op < 0.999
    if not bool(glass.any()):
        return colors
    gi = torch.nonzero(glass)[:, 0]
    f0 = ((ior - 1) / (ior + 1)) ** 2
    pos = frag.pc[gi].detach()
    nrm = frag.n[gi].detach()
    d = -frag.view[gi].detach()
    T = torch.ones(len(gi), 1, device=pos.device)
    done = torch.zeros(len(gi), dtype=torch.bool, device=pos.device)
    hit_face = torch.full((len(gi),), -1, dtype=torch.long, device=pos.device)
    hit_pos = torch.zeros_like(pos)
    hit_n = torch.zeros_like(pos)
    hit_dir = d.clone()
    for _ in range(int(max_bounces)):
        act = ~done
        if not bool(act.any()):
            break
        a = torch.nonzero(act)[:, 0]
        da, na = d[a], nrm[a]
        entering = (da * na).sum(-1) < 0
        nf = torch.where(entering[:, None], na, -na)              # normal facing the ray
        eta = torch.where(entering, torch.full_like(T[a, 0], 1.0 / ior),
                          torch.full_like(T[a, 0], ior))[:, None]
        cosi = (-(da * nf).sum(-1, keepdim=True)).clamp(0, 1)
        Fr = f0 + (1 - f0) * (1 - cosi) ** 5
        dt, tir = _refract(da, nf, eta)
        dr_ = Fn.normalize(da - 2 * (da * nf).sum(-1, keepdim=True) * nf, dim=-1)
        dn = torch.where(tir[:, None], dr_, dt)
        T[a] = T[a] * torch.where(tir[:, None], torch.ones_like(Fr), 1 - Fr)
        o = pos[a] + dn * eps
        t, face, bary = field.tracer.cast(o, dn)
        miss = face < 0
        d[a] = dn
        # escaped: background
        if bool(miss.any()):
            done[a[miss]] = True
        hit = ~miss
        if bool(hit.any()):
            ah = a[hit]
            fh = face[hit]
            ph = o[hit] + t[hit][:, None] * dn[hit]
            nh = _interp_normal(field, fh, bary[hit])
            is_glass = field.face_opacity[fh] < 0.999
            # opaque hit: record and finish
            og = ~is_glass
            if bool(og.any()):
                ao = ah[og]
                hit_face[ao], hit_pos[ao], hit_n[ao], hit_dir[ao] = fh[og], ph[og], nh[og], dn[hit][og]
                done[ao] = True
            # glass hit: continue from there
            if bool(is_glass.any()):
                ag = ah[is_glass]
                pos[ag], nrm[ag] = ph[is_glass], nh[is_glass]
    # transmitted colour
    Ct = bg_lookup(bg_logit, d)                                   # escaped / unfinished rays
    hk = hit_face >= 0
    if bool(hk.any()):
        hf = HitFrag(fid=hit_face[hk], pc=hit_pos[hk], n=hit_n[hk], view=-hit_dir[hk])
        ch = shade_fn(hf, layer=1)[:, :3]
        Ct = Ct.clone()
        Ct[hk] = ch
    R = colors[gi]
    out = colors.clone()
    out[gi] = _l2s(_s2l(R) + T * _s2l(Ct)).clamp(0, 1)
    return out
