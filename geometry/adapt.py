"""Adaptive disk density for the on-surface PoU field (3DGS-style prune + densify).

Three mechanisms, all driven by `cfg.adapt`:

  weight   -- every disk carries a trainable log-amplitude, its kernel becomes a*exp(-q). In the
              normalized PoU a GLOBAL scale cancels, so only relative weights matter: a disk with
              a larger a pulls the blend towards its own feature without growing its footprint.
              Each round re-centres log_amp on its median (exactly render-invariant), which
              makes the prune threshold an absolute "x times weaker than a typical disk".
  prune    -- disks whose (median-normalized) weight fell below `prune_weight` are removed.
  densify  -- the top `split_frac` disks by score are split in two, along their major axis,
              covariance-matched: children at c +- 0.8 s_major with major radius 0.6 s_major
              (0.8^2 + 0.6^2 = 1, so the pair has the parent's second moment) and the minor
              radius kept. Mass is conserved through the amplitude: each child gets a/1.2.
              Children stay on the parent's host face (their barycentrics are clipped into the
              triangle) and inherit every other parameter and the parent's Adam moments.

Scores (accumulated between rounds over every backward pass, i.e. per rendered view):
  grad  -- mean over views where the disk received gradient of |dL/d bary_logit|: the 3DGS
           position-gradient criterion; large when views pull the centre in different
           directions, i.e. one disk cannot represent the local signal.
  color -- the same on diffuse_logit.
  error -- the env allocator's train-set PoU-attributed L1 (one full pass over the train set).

After every change the per-face kNN candidate table is rebuilt over the new centres, so dense
regions get tighter candidate sets and pruned regions borrow from farther disks.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from kanshader.constants import BARY_CLIP

_PARAM_KEYS = ("diffuse_logit", "refl_logit", "bary_logit", "theta", "log_scale", "log_amp")
SPLIT_OFFSET = 0.8            # child centre offset, in parent major radii
SPLIT_SHRINK = 0.6            # child major radius, in parent major radii
LOG_SPLIT_MASS = math.log(2 * SPLIT_SHRINK)   # parent mass = 2 children * 0.6 -> a_child = a/1.2


class DensityController:
    def __init__(self, field, opt: torch.optim.Optimizer, acfg, steps: int, probe=None,
                 env=None) -> None:
        self.f, self.opt, self.cfg = field, opt, acfg
        self.probe, self.env = probe, env
        self.stop = int(acfg.stop_frac * steps)
        self.enabled = bool(acfg.weight or acfg.prune or acfg.densify)
        self._hooks: list = []
        self._reset_stats()
        self._attach_hooks()

    # ---------------------------------------------------------------- statistics
    def _reset_stats(self) -> None:
        N, dev = self.f.N, self.f.device
        self.acc = torch.zeros(N, device=dev)
        self.cnt = torch.zeros(N, device=dev)

    def _attach_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []
        if not self.cfg.densify or self.cfg.score == "error":
            return
        p = self.f.bary_logit if self.cfg.score == "grad" else self.f.diffuse_logit

        def _hook(g: torch.Tensor) -> None:
            n = g.detach().norm(dim=-1)
            self.acc += n
            self.cnt += (n > 0).float()

        self._hooks.append(p.register_hook(_hook))

    def scores(self) -> torch.Tensor:
        if self.cfg.score == "error":
            err, seen = self.probe.disk_error_attrib()
            return torch.where(seen, err, torch.zeros_like(err))
        return self.acc / self.cnt.clamp(min=1)

    # ---------------------------------------------------------------- schedule
    def due(self, n_views: int) -> bool:
        c = self.cfg
        return (self.enabled and (c.prune or c.densify) and n_views >= c.start
                and n_views <= self.stop and n_views % c.every == 0)

    # ---------------------------------------------------------------- one round
    @torch.no_grad()
    def step(self, n_views: int) -> None:
        f, c = self.f, self.cfg
        N0 = f.N
        dev = f.device
        msg = [f"[adapt @{n_views}] N {N0:,}"]

        # ---- re-centre the weights (render-invariant) ----
        if f.log_amp is not None:
            f.log_amp.sub_(f.log_amp.median())
            q = torch.quantile(f.log_amp[torch.randperm(N0, device=dev)[:200_000]].exp(),
                               torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99], device=dev))
            msg.append("w q01/10/50/90/99 " + "/".join(f"{v:.3g}" for v in q.tolist()))

        keep = torch.ones(N0, dtype=torch.bool, device=dev)
        # ---- prune ----
        n_pr = 0
        cap = min(int(c.max_prune_frac * N0), N0 - f.kmax)
        if c.prune and c.prune_mode in ("weight", "both") and f.log_amp is not None:
            weak = f.log_amp < math.log(c.prune_weight)
            if int(weak.sum()) > cap:                      # drop only the weakest `cap`
                thr = torch.kthvalue(f.log_amp, max(cap, 1)).values
                weak = f.log_amp <= thr
            keep &= ~weak
            msg.append(f"weak {int(weak.sum()):,}")
        if c.prune and c.prune_mode in ("redundancy", "both"):
            room = cap - int((~keep).sum())
            if room > 0:
                red, r = redundant(f, c.redund_tol, c.redund_k, keep)
                if int(red.sum()) > room:                  # most predictable first
                    rr = torch.where(red, r, torch.full_like(r, float("inf")))
                    red = torch.zeros_like(red)
                    red[torch.topk(rr, room, largest=False).indices] = True
                keep &= ~red
                msg.append(f"redundant {int(red.sum()):,} (resid q10/50 "
                           f"{float(r.quantile(0.1)):.3g}/{float(r.quantile(0.5)):.3g})"
                           if N0 <= 16_000_000 else f"redundant {int(red.sum()):,}")
        n_pr = int((~keep).sum())
        # ---- densify (choose parents among the survivors) ----
        parents = torch.empty(0, dtype=torch.long, device=dev)
        if c.densify:
            n_sp = int(c.split_frac * N0)
            if c.max_disks > 0:
                n_sp = max(0, min(n_sp, c.max_disks - int(keep.sum())))
            sc = self.scores()
            s = f.log_scale.clamp(f.s_lo, f.s_hi)
            # a child below the radius floor would be clamped: not splittable
            ok = keep & (sc > 0) & (s.max(1).values + math.log(SPLIT_SHRINK) > f.s_lo)
            sc = torch.where(ok, sc, torch.full_like(sc, -1.0))
            n_sp = min(n_sp, int(ok.sum()))
            if n_sp > 0:
                parents = torch.topk(sc, n_sp).indices
                msg.append(f"score thr {float(sc[parents].min()):.3g}")
        if n_pr == 0 and len(parents) == 0:
            print(" | ".join(msg + ["no change"]), flush=True)
            self._reset_stats()
            return

        is_par = torch.zeros(N0, dtype=torch.bool, device=dev)
        is_par[parents] = True
        stay = torch.nonzero(keep & ~is_par).squeeze(1)
        src = torch.cat([stay, parents, parents])          # row -> source disk
        n_stay, P = len(stay), len(parents)

        params = {k: getattr(f, k)[src].clone() for k in _PARAM_KEYS
                  if getattr(f, k, None) is not None}
        d2f = f.disk2face[src.cpu().numpy()]
        bary = torch.softmax(f.bary_logit[src], 1).double()   # live centres -> kNN

        if P:
            self._split(params, bary, parents, n_stay, P)
        old, states = self._take_states(params, src)
        f.rebuild(d2f, bary.cpu().numpy(), params)
        self._install(old, states)
        if self.env is not None:
            self.env.face_of_disk = f.face_of_disk
        if self.probe is not None:
            self.probe.N = f.N
        self._reset_stats()
        self._attach_hooks()
        msg.append(f"pruned {n_pr:,} split {P:,} -> {f.N:,}")
        print(" | ".join(msg), flush=True)

    def _split(self, params: dict, bary: torch.Tensor, parents: torch.Tensor,
               n_stay: int, P: int) -> None:
        f = self.f
        verts = f.v0, f.v1, f.v2
        fi = torch.as_tensor(f.disk2face, device=f.device)[parents]
        V = [torch.as_tensor(v, device=f.device, dtype=torch.float64)[fi] for v in verts]
        b = torch.softmax(f.bary_logit[parents], 1).double()
        cen = b[:, 0:1] * V[0] + b[:, 1:2] * V[1] + b[:, 2:3] * V[2]
        th = f.theta[parents].double()[:, None]
        t1 = f.tangent1[parents].double(); t2 = f.tangent2[parents].double()
        t1e = torch.cos(th) * t1 + torch.sin(th) * t2
        t2e = -torch.sin(th) * t1 + torch.cos(th) * t2
        ls = f.log_scale[parents].clamp(f.s_lo, f.s_hi)
        major = (ls[:, 0] >= ls[:, 1])
        axis = torch.where(major[:, None], t1e, t2e)
        smaj = ls.max(1).values.double().exp()[:, None]
        new_ls = ls.clone()
        new_ls[major, 0] += math.log(SPLIT_SHRINK)
        new_ls[~major, 1] += math.log(SPLIT_SHRINK)
        for j, sign in ((0, 1.0), (1, -1.0)):
            rows = slice(n_stay + j * P, n_stay + (j + 1) * P)
            p = cen + sign * SPLIT_OFFSET * smaj * axis
            bc = _barycentric(p, *V).clamp(min=BARY_CLIP)
            bc = bc / bc.sum(1, keepdim=True)
            bary[rows] = bc
            params["bary_logit"][rows] = torch.log(bc).float()
            params["log_scale"][rows] = new_ls
            if "log_amp" in params:
                params["log_amp"][rows] -= LOG_SPLIT_MASS

    def _take_states(self, params: dict, src: torch.Tensor) -> tuple[dict, dict]:
        """Pop every per-disk Adam state, re-indexed by `src`: children inherit the parent's
        moments, the scalar step counter is kept."""
        f, opt = self.f, self.opt
        old = {k: getattr(f, k) for k in params}
        states = {}
        for k, p in old.items():
            st = opt.state.pop(p, None)
            if st:
                states[k] = {n: (v[src].clone() if torch.is_tensor(v) and v.dim() > 0
                                 and v.shape[0] == p.shape[0] else v)
                             for n, v in st.items()}
        return old, states

    def _install(self, old: dict, states: dict) -> None:
        """Point the param groups at the Parameters `rebuild` created and attach the states."""
        f, opt = self.f, self.opt
        for k, p_old in old.items():
            p_new = getattr(f, k)
            hit = 0
            for g in opt.param_groups:
                for i, q in enumerate(g["params"]):
                    if q is p_old:
                        g["params"][i] = p_new
                        hit += 1
            assert hit == 1, f"param {k} found {hit}x in the optimizer"
            if k in states:
                opt.state[p_new] = states[k]


@torch.no_grad()
def redundant(f, tol: float, k: int, alive: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Leave-one-out information test: does disk i add anything its neighbours do not?

    For every disk, the PoU blend of its k nearest OTHER disks (their own anisotropic kernels and
    weights) is evaluated at its centre and compared with its own diffuse colour (after the
    sigmoid) and material gate. The residual r_i = max(|diffuse - blend|_inf, |gate - blend|) is
    the information disk i carries beyond its neighbourhood (low r = low local entropy).

    A disk is flagged when r_i < tol AND it is a local minimum of r among the flagged disks in its
    neighbourhood, so two mutually-redundant neighbours are never removed in the same round (the
    survivor would otherwise lose the evidence that made the other one redundant). Returns
    (flag [N] bool, r [N]).
    """
    from scipy.spatial import cKDTree

    from kanshader.render.gather import disk_pose
    verts = torch.as_tensor(f.mesh.verts, dtype=torch.float32, device=f.device)
    pose = disk_pose(f, verts)
    cen = pose.cen
    nb = cKDTree(cen.cpu().numpy()).query(cen.cpu().numpy(), k=k + 1, workers=-1)[1][:, 1:]
    nb = torch.as_tensor(nb, device=f.device)                          # [N,k], self excluded
    pp = cen[:, None, :] - cen[nb]
    a1 = (pp * pose.t1e[nb]).sum(-1) * pose.is1[nb]
    a2 = (pp * pose.t2e[nb]).sum(-1) * pose.is2[nb]
    w = torch.exp(-0.5 * (a1 * a1 + a2 * a2))
    if pose.amp is not None:
        w = w * pose.amp[nb]
    w = w * alive[nb].float()                                          # already-dropped disks don't count
    ws = w.sum(1, keepdim=True)
    covered = ws[:, 0] > 0.5 * (pose.amp.median() if pose.amp is not None else 1.0)
    wn = w / ws.clamp(min=1e-12)
    dif = torch.sigmoid(f.diffuse_logit)
    gate = f.refl_logit[:, 0]
    r_d = (dif - (wn[..., None] * dif[nb]).sum(1)).abs().amax(1)
    r_g = (torch.sigmoid(gate) - torch.sigmoid((wn * gate[nb]).sum(1))).abs()
    r = torch.maximum(r_d, r_g)
    r = torch.where(covered & alive, r, torch.full_like(r, float("inf")))   # isolated: keep
    flag = r < tol
    rf = torch.where(flag, r, torch.full_like(r, float("inf")))
    flag &= rf <= rf[nb].amin(1)                                       # local minimum -> independent set
    return flag, r


def _barycentric(p, a, b, c) -> torch.Tensor:
    v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = (d00 * d11 - d01 * d01).clamp(min=1e-30)
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    return torch.stack([1 - w1 - w2, w1, w2], 1)
