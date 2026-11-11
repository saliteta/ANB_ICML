"""Learnable lat-long environment map with adaptive per-region allocation and soft borders.

The table is `[max_maps, channels, res, 2*res]` and is sampled by the reflection direction.
All `max_maps` slices are preallocated at step 0 even though only map 0 is routed; unused
columns of the soft-weight matrix are exactly 0.0 in float32, so those slices receive exactly
zero gradient (and, with Adam eps=1e-15, exactly zero update).

Two pieces of state live outside the autograd graph and therefore outside any compiled region:

  * `face_envw` [n_subdiv_faces, max_maps] -- the soft region weights, recomputed in numpy/scipy
    whenever the assignment changes. It is REPLACED by a fresh tensor on every growth, which is
    why the shader must receive it as the `frag_env` ARGUMENT and never read it as an attribute
    inside forward (a compiled graph would keep the stale tensor).
  * `part_env` / `face_env` -- the CoACD-part -> map routing, grown by `grow()`.

Ported from mesh_texture_sg/neural_shader.py:165-224, 281-297, 351-372, 374-422. The hard
per-region routing, the ring/K-basis/ASG kernels, the debug palette and `forward()` are deleted.
"""
from __future__ import annotations

import math
import os
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as Fn
from scipy.spatial import cKDTree

from kanshader.constants import (
    ENV_GRID_ALIGN_CORNERS,
    ENV_GRID_MODE,
    ENV_GRID_PADDING_MODE,
    ENV_GROW_MIN_PARTS_PER_MAP,
    ENV_MLP_LAYERS,
    ENV_SOFT_KDTREE_WORKERS,
    ENV_SOFT_TAU_FLOOR,
    ENV_SOFT_UNUSED_MAP_DISTANCE,
    ENV_TABLE_INIT_STD,
    ENV_W_OVER_H,
    REGION_NPY_NAME,
)
from kanshader.shading.kan import mlp_block


def _sh9(d: torch.Tensor) -> torch.Tensor:
    """Real SH basis up to l=2 for unit dirs [N,3] -> [N,9]."""
    x, y, z = d.unbind(-1)
    return torch.stack([
        0.282095 * torch.ones_like(x),
        0.488603 * y, 0.488603 * z, 0.488603 * x,
        1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1),
        1.092548 * x * z, 0.546274 * (x * x - y * y)], -1)


def _zero_slot0(g: torch.Tensor) -> torch.Tensor:
    """Map 0 is the given environment: its residual never trains."""
    g = g.clone()
    g[0] = 0
    return g


class EnvironmentMap(nn.Module):
    """`max_maps` lat-long env maps + the ReLU fusion MLP + the CoACD routing state."""

    def __init__(self, mesh, field, partgraph: dict, *, res: int, channels: int, max_maps: int,
                 interval: int, soft_tau_frac: float, width: int, dev,
                 mip_levels: int = 1, mip_filter: str = "box", mip_bias0: float = 0.0,
                 init_map: str = "", sbeta_taps: int = 0, sbeta_b0: float = 3.2) -> None:
        super().__init__()
        # env_table is built on the CPU here (matching the source's RNG stream) and relocated by
        # the owner's .to(dev); face_env / part_of_subdiv / face_envw are created on `dev`
        # directly, so _compute_soft_weights must use self.dev, NOT env_table.device.
        self.dev = dev
        self.env_C = int(channels)
        Ht = int(res)
        Wt = ENV_W_OVER_H * int(res)          # lat-long: longitude spans 2pi, latitude pi
        K = int(max_maps)
        self.max_maps = K
        self.interval = int(interval)
        self.n = 1                            # maps currently in use; everything starts on map 0

        # ---- CoACD routing state (three index spaces meet here: original face / subdivided
        #      face / CoACD part -- every mismatch degrades quality silently, so assert) ----
        self.fpart = np.asarray(partgraph["face_part"]).astype(np.int64)   # [n_original_faces]
        self.adj = partgraph["adj"]
        self.nparts = int(partgraph["n_parts"])
        if int(mesh.face_orig.max()) >= len(self.fpart):
            raise SystemExit(
                f"[env] part graph covers {len(self.fpart)} original faces but mesh.face_orig "
                f"references face {int(mesh.face_orig.max())}; regenerate the partgraph pkl")
        self.part_of_subdiv = torch.as_tensor(self.fpart[mesh.face_orig], device=dev)  # [n_subdiv]
        self.part_env = np.zeros(self.nparts, np.int64)                    # CoACD part -> map id
        self.face_of_disk = field.face_of_disk                             # [N] disk -> subdiv face
        self.face_env = torch.zeros(len(mesh.faces), dtype=torch.long, device=dev)

        # ---- parameters ----
        self.env_table = nn.Parameter(ENV_TABLE_INIT_STD * torch.randn(K, self.env_C, Ht, Wt))
        self.env_mlp = mlp_block(width + self.env_C, width, ENV_MLP_LAYERS)

        # ---- known environment (env.init_map) ----
        # A given lat-long map [C,H,2H] in log1p(radiance) becomes a FIXED buffer `env_base`; the
        # trainable env_table then holds per-map RESIDUALS (zero-init), so every map starts as the
        # given one, map 0 stays exactly the given one (its residual gradient is zeroed), and a
        # carved part map fine-tunes a correction on top. Swapping env_base swaps the environment.
        self.relight = False
        if not init_map:
            self.env_base: torch.Tensor | None = None
        else:
            base = torch.as_tensor(np.load(init_map), dtype=torch.float32)
            if tuple(base.shape) != (self.env_C, Ht, Wt):
                raise SystemExit(f"[env] init_map {init_map} is {tuple(base.shape)}, expected "
                                 f"{(self.env_C, Ht, Wt)} (env.channels, env.res, 2*env.res)")
            self.register_buffer("env_base", base[None].contiguous())
            # irradiance normalizer, FIXED at the training environment (so a swapped-in map
            # brightens/darkens the diffuse): mean radiance == mean of E/pi over normals
            self._irr_gain = float(1.0 / (torch.expm1(base).clamp(min=0).mean() + 1e-6))
            with torch.no_grad():
                self.env_table.zero_()
            self.env_table.register_hook(_zero_slot0)

        # ---- split-sum style mip pyramid (only when mip_levels > 1) ----
        # Created AFTER every original parameter, so with mip_levels == 1 nothing here exists and
        # the parameter-init RNG stream and state_dict are exactly the original ones.
        self.mip_levels = int(mip_levels)
        self.mip_filter = str(mip_filter)
        if self.mip_levels > 1:
            # Stage-2 latent -> per-fragment logits over the L levels. Zero weight so the initial
            # blend is constant across fragments; the bias sets the starting level mix.
            self.head_mip = nn.Linear(width, self.mip_levels)
            nn.init.zeros_(self.head_mip.weight)
            with torch.no_grad():
                self.head_mip.bias.zero_()
                self.head_mip.bias[0] = float(mip_bias0)
            if self.mip_filter == "learned":
                # One depthwise 2x2 stride-2 kernel per down-step, shared by the K maps,
                # initialized to the box average (so step 0 == the "box" pyramid).
                self.mip_kernels = nn.ParameterList(
                    [nn.Parameter(torch.full((self.env_C, 1, 2, 2), 0.25))
                     for _ in range(self.mip_levels - 1)])

        # ---- soft borders: smooth per-face membership over the maps ----
        self.face_cen = mesh.verts[mesh.faces].mean(1).astype(np.float32)  # POST-tessellation
        diag = float(np.linalg.norm(mesh.verts.max(0) - mesh.verts.min(0)))
        self.soft_tau = max(ENV_SOFT_TAU_FLOOR, float(soft_tau_frac) * diag)   # world units
        self.face_envw: torch.Tensor | None = None
        self._compute_soft_weights()

        # ---- Spherical Beta convolution (spec_mode "sbeta"), created LAST so every other
        #      mode keeps its parameter-init RNG stream ----
        self.sbeta_taps = int(sbeta_taps)
        if self.sbeta_taps > 0:
            self.head_sb = nn.Linear(width, 1)        # stage-2 latent -> log-sharpness b
            nn.init.zeros_(self.head_sb.weight)
            with torch.no_grad():
                self.head_sb.bias.fill_(float(sbeta_b0))
            g = torch.linspace(-1, 1, self.sbeta_taps)
            gy, gx = torch.meshgrid(g, g, indexing="ij")
            self.register_buffer("sb_off", torch.stack([gx, gy], -1).reshape(-1, 2), persistent=False)
            print(f"[env] spherical-beta convolution, {self.sbeta_taps}x{self.sbeta_taps} taps, "
                  f"b0={float(sbeta_b0):.2f}", flush=True)
        print(f"[env] {self.nparts} CoACD parts, max {K} maps, +1 map / {self.interval} iters; "
              f"soft borders tau={self.soft_tau:.4f} ({float(soft_tau_frac):.3f}*bbox)", flush=True)

    # ---- soft region weights ------------------------------------------------
    def _compute_soft_weights(self) -> None:
        """Hard face->map assignment -> smooth per-face membership w_k = softmax_k(-d_k / tau).

        d_k[f] = Euclidean distance from face f's centroid to the nearest centroid of a face
        assigned to map k (a face's own map gives d=0). Computed ONCE per assignment in numpy
        float32 on the CPU -- never per fragment. At a two-region border both weights are exactly
        0.5 regardless of tau. Unassigned maps keep the 1e9 sentinel, so after the max-subtract
        their weight is exactly 0.0 in float32.
        """
        from kanshader.geometry.field import _field_cache_path
        cache = _field_cache_path("envw", self.face_env.detach().cpu().numpy(), self.face_cen,
                                  extra=(int(self.env_table.shape[0]), float(self.soft_tau)))
        if cache and os.path.exists(cache):
            self.face_envw = torch.tensor(np.load(cache), device=self.dev)
            return
        K = self.env_table.shape[0]
        fe = self.face_env.detach().cpu().numpy()
        cen = self.face_cen
        d = np.full((len(fe), K), ENV_SOFT_UNUSED_MAP_DISTANCE, np.float32)
        for k in range(K):
            idx = np.nonzero(fe == k)[0]
            if len(idx) == 0:
                continue                                     # preallocated but unused -> weight 0
            d[:, k] = cKDTree(cen[idx]).query(cen, k=1, workers=ENV_SOFT_KDTREE_WORKERS)[0]
        logit = -d / self.soft_tau
        logit -= logit.max(1, keepdims=True)                 # stabilize before exp
        w = np.exp(logit)
        w /= w.sum(1, keepdims=True)
        if cache:
            np.save(cache, w)
        self.face_envw = torch.tensor(w, device=self.dev)

    # ---- table lookup + fusion ----------------------------------------------
    # ---- Lambertian irradiance (relight mode) ----------------------------------
    def _sh9_dirs(self) -> torch.Tensor:
        """[9,H*W] real SH basis (order 2) at every texel direction of the lookup convention.
        v = r_y is linear in sin(elevation), so texels are EQUAL-AREA: plain sums integrate."""
        _, _, H, W = self.env_table.shape
        dev = self.env_table.device
        u = torch.linspace(-1, 1, W, device=dev) * math.pi
        y = torch.linspace(-1, 1, H, device=dev)
        Y, U = torch.meshgrid(y, u, indexing="ij")
        rxz = torch.sqrt((1 - Y * Y).clamp(min=0))
        d = torch.stack([rxz * torch.cos(U), Y, rxz * torch.sin(U)], -1).reshape(-1, 3)
        return _sh9(d).T

    def irradiance(self, n: torch.Tensor, frag_env: torch.Tensor) -> torch.Tensor:
        """[N,3] normals + [N,K] region weights -> [N,3] E(n)/pi, scaled so that the GIVEN
        environment's mean is 1 (Ramamoorthi-Hanrahan order-2 SH; exact for Lambertian)."""
        if getattr(self, "_sh_basis", None) is None or self._sh_basis.device != n.device:
            self._sh_basis = self._sh9_dirs()
        B = self._sh_basis                                            # [9,HW]
        K, C, H, W = self.env_table.shape
        rad = torch.expm1(self.table()).clamp(min=0).reshape(K, C, H * W)
        L = torch.einsum("kcp,jp->kjc", rad, B) * (4 * math.pi / (H * W))      # [K,9,3]
        A = torch.tensor([math.pi] + [2 * math.pi / 3] * 3 + [math.pi / 4] * 5, device=n.device)
        Ln = L * (A / math.pi)[None, :, None]                         # E/pi coefficients
        e = torch.einsum("nj,kjc->nkc", _sh9(n), Ln)                  # [N,K,3]
        return (frag_env.unsqueeze(-1) * e).sum(1).clamp(min=0) * self._irr_gain

    def table(self) -> torch.Tensor:
        """The effective [K,C,H,W] maps: the table itself, or base + residual."""
        return self.env_table if self.env_base is None else self.env_base + self.env_table

    def lookup(self, omega_r: torch.Tensor, frag_env: torch.Tensor,
               mip_w: torch.Tensor | None = None) -> torch.Tensor:
        """[N,3] reflection dirs + [N,K] soft weights -> [N,channels] blended env features.

        Lat-long convention (y-up world): u = atan2(r_z, r_x)/pi is longitude, v = clamp(r_y,-1,1)
        is sin(elevation) -- linear in the sine, not in the angle. All K maps are sampled at the
        SAME direction and blended; there is no masking on zero weights, and that is exactly what
        makes unused slices receive exactly zero gradient.

        grid_sample flags are frozen: bilinear sets the effective band limit of the res x 2*res
        table, align_corners=True fixes where u,v = +-1 land on texel centres, and 'border' means
        longitude does NOT wrap (a known physical inaccuracy the trained maps absorbed -- do not
        "fix" it to circular padding).
        """
        r = Fn.normalize(omega_r, dim=-1)
        N = r.shape[0]
        K = self.env_table.shape[0]
        u = torch.atan2(r[:, 2], r[:, 0]) / math.pi
        vv = r[:, 1].clamp(-1, 1)
        grid = torch.stack([u, vv], -1).view(1, N, 1, 2).expand(K, -1, -1, -1)   # [K,N,1,2]
        if self.mip_levels == 1:                                   # the original lookup, verbatim
            ef = Fn.grid_sample(self.table(), grid, mode=ENV_GRID_MODE,
                                align_corners=ENV_GRID_ALIGN_CORNERS,
                                padding_mode=ENV_GRID_PADDING_MODE)              # [K,C,N,1]
            return (frag_env.unsqueeze(-1) * ef[..., 0].permute(2, 0, 1)).sum(1) # [N,C]
        if mip_w is None:
            raise RuntimeError("mip_levels > 1 needs the per-fragment level weights mip_w")
        # Every level is sampled at the SAME direction with the same grid_sample flags; the soft
        # region blend is applied per level, then the levels are mixed by mip_w [N,L].
        out = 0.0
        for lvl, table in enumerate(self.pyramid()):
            ef = Fn.grid_sample(table, grid, mode=ENV_GRID_MODE,
                                align_corners=ENV_GRID_ALIGN_CORNERS,
                                padding_mode=ENV_GRID_PADDING_MODE)              # [K,C,N,1]
            feat = (frag_env.unsqueeze(-1) * ef[..., 0].permute(2, 0, 1)).sum(1) # [N,C]
            out = out + mip_w[:, lvl:lvl + 1] * feat
        return out

    def pyramid(self) -> list[torch.Tensor]:
        """[K,C,H,W] table -> L levels, each the 2x2 average (or learned 2x2 kernel) of the
        previous one: the lat-long analogue of a prefiltered mip chain. Rebuilt per call (it is a
        few KB of work) so the gradient reaches env_table through every level."""
        levels = [self.table()]
        for i in range(self.mip_levels - 1):
            prev = levels[-1]
            if self.env_base is not None:         # log1p radiance: prefilter in RADIANCE
                levels.append(torch.log1p(Fn.avg_pool2d(torch.expm1(prev), 2).clamp(min=0)))
            elif self.mip_filter == "learned":
                levels.append(Fn.conv2d(prev, self.mip_kernels[i], stride=2, groups=self.env_C))
            else:
                levels.append(Fn.avg_pool2d(prev, 2))
        return levels

    def level_radiance(self, omega_r: torch.Tensor, frag_env: torch.Tensor) -> torch.Tensor:
        """Every pyramid level sampled at omega_r, region-blended, as LINEAR radiance [N,L,3]."""
        r = Fn.normalize(omega_r, dim=-1)
        N = r.shape[0]
        K = self.env_table.shape[0]
        u = torch.atan2(r[:, 2], r[:, 0]) / math.pi
        vv = r[:, 1].clamp(-1, 1)
        grid = torch.stack([u, vv], -1).view(1, N, 1, 2).expand(K, -1, -1, -1)
        out = []
        for table in self.pyramid():
            ef = Fn.grid_sample(table, grid, mode=ENV_GRID_MODE,
                                align_corners=ENV_GRID_ALIGN_CORNERS,
                                padding_mode=ENV_GRID_PADDING_MODE)              # [K,C,N,1]
            out.append((frag_env.unsqueeze(-1) * ef[..., 0].permute(2, 0, 1)).sum(1))
        return torch.expm1(torch.stack(out, 1)).clamp(min=0)                     # [N,L,C]

    def sb_lookup(self, omega_r: torch.Tensor, frag_env: torch.Tensor,
                  h_s2: torch.Tensor) -> torch.Tensor:
        """Spherical-Beta-filtered env features [N,C] (spec_mode "sbeta").

        Lobe K(theta) = max(0, cos theta)^beta, beta = 4 e^b with b predicted per fragment from the
        stage-2 (normal-conditioned) latent. An n x n grid (s,t) in [-1,1]^2 is mapped
        azimuthal-equidistantly onto the sphere around omega_r: theta = rho*|(s,t)|, rho =
        min(3/sqrt(beta), pi/2) (3 sigma of the lobe). Tap weight = K(theta) * sin(theta)/theta
        (the solid angle of a grid cell), normalized to sum 1. Taps are fetched with the same
        lat-long convention and grid_sample flags as lookup(), soft-region blended, and summed
        tap-row by tap-row so memory stays O(N * n * C).
        """
        r = Fn.normalize(omega_r, dim=-1)
        N = r.shape[0]
        # only the maps in use: the others have exactly zero soft weight (same result, and they
        # receive exactly zero gradient either way); eager code, so a changing n is free
        K = int(self.n)
        frag_env = frag_env[:, :K]
        n = self.sbeta_taps
        beta = 4 * torch.exp(self.head_sb(h_s2).clamp(-6, 10))                    # [N,1]
        rho = (3 / beta.sqrt()).clamp(max=math.pi / 2)                            # [N,1]
        # tangent frame around r (y is up in the lookup convention)
        up = torch.where((r[:, 1:2].abs() > 0.99), torch.tensor([1.0, 0, 0], device=r.device),
                         torch.tensor([0, 1.0, 0], device=r.device))
        t1 = Fn.normalize(torch.cross(up, r, dim=-1), dim=-1)
        t2 = torch.cross(r, t1, dim=-1)
        off = self.sb_off                                                         # [T,2]
        rad = off.norm(dim=-1)                                                    # [T]
        theta = rho * rad                                                         # [N,T]
        # sin(theta)/theta, 1 at theta = 0
        jac = torch.where(theta > 1e-6, torch.sin(theta) / theta.clamp(min=1e-6), torch.ones_like(theta))
        w = torch.cos(theta).clamp(min=0).pow(beta) * jac
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-12)                          # [N,T]
        unit = off / rad.clamp(min=1e-6)[:, None]                                 # [T,2], 0 at centre
        st, ct = torch.sin(theta), torch.cos(theta)
        table = self.table()[:K]
        out = 0.0
        def _row(table, ct_s, st_s, w_s, unit_s, r, t1, t2, frag_env):
            tdir = (ct_s[:, :, None] * r[:, None, :]
                    + st_s[:, :, None] * (unit_s[:, 0, None] * t1[:, None, :]
                                          + unit_s[:, 1, None] * t2[:, None, :]))  # [N,n,3]
            u = torch.atan2(tdir[..., 2], tdir[..., 0]) / math.pi
            vv = tdir[..., 1].clamp(-1, 1)
            grid = torch.stack([u, vv], -1).view(1, N, n, 2).expand(K, -1, -1, -1)
            ef = Fn.grid_sample(table, grid, mode=ENV_GRID_MODE,
                                align_corners=ENV_GRID_ALIGN_CORNERS,
                                padding_mode=ENV_GRID_PADDING_MODE)               # [K,C,N,n]
            ef = (ef * w_s[None, None]).sum(-1)                                    # [K,C,N]
            return (frag_env.unsqueeze(-1) * ef.permute(2, 0, 1)).sum(1)           # [N,C]

        # one tap ROW at a time; under grad each row is checkpointed on its own, so backward
        # recomputes and holds a single row's [K,C,N,n] features (not all n rows at once)
        grad = torch.is_grad_enabled()
        for row in range(n):
            sl = slice(row * n, (row + 1) * n)
            args = (table, ct[:, sl], st[:, sl], w[:, sl], unit[sl], r, t1, t2, frag_env)
            if grad:
                out = out + torch.utils.checkpoint.checkpoint(_row, *args, use_reentrant=False)
            else:
                out = out + _row(*args)
        return out

    def sb_beta(self, h_s2: torch.Tensor) -> torch.Tensor:
        """Diagnostic: per-fragment lobe exponent beta [N]."""
        return (4 * torch.exp(self.head_sb(h_s2).clamp(-6, 10)))[:, 0]

    def mip_weights(self, h_s2: torch.Tensor) -> torch.Tensor | None:
        """Stage-2 KAN latent [N,width] -> softmax level weights [N,L] (None when L == 1)."""
        if self.mip_levels == 1:
            return None
        return torch.softmax(self.head_mip(h_s2), dim=-1)

    def fuse(self, h: torch.Tensor, env_feat: torch.Tensor) -> torch.Tensor:
        """The fusion point: after s3, before head_rgb. Concat order [material, env] is fixed."""
        return self.env_mlp(torch.cat([h, env_feat], -1))

    # ---- adaptive growth ----------------------------------------------------
    def can_grow(self) -> bool:
        return self.n < self.max_maps

    def grow(self, step: int, disk_error_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
             out_dir: str) -> bool:
        """Carve one connected high-error region off its parent map into a fresh env map.

        Returns True when a map was allocated. A failure is a NO-OP (n is not incremented) so the
        budget stays reachable and the next interval retries -- which is why can_grow() is polled
        every step instead of firing a fixed schedule of events.
        """
        de, seen = disk_error_fn()                            # [N] mean per-disk L1, [N] bool
        dev = self.env_table.device
        pod = self.part_of_subdiv[self.face_of_disk]          # [N] CoACD part per disk
        np_ = self.nparts
        psum = torch.zeros(np_, device=dev)
        pcnt = torch.zeros(np_, device=dev)
        psum.scatter_add_(0, pod[seen], de[seen])
        pcnt.scatter_add_(0, pod[seen], torch.ones(int(seen.sum()), device=dev))
        psum = psum.cpu().numpy()
        pcnt = pcnt.cpu().numpy()
        seenp = pcnt > 0
        dens = np.where(seenp, psum / np.maximum(pcnt, 1), 0.0)   # MEAN per-disk error per part
        pe = self.part_env
        # RECURSIVE carving: split ANY existing map (not just the global one) by its OWN internal
        # error, so the budget fills. Strict '>' against that map's own mean; a map with fewer
        # than 2 seen parts cannot be split, which is what makes the recursion terminate.
        hot = np.zeros(np_, dtype=bool)
        for e in range(self.n):
            inmap = seenp & (pe == e)
            if int(inmap.sum()) < ENV_GROW_MIN_PARTS_PER_MAP:
                continue
            hot |= inmap & (dens > dens[inmap].mean())
        adj = self.adj
        visited: set[int] = set()
        best = None
        for p in range(np_):        # connected components of hot parts within a single parent map
            if not hot[p] or p in visited:
                continue
            e = int(pe[p])
            comp: list[int] = []
            stack = [p]
            while stack:
                q = stack.pop()
                if q in visited or not hot[q] or pe[q] != e:
                    continue
                visited.add(q)
                comp.append(q)
                for nb in adj.get(q, []):
                    if nb not in visited and hot[nb] and pe[nb] == e:
                        stack.append(nb)
            tot = float(psum[comp].sum())          # rank by TOTAL error mass, not density
            if best is None or tot > best[0]:      # first-found wins ties
                best = (tot, comp, e)
        if best is None:                           # no map has internal variation -> worst part
            cand = [p for p in range(np_)
                    if seenp[p] and int((seenp & (pe == pe[p])).sum()) >= ENV_GROW_MIN_PARTS_PER_MAP]
            if not cand:
                print(f"[adaptive @ {step}] nothing left to split (every map is a single part)",
                      flush=True)
                return False
            p = max(cand, key=lambda q: dens[q])   # the fallback ranks by DENSITY
            best = (float(psum[p]), [p], int(pe[p]))
        tot, cluster, parent = best
        newmap = self.n
        with torch.no_grad():                      # warm-start from the PARENT map (not map 0);
            if self.env_base is None:              # optimizer state stays 0
                self.env_table.data[newmap].copy_(self.env_table.data[parent])
            # with a known environment the residual stays 0: the new map starts as the GIVEN map
        for p in cluster:
            pe[p] = newmap
        self.face_env.copy_(torch.as_tensor(pe, device=dev)[self.part_of_subdiv])
        self.last_parent = int(parent)
        self.n += 1
        self._compute_soft_weights()               # refresh soft borders for the new layout
        self.save_regions(out_dir)
        print(f"[adaptive @ {step}] +map #{newmap}<-parent {parent}: {len(cluster)} parts, "
              f"total_err={tot:.2f}, {int((self.face_env == newmap).sum())} faces", flush=True)
        return True

    # ---- region assignment persistence --------------------------------------
    def save_regions(self, out_dir: str) -> None:
        """Per-ORIGINAL-face map id (int64). Eval re-expands it through mesh.face_orig."""
        np.save(os.path.join(out_dir, REGION_NPY_NAME), self.part_env[self.fpart].astype(np.int64))

    def load_regions(self, path: str) -> None:
        """Restore a trained allocation from adaptive_env.npy (per-ORIGINAL-face map id).

        Replaces the source's hard-routing `env_region` branch. Numerically identical: the map
        count stays at max_maps and unassigned columns weigh exactly 0.0, so the extra preallocated
        slices contribute nothing.
        """
        fe = np.load(path).astype(np.int64)
        if len(fe) != len(self.fpart):
            raise SystemExit(f"[env] {path} has {len(fe)} faces but the part graph has "
                             f"{len(self.fpart)}; wrong mesh/partgraph for this run")
        part_env = np.zeros(self.nparts, np.int64)
        # Duplicate indices: the last write wins, so walk in reverse to let the LOWEST face id of
        # each part decide. Parts with no faces (impossible for a valid graph) keep map 0.
        part_env[self.fpart[::-1]] = fe[::-1]
        self._apply_part_env(part_env, int(fe.max()) + 1)

    def region_state(self) -> dict[str, torch.Tensor]:
        """Checkpointable routing (pure tensors, so torch.load(weights_only=True) works)."""
        return {"part_env": torch.as_tensor(self.part_env.copy()),
                "n_maps": torch.tensor(int(self.n), dtype=torch.int64)}

    def load_region_state(self, st: dict[str, Any]) -> None:
        part_env = np.asarray(st["part_env"].cpu().numpy()).astype(np.int64)
        if len(part_env) != self.nparts:
            raise SystemExit(f"[env] checkpoint region assignment has {len(part_env)} parts but "
                             f"the part graph has {self.nparts}")
        self._apply_part_env(part_env, int(st["n_maps"]))

    def _apply_part_env(self, part_env: np.ndarray, n_maps: int) -> None:
        if n_maps > self.max_maps:
            raise SystemExit(f"[env] restored assignment uses {n_maps} maps but env.max_maps="
                             f"{self.max_maps}; rebuild the scene from the run's config.yaml")
        self.part_env = part_env
        self.face_env.copy_(
            torch.as_tensor(part_env, device=self.face_env.device)[self.part_of_subdiv])
        self.n = int(n_maps)
        self._compute_soft_weights()
