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


class EnvironmentMap(nn.Module):
    """`max_maps` lat-long env maps + the ReLU fusion MLP + the CoACD routing state."""

    def __init__(self, mesh, field, partgraph: dict, *, res: int, channels: int, max_maps: int,
                 interval: int, soft_tau_frac: float, width: int, dev) -> None:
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

        # ---- soft borders: smooth per-face membership over the maps ----
        self.face_cen = mesh.verts[mesh.faces].mean(1).astype(np.float32)  # POST-tessellation
        diag = float(np.linalg.norm(mesh.verts.max(0) - mesh.verts.min(0)))
        self.soft_tau = max(ENV_SOFT_TAU_FLOOR, float(soft_tau_frac) * diag)   # world units
        self.face_envw: torch.Tensor | None = None
        self._compute_soft_weights()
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
        self.face_envw = torch.tensor(w, device=self.dev)

    # ---- table lookup + fusion ----------------------------------------------
    def lookup(self, omega_r: torch.Tensor, frag_env: torch.Tensor) -> torch.Tensor:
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
        ef = Fn.grid_sample(self.env_table, grid, mode=ENV_GRID_MODE,
                            align_corners=ENV_GRID_ALIGN_CORNERS,
                            padding_mode=ENV_GRID_PADDING_MODE)                  # [K,C,N,1]
        return (frag_env.unsqueeze(-1) * ef[..., 0].permute(2, 0, 1)).sum(1)     # [N,C]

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
            self.env_table.data[newmap].copy_(self.env_table.data[parent])   # optimizer state stays 0
        for p in cluster:
            pe[p] = newmap
        self.face_env.copy_(torch.as_tensor(pe, device=dev)[self.part_of_subdiv])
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
