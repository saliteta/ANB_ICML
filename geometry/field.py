"""The on-surface 2D-Gaussian ("disk") field.

Three clearly separated phases, in this order:
  1. __init__  -- pure numpy CPU build (the source of truth). The build order is load-bearing:
     each step consumes the previous one's buffers, and the rng(0) stream is consumed exactly
     once, in one place.
  2. to(dev)   -- upload the GPU buffers plus the raster/encoding derivatives (tri, disk_vidx,
     p_center, p_scale). CPU buffers stay put, so to() is re-callable.
  3. attach_params() -- create the five trainable per-disk Parameters with their frozen inits
     and bounds.

This is a plain class, NOT an nn.Module, so the checkpoint keeps exactly the source's flat
key names (diffuse_logit / refl_logit / bary_logit / theta / log_scale).
"""

from __future__ import annotations

import math
import os

import imageio.v2 as imageio
import numpy as np
import torch
from scipy.spatial import cKDTree

from kanshader.config import Config, OptimConfig
from kanshader.constants import (
    BARY_CLIP,
    CAND_KDTREE_WORKERS,
    COLOR_CLAMP,
    DISK_SAMPLING_SEED,
    NORMAL_EPS,
    P_SCALE_EPS,
    PARAM_GROUP_ORDER,
    REFL_LOGIT_INIT,
    SCALE_HI_MULT,
    SCALE_LO_MULT,
    SIGMA_MULT,
    THETA_INIT,
    VCOL_AUTOSCALE_THRESHOLD,
    WEIGHT_DECAY,
)
from kanshader.geometry.mesh import Mesh, vertex_normals_for_raster

_CKPT_KEYS = ("diffuse_logit", "refl_logit", "bary_logit", "theta", "log_scale")
# Normal-aware PoU for SIMPLIFIED layouts (opt-in, render-time only). Merged disks are sparse and
# large, and the kernel only measures IN-PLANE distance, so the per-face Euclidean kNN starts
# picking disks from the other side of thin walls (cup rim, saucer edge) at full weight. With
# this on, candidates whose host-face normal points away from the query face are ranked last,
# and the PoU weight is scaled by max(n_frag . n_disk, 1e-4). The dense trained field is never
# affected (the switch only acts inside set_layout).
NORMAL_AWARE_ENV_VAR = "KANSHADER_NORMAL_AWARE"
NORMAL_AWARE_POOL = 4            # kNN pool = POOL * kmax before the normal re-ranking


def _field_cache_path(tag: str, *arrays, extra=()) -> str | None:
    """Content-keyed cache file under $KANSHADER_FIELD_CACHE (None when unset). Used only for
    deterministic, expensive CPU results (kNN tables, soft region weights)."""
    root = os.environ.get("KANSHADER_FIELD_CACHE")
    if not root:
        return None
    import hashlib
    h = hashlib.sha1()
    for a in arrays:
        if isinstance(a, np.ndarray):
            h.update(str(a.shape).encode()); h.update(str(a.dtype).encode())
            h.update(np.ascontiguousarray(a).tobytes())
        else:
            h.update(repr(a).encode())
    for e in extra:
        h.update(repr(e).encode())
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, f"{tag}_{h.hexdigest()[:20]}.npy")


class DiskField:
    """N area-weighted 2D Gaussians welded to the mesh surface."""

    # (GPU tensor attr, CPU buffer attr, dtype) -- the single place plain 1:1 uploads live.
    _GPU_BUFFERS = (
        ("tangent1", "disk_tangent1", torch.float32),
        ("tangent2", "disk_tangent2", torch.float32),
        ("face_cand", "cand_idx", torch.int64),      # int64 asserted by the Triton kernels
        ("face_of_disk", "disk2face", torch.int64),
    )

    def __init__(self, mesh: Mesh, n_disks: int, kmax: int, albedo_path: str = "") -> None:
        self.mesh = mesh
        self.N = int(n_disks)
        self.kmax = int(kmax)
        if self.kmax < 1:
            raise ValueError(f"kmax must be >= 1, got {self.kmax}")
        if self.N < self.kmax:
            # cKDTree pads missing neighbours with the out-of-range index N -> OOB gather.
            raise ValueError(f"n_disks ({self.N}) must be >= kmax ({self.kmax})")

        # ---- CPU buffers (numpy, source of truth) ----
        self.v0: np.ndarray | None = None            # [F,3] face corners
        self.v1: np.ndarray | None = None
        self.v2: np.ndarray | None = None
        self.area: np.ndarray | None = None          # [F] drives the area-weighted sampling
        self.face_normal: np.ndarray | None = None
        self.face_tangent1: np.ndarray | None = None
        self.face_tangent2: np.ndarray | None = None
        self.face_centroid: np.ndarray | None = None # [F,3] kNN query points
        self.disk2face: np.ndarray | None = None     # [N] host face per disk
        self.w0: np.ndarray | None = None            # [N] float64 barycentric weights
        self.w1: np.ndarray | None = None
        self.w2: np.ndarray | None = None
        self.means: np.ndarray | None = None         # [N,3] float32 disk centres at init
        self.disk_tangent1: np.ndarray | None = None # [N,3] host face frame, gathered
        self.disk_tangent2: np.ndarray | None = None
        self.vnorm: np.ndarray | None = None         # [V,3] unit per-vertex shading normals
        self.color: np.ndarray | None = None         # [N,3] diffuse warm-start in COLOR_CLAMP
        self.cand_idx: np.ndarray | None = None      # [F,kmax] int64 per-face candidate disks
        self.spacing: float | None = None
        self.scale: float | None = None              # sigma
        self.sig2: float | None = None               # 2*sigma^2

        # ---- GPU buffers (filled by to()) ----
        self.device: str | None = None
        self.tangent1: torch.Tensor | None = None
        self.tangent2: torch.Tensor | None = None
        self.face_cand: torch.Tensor | None = None
        self.face_of_disk: torch.Tensor | None = None
        self.vn_t: torch.Tensor | None = None        # [1,V,3] batched for dr.interpolate
        self.tri: torch.Tensor | None = None         # [F,3] int32, nvdiffrast requirement
        self.disk_vidx: torch.Tensor | None = None   # [N,3] host-face vertex ids per disk
        self.p_center: torch.Tensor | None = None
        self.p_scale: float | None = None

        # ---- trainable params (filled by attach_params()) ----
        self.diffuse_logit: torch.nn.Parameter | None = None
        self.refl_logit: torch.nn.Parameter | None = None
        self.bary_logit: torch.nn.Parameter | None = None
        self.theta: torch.nn.Parameter | None = None
        self.log_scale: torch.nn.Parameter | None = None
        self.s_lo: float | None = None
        self.s_hi: float | None = None
        # Per-disk kernel amplitude (a * exp(-q)); None == 1 everywhere. Only a simplified
        # layout carries one (mass-conserving merge); it is a fixed buffer, never trained.
        self.amp: torch.Tensor | None = None
        self._log_amp: np.ndarray | None = None
        self.dnorm: torch.Tensor | None = None       # [N,3] host-face normal (normal-aware only)
        self.normal_aware = False
        # Adaptive density (geometry/adapt.py). `train_weight` makes the per-disk kernel
        # amplitude a trainable Parameter `log_amp` [N] (a = exp(log_amp)); `adaptive` marks a
        # field whose layout (disk count / host faces) can change, so checkpoints carry it.
        self.train_weight = False
        self.lr_weight = 0.0
        self.train_alpha = False          # per-disk opacity (cfg.alpha)
        self.alpha_init = 4.0
        self.alpha_logit: torch.nn.Parameter | None = None
        self.log_amp: torch.nn.Parameter | None = None
        self.adaptive = False

        # Build order is load-bearing (see module docstring).
        self._build_face_frames(mesh)
        self._sample_disks(mesh)
        self._gather_disk_frames()
        self._init_vertex_normals(mesh)
        self.color = self._init_colors(mesh, albedo_path)
        self._init_width_and_neighbors()

    # ------------------------------------------------------------------ CPU build

    def _build_face_frames(self, mesh: Mesh) -> None:
        """Per-face area + EDGE-ALIGNED orthonormal frame.

        t1 is the first edge (v0->v1) and t2 = cross(n, t1) is NOT renormalized (already unit
        for exact orthonormal inputs). The frame's orientation is what theta is measured
        against, so an arbitrary frame would change every trained rotation.
        """
        v, f = mesh.verts, mesh.faces
        self.v0, self.v1, self.v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        cross = np.cross(self.v1 - self.v0, self.v2 - self.v0)  # 2*area*normal
        self.area = 0.5 * np.linalg.norm(cross, axis=1)
        self.face_normal = cross / np.maximum(
            np.linalg.norm(cross, axis=1, keepdims=True), NORMAL_EPS
        )
        t1 = self.v1 - self.v0
        self.face_tangent1 = t1 / np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), NORMAL_EPS)
        self.face_tangent2 = np.cross(self.face_normal, self.face_tangent1)
        self.face_centroid = (self.v0 + self.v1 + self.v2) / 3.0

    def _sample_disks(self, mesh: Mesh) -> None:
        """Area-weighted placement under the frozen rng(0) stream.

        The generator is created here and consumed in exactly this order --
        choice -> random -> random. Hoisting, reordering or reusing it reshuffles the whole
        1M-disk field and invalidates every checkpoint.
        """
        rng = np.random.default_rng(DISK_SAMPLING_SEED)
        self.disk2face = rng.choice(len(mesh.faces), size=self.N, p=self.area / self.area.sum())
        self.w0, self.w1, self.w2 = self._uniform_barycentric(self.N, rng)
        fi = self.disk2face
        self.means = (
            self.w0[:, None] * self.v0[fi]
            + self.w1[:, None] * self.v1[fi]
            + self.w2[:, None] * self.v2[fi]
        ).astype(np.float32)  # float64 arithmetic (w* are float64), cast at the end

    @staticmethod
    def _uniform_barycentric(n: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """sqrt trick -> exactly uniform in the triangle; stays float64."""
        r1 = rng.random(n)
        r2 = rng.random(n)
        s = np.sqrt(r1)
        return (1 - s), s * (1 - r2), s * r2

    def _gather_disk_frames(self) -> None:
        """Every disk inherits its host FACE's frame, so its 2D Gaussian lies in the flat
        face plane (not the smooth-normal plane)."""
        fi = self.disk2face
        self.disk_tangent1 = self.face_tangent1[fi].astype(np.float32)
        self.disk_tangent2 = self.face_tangent2[fi].astype(np.float32)

    def _init_vertex_normals(self, mesh: Mesh) -> None:
        """Authored/baked normals carried through tessellation, normalized ONCE here."""
        if mesh.vnorm_in is None:
            raise RuntimeError("mesh.vnorm_in is None -- prepare_mesh must supply normals")
        self.vnorm = vertex_normals_for_raster(mesh.vnorm_in)

    def _init_colors(self, mesh: Mesh, albedo_path: str) -> np.ndarray:
        """Per-disk diffuse warm-start: albedo texel, or barycentric vertex colour."""
        fi = self.disk2face
        lo, hi = COLOR_CLAMP
        if not albedo_path:
            if mesh.vcol is None:
                raise SystemExit(
                    "[color] no albedo texture given and the mesh carries no vertex colors"
                )
            vcol = np.asarray(mesh.vcol, np.float32)
            # uint8 0-255 (and the float 0-255 midpoint averaging produces) -> [0,1];
            # already-normalized floats are left alone. A wrong branch is a 255x error.
            if vcol.max() > VCOL_AUTOSCALE_THRESHOLD:
                vcol = vcol / 255.0
            col = (
                self.w0[:, None] * vcol[mesh.faces[fi, 0]]
                + self.w1[:, None] * vcol[mesh.faces[fi, 1]]
                + self.w2[:, None] * vcol[mesh.faces[fi, 2]]
            )
            print(
                f"[color] vertex-color init (barycentric, {len(vcol):,} verts); no albedo texture",
                flush=True,
            )
            return np.clip(col, lo, hi)  # clamp off 0/1 so the later logit is finite

        raw = imageio.imread(albedo_path)
        if raw.dtype != np.uint8:
            # A 16-bit / float texture would come out ~257x too large and clamp to white.
            raise SystemExit(
                f"[color] albedo {albedo_path} has dtype {raw.dtype}; an 8-bit image is assumed"
            )
        if mesh.uv is None:
            raise SystemExit(f"[color] albedo given but the mesh carries no uv")
        albedo = raw[..., :3].astype(np.float32) / 255.0
        Ht, Wt = albedo.shape[:2]
        duv = (
            self.w0[:, None] * mesh.uv[mesh.faces[fi, 0]]
            + self.w1[:, None] * mesh.uv[mesh.faces[fi, 1]]
            + self.w2[:, None] * mesh.uv[mesh.faces[fi, 2]]
        )
        # NEAREST texel with integer TRUNCATION and v flipped (row 0 = top). Bilinear or an
        # un-flipped v would resample the whole warm-start differently.
        px = np.clip((np.clip(duv[:, 0], 0, 1) * (Wt - 1)).astype(int), 0, Wt - 1)
        py = np.clip(((1 - np.clip(duv[:, 1], 0, 1)) * (Ht - 1)).astype(int), 0, Ht - 1)
        print(f"[color] albedo init from {albedo_path} ({Ht}x{Wt}, nearest texel)", flush=True)
        return np.clip(albedo[py, px], lo, hi)

    def _init_width_and_neighbors(self) -> None:
        """Gaussian width + the per-face candidate table.

        spacing uses the POST-subdivision float32 area sum (the tessellation criterion used
        the PRE-subdivision float64 one); the two agree to ~4e-7 and are deliberately NOT
        unified. sig2 = 2*sigma^2 is the numerical anchor: at init s == sigma, so the frozen
        aniso form 0.5*((dt/s)^2) equals the iso form dt^2/sig2 exactly.
        """
        self.spacing = math.sqrt(self.area.sum() / self.N)
        self.scale = self.spacing * SIGMA_MULT
        self.sig2 = 2 * self.scale * self.scale
        cache = _field_cache_path("cand", self.means, self.face_centroid, self.kmax)
        if cache and os.path.exists(cache):          # deterministic result, keyed by the inputs
            self.cand_idx = np.load(cache)
            print(f"[field-cache] hit {cache}", flush=True)
            return
        tree = cKDTree(self.means)
        # Per-FACE (centroid) query -- this is what makes the gather cheap and why tessellation
        # is mandatory. workers=1 is the scipy default the reported runs ran with; -1 is
        # numerically identical for distinct distances but can reorder exact ties.
        idx = tree.query(self.face_centroid, k=self.kmax, workers=CAND_KDTREE_WORKERS)[1]
        self.cand_idx = np.ascontiguousarray(np.atleast_2d(idx).astype(np.int64))
        if self.kmax == 1:  # query() drops the trailing axis at k=1
            self.cand_idx = self.cand_idx.reshape(len(self.face_centroid), 1)
        if cache:
            np.save(cache, self.cand_idx)

    def set_layout(self, disk2face: np.ndarray, bary: np.ndarray,
                   s_lo: float, s_hi: float, log_amp: np.ndarray | None = None) -> None:
        """Replace the sampled disks with an explicit layout (a simplified / merged field).

        `disk2face` [N'] host subdivided faces and `bary` [N',3] barycentric centres. The
        sampling-derived width (spacing / scale / sig2) is KEPT from the original N: sig2 only
        feeds the iso anchor branch, and the anisotropic radii come from the checkpoint. The
        radius clamp bounds come from the layout, because merged disks outgrow the original
        [0.25, 4] x sigma box. Call `to(device)` afterwards, then load the per-disk params.
        """
        disk2face = np.asarray(disk2face, np.int64)
        bary = np.asarray(bary, np.float64)
        if len(disk2face) < self.kmax:
            raise ValueError(f"layout has {len(disk2face)} disks < kmax ({self.kmax})")
        self.N = int(len(disk2face))
        self.disk2face = disk2face
        self.w0, self.w1, self.w2 = bary[:, 0], bary[:, 1], bary[:, 2]
        fi = disk2face
        self.means = (self.w0[:, None] * self.v0[fi] + self.w1[:, None] * self.v1[fi]
                      + self.w2[:, None] * self.v2[fi]).astype(np.float32)
        self._gather_disk_frames()
        self.normal_aware = bool(os.environ.get(NORMAL_AWARE_ENV_VAR))
        self._build_candidates()
        self.color = np.full((self.N, 3), 0.5)             # placeholder; the checkpoint overwrites
        self._layout_bounds = (float(s_lo), float(s_hi))
        self._log_amp = None if log_amp is None else np.asarray(log_amp, np.float32).reshape(-1)

    def _build_candidates(self, workers: int = CAND_KDTREE_WORKERS) -> None:
        """Per-face kNN candidate table over the CURRENT `self.means` (optionally normal-aware)."""
        tree = cKDTree(self.means)
        if self.normal_aware:
            pool = min(self.N, NORMAL_AWARE_POOL * self.kmax)
            dist, idx = tree.query(self.face_centroid, k=pool, workers=workers)
            idx = np.atleast_2d(idx).reshape(len(self.face_centroid), pool)
            dot = np.einsum("fd,fkd->fk", self.face_normal,
                            self.face_normal[self.disk2face[idx]])
            # facing-away candidates go last; within each group keep the kNN distance order
            order = np.argsort((dot <= 0).astype(np.int8), axis=1, kind="stable")
            idx = np.take_along_axis(idx, order, 1)[:, : self.kmax]
            n_bad = float((np.take_along_axis(dot, order, 1)[:, : self.kmax] <= 0).mean())
            print(f"[field] normal-aware candidates: pool {pool}, {n_bad:.2%} of kept slots "
                  f"still face away", flush=True)
        else:
            idx = tree.query(self.face_centroid, k=self.kmax, workers=workers)[1]
        self.cand_idx = np.ascontiguousarray(np.atleast_2d(idx).astype(np.int64))
        if self.kmax == 1:
            self.cand_idx = self.cand_idx.reshape(len(self.face_centroid), 1)

    # ------------------------------------------------------------------ GPU upload

    def to(self, device: str) -> "DiskField":
        """Upload the GPU buffers and the raster/encoding derivatives. Re-callable."""
        self.device = device
        for gpu_attr, cpu_attr, dtype in self._GPU_BUFFERS:
            src = getattr(self, cpu_attr)
            if src is None:
                raise RuntimeError(f"CPU buffer '{cpu_attr}' is not built yet")
            setattr(self, gpu_attr, torch.tensor(src, dtype=dtype, device=device))
        # vn_t gains a leading batch dim for dr.interpolate.
        self.vn_t = torch.tensor(self.vnorm[None], dtype=torch.float32, device=device)

        faces = self.mesh.faces
        self.tri = torch.tensor(faces.astype(np.int32), device=device)  # int32 for nvdiffrast
        self.disk_vidx = self.tri[self.face_of_disk].long()             # [N,3] host-face verts

        # xyz normalization for the Fourier encoding, from the POST-tessellation verts.
        # ISOTROPIC (largest half-extent): a per-axis scale would warp the frequency content.
        verts = self.mesh.verts
        bb_lo, bb_hi = verts.min(0), verts.max(0)
        self.p_center = torch.tensor((bb_lo + bb_hi) / 2, dtype=torch.float32, device=device)
        self.p_scale = float(np.max(bb_hi - bb_lo) / 2 + P_SCALE_EPS)
        # A trainable log_amp (train_weight) supersedes the fixed buffer; see attach_params.
        self.amp = (None if (self._log_amp is None or self.train_weight)
                    else torch.tensor(np.exp(self._log_amp), dtype=torch.float32, device=device))
        self.dnorm = (torch.tensor(self.face_normal[self.disk2face], dtype=torch.float32,
                                   device=device) if self.normal_aware else None)
        return self

    # ------------------------------------------------------------------ parameters

    def attach_params(self) -> None:
        """Create the five trainable per-disk Parameters with their frozen inits."""
        if self.device is None:
            raise RuntimeError("call to(device) before attach_params()")
        dev = self.device
        sigma = self.scale

        # color is already clamped to COLOR_CLAMP, so the logit is finite (|.| <= ~6.9).
        dcol = self.color
        self.diffuse_logit = torch.nn.Parameter(
            torch.tensor(np.log(dcol / (1 - dcol)).astype(np.float32), device=dev)
        )
        # m = sigmoid(4) ~ 0.982 -> training starts equivalent to the un-gated additive model
        # and then carves out matte regions.
        self.refl_logit = torch.nn.Parameter(
            torch.full((self.N, 1), float(REFL_LOGIT_INIT), device=dev)
        )
        # softmax(log w) == w at init (the w sum to 1), so a disk starts exactly where it was
        # sampled and can only ever slide WITHIN its own host triangle. Lower clip only.
        bary0 = np.clip(np.stack([self.w0, self.w1, self.w2], 1), BARY_CLIP, None).astype(np.float32)
        self.bary_logit = torch.nn.Parameter(torch.tensor(np.log(bary0), device=dev))
        self.theta = torch.nn.Parameter(
            torch.full((self.N,), float(THETA_INIT), device=dev)
        )  # in-plane rotation, unbounded (no clamp, no wrap)
        self.log_scale = torch.nn.Parameter(
            torch.full((self.N, 2), math.log(sigma), device=dev)
        )  # both axes at the isotropic radius -> aniso branch == iso branch at step 0
        # Bounds are re-derived from sigma at load time, so they depend on n_disks + the mesh --
        # unless an explicit (merged) layout carries its own.
        self.s_lo = math.log(SCALE_LO_MULT * sigma)
        self.s_hi = math.log(SCALE_HI_MULT * sigma)
        if getattr(self, "_layout_bounds", None) is not None:
            self.s_lo, self.s_hi = self._layout_bounds
        if self.train_alpha:
            self.alpha_logit = torch.nn.Parameter(
                torch.full((self.N, 1), float(self.alpha_init), device=dev))
        if self.train_weight:
            # a = exp(log_amp) = 1 everywhere at init -> step 0 is exactly the unweighted PoU.
            la0 = (np.zeros(self.N, np.float32) if self._log_amp is None
                   else self._log_amp.astype(np.float32))
            self.log_amp = torch.nn.Parameter(torch.tensor(la0, device=dev))

    def param_groups(
        self, optim: OptimConfig, shader_params: list[torch.nn.Parameter]
    ) -> list[dict]:
        """Adam groups in the FROZEN order (constants.PARAM_GROUP_ORDER is the authority).

        The order matters because the LR schedule zips _base_lrs positionally with
        opt.param_groups; note refl_logit rides lr_diffuse and sits BETWEEN the shader and
        the geometry groups.
        """
        if self.diffuse_logit is None:
            raise RuntimeError("call attach_params() before param_groups()")
        groups: list[dict] = []
        for entry in PARAM_GROUP_ORDER:
            name, lr_name = entry.split("@")
            params = list(shader_params) if name == "shader" else [getattr(self, name)]
            groups.append(
                {"params": params, "lr": float(getattr(optim, lr_name)), "weight_decay": WEIGHT_DECAY}
            )
        if self.alpha_logit is not None:                   # appended after the frozen six
            groups.append({"params": [self.alpha_logit],
                           "lr": float(optim.lr_diffuse), "weight_decay": WEIGHT_DECAY})
        if self.log_amp is not None:                       # appended LAST: the frozen six keep
            groups.append({"params": [self.log_amp],        # their positions
                           "lr": float(self.lr_weight), "weight_decay": WEIGHT_DECAY})
        return groups

    # ------------------------------------------------------------------ adaptive layout

    def rebuild(self, disk2face: np.ndarray, bary: np.ndarray,
                params: dict[str, torch.Tensor]) -> None:
        """Swap in a new disk set mid-training (prune / split): CPU layout, kNN candidate
        table over the given centres, the per-disk GPU buffers and fresh Parameters built from
        `params` (name -> [N',...] tensor). The caller owns the optimizer surgery."""
        disk2face = np.asarray(disk2face, np.int64)
        bary = np.asarray(bary, np.float64)
        if len(disk2face) < self.kmax:
            raise ValueError(f"layout has {len(disk2face)} disks < kmax ({self.kmax})")
        self.N = int(len(disk2face))
        self.disk2face = disk2face
        self.w0, self.w1, self.w2 = bary[:, 0], bary[:, 1], bary[:, 2]
        fi = disk2face
        self.means = (self.w0[:, None] * self.v0[fi] + self.w1[:, None] * self.v1[fi]
                      + self.w2[:, None] * self.v2[fi]).astype(np.float32)
        self._gather_disk_frames()
        self._build_candidates(workers=-1)                # exact ties are irrelevant mid-training
        dev = self.device
        for gpu_attr, cpu_attr, dtype in self._GPU_BUFFERS:
            setattr(self, gpu_attr, torch.tensor(getattr(self, cpu_attr), dtype=dtype, device=dev))
        self.disk_vidx = self.tri[self.face_of_disk].long()
        if self.normal_aware:
            self.dnorm = torch.tensor(self.face_normal[self.disk2face], dtype=torch.float32,
                                      device=dev)
        for k, v in params.items():
            setattr(self, k, torch.nn.Parameter(v.detach().contiguous()))

    def layout_state(self) -> dict:
        """The explicit layout an adaptive field's checkpoint carries (read by set_layout).
        `bary` is the one the kNN table was built from, so eval reproduces the trained
        candidate sets exactly; the live centres are in bary_logit as usual."""
        out = {"disk2face": torch.from_numpy(self.disk2face.copy()),
               "bary": torch.from_numpy(np.stack([self.w0, self.w1, self.w2], 1)),
               "s_lo": float(self.s_lo), "s_hi": float(self.s_hi)}
        if self.log_amp is not None:
            out["log_amp"] = self.log_amp.detach().float().cpu()
        elif self.amp is not None:
            out["log_amp"] = torch.log(self.amp).cpu()
        return out

    # ------------------------------------------------------------------ checkpoint

    def state_dict(self) -> dict[str, torch.Tensor]:
        """The five source key names, on CPU (existing trained_field*.pt stay loadable)."""
        return {k: getattr(self, k).detach().cpu() for k in _CKPT_KEYS}

    def load_state_dict(self, sd: dict[str, torch.Tensor], *, strict: bool = True) -> None:
        with torch.no_grad():
            for k in _CKPT_KEYS:
                if k not in sd:
                    if strict:
                        raise KeyError(f"checkpoint is missing field key '{k}'")
                    continue
                dst = getattr(self, k)
                src = sd[k]
                if tuple(src.shape) != tuple(dst.shape):
                    raise ValueError(
                        f"field key '{k}' shape mismatch: checkpoint {tuple(src.shape)} vs "
                        f"live {tuple(dst.shape)} (n_disks/kmax must match the training config)"
                    )
                dst.copy_(src.to(dst.device))


def attach_face_opacity(field, mesh: Mesh, al, dev: str) -> None:
    """Fixed per-tessellated-face material opacity (alpha.mode=material)."""
    op = np.load(al.face_opacity).astype(np.float32)
    n_orig = int(mesh.face_orig.max()) + 1
    if len(op) != n_orig:
        raise SystemExit(f"[alpha] {al.face_opacity}: {len(op)} faces, mesh has {n_orig} originals")
    field.face_opacity = torch.tensor(op[mesh.face_orig], device=dev)
    field.fresnel_f0 = float(al.fresnel_f0)
    field.refract = bool(al.refract)
    if field.refract:
        from kanshader.render.raytrace import MeshTracer
        field.tracer = MeshTracer(torch.tensor(np.ascontiguousarray(mesh.verts, np.float32), device=dev),
                                  field.tri)
        field.ior = float(al.ior)
        field.max_bounces = int(al.max_bounces)
    print(f"[alpha] material opacity: {int((op < 0.999).sum()):,}/{len(op):,} original faces "
          f"semi-transparent (min {op.min():.2f}), Fresnel F0 {field.fresnel_f0}", flush=True)


def build_field(mesh: Mesh, cfg: Config, dev: str) -> DiskField:
    """DiskField(...).to(dev) then attach_params() -- the only way the field is constructed."""
    field = DiskField(
        mesh,
        n_disks=cfg.capacity.n_disks,
        kmax=cfg.capacity.kmax,
        albedo_path=cfg.paths.albedo,
    )
    al = getattr(cfg, "alpha", None)
    if al is not None and al.enabled and al.mode == "learned":
        field.train_alpha = True
        field.alpha_init = float(al.init_logit)
    ad = getattr(cfg, "adapt", None)
    if ad is not None:
        field.train_weight = bool(ad.weight)
        field.lr_weight = float(ad.lr_weight)
        field.adaptive = bool(ad.weight or ad.densify or ad.prune)
    field.to(dev)
    field.attach_params()
    if al is not None and al.enabled and al.mode == "material":
        attach_face_opacity(field, mesh, al, dev)
    print(
        f"[field] {field.N:,} disks, kmax={field.kmax}, spacing={field.spacing:.6f}, "
        f"sigma={field.scale:.6f}, sig2={field.sig2:.3e}",
        flush=True,
    )
    return field
