"""Frozen structural definition of the KAN deferred-shader method.

THE TWO-LAYER CONFIG SPLIT
--------------------------
This repository deliberately splits its configuration in two:

  * THIS FILE -- structural constants. Every on/off branch of the method, the
    tessellation and vertex-normal policies, the exact network architecture, the
    environment-map and allocator rules, the optimizer/loss/metric definitions,
    the render conventions and the artifact names. These are NOT configurable,
    because changing any of them changes what the method IS and invalidates both
    the reported numbers and every existing checkpoint. Each constant carries a
    one-line comment saying why it is frozen.

  * ``configs/default.yaml`` (loaded by :mod:`kanshader.config`) -- tunable
    NUMBERS and per-scene PATHS only: capacity, env-map sizes, step counts,
    learning rates, evaluation knobs.

If you find yourself wanting to promote something out of this file into the
YAML, that is a signal that you are proposing a *different method*, not a
different run. Say so explicitly and re-run the regression suite.

This module imports only ``math``, ``hashlib`` and ``numpy`` on purpose: it must
stay torch-free so that the CLI can set ``CUDA_VISIBLE_DEVICES`` before CUDA is
ever initialized, and so that importing constants has no GPU side effects.

Many entries below are documentation-only strings (``*_RULE``, ``*_CONVENTION``,
``*_FORM``). They exist because the corresponding math is a hand-port of a
specific source expression, and a prose statement of that expression next to the
numbers is the cheapest defence against a plausible-looking rewrite.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

# =============================================================================
# 1. Mesh front end: tessellation
# =============================================================================

TESSELLATE: bool = True
"""Unconditional. The per-face centroid kNN gather is only valid when a face is
small relative to disk spacing; without it big-triangle interiors are
under-covered (chair: 78% of surface area) and every reported number changes."""

MAX_FACE_SIGMA: float = 3.0
"""max_edge = 3.0 * disk spacing is the tessellation policy every published
result was trained with; changing it changes face counts, face_orig, the rng(0)
disk sampling and PSNR."""

SUBDIV_MAX_ITER: int = 12
"""Iteration cap of the selective 1->4 loop, verified sufficient on the shipped
meshes (0 violating faces on toaster); a different cap yields a different mesh
on pathological inputs."""

SUBDIV_SPLIT_STRICT: bool = True
"""Split test is ``longest_edge > max_edge`` (STRICT), with edge lengths in
float64. A >= test, or float32 edge lengths, would split a different (boundary)
set of faces."""

SUBDIV_CHILD_ORDER: tuple = (
    (0, "ab", "ca"),
    ("ab", 1, "bc"),
    ("ca", "bc", 2),
    ("ab", "bc", "ca"),
)
"""Children of a split face, expanded IN PLACE in face order. Face ORDER seeds
the area-weighted rng(0) disk sampling and indexes face_orig -> CoACD parts; any
reordering silently changes the whole field and mis-aligns the partgraphs."""

SUBDIV_MIDPOINT_KEY_SORTED: bool = True
"""Midpoint cache key is ``(min(a, b), max(a, b))``, a fresh dict per iteration.
Neighbouring faces must share the inserted midpoint vertex or the mesh cracks."""

MIDPOINT_ATTR_RULE: str = (
    "arithmetic mean of the two endpoint values for pos/uv/normal/vcol, "
    "accumulated in float64"
)
"""Linear (barycentric) averaging is what makes the intentional T-junctions
crack-free in geometry AND in shading; any weighted or renormalized variant
reintroduces seams."""

KEEP_T_JUNCTIONS: bool = True
"""Selective 1->4 leaves T-junctions. They are harmless (the midpoint is
collinear and its attributes equal the neighbour's linear interpolation), and
'fixing' them with conforming subdivision would change face count, face order
and face_orig."""

# =============================================================================
# 2. Mesh front end: welding and vertex normals
# =============================================================================

WELD_ALWAYS: bool = True
"""Attribute-exact welding is render-invariant and idempotent, and it makes
training on an unwelded triangle soup (car.ply: 417,228 verts = 3 x 139,076,
17% unique) impossible by accident."""

WELD_KEY_EXACT: bool = True
"""Weld key = concat(pos_f64, uv_f64?, normal_f64?, vcol_f64?), UNROUNDED. An
exact key is pure duplicate removal: it cannot shift a position, cannot merge
corners that disagree on uv or normal, and is a verified bit-exact no-op on the
shipped meshes (toaster 11192 -> 11192, car_welded 77460 -> 77460)."""

WELD_PRESERVES_FACE_COUNT_AND_ORDER: bool = True
"""The CoACD partgraphs and adaptive_env.npy are keyed positionally by the
post-fan-triangulation face array; dropping or reordering any face orphans them
silently."""

AUTHORED_NORMALS_WIN: bool = True
"""Bake vertex normals only when the PLY ships no nx/ny/nz. Authored normals
encode intentional hard creases (drums 78,076 / lego 61,523 / mic 13,096
disagreeing coincident positions); a smooth bake would destroy them."""

NORMAL_BAKE_ANGLE_WEIGHTED: bool = True
"""Weight each face normal by the interior ANGLE at the corner, not by area.
Angle weighting is what DCC smooth shading means and what both the reported
fallback and the offline car re-export used; area weighting biases toward large
facets."""

NORMAL_WELD_DECIMALS: int = 5
"""``np.round(verts, 5)`` position groups, BAKE ONLY. The exact grouping
tolerance used by the fix that produced car_welded.ply (+4.44 dB on car); a
different tolerance changes which copies share a normal, hence the reflections."""

NORMAL_BAKE_BEFORE_TESSELLATION: bool = True
"""Order: load -> weld -> bake-if-missing -> tessellate -> normalize. The
reported runs baked offline on the ORIGINAL topology and carried the result
through tessellation as midpoint averages; baking after subdivision gives
different angle weights and is NOT equivalent."""

NORMALIZE_NORMALS_AFTER_TESSELLATION_ONLY: bool = True
"""``n / max(|n|, NORMAL_EPS)``, once, post-subdivision. Shipped authored normals
are non-unit (toaster 1.542233-1.542234, teapot 4.4628, helmet 1.0687-1.1302), so
midpoint averaging is length-weighted; normalizing earlier changes every
interpolated normal and every reflection direction."""

NORMAL_EPS: float = 1e-12
"""The exact guard used in every normalization in the source. It lets degenerate
normals stay (0,0,0) rather than exploding, which is the behaviour the trained
checkpoints were fit under."""

ANALYTIC_NORMALS: bool = False
"""Removed. ``normalize(vert - centroid)`` is a sphere-only diagnostic and not
part of the method. NOTE: this costs the Ref-NeRF `ball` scene 1.2-2.2 dB versus
its published figure -- see the README caveat."""

OUTPUT_DTYPES: str = (
    "verts/uv/normals/vcol float32; faces/face_orig int64; "
    "raster triangles int32; candidate table int64"
)
"""Matches the post-tessellation casts, nvdiffrast's int32 triangle requirement
and the Triton kernels' int64 index assertion; float64 verts would shift face
areas and thus the rng(0) disk sampling."""

MESH_BBOX_DIAG_WARN_RANGE: tuple = (0.1, 100.0)
"""The 1e-5 bake rounding is an ABSOLUTE tolerance; outside this bbox-diagonal
range it silently under- or over-welds, so warn (non-numeric guard)."""

# =============================================================================
# 3. Disk field: sampling, frames, bandwidth
# =============================================================================

DISK_SAMPLING_SEED: int = 0
"""``np.random.default_rng(0)``, consumed choice -> random -> random, never
hoisted or reused. The entire 1M-disk field is this RNG stream; any change
reshuffles every disk and invalidates every reported number and checkpoint."""

DISK_SAMPLING_AREA_WEIGHTED_WITH_REPLACEMENT: bool = True
"""``rng.choice(F, size=N, p=area / area.sum())``. Duplicate host faces are
expected and correct; sampling without replacement is a different density
model."""

BARYCENTRIC_SQRT_TRICK: str = "s = sqrt(r1); (w0, w1, w2) = (1 - s, s * (1 - r2), s * r2), float64"
"""Exactly uniform in the triangle, and the exact arithmetic the reported field
was built with; the weights stay float64 into means and the bary_logit log."""

FACE_FRAME_EDGE_ALIGNED: bool = True
"""t1 = normalize(v1 - v0); t2 = cross(face_normal, t1), NOT renormalized. The
disk's 2D Gaussian lives in the flat face plane on an edge-aligned frame; an
arbitrary or renormalized frame changes theta's meaning and every trained
rotation."""

SIGMA_MULT: float = 1.0
"""sigma = spacing * 1.0, spacing = sqrt(post-subdiv area.sum() / N) in float32.
Sets the PoU bandwidth (disks exactly touching) -- the method's spatial band
limit, not a tuning knob; it also sets sig2, s_lo/s_hi and log_scale's init."""

SIG2_RULE: str = "sig2 = 2 * sigma * sigma"
"""Numerical anchor: at init s == sigma, so the frozen aniso form
0.5 * ((dt / s) ** 2) equals the iso form dt**2 / sig2 exactly -- step 0 is
identical either way."""

SCALE_LO_MULT: float = 0.25
"""s_lo = log(0.25 * sigma). Lower bound of the trainable anisotropic radius;
collapsing further turns disks into spikes. The clamp lives INSIDE autograd, so
its hard zero gradient at the bound is part of the trained dynamics."""

SCALE_HI_MULT: float = 4.0
"""s_hi = log(4 * sigma). Upper bound; widening lets disks blur across creases."""

TRAIN_GEOM: bool = True
"""Aniso PoU branch always taken. On-surface pose training (barycentric centre +
in-plane rotation + anisotropic scale) is a confirmed win and part of the method;
the iso branch survives only in the kernel as the numerical anchor."""

CAND_QUERY_CENTROID: bool = True
"""``cKDTree(means).query(face_centroid, k=kmax)``, one query per face. The
candidate table is per-FACE, which is what makes the gather cheap and why
tessellation is mandatory; the vertex-fan alternative measured PSNR-neutral and
is deleted."""

CAND_KDTREE_WORKERS: int = 1
"""scipy default, as in the source. ``workers=-1`` is numerically identical for
distinct distances but can reorder exact ties; kept at 1 so the port has no
undeclared deviation (this is the startup bottleneck -- see README)."""

CAND_DTYPE: str = "torch.int64, contiguous (asserted in both fused Functions)"
"""The Triton kernels compute byte offsets as idx*C / idx*3 with the loaded index
dtype; int32 silently overflows past 2**31 elements."""

COLOR_CLAMP: tuple = (1e-3, 1.0 - 1e-3)
"""Applied to the per-disk colour BEFORE the logit. Makes diffuse_logit finite
(bounded to +-6.9); removing it yields inf at pure black/white texels."""

VCOL_AUTOSCALE_THRESHOLD: float = 1.0 + 1e-6
"""If ``vcol.max() > this``: divide by 255, applied AFTER subdivision.
Distinguishes 0-255 (uint8, or the float 0-255 that midpoint averaging produces)
from already-normalized floats; a wrong branch is a 255x colour error."""

ALBEDO_SAMPLING: str = (
    "nearest texel, v flipped (row 0 = top), integer truncation: "
    "px = clip(int(clip(u,0,1) * (Wt-1)), 0, Wt-1); "
    "py = clip(int((1 - clip(v,0,1)) * (Ht-1)), 0, Ht-1)"
)
"""Bilinear sampling, or an un-flipped v, would resample the whole albedo
warm-start differently."""

ALBEDO_ASSUMED_8BIT: bool = True
"""``imread(...)[..., :3].astype(float32) / 255.0``. A 16-bit or float texture
would be ~257x too large and clamp to white; the port asserts dtype == uint8
instead of failing silently."""

BARY_CLIP: float = 1e-6
"""Lower clip only, applied before the log. Guards log(0) for disks sampled on an
edge/corner while keeping ``softmax(log w) == w`` at init, so a disk starts
exactly where it was sampled."""

THETA_INIT: float = 0.0
"""The trainable pose must start exactly at the sampled isotropic disk;
unbounded thereafter (no clamp, no wrap)."""

LOG_SCALE_INIT_RULE: str = "log(sigma) on both axes"
"""Same reason as THETA_INIT: step 0 must be the isotropic disk, which is what
makes the aniso PoU branch identical to the iso one."""

REFL_LOGIT_INIT: float = 4.0
"""m = sigmoid(4) = 0.9820137900379085. Training must start numerically
equivalent to the un-gated additive model and then carve out matte regions; a
different init changes the optimization trajectory, not just the first image."""

REFL_LR_FOLLOWS_DIFFUSE: bool = True
"""refl_logit rides ``optim.lr_diffuse``, not ``optim.lr_neural`` -- verbatim
from the source. Giving it the shader lr would be a 10x change on a per-disk
parameter."""

EXTRA_FEATURES: int = 0
"""The per-disk descriptor is hard None; the s1 input is pe only. Disks carry
only diffuse + material; all view dependence comes from the shader and the env
map. Freezing this removes the desc concat from s1."""

TRAIN_OPACITY: bool = False
"""HAS_OP removed from the kernels. A null result -- the mesh already defines the
silhouette -- and a uniform init cancels in the PoU anyway."""

USE_SG: bool = False
"""The SG per-disk lobes are the ablation alternative, not the method; stacking
them fragments smooth reflections."""

P_SCALE_RULE: str = (
    "p_center = (bb_lo + bb_hi) / 2 (float32 tensor); "
    "p_scale = float(max(bb_hi - bb_lo) / 2 + 1e-6), from POST-tessellation verts"
)
"""Fixes the input domain of the Fourier encoding baked into the trained first
layer; per-axis normalization would warp the frequency content."""

P_SCALE_EPS: float = 1e-6
"""Avoids a zero divide on a degenerate (flat) mesh."""

# =============================================================================
# 4. Camera, projection and rasterization conventions
# =============================================================================

CAM_NEAR: float = 0.1
"""Near plane of the training/eval projection. It changes z-buffer precision and
coplanar-face tie-breaking, so it changes rendered geometry. The viewer's 0.01 is
dead."""

CAM_FAR: float = 50.0
"""Far plane; same reason as CAM_NEAR. The viewer's 100.0 is dead."""

FOCAL_FROM_FOV: str = "fx = fy = 0.5 * W / tan(0.5 * camera_angle_x)"
"""Horizontal FOV, square pixels, focal from WIDTH only; deriving fy from H would
change every number on non-square images (the port warns if H != W)."""

PRINCIPAL_POINT: str = "(W / 2, H / 2), no half-pixel offset"
"""Matches the NeRF-synthetic convention the poses were generated with."""

PROJ_MATRIX_RULE: str = (
    "P[0,0]=2fx/W; P[0,2]=2cx/W-1; P[1,1]=-2fy/H; P[1,2]=1-2cy/H; "
    "P[2,2]=(f+n)/(f-n); P[2,3]=-2fn/(f-n); P[3,2]=+1.0; P[3,3]=0"
)
"""P[3,2]=+1 makes the camera look down +z (OpenCV frame) and P[1,1]<0 maps row 0
to ndc_y=+1; together with FLIP_YZ and the final flip(0) these three negations
define the whole convention. Any half-fix renders black or mirrored."""

FLIP_YZ: np.ndarray = np.diag([1.0, -1.0, -1.0, 1.0])
"""Blender/OpenGL -> OpenCV camera basis change, applied as ``c2w @ FLIP_YZ``. It
MUST be a right multiplication so the eye translation is untouched."""
FLIP_YZ.flags.writeable = False   # frozen: a stray in-place edit would flip every camera

W2C_PRECISION: str = (
    "np.linalg.inv(c2w) in float64 on the CPU every call, then cast to float32; "
    "clip via two separate matmuls (world->cam, cam->clip)"
)
"""Reference numerics of the clip transform; caching a float32 MVP or pre-folding
it is visibly different at large scene scale."""

RASTER_CONTEXT: str = "nvdiffrast.torch.RasterizeCudaContext(), constructed once per process"
"""The CUDA rasterizer (not OpenGL) produced every reported result; it has
different edge/tie-break behaviour and needs no display."""

FRAGMENT_EXTRACTION: str = (
    "t = rast[0,...,3].long(); cov = t > 0; fid = (t - 1).clamp(min=0)[cov]; "
    "pc = interp(verts)[0][cov]"
)
"""triangle_id is 1-based with 0 = background; boolean-mask indexing flattens
row-major, and every downstream [Ncov,*] tensor plus the capture mask share that
ordering."""

RASTER_FACE_SPACE_IS_SUBDIVIDED: bool = True
"""``orig_of_sub`` is always None; face_orig is NEVER used in the raster path.
face_cand and env.face_envw are built on the subdivided faces, so remapping
through face_orig at render time would mis-index both."""

NORMAL_SOURCE_AT_RENDER: str = (
    "dr.interpolate(vn_t [1,V,3]) then per-fragment Fn.normalize; "
    "no viewer-facing sign fix"
)
"""Back-facing fragments keep a negative n.v and the shader sees ndv < 0;
flipping backface normals would change the trained appearance."""

VIEW_DIR_CONVENTION: str = (
    "view = normalize(eye - pc) (outgoing); omega_r = 2*(n.view)*n - view; "
    "ndv = n.view UNCLAMPED"
)
"""Sign conventions the trained IDE and env sampling depend on; an inward view
dir mirrors every reflection."""

ANTIALIAS_ALWAYS_ON: bool = True
"""``dr.antialias(img[None], rast, clip[None], tri)`` after the bg composite,
every frame with coverage. Analytic silhouette AA is part of the forward model
(and the only gradient path to vertex positions); it is applied IN ADDITION TO
SSAA."""

EMPTY_COVERAGE_EARLY_OUT: bool = True
"""Skip antialias and return the constant background (gradient-free). An
off-screen camera must not crash, and a flat bg image is the source's behaviour
for such frames."""

COMPOSITE_ORDER: str = (
    "fill bg at (H*ss, W*ss) -> img[cov] = col -> antialias -> box downsample "
    "-> flip(0) -> clamp(0,1)"
)
"""Load-bearing: SSAA edge pixels are a mix of AA'd object colour and the bg
fill, and the single flip at the very end is the only place orientation is
reconciled with the GT PNGs."""

SSAA_FILTER: str = "box"
"""``Fn.avg_pool2d(img.permute(2,0,1)[None], ss)``, kernel = stride = ss. The
reported SSAA2 numbers use the exact box reconstruction; gaussian/blackman/
bilinear are experimental alternatives that change the image."""

SSAA_NO_DOWN: bool = False
"""Output is always downsampled to native H, W; the no-downsample path existed
only for benchmarking."""

SSAA_BILINEAR: bool = False
"""Same: the antialiased-bilinear downsample path existed only for
benchmarking."""

OUTPUT_CLAMP: tuple = (0.0, 1.0)
"""Applied inside ``render()``, not in the loss. Part of the trained forward: it
zeroes gradients for saturated pixels, which is what the deleted 'clamp'
diagnostic mode existed to visualize."""

# =============================================================================
# 5. Partition-of-unity gather and the fused Triton kernels
# =============================================================================

WSUM_CLAMP: float = 1e-8
"""``w.sum(1, keepdim=True).clamp(min=...)``. The only guard against an all-zero
PoU (a fragment with no nearby disk); the exact floor affects silhouette-adjacent
pixels."""

POU_NORMALIZATION_OUTSIDE_KERNEL: bool = True
"""pou_weights/blend return UNNORMALIZED sums; the caller divides by wsum.
Reference numerics -- folding the division into the kernel changes rounding and
the 1e-8 floor behaviour."""

POU_ANISO: bool = True
"""The anisotropic branch is always taken (see TRAIN_GEOM); the isotropic branch
survives in the kernel purely as the numerical anchor and the test's second
branch."""

POU_ANISO_FORM: str = (
    "q = 0.5*((dt1*is1)^2 + (dt2*is2)^2); iso fallback q = (dt1^2 + dt2^2)/sig2; "
    "w = exp(-q); no truncation, no distance cutoff"
)
"""Every one of the kmax candidates contributes; a cutoff or a normalized kernel
is a different method."""

DISK_ROTATION_FORM: str = (
    "t1e = cos(theta)*t1 + sin(theta)*t2 ; t2e = -sin(theta)*t1 + cos(theta)*t2"
)
"""Note the sign placement; swapping it mirrors every trained in-plane rotation."""

DISK_CENTRE_FORM: str = "b = softmax(bary_logit, dim=1); cen = (b[...,None] * verts[disk_vidx]).sum(1)"
"""Keeps the disk welded to the surface and lets its image gradient flow to the 3
face vertices; ``softmax(log w) == w`` at init."""

DIFFUSE_BLEND_CONVENTION: str = "sigmoid BEFORE the blend: diff = blend(w, cand, sigmoid(diffuse_logit)) / wsum"
"""Opposite convention to the material gate -- do NOT make them consistent."""

MATERIAL_GATE_CONVENTION: str = "sigmoid AFTER the blend: m = sigmoid(blend(w, cand, refl_logit) / wsum)"
"""Blending the logits and then squashing is a different function from blending
sigmoids, and the difference is largest exactly at material boundaries -- where
the inspectability claim lives."""

DIFF_CLAMP_LO: float = 1e-4
"""Lower bound inside ``torch.logit(diff.clamp(...))``; bounds the additive base
at -9.21. A different clamp shifts every pixel's pre-sigmoid argument."""

DIFF_CLAMP_HI: float = 1.0 - 1e-4
"""Upper bound inside ``torch.logit(diff.clamp(...))``; bounds the base at
+9.21."""

COLOR_COMPOSITION: str = (
    "col = sigmoid(logit(diff.clamp(1e-4, 1-1e-4)) + m * tint * head_rgb(fused))"
)
"""The explicit-material gated logit-space blend IS the method; tint multiplies
the head BEFORE the gate."""

FUSED_DEFAULT: bool = True
"""Triton kernels by default; ``KANSHADER_EAGER_POU=1`` selects the eager
reference. The source hardcoded fused_ops(True), so every reported number is the
Triton numerics; the eager path exists as the gradcheck oracle and the
bit-exact-repro fallback."""

POU_BLOCK_F: int = 128
"""``grid = (triton.cdiv(Ncov, 128),)`` for both PoU kernels; the backward's
register-accumulated grad_pc tile is sized by it."""

BLEND_BLOCK_F_BUDGET: int = 8192
"""``BLOCK_F = max(32, min(256, 8192 // BLOCK_C))`` keeps the register tile at
~8192 elements and fixes the fp accumulation order of the blend forward."""

BLEND_BLOCK_F_MIN: int = 32
"""Lower clamp of the blend fragment-block heuristic."""

BLEND_BLOCK_F_MAX: int = 256
"""Upper clamp of the blend fragment-block heuristic."""

BLEND_MAX_CHANNELS: int = 1024
"""``BLOCK_C = triton.next_power_of_2(C)`` makes the channel dim a SINGLE tile,
so C must fit; assert rather than silently produce garbage."""

BLEND_TILING: str = (
    "BLOCK_C = triton.next_power_of_2(C); BLOCK_F = max(32, min(256, 8192 // BLOCK_C))"
)
"""Stated once so the two halves of the heuristic cannot drift apart."""

FUSED_GRAD_INIT: str = (
    "grad_pc via torch.empty_like (fully written); "
    "every atomic-scatter target via torch.zeros_like"
)
"""The asymmetry is intentional: grad_pc is register-accumulated so empty_like is
correct and cheaper, while an unzeroed atomic target accumulates garbage."""

EMPTY_BATCH_GUARD: bool = True
"""``if F_ > 0`` around every kernel launch; outputs/grads are still allocated. A
zero-size Triton grid is an error, and autograd needs correctly-shaped (possibly
empty) outputs for cameras that miss the mesh."""

# =============================================================================
# 6. Shader architecture (checkpoint shapes -- never edit without a re-train)
# =============================================================================

WIDTH: int = 128
"""Hidden width of every KAN block, of env_mlp's output and of the head inputs;
it is the checkpoint shape."""

S1_LAYERS: int = 2
"""Depth of the xyz/Fourier stage. Architecture."""

S2_LAYERS: int = 2
"""Depth of the normal stage. This was a LITERAL 2 in the source (never
configurable) -- recorded so nobody re-derives it from s1_layers."""

S3_LAYERS: int = 2
"""Depth of the IDE/view stage. Architecture."""

PE_FREQS: int = 6
"""Fourier frequency count on xyz. Sets the spatial band limit AND the s1 input
width baked into the trained first layer."""

PE_DIM: int = 3 + 6 * PE_FREQS       # 39
"""Derived; stated so the s1 input dim exists in exactly one place."""

SH_DEG: int = 4
"""SH degree of the normal encoding; pins s2 input = 128 + 25 = 153 and selects
the hardcoded (non-recurrence) sh_basis path."""

SHN_DIM: int = (SH_DEG + 1) ** 2     # 25
"""Derived from SH_DEG."""

IDE_DEG: int = 4
"""Degree of the integrated directional encoding of the reflection dir; pins
s3 input = 128 + 25 + 1 = 154 and the ide_l buffer length, and sets the maximum
specular sharpness expressible."""

IDE_DIM: int = (IDE_DEG + 1) ** 2    # 25
"""Derived from IDE_DEG."""

S1_IN: int = PE_DIM                          # 39
"""s1 input width (desc is frozen out, see EXTRA_FEATURES)."""

S2_IN: int = WIDTH + SHN_DIM                 # 153
"""s2 input width (tokens are frozen out, see TOK_DIM)."""

S3_IN: int = WIDTH + IDE_DIM + 1             # 154
"""s3 input width; the +1 is n.v. Concat order is exactly [h(128), ide(25), ndotv(1)]."""

STAGE_INPUT_DIMS: str = (
    "s1 39->128->128; s2 153->128->128; s3 154->128->128; "
    "env_mlp (128+channels)->128->128; head_rough 128->1; head_tint 128->3; head_rgb 128->3"
)
"""Stated once so the four concat widths cannot drift."""

SH_MAX_DEG: int = 4
"""``sh_basis`` raises ValueError above this (the general recurrence is deleted).
Both live degrees are 4, so the recurrence path was unreachable; and the deg-4
block's (7*zz-1) terms deliberately differ from textbook real SH -- 'correcting'
them invalidates the trained weights."""

KAN_GRIDS: int = 8
"""Number of Gaussian RBF bumps per input feature; also sets each Linear's fan_in
(din * 8) and hence the default init scale and the memory footprint."""

KAN_GMIN: float = -2.0
"""Lower end of the fixed RBF grid, paired with the LayerNorm that maps inputs
into this range. Shifting it moves every basis function."""

KAN_GMAX: float = 2.0
"""Upper end of the fixed RBF grid."""

KAN_H: float = (KAN_GMAX - KAN_GMIN) / (KAN_GRIDS - 1)   # 4/7 = 0.5714285714285714
"""DERIVED, never typed independently. RBF width in
``phi = exp(-((x - grid) / h) ** 2)``. Treating h as a variance, or typing it by
hand, silently widens every activation."""

KAN_RBF_HALF_EXPONENT: bool = False
"""``phi = exp(-((x - grid)/h)**2)``, with NO 1/2 factor. The single
highest-fidelity trap in the port: adding a 1/2 does not crash but changes the
meaning of every trained weight."""

KAN_GRID_FASTEST_VARYING: bool = True
"""``phi.flatten(-2)`` => layout [feat0_g0..feat0_g7, feat1_g0, ...]. The trained
Linear weight columns assume this interleaving; building the basis as
[grids, din] transposes the learned mapping."""

KAN_LN_EPS: float = 1e-5
"""``nn.LayerNorm(din)`` defaults, elementwise_affine=True (weight 1, bias 0).
The per-layer LayerNorm is functional, not cosmetic: it maps inputs into the
fixed [-2, 2] RBF grid. Removing it or sharing one across a block changes
everything."""

KAN_BUFFER_AND_SUBMODULE_NAMES: tuple = ("grid", "ln", "lin")
"""state_dict key compatibility with the existing trained checkpoints."""

USE_KAN: bool = True
"""s1/s2/s3 are FastKAN; heads and env_mlp stay Linear. The single largest
reflective-scene win (toaster no-SG KAN 27.21 vs SG-MLP 24.66); the ReLU-MLP
variant is a different method."""

ENV_MLP_LAYERS: int = 2
"""Linear+ReLU x2. The env fusion MLP deliberately stays a ReLU MLP even in KAN
mode; making it a KAN layer is an untested architecture."""

ENV_MLP_IS_RELU_NOT_KAN: bool = True
"""``Sequential(Linear, ReLU, Linear, ReLU)``, default init, TRAILING ReLU kept.
The reported KAN result replaced only the staged blocks; the trailing ReLU
(non-negative feature into head_rgb) is load-bearing and must not be 'cleaned
up'."""

ENV_FUSION_POINT: str = "after s3, before head_rgb: h = env_mlp(cat([h, env_feat], -1))"
"""The env feature never touches s1/s2/s3 and is never folded into the IDE; the
concat order [material, env] is load-bearing."""

ROUGH_TINT_FROM_STAGE2: bool = True
"""rough/tint are read off the s2 latent, BEFORE s3 overwrites h. A 'cleanup'
that computes the heads after s3 silently makes roughness/tint view-conditioned
instead of normal-conditioned, with plausible-looking results."""

ROUGH_FLOOR: float = 1e-3
"""``rough = softplus(head_rough(h)) + 1e-3``. Prevents kappa = 1/rough from
diverging and the IDE attenuation from becoming a hard mirror."""

IDE_ATTENUATION: str = (
    "exp(-ide_l * (ide_l + 1) * 0.5 * rough), "
    "ide_l = [0, 1,1,1, 2x5, 3x7, 4x9] float32"
)
"""Ref-NeRF's vMF per-degree attenuation with kappa = 1/rough; the l=0 row is
exactly 1 (unattenuated DC)."""

OMEGA_R_NOT_RENORMALIZED_IN_MLP: bool = True
"""omega_r is unit by construction from a unit n and a unit view; adding a
normalize inside the shader changes gradients slightly."""

USE_TINT: bool = True
"""``spec = tint * head_rgb``, tint = sigmoid(head_tint) in (0,1). The Ref-NeRF
specular-colour cap; turning it off is a different specular parameterization."""

HEAD_RGB_ZERO_INIT: bool = True
"""``nn.init.zeros_`` on both weight and bias. Specular is exactly 0 at step 0 so
training begins as pure PoU diffuse; default init destabilizes early training.
Pairs with REFL_LOGIT_INIT = 4.0."""

EXPLICIT_MATERIAL: bool = True
"""The per-disk reflectivity gate is a defining component and the only thing that
makes m inspectable."""

SHADER_CHUNK: int = 500_000
"""Fragments per shader call. Frozen for memory safety, not tuning: at Ncov = 4M
the s3 KAN activation alone is 4M * 154 * 8 * 4B = 19.7 GB. Per-fragment
independence makes chunking numerically exact."""

ANCHOR_XYZ: bool = False
"""Dead branch: the shader is queried at the exact rasterized hit point pc.
Feeding the gathered anchor mean is a spatial-granularity ablation."""

TOK_DIM: int = 0
"""Directional-token attention is deleted; this constant exists only to document
that s2 input is 153."""

GATE_DIM: int = 0
"""``head_gate`` is never constructed; the token env gate is deleted."""

# =============================================================================
# 7. Environment map: table, soft borders, adaptive allocation
# =============================================================================

ENV_W_OVER_H: int = 2
"""W = 2 * res. Lat-long parameterisation: longitude spans 2pi, latitude pi; any
other aspect changes the angular sampling density."""

ENV_TABLE_INIT_STD: float = 0.1
"""``env_table = 0.1 * torch.randn(max_maps, channels, res, 2*res)`` on CPU inside
__init__. Sets the initial scale of the latent env features; with the zero-init
head_rgb it is what makes specular start at ~0 and grow smoothly. Lazy allocation
would change the RNG stream and the soft-weight shape."""

ENV_TABLE_PREALLOCATED: bool = True
"""All MAX_MAPS maps exist from step 0 even though only one is routed. The
parameter count, the RNG consumption and grow()'s warm-start-from-parent all
depend on it; unused columns get weight exactly 0.0 and thus exactly zero
gradient."""

ENV_UV_CONVENTION: str = (
    "r = normalize(omega_r); u = atan2(r_z, r_x)/pi; v = clamp(r_y, -1, 1); "
    "grid = stack([u, v], -1)"
)
"""y-up world convention baked into every trained env table. Note v is linear in
sin(elevation), not in the angle, and the soft path DOES renormalize r (the dead
single-map fallback did not)."""

ENV_GRID_MODE: str = "bilinear"
"""Bilinear sets the effective band limit of the 64x128 table."""

ENV_GRID_ALIGN_CORNERS: bool = True
"""Fixes where u, v = +-1 land on texel centres; flipping it shifts the whole
learned map by half a texel and invalidates trained checkpoints."""

ENV_GRID_PADDING_MODE: str = "border"
"""Longitude does NOT wrap -- a known physical inaccuracy of the trained maps
that must NOT be 'fixed' to circular padding."""

ENV_LOOKUP_SAMPLES_ALL_MAPS: bool = True
"""K bilinear reads per fragment, no masking on zero weights. The blend of
exactly-zero-weight maps is what makes unused slices receive exactly zero
gradient; a gather/mask 'optimisation' must be proven bit-identical."""

ENV_SOFT: bool = True
"""Hard per-region routing is removed entirely. Hard routing leaves a visible
seam at region borders; soft borders are the kept fix. Never expose a switch
back."""

ENV_HARD_ROUTING: bool = False
"""Recorded explicitly so the deleted branch cannot be reintroduced as an
'option'."""

ENV_SOFT_WEIGHT_FORMULA: str = (
    "w_k = softmax_k(-d_k / tau) computed ONCE per assignment on the CPU in numpy "
    "float32; d_k = distance from the face centroid to the nearest centroid of a "
    "face assigned to map k (cKDTree, workers=-1); row max subtracted before exp"
)
"""The exact definition of the region blend; a per-fragment or geodesic distance,
or a different kernel, is a different method. At a two-region border both weights
are exactly 0.5 regardless of tau."""

ENV_SOFT_UNUSED_MAP_DISTANCE: float = 1e9
"""Sentinel that makes preallocated-but-unassigned columns weigh exactly 0.0 in
float32, hence exactly zero gradient and zero Adam update even at eps=1e-15."""

ENV_SOFT_TAU_FLOOR: float = 1e-6
"""``tau = max(1e-6, soft_tau * ||verts.max(0) - verts.min(0)||)``. tau is in
WORLD units and scales with the scene; the floor guards a degenerate zero-extent
mesh."""

ENV_SOFT_KDTREE_WORKERS: int = -1
"""Explicit in the source for the soft-weight query (unlike the field's candidate
query, which stays at 1 -- see CAND_KDTREE_WORKERS)."""

ENV_SOFT_CENTROIDS_ON_SUBDIVIDED_MESH: bool = True
"""``mesh.verts[mesh.faces].mean(1).astype(float32)`` AFTER tessellation.
face_envw is indexed by the rasterizer's subdivided face id; mixing the three
index spaces (original face / subdivided face / CoACD part) degrades quality
silently instead of crashing."""

ENV_NEW_MAP_FROM_PARENT: bool = True
"""A grown map is warm-started from its PARENT map, not from map 0 and not from a
fresh random init."""

ENV_NEW_MAP_INIT: str = (
    "full copy of the PARENT map [C,H,W] under no_grad; optimizer state left at zero"
)
"""Warm-starting from the parent makes an allocation a smooth refinement instead
of a loss spike; copying map 0 or re-randomising changes the trajectory, and
copying Adam moments would too."""

ENV_GROW_HOT_STRICT: bool = True
"""The hot test is a STRICT ``dens > dens[inmap].mean()``."""

ENV_GROW_HOT_CRITERION: str = (
    "per parent map e in range(n): inmap = seen & (part_env == e); "
    "skip if inmap.sum() < 2; hot |= inmap & (dens > dens[inmap].mean())"
)
"""The exact recursive criterion of the reported allocator: any existing map can
be split again, and the parent always retains at least one part. Swapping mean
for median/quantile reallocates differently."""

ENV_GROW_RANK_BY_TOTAL_MASS: bool = True
"""Components are ranked by ``psum[comp].sum()``, first-found wins ties; the
fallback picks argmax DENSITY. dens (mean per-disk error) drives the hot
threshold and the fallback, psum (total error mass) ranks candidate components;
conflating them changes which region is carved."""

ENV_GROW_MIN_PARTS_PER_MAP: int = 2
"""A single-part map cannot be split further; this is the guard that makes the
recursion terminate."""

ENV_GROW_ERROR_STAGE: str = (
    "full-model render over the WHOLE train set; per-fragment L1 SUMMED over RGB; "
    "PoU-weight-normalised scatter to disks; mean per disk"
)
"""The allocator's only input. The E0/E1 decomposition and any per-view
subsampling would change which region is carved."""

ENV_GROW_CHECK: str = (
    "step > 0 and step % interval == 0 and n < max_maps, "
    "evaluated BEFORE the step forward pass"
)
"""Fixes the exact steps at which capacity appears (5k/10k/15k/20k at the reported
settings) and its interaction with the LR hold ending at 1/6 of training."""

ENV_GROW_FAILURE_IS_NOOP: bool = True
"""Print and return without incrementing n; retried at the next interval. Keeps
the budget reachable on meshes with few CoACD parts instead of permanently
consuming a slot -- which is why can_grow() is polled every step."""

ERROR_PROBE_SSAA: int = 1
"""Asserted. The probe indexes an [H,W,3] error image with an [H*ss, W*ss]
coverage mask; at ssaa > 1 it raises or, worse, broadcasts. The source got away
with it only because training ran at ssaa=1."""

ERROR_PROBE_FLIP: bool = True
"""``ef = (img - gt).abs().sum(-1).flip(0)[cov]``. render() flips the image but
the coverage mask is in rasterizer order; an off-by-a-flip silently attributes
error to the wrong disks."""

ERROR_PROBE_DW_FLOOR: float = 1e-8
"""``de / dw.clamp(min=1e-8)``, ``seen = dw > 0``. Exact arithmetic of the
per-disk mean that the allocator thresholds against."""

# =============================================================================
# 8. CoACD part graph (offline precompute; on-disk contract)
# =============================================================================

PARTGRAPH_COACD_THRESHOLD: float = 0.10
"""Determines the region granularity the allocator can carve (toaster 60 parts,
chair 14, car 11); regenerating with a different threshold changes every
allocation."""

PARTGRAPH_COACD_MERGE: bool = True
"""As used for every shipped partgraph."""

PARTGRAPH_COACD_SEED: int = 0
"""CoACD is stochastic; the seed is part of the region definition."""

PARTGRAPH_WELD_DECIMALS: int = 5
"""``np.unique(np.round(V, 5), axis=0)`` welding for the adjacency edges; a
different weld tolerance changes which parts are considered adjacent."""

PARTGRAPH_FACE_PART_RULE: str = (
    "owner of the nearest part VERTEX to each face centroid "
    "(cKDTree over the concatenated part vertices)"
)
"""Positional and keyed to the post-fan-triangulation face order from load_ply;
any face culling or retriangulation scrambles the assignment."""

PARTGRAPH_ADJ_RULE: str = (
    "undirected welded-edge co-incidence: inv = np.unique(np.round(V,5), axis=0)[inverse]; "
    "edge = (min, max); adj = {p: sorted(nbrs)}, isolated parts get []"
)
"""The connectivity grow() does its DFS over."""

PARTGRAPH_KEYS: tuple = ("face_part", "adj", "n_parts")
"""On-disk pkl schema shared with the already-generated partgraphs; changing it
orphans them."""

PARTGRAPH_PKL_SCHEMA: str = (
    "{'face_part': int64[n_original_faces], 'adj': dict[int, sorted list[int]], 'n_parts': int}"
)
"""Full contract, including dtypes, for the generator and the validator."""

PARTGRAPH_IMPORT_ORDER_GUARD: str = "import matplotlib (Agg) BEFORE import coacd"
"""Documented segfault guard in the source generator. A missing coacd must fail
loudly, never fall back to a single region -- that would silently reduce the
method to one global env map."""

# =============================================================================
# 9. Optimization, loss and metrics
# =============================================================================

ADAM_EPS: float = 1e-15
"""Seven orders below the torch default. Per-disk gradients are tiny (a disk is
touched by ~12 fragments and divided by accum=8); the default eps damps them and
changes convergence."""

ADAM_BETAS: tuple = (0.9, 0.999)
"""Never overridden in the source; frozen so nobody 'improves' the optimizer and
invalidates every reported number."""

WEIGHT_DECAY: float = 0.0
"""On every surviving group. The only group that ever carried decay was the
deleted SG amplitude."""

PARAM_GROUP_ORDER: tuple = (
    "diffuse_logit@lr_diffuse",
    "shader@lr_neural",
    "refl_logit@lr_diffuse",
    "bary_logit@lr_center",
    "theta@lr_rot",
    "log_scale@lr_scale",
)
"""``_base_lrs`` is zipped positionally with ``opt.param_groups``, so the order
must stay stable; note refl_logit sits BETWEEN the shader and the geometry
groups."""

GRAD_ACCUM_SCALING: str = (
    "(loss / accum).backward(); opt.step() + zero_grad(set_to_none=True) only when "
    "(step + 1) % accum == 0; one zero_grad before the loop; "
    "a trailing partial window is DROPPED"
)
"""The division gives the mean loss over the window so the effective LR is
independent of accum_views; dropping it scales every LR by accum."""

LR_SCHEDULE: str = (
    "s = step / max(1, steps - 1) with the 0-indexed loop counter; "
    "f = 1.0 while s < lr_decay_start else "
    "f = lr_decay + (1 - lr_decay) * 0.5 * (1 + cos(pi * (s - start) / max(1e-6, 1 - start))); "
    "every group scaled by the same f; applied AFTER backward() and BEFORE opt.step()"
)
"""Reference schedule. An off-by-one in ``steps - 1``, or moving the update after
opt.step(), shifts every LR by one step. The legacy geometric branch
(lr_decay_start <= 0) is deleted."""

VIEW_SAMPLING_SEED: int = 1
"""``np.random.default_rng(1)``; ONE ``integers(len(train))`` draw per iteration,
uniform WITH replacement. Not an epoch shuffle -- the frozen seed and the
one-draw-per-iteration cadence are what make a run reproducible, and any extra
consumer of this generator desynchronizes the whole trajectory."""

LOSS_FORM: str = (
    "loss = torch.lerp(l1, 1 - ssim, ssim_lambda) == (1-lam)*L1 + lam*(1-SSIM); "
    "L1 on HWC, SSIM on [1,3,H,W]"
)
"""The mixing form (lerp, not two independent weights) is part of the method; only
lambda is tunable."""

SSIM_METRIC: str = (
    "torchmetrics StructuralSimilarityIndexMeasure(data_range=1.0), all other args "
    "default (gaussian, kernel_size=11, sigma=1.5, k1=0.01, k2=0.03); "
    "a SEPARATE instance for the loss and for the evaluator"
)
"""It is in both the training loss and the reported table; swapping the
implementation or kernel changes the loss landscape AND the metric."""

PSNR_METRIC: str = (
    "torchmetrics PeakSignalNoiseRatio(data_range=1.0), "
    "reported as the UNWEIGHTED MEAN of per-frame values"
)
"""A global-MSE PSNR over the concatenated test set gives a different number;
mean-of-per-frame is what every reported table and baseline comparison used."""

LPIPS_METRIC: str = (
    "torchmetrics LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True)"
)
"""Not configurable in the source; alex-vs-vgg LPIPS values are not comparable."""

METRIC_DATA_RANGE: float = 1.0
"""All three metrics take images already clamped to [0, 1] by render()."""

LPIPS_NET: str = "alex"
"""See LPIPS_METRIC."""

LPIPS_NORMALIZE: bool = True
"""LPIPS with normalize=True expects [0,1] inputs, which is what render() emits."""

EVAL_SUBSET_STRIDE: str = "sub = frames[::max(1, len(frames) // nmax)][:nmax]  -- evenly strided, NOT first-N"
"""The method's definition of a representative subset; the old first-N selection
read ~2 dB low."""

IN_TRAIN_EVAL_NMAX: int = 25
"""Best-checkpoint selection is DEFINED on this 25-frame strided test subset;
changing it changes which checkpoint is called 'best' and therefore every
reported metric. Deliberately NOT the same knob as the full-eval path."""

IN_TRAIN_EVAL_SAVE: int = 4
"""PNGs written by the in-training eval; deliberately not ``eval.eval_save``."""

BEST_PSNR_INIT: float = -1.0
"""With a strict ``>`` comparison this guarantees the first eval writes a best
checkpoint and keeps the FIRST of any tie, as in the source."""

EVAL_TRIGGER: str = "(step + 1) % eval_every == 0 or step == steps - 1"
"""The final step always gets a chance to become best, and trained_field.pt
(final) is written unconditionally afterwards."""

GT_COMPOSITE: str = (
    "RGBA -> rgb*a + ((1-a) if white_bg else 0); 3-channel PNGs returned unchanged; "
    "no sRGB conversion, no resize, no clamp"
)
"""Straight-alpha composite; the 3-channel passthrough is why `ball` must be the
RGB-on-white directory with white_bg=True (39.9 vs 43.35 if the RGBA variant is
used)."""

GT_WHITE_BG_UNIFIED: bool = True
"""DEVIATION from the source, provably inert on every reported run: train, eval
and the error probe all pass ``cfg.paths.white_bg``. The source trained over BLACK
while evaluating over white; the only white_bg scene ships 3-channel PNGs so the
alpha branch never fires. Unifying removes a silent footgun on RGBA datasets;
flip this constant to replicate the asymmetry verbatim."""

# =============================================================================
# 10. Backend flags and torch.compile policy
# =============================================================================

TF32_MATMUL: bool = True
"""``torch.backends.cuda.matmul.allow_tf32``. Every reported number was produced
with TF32 GEMMs for the MVP matmuls and the KAN/env GEMMs; flipping it changes
numerics and ~30% of the matmul throughput."""

TF32_CUDNN: bool = True
"""``torch.backends.cudnn.allow_tf32``; set before any render, with and without
torch.compile."""

COMPILE_DEFAULT_ON: bool = True
"""``torch.compile(DeferredShader, dynamic=True)``; ``KANSHADER_NO_COMPILE=1``
disables. Inverts the source's opt-in MESH_COMPILE gate as required. Flip THIS
constant, not the code, if the compiled-vs-eager A/B ever fails."""

COMPILE_DYNAMIC: bool = True
"""Ncov changes every view and the 500k chunk loop adds a tail-sized bucket;
static shapes recompile until the cache limit and then silently fall back to
eager. This is a correctness-of-throughput requirement, not an optimisation."""

DYNAMO_CACHE_SIZE_LIMIT: int = 64
"""Raised only if currently lower. Headroom for the handful of shape buckets
dynamic shapes still produce, so a long run cannot silently drop out of the
compiled path."""

NO_COMPILE_ENV_VAR: str = "KANSHADER_NO_COMPILE"
"""Any non-empty value makes ``maybe_compile`` return the module unchanged (and
skips the mark_dynamic calls). Nothing else in the repo branches on it."""

EAGER_POU_ENV_VAR: str = "KANSHADER_EAGER_POU"
"""Any non-empty value selects the eager PoU reference instead of the Triton
kernels. An env var rather than a YAML key because it is a
structural/reproducibility switch, not a tunable."""

# =============================================================================
# 11. Checkpoint and artifact contract
# =============================================================================

CKPT_KEYS: tuple = (
    "diffuse_logit",
    "shader",
    "refl_logit",
    "bary_logit",
    "theta",
    "log_scale",
    "env_regions",
    "arch",
)
"""The first six are the source's exact key names (existing trained_field*.pt stay
loadable). ``env_regions`` and ``arch`` are ADDITIONS that make a .pt
self-sufficient and detect architecture drift, which
``load_state_dict(strict=False)`` otherwise hides."""

CKPT_TENSORS_ONLY: bool = True
"""Loaded with ``torch.load(..., map_location=dev)`` under the torch>=2.6
``weights_only=True`` default. The dict must stay pure tensors (+ int64 0-d
tensors for scalars) or every checkpoint needs weights_only=False, which is a
security regression."""

CKPT_BEST_NAME: str = "trained_field_best.pt"
"""Resolved by name by the eval entry point and by external comparison tooling."""

CKPT_FINAL_NAME: str = "trained_field.pt"
"""Final-step state, written unconditionally after the loop."""

CONFIG_NAME: str = "config.yaml"
"""The resolved config for a run; eval rebuilds the scene from it."""

CONFIG_WRITTEN_ONCE: bool = True
"""``out_dir/config.yaml`` is written at the top of training only, never by an
eval run -- an eval must not clobber the config it was rebuilt from."""

REGION_NPY_NAME: str = "adaptive_env.npy"
"""Per-original-face env-map assignment; kept for external tooling even though
the assignment now also rides in the checkpoint."""

ADAPTIVE_ENV_NPY_INDEXING: str = "int64 indexed by ORIGINAL (pre-tessellation) face id: part_env[face_part]"
"""Eval re-expands it through mesh.face_orig; saving subdivided-face ids would
break every existing run's routing and silently degrade reflective PSNR."""

PERVIEW_CSV_NAME: str = "perview_evalfull.csv"
"""Per-view PSNR/SSIM/LPIPS dump for cross-method comparison."""

RENDERS_DIR: str = "renders"
"""GT|render side-by-side PNGs."""

FRAMES_DIR: str = "frames"
"""Render-only PNGs from a full eval."""

ARTIFACT_NAMES: tuple = (
    CKPT_BEST_NAME,
    CKPT_FINAL_NAME,
    CONFIG_NAME,
    REGION_NPY_NAME,
    RENDERS_DIR + "/",
    FRAMES_DIR + "/",
    PERVIEW_CSV_NAME,
)
"""External comparison tooling and the eval entry point resolve these exact names
in a run directory."""

# =============================================================================
# 12. Architecture fingerprint
# =============================================================================

_ARCH_TUPLE: tuple = (
    WIDTH,
    S1_LAYERS,
    S2_LAYERS,
    S3_LAYERS,
    PE_FREQS,
    SH_DEG,
    IDE_DEG,
    KAN_GRIDS,
    KAN_GMIN,
    KAN_GMAX,
    USE_KAN,
    ENV_MLP_LAYERS,
    USE_TINT,
    EXPLICIT_MATERIAL,
)
"""Canonical, ORDER-FIXED tuple hashed into ARCH_FINGERPRINT. Appending to it (as
opposed to editing an entry) is also a change -- both invalidate old
checkpoints, which is exactly the point."""

ARCH_FINGERPRINT: str = hashlib.sha1(repr(_ARCH_TUPLE).encode("utf-8")).hexdigest()
"""Stamped into every checkpoint and verified on load, because a later edit to
this file otherwise produces a shader that loads nothing and raises nothing."""


# --- internal consistency (cheap, runs at import; these are derivations, not tests)
assert PE_DIM == 39 and SHN_DIM == 25 and IDE_DIM == 25, "encoding dims drifted from the trained architecture"
assert (S1_IN, S2_IN, S3_IN) == (39, 153, 154), "stage input widths drifted from the trained architecture"
assert math.isclose(KAN_H, 4.0 / 7.0, rel_tol=0.0, abs_tol=0.0), "KAN_H must be derived from the grid, not typed"
assert not KAN_RBF_HALF_EXPONENT, "the RBF exponent has no 1/2 factor; see KAN_RBF_HALF_EXPONENT"
assert FLIP_YZ.shape == (4, 4) and not FLIP_YZ.flags.writeable
