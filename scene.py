"""Scene assembly: the one place mesh, field, shader, env map, cameras and renderer are wired.

`build_scene` is the only supported way to construct a runnable model, so train, eval and any
future tool all get an identically-built scene. It must be imported AFTER CUDA_VISIBLE_DEVICES
is set (cli.py does this) because it pulls in torch and constructs the CUDA raster context.

Two handles, deliberately:

    Scene.shader     the RAW DeferredShader -- optimizer params, state_dict, env.grow()
    Scene.shader_c   the possibly-torch.compile'd forward handle -- rendering only

Never collapse these. `torch.compile` returns an OptimizedModule whose attribute forwarding is
not something to rely on, and a compiled module would write `_orig_mod.`-prefixed keys into
checkpoints. `shader_c is shader` exactly when compilation is off.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field as _field
from typing import Any, Callable

import numpy as np
import torch

from kanshader.config import Config
from kanshader.constants import ERROR_PROBE_SSAA, TF32_CUDNN, TF32_MATMUL
from kanshader.geometry.field import DiskField, build_field
from kanshader.geometry.mesh import Mesh, prepare_mesh
from kanshader.geometry.partgraph import load_partgraph
from kanshader.render.composite import MeshRenderer
from kanshader.render.fused import default_ops
from kanshader.render.projection import Cameras, build_cameras
from kanshader.render.raster import RasterContext
from kanshader.shading.envmap import EnvironmentMap
from kanshader.shading.shader import DeferredShader, make_shade_fn, maybe_compile


def apply_backend_flags() -> None:
    """TF32 on, matching the reported runs.

    Set identically with and without torch.compile so the compile A/B compares like with like:
    if these differed, a compile parity failure would actually be a precision difference.
    """
    torch.backends.cuda.matmul.allow_tf32 = TF32_MATMUL
    torch.backends.cudnn.allow_tf32 = TF32_CUDNN


@dataclass
class Scene:
    """Everything a render needs, built once."""

    cfg: Config
    dev: str
    mesh: Mesh
    field: DiskField
    shader: torch.nn.Module        # RAW: optimizer / checkpoint / env.grow() go through this
    shader_c: torch.nn.Module      # forward handle; `is shader` when compile is off
    env: EnvironmentMap            # == shader.env, kept here so callers never touch shader_c.env
    cameras: Cameras
    renderer: MeshRenderer
    verts_t: torch.Tensor          # [V,3] float32 on device; the rasterized surface
    ops: Any                       # fused Triton or eager PoU primitives


@dataclass
class RenderFns:
    """Bound render entry points. `capture` is the dict `render_capture` fills in."""

    render: Callable[..., torch.Tensor]
    render_capture: Callable[[np.ndarray], torch.Tensor]
    capture: dict


def build_scene(cfg: Config, dev: str = "cuda") -> Scene:
    """Mesh -> tessellation -> disk field -> shader + env map -> cameras -> renderer."""
    apply_backend_flags()

    # uv is only needed when an albedo texture has to be sampled; a vertex-colour warm-start
    # works on meshes that carry no uv at all, so requiring it unconditionally would reject
    # perfectly usable reconstructed meshes.
    mesh = prepare_mesh(cfg.paths.mesh, cfg.capacity.n_disks, require_uv=bool(cfg.paths.albedo),
                        cache_dir=os.environ.get("KANSHADER_MESH_CACHE") or None)

    if cfg.field.kind == "uvtex":
        from kanshader.geometry.uvtex import build_texture_field
        field = build_texture_field(mesh, cfg, dev)
    else:
        field = build_field(mesh, cfg, dev)
        field.aa_sigma = float(cfg.field.aa_sigma)
        field.blend = str(cfg.field.blend)
        field.sh_degree = int(cfg.field.sh_degree)
        field.sh_rest = None
        if field.sh_degree > 0:                       # per-disk SH, zero init (== diffuse at step 0)
            field.sh_rest = torch.nn.Parameter(
                torch.zeros(field.N, (field.sh_degree + 1) ** 2 - 1, 3, device=dev))

    # The part graph is keyed against the ORIGINAL (pre-tessellation) faces, which is what
    # face_orig maps back to -- validating against the tessellated count would always fail.
    n_original_faces = int(mesh.face_orig.max()) + 1
    if cfg.env.spec_mode == "diffuse" and not cfg.paths.partgraph:
        # diffuse-only ablation: the env map is never read; one region keeps it constructible
        partgraph = {"face_part": np.zeros(n_original_faces, np.int64), "adj": {0: []}, "n_parts": 1}
    else:
        partgraph = load_partgraph(cfg.paths.partgraph, n_original_faces)

    shader = DeferredShader(mesh, field, partgraph, cfg.env, dev)
    env = shader.env                                  # RAW env: face_envw is replaced on growth
    if cfg.alpha.enabled and cfg.alpha.mode == "material" and cfg.alpha.refract:
        # learnable "seen through the glass" background (display-space logits, init grey)
        r = int(cfg.alpha.bg_res)
        shader.bg_logit = torch.nn.Parameter(torch.zeros(1, 3, r, 2 * r, device=dev))
        field.bg_logit = shader.bg_logit
    shader_c = maybe_compile(shader)

    cameras = build_cameras(cfg.paths.scene_dir)
    rc = RasterContext(cameras.P, cameras.H, cameras.W, dev)
    renderer = MeshRenderer(rc, cfg.paths.white_bg)
    renderer.layers = int(cfg.alpha.layers)

    verts_t = torch.tensor(np.ascontiguousarray(mesh.verts, dtype=np.float32), device=dev)
    ops = default_ops()

    print(f"[scene] {cameras.W}x{cameras.H}, {len(cameras.train)} train / "
          f"{len(cameras.test)} test views, bg={'white' if cfg.paths.white_bg else 'black'}, "
          f"{n_original_faces:,} original faces -> {len(mesh.faces):,} tessellated",
          flush=True)

    return Scene(cfg=cfg, dev=dev, mesh=mesh, field=field, shader=shader, shader_c=shader_c,
                 env=env, cameras=cameras, renderer=renderer, verts_t=verts_t, ops=ops)


def make_render_fns(scene: Scene, cfg: Config) -> RenderFns:
    """Bind render closures over the scene.

    The shade callback is rebuilt on EVERY render, not cached: `make_shade_fn` snapshots the disk
    pose from the live parameters, so a cached one would freeze bary_logit / theta / log_scale at
    their step-0 values and silently stop training the disk poses.
    """
    capture: dict = {}

    def _render(c2w: np.ndarray, ssaa: int | None = None) -> torch.Tensor:
        ss = int(cfg.optim.ssaa if ssaa is None else ssaa)
        shade = make_shade_fn(scene.field, scene.shader_c, scene.env, scene.verts_t, scene.ops)
        return scene.renderer.render(scene.field, scene.verts_t, c2w, shade, ssaa=ss)

    def _render_capture(c2w: np.ndarray) -> torch.Tensor:
        # Forced to ERROR_PROBE_SSAA: the per-disk error attribution indexes the candidate and
        # weight tensors captured during shading, which only line up with an un-supersampled
        # fragment set.
        capture.clear()
        shade = make_shade_fn(scene.field, scene.shader_c, scene.env, scene.verts_t, scene.ops,
                              capture=capture)
        return scene.renderer.render(scene.field, scene.verts_t, c2w, shade,
                                     ssaa=ERROR_PROBE_SSAA)

    return RenderFns(render=_render, render_capture=_render_capture, capture=capture)
