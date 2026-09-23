"""The render layer: projection -> rasterization -> fragments -> PoU gather -> composite.

Namespace only. The re-exports are LAZY (PEP 562) for two reasons: importing this package must
not drag nvdiffrast/triton into a process that only wants `projection()`, and the submodules
are independently importable during the build (`kanshader.render.fused` must work before
`composite.py` exists). Modules import each other directly, never through this file.

Layering rule: `render/` must not import `shading/`. `MeshRenderer.render` takes the shading
step as a `shade_fn(Fragments) -> [Ncov,3]` callback, which is exactly why the fragment
struct exists.
"""
from __future__ import annotations

from typing import Any

__all__ = [
    "projection",
    "build_cameras",
    "RasterContext",
    "Fragments",
    "MeshRenderer",
    "disk_pose",
    "gather_pou",
    "blend_pou",
    "default_ops",
]

_LAZY = {
    "projection": ("kanshader.render.projection", "projection"),
    "build_cameras": ("kanshader.render.projection", "build_cameras"),
    "RasterContext": ("kanshader.render.raster", "RasterContext"),
    "Fragments": ("kanshader.render.raster", "Fragments"),
    "MeshRenderer": ("kanshader.render.composite", "MeshRenderer"),
    "disk_pose": ("kanshader.render.gather", "disk_pose"),
    "gather_pou": ("kanshader.render.gather", "gather_pou"),
    "blend_pou": ("kanshader.render.gather", "blend_pou"),
    "default_ops": ("kanshader.render.fused", "default_ops"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    import importlib

    value = getattr(importlib.import_module(module_name), attr)
    globals()[name] = value          # cache so the import cost is paid once
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
