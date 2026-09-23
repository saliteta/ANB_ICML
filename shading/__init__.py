"""Appearance model: encodings, FastKAN layers, the environment map, and the deferred shader."""
from kanshader.shading.encodings import fourier_encode, sh_basis, sh_deg_vec
from kanshader.shading.envmap import EnvironmentMap
from kanshader.shading.kan import KANLayer, kan_block, mlp_block
from kanshader.shading.shader import (
    DeferredShader,
    ShadeContext,
    StagedKAN,
    make_shade_fn,
    mark_dynamic_fragments,
    maybe_compile,
    shade_fragments,
)

__all__ = [
    "fourier_encode",
    "sh_basis",
    "sh_deg_vec",
    "KANLayer",
    "kan_block",
    "mlp_block",
    "EnvironmentMap",
    "StagedKAN",
    "DeferredShader",
    "ShadeContext",
    "make_shade_fn",
    "shade_fragments",
    "maybe_compile",
    "mark_dynamic_fragments",
]
