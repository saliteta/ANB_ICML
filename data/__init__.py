"""Dataset and mesh-file I/O.

``ply`` is torch-free (numpy + plyfile only); ``blender`` imports torch, so it
is only pulled in here -- importing ``kanshader.data`` therefore initialises
torch and must happen after ``CUDA_VISIBLE_DEVICES`` is set.  Import
``kanshader.data.ply`` directly if you need the mesh loader without torch.
"""

from kanshader.data.blender import load_gt, load_split
from kanshader.data.ply import (
    bake_vertex_normals,
    load_ply,
    load_ply_welded,
    sanitize_ply_bytes,
    weld_mesh,
)

__all__ = [
    "load_ply",
    "load_ply_welded",
    "sanitize_ply_bytes",
    "weld_mesh",
    "bake_vertex_normals",
    "load_split",
    "load_gt",
]
