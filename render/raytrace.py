"""GPU ray casting against the (tessellated) mesh with NVIDIA Warp's BVH.

Used by the refraction path (render/refract.py): refracted rays through glass are traced to the
next surface. Face ids are the SAME tessellated face ids the rasterizer reports, so a hit can be
shaded exactly like a rasterized fragment.
"""
from __future__ import annotations

import torch
import warp as wp

wp.init()


@wp.kernel
def _cast(mesh: wp.uint64, orig: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3),
          tmax: float, t_out: wp.array(dtype=float), f_out: wp.array(dtype=int),
          b_out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, orig[i], dirs[i], tmax)
    if q.result:
        t_out[i] = q.t
        f_out[i] = q.face
        b_out[i] = wp.vec3(q.u, q.v, 1.0 - q.u - q.v)
    else:
        t_out[i] = -1.0
        f_out[i] = -1
        b_out[i] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def _closest(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), maxd: float,
             f_out: wp.array(dtype=int), b_out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    q = wp.mesh_query_point_no_sign(mesh, pts[i], maxd)
    if q.result:
        f_out[i] = q.face
        b_out[i] = wp.vec3(q.u, q.v, 1.0 - q.u - q.v)
    else:
        f_out[i] = -1
        b_out[i] = wp.vec3(0.0, 0.0, 0.0)


class MeshTracer:
    """BVH over [V,3] float32 verts / [F,3] int32 faces (both CUDA torch tensors)."""

    def __init__(self, verts: torch.Tensor, faces: torch.Tensor) -> None:
        self._v = wp.from_torch(verts.contiguous().float(), dtype=wp.vec3)
        self._f = wp.from_torch(faces.contiguous().int().reshape(-1), dtype=wp.int32)
        self.mesh = wp.Mesh(points=self._v, indices=self._f)

    def closest_face(self, p: torch.Tensor, max_dist: float):
        """p [N,3] -> (face [N] int64 of the nearest face within max_dist (-1 = none),
        bary [N,3] of the closest point in that face)."""
        n = p.shape[0]
        f = torch.empty(n, dtype=torch.int32, device=p.device)
        b = torch.empty((n, 3), device=p.device)
        if n:
            wp.launch(_closest, dim=n, inputs=[self.mesh.id, wp.from_torch(p.contiguous(), dtype=wp.vec3),
                                               float(max_dist)],
                      outputs=[wp.from_torch(f), wp.from_torch(b, dtype=wp.vec3)], device=str(p.device))
        return f.long(), b

    def cast(self, o: torch.Tensor, d: torch.Tensor, tmax: float = 1e6):
        """o, d [N,3] -> (t [N] (-1 = miss), face [N] int64 (-1 = miss), bary [N,3])."""
        n = o.shape[0]
        dev = o.device
        t = torch.empty(n, device=dev)
        f = torch.empty(n, dtype=torch.int32, device=dev)
        b = torch.empty((n, 3), device=dev)
        if n:
            wp.launch(_cast, dim=n, inputs=[self.mesh.id, wp.from_torch(o.contiguous(), dtype=wp.vec3),
                                            wp.from_torch(d.contiguous(), dtype=wp.vec3), float(tmax)],
                      outputs=[wp.from_torch(t), wp.from_torch(f), wp.from_torch(b, dtype=wp.vec3)],
                      device=str(dev))
        return t, f.long(), b
