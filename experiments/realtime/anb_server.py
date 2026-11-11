"""Real-time ANB render server for the Blender viewport add-on (anb_viewport.py).

Loads several trained runs (each one baked object, already in the shared scene's world frame),
then answers render requests over TCP:

  request : 4-byte little-endian length + JSON {"w": int, "h": int,
            "view": 16 floats, "proj": 16 floats}      (Blender region_data.view_matrix /
                                                         window_matrix, row-major, OpenGL)
  reply   : 4-byte length + JSON {"w","h","ms"} then w*h*4 uint8 RGBA (premultiplied, display
            space) then w*h float32 window depth (0..1; 1 = empty). Rows are BOTTOM-UP, which
            is both nvdiffrast's raster order and Blender's texture origin, so no flip happens.

Objects are rasterized separately (each has its own disk field / shader / env routing) and
composited per pixel by depth; each object's silhouette is antialiased against transparency.

usage (kanshader env, WSL):
  python experiments/realtime/anb_server.py output/multi_ToyCar output/multi_DamagedHelmet ...
         [--port 5577] [--host 0.0.0.0]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
import time

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as Fn

from kanshader.config import load_config
from kanshader.constants import CKPT_BEST_NAME, CONFIG_NAME, REGION_NPY_NAME
from kanshader.eval import load_field
from kanshader.render.raster import RasterContext
from kanshader.scene import build_scene
from kanshader.shading.shader import make_shade_fn


class BakedObject:
    """One trained run: field + shader + env routing + its cached shade closure."""

    def __init__(self, run: str, ctx: dr.RasterizeCudaContext) -> None:
        cfg = load_config(os.path.join(run, CONFIG_NAME), [])
        sc = build_scene(cfg, "cuda")
        ck = torch.load(os.path.join(run, CKPT_BEST_NAME), map_location="cuda",
                        weights_only=False)
        load_field(ck, sc.field, sc.shader, sc.env, "cuda", strict=True,
                   region_npy=os.path.join(run, REGION_NPY_NAME))
        self.name = os.path.basename(os.path.normpath(run))
        self.sc = sc
        self.verts = sc.verts_t
        self.vh = torch.cat([self.verts, torch.ones_like(self.verts[:, :1])], 1)   # [V,4]
        self.tri = sc.field.tri
        # the scene never moves: build the disk pose ONCE (make_shade_fn snapshots it)
        with torch.no_grad():
            self.shade = make_shade_fn(sc.field, sc.shader_c, sc.env, self.verts, sc.ops)
        self.rc = sc.renderer.rc
        # Real-time path: rasterize the ORIGINAL mesh (tessellation exists only for training);
        # each covered pixel's view ray is cast into the tessellated mesh's BVH to recover the
        # training face (disk candidates / routing), position and normal exactly.
        from kanshader.geometry.mesh import prepare_mesh, vertex_normals_for_raster
        from kanshader.render.raytrace import MeshTracer
        cm = prepare_mesh(cfg.paths.mesh, 1, require_uv=False)
        self.cv = torch.tensor(np.ascontiguousarray(cm.verts, np.float32), device="cuda")
        self.ct = torch.tensor(cm.faces.astype(np.int32), device="cuda")
        self.cvh = torch.cat([self.cv, torch.ones_like(self.cv[:, :1])], 1)
        self.cvn = torch.tensor(vertex_normals_for_raster(cm.vnorm_in)[None], dtype=torch.float32,
                                device="cuda")
        self.tracer = getattr(sc.field, "tracer", None) or MeshTracer(self.verts, self.tri)
        print(f"[server] {run}: rasterizing {len(self.ct):,} original tris instead of "
              f"{len(self.tri):,} tessellated", flush=True)
        lo, hi = self.verts.min(0).values, self.verts.max(0).values
        self.bbox = torch.stack([lo, hi])                                          # [2,3]
        print(f"[server] loaded {self.name}: {len(self.verts):,} verts, "
              f"{sc.field.N:,} disks", flush=True)

    def visible(self, VP: torch.Tensor) -> bool:
        """Cheap frustum test of the bounding box corners."""
        c = torch.stack(torch.meshgrid(*[self.bbox[:, i] for i in range(3)], indexing="ij"),
                        -1).reshape(-1, 3)
        ch = torch.cat([c, torch.ones_like(c[:, :1])], 1) @ VP.T
        w = ch[:, 3:4]
        if bool((w <= 0).all()):
            return False
        n = ch[:, :3] / w.clamp(min=1e-6)
        return not (bool((n[:, 0] < -1).all()) or bool((n[:, 0] > 1).all())
                    or bool((n[:, 1] < -1).all()) or bool((n[:, 1] > 1).all()))

    @torch.no_grad()
    def render(self, VP: torch.Tensor, eye: torch.Tensor, h: int, w: int):
        """-> (rgba [h,w,4] PREMULTIPLIED, depth [h,w] window 0..1 of the nearest layer, 1 = empty).
        Objects with material opacity (glass) are depth-peeled and composited front to back."""
        clip = (self.vh @ VP.T).contiguous()                                       # [V,4]
        field = self.sc.field
        refract = getattr(field, "refract", False)
        layered = getattr(field, "face_opacity", None) is not None and not refract
        nlay = int(self.sc.renderer.layers) if layered else 1
        C = torch.zeros((h, w, 3), device="cuda")
        T = torch.ones((h, w, 1), device="cuda")
        depth = torch.ones((h, w), device="cuda")
        rast0, cov0 = None, None
        if not layered:                                    # single surface (opaque or refracting)
            return self._render_coarse(VP, eye, h, w, refract)
        with dr.DepthPeeler(self.rc.ctx, clip[None], self.tri, [h, w]) as peeler:
            for layer in range(nlay):
                rast, _ = peeler.rasterize_next_layer()
                frag = self.rc.fragments(rast, self.verts, field.vn_t, self.tri, eye)
                if frag is None:
                    break
                if layer == 0:
                    rast0, cov0 = rast, frag.cov
                    depth = torch.where(frag.cov, rast[0, ..., 2] * 0.5 + 0.5, depth)
                out = self.shade(frag) if layer == 0 else self.shade(frag, layer=layer)
                if refract:                                # hybrid glass: traced transmission
                    from kanshader.render.refract import shade_with_refraction
                    out = shade_with_refraction(field, self.shade, frag, out[:, :3],
                                                field.bg_logit, field.ior, field.max_bounces)
                Cl = torch.zeros((h, w, 3), device="cuda")
                Al = torch.zeros((h, w, 1), device="cuda")
                Cl[frag.cov] = out[:, :3]
                Al[frag.cov] = out[:, 3:4] if out.shape[1] == 4 else 1.0
                C = C + T * Al * Cl
                T = T * (1 - Al)
        if rast0 is None:
            return torch.zeros((h, w, 4), device="cuda"), depth
        rgba = torch.cat([C, 1 - T], -1)                  # no antialiasing (real-time path)
        return rgba, depth


PROFILE = {"n": 0, "obj": {}, "comp": 0.0}


def _coarse_render(self, VP, eye, h, w, refract):
    field = self.sc.field
    clip = (self.cvh @ VP.T).contiguous()
    rast, _ = dr.rasterize(self.rc.ctx, clip[None], self.ct, resolution=[h, w])
    frag = self.rc.fragments(rast, self.cv, self.cvn, self.ct, eye)
    rgba = torch.zeros((h, w, 4), device="cuda")
    depth = torch.ones((h, w), device="cuda")
    if frag is None:
        return rgba, depth
    d = Fn.normalize(frag.pc - eye, dim=-1)                # this pixel's view ray
    t, fid, bc = self.tracer.cast(eye.expand_as(d).contiguous(), d)
    ok = fid >= 0
    fid = torch.where(ok, fid, torch.zeros_like(fid))
    vt = self.tri[fid].long()
    pc = (bc[:, :, None] * self.verts[vt]).sum(1)
    frag.pc = torch.where(ok[:, None], pc, frag.pc)
    frag.n = torch.where(ok[:, None], Fn.normalize((bc[:, :, None] * field.vn_t[0][vt]).sum(1), dim=-1),
                         frag.n)
    frag.view = Fn.normalize(eye - frag.pc, dim=-1)
    frag.fid = fid
    out = self.shade(frag)
    if refract:
        from kanshader.render.refract import shade_with_refraction
        out = shade_with_refraction(field, self.shade, frag, out[:, :3], field.bg_logit,
                                    field.ior, field.max_bounces)
    rgba[frag.cov] = torch.cat([out[:, :3], torch.ones_like(out[:, :1])], 1)
    depth = torch.where(frag.cov, rast[0, ..., 2] * 0.5 + 0.5, depth)
    return rgba, depth


BakedObject._render_coarse = _coarse_render


def composite(objs, VP, eye, h, w):
    """Per-pixel depth sort of the objects, then premultiplied front-to-back 'over'."""
    prof = bool(os.environ.get("ANB_PROFILE"))
    cs, ds = [], []
    for o in objs:
        if not o.visible(VP):
            continue
        if prof:
            torch.cuda.synchronize(); t0 = time.perf_counter()
        c, d = o.render(VP, eye, h, w)
        if prof:
            torch.cuda.synchronize()
            PROFILE["obj"][o.name] = PROFILE["obj"].get(o.name, 0.0) + time.perf_counter() - t0
        cs.append(c)
        ds.append(d)
    if prof:
        PROFILE["n"] += 1
        if PROFILE["n"] % 20 == 0:
            parts = " | ".join(f"{k.replace('multi_', '')} {1000 * v / 20:.0f}"
                               for k, v in PROFILE["obj"].items())
            print(f"[profile] {w}x{h}, ms/frame per object: {parts}", flush=True)
            PROFILE["obj"].clear()
    if not cs:
        return torch.zeros((h, w, 4), device="cuda"), torch.ones((h, w), device="cuda")
    if len(cs) == 1:
        return cs[0], ds[0]
    C = torch.stack(cs)                                            # [K,h,w,4] premultiplied
    D = torch.stack(ds)                                            # [K,h,w]
    order = torch.argsort(D, dim=0)
    C = torch.gather(C, 0, order[..., None].expand_as(C))
    out = torch.zeros((h, w, 4), device="cuda")
    for k in range(C.shape[0]):                                    # nearest first
        out = out + (1 - out[..., 3:4]) * C[k]
    return out, D.min(0).values


def matrices(req):
    V = torch.tensor(req["view"], dtype=torch.float64).reshape(4, 4)
    P = torch.tensor(req["proj"], dtype=torch.float64).reshape(4, 4)
    VP = (P @ V).float().cuda()
    eye = torch.linalg.inv(V)[:3, 3].float().cuda()
    return VP, eye


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("client closed")
        buf += chunk
    return bytes(buf)


@torch.no_grad()
def bake_colors(obj, pts: torch.Tensor, nrm: torch.Tensor):
    """Learned DIFFUSE colour (display space, 0..1) of `obj` at world points pts [N,3] with
    normals nrm [N,3]: nearest tessellated face (BVH), then the same partition-of-unity disk
    blend the shader uses. -> (rgb [N,3], ok [N] bool; False = no surface within reach)."""
    from kanshader.render.gather import blend_pou, disk_pose, gather_candidates, gather_pou
    field = obj.sc.field
    if getattr(obj, "_bake_pose", None) is None:
        obj._bake_pose = disk_pose(field, obj.verts)
    reach = float((obj.bbox[1] - obj.bbox[0]).norm()) * 0.02
    f, b = obj.tracer.closest_face(pts.contiguous(), reach)
    ok = f >= 0
    f = f.clamp(min=0)
    pc = (b[:, :, None] * obj.verts[obj.tri[f].long()]).sum(1)
    pc = torch.where(ok[:, None], pc, pts)
    out = torch.zeros_like(pts)
    for a in range(0, len(pts), 200_000):                       # bounded memory
        sl = slice(a, a + 200_000)
        cand = gather_candidates(field, f[sl])
        w, wsum = gather_pou(obj.sc.ops, pc[sl], cand, obj._bake_pose, field.sig2, n=nrm[sl])
        out[sl] = blend_pou(obj.sc.ops, w, wsum, cand, torch.sigmoid(field.diffuse_logit))
    return out.clamp(0, 1), ok


def _handle_bake(conn, objs, req):
    """request {"type":"bake","target":<t>,"n":N} + N*6 float32 (xyz, normal) ->
    reply {"n":N,"ok":k} + N*3 float32 display-space diffuse colour (0 where not ok)."""
    n = int(req["n"])
    raw = np.frombuffer(recv_exact(conn, n * 24), np.float32).reshape(n, 6)
    obj = next((o for o in objs if o.name in (req["target"], "multi_" + req["target"])), None)
    if obj is None or n == 0:
        rgb = np.zeros((n, 3), np.float32)
        k = 0
    else:
        t = torch.from_numpy(raw.copy()).cuda()
        c, ok = bake_colors(obj, t[:, :3], Fn.normalize(t[:, 3:], dim=-1))
        rgb = torch.where(ok[:, None], c, torch.zeros_like(c)).cpu().numpy().astype(np.float32)
        k = int(ok.sum())
    head = json.dumps({"n": n, "ok": k, "found": obj is not None}).encode()
    conn.sendall(struct.pack("<I", len(head)) + head + rgb.tobytes())
    print(f"[server] bake {req['target']}: {k:,}/{n:,} points on the surface", flush=True)


def serve(objs, host, port, render=None):
    render = render or (lambda VP, eye, h, w: composite(objs, VP, eye, h, w))
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    print(f"[server] listening on {host}:{port} with {len(objs)} object(s)", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[server] client {addr}", flush=True)
        try:
            while True:
                n = struct.unpack("<I", recv_exact(conn, 4))[0]
                req = json.loads(recv_exact(conn, n))
                if req.get("type") == "bake":              # proxy colours for the Blender add-on
                    _handle_bake(conn, objs, req)
                    continue
                h, w = int(req["h"]), int(req["w"])
                t0 = time.perf_counter()
                VP, eye = matrices(req)
                rgba, depth = render(VP, eye, h, w)
                px = (rgba.clamp(0, 1) * 255 + 0.5).to(torch.uint8).cpu().numpy().tobytes()
                dp = depth.float().cpu().numpy().tobytes()
                ms = (time.perf_counter() - t0) * 1000
                head = json.dumps({"w": w, "h": h, "ms": ms}).encode()
                conn.sendall(struct.pack("<I", len(head)) + head + px + dp)
        except (ConnectionError, OSError) as e:
            print(f"[server] client gone ({e})", flush=True)
        finally:
            conn.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5577)
    ap.add_argument("--slow", action="store_true",
                    help="old per-object path (no shape buckets / CUDA graphs); same images")
    args = ap.parse_args()
    ctx = dr.RasterizeCudaContext()
    objs = []
    for r in args.runs:                      # retry: mesh prep has an intermittent host-side crash
        for attempt in range(3):
            try:
                objs.append(BakedObject(r, ctx))
                break
            except Exception as e:
                print(f"[server] loading {r} failed ({type(e).__name__}: {e}); retry {attempt + 1}/3",
                      flush=True)
                if attempt == 2:
                    raise
    # warm-up: every object's shader is torch.compile'd with dynamic shapes; NEW input-shape
    # regimes (first call, first dynamic size, tiny refraction batches) recompile for seconds.
    # Render each object from several of its own test cameras at several viewport sizes,
    # refraction included, so all compiles happen before the first client.
    from kanshader.constants import FLIP_YZ
    import json as _json
    fr = None
    if not args.slow:                        # fast path: static buckets + CUDA-graph shading
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from fast_render import FastRenderer
        fr = FastRenderer(objs)
        fr.prewarm(lambda m: print(m, flush=True))
    for o in objs:
        meta = _json.load(open(os.path.join(o.sc.cfg.paths.scene_dir, "transforms_test.json")))
        fov = float(meta["camera_angle_x"])
        t0 = time.perf_counter()
        for k, (h, w) in enumerate(((270, 480), (540, 960), (720, 1280), (1080, 1920))):
            for ci in (0, 17, 33):
                c2w_bl = o.sc.cameras.test[ci][0] @ FLIP_YZ          # Blender camera axes
                V = torch.tensor(np.linalg.inv(c2w_bl), dtype=torch.float64)
                fx = 1 / np.tan(fov / 2); fy = fx * w / h
                n, fa = 0.05, 100.0
                P = torch.tensor([[fx * h / w, 0, 0, 0], [0, fx, 0, 0],
                                  [0, 0, (fa + n) / (n - fa), 2 * fa * n / (n - fa)], [0, 0, -1, 0]],
                                 dtype=torch.float64)
                VP = (P @ V).float().cuda()
                eye = torch.tensor(c2w_bl[:3, 3], dtype=torch.float32, device="cuda")
                fr.render_obj(o, VP, eye, h, w) if fr else o.render(VP, eye, h, w)
        torch.cuda.synchronize()
        print(f"[server] warm-up {o.name}: {time.perf_counter() - t0:.1f}s", flush=True)
    torch.cuda.synchronize()
    print("[server] warm-up done", flush=True)
    serve(objs, args.host, args.port, fr.composite if fr else None)


if __name__ == "__main__":
    main()
