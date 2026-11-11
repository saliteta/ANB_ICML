"""Fast real-time path for the render server: same images as anb_server.composite, less overhead.

What the profile showed: per object the GPU work is a few ms, but a frame issued ~900 kernel
launches and ~200 host<->device syncs (nonzero / .any() / .item() in fragments, the refraction
loop and the visibility test), and every new fragment count could trigger a torch.compile
recompile. This path removes that overhead without touching the trained model:

  * static shape buckets: the covered-pixel count is rounded up to a fixed ladder of sizes
    (ratio sqrt(2)), padded entries are computed and thrown away. Each object syncs once to
    learn its pixel count (plus once more for glass pixels), nothing else.
  * CUDA graphs: the whole shading step (PoU disk gather + KAN + env lookups) for one
    (object, bucket) is captured once into a torch.cuda.CUDAGraph and replayed with a single
    launch. All graphs share one memory pool (they always run one after another).
  * sync-free refraction: the bounce loop runs on a fixed-size glass bucket with masks instead
    of nonzero/any; the BVH casts (Warp) and rasterization (nvdiffrast) stay outside the graphs.
  * visibility culling on the CPU (the matrices arrive from the CPU anyway).
"""
from __future__ import annotations

import math

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as Fn

from kanshader.render.refract import HitFrag, _l2s, _refract, _s2l, bg_lookup

MIN_BUCKET = 4096
GRAPH_MAX = 131072       # larger batches are shaded in GRAPH_MAX chunks by the same graph, so
                         # pool memory stays bounded and no huge-shape compiles happen


def bucket(n: int) -> int:
    """Smallest ladder size >= n (ladder: MIN_BUCKET * sqrt(2)^k, rounded to 1024)."""
    if n <= MIN_BUCKET:
        return MIN_BUCKET
    if n > GRAPH_MAX:
        return -(-n // GRAPH_MAX) * GRAPH_MAX
    k = math.ceil(2 * math.log2(n / MIN_BUCKET) - 1e-9)
    b = int(math.ceil(MIN_BUCKET * 2 ** (k / 2) / 1024) * 1024)
    return max(b, n)


class _ShadeGraph:
    """shade(fid, pc, n, view) -> [B,3] for one object at one fixed batch size, as a CUDA graph."""

    def __init__(self, obj, B: int, pool) -> None:
        dev = "cuda"
        self.fid = torch.zeros(B, dtype=torch.long, device=dev)
        self.pc = torch.zeros(B, 3, device=dev)
        self.n = torch.zeros(B, 3, device=dev)
        self.n[:, 2] = 1
        self.view = torch.zeros(B, 3, device=dev)
        self.view[:, 2] = 1
        shade = obj.shade

        def fn():
            return shade(HitFrag(fid=self.fid, pc=self.pc, n=self.n, view=self.view), layer=1)[:, :3]

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):                          # warm up (compile, caches) off-graph
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g, pool=pool):
            self.out = fn()

    def __call__(self, fid, pc, n, view):
        self.fid.copy_(fid)
        self.pc.copy_(pc)
        self.n.copy_(n)
        self.view.copy_(view)
        self.g.replay()
        return self.out.clone()                             # the pool is shared between graphs


class FastRenderer:
    def __init__(self, objs) -> None:
        self.objs = objs
        self.graphs: dict = {}
        self.pool = torch.cuda.graph_pool_handle()
        for o in objs:
            f = o.sc.field
            o._fast_glass = getattr(f, "refract", False) and getattr(f, "face_opacity", None) is not None
            o._bbox_np = o.bbox.cpu().numpy()

    def prewarm(self, log=print) -> None:
        """Capture every (object, bucket) graph up front, so no capture hitch happens live."""
        import time
        sizes, b = [], MIN_BUCKET
        while b <= GRAPH_MAX:
            sizes.append(b)
            b = bucket(b + 1)
        for o in self.objs:
            t0 = time.perf_counter()
            for B in sizes:
                fid = torch.zeros(B, dtype=torch.long, device="cuda")
                z = torch.zeros(B, 3, device="cuda")
                z[:, 2] = 1
                with torch.no_grad():
                    self._shade(o, fid, o.verts[o.tri[fid, 0].long()], z, z)
            torch.cuda.synchronize()
            log(f"[fast] {o.name}: {len(sizes)} graphs captured in {time.perf_counter() - t0:.1f}s")

    # ------------------------------------------------------------------ helpers
    def _shade(self, o, fid, pc, n, view):
        if fid.shape[0] > GRAPH_MAX:                        # bucket() made it a multiple
            return torch.cat([self._shade(o, fid[a:a + GRAPH_MAX], pc[a:a + GRAPH_MAX],
                                          n[a:a + GRAPH_MAX], view[a:a + GRAPH_MAX])
                              for a in range(0, fid.shape[0], GRAPH_MAX)])
        key = (o.name, fid.shape[0])
        g = self.graphs.get(key)
        if g is None:
            g = self.graphs[key] = _ShadeGraph(o, fid.shape[0], self.pool)
        return g(fid, pc, n, view)

    @staticmethod
    def _visible(o, VPn) -> bool:
        b = o._bbox_np
        c = np.stack(np.meshgrid(b[:, 0], b[:, 1], b[:, 2], indexing="ij"), -1).reshape(-1, 3)
        ch = np.concatenate([c, np.ones((8, 1))], 1) @ VPn.T
        w = ch[:, 3:4]
        if (w <= 0).all():
            return False
        n = ch[:, :3] / np.maximum(w, 1e-6)
        return not ((n[:, 0] < -1).all() or (n[:, 0] > 1).all()
                    or (n[:, 1] < -1).all() or (n[:, 1] > 1).all())

    def _surface(self, o, fid, bc, ok, pc0, n0, eye):
        """Fine (tessellated) position / normal from the BVH hit, coarse fallback on a miss."""
        field = o.sc.field
        fid = torch.where(ok, fid, torch.zeros_like(fid))
        vt = o.tri[fid].long()
        pc = torch.where(ok[:, None], (bc[:, :, None] * o.verts[vt]).sum(1), pc0)
        n = torch.where(ok[:, None], Fn.normalize((bc[:, :, None] * field.vn_t[0][vt]).sum(1), dim=-1), n0)
        return fid, pc, n

    def _refract(self, o, fid, pc, n, view, colors, valid):
        """Hybrid glass on a fixed-size bucket (same maths as render/refract.py, mask based)."""
        field = o.sc.field
        glass = valid & (field.face_opacity[fid] < 0.999)
        gi = torch.nonzero(glass)[:, 0]                     # sync #2 (glass pixel count)
        ng = gi.shape[0]
        if ng == 0:
            return colors
        Bg = bucket(ng)
        gp = torch.zeros(Bg, dtype=torch.long, device="cuda")
        gp[:ng] = gi
        ior, eps = float(field.ior), 1e-5
        f0 = ((ior - 1) / (ior + 1)) ** 2
        pos, nrm, d = pc[gp], n[gp], -view[gp]
        T = torch.ones(Bg, 1, device="cuda")
        done = torch.zeros(Bg, dtype=torch.bool, device="cuda")
        hit_face = torch.full((Bg,), -1, dtype=torch.long, device="cuda")
        hit_pos = torch.zeros_like(pos)
        hit_n = torch.zeros_like(pos)
        hit_dir = d.clone()
        vn = field.vn_t[0]
        for _ in range(int(field.max_bounces)):
            act = ~done
            entering = (d * nrm).sum(-1) < 0
            nf = torch.where(entering[:, None], nrm, -nrm)
            eta = torch.where(entering, 1.0 / ior, ior)[:, None]
            cosi = (-(d * nf).sum(-1, keepdim=True)).clamp(0, 1)
            Fr = f0 + (1 - f0) * (1 - cosi) ** 5
            dt, tir = _refract(d, nf, eta)
            dr_ = Fn.normalize(d - 2 * (d * nf).sum(-1, keepdim=True) * nf, dim=-1)
            dn = torch.where(tir[:, None], dr_, dt)
            T = torch.where(act[:, None], T * torch.where(tir[:, None], 1.0, 1 - Fr), T)
            o_ = pos + dn * eps
            t, face, bary = field.tracer.cast(o_, dn)
            miss = face < 0
            d = torch.where(act[:, None], dn, d)
            done = done | (act & miss)
            hit = act & ~miss
            fh = face.clamp(min=0)
            ph = o_ + t[:, None] * dn
            nh = Fn.normalize((bary[:, :, None] * vn[field.tri[fh].long()]).sum(1), dim=-1)
            isg = field.face_opacity[fh] < 0.999
            og, gl = hit & ~isg, hit & isg
            hit_face = torch.where(og, fh, hit_face)
            hit_pos = torch.where(og[:, None], ph, hit_pos)
            hit_n = torch.where(og[:, None], nh, hit_n)
            hit_dir = torch.where(og[:, None], dn, hit_dir)
            done = done | og
            pos = torch.where(gl[:, None], ph, pos)
            nrm = torch.where(gl[:, None], nh, nrm)
        Ct = bg_lookup(field.bg_logit, d)
        hk = hit_face >= 0
        ch = self._shade(o, hit_face.clamp(min=0), hit_pos, hit_n, -hit_dir)
        Ct = torch.where(hk[:, None], ch, Ct)
        res = _l2s(_s2l(colors[gp]) + T * _s2l(Ct)).clamp(0, 1)
        out = colors.clone()
        out[gi] = res[:ng]
        return out

    # ------------------------------------------------------------------ per object
    @torch.no_grad()
    def render_obj(self, o, VP, eye, h, w):
        clip = (o.cvh @ VP.T).contiguous()
        rast, _ = dr.rasterize(o.rc.ctx, clip[None], o.ct, resolution=[h, w])
        rflat = rast[0].reshape(-1, 4)
        idx = torch.nonzero(rflat[:, 3] > 0)[:, 0]          # sync #1 (covered pixel count)
        nc = idx.shape[0]
        rgba = torch.zeros((h * w, 4), device="cuda")
        depth = torch.ones(h * w, device="cuda")
        if nc == 0:
            return rgba.view(h, w, 4), depth.view(h, w)
        B = bucket(nc)
        ip = torch.zeros(B, dtype=torch.long, device="cuda")
        ip[:nc] = idx
        valid = torch.arange(B, device="cuda") < nc
        pos, _ = dr.interpolate(o.cv[None], rast, o.ct)
        nrm, _ = dr.interpolate(o.cvn, rast, o.ct)
        pc0 = pos[0].reshape(-1, 3)[ip]
        n0 = Fn.normalize(nrm[0].reshape(-1, 3)[ip], dim=-1)
        dirs = Fn.normalize(pc0 - eye, dim=-1)
        t, fid, bc = o.tracer.cast(eye.expand_as(dirs).contiguous(), dirs)
        fid, pc, n = self._surface(o, fid, bc, fid >= 0, pc0, n0, eye)
        view = Fn.normalize(eye - pc, dim=-1)
        col = self._shade(o, fid, pc, n, view)
        if o._fast_glass:
            col = self._refract(o, fid, pc, n, view, col, valid)
        rgba[idx] = torch.cat([col[:nc], torch.ones_like(col[:nc, :1])], 1)
        depth[idx] = rflat[idx, 2] * 0.5 + 0.5
        return rgba.view(h, w, 4), depth.view(h, w)

    @torch.no_grad()
    def composite(self, VP, eye, h, w):
        VPn = VP.double().cpu().numpy()
        cs, ds = [], []
        for o in self.objs:
            if not self._visible(o, VPn):
                continue
            c, d = self.render_obj(o, VP, eye, h, w)
            cs.append(c)
            ds.append(d)
        if not cs:
            return torch.zeros((h, w, 4), device="cuda"), torch.ones((h, w), device="cuda")
        if len(cs) == 1:
            return cs[0], ds[0]
        C = torch.stack(cs)
        D = torch.stack(ds)
        order = torch.argsort(D, dim=0)
        C = torch.gather(C, 0, order[..., None].expand_as(C))
        out = C[0]
        for k in range(1, C.shape[0]):
            out = out + (1 - out[..., 3:4]) * C[k]
        return out, D.min(0).values
