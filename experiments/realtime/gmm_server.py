"""2D-GMM-only render + paint server for the Blender add-on (anb_viewport.py).

No KAN, no environment map: a pixel's colour is the field's learned diffuse colour, the
normalized partition-of-unity (PoU) blend of the K candidate disks of its face,

    c(x) = sum_k a_k w_k(x) c_k / sum_k a_k w_k(x),   w_k = exp(-0.5 |S_k^-1 R_k^T (x - mu_k)|^2)

so a diffuse-only run (env.spec_mode=diffuse) is rendered exactly as it was trained.

Painting ADDS disks; nothing else in the model changes. A stroke (world points on the surface)
is resampled along its length; every sample becomes a new small isotropic disk on the surface
with the brush colour and a large amplitude a, so inside the stroke it dominates the PoU and the
stroke edge is where a*w_new = sum of the old weights (sharp, set by the new disk's scale, not by
the old disk spacing). Only the faces within reach of the new disks get them as candidates:
every face keeps its 16 trained candidates; a painted face additionally owns a row of up to
P_SLOTS painted-disk candidates (empty slots point at a null disk of amplitude 0). Faces that
were never painted have no row and render bit-identically to the trained model.

Protocol: the anb_viewport.py wire format (length-prefixed JSON; render replies RGBA + depth)
plus
  {"type":"paint","points":[[x,y,z],...],"width":w,"color":[r,g,b],"begin":bool}
        -> {"added":n,"stats":{...}}       (display-space colour 0..1; begin=True opens a stroke)
  {"type":"undo"} / {"type":"reset"} / {"type":"stats"}  -> {"stats":{...}}
  {"type":"bake",...}                       (proxy vertex colours, as anb_server.py)

usage (kanshader env, WSL):
  python experiments/realtime/gmm_server.py output/nerfsyn_hotdog_disks [--port 5577]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import time

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as Fn
from scipy.spatial import cKDTree

from kanshader.config import load_config
from kanshader.constants import CKPT_BEST_NAME, CONFIG_NAME, REGION_NPY_NAME, WSUM_CLAMP
from kanshader.eval import load_field
from kanshader.render.gather import disk_pose
from kanshader.render.raytrace import MeshTracer
from kanshader.scene import build_scene

P_SLOTS = 128           # max painted-disk candidates per painted face (sparse: painted faces only)
STEP = 1.5              # stroke resampling step, in units of the painted disk scale
AMP_BASE = 1e4          # painted-disk amplitude (trained disks have 1)
AMP_LAYER = 100.0       # a stroke over earlier paint gets 100x their amplitude, so it wins
MAX_LAYER = 10          # 1e4 * 100^10 = 1e24 stays far inside fp32
EDGE = math.sqrt(2 * math.log(AMP_BASE / 3.0))   # stroke half-width in units of the disk scale
BYTES_PER_DISK = 9 * 4  # trained disk = colour 3 + barycentric 3 + rotation 1 + scales 2 (fp32)


class GMMObject:
    def __init__(self, run: str, ctx: dr.RasterizeCudaContext) -> None:
        os.environ.setdefault("KANSHADER_NO_COMPILE", "1")    # the shader (KAN) is never run
        cfg = load_config(os.path.join(run, CONFIG_NAME), [])
        sc = build_scene(cfg, "cuda")
        ck = torch.load(os.path.join(run, CKPT_BEST_NAME), map_location="cuda", weights_only=False)
        load_field(ck, sc.field, sc.shader, sc.env, "cuda", strict=True,
                   region_npy=os.path.join(run, REGION_NPY_NAME))
        del ck
        f = sc.field
        if not hasattr(f, "face_cand"):
            raise SystemExit(f"{run} is not a disk (2D GMM) field")
        self.name = os.path.basename(os.path.normpath(run))
        self.ctx = ctx
        self.ops = sc.ops
        self.sig2 = float(f.sig2)
        with torch.no_grad():
            pose = disk_pose(f, sc.verts_t)
            self.verts = sc.verts_t.detach().contiguous()
            self.tri = f.tri.contiguous()
            self.vh = torch.cat([self.verts, torch.ones_like(self.verts[:, :1])], 1)
            n0 = f.N
            # trained disks [0, n0), null disk n0 (amplitude 0), painted disks after it
            self.base = dict(
                cen=pose.cen.detach(), t1=pose.t1e.detach(), t2=pose.t2e.detach(),
                is1=pose.is1.detach(), is2=pose.is2.detach(),
                amp=(pose.amp.detach() if pose.amp is not None
                     else torch.ones(n0, device="cuda")),
                col=torch.sigmoid(f.diffuse_logit).detach())
            null = dict(cen=torch.zeros(1, 3, device="cuda"), t1=torch.tensor([[1., 0, 0]], device="cuda"),
                        t2=torch.tensor([[0., 1, 0]], device="cuda"), is1=torch.ones(1, device="cuda"),
                        is2=torch.ones(1, device="cuda"), amp=torch.zeros(1, device="cuda"),
                        col=torch.zeros(1, 3, device="cuda"))
            self.base = {k: torch.cat([v, null[k]]).contiguous() for k, v in self.base.items()}
            self.n_base = n0
            self.null = n0
            self.cand_base = f.face_cand.contiguous()                         # [F,16]
            v = self.verts[self.tri.long()]                                   # [F,3,3]
            fn = torch.linalg.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
            self.face_area = 0.5 * fn.norm(dim=-1)
            self.face_n = Fn.normalize(fn, dim=-1)
            self.face_c = v.mean(1)
            self.face_r = (v - self.face_c[:, None]).norm(dim=-1).max(1).values   # circumradius-ish
        self.face_tree = cKDTree(self.face_c.cpu().numpy())
        self.max_face_r = float(self.face_r.max())
        self.tracer = MeshTracer(self.verts, self.tri)
        self.spacing = float(f.spacing)
        lo, hi = self.verts.min(0).values, self.verts.max(0).values
        self.bbox = torch.stack([lo, hi])
        self.reset()
        print(f"[gmm] {self.name}: {n0:,} disks, {len(self.tri):,} faces, spacing {self.spacing:.5f}",
              flush=True)

    # ---------------------------------------------------------------- state
    def reset(self) -> None:
        self.paint = {k: v[:0].clone() for k, v in self.base.items()}       # painted disks
        self.layer = torch.zeros(0, dtype=torch.int64, device="cuda")
        self.face_row = torch.full((len(self.tri),), -1, dtype=torch.int64, device="cuda")
        self.rows = torch.full((0, P_SLOTS), self.null, dtype=torch.int64, device="cuda")
        self.history = []                 # per stroke: (n_paint_before, n_rows_before, faces, old rows)
        self.stroke = None                # carry-over of the open stroke's resampling
        self._rebuild()

    def _rebuild(self) -> None:
        self.cur = {k: torch.cat([self.base[k], self.paint[k]]).contiguous() for k in self.base}

    def stats(self) -> dict:
        n = len(self.paint["cen"])
        return {"name": self.name, "base_disks": self.n_base, "painted_disks": n,
                "painted_faces": len(self.rows),
                "strokes": len(self.history), "added_kb": n * BYTES_PER_DISK / 1024,
                "base_mb": self.n_base * BYTES_PER_DISK / 2**20}

    # ---------------------------------------------------------------- render
    @torch.no_grad()
    def render(self, VP: torch.Tensor, h: int, w: int):
        clip = (self.vh @ VP.T).contiguous()
        rast, _ = dr.rasterize(self.ctx, clip[None], self.tri, resolution=[h, w])
        rast = rast[0]
        cov = rast[..., 3] > 0
        rgba = torch.zeros((h, w, 4), device="cuda")
        depth = torch.ones((h, w), device="cuda")
        if not bool(cov.any()):
            return rgba, depth
        r = rast[cov]
        fid = r[:, 3].long() - 1
        u, v = r[:, 0:1], r[:, 1:2]
        tv = self.verts[self.tri[fid].long()]                            # [M,3,3]
        pc = u * tv[:, 0] + v * tv[:, 1] + (1 - u - v) * tv[:, 2]
        out = self.color(pc, fid)
        rgba[cov] = torch.cat([out.clamp(0, 1), torch.ones_like(out[:, :1])], 1)
        depth = torch.where(cov, rast[..., 2] * 0.5 + 0.5, depth)
        return rgba, depth

    @torch.no_grad()
    def colors_at(self, pts: torch.Tensor):
        reach = float((self.bbox[1] - self.bbox[0]).norm()) * 0.02
        f, b = self.tracer.closest_face(pts.contiguous(), reach)
        ok = f >= 0
        f = f.clamp(min=0).long()
        pc = (b[:, :, None] * self.verts[self.tri[f].long()]).sum(1)
        return self.color(pc, f), ok

    def _pou(self, pc: torch.Tensor, cand: torch.Tensor):
        c = self.cur
        w = self.ops.pou_weights(pc.contiguous(), cand.contiguous(), c["cen"], c["t1"], c["t2"],
                                 self.sig2, c["is1"], c["is2"]) * c["amp"][cand]
        return self.ops.blend(w.contiguous(), cand.contiguous(), c["col"]), w.sum(1, keepdim=True)

    @torch.no_grad()
    def color(self, pc: torch.Tensor, fid: torch.Tensor) -> torch.Tensor:
        """PoU diffuse colour at surface points pc [M,3] on faces fid [M]: the face's 16 trained
        candidates plus, on painted faces, its painted-disk row (numerator / denominator add)."""
        out = torch.empty((len(fid), 3), device="cuda")
        for a in range(0, len(fid), 1 << 20):
            sl = slice(a, a + (1 << 20))
            num, den = self._pou(pc[sl], self.cand_base[fid[sl]])
            if len(self.rows):
                r = self.face_row[fid[sl]]
                m = r >= 0
                if bool(m.any()):
                    n2, d2 = self._pou(pc[sl][m], self.rows[r[m]])
                    num[m] += n2
                    den[m] += d2
            out[sl] = num / den.clamp(min=WSUM_CLAMP)
        return out.clamp(0, 1)

    # ---------------------------------------------------------------- paint
    def _resample(self, pts: np.ndarray, step: float) -> np.ndarray:
        """Points every `step` along the polyline, continuing the open stroke's arc length."""
        st = self.stroke
        if st["last"] is not None:
            pts = np.concatenate([st["last"][None], pts])
        out = []
        carry = st["carry"]
        for a, b in zip(pts[:-1], pts[1:]):
            seg = float(np.linalg.norm(b - a))
            if seg < 1e-12:
                continue
            s = step - carry
            while s <= seg:
                out.append(a + (b - a) * (s / seg))
                s += step
            carry = seg - (s - step)
        if st["last"] is None and len(pts):            # a stroke starts with a dab
            out.insert(0, pts[0])
        st["carry"] = carry
        st["last"] = pts[-1]
        return np.asarray(out, np.float64).reshape(-1, 3)

    @torch.no_grad()
    def paint_stroke(self, pts: np.ndarray, width: float, color, begin: bool) -> int:
        if begin or self.stroke is None:
            self.history.append((len(self.paint["cen"]), len(self.rows), [], []))
            self.stroke = {"carry": 0.0, "last": None, "prev": None}
        s = 0.5 * width / EDGE                         # disk scale: stroke edge at EDGE * s
        smp = self._resample(np.asarray(pts, np.float64).reshape(-1, 3), STEP * s)
        if len(smp) == 0:
            return 0
        p = torch.tensor(smp, dtype=torch.float32, device="cuda")
        f, b = self.tracer.closest_face(p.contiguous(), max(width, 4 * self.spacing))
        keep = f >= 0
        if not bool(keep.any()):
            return 0
        p, f, b = p[keep], f[keep].long(), b[keep]
        p = (b[:, :, None] * self.verts[self.tri[f].long()]).sum(1)     # exactly on the surface
        n = self.face_n[f]
        # in-plane frame: t1 along the stroke (any in-plane axis works, the disk is isotropic)
        prev = self.stroke["prev"]
        dirs = torch.zeros_like(p)
        if len(p) > 1:
            dirs[1:] = p[1:] - p[:-1]
            dirs[0] = dirs[1]
        elif prev is not None:
            dirs[0] = p[0] - prev
        a = torch.where((dirs.norm(dim=-1, keepdim=True) > 0), dirs, torch.tensor([[1., 0, 0]], device="cuda"))
        t1 = a - (a * n).sum(-1, keepdim=True) * n
        bad = t1.norm(dim=-1) < 1e-8
        alt = torch.where(n[:, :1].abs() < 0.9, torch.tensor([[1., 0, 0]], device="cuda").expand_as(n),
                          torch.tensor([[0., 1, 0]], device="cuda").expand_as(n))
        t1 = torch.where(bad[:, None], alt - (alt * n).sum(-1, keepdim=True) * n, t1)
        t1 = Fn.normalize(t1, dim=-1)
        t2 = torch.linalg.cross(n, t1)
        self.stroke["prev"] = p[-1].clone()

        # layer: one above the highest earlier paint this stroke covers (same stroke excluded)
        n_before = self.history[-1][0]
        reach = EDGE * s + 1e-9
        lay = 0
        if n_before > 0:
            old = cKDTree(self.paint["cen"][:n_before].cpu().numpy())
            hit = old.query_ball_point(p.cpu().numpy(), reach + 2 * EDGE * float(1 / self.paint["is1"][:n_before].min()))
            idx = sorted({i for h in hit for i in h})
            if idx:
                lay = int(self.layer[:n_before][torch.tensor(idx, device="cuda")].max()) + 1
        if len(self.paint["cen"]) > n_before:          # continuing stroke keeps its layer
            lay = max(lay, int(self.layer[n_before:].max()))
        lay = min(lay, MAX_LAYER)
        m = len(p)
        new = dict(cen=p, t1=t1, t2=t2, is1=torch.full((m,), 1 / s, device="cuda"),
                   is2=torch.full((m,), 1 / s, device="cuda"),
                   amp=torch.full((m,), AMP_BASE * AMP_LAYER ** lay, device="cuda"),
                   col=torch.tensor(color, dtype=torch.float32, device="cuda").clamp(0, 1).expand(m, 3))
        self.paint = {k: torch.cat([self.paint[k], new[k]]) for k in self.paint}
        self.layer = torch.cat([self.layer, torch.full((m,), lay, dtype=torch.int64, device="cuda")])
        self._assign_slots(p, s)
        self._rebuild()
        return m

    def _assign_slots(self, newp: torch.Tensor, s: float) -> None:
        """Faces within reach of the new disks: their paint slots := the P nearest painted
        disks (facing the same way) within reach of the face."""
        reach = EDGE * s * 1.5
        faces = self.face_tree.query_ball_point(newp.cpu().numpy(), reach + self.max_face_r)
        faces = np.unique(np.concatenate([np.asarray(x, np.int64) for x in faces] + [np.zeros(0, np.int64)]))
        if len(faces) == 0:
            return
        fi = torch.tensor(faces, device="cuda")
        hist = self.history[-1]
        old_r = self.face_row[fi].clone()
        hist[2].append(fi)
        hist[3].append((old_r, self.rows[old_r[old_r >= 0]].clone()))
        need = fi[old_r < 0]                                             # first paint on these faces
        if len(need):
            self.face_row[need] = torch.arange(len(self.rows), len(self.rows) + len(need), device="cuda")
            self.rows = torch.cat([self.rows, torch.full((len(need), P_SLOTS), self.null,
                                                         dtype=torch.int64, device="cuda")])
        pc = self.paint["cen"]
        ps = 1.0 / self.paint["is1"]                                     # per painted disk scale
        tree = cKDTree(pc.cpu().numpy())
        kq = min(len(pc), 2 * P_SLOTS)
        d, j = tree.query(self.face_c[fi].cpu().numpy(), k=kq)
        d = torch.tensor(np.asarray(d).reshape(len(faces), kq), dtype=torch.float32, device="cuda")
        j = torch.tensor(np.asarray(j).reshape(len(faces), kq), dtype=torch.int64, device="cuda")
        valid = j < len(pc)
        j = j.clamp(max=len(pc) - 1)
        facing = (self.face_n[fi][:, None, :] * self.face_n_of_paint(j)).sum(-1) > 0.3
        within = d <= EDGE * ps[j] * 1.5 + self.face_r[fi][:, None]
        ok = valid & facing & within
        key = torch.where(ok, d, torch.full_like(d, float("inf")))
        order = key.argsort(1)[:, :P_SLOTS]
        jj = torch.gather(j, 1, order)
        okk = torch.gather(ok, 1, order)
        rows = torch.where(okk, jj + self.n_base + 1, torch.full_like(jj, self.null))
        if rows.shape[1] < P_SLOTS:
            rows = torch.cat([rows, torch.full((len(faces), P_SLOTS - rows.shape[1]), self.null,
                                               dtype=torch.int64, device="cuda")], 1)
        self.rows[self.face_row[fi]] = rows

    def face_n_of_paint(self, j: torch.Tensor) -> torch.Tensor:
        return torch.linalg.cross(self.paint["t1"][j], self.paint["t2"][j])

    def undo(self) -> None:
        if not self.history:
            return
        n_before, r_before, faces, saved = self.history.pop()
        for fi, (old_r, old_rows) in zip(reversed(faces), reversed(saved)):
            self.rows[old_r[old_r >= 0]] = old_rows
            self.face_row[fi] = old_r
        self.rows = self.rows[:r_before]
        self.paint = {k: v[:n_before] for k, v in self.paint.items()}
        self.layer = self.layer[:n_before]
        self.stroke = None
        self._rebuild()


# -------------------------------------------------------------------- server
def matrices(req):
    V = torch.tensor(req["view"], dtype=torch.float64).reshape(4, 4)
    P = torch.tensor(req["proj"], dtype=torch.float64).reshape(4, 4)
    return (P @ V).float().cuda()


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("client closed")
        buf += chunk
    return bytes(buf)


def send_json(conn, obj, tail=b""):
    head = json.dumps(obj).encode()
    conn.sendall(struct.pack("<I", len(head)) + head + tail)


def handle(conn, obj: GMMObject, req: dict) -> None:
    t = req.get("type")
    if t == "paint":
        t0 = time.perf_counter()
        n = obj.paint_stroke(req["points"], float(req["width"]), req["color"], bool(req.get("begin")))
        st = obj.stats()
        print(f"[gmm] paint +{n} disks ({(time.perf_counter() - t0) * 1000:.0f} ms), "
              f"total painted {st['painted_disks']:,}", flush=True)
        send_json(conn, {"added": n, "stats": st})
    elif t in ("undo", "reset", "stats"):
        if t == "undo":
            obj.undo()
        elif t == "reset":
            obj.reset()
        send_json(conn, {"stats": obj.stats()})
    elif t == "bake":
        n = int(req["n"])
        raw = np.frombuffer(recv_exact(conn, n * 24), np.float32).reshape(n, 6)
        if n:
            c, ok = obj.colors_at(torch.from_numpy(raw[:, :3].copy()).cuda())
            rgb = torch.where(ok[:, None], c, torch.zeros_like(c)).cpu().numpy().astype(np.float32)
            k = int(ok.sum())
        else:
            rgb, k = np.zeros((0, 3), np.float32), 0
        send_json(conn, {"n": n, "ok": k, "found": True}, rgb.tobytes())
    else:                                             # render
        h, w = int(req["h"]), int(req["w"])
        t0 = time.perf_counter()
        rgba, depth = obj.render(matrices(req), h, w)
        px = (rgba.clamp(0, 1) * 255 + 0.5).to(torch.uint8).cpu().numpy().tobytes()
        dp = depth.float().cpu().numpy().tobytes()
        send_json(conn, {"w": w, "h": h, "ms": (time.perf_counter() - t0) * 1000}, px + dp)


def serve(obj: GMMObject, host: str, port: int) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(4)
    print(f"[gmm] listening on {host}:{port}", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[gmm] client {addr}", flush=True)
        try:
            while True:
                n = struct.unpack("<I", recv_exact(conn, 4))[0]
                handle(conn, obj, json.loads(recv_exact(conn, n)))
        except (ConnectionError, OSError) as e:
            print(f"[gmm] client gone ({e})", flush=True)
        finally:
            conn.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5577)
    a = ap.parse_args()
    obj = GMMObject(a.run, dr.RasterizeCudaContext())
    serve(obj, a.host, a.port)


if __name__ == "__main__":
    main()
