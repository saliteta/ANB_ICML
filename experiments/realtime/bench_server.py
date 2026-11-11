"""FPS benchmark of the render-server path on a fixed camera path (orbit + close-ups) around the
showcase table, all 6 baked objects. One warm pass over the path first (compiles excluded),
then the timed pass. usage: python experiments/realtime/bench_server.py [--fast] [--save out.npz]"""
import argparse, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import nvdiffrast.torch as dr
from anb_server import BakedObject, composite, matrices

T = ["USDShaderBallForGltf", "ChronographWatch", "AnisotropyBarnLamp", "ToyCar", "SunglassesKhronos", "DamagedHelmet"]


def cameras(w, h):
    out = []
    tgt_all = np.array([0.0, 0.0, 0.85])
    path = [(tgt_all, 3.0, math.radians(a), math.radians(28)) for a in range(0, 360, 10)]
    for tx, ty in ((-0.5, 0.2), (0.5, -0.2), (0.0, 0.2)):                     # close-ups
        path.append((np.array([tx, ty, 0.88]), 0.8, math.radians(-60), math.radians(20)))
    for tgt, dist, az, el in path:
        eye = tgt + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        f = (tgt - eye) / np.linalg.norm(tgt - eye); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        V = np.eye(4); V[0, :3], V[1, :3], V[2, :3] = r, u, -f; V[:3, 3] = -V[:3, :3] @ eye
        fy = 1 / math.tan(math.radians(35) / 2); fx = fy * h / w; n, fa = 0.05, 100.0
        P = np.array([[fx, 0, 0, 0], [0, fy, 0, 0], [0, 0, (fa + n) / (n - fa), 2 * fa * n / (n - fa)], [0, 0, -1, 0]])
        out.append(matrices({"view": V.ravel().tolist(), "proj": P.ravel().tolist()}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    ctx = dr.RasterizeCudaContext()
    objs = [BakedObject(f"output/multi_{t}", ctx) for t in T]
    if a.fast:
        from fast_render import FastRenderer
        fr = FastRenderer(objs)
        render = fr.composite
    else:
        render = lambda VP, eye, h, w: composite(objs, VP, eye, h, w)
    saved = {}
    for (w, h) in ((1039, 386), (1920, 1080)):
        cams = cameras(w, h)
        for _ in range(2):                                     # warm passes (compiles, buckets)
            for VP, eye in cams:
                render(VP, eye, h, w)
        torch.cuda.synchronize()
        ts = []
        for k, (VP, eye) in enumerate(cams):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            rgba, depth = render(VP, eye, h, w)
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
            if k in (0, 9, 36, 37):
                saved[f"{w}x{h}_{k}"] = rgba.cpu().numpy()
        ts = np.array(ts) * 1000
        print(f"[bench] {'FAST' if a.fast else 'BEFORE'} {w}x{h}: mean {ts.mean():.1f} ms "
              f"({1000 / ts.mean():.1f} FPS), median {np.median(ts):.1f} ms, p95 {np.percentile(ts, 95):.1f} ms, "
              f"max {ts.max():.1f} ms over {len(ts)} views", flush=True)
    if a.save:
        np.savez_compressed(a.save, **saved)


if __name__ == "__main__":
    main()
