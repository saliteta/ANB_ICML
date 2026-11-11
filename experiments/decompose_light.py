"""Decompose a mip_sum run's rendered light into its terms, per test view.

  linear light = diffuse  +  gate * strength * sum_l w_l Env_l(omega_r)  +  residual
                 (disks)      (env-only specular, KAN picks blur levels)    (KAN + omega_r)

Per view, one row of panels (each term on its own, shown through the run's tone curve, except
the signed residual and the maps):
  GT | render | diffuse | env specular | residual (+ red / - blue, |r| scaled to the row max) |
  material gate (grey) | mean blur level (0 sharp ... L-1 blurriest, as a colour ramp)

Energy shares (printed and written to stats.txt): mean linear-light contribution of each term over
covered pixels, and |residual| relative to the total.

usage (kanshader env):
  python experiments/decompose_light.py <run_dir> [--views 0 50 100 150] [--env name=table.npy]
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("KANSHADER_NO_COMPILE", "1")

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as Fn

import kanshader.shading.shader as S
from kanshader.config import load_config
from kanshader.constants import CKPT_BEST_NAME, CONFIG_NAME, REGION_NPY_NAME
from kanshader.data.blender import load_gt
from kanshader.eval import load_field
from kanshader.scene import build_scene, make_render_fns


def tone(sh, lin: torch.Tensor) -> torch.Tensor:
    lin = lin.clamp(min=0)
    if getattr(sh, "legacy_srgb", False) or getattr(sh, "tone", "learned") == "srgb":
        return S._lin_to_srgb(lin.clamp(0, 1))
    return (sh.log_exposure.exp() * lin.clamp(min=1e-6) ** sh.log_gamma.exp()).clamp(0, 1)


def ramp(t: torch.Tensor) -> torch.Tensor:
    """[N] in [0,1] -> [N,3] blue (0, sharp) -> green -> red (1, blurry)."""
    return torch.stack([t.clamp(0, 1), 1 - (2 * t - 1).abs(), (1 - t).clamp(0, 1)], -1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--views", type=int, nargs="+", default=[0, 50, 100, 150])
    ap.add_argument("--env", default="", help="name=table.npy: decompose under a swapped env map")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = load_config(os.path.join(args.run, CONFIG_NAME), [])
    sc = build_scene(cfg, "cuda")
    ck = torch.load(os.path.join(args.run, CKPT_BEST_NAME), map_location="cuda", weights_only=False)
    load_field(ck, sc.field, sc.shader, sc.env, "cuda", strict=True,
               region_npy=os.path.join(args.run, REGION_NPY_NAME))
    sh = sc.shader
    if not getattr(sh, "mip_sum", False):
        raise SystemExit("not a mip_sum run")
    tag = "train_env"
    if args.env:
        tag, path = args.env.split("=", 1)
        sc.env.env_base.copy_(torch.as_tensor(np.load(path), device="cuda")[None])
    out = args.out or os.path.join(args.run, f"decomp_{tag}")
    os.makedirs(out, exist_ok=True)

    L = int(sh.head_lvl.out_features)
    lvl_w: list = []
    sh.head_lvl.register_forward_hook(lambda m, i, o: lvl_w.append(torch.softmax(o, -1).detach()))
    fns = make_render_fns(sc, cfg)
    bg = 1.0 if cfg.paths.white_bg else 0.0
    H, W = sc.cameras.H, sc.cameras.W
    tot = {k: 0.0 for k in ("diffuse", "env_spec", "residual_pos", "residual_neg", "abs_residual",
                            "total")}
    lvl_hist = torch.zeros(L, device="cuda")
    npx = 0
    rows = []
    for v in args.views:
        c2w, path = sc.cameras.test[v]
        layers0 = sc.renderer.layers
        with torch.no_grad():
            img = fns.render(c2w)                           # the full (layered) render
        sc.renderer.layers = 1                              # terms: the FRONT surface only
        S.DECOMP = {}
        lvl_w.clear()
        with torch.no_grad():
            fns.render_capture(c2w)
        sc.renderer.layers = layers0
        cov = fns.capture["cov"]
        D = {k: torch.cat(x) for k, x in S.DECOMP.items()}
        S.DECOMP = None
        wl = torch.cat(lvl_w)                                          # [Ncov,L]
        d, s, r, g = D["diffuse"], D["env_spec"], D["residual"], D["gate"]

        def canvas(px: torch.Tensor, fill: float = bg) -> torch.Tensor:
            im = torch.full((H, W, 3), fill, device="cuda")
            im[cov] = px
            return im.flip(0)

        rmax = float(r.abs().amax().clamp(min=1e-6))
        rl = r.mean(-1, keepdim=True) / rmax                            # signed, [-1,1]
        rvis = torch.cat([rl.clamp(min=0), torch.zeros_like(rl), (-rl).clamp(min=0)], -1)
        mean_lvl = (wl * torch.arange(L, device="cuda")).sum(1) / max(1, L - 1)
        panels = [load_gt(path, "cuda", cfg.paths.white_bg), img,
                  canvas(tone(sh, d)), canvas(tone(sh, s)), canvas(rvis, 0.0),
                  canvas(g.expand(-1, 3), 0.0), canvas(ramp(mean_lvl), 0.0)]
        rows.append(torch.cat(panels, 1))
        for name, im in zip(("gt", "render", "diffuse", "env_spec", "residual_signed", "gate",
                             "blur_level"), panels):
            imageio.imwrite(os.path.join(out, f"view{v:03d}_{name}.png"),
                            (im.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())
        tot["diffuse"] += float(d.sum())
        tot["env_spec"] += float(s.sum())
        tot["residual_pos"] += float(r.clamp(min=0).sum())
        tot["residual_neg"] += float(r.clamp(max=0).sum())
        tot["abs_residual"] += float(r.abs().sum())
        tot["total"] += float((d + s + r).clamp(min=0).sum())
        lvl_hist += wl.sum(0)
        npx += len(d)

    grid = torch.cat(rows, 0)
    grid = Fn.interpolate(grid.permute(2, 0, 1)[None], scale_factor=0.5, mode="area")[0]
    imageio.imwrite(os.path.join(out, "grid.png"),
                    (grid.permute(1, 2, 0).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())
    T = tot["total"]
    lines = [f"run {args.run}  env {tag}  views {args.views}  residual_on={getattr(sh, 'res_on', False)}",
             f"share of linear light (sum over covered pixels / total):",
             f"  diffuse        {tot['diffuse'] / T:7.1%}",
             f"  env specular   {tot['env_spec'] / T:7.1%}",
             f"  residual  +    {tot['residual_pos'] / T:7.1%}",
             f"  residual  -    {tot['residual_neg'] / T:7.1%}",
             f"  |residual|     {tot['abs_residual'] / T:7.1%}",
             f"mean blur-level weights (0 = 256x512 ... {L - 1} = coarsest): "
             + " ".join(f"{x:.3f}" for x in (lvl_hist / npx).tolist())]
    if getattr(sh, "tone", "learned") == "learned":
        lines.append(f"tone: exposure {float(sh.log_exposure.exp()):.3f} gamma "
                     f"{float(sh.log_gamma.exp()):.3f}")
    txt = "\n".join(lines)
    open(os.path.join(out, "stats.txt"), "w").write(txt + "\n")
    print(txt)
    print(f"[decomp] panels: GT | render | diffuse | env specular | residual(+red/-blue) | gate | "
          f"blur level -> {out}/grid.png", flush=True)


if __name__ == "__main__":
    main()
