"""The training loop.

One optimizer, six parameter groups in a frozen order, hold-then-cosine LR, gradient
accumulation over `accum_views` rendered views, `lerp(L1, 1-SSIM)` loss, a periodic eval on a
25-frame strided test subset that selects the best checkpoint, and the adaptive env-map
allocator polled at the top of every iteration.

Everything that made the source loop long is gone: the diffuse/MLP warm-up curricula, the
freeze milestones, the viser viewer, the per-phase profiler, the overfit modes and every
diagnostic dump except the per-disk error probe (which the env allocator needs).
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as Fn
from torchmetrics.image import StructuralSimilarityIndexMeasure
from tqdm import trange

from kanshader.config import Config, save_config
from kanshader.constants import (
    ADAM_BETAS,
    ADAM_EPS,
    BEST_PSNR_INIT,
    CKPT_BEST_NAME,
    CKPT_FINAL_NAME,
    CONFIG_NAME,
    IN_TRAIN_EVAL_NMAX,
    IN_TRAIN_EVAL_SAVE,
    METRIC_DATA_RANGE,
    RENDERS_DIR,
    VIEW_SAMPLING_SEED,
    WEIGHT_DECAY,
)
from kanshader.data.blender import load_gt, load_mask
from kanshader.eval import DiskErrorProbe, Evaluator, field_state
from kanshader.scene import Scene, make_render_fns


MIP_SUM_REFL_INIT = -2.0
SPLITSUM_LR = 0.01             # nvdiffrec learning_rate[1] (materials + light)


def diffuse_boost(step: int, optim) -> float:
    """x boost at step 0, cosine down to x1 at diffuse_boost_steps."""
    b, n = float(optim.diffuse_boost), int(optim.diffuse_boost_steps)
    if b == 1.0 or n <= 0 or step >= n:
        return 1.0
    return 1.0 + (b - 1.0) * 0.5 * (1.0 + math.cos(math.pi * step / n))


def lr_factor(step: int, steps: int, lr_decay: float, lr_decay_start: float) -> float:
    """Hold at the base LR for the first `lr_decay_start` of training, then cosine-anneal to
    `lr_decay` x base by the final step. Every group is scaled by the SAME factor.

    `s` uses the 0-indexed loop counter over `steps-1`, so s spans exactly [0,1]; f is 1.0 at
    s == lr_decay_start and exactly lr_decay at s == 1. The source's legacy geometric branch
    (lr_decay_start <= 0) is deleted.
    """
    if lr_decay == 1.0:                                    # schedule disabled
        return 1.0
    if lr_decay_start <= 0.0:
        raise ValueError("optim.lr_decay_start must be > 0 (the geometric schedule is deleted)")
    s = step / max(1, steps - 1)
    if s < lr_decay_start:
        return 1.0
    p = (s - lr_decay_start) / max(1e-6, 1.0 - lr_decay_start)
    return lr_decay + (1.0 - lr_decay) * 0.5 * (1.0 + math.cos(math.pi * p))


def build_optimizer(scene: Scene, cfg: Config) -> tuple[torch.optim.Adam, list[float]]:
    """Adam over the frozen six-group order (see DiskField.param_groups).

    eps=1e-15 is seven orders below the torch default and is load-bearing: a disk is touched by
    a handful of fragments and the loss is divided by accum, so the default eps damps those
    gradients. Betas are the defaults and no group carries weight decay.
    """
    # scene.shader is the RAW module; the compiled wrapper shares the same Parameter objects,
    # but the optimizer must hold the canonical handle.
    tone = [p for n, p in scene.shader.named_parameters()
            if (n in ("log_exposure", "log_gamma") and getattr(scene.shader, "tone", "learned") == "learned")
            or n == "bg_logit"]
    ss = [p for n, p in scene.shader.named_parameters() if n.startswith("ss.")]
    tone_ids = {id(p) for p in tone + ss}
    groups = scene.field.param_groups(
        cfg.optim, [p for p in scene.shader.parameters() if id(p) not in tone_ids])
    if getattr(scene.field, "sh_rest", None) is not None:   # per-disk SH (field.sh_degree)
        groups.append({"params": [scene.field.sh_rest], "lr": float(cfg.field.sh_lr), "weight_decay": 0.0})
    if tone:                                   # global camera response (mip_sum): own, faster lr
        groups.append({"params": tone, "lr": float(cfg.optim.lr_diffuse), "weight_decay": 0.0})
    if ss:                                     # splitsum light + per-disk ks: nvdiffrec's mat lr
        groups.append({"params": ss, "lr": SPLITSUM_LR, "weight_decay": 0.0})
    if scene.verts_t.requires_grad:            # trainable mesh vertices (optim.lr_verts)
        groups.append({"params": [scene.verts_t], "lr": float(cfg.optim.lr_verts), "weight_decay": 0.0})
    opt = torch.optim.Adam(groups, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=WEIGHT_DECAY)
    base_lrs = [g["lr"] for g in opt.param_groups]         # zipped POSITIONALLY with the groups
    return opt, base_lrs


def _export_mesh(scene: Scene, path: str) -> None:
    """Final trained vertices + the fixed vertex normals and faces -> binary PLY."""
    from plyfile import PlyData, PlyElement
    V = scene.verts_t.detach().cpu().numpy()
    N = scene.field.vn_t[0].detach().cpu().numpy()
    F = scene.field.tri.cpu().numpy().astype(np.int32)
    vd = np.empty(len(V), dtype=[(k, "f4") for k in ("x", "y", "z", "nx", "ny", "nz")])
    for i, k in enumerate("xyz"):
        vd[k], vd["n" + k] = V[:, i], N[:, i]
    fd = np.empty(len(F), dtype=[("vertex_indices", "i4", (3,))])
    fd["vertex_indices"] = F
    PlyData([PlyElement.describe(vd, "vertex"), PlyElement.describe(fd, "face")]).write(path)
    print(f"[mesh] trained mesh -> {path}", flush=True)


def run_training(scene: Scene, cfg: Config) -> float:
    """Train `scene` in place. Returns the best in-training eval PSNR."""
    dev = scene.dev
    out_dir = cfg.paths.out_dir
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, RENDERS_DIR), exist_ok=True)
    # The resolved config is written ONCE, at the top of training: it is the ground truth a later
    # eval run rebuilds the scene from, and an eval run must never overwrite it.
    save_config(cfg, os.path.join(out_dir, CONFIG_NAME))

    field, env = scene.field, scene.env
    train_frames, test_frames = scene.cameras.train, scene.cameras.test
    steps = int(cfg.optim.steps)
    accum = max(1, int(cfg.optim.accum_views))

    if getattr(field, "refract", False):
        # hybrid glass: glass disks start with (almost) no diffuse colour -- the model's colour on
        # glass is the reflection; transmission is traced
        with torch.no_grad():
            gd = field.face_opacity[field.face_of_disk] < 0.999
            field.diffuse_logit[gd] = math.log(0.02 / 0.98)
        print(f"[refract] {int(gd.sum()):,} glass disks, IOR {field.ior}, "
              f"{field.max_bounces} bounces", flush=True)
    if getattr(scene.shader, "mip_sum", False):
        # the env specular is at full strength from step 0 (no zero-init head), so start the
        # material gate mostly closed (sigmoid(-2) ~ 0.12) instead of the original 0.98
        with torch.no_grad():
            field.refl_logit.fill_(MIP_SUM_REFL_INIT)
    lr_verts = float(getattr(cfg.optim, "lr_verts", 0.0))
    w_nalign = float(getattr(cfg.optim, "normal_align", 0.0))
    if lr_verts > 0:                                       # mesh refinement: vertices trainable
        scene.verts_t = torch.nn.Parameter(scene.verts_t.detach().clone())
    nalign = None
    if w_nalign > 0:
        tri_l = field.tri.long()                           # [F,3] rasterized (tessellated) faces
        vn = field.vn_t[0]                                 # [V,3] fixed authored vertex normals
        n_ctr = Fn.normalize(vn[tri_l].sum(1), dim=-1)     # interpolated normal at the face centre

        def face_normals(v):
            a, b, c = v[tri_l[:, 0]], v[tri_l[:, 1]], v[tri_l[:, 2]]
            return Fn.normalize(torch.cross(b - a, c - a, dim=-1), dim=-1)

        with torch.no_grad():                              # ONE global sign: winding vs normals
            d0 = (face_normals(scene.verts_t) * n_ctr).sum(-1)
            nsign = 1.0 if float(d0.sum()) >= 0 else -1.0
            d0 = d0 * nsign
            ang = torch.rad2deg(torch.acos(d0.clamp(-1, 1)))
        print(f"[nalign] weight {w_nalign}, winding sign {nsign:+.0f}, init face/vertex-normal "
              f"angle median {float(ang.median()):.1f} deg, p90 {float(ang[::max(1, len(ang) // 2**23)].quantile(0.9)):.1f} deg, "
              f"flipped {float((d0 < 0).float().mean()):.1%}", flush=True)

        def nalign(v):
            return (1.0 - nsign * (face_normals(v) * n_ctr).sum(-1)).mean()
    if lr_verts > 0 or nalign is not None:
        print(f"[mesh] trainable verts: lr {lr_verts} ({'ON' if lr_verts > 0 else 'OFF'})", flush=True)
        verts0 = scene.verts_t.detach().clone()
    opt, base_lrs = build_optimizer(scene, cfg)
    fns = make_render_fns(scene, cfg)

    # Separate SSIM instance from the Evaluator's: this one is inside the loss.
    ssim = StructuralSimilarityIndexMeasure(data_range=METRIC_DATA_RANGE).to(dev)
    evaluator = Evaluator(cfg, dev, fns.render, test_frames, train_frames)
    loss_mask = bool(getattr(cfg.optim, "loss_mask", False))
    probe = DiskErrorProbe(render_capture_fn=fns.render_capture, capture=fns.capture,
                           load_gt_fn=lambda p: load_gt(p, dev, cfg.paths.white_bg),
                           train_frames=train_frames, n_disks=field.N, dev=dev,
                           load_mask_fn=(lambda p: load_mask(p, dev)) if loss_mask else None)
    if loss_mask:                                          # per-pixel SSIM map for the masked loss
        # STATELESS functional form (same Gaussian 11 / 1.5 window as the metric): the Metric
        # object with return_full_image=True appends every map to its state -> memory leak.
        from torchmetrics.functional.image import structural_similarity_index_measure as _ssim_fn

        def ssim_map(a, b):
            return _ssim_fn(a, b, data_range=METRIC_DATA_RANGE, return_full_image=True,
                            reduction="none")

    ctrl = None
    if getattr(field, "adaptive", False):
        from kanshader.geometry.adapt import DensityController
        ctrl = DensityController(field, opt, cfg.adapt, steps, probe=probe, env=env)
        print(f"[adapt] weight={cfg.adapt.weight} prune={cfg.adapt.prune} "
              f"densify={cfg.adapt.densify} score={cfg.adapt.score} rounds every "
              f"{cfg.adapt.every} views in [{cfg.adapt.start}, {ctrl.stop}]", flush=True)

    # GT preload. Unlike the source (which trained against GT over BLACK while evaluating over
    # white), both paths use cfg.paths.white_bg -- inert on every reported run, see README.
    gts = [load_gt(p, dev, cfg.paths.white_bg) for _, p in train_frames]
    masks = [load_mask(p, dev) for _, p in train_frames] if loss_mask else None
    if loss_mask:
        print(f"[train] masked loss: mean mask coverage "
              f"{float(torch.stack([m.mean() for m in masks]).mean()):.1%}", flush=True)
    gt_alpha = None
    if cfg.alpha.enabled and cfg.alpha.mode == "learned":  # GT coverage/opacity for the alpha loss
        import imageio.v2 as _iio
        gt_alpha = []
        for _, p in train_frames:
            g = _iio.imread(p)
            gt_alpha.append(torch.tensor(g[..., 3].astype(np.float32) / 255.0, device=dev)
                            if g.ndim == 3 and g.shape[-1] == 4 else None)

    # scene.shader_c is the (possibly compiled) forward handle; scene.shader is always the raw
    # module and is what the optimizer, the checkpoint and env.grow() go through.
    compiled = scene.shader_c is not scene.shader
    print(f"[train] {steps} steps, accum {accum} views ({steps // accum} optimizer steps), "
          f"ssaa {cfg.optim.ssaa}, lr hold {cfg.optim.lr_decay_start:.0%} then cosine to "
          f"x{cfg.optim.lr_decay}, shader compile {'ON' if compiled else 'OFF'}", flush=True)

    viewer = None
    if cfg.viewer.enabled:
        from kanshader.viewer import LiveViewer            # viser is an optional dependency
        viewer = LiveViewer(cfg.viewer, scene.cameras, fns.render, steps)

    best_psnr = BEST_PSNR_INIT
    rng = np.random.default_rng(VIEW_SAMPLING_SEED)        # ONE integers() draw per iteration
    opt.zero_grad(set_to_none=True)
    t0 = time.time()

    pbar = trange(steps)
    for step in pbar:
        # Allocator poll BEFORE the forward pass, so the step at the milestone already renders
        # with the new map layout. A failed grow() is a no-op and is retried next interval.
        if env.can_grow() and step > 0 and step % int(cfg.env.interval) == 0:
            grown = env.grow(step, probe.disk_error_attrib, out_dir)
            if grown and getattr(scene.shader, "splitsum", False):
                scene.shader.ss.copy_map(env.n - 1, env.last_parent)   # warm-start the cubemap

        rs = getattr(scene.shader, "res_start", -1)
        if rs >= 0 and step == rs and not scene.shader.res_on:
            scene.shader.res_on = True                     # residual-light branch joins here
            print(f"[residual] residual light branch ON at step {step}", flush=True)
        i = int(rng.integers(len(train_frames)))           # uniform WITH replacement, not an epoch
        c2w = train_frames[i][0]
        gt = gts[i]

        img = fns.render(c2w)
        if loss_mask:                                      # loss only inside the GT mask
            m = masks[i]
            msum = m.sum().clamp_min(1.0)
            l1 = ((img - gt).abs() * m).sum() / (3 * msum)
            _, smap = ssim_map(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
            ss_l = 1 - (smap[0].mean(0) * m[..., 0]).sum() / msum
        else:
            l1 = Fn.l1_loss(img, gt)                                              # HWC
            ss_l = 1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])  # [1,3,H,W]
        loss = torch.lerp(l1, ss_l, cfg.optim.ssim_lambda)   # (1-lam)*L1 + lam*(1-SSIM)
        if gt_alpha is not None and gt_alpha[i] is not None and scene.renderer.last_alpha is not None:
            loss = loss + cfg.alpha.loss_weight * Fn.l1_loss(scene.renderer.last_alpha, gt_alpha[i])

        if getattr(scene.shader, "splitsum", False):       # nvdiffrec's light white-balance reg
            loss = loss + scene.shader.ss.regularizer(int(env.n))
        if nalign is not None:
            l_na = nalign(scene.verts_t)
            loss = loss + w_nalign * l_na
        # /accum gives the MEAN loss over the window, so the effective LR is independent of it.
        (loss / accum).backward()

        f = lr_factor(step, steps, cfg.optim.lr_decay, cfg.optim.lr_decay_start)
        for g, b in zip(opt.param_groups, base_lrs):       # applied AFTER backward, BEFORE step
            g["lr"] = b * f
        boost = diffuse_boost(step, cfg.optim)
        if boost != 1.0:                                   # group 0 is diffuse_logit
            opt.param_groups[0]["lr"] *= boost
        if (step + 1) % accum == 0:                        # a trailing partial window is dropped
            de = int(cfg.optim.diag_every)
            diag = de > 0 and ((step + 1) % de < accum)
            if diag:
                gd = field.diffuse_logit.grad
                before = field.diffuse_logit.detach().clone()
            opt.step()
            if getattr(scene.shader, "splitsum", False):   # nvdiffrec: light >= 0, ks in range
                scene.shader.ss.clamp_()
            if diag:
                gn = (gd.reshape(-1, 3).norm(dim=1) if gd is not None
                      else torch.zeros(field.diffuse_logit.numel() // 3, device=dev))
                hit = gn > 0
                mv = (field.diffuse_logit.detach() - before).reshape(-1, 3).norm(dim=1)
                col = torch.sigmoid(field.diffuse_logit.detach()).reshape(-1, 3)
                print(f"[diag @{step + 1}] diffuse lr {opt.param_groups[0]['lr']:.3g} | disks with "
                      f"grad {float(hit.float().mean()):.1%} | |g| med {float(gn[hit].median()) if hit.any() else 0:.2e} "
                      f"| logit step med {float(mv[hit].median()) if hit.any() else 0:.3f} | mean colour "
                      f"{[round(x, 3) for x in col.mean(0).tolist()]}", flush=True)
            opt.zero_grad(set_to_none=True)
            if ctrl is not None and ctrl.due(step + 1):     # grads are empty here: safe to resize
                ctrl.step(step + 1)

        pbar.set_postfix(loss=f"{loss.item():.4f}", best=f"{best_psnr:.2f}")
        if (step + 1) % max(1, steps // 10) == 0 or step == 0:
            pbar.write(f"step {step+1}/{steps} loss={loss.item():.4f} lr_x{f:.3f} "
                       f"({(step+1)/(time.time()-t0):.1f} it/s)")
            if nalign is not None or lr_verts > 0:
                with torch.no_grad():
                    dv = (scene.verts_t - verts0).norm(dim=1)
                    na = float(nalign(scene.verts_t)) if nalign is not None else float("nan")
                pbar.write(f"    [mesh] nalign {na:.4f} | vertex move mean {float(dv.mean()):.2e} "
                           f"max {float(dv.max()):.2e}")

        if (step + 1) % int(cfg.eval.eval_every) == 0 or step == steps - 1:
            # Best-checkpoint selection is DEFINED on this 25-frame strided test subset; it reads
            # low versus the full test set, so never report from these logs.
            p = evaluator.evaluate(step + 1, test_frames, "test", nmax=IN_TRAIN_EVAL_NMAX,
                                   save=IN_TRAIN_EVAL_SAVE, ssaa=cfg.eval.eval_ssaa)
            if p > best_psnr:                              # strict >: keep the FIRST of any tie
                best_psnr = p
                torch.save(field_state(field, scene.shader, env, verts=scene.verts_t),
                           os.path.join(out_dir, CKPT_BEST_NAME))
                print(f"    -> new best {p:.2f} dB -> {CKPT_BEST_NAME}", flush=True)

        if viewer is not None:                             # renders on this thread, after the step
            viewer.tick(step, loss.item(), best_psnr, env.n)

    if ctrl is not None:
        print(f"[adapt] final N {field.N:,}", flush=True)
    elapsed = time.time() - t0
    print(f"[train] {steps} steps in {elapsed/60:.1f} min "
          f"({1000*elapsed/max(1, steps):.1f} ms/step)", flush=True)
    torch.save(field_state(field, scene.shader, env, verts=scene.verts_t), os.path.join(out_dir, CKPT_FINAL_NAME))
    env.save_regions(out_dir)                              # also kept for external tooling
    if scene.verts_t.requires_grad:                        # the refined mesh, for Blender etc.
        _export_mesh(scene, os.path.join(out_dir, "mesh_trained.ply"))
    print(f"done -> {out_dir}/{CKPT_FINAL_NAME} (best {best_psnr:.2f} dB -> {CKPT_BEST_NAME})",
          flush=True)
    if viewer is not None:
        if cfg.viewer.keep_alive:
            print("[viewer] training done; serving the final model (Ctrl-C to exit)", flush=True)
            try:
                while True:
                    viewer.tick(steps - 1, loss.item(), best_psnr, env.n)
                    time.sleep(0.03)
            except KeyboardInterrupt:
                pass
        viewer.close()
    return best_psnr
