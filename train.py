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
from kanshader.data.blender import load_gt
from kanshader.eval import DiskErrorProbe, Evaluator, field_state
from kanshader.scene import Scene, make_render_fns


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
    groups = scene.field.param_groups(cfg.optim, list(scene.shader.parameters()))
    opt = torch.optim.Adam(groups, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=WEIGHT_DECAY)
    base_lrs = [g["lr"] for g in opt.param_groups]         # zipped POSITIONALLY with the groups
    return opt, base_lrs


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

    opt, base_lrs = build_optimizer(scene, cfg)
    fns = make_render_fns(scene, cfg)

    # Separate SSIM instance from the Evaluator's: this one is inside the loss.
    ssim = StructuralSimilarityIndexMeasure(data_range=METRIC_DATA_RANGE).to(dev)
    evaluator = Evaluator(cfg, dev, fns.render, test_frames, train_frames)
    probe = DiskErrorProbe(render_capture_fn=fns.render_capture, capture=fns.capture,
                           load_gt_fn=lambda p: load_gt(p, dev, cfg.paths.white_bg),
                           train_frames=train_frames, n_disks=field.N, dev=dev)

    # GT preload. Unlike the source (which trained against GT over BLACK while evaluating over
    # white), both paths use cfg.paths.white_bg -- inert on every reported run, see README.
    gts = [load_gt(p, dev, cfg.paths.white_bg) for _, p in train_frames]

    # scene.shader_c is the (possibly compiled) forward handle; scene.shader is always the raw
    # module and is what the optimizer, the checkpoint and env.grow() go through.
    compiled = scene.shader_c is not scene.shader
    print(f"[train] {steps} steps, accum {accum} views ({steps // accum} optimizer steps), "
          f"ssaa {cfg.optim.ssaa}, lr hold {cfg.optim.lr_decay_start:.0%} then cosine to "
          f"x{cfg.optim.lr_decay}, shader compile {'ON' if compiled else 'OFF'}", flush=True)

    best_psnr = BEST_PSNR_INIT
    rng = np.random.default_rng(VIEW_SAMPLING_SEED)        # ONE integers() draw per iteration
    opt.zero_grad(set_to_none=True)
    t0 = time.time()

    pbar = trange(steps)
    for step in pbar:
        # Allocator poll BEFORE the forward pass, so the step at the milestone already renders
        # with the new map layout. A failed grow() is a no-op and is retried next interval.
        if env.can_grow() and step > 0 and step % int(cfg.env.interval) == 0:
            env.grow(step, probe.disk_error_attrib, out_dir)

        i = int(rng.integers(len(train_frames)))           # uniform WITH replacement, not an epoch
        c2w = train_frames[i][0]
        gt = gts[i]

        img = fns.render(c2w)
        l1 = Fn.l1_loss(img, gt)                                              # HWC
        ss_l = 1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])  # [1,3,H,W]
        loss = torch.lerp(l1, ss_l, cfg.optim.ssim_lambda)   # (1-lam)*L1 + lam*(1-SSIM)

        # /accum gives the MEAN loss over the window, so the effective LR is independent of it.
        (loss / accum).backward()

        f = lr_factor(step, steps, cfg.optim.lr_decay, cfg.optim.lr_decay_start)
        for g, b in zip(opt.param_groups, base_lrs):       # applied AFTER backward, BEFORE step
            g["lr"] = b * f
        if (step + 1) % accum == 0:                        # a trailing partial window is dropped
            opt.step()
            opt.zero_grad(set_to_none=True)

        pbar.set_postfix(loss=f"{loss.item():.4f}", best=f"{best_psnr:.2f}")
        if (step + 1) % max(1, steps // 10) == 0 or step == 0:
            pbar.write(f"step {step+1}/{steps} loss={loss.item():.4f} lr_x{f:.3f} "
                       f"({(step+1)/(time.time()-t0):.1f} it/s)")

        if (step + 1) % int(cfg.eval.eval_every) == 0 or step == steps - 1:
            # Best-checkpoint selection is DEFINED on this 25-frame strided test subset; it reads
            # low versus the full test set, so never report from these logs.
            p = evaluator.evaluate(step + 1, test_frames, "test", nmax=IN_TRAIN_EVAL_NMAX,
                                   save=IN_TRAIN_EVAL_SAVE, ssaa=cfg.eval.eval_ssaa)
            if p > best_psnr:                              # strict >: keep the FIRST of any tie
                best_psnr = p
                torch.save(field_state(field, scene.shader, env),
                           os.path.join(out_dir, CKPT_BEST_NAME))
                print(f"    -> new best {p:.2f} dB -> {CKPT_BEST_NAME}", flush=True)

    elapsed = time.time() - t0
    print(f"[train] {steps} steps in {elapsed/60:.1f} min "
          f"({1000*elapsed/max(1, steps):.1f} ms/step)", flush=True)
    torch.save(field_state(field, scene.shader, env), os.path.join(out_dir, CKPT_FINAL_NAME))
    env.save_regions(out_dir)                              # also kept for external tooling
    print(f"done -> {out_dir}/{CKPT_FINAL_NAME} (best {best_psnr:.2f} dB -> {CKPT_BEST_NAME})",
          flush=True)
    return best_psnr
