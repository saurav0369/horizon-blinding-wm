"""Training loop: AdamW, warm-up + cosine, FP16 AMP on CUDA, FP32 on CPU."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from src.envs.distractor_cartpole import Dataset
from src.models.world_models import ModelConfig, WorldModel


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 64
    lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-3
    warmup_epochs: float = 5
    grad_clip: float = 1.0
    seed: int = 0
    device: str = "cuda"
    # Anchors must fit this horizon, so runs with different H share the same anchors.
    anchor_horizon: int = 12


def lr_at(step, total, warmup, cfg):
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * p))


def train(mcfg: ModelConfig, tcfg: TrainConfig, data: Dataset, log=print):
    dev = torch.device(tcfg.device)
    cuda = dev.type == "cuda"
    if tcfg.anchor_horizon < mcfg.horizon:
        raise ValueError("anchor_horizon must be at least the training horizon")
    model = WorldModel(mcfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    anchors = data.windows(tcfg.anchor_horizon)
    if len(anchors) < tcfg.batch_size:
        raise ValueError(f"only {len(anchors)} training windows for batch size {tcfg.batch_size}")
    H = mcfg.horizon
    frames = torch.from_numpy(data.frames)
    # keep the uint8 frames on the GPU when they take under a third of its free memory
    if cuda and frames.nbytes < torch.cuda.mem_get_info(dev)[0] / 3:
        frames = frames.to(dev)
    actions = torch.from_numpy(data.actions)
    rng = np.random.default_rng(tcfg.seed)
    per_epoch = len(anchors) // tcfg.batch_size
    total, warmup = per_epoch * tcfg.epochs, max(1, int(per_epoch * min(tcfg.warmup_epochs, tcfg.epochs / 5)))
    hist, step, skipped = [], 0, 0
    for ep in range(tcfg.epochs):
        t0, sums = time.time(), {}
        perm = rng.permutation(anchors)[:per_epoch * tcfg.batch_size].reshape(per_epoch, -1)
        for idx in perm:
            t = torch.from_numpy(idx)[:, None]
            f = frames[(t + torch.arange(-1, H + 1)).to(frames.device)].to(dev)
            a = actions[t + torch.arange(H)].to(dev)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, warmup, tcfg)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=cuda):
                out = model.loss(f, a)
            opt.zero_grad(set_to_none=True)
            scaler.scale(out["total"]).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            if not cuda and not torch.isfinite(gn):
                raise FloatingPointError(f"non-finite gradient at step {step}")
            old = scaler.get_scale()
            scaler.step(opt); scaler.update()
            skipped += int(scaler.get_scale() < old)
            for k, v in out.items():
                sums[k] = sums.get(k, 0) + v.detach()
            step += 1
        rec = {k: (v / per_epoch).cpu().tolist() for k, v in sums.items()}
        rec.update(epoch=ep, seconds=time.time() - t0)
        if not math.isfinite(rec["total"]):
            raise FloatingPointError(f"non-finite loss in epoch {ep}")
        hist.append(rec)
        if ep == 0 or (ep + 1) % max(1, tcfg.epochs // 10) == 0:
            log("epoch %d  total %.4f  pred %.4f  reg %.5f  %.1fs" % (
                ep + 1, rec["total"], rec["pred"], rec.get("reg", 0.0), rec["seconds"]))
    return model.eval(), dict(history=hist, n_windows=len(anchors), steps=step, skipped_amp_steps=skipped)
