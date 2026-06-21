"""
Training loop for GeoFlow-ODE.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict

import numpy as np
import torch

from .model import GeoFlowODE
from .losses import total_loss
from . import analysis


@dataclass
class TrainConfig:
    latent_dim: int = 4
    degree: int = 3
    hidden: int = 128
    squash: float = 8.0
    solver: str = "dopri5"
    lr: float = 3e-3
    epochs: int = 400
    lambda_mono: float = 0.1
    lambda_l1: float = 2e-3
    lambda_z0: float = 1e-4
    grad_clip: float = 1.0
    seed: int = 0
    outdir: str = "runs/geoflow"
    log_every: int = 50


def _ensure_dirs(outdir: str):
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.join(outdir, "ckpt"), exist_ok=True)
    return outdir


def train(X: torch.Tensor, t: torch.Tensor, cfg: TrainConfig):
    """X: (T, B, G). t: (T,). Returns (model, history)."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    _ensure_dirs(cfg.outdir)

    T, B, G = X.shape
    model = GeoFlowODE(input_dim=G, output_dim=G, latent_dim=cfg.latent_dim,
                       degree=cfg.degree, hidden=cfg.hidden, squash=cfg.squash,
                       solver=cfg.solver)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    direction = torch.zeros(cfg.latent_dim)
    direction[0] = 1.0

    history = []
    best = float("inf")

    for ep in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        xhat, zt, z0 = model(X, t)
        loss, parts = total_loss(
            xhat, X, zt, model, direction,
            lambda_mono=cfg.lambda_mono, lambda_l1=cfg.lambda_l1,
            lambda_z0=cfg.lambda_z0, z0=z0,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()

        parts["total"] = loss.item()
        history.append(parts)
        if parts["recon"] < best:
            best = parts["recon"]
            save_cfg = {**asdict(cfg), "input_dim": G, "output_dim": G}
            torch.save({"model": model.state_dict(), "cfg": save_cfg},
                       os.path.join(cfg.outdir, "ckpt", "best.pt"))
        if ep % cfg.log_every == 0 or ep == cfg.epochs - 1:
            print(f"[{ep:4d}] total={parts['total']:.4f} recon={parts['recon']:.4f} "
                  f"mono={parts['mono']:.4f} l1={parts['l1']:.2f}")

    save_cfg = {**asdict(cfg), "input_dim": G, "output_dim": G}
    torch.save({"model": model.state_dict(), "cfg": save_cfg},
               os.path.join(cfg.outdir, "ckpt", "final.pt"))
    eqs = analysis.print_equations(model.dynamics)
    with open(os.path.join(cfg.outdir, "learned_ode.txt"), "w") as f:
        f.write(eqs + "\n")
    with open(os.path.join(cfg.outdir, "history.json"), "w") as f:
        json.dump(history, f)
    return model, history
