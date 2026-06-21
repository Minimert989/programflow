from __future__ import annotations

import torch
import torch.nn.functional as F


def monotonicity_penalty(zt: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Encourage the trajectory to move monotonically along the commitment axis."""
    proj = torch.einsum("tbd,d->tb", zt, direction.to(zt.device))
    delta = proj[1:] - proj[:-1]
    return F.relu(-delta).mean()


def total_loss(
    xhat: torch.Tensor,
    x: torch.Tensor,
    zt: torch.Tensor,
    model,
    direction: torch.Tensor,
    lambda_mono: float = 0.1,
    lambda_l1: float = 2e-3,
    lambda_z0: float = 1e-4,
    z0: torch.Tensor | None = None,
):
    recon = F.mse_loss(xhat, x)
    mono = monotonicity_penalty(zt, direction)
    l1 = model.dynamics.l1()
    z0_pen = torch.tensor(0.0, device=xhat.device)
    if z0 is not None:
        z0_pen = (z0 ** 2).mean()
    loss = recon + lambda_mono * mono + lambda_l1 * l1 + lambda_z0 * z0_pen
    parts = {
        "recon": float(recon.detach().cpu()),
        "mono": float(mono.detach().cpu()),
        "l1": float(l1.detach().cpu()),
        "z0": float(z0_pen.detach().cpu()),
    }
    return loss, parts
