"""
GeoFlow-ODE model.

Architecture
------------
    x_t (genes) --Encoder--> z0 (latent, dim d)
    dz/dt = f_theta(z)       # polynomial vector field (MonomialDynamics)
    z(t) = z0 + int_0^t f    # torchdiffeq integration
    z(t) --Decoder--> xhat_t

The polynomial dynamics is the GPST inductive bias. The encoder can either be a
small MLP over highly-variable genes, or a projection on top of a *frozen*
foundation-model embedding (Geneformer/scGPT) supplied as the input matrix --
in that case `input_dim` is the FM embedding dim and the encoder just learns a
projection into the low-dim interpretable latent.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchdiffeq import odeint

from .polynomial import MonomialLibrary


class Encoder(nn.Module):
    """Infers z0 from the observed trajectory (Latent-ODE style)."""

    def __init__(self, input_dim: int, latent_dim: int, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, latent_dim),
        )
        self.snapshot = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, latent_dim),
        )
        self.scale = nn.Parameter(torch.tensor(2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            seq = x.permute(1, 0, 2)
            _, h = self.gru(seq)
            z = self.head(h.squeeze(0))
        else:
            z = self.snapshot(x)
        return self.scale * torch.tanh(z / self.scale)


class Decoder(nn.Module):
    def __init__(self, latent_dim: int, output_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MonomialDynamics(nn.Module):
    """dz/dt = Theta @ Phi(z), optional tanh soft-clip for integration stability."""

    def __init__(self, latent_dim: int, degree: int, squash: float = 8.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.degree = degree
        self.lib = MonomialLibrary(latent_dim, degree)
        self.theta = nn.Parameter(0.01 * torch.randn(latent_dim, self.lib.n_terms))
        self.squash = squash

    def raw_field(self, z: torch.Tensor) -> torch.Tensor:
        phi = self.lib(z)
        return torch.einsum("dm,...m->...d", self.theta, phi)

    def forward(self, t, z):
        f = self.raw_field(z)
        if self.squash is not None:
            f = self.squash * torch.tanh(f / self.squash)
        return f

    def l1(self) -> torch.Tensor:
        return self.theta.abs().sum()


class GeoFlowODE(nn.Module):
    def __init__(self, input_dim, output_dim, latent_dim=8, degree=3, hidden=128,
                 squash=8.0, solver="dopri5", rtol=1e-4, atol=1e-5):
        super().__init__()
        self.encoder = Encoder(input_dim, latent_dim, hidden)
        self.decoder = Decoder(latent_dim, output_dim, hidden)
        self.dynamics = MonomialDynamics(latent_dim, degree, squash)
        self.latent_dim = latent_dim
        self.solver, self.rtol, self.atol = solver, rtol, atol

    def integrate(self, z0, t):
        return odeint(self.dynamics, z0, t, method=self.solver,
                      rtol=self.rtol, atol=self.atol)

    def forward(self, X, t):
        z0 = self.encoder(X)
        zt = self.integrate(z0, t)
        xhat = self.decoder(zt)
        return xhat, zt, z0
