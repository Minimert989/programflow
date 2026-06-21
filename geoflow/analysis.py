"""
Phase-space analysis of the learned polynomial vector field.
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch


def _field_np(dynamics, z_np: np.ndarray) -> np.ndarray:
    z = torch.tensor(z_np, dtype=torch.float32)
    with torch.no_grad():
        return dynamics.raw_field(z).detach().cpu().numpy()


def jacobian(dynamics, z_np: np.ndarray) -> np.ndarray:
    z = torch.tensor(z_np, dtype=torch.float32, requires_grad=True)
    J = torch.autograd.functional.jacobian(
        lambda zz: dynamics.raw_field(zz), z, vectorize=True
    )
    return J.detach().cpu().numpy()


def find_fixed_points(dynamics, latent_dim: int, n_starts: int = 400,
                      span: float = 3.0, tol: float = 1e-6,
                      max_iter: int = 100, seed: int = 0) -> List[dict]:
    rng = np.random.default_rng(seed)
    found = []
    results: List[dict] = []

    for _ in range(n_starts):
        z = rng.uniform(-span, span, size=latent_dim)
        ok = False
        for _ in range(max_iter):
            f = _field_np(dynamics, z)
            if np.linalg.norm(f) < tol:
                ok = True
                break
            J = jacobian(dynamics, z)
            try:
                step = np.linalg.solve(J + 1e-8 * np.eye(latent_dim), f)
            except np.linalg.LinAlgError:
                break
            z = z - 0.8 * step
            if np.linalg.norm(z) > 10 * span:
                break
        if not ok:
            continue
        if any(np.linalg.norm(z - zf) < 1e-3 for zf in found):
            continue
        found.append(z.copy())
        J = jacobian(dynamics, z)
        eig = np.linalg.eigvals(J)
        results.append({
            "z": z,
            "eigvals": eig,
            "classification": classify(eig),
        })
    results.sort(key=lambda p: tuple(np.round(p["z"], 6)))
    return results


def classify(eigvals: np.ndarray) -> str:
    re = eigvals.real
    if np.all(re < -1e-6):
        return "stable (attractor)"
    if np.all(re > 1e-6):
        return "unstable (repeller)"
    if np.any(re > 1e-6) and np.any(re < -1e-6):
        return "saddle"
    return "marginal/non-hyperbolic"


def nullclines_2d(dynamics, dims=(0, 1), other=None, span=3.0, n=200):
    d = dynamics.latent_dim
    other = np.zeros(d) if other is None else np.asarray(other)
    g = np.linspace(-span, span, n)
    xx, yy = np.meshgrid(g, g)
    pts = np.tile(other, (n * n, 1)).astype(np.float32)
    pts[:, dims[0]] = xx.ravel()
    pts[:, dims[1]] = yy.ravel()
    F = _field_np(dynamics, pts)
    F0 = F[:, dims[0]].reshape(n, n)
    F1 = F[:, dims[1]].reshape(n, n)
    return xx, yy, F0, F1


def bifurcation_drive(dynamics, drive_dim: int, values: np.ndarray,
                      latent_dim: int, n_starts: int = 250, span: float = 3.0) -> List[dict]:
    out = []

    class _Driven:
        def __init__(self, base, k, mu, d):
            self.base, self.k, self.mu, self.latent_dim = base, k, mu, d

        def raw_field(self, z):
            f = self.base.raw_field(z)
            f = f.clone()
            f[..., self.k] = f[..., self.k] + self.mu
            return f

    for mu in values:
        driven = _Driven(dynamics, drive_dim, float(mu), latent_dim)
        fps = find_fixed_points(driven, latent_dim, n_starts=n_starts, span=span)
        n_attr = sum(1 for p in fps if "stable" in p["classification"])
        n_sad = sum(1 for p in fps if p["classification"] == "saddle")
        out.append({"drive": float(mu), "n_fixed": len(fps),
                    "n_attractors": n_attr, "n_saddles": n_sad,
                    "fixed_points": fps})
    return out


def print_equations(dynamics, var_names: List[str] | None = None,
                    thresh: float = 1e-3) -> str:
    names = dynamics.lib.term_names(var_names)
    theta = dynamics.theta.detach().cpu().numpy()
    d = theta.shape[0]
    lines = []
    vnames = var_names or [f"z{i}" for i in range(d)]
    for i in range(d):
        terms = []
        for m, c in enumerate(theta[i]):
            if abs(c) >= thresh:
                terms.append(f"{c:+.3f}*{names[m]}")
        rhs = " ".join(terms) if terms else "0"
        lines.append(f"d{vnames[i]}/dt = {rhs}")
    return "\n".join(lines)
