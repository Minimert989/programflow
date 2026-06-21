"""
Monomial basis expansion for the latent vector field.

This is the heart of GeoFlow-ODE's inductive bias. Instead of an MLP, the
latent dynamics dz/dt = f(z) are parameterized as a *polynomial* of the latent
state. This realizes the GPST Petri-net -> polynomial map directly: each mass-
action-like reaction term becomes a monomial, and the learned coefficients ARE
the rate constants of an interpretable ODE system.

Concretely, for latent dim d and degree p we build the ordered library

    Phi(z) = [ 1, z_1, ..., z_d,            # degree 0,1
               z_1^2, z_1 z_2, ..., z_d^2,  # degree 2
               ...                          # up to degree p
             ]

and f(z) = Theta @ Phi(z), Theta in R^{d x M}. M = C(d+p, p).

Because M is small for modest (d, p), the whole vector field has few parameters
and is learnable from a single trajectory dataset (e.g. GSE17708 EMT), while
remaining analytically tractable: fixed points, Jacobian, and nullclines are all
closed-form polynomial objects.
"""
from __future__ import annotations

import itertools
from typing import List, Tuple

import torch
import torch.nn as nn


def monomial_exponents(dim: int, degree: int) -> List[Tuple[int, ...]]:
    """Ordered list of exponent tuples for all monomials up to `degree`.

    Includes the constant term (all-zero exponent) first, then degree 1, etc.
    Length equals C(dim + degree, degree).
    """
    exps: List[Tuple[int, ...]] = []
    for deg in range(degree + 1):
        for combo in itertools.combinations_with_replacement(range(dim), deg):
            e = [0] * dim
            for idx in combo:
                e[idx] += 1
            exps.append(tuple(e))
    return exps


class MonomialLibrary(nn.Module):
    """Maps z (..., d) -> Phi(z) (..., M) using a fixed exponent table."""

    def __init__(self, dim: int, degree: int):
        super().__init__()
        self.dim = dim
        self.degree = degree
        exps = monomial_exponents(dim, degree)
        self.register_buffer("exponents", torch.tensor(exps, dtype=torch.float32))
        self.n_terms = len(exps)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_exp = z.unsqueeze(-2)
        powered = z_exp ** self.exponents
        phi = powered.prod(dim=-1)
        return phi

    def term_names(self, var_names: List[str] | None = None) -> List[str]:
        if var_names is None:
            var_names = [f"z{i}" for i in range(self.dim)]
        names = []
        for e in self.exponents.tolist():
            parts = []
            for vi, p in enumerate(e):
                p = int(p)
                if p == 1:
                    parts.append(var_names[vi])
                elif p > 1:
                    parts.append(f"{var_names[vi]}^{p}")
            names.append("1" if not parts else "*".join(parts))
        return names
