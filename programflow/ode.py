"""ProgramFlow-ODE: Polynomial ODE in fixed gene-program coordinates.

No encoder. No decoder. No latent space.
State variables = [Epi, Mes, TGFb] or [EMT_diff, TGFb].
Dynamics: dX/dt = Θ @ Φ(X)  where Φ is a monomial library.
"""
from __future__ import annotations
import torch, torch.nn as nn
from torchdiffeq import odeint
from .scores import build_state_matrix, EPITHELIAL_GENES, MESENCHYMAL_GENES, TGFB_RESPONSE_GENES
import numpy as np, pandas as pd


class MonomialLibrary(nn.Module):
    """Φ: R^d → R^M monomial basis up to degree p."""
    def __init__(self, dim: int, degree: int):
        super().__init__()
        self.dim, self.degree = dim, degree
        import itertools
        exps = []
        for deg in range(degree + 1):
            for combo in itertools.combinations_with_replacement(range(dim), deg):
                e = [0]*dim
                for idx in combo: e[idx] += 1
                exps.append(tuple(e))
        self.register_buffer('exponents', torch.tensor(exps, dtype=torch.float32))
        self.n_terms = len(exps)

    def forward(self, x):
        x_exp = x.unsqueeze(-2)
        powered = x_exp ** self.exponents
        return powered.prod(dim=-1)


class ProgramODE(nn.Module):
    """dX/dt = Θ @ Φ(X), with optional tanh squash for stability."""
    def __init__(self, state_dim: int, degree: int, squash: float = 8.0):
        super().__init__()
        self.state_dim = state_dim
        self.lib = MonomialLibrary(state_dim, degree)
        self.theta = nn.Parameter(0.01 * torch.randn(state_dim, self.lib.n_terms))
        self.squash = squash

    def raw_field(self, x):
        phi = self.lib(x)
        return torch.einsum('dm,...m->...d', self.theta, phi)

    def forward(self, t, x):
        f = self.raw_field(x)
        if self.squash is not None:
            f = self.squash * torch.tanh(f / self.squash)
        return f

    def l1(self):
        return self.theta.abs().sum()


def build_program_state(expr_path: str, metadata=None) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Load expression data and compute program scores.
    
    Returns:
        X: (n_samples, 3 or 2) state matrix [Epi, Mes, TGFb]
        t: (n_samples,) time vector (if time info available)
        genes: list of matching genes used
    """
    if expr_path.endswith('.gz'):
        import gzip
        with gzip.open(expr_path, 'rt') as f:
            df = pd.read_csv(f, sep=None, engine='python', index_col=0)
    else:
        df = pd.read_csv(expr_path, sep=None, engine='python', index_col=0)
    
    # Drop non-numeric columns
    df = df.select_dtypes(include=[np.number])
    
    state = build_state_matrix(df)
    
    # Try to parse time from column names
    import re
    times = []
    for col in df.columns:
        m = re.search(r'(\d+)h', col)
        if m:
            times.append(float(m.group(1)))
        else:
            times.append(np.nan)
    
    if all(np.isnan(times)):
        # No time info, return dummy
        t = torch.arange(len(times), dtype=torch.float32)
    else:
        t = torch.tensor(times, dtype=torch.float32)
    
    X = torch.tensor(state.values.astype(np.float32))
    
    matched_genes = (
        [g for g in EPITHELIAL_GENES if g.upper() in {x.upper() for x in df.index}]
        + [g for g in MESENCHYMAL_GENES if g.upper() in {x.upper() for x in df.index}]
        + [g for g in TGFB_RESPONSE_GENES if g.upper() in {x.upper() for x in df.index}]
    )
    
    return X, t, matched_genes


def train_program_ode(X: torch.Tensor, t: torch.Tensor, state_dim: int = 2,
                      degree: int = 2, epochs: int = 500, lr: float = 3e-3,
                      lambda_l1: float = 1e-2, seed: int = 0):
    """Train ProgramODE to fit dX/dt from observed state trajectory.
    
    Uses differentiable ODE fitting: integrate from X(0) and match X(t).
    
    Args:
        X: (T, D) state matrix
        t: (T,) time vector (normalized to [0,1])
    """
    torch.manual_seed(seed); np.random.seed(seed)
    
    D = min(state_dim, X.shape[-1])
    if X.ndim == 1:
        X = X.unsqueeze(-1)
    X = X[:, :D].clone()
    
    # Normalize time
    if t.max() > 0:
        t_norm = t / t.max()
    else:
        t_norm = t.clone()
    
    model = ProgramODE(D, degree)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    
    x0 = X[0:1]
    best_loss = float('inf')
    history = []
    
    for ep in range(epochs):
        opt.zero_grad()
        xhat = odeint(model, x0.squeeze(0), t_norm, method='dopri5')  # (T, D)
        recon_loss = ((xhat - X)**2).mean()
        l1_loss = model.l1()
        loss = recon_loss + lambda_l1 * l1_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        
        history.append({'recon': float(recon_loss), 'l1': float(l1_loss)})
        if float(recon_loss) < best_loss:
            best_loss = float(recon_loss)
        if ep % 50 == 0 or ep == epochs - 1:
            print(f'  [{ep:4d}] recon={float(recon_loss):.6f} l1={float(l1_loss):.4f}')
    
    return model, history, X


def analyze_fixed_points(model: ProgramODE, span: float = 3.0, n_starts: int = 400):
    """Find fixed points and classify stability in program space."""
    D = model.state_dim
    rng = np.random.default_rng(0)
    found = []
    results = []
    
    for _ in range(n_starts):
        z = rng.uniform(-span, span, size=D)
        for _ in range(80):
            x = torch.tensor(z, dtype=torch.float32, requires_grad=True)
            f = model.raw_field(x).detach().numpy()
            if np.linalg.norm(f) < 1e-6:
                break
            J = torch.autograd.functional.jacobian(model.raw_field, x).detach().numpy()
            try:
                step = np.linalg.solve(J + 1e-8*np.eye(D), f)
            except np.linalg.LinAlgError:
                break
            z = z - 0.8 * step
            if np.linalg.norm(z) > 10*span:
                break
        else:
            continue
        
        if any(np.linalg.norm(z - zf) < 1e-3 for zf in found):
            continue
        found.append(z.copy())
        
        x = torch.tensor(z, dtype=torch.float32, requires_grad=True)
        J = torch.autograd.functional.jacobian(model.raw_field, x).detach().numpy()
        eig = np.linalg.eigvals(J)
        re = eig.real
        if np.all(re < -1e-6):
            cls = 'attractor'
        elif np.all(re > 1e-6):
            cls = 'repeller'
        elif np.any(re > 1e-6) and np.any(re < -1e-6):
            cls = 'saddle'
        else:
            cls = 'marginal'
        results.append({'z': z, 'eigvals': eig, 'class': cls})
    
    return results
