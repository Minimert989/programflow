"""Phase portrait generation with standardized colors and legends."""
from __future__ import annotations
import argparse, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, torch
from .analysis import find_fixed_points, nullclines_2d
from .model import GeoFlowODE

# === Standard color scheme ===
COLORS = {
    'nullcline_0': '#1f77b4',      # blue: dz0/dt=0
    'nullcline_1': '#ff7f0e',      # orange: dz1/dt=0
    'attractor':   '#2ca02c',      # green
    'saddle':      '#d62728',      # red
    'repeller':    '#9467bd',      # purple
    'traj_A':      '#8e44ad',      # dark purple: trajectory B=0 (epithelial)
    'traj_B':      '#e67e22',      # orange: trajectory B=1 (mesenchymal)
    'stream':      '#888888',      # gray streamlines
}
TRAJ_NAMES = {0: 'Epithelial', 1: 'Mesenchymal'}

def plot_phase(model: GeoFlowODE, X=None, t=None, out: str = "phase.png",
               span: float = 3.0, title: str = "GeoFlow-ODE Phase Portrait",
               traj_labels: list = None):
    """Generate standardized phase portrait.
    
    Colors: blue/orange nullclines, green attractor circles, red saddle X marks,
    purple (B=0) and orange (B=1) trajectories with legend.
    """
    xx, yy, F0, F1 = nullclines_2d(model.dynamics, span=span, n=200)
    pts = np.stack([xx, yy], axis=-1).reshape(-1, 2)
    field = model.dynamics.raw_field(torch.tensor(pts, dtype=torch.float32)).detach().cpu().numpy()
    U = field[:, 0].reshape(xx.shape)
    V = field[:, 1].reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    
    # Streamlines
    speed = np.sqrt(U**2 + V**2)
    ax.streamplot(xx, yy, U, V, color=COLORS['stream'], density=1.2,
                  linewidth=0.6, arrowsize=0.6)
    
    # Nullclines
    ax.contour(xx, yy, F0, levels=[0.0], colors=[COLORS['nullcline_0']], linewidths=2.2)
    ax.contour(xx, yy, F1, levels=[0.0], colors=[COLORS['nullcline_1']], linewidths=2.2)
    
    # Fixed points
    fps = find_fixed_points(model.dynamics, model.latent_dim, n_starts=600, span=span)
    for fp in fps:
        z = fp["z"]
        if fp["classification"] == "saddle":
            ax.scatter([z[0]], [z[1]], c=COLORS['saddle'], marker='x', s=140, 
                       linewidths=2.5, zorder=10)
        elif "stable" in fp["classification"]:
            ax.scatter([z[0]], [z[1]], c=COLORS['attractor'], marker='o', s=100,
                       edgecolors='black', linewidths=1.2, zorder=9)
        elif "repeller" in fp["classification"]:
            ax.scatter([z[0]], [z[1]], c=COLORS['repeller'], marker='^', s=80,
                       edgecolors='black', linewidths=0.8, zorder=8)
    
    # Trajectories
    if X is not None and t is not None:
        with torch.no_grad():
            _, zt, _ = model(X, t)
        B = zt.shape[1]
        for b in range(B):
            traj = zt[:, b, :2].detach().cpu().numpy()
            color = COLORS['traj_A'] if b == 0 else COLORS['traj_B']
            label = traj_labels[b] if traj_labels and b < len(traj_labels) else TRAJ_NAMES.get(b, f'Traj {b}')
            ax.plot(traj[:, 0], traj[:, 1], color=color, lw=2.0, alpha=0.85, label=label)
            ax.scatter(traj[0, 0], traj[0, 1], color=color, s=60, edgecolors='white', 
                       linewidths=0.8, zorder=11, marker='s')  # start square
            ax.scatter(traj[-1, 0], traj[-1, 1], color=color, s=70, edgecolors='white',
                       linewidths=0.8, zorder=11, marker='D')  # end diamond
    
    # Legend handles for fixed points
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color=COLORS['nullcline_0'], lw=2.2, label=r'$dz_0/dt=0$'),
        Line2D([0], [0], color=COLORS['nullcline_1'], lw=2.2, label=r'$dz_1/dt=0$'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['attractor'],
               markeredgecolor='black', markersize=10, label='Attractor'),
        Line2D([0], [0], marker='x', color=COLORS['saddle'], markersize=10,
               markeredgewidth=2.5, lw=0, label='Saddle'),
    ]
    if X is not None:
        legend_elements.append(
            Line2D([0], [0], color=COLORS['traj_A'], lw=2.0, label='Epithelial traj'))
        legend_elements.append(
            Line2D([0], [0], color=COLORS['traj_B'], lw=2.0, label='Mesenchymal traj'))
    
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8,
              framealpha=0.9, edgecolor='#ccc')
    
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel(r'$z_0$ (commitment axis)', fontsize=11)
    ax.set_ylabel(r'$z_1$', fontsize=11)
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    ax.set_aspect('equal')
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)


def load_model(ckpt_path: str) -> GeoFlowODE:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["cfg"]
    input_dim = cfg.get("input_dim")
    output_dim = cfg.get("output_dim")
    if input_dim is None or output_dim is None:
        raise ValueError("Checkpoint cfg missing input_dim/output_dim")
    model = GeoFlowODE(
        input_dim=input_dim, output_dim=output_dim,
        latent_dim=cfg["latent_dim"], degree=cfg["degree"],
        hidden=cfg["hidden"], squash=cfg["squash"], solver=cfg["solver"],
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data")
    ap.add_argument("--title", default="GeoFlow-ODE Phase Portrait")
    args = ap.parse_args()
    model = load_model(args.ckpt)
    X = t = None
    if args.data:
        from .data import load_gse17708
        X, t, _ = load_gse17708(args.data)
    plot_phase(model, X=X, t=t, out=args.out, title=args.title)

if __name__ == "__main__":
    main()
