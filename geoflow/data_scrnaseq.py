"""
scRNA-seq GSE147405 data processing for GeoFlow-ODE.

Creates two-trajectory (epithelial + mesenchymal) data from A549 TGFB1 time course,
enabling the model to learn a genuine bistable landscape with a saddle.
"""
from __future__ import annotations

import gzip
import os

import numpy as np
import pandas as pd
import torch

# SCT cluster groupings for two EMT subpopulations
EPITHELIAL_CLUSTERS = {1, 2, 3, 5, 6}
MESENCHYMAL_CLUSTERS = {9}
CLEAN_TIMES = {"0d": 0.0, "8h": 8.0, "1d": 24.0, "3d": 72.0, "7d": 168.0}


def load_gse147405_twotraj(
    umi_path: str,
    meta_path: str,
    top_n: int = 256,
    normalize_time: bool = True,
    log_transform: bool = True,
):
    """Load GSE147405 A549 TGFB1 scRNA-seq as (T, 2, G) two-trajectory tensor.

    Two trajectories represent:
      - B=0: epithelial-like cells (SCT clusters 1,2,3,5,6) → decreasing over time
      - B=1: mesenchymal-like cells (SCT cluster 9) → increasing over time

    Returns X:(T, B, G), t:(T,), genes:List[str].
    """
    # Load metadata
    with gzip.open(meta_path, "rt") as f:
        meta = pd.read_csv(f, index_col=0)

    # Load UMI matrix (genes x cells)
    with gzip.open(umi_path, "rt") as f:
        umi = pd.read_csv(f, index_col=0)
    # umi: genes (rows) x cells (columns)

    # Map each cell to its group
    meta["group"] = "other"
    mask_epi = meta["SCT_snn_res.0.8"].isin(EPITHELIAL_CLUSTERS)
    mask_mes = meta["SCT_snn_res.0.8"].isin(MESENCHYMAL_CLUSTERS)
    meta.loc[mask_epi, "group"] = "epithelial"
    meta.loc[mask_mes, "group"] = "mesenchymal"

    # Filter to clean time points and known groups
    meta = meta[meta["Time"].isin(CLEAN_TIMES.keys()) & meta["group"].isin(["epithelial", "mesenchymal"])]
    meta["time_h"] = meta["Time"].map(CLEAN_TIMES)

    # For each time point and group, compute mean expression
    time_order = sorted(CLEAN_TIMES.keys(), key=lambda x: CLEAN_TIMES[x])
    traj_data = {"epithelial": {}, "mesenchymal": {}}

    for tlabel in time_order:
        for grp in ["epithelial", "mesenchymal"]:
            cell_ids = meta.loc[(meta["Time"] == tlabel) & (meta["group"] == grp)].index
            cell_ids = [c for c in cell_ids if c in umi.columns]
            if len(cell_ids) == 0:
                traj_data[grp][tlabel] = np.full(umi.shape[0], np.nan)
            else:
                traj_data[grp][tlabel] = umi[cell_ids].mean(axis=1).values

    # Build dataframe: rows=genes, columns=0d_epi, 0d_mes, 8h_epi, 8h_mes, ...
    col_order = []
    for tlabel in time_order:
        col_order.append(f"{tlabel}_epi")
        col_order.append(f"{tlabel}_mes")

    arrs = []
    for tlabel in time_order:
        arrs.append(traj_data["epithelial"][tlabel])
        arrs.append(traj_data["mesenchymal"][tlabel])

    df = pd.DataFrame(np.column_stack(arrs), index=umi.index, columns=col_order)
    # Fill NaN (missing group at a time point) with 0
    df = df.fillna(0.0)

    # Select top variable genes
    scores = df.var(axis=1).sort_values(ascending=False)
    keep = scores.index[: min(top_n, len(scores))]
    df = df.loc[keep]

    # Log transform
    arr = df.to_numpy(dtype=np.float32)
    if log_transform:
        arr = np.log1p(arr)

    # Z-score per gene across all time points and groups
    mu = arr.mean(axis=1, keepdims=True)
    sd = arr.std(axis=1, keepdims=True)
    sd[sd < 1e-8] = 1.0
    arr = (arr - mu) / sd

    # Reshape to (T, 2, G)
    T = len(time_order)
    G = len(keep)
    arr_3d = arr.reshape(G, T, 2).transpose(1, 2, 0)  # (T, 2, G)
    X = torch.tensor(arr_3d.copy(), dtype=torch.float32)
    t_vals = [CLEAN_TIMES[tl] for tl in time_order]
    t_tensor = torch.tensor(t_vals, dtype=torch.float32)
    if normalize_time and float(t_tensor.max()) > 0:
        t_tensor = t_tensor / t_tensor.max()

    genes = df.index.astype(str).tolist()
    return X, t_tensor, genes


def print_summary(meta_path: str):
    """Print a summary of the two-trajectory split."""
    with gzip.open(meta_path, "rt") as f:
        meta = pd.read_csv(f, index_col=0)
    meta["group"] = "other"
    meta.loc[meta["SCT_snn_res.0.8"].isin(EPITHELIAL_CLUSTERS), "group"] = "epithelial"
    meta.loc[meta["SCT_snn_res.0.8"].isin(MESENCHYMAL_CLUSTERS), "group"] = "mesenchymal"

    meta_clean = meta[meta["Time"].isin(CLEAN_TIMES.keys())]
    meta_clean["time_h"] = meta_clean["Time"].map(CLEAN_TIMES)

    print("=== Two-trajectory summary ===")
    print(f"Total cells used: {len(meta_clean)} / {len(meta)}")
    for tlabel in sorted(CLEAN_TIMES.keys(), key=lambda x: CLEAN_TIMES[x]):
        for grp in ["epithelial", "mesenchymal"]:
            n = ((meta_clean["Time"] == tlabel) & (meta_clean["group"] == grp)).sum()
            print(f"  {tlabel:>4s} ({CLEAN_TIMES[tlabel]:3.0f}h)  {grp:>12s}: {n:4d} cells")
