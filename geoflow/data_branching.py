def load_gse147405_absbranch(
    umi_path: str,
    meta_path: str,
    top_n: int = 256,
    normalize_time: bool = True,
    log_transform: bool = True,
    epi_thresh: float = 0.35,
    mes_thresh: float = 0.55,
):
    """Load GSE147405 with absolute pseudotime branching: epithelial vs mesenchymal.

    Cells with pseudotime < epi_thresh → epithelial branch (stays epithelial).
    Cells with pseudotime > mes_thresh → mesenchymal branch (full EMT progression).
    Mid-range cells (transitional) are excluded for clean bifurcation signal.

    Returns X:(T, B, G), t:(T,), genes:List[str].
    """
    import gzip
    import numpy as np
    import pandas as pd
    import torch

    CLEAN_TIMES = {"0d": 0.0, "8h": 8.0, "1d": 24.0, "3d": 72.0, "7d": 168.0}

    with gzip.open(meta_path, "rt") as f:
        meta = pd.read_csv(f, index_col=0)
    with gzip.open(umi_path, "rt") as f:
        umi = pd.read_csv(f, index_col=0)

    meta = meta[meta["Time"].isin(CLEAN_TIMES.keys())].copy()
    meta["branch"] = "excluded"
    meta.loc[meta["Pseudotime"] < epi_thresh, "branch"] = "epithelial"
    meta.loc[meta["Pseudotime"] > mes_thresh, "branch"] = "mesenchymal"

    print(f"=== Absolute pseudotime branching (epi<{epi_thresh}, mes>{mes_thresh}) ===")
    for tlabel in sorted(CLEAN_TIMES.keys(), key=lambda x: CLEAN_TIMES[x]):
        for br in ["epithelial", "mesenchymal"]:
            sub = meta[(meta["Time"] == tlabel) & (meta["branch"] == br)]
            pts = sub["Pseudotime"]
            if len(sub):
                print(f"  {tlabel:>4s}  {br:>12s}: n={len(sub):4d}  "
                      f"pt=[{pts.min():.3f}, {pts.max():.3f}]  mean={pts.mean():.3f}")
            else:
                print(f"  {tlabel:>4s}  {br:>12s}: n=   0  (NO CELLS)")

    time_order = sorted(CLEAN_TIMES.keys(), key=lambda x: CLEAN_TIMES[x])
    traj: dict = {"epithelial": {}, "mesenchymal": {}}
    for tlabel in time_order:
        for br in ["epithelial", "mesenchymal"]:
            cell_ids = meta.loc[(meta["Time"] == tlabel) & (meta["branch"] == br)].index
            cell_ids = [c for c in cell_ids if c in umi.columns]
            if cell_ids:
                traj[br][tlabel] = umi[cell_ids].mean(axis=1).values
            else:
                traj[br][tlabel] = np.full(umi.shape[0], 0.0)

    col_order = []
    for tlabel in time_order:
        col_order.append(f"{tlabel}_epi")
        col_order.append(f"{tlabel}_mes")
    arrs = []
    for tlabel in time_order:
        arrs.append(traj["epithelial"][tlabel])
        arrs.append(traj["mesenchymal"][tlabel])
    df = pd.DataFrame(np.column_stack(arrs), index=umi.index, columns=col_order)
    df = df.fillna(0.0)

    scores = df.var(axis=1).sort_values(ascending=False)
    keep = scores.index[: min(top_n, len(scores))]
    df = df.loc[keep]

    arr = df.to_numpy(dtype=np.float32)
    if log_transform:
        arr = np.log1p(arr)
    mu = arr.mean(axis=1, keepdims=True)
    sd = arr.std(axis=1, keepdims=True)
    sd[sd < 1e-8] = 1.0
    arr = (arr - mu) / sd

    T = len(time_order)
    G = len(keep)
    arr_3d = arr.reshape(G, T, 2).transpose(1, 2, 0)
    X = torch.tensor(arr_3d.copy(), dtype=torch.float32)
    t_vals = [CLEAN_TIMES[tl] for tl in time_order]
    t_tensor = torch.tensor(t_vals, dtype=torch.float32)
    if normalize_time and float(t_tensor.max()) > 0:
        t_tensor = t_tensor / t_tensor.max()
    genes = df.index.astype(str).tolist()
    return X, t_tensor, genes
