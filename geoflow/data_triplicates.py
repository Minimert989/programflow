def load_gse17708_triplicates(path: str, top_n: int = 256, normalize_time: bool = True):
    """Load GSE17708 with triplicates as separate trajectories: (T, 3, G).

    Instead of averaging replicates, each biological replicate becomes a separate
    batch dimension, allowing the model to see replicate-to-replicate variation
    and potentially learn a wider dynamic landscape.

    Returns X:(T, B, G), t:(T,), genes:List[str].
    """
    import pandas as pd

    path = os.path.expanduser(path)
    if path.endswith("series_matrix.txt") or path.endswith("series_matrix.txt.gz"):
        csv_path = os.path.splitext(path)[0]
        if csv_path.endswith(".txt"):
            csv_path = csv_path[:-4]
        csv_path = csv_path + f"_triplicates_top{top_n}.csv"
        if not os.path.exists(csv_path):
            os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
            _convert_gse17708_triplicates(path, csv_path, top_n=top_n)
        path = csv_path

    df = pd.read_csv(path, index_col=0)
    # columns: 0h_rep1, 0h_rep2, 0h_rep3, 0.5h_rep1, ...
    time_cols = df.columns.tolist()
    time_points = sorted(set(float(c.split("_")[0][:-1]) for c in time_cols))

    # Build (T, B, G)
    arrs = []
    for t in time_points:
        label = _time_to_label(t)
        rep_cols = [c for c in time_cols if c.startswith(f"{label}_rep")]
        if not rep_cols:
            continue
        arrs.append(df[rep_cols].to_numpy(dtype=np.float32))
    arr = np.stack(arrs, axis=0)  # (T, B, G)
    arr = _zscore_3d(arr)
    X = torch.tensor(arr, dtype=torch.float32)
    t_tensor = torch.tensor([float(f"{tp:.1f}".rstrip("0").rstrip(".")) for tp in time_points], dtype=torch.float32)
    if normalize_time and len(t_tensor) > 0 and float(t_tensor.max()) > 0:
        t_tensor = t_tensor / t_tensor.max()
    genes = df.index.astype(str).tolist()
    return X, t_tensor, genes


def _zscore_3d(arr: np.ndarray) -> np.ndarray:
    """Z-score each gene across all timepoints and replicates."""
    T, B, G = arr.shape
    flat = arr.reshape(T * B, G)
    mu = flat.mean(axis=0, keepdims=True)
    sd = flat.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return ((flat - mu) / sd).reshape(T, B, G)


def _convert_gse17708_triplicates(series_path: str, csv_out: str, top_n: int = 256) -> str:
    """Convert GEO series matrix to triplicate format: columns = {time}_rep{1,2,3}."""
    import gzip, csv, re
    import pandas as pd

    opener = gzip.open if series_path.endswith(".gz") else open
    sample_titles = None
    sample_ids = None
    rows = []
    in_table = False

    with opener(series_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("!Sample_title"):
                sample_titles = next(csv.reader([line], delimiter="\t"))[1:]
            elif line.startswith("!Sample_geo_accession"):
                sample_ids = next(csv.reader([line], delimiter="\t"))[1:]
            elif line == "!series_matrix_table_begin":
                in_table = True
            elif line == "!series_matrix_table_end":
                break
            elif in_table:
                rows.append(next(csv.reader([line], delimiter="\t")))

    header = [h.strip('"') for h in rows[0]]
    data_rows = rows[1:]
    frame = pd.DataFrame(data_rows, columns=header)
    frame = frame.rename(columns={"ID_REF": "feature"}).set_index("feature")
    frame.index = frame.index.str.strip('"')
    frame = frame.apply(pd.to_numeric)

    meta = pd.DataFrame({
        "gsm": [x.strip('"') for x in sample_ids],
        "title": [x.strip('"') for x in sample_titles],
    })
    meta["time_h"] = meta["title"].map(_parse_sample_hours)
    meta["rep"] = meta["title"].str.extract(r"experiment #(\d+)").fillna("1").astype(int)

    out_cols = {}
    for t in TIME_ORDER:
        for rep in [1, 2, 3]:
            cols = meta.loc[(meta["time_h"] == t) & (meta["rep"] == rep), "gsm"].tolist()
            if cols:
                out_cols[f"{_time_to_label(t)}_rep{rep}"] = frame[cols[0]]
            else:
                out_cols[f"{_time_to_label(t)}_rep{rep}"] = float("nan")

    out = pd.DataFrame(out_cols)
    # Fill missing (2h rep3) with mean of other reps
    out = out.apply(pd.to_numeric)
    out = out.fillna(out.mean(axis=1))

    # Select top variable genes
    scores = out.var(axis=1).sort_values(ascending=False)
    keep = scores.index[:min(top_n, len(scores))]
    out = out.loc[keep]
    out.to_csv(csv_out)
    return csv_out
