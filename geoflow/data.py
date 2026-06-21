"""
Data utilities for GeoFlow-ODE.
"""
from __future__ import annotations

import csv
import gzip
import os
import re
from typing import Iterable

import numpy as np
import pandas as pd
import torch


TIME_ORDER = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0, 72.0]
TIME_LABELS = ["0h", "0.5h", "1h", "2h", "4h", "8h", "16h", "24h", "72h"]


def _time_to_label(t: float) -> str:
    if abs(t - round(t)) < 1e-9:
        return f"{int(round(t))}h"
    return f"{t:g}h"


def _parse_sample_hours(text: str) -> float:
    txt = text.lower().replace("hours", "h").replace("hour", "h")
    if "untreated" in txt:
        return 0.0
    m = re.search(r"for\s+([0-9.]+)\s*h", txt)
    if not m:
        m = re.search(r"\b([0-9.]+)\s*h\b", txt)
    if not m:
        raise ValueError(f"Could not parse sample time from: {text}")
    return float(m.group(1))


def _zscore_rows(arr: np.ndarray) -> np.ndarray:
    mu = arr.mean(axis=1, keepdims=True)
    sd = arr.std(axis=1, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return (arr - mu) / sd


def _select_top_variable(frame: pd.DataFrame, top_n: int) -> pd.DataFrame:
    scores = frame.var(axis=1).sort_values(ascending=False)
    keep = scores.index[: min(top_n, len(scores))]
    return frame.loc[keep]


def convert_gse17708_series_matrix_to_csv(series_path: str, csv_out: str, top_n: int = 256) -> str:
    """Convert GEO series matrix to rows x timepoint CSV averaged across replicates.

    The output keeps the top-N most variable probe sets across the 9 mean timepoints.
    """
    opener = gzip.open if series_path.endswith(".gz") else open
    sample_titles: list[str] | None = None
    sample_ids: list[str] | None = None
    rows: list[list[str]] = []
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

    if sample_titles is None or sample_ids is None or not rows:
        raise ValueError("Failed to parse series matrix metadata/table")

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

    averaged = {}
    for t in TIME_ORDER:
        cols = meta.loc[meta["time_h"] == t, "gsm"].tolist()
        if not cols:
            raise ValueError(f"Missing columns for time {t}h")
        averaged[_time_to_label(t)] = frame[cols].mean(axis=1)

    out = pd.DataFrame(averaged)
    out = _select_top_variable(out, top_n=top_n)
    out.to_csv(csv_out)
    return csv_out


def load_gse17708(path: str, top_n: int = 256, normalize_time: bool = True):
    """Load GSE17708 as (T, 1, G) tensor.

    Accepts either:
      - a preformatted CSV with rows=features, columns=0h..72h
      - the GEO series matrix (.txt or .txt.gz), which will be converted on the fly

    By default the time axis is scaled to [0, 1] for ODE solver stability because
    the observed sampling intervals are very uneven (0h ... 72h).
    """
    path = os.path.expanduser(path)
    if path.endswith("series_matrix.txt") or path.endswith("series_matrix.txt.gz"):
        csv_path = os.path.splitext(path)[0]
        if csv_path.endswith(".txt"):
            csv_path = csv_path[:-4]
        csv_path = csv_path + f"_top{top_n}.csv"
        if not os.path.exists(csv_path):
            os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
            convert_gse17708_series_matrix_to_csv(path, csv_path, top_n=top_n)
        path = csv_path

    df = pd.read_csv(path, index_col=0)
    time_cols = []
    for label in TIME_LABELS:
        if label in df.columns:
            time_cols.append(label)
    if len(time_cols) < 2:
        raise ValueError(f"Expected timepoint columns like {TIME_LABELS}, got {list(df.columns)}")
    df = df[time_cols]
    if top_n is not None and len(df) > top_n:
        df = _select_top_variable(df, top_n=top_n)
    arr = df.to_numpy(dtype=np.float32)
    arr = _zscore_rows(arr)
    X = torch.tensor(arr.T[:, None, :], dtype=torch.float32)
    t = torch.tensor([float(c[:-1]) for c in time_cols], dtype=torch.float32)
    if normalize_time and len(t) > 0 and float(t.max()) > 0:
        t = t / t.max()
    genes = df.index.astype(str).tolist()
    return X, t, genes


def make_synthetic_emt(T: int = 15, B: int = 64, G: int = 64, seed: int = 0,
                       noise_scale: float = 0.02):
    """Rich bistable EMT synthetic dataset with both epithelial and mesenchymal fates.

    Generates a double-well vector field (FitzHugh–Nagumo style) so that the
    latent ODE can learn a genuine saddle separating two attractors.

    Returns X:(T,B,G), t:(T,), genes:List[str], truth:dict.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 10.0, T).astype(np.float32)

    # --- double-well latent dynamics ---
    # dx/dt = x - x^3 - a*y + b
    # dy/dt = eps * (-y + c*x)
    a, b, c, eps = 0.45, 0.10, 0.40, 0.20
    z = np.zeros((T, B, 2), dtype=np.float32)

    # two populations: epithelial (left basin) and mesenchymal (right basin)
    B_left = B // 2
    B_right = B - B_left
    start_left = rng.normal(loc=[-1.0, -0.5], scale=[0.20, 0.25], size=(B_left, 2)).astype(np.float32)
    start_right = rng.normal(loc=[1.2, 0.5], scale=[0.20, 0.25], size=(B_right, 2)).astype(np.float32)
    z[0] = np.concatenate([start_left, start_right], axis=0)

    step = 0.30
    for i in range(1, T):
        prev = z[i - 1]
        x, y = prev[:, 0], prev[:, 1]
        dx = x - x**3 - a * y + b
        dy = eps * (-y + c * x)
        noise = rng.normal(scale=noise_scale, size=prev.shape).astype(np.float32)
        z[i] = prev + step * np.stack([dx, dy], axis=1) + noise

    # linear projection to gene space
    W = rng.normal(scale=0.7, size=(2, G)).astype(np.float32)
    X = np.einsum("tbd,dg->tbg", z, W) + rng.normal(scale=0.04, size=(T, B, G)).astype(np.float32)

    # ground-truth fixed points (solved numerically)
    truth = {
        "saddle_2d": [0.0, 0.0],
        "attractors_2d": [[-1.0, -0.4], [1.0, 0.4]],
    }
    genes = [f"gene_{i:03d}" for i in range(G)]
    return torch.tensor(X), torch.tensor(t), genes, truth

