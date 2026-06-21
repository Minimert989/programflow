"""
GeoFlow-ODE end-to-end run.

  python run.py --source synthetic         # validated pipeline on toggle-switch EMT
  python run.py --source gse17708 --data data/GSE17708_matrix.csv

Trains the model, then extracts fixed points / stability / learned ODE and runs
a bifurcation scan along the commitment axis.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from geoflow import data as gdata
from geoflow.train import train, TrainConfig
from geoflow import analysis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "gse17708"], default="synthetic")
    ap.add_argument("--data", default="data/GSE17708_matrix.csv")
    ap.add_argument("--latent", type=int, default=4)
    ap.add_argument("--degree", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--outdir", default="runs/geoflow")
    ap.add_argument("--top-genes", type=int, default=256)
    args = ap.parse_args()

    if args.source == "synthetic":
        X, t, genes, truth = gdata.make_synthetic_emt()
        print(f"[data] synthetic EMT  X={tuple(X.shape)}  true saddle(2d)={truth['saddle_2d']}")
    else:
        X, t, genes = gdata.load_gse17708(args.data, top_n=args.top_genes)
        truth = None
        print(f"[data] GSE17708  X={tuple(X.shape)}  genes={len(genes)}")

    cfg = TrainConfig(latent_dim=args.latent, degree=args.degree,
                      epochs=args.epochs, outdir=args.outdir)
    model, hist = train(X, t, cfg)

    print("\n===== Learned latent ODE =====")
    print(analysis.print_equations(model.dynamics))

    print("\n===== Fixed points =====")
    fps = analysis.find_fixed_points(model.dynamics, cfg.latent_dim, n_starts=600)
    for i, p in enumerate(fps):
        ev = np.round(p["eigvals"], 3)
        print(f"  FP{i}: z={np.round(p['z'],3)}  class={p['classification']}  eig={ev}")
    n_attr = sum("stable" in p["classification"] for p in fps)
    n_sad = sum(p["classification"] == "saddle" for p in fps)
    print(f"  -> {len(fps)} fixed points | {n_attr} attractors | {n_sad} saddles")

    print("\n===== Bifurcation scan (external mesenchymal drive mu) =====")
    vals = np.linspace(-0.5, 0.5, 21)
    scan = analysis.bifurcation_drive(model.dynamics, drive_dim=0, values=vals,
                                      latent_dim=cfg.latent_dim, n_starts=300)
    prev = None
    for s in scan:
        flag = ""
        if prev is not None and s["n_attractors"] != prev:
            flag = "  <-- bifurcation"
        prev = s["n_attractors"]
        print(f"  mu={s['drive']:+.3f} | fixed={s['n_fixed']} "
              f"attractors={s['n_attractors']} saddles={s['n_saddles']}{flag}")

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "fixed_points.json"), "w") as f:
        json.dump([{"z": p["z"].tolist(),
                    "eig_real": p["eigvals"].real.tolist(),
                    "eig_imag": p["eigvals"].imag.tolist(),
                    "class": p["classification"]} for p in fps], f, indent=2)
    with open(os.path.join(args.outdir, "bifurcation.json"), "w") as f:
        json.dump([{k: v for k, v in s.items() if k != "fixed_points"}
                   for s in scan], f, indent=2)
    print(f"\n[done] artifacts in {args.outdir}/")


if __name__ == "__main__":
    main()
