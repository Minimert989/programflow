# ProgramFlow

**Gene-Program State-Space Analysis Reveals Threshold and Branching Signatures in EMT scRNA-seq**

Minwoo Ryu · Independent Research

## Overview

ProgramFlow analyzes EMT transcriptional dynamics by anchoring state variables in fixed gene-program scores (epithelial, mesenchymal, TGFβ-response) — without encoders, decoders, or latent variables. It tests whether scRNA-seq data contains dynamical transition signatures: dose-ordered thresholds, branch-composition shifts, perturbation responses, and mechanism-distinct EMT routes.

### Key results

| Dataset | Type | Finding |
|---------|------|---------|
| GSE213753 | MCF10A dose-response scRNA-seq (8,882 cells) | Dose-ordered threshold-like transition at 0→12.5 pM |
| GSE200981 | MCF10A time-course scRNA-seq (2,125 cells) | Branch-composition shifts, 3-trajectory model |
| GSE147405 | A549 TGFβ + 23 kinase inhibitors (1,959 cells) | Perturbation-responsive state movement |
| GSE114397 | HMLE TGFβ vs ZEB1 OE (11,019 cells) | Mechanism-distinct EMT convergence |

## Quick start

```bash
git clone https://github.com/Minimert989/programflow.git
cd programflow
pip install -r requirements.txt
python run.py --source synthetic --latent 2 --degree 3 --epochs 600
python build_pdf.py
```

## Structure

```
├── paper.md              # Manuscript (18 pages)
├── paper.pdf             # Built PDF
├── build_pdf.py          # PDF builder (base64-embedded figures)
├── run.py                # End-to-end training script
├── geoflow/              # Latent ODE + ProgramFlow-ODE modules
├── programflow/          # Gene-program score computation
├── processed_data/       # Per-dose summaries, branch fractions, per-compound CSV
├── data_gse213753/       # GBC-to-dose mapping (verified 0–800 pM)
├── paper_figures/        # Figure 1–5 (PNG)
└── requirements.txt      # Python dependencies
```

## Data

All datasets are publicly available from NCBI GEO. The GBC-to-TGFβ concentration mapping (GSE213753) was verified from the original study's processing scripts. See `paper.md` §4.1 and §4.8 for full details.

## License

MIT
