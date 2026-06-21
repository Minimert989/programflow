"""Gene program scores for EMT state space.

Computes fixed biological coordinate scores from expression data:
- Epithelial score: CDH1, EPCAM, KRT8/18/19, claudins, occludin, TJP1, DSP
- Mesenchymal score: VIM, FN1, ZEB1/2, SNAI1/2, TWIST1, ITGA5, SERPINE1, COL1A1
- TGFβ/SMAD response: SERPINE1, SMAD7, JUNB, ID1/2, CTGF, PMEPA1, SKIL
- EMT_diff score: Mesenchymal - Epithelial (1D commitment axis)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# Gene lists (human symbols; mouse orthologs handled by case-insensitive match or explicit mapping)
EPITHELIAL_GENES = ['CDH1','EPCAM','KRT8','KRT18','KRT19','CLDN3','CLDN4','OCLN','TJP1','DSP','CDH2']
# CDH2 is NOT epithelial - remove it. Keep only epithelial-specific.
EPITHELIAL_GENES = ['CDH1','EPCAM','KRT8','KRT18','KRT19','CLDN3','CLDN4','OCLN','TJP1','DSP']

MESENCHYMAL_GENES = ['VIM','FN1','ZEB1','ZEB2','SNAI1','SNAI2','TWIST1','ITGA5','SERPINE1','COL1A1']

TGFB_RESPONSE_GENES = ['SERPINE1','SMAD7','JUNB','ID1','ID2','CTGF','PMEPA1','SKIL']

# Mouse orthologs for common EMT genes (lowercase or initial-cap)
MOUSE_ALIASES = {
    'cdh1': 'Cdh1', 'epcam': 'Epcam', 'krt8': 'Krt8', 'krt18': 'Krt18', 'krt19': 'Krt19',
    'cldn3': 'Cldn3', 'cldn4': 'Cldn4', 'ocln': 'Ocln', 'tjp1': 'Tjp1', 'dsp': 'Dsp',
    'vim': 'Vim', 'fn1': 'Fn1', 'zeb1': 'Zeb1', 'zeb2': 'Zeb2', 'snai1': 'Snai1',
    'snai2': 'Snai2', 'twist1': 'Twist1', 'itga5': 'Itga5', 'serpine1': 'Serpine1',
    'col1a1': 'Col1a1', 'smad7': 'Smad7', 'junb': 'Junb', 'id1': 'Id1', 'id2': 'Id2',
    'ctgf': 'Ctgf', 'pmepa1': 'Pmepa1', 'skil': 'Skil',
}


def find_matching_genes(gene_list: list[str], available_genes: list) -> list:
    """Find genes from gene_list that exist in available_genes (case-insensitive)."""
    avail_str = {str(g).upper(): g for g in available_genes}
    matched = []
    for g in gene_list:
        key = g.upper()
        if key in avail_str:
            matched.append(avail_str[key])
    return matched


def compute_program_scores(expr_df: pd.DataFrame, gene_list: list[str]) -> np.ndarray:
    """Compute mean z-scored expression for a gene program.
    
    Args:
        expr_df: (genes × samples) expression matrix
        gene_list: list of gene names in this program
    
    Returns:
        (n_samples,) array of program scores
    """
    matched = find_matching_genes(gene_list, list(expr_df.index))
    if len(matched) < 2:
        return np.zeros(expr_df.shape[1])
    sub = expr_df.loc[matched]
    # Z-score each gene across samples
    z = (sub.values - sub.values.mean(axis=1, keepdims=True)) / (sub.values.std(axis=1, keepdims=True) + 1e-8)
    return z.mean(axis=0)


def build_state_matrix(expr_df: pd.DataFrame) -> pd.DataFrame:
    """Build (n_samples × 3) state matrix: [Epi, Mes, TGFβ].
    
    Also computes EMT_diff = Mes - Epi and EMT_ratio = Mes / (Epi + Mes + 1e-8).
    """
    epi = compute_program_scores(expr_df, EPITHELIAL_GENES)
    mes = compute_program_scores(expr_df, MESENCHYMAL_GENES)
    tgf = compute_program_scores(expr_df, TGFB_RESPONSE_GENES)
    
    return pd.DataFrame({
        'Epi': epi,
        'Mes': mes,
        'TGFb': tgf,
        'EMT_diff': mes - epi,
    }, index=expr_df.columns)
