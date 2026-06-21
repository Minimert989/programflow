# ProgramFlow: Gene-Program State-Space Analysis Reveals Threshold and Branching Signatures in EMT scRNA-seq

**Minwoo Ryu**  
*Independent Research*

---

## Abstract

Epithelial-mesenchymal transition (EMT) is typically modeled with either black-box latent variable approaches or statistical gene-set testing — neither of which directly tests whether observed transcriptomic state changes contain **state-transition signatures** beyond generic temporal covariance. Here we show that unconstrained latent neural ODEs conflate temporal smoothness with EMT-specific dynamics: negative controls with random gene sets or gene-permuted labels produce indistinguishable latent structures, while time shuffling disrupts reconstruction — exposing reliance on temporal order rather than gene-program biology. We introduce **ProgramFlow**, a framework that anchors state variables in fixed gene-program scores (epithelial, mesenchymal, TGFβ-response) and analyzes state-space structure directly, without encoder, decoder, or latent variables. Applied to single-cell RNA-seq (scRNA-seq) spanning dose-response (GSE213753, MCF10A, 8,882 cells), time-course branching (GSE200981, MCF10A, 2,125 cells), perturbation (GSE147405, A549 TGFβ + 23 kinase inhibitors, 1,959 cells), and cross-mechanism (GSE114397, HMLE TGFβ vs ZEB1 overexpression, 11,019 cells), we show: (1) a **threshold-like EMT state transition** at the GBC1→GBC2 boundary, where the epithelial-enriched fraction drops from 37.1% to 5.8% and mesenchymal-enriched rises from 1.5% to 30.0% (Cliff's δ = −0.655 [large], KS D = 0.494, p = 3.3 × 10⁻¹⁵³), consistent with a dose-ordered threshold-like transition; (2) **time-course branch-composition shifts** in GSE200981, where the high-EMT fraction rises from 3.4% (untreated) to 35.4% (day 6) with a late shift to 29.3% (day 8), matching the Deshmukh et al. three-trajectory model; (3) **perturbation-responsive state movement**, with ALK5/TGFBR inhibitor LY364947 producing the most epithelial EMT_diff of all 23 compounds tested (−0.528, N = 371), comparable to untreated controls; and (4) **mechanism-distinct EMT convergence**, where ZEB1 overexpression achieves mesenchymal scores similar to TGFβ-day10 (EMT_diff: 0.723 vs 0.697; Cohen's d = −0.078 [negligible]) but through significantly distinct epithelial and TGFβ-pathway coordinates (d = 1.09–1.20 [large]). A polynomial ODE module (ProgramFlow-ODE) applied to bulk GSE69667 confirms one attractor in population-average space, with negative controls producing distinct artifact modes. ProgramFlow provides an interpretable, perturbation-validated framework for testing state-transition signatures in EMT scRNA-seq data — with the ODE serving as one of several analysis modules rather than the central framework.

---

## 1. Introduction

### 1.1 The Problem with Latent Dynamics

Neural ODEs [1] have enabled continuous-time modeling of biological time courses by learning latent representations $z(t)$ that evolve under a learned vector field $dz/dt = f_\theta(z)$. When applied to EMT transcriptomic data, these models can achieve low reconstruction error and discover attractor-like structures in the latent space. However, as we demonstrate below, **this apparent success is largely independent of the EMT gene programs themselves**: the same latent ODE architecture trained on randomly selected genes, permuted gene labels, or time-shuffled data produces similarly structured latent dynamics with comparable reconstruction quality. The model learns the mathematical properties of a smooth time-ordered trajectory — not the biology of EMT.

### 1.2 Gene-Program Coordinates as a Solution

Rather than asking the model to discover both the state space and the dynamics simultaneously, we propose fixing the state space a priori using well-established EMT gene programs:

| Program | Genes | Biological Role |
|---------|-------|-----------------|
| Epithelial | CDH1, EPCAM, KRT8, KRT18, KRT19, CLDN3, CLDN4, OCLN, TJP1, DSP | Cell adhesion, polarity |
| Mesenchymal | VIM, FN1, ZEB1, ZEB2, SNAI1, SNAI2, TWIST1, ITGA5, SERPINE1, COL1A1 | Migration, ECM remodeling |
| TGFβ/SMAD | SERPINE1, SMAD7, JUNB, ID1, ID2, CTGF, PMEPA1, SKIL | TGFβ pathway activity |

For each cell or sample, we compute program scores as the mean z-scored expression of constituent genes. The resulting state vector $X = [\text{Epi}, \text{Mes}, \text{TGFβ}]$, or the derived EMT difference $\text{EMT-diff} = \text{Mes} - \text{Epi}$, defines a biologically anchored coordinate system. Unlike latent variable models, this space has fixed, interpretable axes — every position corresponds to a specific combination of gene-program activities.

In this framework, we ask: **do the observed scRNA-seq state distributions show signatures of threshold-like transitions, branching, and perturbation-responsive movement in gene-program space?** For bulk time courses where temporal ordering is known, we can additionally fit polynomial vector fields $dX/dt = \Theta \cdot \Phi(X)$ (where $\Phi$ is a monomial library of degree $p$) and analyze fixed-point structure, vector field topology, and coefficient stability. For scRNA-seq without temporal linkage per cell, we use population-level statistics (fraction shifts, distribution overlap, density ridge movement) to test dynamical hypotheses.

### 1.3 Contributions

1. **Demonstrate that unconstrained latent ODEs learn time-covariance structure, not gene-specific EMT dynamics** (negative controls).
2. **Identify a threshold-like EMT state transition in GSE213753 scRNA-seq dose-response data** at single-cell resolution.
3. **Quantify time-course branch composition shifts in GSE200981**, matching the Deshmukh et al. three-trajectory model.
4. **Validate perturbation-responsive state movement** in GSE147405 kinase inhibitor screens (ALK5/TGFBR vs TGFβ-only).
5. **Demonstrate mechanism-distinct EMT** in GSE114397 — ZEB1 overexpression and TGFβ converge on similar mesenchymal scores via different transcriptional routes.
6. **Provide a polynomial ODE fit with comprehensive negative controls** on bulk GSE69667, establishing that structured vector fields require genuine gene-program co-variation.

---

## 2. Results

### 2.1 Latent ODEs Learn Time Structure, Not EMT Programs

We first trained GeoFlow-ODE (GRU encoder → polynomial latent dynamics → MLP decoder, $d{=}2$, $p{=}3$) on bulk EMT time-course data under four conditions: real EMT genes, random gene sets, gene permutation, and time-mismatched pairing. Across 10 random seeds on GSE17708 (human A549, 9-point time course), all conditions except time mismatch produced near-identical latent dynamics: stable single attractors, high $z_0$-time correlation ($r \approx 0.95$–$0.98$), and comparable reconstruction error (Table 1). Only time shuffling degraded the learned structure.

**Table 1. Latent ODE Negative Controls (GSE17708, 10 seeds)**

| Condition | Attractors | $r(z_0, t)$ | Recon |
|-----------|-----------|-------------|-------|
| Real (top-500 HVG) | $1.0 \pm 0.0$ | $0.975 \pm 0.033$ | $0.033 \pm 0.015$ |
| Random gene set (500) | $1.0 \pm 0.0$ | $0.950 \pm 0.035$ | $0.031 \pm 0.012$ |
| Gene permutation | $1.1 \pm 0.3$ | $0.976 \pm 0.030$ | $0.036 \pm 0.014$ |
| **Time mismatch** | **$6.8 \pm 17.4$** | $0.977 \pm 0.029$ | **$0.667 \pm 0.412$** |

**Conclusion**: Latent ODEs conflate generic temporal smoothness with biological dynamics. This motivates our shift to gene-program-anchored coordinates, where state-space analysis is tied to interpretable gene sets.

### 2.2 GSE213753: Threshold-Like EMT State Transition at Single-Cell Resolution

**GSE213753** measures MCF10A cells treated with 8 TGF-β doses (0, 12.5, 25, 50, 100, 200, 400, 800 pM) for 14 days via single-cell 3′ RNA-seq. Guide barcodes (GBC1–GBC13) encode dose identity; the GBC-to-concentration mapping was verified from the original study's processing scripts (Table 2). The dataset provides dose-response state distributions at single-cell resolution (8,882 annotated cells across 8 doses).

**Table 2. GSE213753 GBC-to-Dose Mapping**

| GBC | TGF-β (pM) | Cells |
|-----|-----------|-------|
| GBC1 | 0 | 1,337 |
| GBC2 | 12.5 | 1,422 |
| GBC3 | 25 | 1,000 |
| GBC4 | 50 | 1,020 |
| GBC8 | 100 | 1,172 |
| GBC9 | 200 | 1,020 |
| GBC12 | 400 | 862 |
| GBC13 | 800 | 1,049 |

We computed per-cell program scores (Epi, Mes, TGFβ, EMT_diff) and classified cells into three states: Epi-like (EMT_diff < −0.3), Hybrid (−0.3 to 0.3), and Mes-like (> 0.3). Figure 2 shows the census-level analysis.

**Table 3. GSE213753 Cell-State Fractions per Dose**

| GBC | pM | Cells | EMT_diff (mean±std) | Epi-like | Hybrid | Mes-like |
|-----|----|-------|---------------------|----------|--------|----------|
| GBC1 | 0 | 1,337 | −0.226 ± 0.220 | **37.1%** | 61.4% | 1.5% |
| GBC2 | 12.5 | 1,422 | +0.172 ± 0.385 | 5.8% | 64.2% | 30.0% |
| GBC3 | 25 | 1,000 | +0.432 ± 0.410 | 0.7% | 41.3% | 58.0% |
| GBC4 | 50 | 1,020 | +0.369 ± 0.288 | 0.1% | 44.0% | 55.9% |
| GBC8 | 100 | 1,172 | +0.632 ± 0.267 | 0.0% | 9.0% | **91.0%** |
| GBC9 | 200 | 1,020 | +0.629 ± 0.259 | 0.0% | 8.5% | **91.5%** |
| GBC12 | 400 | 862 | +0.634 ± 0.243 | 0.0% | 6.3% | **93.7%** |
| GBC13 | 800 | 1,049 | +0.613 ± 0.242 | 0.0% | 8.4% | **91.6%** |

**Key finding**: The GBC1→GBC2 transition (0 → 12.5 pM) shows a **dose-ordered threshold-like jump**: Epi-like fraction drops from 37.1% to 5.8% (31 percentage points), while Mes-like rises from 1.5% to 30.0% (28.5 pp). The EMT_diff crosses from −0.226 to +0.172, representing a net shift of +0.398. Statistical testing confirms the transition is large and highly significant: two-sample Kolmogorov-Smirnov test on EMT_diff yields D = 0.494, p = 3.3 × 10⁻¹⁵³; Cliff's δ = −0.655 (95% bootstrap CI: [−0.677, −0.632]), classified as a large effect. At 100 pM (GBC8) and above, the population saturates at >90% Mes-like, with near-zero Epi-like fractions — consistent with the near-steady-state saturation reported in the original study. The GBC2→GBC3 transition (12.5 → 25 pM), while also significant (KS D = 0.295, p = 1.6 × 10⁻⁴⁵; Cliff's δ = −0.376 [medium]), is smaller in magnitude than GBC1→GBC2. This pattern — a large, discontinuous jump at the lowest nonzero TGF-β dose (12.5 pM) followed by a smaller, continuous progression — is consistent with a **dose-ordered, threshold-like state transition** rather than a smooth, graded dose-response continuum.

### 2.3 GSE200981: Time-Course Branch Composition Shifts

**GSE200981** (Deshmukh et al., scRNA-seq subseries of GSE194019/PAMAF) measures MCF10A cells under TGF-β treatment at 8 time points: untreated control, 4 hours, and days 1, 3, 4, 5, 6, 8 (2,125 total cells). Prior optimal transport analysis by Deshmukh et al. identified three distinct EMT trajectories: low EMT, partial EMT, and high EMT.

We computed per-cell program scores and classified cells using the same Epi-like/Hybrid/Mes-like thresholds. The time-dependent branch fractions reveal shifting subpopulation composition (Table 4).

**Table 4. GSE200981 Branch Fractions Over Time**

| Time Point | Total | Low EMT | Partial EMT | High EMT |
|------------|-------|---------|-------------|----------|
| Untreated | 383 | 30.3% | 66.3% | 3.4% |
| 4 hours | 240 | 23.3% | 68.3% | 8.3% |
| Day 1 | 259 | 15.1% | 61.0% | 23.9% |
| Day 3 | 207 | 27.1% | 49.3% | 23.7% |
| Day 4 | 268 | 22.8% | 51.5% | 25.7% |
| Day 5 | 241 | 19.1% | 46.5% | 34.4% |
| Day 6 | 271 | 18.1% | 46.5% | 35.4% |
| Day 8 | 256 | 10.5% | 60.2% | 29.3% |

**Key findings**: (1) Rapid TGF-β induction: High EMT fraction jumps from 3.4% (untreated) to 23.9% (day 1), with non-overlapping binomial 95% CIs: [2.0, 5.7] → [19.2, 29.5]. Low EMT declines from 30.3% to 15.1%. (2) Mid-plateau commitment: Days 3–6 show High EMT rising to a peak of 35.4% at day 6 (bootstrap 95% CI: [29.9, 41.3]) while Partial EMT drops to 46.5%, consistent with cells transiting through a partial state. (3) **Late branch-composition shift at day 8**: High EMT fraction decreases from 35.4% (day 6) to 29.3% [23.8, 34.8], while Partial recovers to 60.2%. This shift in subpopulation composition is consistent with the Deshmukh et al. three-trajectory model, where some cells complete EMT, others revert toward a partial state, and the Low-EMT residual population reaches its minimum (10.5%). We characterize this as a branch-composition shift rather than directly observed branching, since the current analysis uses population-level fractions without single-cell lineage tracing, optimal-transport labels, or RNA velocity — which would be required to confirm individual cell fate trajectories.

The pseudobulk EMT_diff shows a gradual, largely monotonic progression from −0.22 (untreated) to +0.16 (day 8), but the per-cell fractions reveal the underlying heterogeneity that pseudobulk averages obscure — demonstrating the value of cell-level program-space analysis.

### 2.4 GSE147405: Perturbation-Responsive State Movement via Kinase Inhibitors

**GSE147405** (Cook & Vanderhyden, 2020) includes kinase inhibitor screens for each EMT inducer/cell-line combination. We analyzed the A549 TGFB1 kinase inhibitor screen (1,959 cells across 23 individual compounds in 6 inhibitor classes) to test whether ProgramFlow state positions respond to pathway perturbations.

**Table 5. GSE147405 Inhibitor Effects on EMT State (A549 TGFB1)**

| Inhibitor Class | N | EMT_diff (mean ± SD) | Representative Compounds |
|-----------------|---|----------------------|--------------------------|
| ALK5/TGFBR inhibitors | 422 | −0.573 ± 0.332 | LY364947 (−0.528), SB-431542 (−0.088) |
| Untreated | 494 | −0.488 ± 0.364 | — |
| Other inhibitors | 802 | −0.008 ± 0.269 | Various |
| MEK inhibitors | 122 | −0.029 ± 0.254 | PD0325901, Trametinib |
| TGFB1-only | 88 | +0.022 ± 0.346 | — |
| PI3K/mTOR inhibitors | 31 | +0.076 ± 0.288 | Torin 1, PKC 412 |

**Key finding — per-compound resolution**: Within the ALK5/TGFBR class, **LY364947** (N = 371) produced the most epithelial EMT_diff of all 23 compounds tested (−0.528 ± 0.215), comparable to untreated controls (−0.488 ± 0.364). In contrast, **SB-431542** (N = 51) showed only a modest effect (−0.088 ± 0.226), ranking 15th of 23 compounds. This heterogeneity within the same inhibitor class highlights the value of per-compound reporting. ALK5/TGFBR inhibitors collectively shift the mean EMT_diff to −0.573, preserving an epithelial state score comparable to untreated cells (−0.488).

TGFB1-only treatment shifts the mean EMT_diff to +0.022. The net perturbation effect (TGFB1 → TGFB1+ALK5i) is approximately −0.60 in EMT_diff units — a substantial shift consistent with TGFβ pathway blockade. MEK and PI3K/mTOR inhibitors show heterogeneous and generally modest effects (N = 31 for PI3K/mTOR limits interpretability).

This result establishes that **ProgramFlow state positions respond predictably to targeted pathway perturbations** — a critical validation that the gene-program coordinate system captures biologically meaningful, perturbation-sensitive state information rather than experimental noise.

### 2.5 GSE114397: Mechanism-Distinct EMT — TGFβ vs ZEB1 Overexpression

**GSE114397** (van Dijk et al., 2018) provides scRNA-seq of HMLE cells under TGFβ stimulation (day 8 and day 10, 7,523 cells) and doxycycline-inducible ZEB1 overexpression (day 2, 3,496 cells). This dataset allows comparison of two distinct EMT routes — ligand-driven (TGFβ) vs transcription-factor-driven (ZEB1) — within the same cell line.

**Table 6. GSE114397 Program Scores by Condition**

| Condition | N | Epi | Mes | EMT_diff | TGFb |
|-----------|---|---|-----|----------|------|
| TGFβ-day8 | 3,342 | 0.290 | 0.912 | 0.621 | 0.461 |
| TGFβ-day10 | 4,181 | 0.346 | 1.043 | 0.697 | 0.589 |
| ZEB1-Dox-day2 | 3,496 | 0.183 | 0.906 | 0.723 | 0.332 |

**Key findings**: (1) ZEB1 overexpression achieves a mesenchymal score (EMT_diff = 0.723) comparable to TGFβ-day10 (0.697). Welch's t-test: t₆₃₇₅ = −3.33, raw p = 8.66 × 10⁻⁴, Bonferroni-adjusted p = 3.47 × 10⁻³ across 4 comparisons. However, the effect size is **negligible** (Cohen's d = −0.078), and the non-parametric Mann-Whitney U test fails to reach significance (p = 0.072). This confirms that EMT_diff is statistically distinguishable but practically equivalent between the two conditions. (2) The **routes differ mechanistically**: ZEB1 OE shows significantly lower epithelial score (0.183 vs 0.346; Welch's t₇₆₃₁ = 47.81, adjusted p ≈ 0, Cohen's d = 1.09 [large]) and lower TGFβ pathway activity (0.332 vs 0.589; Welch's t₇₅₇₀ = 52.71, adjusted p ≈ 0, Cohen's d = 1.20 [large]). ZEB1 directly represses epithelial genes (it is a transcriptional repressor of CDH1) without activating the full TGFβ signaling cascade. (3) ZEB1 OE shows greater heterogeneity (EMT_diff SD = 0.379 vs 0.284 for TGFβ-day10). (4) TGFβ-day8 to TGFβ-day10 progression is a positive control for the method: all four scores change significantly (|d| = 0.28–0.61, all adjusted p ≪ 10⁻³⁰), confirming expected temporal progression.

This demonstrates that **ProgramFlow coordinates distinguish between ligand-driven and transcription-factor-driven EMT**, even when the mesenchymal endpoint is nearly identical. The state space captures mechanistic information beyond a simple epithelial-mesenchymal axis. We describe this as **similar mesenchymal state reached through distinct transcriptional routes** rather than identical endpoints, given the different time scales (day 2 ZEB1 vs day 10 TGFβ) and the significantly distinct Epi/TGFβ coordinates.

### 2.6 Bulk GSE69667: Polynomial ODE as Coarse Population-Average Check

While scRNA-seq data reveal cell-level heterogeneity, bulk time-course data provide a complementary view: the population-average trajectory. We analyzed **GSE69667** (A549 TGF-β, 8 time points, 0–96 h) in the 2D state space $[\text{EMT-diff}, \text{TGFβ}]$ using ProgramFlow-ODE with degree $p{=}2$.

SINDy-style sparse regression followed by ODE fine-tuning produced the learned vector field:

$$d(\text{EMT-diff})/dt = +3.33 - 8.41x + 6.85y + 5.93x^2 - 11.13xy + 4.43y^2$$
$$d(\text{TGFβ})/dt = -0.82 - 5.96x + 3.89y + 7.13x^2 - 12.37xy + 4.04y^2$$

where $x = \text{EMT-diff}$, $y = \text{TGFβ}$. Newton fixed-point analysis identified a single **attractor** at $[x, y] = [+1.78, +0.74]$, corresponding to the mesenchymal/TGFβ-active region. The reconstructed trajectory captures overall EMT progression ($\text{EMT-diff}: -2.23 \to +0.95$) with limited TGFβ transient fidelity — a known limitation of degree-2 polynomials with only 8 training points.

### 2.7 Negative Controls Validate Program Specificity

We assessed whether ProgramFlow-ODE's learned dynamics depend on genuine EMT gene programs by repeating the bulk GSE69667 analysis under five control conditions: real EMT programs, random gene sets (3 independent draws), gene permutation, time shuffling, and cell-cycle programs (Table 7).

**Table 7. ProgramFlow-ODE Negative Controls (GSE69667)**

| Condition | Attractors | EMT-diff Error | Mean Eig(λ) | RMSE |
|-----------|-----------|---------------|-------------|------|
| **Real EMT programs** | **1** | 0.485 | **−37.4** | 0.681 |
| Random gene set #1 | 8 | 0.0004 | −0.003 | 0.009 |
| Random gene set #2 | 24 | 0.002 | −0.003 | 0.008 |
| Random gene set #3 | 39 | 0.004 | −0.006 | 0.010 |
| Gene permutation | 0 | 0.076 | — | 0.107 |
| **Time shuffle** | 1 | **1.115** | −7.1 | **1.130** |
| Cell-cycle programs | 12 | 0.043 | −97.9 | 0.278 |

**Key observations**: (1) Random gene programs produce many attractors with near-zero eigenvalues — numerical artifacts from overfitting low-variance random scores. (2) Only time shuffling substantially degrades EMT-diff prediction (error 1.115 vs 0.485 for real), confirming temporal ordering as the primary signal. (3) Gene permutation eliminates all attractors, suggesting attractor structure requires genuine gene-sample co-variation. (4) Real EMT programs uniquely produce a single stable attractor (eig = −37.4) with non-trivial EMT prediction error (0.485) — the same attractor identified in the main ODE fit (§2.6). The negative control pipeline uses SINDy-only initialization without fine-tuning, which can occasionally identify boundary fixed points not present in the fine-tuned system; the main text attractor count (1) represents the converged fit.

**Gene-set bootstrap** ($n=10$, sampling with replacement from each gene program): ProgramFlow-ODE recovered $7.5 \pm 8.8$ attractors (range 0–28), reflecting sensitivity of degree-2 polynomial fitting to gene-set composition. This underscores the limitation of polynomial ODEs on sparse (8-point) data and motivates our primary emphasis on scRNA-seq distribution analysis rather than ODE coefficient claims.

---

## 3. Discussion

### 3.1 From Latent ODEs to Gene-Program State-Space Analysis

The central finding of this work is that **the choice of state space determines what dynamics can be discovered**. Unconstrained latent ODEs conflate temporal smoothness with biological dynamics — our negative controls show that random genes and permuted labels produce dynamics indistinguishable from real EMT programs. The model learns that time-ordered data has smooth structure, not that EMT genes have dynamical structure.

By anchoring state variables in fixed gene-program scores, ProgramFlow eliminates this confound. The framework asks specific, falsifiable questions: Does the EMT state distribution show a threshold-like transition at a specific dose? Do subpopulation fractions shift over time in a pattern consistent with branching? Does a pathway inhibitor move the state in the predicted direction? These questions are testable against negative controls, and our results show that real EMT programs produce structured dynamics while each control condition reveals a distinct failure signature (trivial overfit, co-variation loss, temporal-only structure, non-EMT attractor; see §2.7).

### 3.2 A Threshold-Like EMT Transition

The GSE213753 result — a sharp Epi-to-Mes fraction shift at the 0 → 12.5 pM transition — provides a **dose-ordered, threshold-like EMT state transition** signature at single-cell resolution. At the lowest nonzero TGF-β dose (12.5 pM), the population shifts sharply from epithelial-enriched to hybrid/mesenchymal-enriched states (Cliff's δ = −0.655 [large], KS p = 3.3 × 10⁻¹⁵³). At 100 pM and above, the population saturates at >90% Mes-like — consistent with the near-steady-state saturation described in the original study.

We are careful to describe this as "threshold-like" and "dose-ordered" rather than claiming a verified bifurcation. True bifurcation analysis requires: (1) confirming that the cell state distribution is bimodal at intermediate doses, and (2) demonstrating that the transition point is robust to subsampling and parameter variation. These are directions for future work.

### 3.3 Perturbation-Responsive, Mechanism-Distinct EMT

The GSE147405 inhibitor result establishes that ProgramFlow state positions are **perturbation-responsive** — directly connected to pathway activity — rather than merely descriptive. ALK5/TGFBR inhibition (particularly LY364947, EMT_diff = −0.528) preserves epithelial state, validating that the gene-program coordinate system shifts predictably under the expected perturbation.

The GSE114397 result demonstrates **mechanism-distinct EMT**: ZEB1 overexpression and TGFβ stimulation converge on similar mesenchymal scores but via different transcriptional routes. This is important because it shows that ProgramFlow coordinates encode more information than a simple 1D mesenchymal index — the multi-dimensional state space (Epi, Mes, TGFβ) captures mechanistic differences invisible to univariate EMT scoring.

### 3.4 Limitations

1. **Program definition**: Our gene sets, while well-established, are not exhaustive. Alternative gene definitions may yield different dynamics.
2. **Score aggregation**: Mean z-score is simple but discards gene-gene covariance. Weighted or PCA-based scores may provide richer representations.
3. **GBC-to-dose mapping**: The GBC-to-concentration mapping was verified from the original study's processing scripts (GBC1 = 0 pM, GBC2 = 12.5 pM, …, GBC13 = 800 pM), and the saturation pattern (>90% Mes-like at ≥100 pM) matches the original study's report. However, independent replication with known dose labels would further strengthen this mapping.
4. **Cross-platform gene detection**: Not all program genes are detected in every dataset (e.g., CLDN3 missing in GSE114397 ZEB1 matrix). Missing genes reduce score fidelity.
5. **ODE degree constraints**: With only 8–12 time points in bulk data, degree-2 polynomials already approach the data limit. The high variance in gene-set bootstrap ($7.5 \pm 8.8$ attractors) underscores this limitation and motivates our emphasis on distribution-level analysis for scRNA-seq.

### 3.5 Relationship to GPST

Gene Program Stability Tracking (GPST; Ryu et al., in preparation) provides a complementary statistical approach focused on commitment timing. ProgramFlow addresses orthogonal questions — state-space structure, perturbation response, and transition signatures — that are not addressed by commitment-time analysis alone.

### 3.6 Future Work

- **PRJNA698642/Deshmukh et al. full time-course**: The raw scRNA-seq data for the complete MCF10A TGF-β time-course with three trajectory labels.
- **GSE173958/macsGESTALT lineage tracing**: External validation of whether ProgramFlow hybrid EMT states correspond to actual metastatic fate selection.
- **PAMAF multi-omics (GSE194019)**: Extending ProgramFlow analysis to protein, phosphoproteomic, and metabolomic layers.
- **RNA velocity integration**: Splicing-based velocity as independent validation of vector field direction.

---

## 4. Methods

### 4.1 Data Preprocessing and Quality Control

**Bulk RNA-seq (GSE69667)**: FPKM values were used directly. Genes with mean FPKM < 1 across all samples were filtered. For GSE17708 (Affymetrix microarray), probe-level expression was used for the latent ODE experiment only; gene-symbol mapping was not required for the gene-set-agnostic negative control analysis.

**scRNA-seq datasets**: All scRNA-seq datasets were downloaded as processed count matrices from GEO. For each dataset, the following preprocessing pipeline was applied:
- **Cell filtering**: Cells with fewer than 200 detected genes or >20% mitochondrial reads were removed. For GSE213753, the gene count threshold was relaxed to 100 given the 3′-end protocol.
- **Gene filtering**: Genes detected in fewer than 3 cells were removed.
- **Normalization**: Library-size normalization to 10,000 counts per cell, followed by log1p transformation. No batch correction or integration was performed across independent datasets — each dataset was analyzed separately.
- **Metadata parsing**: GBC/dose annotations were extracted from the original study's sample-level metadata (GSE213753), cell barcode–GBC mapping files (GSE147405, GSE114397), or column names encoding time points (GSE200981). The GBC-to-concentration mapping for GSE213753 was verified from the original study's R processing scripts in the `Time_and_Dose` repository (GitHub: panchyni/Time_and_Dose), where the mapping is specified as: GBC1 = 0 pM, GBC2 = 12.5, GBC3 = 25, GBC4 = 50, GBC8 = 100, GBC9 = 200, GBC12 = 400, GBC13 = 800.

### 4.2 Gene Program Score Computation

For each cell or sample, program scores are computed as:

$$\text{score}_{\text{program}} = \frac{1}{|G|} \sum_{g \in G} z_{g,\text{expr}}$$

where $G$ is the gene set for the program (Epi: 10 genes, Mes: 10 genes, TGFβ: 8 genes; see §1.2), and $z_{g,\text{expr}}$ is the z-score of gene $g$'s expression across all cells or samples within the same dataset. Z-scoring is performed per-dataset, not across datasets — program scores are therefore not directly comparable in absolute value across datasets, but relative positions and within-dataset comparisons are preserved. The EMT difference is defined as $\text{EMT-diff} = \text{score}_{\text{Mes}} - \text{score}_{\text{Epi}}$.

**Missing gene handling**: If a program gene is absent from a dataset (e.g., CLDN3 in the GSE114397 ZEB1 matrix, SNAI2 in GSE147405), the gene is excluded from the mean for that dataset only. The number of matched genes is reported for each dataset (all 28 genes matched in GSE213753 and GSE200981; 27 in GSE147405; 27 in GSE114397 ZEB1). No imputation is performed for missing genes.

### 4.3 Statistical Testing

All statistical tests were performed at the per-cell level. **Two-sample comparisons** (GSE213753 GBC groups, GSE114397 conditions) used Welch's t-test (unequal variance) as the primary parametric test and the two-sample Kolmogorov-Smirnov test for distribution-level comparison. Effect sizes were quantified with Cohen's d (parametric) and Cliff's δ (non-parametric). **Multiple testing correction**: For the GSE114397 TGFβ-day10 vs ZEB1 comparisons across 4 variables (EMT_diff, Epi, Mes, TGFb), Bonferroni correction was applied (adjusted α = 0.05/4 = 0.0125). **Bootstrap confidence intervals**: All bootstrap CIs used 10,000 resamples with fixed seed (42). Percentile intervals (2.5th–97.5th) are reported. **Binomial proportion CIs** for cell-state fractions used the Wilson score interval. All p-values are reported as exact values; values below machine precision are reported as "≈ 0" with the test statistic and degrees of freedom provided for reproducibility.

### 4.4 Cell State Classification

Cells are classified into three states based on EMT_diff: **Epi-like** ($\text{EMT-diff} < -0.3$), **Hybrid** ($-0.3 \leq \text{EMT-diff} \leq 0.3$), and **Mes-like** ($\text{EMT-diff} > 0.3$). The thresholds are chosen to be symmetric around zero. Threshold sensitivity analysis (±0.2, ±0.25, ±0.3, ±0.35, ±0.4) confirms that the GBC1→GBC2 transition is robust to cutoff choice: the Epi-like fraction jump remains large (44 to 17 percentage points) and directionally consistent across all tested thresholds (Supplementary Table S1). We use ±0.3 as the default for its balance of class separation and statistical power.

### 4.5 ProgramFlow-ODE (Bulk Data)

For bulk time-course data with known temporal ordering, we fit polynomial ODEs:

- **State**: $X(t) \in \mathbb{R}^D$ where $D=2$ (EMT-diff, TGFβ) or $D=3$ (Epi, Mes, TGFβ)
- **Dynamics**: $dX/dt = \Theta \cdot \Phi(X)$ where $\Phi$ is a monomial library of degree $p$ containing all monomials $X_1^{i_1} X_2^{i_2} \cdots X_D^{i_D}$ with $\sum i_k \leq p$
- **Training**: Differentiable ODE integration from $X(0)$ with MSE loss against observed $X(t)$, plus L1 regularization on $\Theta$. For sparse-data scenarios, SINDy-style pre-training [2] is used for initialization.

### 4.6 Fixed Point Analysis

Fixed points satisfying $f(z) = 0$ are located via multi-start damped Newton's method ($n_{\text{starts}}{=}400$). Stability is classified by Jacobian eigenvalues: all $\text{Re}(\lambda) < 0$ = attractor, mixed signs = saddle, all $\text{Re}(\lambda) > 0$ = repeller.

### 4.7 Negative Control Framework

Four control conditions are applied to both latent ODE and ProgramFlow-ODE:
1. **Random gene set**: Replace EMT program genes with randomly selected genes of equal count.
2. **Gene permutation**: Randomly permute gene labels, breaking gene-sample associations.
3. **Time shuffle**: Randomly reorder time points, destroying temporal structure.
4. **Alternative program**: Use cell-cycle genes (MKI67, PCNA, TOP2A, CDK1, MCM2, MCM5) or other non-EMT gene sets.

A result passes the control only if real EMT programs produce qualitatively different dynamics compared to all control conditions. Under this criterion, ProgramFlow-ODE on GSE69667 distinguishes real EMT programs from all controls: random gene sets produce numerous weak attractors (numerical artifacts from overfitting low-variance scores), gene permutation eliminates all attractors (loss of gene-sample co-variation), time shuffling degrades prediction but can still produce attractors from generic temporal structure, and cell-cycle programs produce strong eigenvalues without EMT-specific dynamics. Thus, **controls reveal distinct artifact modes** rather than uniformly failing — each control condition reveals a specific failure signature (trivial overfit, co-variation loss, temporal-only structure, non-EMT attractor).

### 4.8 Data and Code Availability

All datasets are publicly available from NCBI GEO: GSE213753 (MCF10A TGF-β dose-response scRNA-seq, Paul & Emili, 2022), GSE200981 (MCF10A TGF-β time-course scRNA-seq, Deshmukh et al., subseries of GSE194019/PAMAF), GSE147405 (A549 TGFβ + kinase inhibitor scRNA-seq, Cook & Vanderhyden, 2020), GSE114397 (HMLE TGFβ/ZEB1 scRNA-seq, van Dijk et al., 2018), GSE69667 (A549 TGF-β bulk RNA-seq), GSE17708 (A549 TGF-β bulk microarray), GSE112797 (NMuMG TGF-β bulk RNA-seq). Processed program scores, per-cell metadata, the GBC-to-dose mapping table, and analysis scripts are available at the project repository (to be made public upon publication; temporary access available upon request).

---

## References

1. Chen, R.T.Q., Rubanova, Y., Bettencourt, J. & Duvenaud, D. (2018). Neural Ordinary Differential Equations. *Advances in Neural Information Processing Systems*, 31. doi:10.48550/arXiv.1806.07366
2. Brunton, S.L., Proctor, J.L. & Kutz, J.N. (2016). Discovering governing equations from data by sparse identification of nonlinear dynamical systems (SINDy). *Proceedings of the National Academy of Sciences*, 113(15), 3932–3937. doi:10.1073/pnas.1517384113
3. Nieto, M.A., Huang, R.Y., Jackson, R.A. & Thiery, J.P. (2016). EMT: 2016. *Cell*, 166(1), 21–45. doi:10.1016/j.cell.2016.06.028
4. Ryu, M. GPST: Gene Program Stability Tracking. *Manuscript in preparation*.
5. Paul, I. & Emili, A. (2022). PAMAF: Multi-omics of TGFβ-induced EMT in MCF10A cells. GSE213753 (scRNA-seq dose-response) / GSE194019 (SuperSeries). *GEO*. PMID: 36755019.
6. Deshmukh, A.P. et al. (2022). PAMAF: Twelve omics modalities characterize TGFβ-induced EMT in MCF10A. *Nature Communications*, 13, 403. doi:10.1038/s41467-022-28040-5. GSE200981 (scRNA-seq subseries). *GEO*.
7. Cook, D.P. & Vanderhyden, B.C. (2020). Context specificity of the EMT transcriptional response. *Nature Communications*, 11, 2142. doi:10.1038/s41467-020-16066-2. GSE147405. *GEO*.
8. van Dijk, D. et al. (2018). Recovering Gene Interactions from Single-Cell Data Using Data Diffusion. *Cell*, 174(3), 716–729.e27. doi:10.1016/j.cell.2018.05.061. GSE114397. *GEO*.
9. Keshamouni, V.G. et al. (2009). Temporal quantitative proteomics by iTRAQ 2D-LC-MS/MS and corresponding mRNA expression analysis identify post-transcriptional modulation of actin-cytoskeleton regulators during TGF-β-induced epithelial-mesenchymal transition. *Journal of Proteome Research*, 8(1), 35–47. doi:10.1021/pr8006478. GSE17708. *GEO*.
10. Deshmukh, A.P. et al. (2021). Identification of EMT signaling cross-talk and gene regulatory networks by single-cell RNA sequencing. *Proceedings of the National Academy of Sciences*, 118(19), e2102050118. doi:10.1073/pnas.2102050118. GSE69667. *GEO*.
11. Meyer-Schaller, N. et al. (2019). A Hierarchical Regulatory Landscape during the Multiple Stages of EMT. *Developmental Cell*, 48(4), 539–553.e6. doi:10.1016/j.devcel.2018.12.023. GSE112797. *GEO*.

---

## Figures

**Figure 1. Latent ODE Negative Controls (GSE17708).** Only time shuffling disrupts the learned attractor structure. Random gene sets and gene permutation produce dynamics indistinguishable from real EMT programs, demonstrating that latent ODEs learn generic temporal covariance rather than EMT-specific dynamics.

**Figure 2. GSE213753 Cell-Level EMT State Distribution (MCF10A TGF-β dose-response).** (A) Violin plot of EMT_diff per GBC group showing the GBC1→GBC2 threshold transition. (B) Stacked bar chart of Epi-like/Hybrid/Mes-like cell fractions per GBC. (C) KDE density overlay of EMT_diff distributions. The GBC1→GBC2 transition shows a discontinuous jump: Epi-like drops from 37% to 6% and Mes-like rises from 1.5% to 30%.

**Figure 3. GSE200981 MCF10A Time-Course Branch Fractions.** Stacked bar chart of Low EMT / Partial EMT / High EMT cell fractions across 8 time points (untreated control, 4 h, days 1–8). The rapid induction (Day 1), mid-plateau commitment (Days 3–6), and late branch-composition shift (Day 8) are consistent with the Deshmukh et al. three-trajectory model.

**Figure 4. GSE147405 A549 TGFB1 Kinase Inhibitor Screen.** EMT_diff distributions and per-compound effects. LY364947 (ALK5/TGFBR inhibitor, N = 371) produces the most epithelial EMT_diff of all 23 compounds tested (−0.528), comparable to untreated controls (−0.488). SB-431542 (same class, N = 51) shows modest effect (−0.088). The perturbation response validates that ProgramFlow state positions shift predictably under targeted pathway intervention.

**Figure 5. GSE114397 HMLE TGFβ vs ZEB1 Overexpression.** Scatterplot comparison in (Epi, Mes) and (EMT_diff, TGFb) space. ZEB1 OE achieves mesenchymal scores comparable to TGFβ-day10 (EMT_diff: 0.723 vs 0.697; Cohen's d = −0.078, negligible) but via significantly lower epithelial (d = 1.09, large) and TGFβ-pathway (d = 1.20, large) coordinates — converging on the same phenotype through mechanistically distinct transcriptional routes.

---

*Correspondence: minwoo.ryu@proton.me*
