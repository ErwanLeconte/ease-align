# EASE-Align: Entropy-Adaptive Seed-and-Extend

**EASE-Align** is a database-side probabilistic local sequence aligner designed to search standard DNA queries ($Q \in \{\mathrm{A,C,G,T}\}^m$) against gigabase-scale probabilistic references ($P \in [0,1]^{4 \times L}$), such as computationally reconstructed ancestral mammalian genomes.

Developed for **COMP 561: Computational Biology Methods and Research** (McGill University) by Erwan Leconte.

---

## Overview

Existing probabilistic aligners model uncertainty on the short query while assuming a deterministic reference database. EASE-Align flips this paradigm by exploiting the fact that reference uncertainty is known at index time:

1. **Two-Tier Sparse Storage (`data_loader.py`):** Packs the maximum *a posteriori* (MAP) consensus in 2-bit DNA for all $L$ sites and stores quantized `uint8` 4-base posteriors only where Shannon entropy $H_j > \tau = 0.10$\,bits ($3.12\times$ compression; $15.37$\,GB projected for a $3$\,Gb genome vs.\ $48.0$\,GB dense `float32`).
2. **Entropy-Routed Spaced Seeding (`seeding.py`):** Soft-masks ultra-blurry sites ($H_j > 1.5$\,bits), dynamically routes each window to the mask in a 4-mask complementary bank ($w=11, \ell=16$) whose wildcards absorb maximum entropy, and caps joint-probability expansion via width-$K$ ($K=4$) beam search.
3. **Database-Side MargLLR Banded Extension (`aligner.py`):** Scores alignments using a Kimura 2-parameter ($\kappa=2$) evolutionary model and database-side Marginalized Log-Likelihood Ratios (MargLLR) inside a Numba-compiled (`@njit`) bidirectional X-drop banded Gotoh kernel ($B=16, g_o=4.0, g_e=1.0, X=15.0$\,bits).
4. **Information-Weighted Stratified E-Values (`evalue.py`):** Replaces raw genome length $L$ with effective length $L_{\mathrm{eff}} = \sum_j (1 - H_j/2)$ and calibrates Gumbel parameters via maximum likelihood across a $2 \times 2$ grid of GC content and entropy.

---

## Repository Structure

```text
├── data_loader.py       # Two-Tier Sparse Storage (ProbGenome), loaders, & 3 Gb RAM estimator
├── seeding.py           # Entropy-routed spaced seeding, CSR index, workspace, & baselines
├── aligner.py           # K2P model, MargLLR/ExpScore, & @njit bidirectional Gotoh kernel
├── evalue.py            # L_eff computation & 2x2 GC-entropy Gumbel MLE calibration
├── simulate.py          # K2P + affine-indel query simulator, locus strata, & stress blocks
├── run_benchmarks.py    # Reproduces Experiments 1–4 and exports CSV/JSON outputs
├── make_figures.py      # Generates publication vector PDF and 300-DPI PNG figures
├── test_core.py         # 5-group unit test and mathematical invariant verification suite
├── SPEC.md              # Full algorithmic and file-schema specification
├── requirements.txt     # Python dependencies
├── data/                # Input genomic sequence and confidence files
├── results/             # Generated benchmark summaries, ablations, & failure logs
└── figures/             # Generated vector PDF and PNG plots
```

---

## Installation

Requires **Python 3.10+**. Install dependencies with:

```bash
pip install -r requirements.txt
```

`requirements.txt` includes:
- `numpy>=1.24`
- `numba>=0.58` (used for `@njit` compilation of seeding, column lookup, and banded Gotoh kernels; the first run incurs a one-time ~2–3\,s JIT compilation overhead)
- `matplotlib>=3.7` (used only by `make_figures.py`)

---

## Input Data Formats

EASE-Align uses 2-bit integer encoding for DNA bases: `A = 0`, `C = 1`, `G = 2`, `T = 3`. It supports two input formats via `data_loader.py`:

### 1. Consensus + Per-Site Confidence Format (Course Dataset)
Place the two reference files in `./data/`:
- `data/chr22 boroeutherian portion.txt` — single uppercase nucleotide line of length $L$ (`604,466`\,bp).
- `data/confidence values.txt` — $L$ space-separated floats $c_j \in [0, 1]$ giving the posterior probability of the top base at each position $j$. Residual probability $(1 - c_j)/3$ is assigned uniformly to the three remaining nucleotides.

### 2. Arbitrary $4 \times L$ Posterior Probability Matrix
Any general nucleotide posterior table can be loaded directly as a `float32` array of shape `(4, L)` (rows ordered `A, C, G, T`, columns normalized to sum to `1.0`) using `load_prob_matrix(P)`.

---

## Usage

### A. Quick Verification & Full Benchmark Suite

1. **Run the core unit & invariant test suite** (verifies MargLLR zero-drift on uniform columns, quantization bounds, mask routing, search smoke tests, and E-value calibration):
   ```bash
   python test_core.py
   ```
2. **Run all four benchmark experiments** (fixed RNG seed `42`, ~62\,s post-JIT):
   ```bash
   python run_benchmarks.py
   ```
3. **Generate all publication figures** (reads from `./results/` and writes `.pdf` + `.png` files to `./figures/`):
   ```bash
   python make_figures.py
   ```

### B. Programmatic Python API

You can load a probabilistic reference, build an index, calibrate E-values, and align custom DNA queries directly from Python:

```python
import numpy as np
from data_loader import load_professor_format, load_prob_matrix, estimate_3gb_ram
from aligner import build_k2p_matrices
from seeding import build_index, SearchWorkspace, search_query_njit
from evalue import calibrate_stratified_evalues, evalue_full

# 1. Load reference genome into Two-Tier Sparse Storage (ProbGenome)
genome = load_professor_format(
    seq_path="data/chr22 boroeutherian portion.txt",
    conf_path="data/confidence values.txt",
    tau=0.10,
)
# Alternatively, load a custom (4, L) float32 probability matrix:
# genome = load_prob_matrix(P, tau=0.10)

print(estimate_3gb_ram(genome))

# 2. Build Entropy-Routed Spaced Index (default: r=4 masks, w=11, l=16, K=4, H_max=1.5)
index = build_index(genome, method="ease")

# 3. Precompute K2P substitution matrices (kappa=2, divergence d=0.20)
M_sub, log_odds = build_k2p_matrices(d=0.20, kappa=2.0)

# 4. Calibrate 2x2 GC-entropy stratified Gumbel E-value parameters
cal_params = calibrate_stratified_evalues(genome, index, M_sub, seed=42)

# 5. Encode a DNA query (A=0, C=1, G=2, T=3) and search
base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
query_seq = "CAACTAACCACCACCCCTGTCTCCACTCACCGGAACAGAGACTCCCCCAGGGAGGACAGGT"
q_arr = np.array([base_map[b] for b in query_seq], dtype=np.uint8)

workspace = SearchWorkspace(genome.L, max_query_len=1024)
hits = search_query_njit(
    q_arr,
    genome,
    index,
    M_sub,
    workspace,
    query_id=1,
    band=16,
    gap_open=4.0,
    gap_extend=1.0,
    x_drop=15.0,
)

# 6. Inspect top HSPs (score, q_start, q_end, db_start, db_end) and E-values
for score, q_start, q_end, db_start, db_end in hits:
    e_val = evalue_full(score, len(q_arr), cal_params)
    print(
        f"Score: {score:.2f} bits | E-value: {e_val:.3e} | "
        f"Query [{q_start}:{q_end}) -> DB [{db_start}:{db_end})"
    )
```

### C. Running Baselines & Ablation Variants

`seeding.py` supports all baseline methods and Experiment 3 ablation configurations via `build_index(genome, method=...)`:

| `method` / Variant Key | Description |
| :--- | :--- |
| `"ease"` / `"full_ease"` | Default EASE-Align ($r=4$ masks, entropy routing, $K=4$, $H_{\max}=1.5$, MargLLR) |
| `"map_blast"` | Deterministic solid $k=11$ index on Tier-1 MAP consensus + K2P banded Gotoh |
| `"expscore"` | EASE-Align index scored with linear expected log-odds ($s_{\mathrm{Exp}}$) instead of MargLLR |
| `"naive_prob"` | Solid $k=11$ probabilistic index expanding all bases with $p \ge 0.05$ (capped at $64$ keys/site) |
| `"K1_map_only"` | Ablation: beam width $K=1$ (MAP care bases only, routed across $r=4$ masks) |
| `"K2_expand"` | Ablation: beam width $K=2$ |
| `"no_softmask"` | Ablation: disables soft entropy masking ($H_{\max} = 2.0$\,bits) |
| `"r1_single_mask"` | Ablation: single spaced mask ($r=1$, $M_0$ only) |
| `"random_mask_route"` | Ablation: assigns each valid window to a random valid mask instead of $\arg\max$ entropy |

---

## Default Algorithmic Parameters

| Stage | Parameter | Default | Role |
| :--- | :--- | :--- | :--- |
| **Storage** | $\tau$ | `0.10`\,bits | Entropy cutoff separating Tier-1 (2-bit MAP) from Tier-2 (`uint8[4]`) |
| **Seeding** | $r, w, \ell$ | `4, 11, 16` | Complementary spaced mask bank (`M0`–`M3`) covering interior offsets `1..14` |
| **Seeding** | $H_{\max}$ | `1.5`\,bits | Soft-masking threshold for seed care positions |
| **Seeding** | $K, \delta$ | `4, 0.05` | Beam width and minimum joint-probability cutoff for care-slot expansion |
| **Seeding** | $f_{\max}$ | `64` | Maximum posting-list bucket size before frequency skipping |
| **Extension** | $\kappa, d$ | `2.0, 0.20` | Kimura 2-parameter transition/transversion ratio and default divergence |
| **Extension** | $B, g_o, g_e, X$ | `16, 4.0, 1.0, 15.0` | Half-bandwidth, gap open/extend penalties, and X-drop cutoff (bits) |
| **E-Values** | $W, N_{\mathrm{cal}}, m_{\mathrm{cal}}$ | `1000, 200, 300` | Stratification window size (bp), null calibration queries, and query length |

---

## Output Schemas (`./results/` & `./figures/`)

Running `run_benchmarks.py` and `make_figures.py` produces the following artifacts:

- **`results/data_summary.json`**: Dataset statistics (`L`, `gc_content`, `mean_conf`, `median_conf`, `mean_entropy`, `L_eff`, `pct_uncertain_tau`, `pct_softmasked`), byte footprints (`tier1_bytes`, `tier2_bytes`, `dense_float32_bytes`, `compression_ratio`, `projected_3gb_gb`), and uncapped $k=11$ fan-out metrics.
- **`results/results_summary.csv`**: Recall@1, mean alignment score (bits), mean alignment length ratio, query latency (ms), mean seed extensions, and index RAM (MB) across **Experiment 1** ($d \in \{0.05, 0.15, 0.25, 0.35\}$) and **Experiment 2** (`crisp`, `moderate`, `blurry` strata at $d=0.20$).
- **`results/ablation.csv`**: Sensitivity, runtime, posting-list entries, and projected $3$\,Gb RAM across all 7 architectural variants in **Experiment 3**.
- **`results/evalue_cal.csv`**: Fitted Gumbel parameters $(\hat{\lambda}, \hat{K})$, expected vs.\ observed false-positive counts, and relative errors across ranks $\{1, 5, 10, 25, 50, 100\}$ for **Experiment 4** (`all`, `HighGC_LowH`, and `LowGC_HighH`).
- **`results/failure_cases.json`**: Per-query execution traces for 5 diagnostic case studies (2 contrast wins against `map_blast` and `expscore`, plus 3 failure-mode analyses).
- **`figures/fig1_accuracy_vs_divergence.{pdf,png}`**: Recall@1 vs.\ evolutionary divergence $d$ with 95% Wilson confidence intervals.
- **`figures/fig2_high_vs_low_confidence.{pdf,png}`**: Recall@1 and alignment length ratio across `crisp`, `moderate`, and `blurry` loci.
- **`figures/fig3_runtime_vs_sensitivity.{pdf,png}`**: Runtime vs.\ `blurry` Recall@1 Pareto frontier scaled by projected $3$\,Gb index RAM.
- **`figures/fig4_evalue_calibration.{pdf,png}`**: Log–log calibration curves comparing expected vs.\ observed false positives against the $y=x$ ideal and $2\times$ target band.

---

## Citation

If you use this codebase or reference the paper, please cite:

```bibtex
@unpublished{leconte2026easealign,
  author = {Leconte, Erwan},
  title  = {{EASE-Align}: Entropy-Adaptive Spaced Seeding and Marginalized Log-Likelihood Alignment for Probabilistic Genomes},
  note   = {COMP 561: Computational Biology Methods and Research, School of Computer Science, McGill University},
  year   = {2026}
}
```
