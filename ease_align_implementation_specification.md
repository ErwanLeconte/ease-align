# EASE-Align Implementation Specification (`SPEC.md`)

**Objective:** Implement **EASE-Align** (Entropy-Adaptive Seed-and-Extend) to align deterministic DNA queries ($Q \in \{\text{A,C,G,T}\}^m$, forward strand) against a probabilistic ancestral genome ($P \in [0,1]^{4 \times L}$).
**Stack & Budget:** Python 3.10+, NumPy, Numba (`@njit`), Matplotlib. Fixed RNG seed `42`. Total benchmark runtime `< 180 s` (excluding one-time Numba JIT warmup).
**Layout:** `./data/`, `./results/`, `./figures/`, and 7 modules: `data_loader.py`, `seeding.py`, `aligner.py`, `evalue.py`, `simulate.py`, `run_benchmarks.py`, `make_figures.py`.

## 1. Input Data & Two-Tier Sparse Storage (`data_loader.py`)
- **Base Encoding:** `A=0, C=1, G=2, T=3` (`q == a` is identity; `(q ^ a) == 2` is transition; `(q ^ a) & 1 == 1` is transversion).
- **Course Dataset (`./data/`):**
  - `chr22 boroeutherian portion.txt`: single uppercase line (`.strip()`), exact length $L = 604{,}466$.
  - `confidence values.txt`: 3,022,330 bytes; $L$ space-separated floats $c_j \in [0, 1]$ loaded via `np.fromstring(text, sep=' ', dtype=np.float32)`.
- **Dual Loaders:**
  - `load_professor_format(seq_path, conf_path)`: asserts `len(seq) == len(conf) == 604466`; constructs $p_{j, b^*_j} = c_j$ and $p_{j, b \ne b^*_j} = (1 - c_j) / 3$.
  - `load_prob_matrix(P)`: accepts any general `float32[4, L]` distribution matrix (column-normalized to sum to 1).
- **Site Entropy & Sparsity Cutoff:** $H_j = -\sum_{b=0}^{3} p_{j,b}\log_2 p_{j,b} \in [0, 2]$ ($0\log_2 0 = 0$). Set $\tau = 0.10$ bits (keeps $c_j \ge 0.99$ sites in Tier 1).
- **Two-Tier Data Structure (`ProbGenome`):**
  - **Tier 1 (all $L$ sites):** `consensus_2bit: uint8[ceil(L/4)]`; packs MAP base $b^*_j = \arg\max_b p_{j,b}$ into bits `2*(j & 3)..2*(j & 3)+1` of byte `j >> 2`; unpack via `(consensus_2bit[j >> 2] >> (2 * (j & 3))) & 3`.
  - **Tier 2 ($M$ uncertain sites with $H_j > \tau$):** sorted `sparse_pos: int32[M]` and `sparse_probs: uint8[M, 4]` where $q_{m,b} = \text{round}(255\, p_{j,b})$ and argmax is adjusted by $255 - \sum_b q_{m,b}$ so rows sum to 255. Store auxiliary `entropy: float32[L]`.
  - **Footprint & `@njit` Lookup:** Core storage $= \lceil L/4 \rceil + 8M$ bytes (vs. $16L$ dense `float32`). `get_col_probs(j, consensus_2bit, sparse_pos, sparse_probs)` binary-searches `sparse_pos`: returns `sparse_probs[m] / 255.0` if found, else the one-hot vector of Tier-1 $b^*_j$.

## 2. Entropy-Routed Spaced Seeding (`seeding.py`)
- **Soft-Masking:** Site $j$ is soft-masked if $H_j > H_{\max} = 1.5$ bits (excluded from seed care-slots, still traversed during alignment extension).
- **Complementary Spaced Mask Bank ($r=4$, weight $w=11$, span $\ell=16$, `1`=care, `0`=wildcard; zeros cover all interior slots `1..14`):**
  - `M0 = "1101101011101101"` (0s: 2,5,7,11,14) | `M1 = "1011011101011011"` (0s: 1,4,8,10,13)
  - `M2 = "1110110110110101"` (0s: 3,6,9,12,14) | `M3 = "1101011011101011"` (0s: 2,4,7,11,13)
- **Dynamic Per-Position Routing:** For each DB window start $j \in [0, L - \ell]$, mask `r_idx` is valid iff $\max_{u:\, M_{\text{r\_idx}}[u]=1} H_{j+u} \le H_{\max}$. If no mask is valid, skip indexing $j$. Otherwise route $j$ exclusively to $r^*(j) = \arg\max_{\text{valid } \text{r\_idx}} \sum_{u:\, M_{\text{r\_idx}}[u]=0} H_{j+u}$ (lowest `r_idx` on tie).
- **Top-$K$ Joint-Probability Expansion ($K=4$, $\delta=0.05$):** Over the 11 care offsets $u_0,\dots,u_{10}$ of $M_{r^*(j)}$, run width-$K$ beam search tracking 22-bit keys (`key = (key << 2) | base`) and partial joint probability $P(s) = \prod_{t} p_{j+u_t, s_t}$. At Tier-1 slots shift all active keys by $b^*$; at Tier-2 slots expand bases with $p > 0$, prune partial probabilities $< \delta$, and keep the top-$K$. Insert surviving keys ($P(s) \ge \delta$) into table $r^*(j)$.
- **CSR Index (`@njit`-compatible):** 4 flat CSR hash tables: `offsets: int32[4, 4**11 + 1]` ($\approx 67.1\text{ MB}$) and `positions: int32[N_{r_idx}]` per mask `r_idx` (total entries $\le K L$).
- **Query Lookup & Diagonal Deduplication:** For every query start $i \in [0, m - \ell]$ and mask `r_idx` $\in \{0..3\}$ (keeping `m` strictly for query length), pack the 22-bit care-slot key and look up table `r_idx`. Skip buckets with count $> f_{\max} = 64$. Pre-allocate reusable `rightmost_db` (`int32[L + m_max]`) and `diag_stamp` (`int32[L + m_max]`, init `0`) **once** across queries per diagonal $d = j - i + m$; treat `diag_stamp[d] != query_id` as empty (avoiding per-query array resets). Skip hit if `diag_stamp[d] == query_id` and `j <= rightmost_db[d]`, else extend and set `diag_stamp[d] = query_id`, `rightmost_db[d] = db_end` (or `max(rightmost_db[d], db_end)` if already stamped).

## 3. Database-Side MargLLR Banded Affine Extension (`aligner.py`)
- **Kimura 2-Parameter (K2P) Model ($\kappa=2$, default $d=0.20$, background $\pi=[0.25]^4$):**
  - $P_{\text{tv}}(d) = \frac{1}{4}(1 - e^{-d})$, $P_{\text{ts}}(d) = \frac{1}{4}(1 + e^{-d} - 2e^{-1.5d})$, $P_{\text{id}}(d) = \frac{1}{4}(1 + e^{-d} + 2e^{-1.5d})$ (clamp $d \ge 10^{-6}$).
  - Precompute $4 \times 4$ `float64` matrix $M(q \mid a) = P_{\text{id}}$ if $q=a$, $P_{\text{ts}}$ if $(q \oplus a)=2$, else $P_{\text{tv}}$.
- **MargLLR Score (bits):** $s_{\text{Marg}}(q_i, \mathbf{p}_j) = \log_2 \frac{\sum_{a=0}^3 p_{j,a}\, M(q_i \mid a)}{\pi_{q_i}}$. Exact invariant: $\mathbf{p}_j = [0.25]^4 \implies s_{\text{Marg}} = 0.0$.
- **Bidirectional X-Drop Banded Gotoh SW (`@njit`):** Half-bandwidth $B = 16$, gap open $g_o = 4.0$, gap extend $g_e = 1.0$, X-drop $X = 15.0$ bits. Anchor at seed midpoint $(i_c, j_c) = (i_0 + \ell//2,\; j_0 + \ell//2)$:
  - Call one reusable `extend_arm_njit` kernel forward on `q[i_c:]` vs. `db[j_c:]` and backward on reversed `q[:i_c]` vs. `db[:j_c]`.
  - In shifted arm indices $(i', j')$ with band $j' - i' \in [-B, B]$, initialize $H_{0,0} = 0$ (all other boundary cells $-\infty$):
    - $E_{i',j'} = \max(H_{i',j'-1} - g_o - g_e,\; E_{i',j'-1} - g_e)$, $F_{i',j'} = \max(H_{i'-1,j'} - g_o - g_e,\; F_{i'-1,j'} - g_e)$,
    - $H_{i',j'} = \max(H_{i'-1,j'-1} + s(q_{i'}, \mathbf{p}_{j'}),\; E_{i',j'},\; F_{i',j'})$.
  - Track `(best_arm_score, best_i', best_j')`; stop arm when `row_max < best_arm_score - X`. Combine `score = best_left + best_right`, outputting `(score, q_start, q_end, db_start, db_end)`. Return top-1 (and top-5 non-overlapping) HSPs per query.

## 4. Information-Weighted Stratified E-Values (`evalue.py`)
- **Effective Length:** $L_{\text{eff}} = \sum_{j=0}^{L-1} (1 - H_j / 2)$.
- **2x2 Stratification:** Partition DB into non-overlapping $W = 1000$-bp windows; compute MAP GC% and mean entropy $\bar{H}$. Split at dataset medians `(gc_med, h_med)` into 4 strata $c \in \{0,1,2,3\}$ (`LowGC_LowH`, `LowGC_HighH`, `HighGC_LowH`, `HighGC_HighH`).
- **Gumbel MLE Calibration:** For each stratum $c$, align $N_{\text{cal}} = 200$ random i.i.d. queries ($m_{\text{cal}} = 300$, drawn from stratum base frequencies) against all windows in stratum $c$ (effective length $L_{\text{eff},c}$) to collect max scores $\{S_k\}$, filtering out any queries with $S_k \le 0$ before MLE. Solve $\beta - \bar{S} + \frac{\sum_k S_k e^{-S_k/\beta}}{\sum_k e^{-S_k/\beta}} = 0$ via Newton-Raphson (init $\beta_0 = \frac{\sqrt{6}}{\pi}\text{std}(S)$, 20 iters); set $\mu_c = -\beta \ln(\frac{1}{N_{\text{pos}}}\sum_k e^{-S_k/\beta})$, $\hat{\lambda}_c = 1/\beta$, $\hat{K}_c = e^{\hat{\lambda}_c \mu_c} / (m_{\text{cal}}\, L_{\text{eff},c})$.
- **Hit E-Value:** For full-genome search, compute the exact mixture sum across strata: $E_{\text{full}}(S) = \sum_{c=0}^{3} \hat{K}_c \cdot m \cdot L_{\text{eff},c} \cdot e^{-\hat{\lambda}_c S}$. For a stratum-restricted search in stratum $c$, compute $E_c(S) = \hat{K}_c \cdot m \cdot L_{\text{eff},c} \cdot e^{-\hat{\lambda}_c S}$.

## 5. Baselines (`seeding.py`, `aligner.py`)
All baselines share `extend_arm_njit` (`B=16, g_o=4.0, g_e=1.0, X=15.0`) and the diagonal hit table:
- **`map_blast` (MAP-Consensus BLAST):** Single contiguous $k=11$ CSR index on Tier-1 MAP consensus; deterministic K2P score $s_{\text{MAP}}(q_i, b^*_j) = \log_2(M(q_i \mid b^*_j) / \pi_{q_i})$.
- **`expscore` (GNUMAP-Style ExpScore):** EASE entropy-routed index + banded SW using $s_{\text{Exp}}(q_i, \mathbf{p}_j) = \sum_{a=0}^3 p_{j,a}\log_2(M(q_i \mid a) / \pi_{q_i})$ (isolates Jensen's inequality penalty).
- **`naive_prob` (Naive Contiguous Prob-Seeding):** Single contiguous $k=11$ CSR index expanding all combinations of bases with $p_{j,b} \ge 0.05$ (hard-capped at `64` keys/site to prevent OOM; separately log exact uncapped fan-out $\prod_{u=0}^{10} |\{b: p_{j+u,b} \ge 0.05\}|$) + MargLLR extension.

## 6. Experiments, Verification & Output Schemas (`simulate.py`, `run_benchmarks.py`, `make_figures.py`)
- **Query Simulator (`simulate.py`):** At locus $j$ ($m = 150$), sample true ancestral bases $a_{j+u} \sim \mathbf{p}_{j+u}$, mutate via K2P ($\kappa=2$, distance $d$), and apply 2% per-base indel rate (50/50 ins/del, geometric length $p=0.5$, cap 5 bp). Top-1 hit is correct (`recall_at_1`) iff HSP overlaps `[j, j+m)` by $\ge 50\%$ of `min(m, db_end - db_start)`.
- **Pre-Benchmark Unit Tests:** (1) `abs(s_marg(q, [0.25]*4)) < 1e-12` and `s_exp(q, [0.25]*4) < -0.5`; (2) `L_eff == L` when all $H_j=0$ and Tier-2 quantization error `<= 1/255`; (3) EASE `recall_at_1 >= 0.85` on 20 smoke queries ($d=0.10$) in `< 5 s` post-JIT.
- **Four Experiments (`run_benchmarks.py`, total runtime `< 180 s`):**
  1. **Exp 1 — Divergence Sweep (`results_summary.csv`, `failure_cases.json`):** $N=200$ random-locus queries per $d \in \{0.05, 0.15, 0.25, 0.35\}$ (`stratum="all"`) across all 4 methods. Log 5 concrete contrast/failure cases to `failure_cases.json`.
  2. **Exp 2 — Uncertainty Stratification (`results_summary.csv`):** At $d=0.20$, $N=200$ queries per 150-bp window stratum—`crisp` ($\bar{H}<0.05$), `moderate` ($0.10 \le \bar{H}<0.35$), `blurry` ($\bar{H} \ge 0.35$; if $<50$ windows qualify, use top 2% highest-$\bar{H}$ windows, sampling with replacement if needed)—across all 4 methods.
  3. **Exp 3 — Ablation & Speed-Sensitivity (`ablation.csv`):** At $d=0.20$ on `all` ($N=200$) and `blurry` ($N=200$), run 7 variants: `full_ease`, `r1_single_mask` (`M0`), `random_mask_route`, `K1_map_only`, `K2_expand`, `no_softmask`, `expscore_ablation`.
  4. **Exp 4 — E-Value Calibration (`evalue_cal.csv`):** Run $N=500$ shuffled null queries ($m=150$) against the full DB (`stratum="all"`, using $E_{\text{full}}$) **and** separately against the `HighGC_LowH` and `LowGC_HighH` strata (using $E_c$); evaluate `ease_stratified_leff`, `unstratified_rawL` (single global Gumbel fit with raw $L$), and `expscore_rawL` at ranks `r in {1, 5, 10, 25, 50, 100}` (`expected_fp = N * predicted_evalue`, `rel_error = abs(expected_fp - rank) / rank`).

### Exact Output File & Figure Schemas
- **`./results/data_summary.json`:** `{L, gc_content, mean_conf, median_conf, mean_entropy, L_eff, pct_uncertain_tau, pct_softmasked, conf_histogram: {bin_edges, counts}, tier1_bytes, tier2_bytes, dense_float32_bytes, compression_ratio, projected_3gb_gb, naive_uncapped_mean_fanout, naive_uncapped_max_fanout}` (where `projected_3gb_gb = (tier1_bytes + tier2_bytes) * (3e9 / L) / 1e9`).
- **`./results/results_summary.csv`:** `experiment,method,divergence,stratum,n_queries,recall_at_1,mean_score,mean_aln_len_ratio,mean_runtime_ms,mean_seeds_checked,index_mb`
- **`./results/ablation.csv`:** `variant,stratum,n_queries,recall_at_1,mean_score,mean_runtime_ms,index_entries,index_mb,projected_3gb_gb` (where `projected_3gb_gb = (offsets_bytes + positions_bytes * (3e9 / L)) / 1e9`).
- **`./results/evalue_cal.csv`:** `model,stratum,lambda_hat,K_hat,rank,observed_fp,predicted_evalue,expected_fp,rel_error`
- **`./results/failure_cases.json`:** List of 5 objects: `{query_id, experiment, divergence, stratum, true_db_start, true_db_end, window_mean_H, ease_top_db_start, ease_score, ease_correct, map_blast_correct, expscore_correct, failure_mode, notes}`
- **`./figures/` (`make_figures.py`, Okabe-Ito palette, font $\ge 8\text{ pt}$, export `.pdf` + 300-DPI `.png`):**
  1. `fig1_accuracy_vs_divergence.pdf` — Exp 1: Recall@1 vs. $d$ (4 methods, 95% Wilson CI).
  2. `fig2_high_vs_low_confidence.pdf` — Exp 2: 2-panel grouped bars (Recall@1 & `mean_aln_len_ratio` across `crisp`/`moderate`/`blurry`).
  3. `fig3_runtime_vs_sensitivity.pdf` — Exp 3: Pareto plot of `mean_runtime_ms` vs. `blurry` Recall@1 (marker size $\propto$ `index_mb`).
  4. `fig4_evalue_calibration.pdf` — Exp 4: log-log `expected_fp` vs. `observed_fp` (rank) with $y = x$ ideal line.