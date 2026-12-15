"""Information-Weighted Stratified Gumbel E-Value Calibration for EASE-Align.

Implements Section 4 of SPEC.md:
  - Effective length: L_eff = sum_{j=0}^{L-1} (1 - H_j / 2)
  - 2x2 Stratification over non-overlapping W=1000 bp windows split at dataset
    medians (gc_med, h_med):
      0: LowGC_LowH
      1: LowGC_HighH
      2: HighGC_LowH
      3: HighGC_HighH
  - Gumbel MLE calibration (N_cal=200 random i.i.d. queries, m_cal=300,
    filtering S <= 0 before 20-iter Newton-Raphson MLE)
  - Exact mixture E-value for full-genome search:
      E_full(S, m) = sum_{c=0}^3 K_hat_c * m * L_eff_c * exp(-lambda_hat_c * S)
  - Stratum-restricted E-value for stratum c:
      E_c(S, m) = K_hat_c * m * L_eff_c * exp(-lambda_hat_c * S)
  - Global unstratified calibration helper (for Exp 4 baselines)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np

from aligner import AlignerConfig
from data_loader import ProbGenome
from seeding import CSRSeedIndex, SearchWorkspace, search_query

# ---------------------------------------------------------------------------
# Constants (SPEC.md Section 4)
# ---------------------------------------------------------------------------
STRATUM_NAMES: tuple[str, ...] = (
    "LowGC_LowH",
    "LowGC_HighH",
    "HighGC_LowH",
    "HighGC_HighH",
)
STRATUM_NAME_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(STRATUM_NAMES)
}

DEFAULT_WINDOW_SIZE: int = 1000
DEFAULT_N_CAL: int = 200
DEFAULT_M_CAL: int = 300
DEFAULT_NR_ITERS: int = 20
DEFAULT_CAL_SEED: int = 42


# ---------------------------------------------------------------------------
# Effective Length & 2x2 Genome Stratification
# ---------------------------------------------------------------------------
def compute_effective_length(entropy: np.ndarray) -> float:
    """Compute information-weighted effective length sum_j (1 - H_j / 2)."""
    return float(np.sum(1.0 - np.asarray(entropy, dtype=np.float64) / 2.0))


@dataclass
class GenomeStratification:
    """2x2 (GC% x Mean Entropy) stratification of a ProbGenome into W-bp windows."""

    window_size: int
    gc_median: float
    h_median: float
    window_strata: np.ndarray  # int8[n_windows] in {0, 1, 2, 3}
    site_stratum: np.ndarray  # int8[L] in {0, 1, 2, 3}
    L_by_stratum: np.ndarray  # int64[4] raw bp per stratum
    L_eff_by_stratum: np.ndarray  # float64[4] effective length per stratum
    n_windows_by_stratum: np.ndarray  # int64[4] window counts per stratum
    base_freqs_by_stratum: np.ndarray  # float64[4, 4] empirical base freqs per stratum
    global_base_freqs: np.ndarray  # float64[4]

    @property
    def L_total(self) -> int:
        return int(self.L_by_stratum.sum())

    @property
    def L_eff_total(self) -> float:
        return float(self.L_eff_by_stratum.sum())


def stratify_genome(
    genome: ProbGenome,
    window_size: int = DEFAULT_WINDOW_SIZE,
) -> GenomeStratification:
    """Partition ProbGenome into non-overlapping W-bp windows and 4 GC x H strata."""
    L = genome.L
    W = int(window_size)
    n_windows = (L + W - 1) // W

    consensus = genome.get_consensus_array()
    entropy64 = genome.entropy.astype(np.float64)
    info_weight = 1.0 - entropy64 / 2.0

    win_gc = np.empty(n_windows, dtype=np.float64)
    win_h = np.empty(n_windows, dtype=np.float64)
    for w_idx in range(n_windows):
        s = w_idx * W
        e = min(s + W, L)
        c_slice = consensus[s:e]
        win_gc[w_idx] = float(np.mean((c_slice == 1) | (c_slice == 2)))
        win_h[w_idx] = float(np.mean(entropy64[s:e]))

    gc_med = float(np.median(win_gc))
    h_med = float(np.median(win_h))

    # 0: LowGC_LowH, 1: LowGC_HighH, 2: HighGC_LowH, 3: HighGC_HighH
    high_gc = win_gc >= gc_med
    high_h = win_h >= h_med
    window_strata = (high_gc.astype(np.int8) * 2 + high_h.astype(np.int8)).astype(np.int8)

    site_stratum = np.empty(L, dtype=np.int8)
    for w_idx in range(n_windows):
        s = w_idx * W
        e = min(s + W, L)
        site_stratum[s:e] = window_strata[w_idx]

    L_by_stratum = np.zeros(4, dtype=np.int64)
    L_eff_by_stratum = np.zeros(4, dtype=np.float64)
    n_windows_by_stratum = np.zeros(4, dtype=np.int64)
    base_freqs_by_stratum = np.full((4, 4), 0.25, dtype=np.float64)

    for c in range(4):
        mask = site_stratum == c
        cnt = int(np.sum(mask))
        L_by_stratum[c] = cnt
        L_eff_by_stratum[c] = float(np.sum(info_weight[mask]))
        n_windows_by_stratum[c] = int(np.sum(window_strata == c))
        if cnt > 0:
            counts = np.bincount(consensus[mask], minlength=4).astype(np.float64)
            base_freqs_by_stratum[c] = counts / counts.sum()

    global_counts = np.bincount(consensus, minlength=4).astype(np.float64)
    global_base_freqs = global_counts / global_counts.sum()

    return GenomeStratification(
        window_size=W,
        gc_median=gc_med,
        h_median=h_med,
        window_strata=window_strata,
        site_stratum=site_stratum,
        L_by_stratum=L_by_stratum,
        L_eff_by_stratum=L_eff_by_stratum,
        n_windows_by_stratum=n_windows_by_stratum,
        base_freqs_by_stratum=base_freqs_by_stratum,
        global_base_freqs=global_base_freqs,
    )


# ---------------------------------------------------------------------------
# Gumbel MLE (Newton-Raphson)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GumbelParams:
    """Fitted Karlin-Altschul / Gumbel parameters for one stratum or global DB."""

    stratum: str
    lambda_hat: float
    K_hat: float
    mu_hat: float
    beta_hat: float
    L_used: float
    m_cal: int
    n_total: int
    n_pos: int
    mean_pos_score: float


def fit_gumbel_mle(
    scores: np.ndarray,
    m_cal: int,
    db_len: float,
    stratum_name: str = "all",
    n_iters: int = DEFAULT_NR_ITERS,
) -> GumbelParams:
    """Fit Gumbel (EVD) MLE via Newton-Raphson after filtering S <= 0.

    Solves:
      f(beta) = beta - mean(S) + sum_k (S_k * exp(-S_k/beta)) / sum_k exp(-S_k/beta) = 0
    starting from beta_0 = (sqrt(6) / pi) * std(S) for n_iters=20 iterations.
    Sets:
      mu = -beta * ln( (1 / N_pos) * sum_k exp(-S_k / beta) )
      lambda_hat = 1 / beta
      K_hat = exp(lambda_hat * mu) / (m_cal * db_len)
    """
    arr = np.asarray(scores, dtype=np.float64)
    n_total = int(arr.shape[0])
    pos = arr[arr > 0.0]
    n_pos = int(pos.shape[0])

    if n_pos < 2:
        raise ValueError(
            f"Gumbel MLE for stratum {stratum_name!r} requires >= 2 positive scores, "
            f"got n_pos={n_pos} out of {n_total}."
        )
    if db_len <= 0.0 or m_cal <= 0:
        raise ValueError(f"Invalid effective search space: m_cal={m_cal}, db_len={db_len}.")

    s_mean = float(np.mean(pos))
    s_std = float(np.std(pos, ddof=0))
    s_min = float(np.min(pos))

    # Method-of-moments initializer
    beta = max((np.sqrt(6.0) / np.pi) * s_std, 1e-3)

    # Newton-Raphson with numerically stable log-sum-exp shift (s - s_min >= 0)
    shifted = pos - s_min
    for _ in range(n_iters):
        ex = np.exp(-shifted / beta)
        sum_ex = float(np.sum(ex))
        if sum_ex <= 0.0 or not np.isfinite(sum_ex):
            beta = max(beta * 1.5, 1e-3)
            continue
        w = ex / sum_ex
        ew_s = float(np.sum(w * pos))
        var_w_s = float(np.sum(w * (pos - ew_s) ** 2))

        f_val = beta - s_mean + ew_s
        df_val = 1.0 + var_w_s / (beta * beta)  # strictly >= 1.0
        step = f_val / df_val
        beta_new = beta - step
        if beta_new <= 1e-6:
            beta = 0.5 * beta
        else:
            beta = beta_new

    # Numerically stable mu = s_min - beta * ln(mean(exp(-(S - s_min)/beta)))
    mean_shifted_ex = float(np.mean(np.exp(-shifted / beta)))
    mu = s_min - beta * float(np.log(mean_shifted_ex))
    lambda_hat = 1.0 / beta
    K_hat = float(np.exp(lambda_hat * mu) / (float(m_cal) * float(db_len)))

    return GumbelParams(
        stratum=stratum_name,
        lambda_hat=float(lambda_hat),
        K_hat=float(K_hat),
        mu_hat=float(mu),
        beta_hat=float(beta),
        L_used=float(db_len),
        m_cal=int(m_cal),
        n_total=n_total,
        n_pos=n_pos,
        mean_pos_score=s_mean,
    )


# ---------------------------------------------------------------------------
# Stratified & Unstratified E-Value Models
# ---------------------------------------------------------------------------
@dataclass
class StratifiedEValueModel:
    """Calibrated 4-stratum E-value model supporting stratum & full-DB mixture E-values."""

    stratification: GenomeStratification
    params: tuple[GumbelParams, GumbelParams, GumbelParams, GumbelParams]

    def get_stratum_params(self, stratum: Union[int, str]) -> GumbelParams:
        c = STRATUM_NAME_TO_ID[stratum] if isinstance(stratum, str) else int(stratum)
        return self.params[c]

    def evalue_stratum(
        self,
        score: Union[float, np.ndarray],
        m: int,
        stratum: Union[int, str],
    ) -> Union[float, np.ndarray]:
        """Stratum-restricted E-value: E_c(S) = K_hat_c * m * L_eff_c * exp(-lambda_hat_c * S)."""
        p = self.get_stratum_params(stratum)
        s = np.asarray(score, dtype=np.float64)
        ev = p.K_hat * float(m) * p.L_used * np.exp(-p.lambda_hat * s)
        return float(ev) if np.ndim(score) == 0 else ev

    def evalue_full(
        self,
        score: Union[float, np.ndarray],
        m: int,
    ) -> Union[float, np.ndarray]:
        """Full-genome exact mixture E-value: sum_{c=0}^3 K_hat_c * m * L_eff_c * exp(-lambda_hat_c * S)."""
        s = np.asarray(score, dtype=np.float64)
        total = np.zeros_like(s, dtype=np.float64)
        fm = float(m)
        for p in self.params:
            total = total + p.K_hat * fm * p.L_used * np.exp(-p.lambda_hat * s)
        return float(total) if np.ndim(score) == 0 else total


@dataclass
class GlobalEValueModel:
    """Single global unstratified Gumbel E-value model (e.g. raw-L baseline for Exp 4)."""

    params: GumbelParams

    def evalue(
        self,
        score: Union[float, np.ndarray],
        m: int,
        db_len_override: float | None = None,
    ) -> Union[float, np.ndarray]:
        """Compute global E(S) = K_hat * m * L * exp(-lambda_hat * S)."""
        L_use = self.params.L_used if db_len_override is None else float(db_len_override)
        s = np.asarray(score, dtype=np.float64)
        ev = self.params.K_hat * float(m) * L_use * np.exp(-self.params.lambda_hat * s)
        return float(ev) if np.ndim(score) == 0 else ev


# ---------------------------------------------------------------------------
# Calibration Runners
# ---------------------------------------------------------------------------
def calibrate_stratified_evalues(
    genome: ProbGenome,
    index: CSRSeedIndex,
    aligner_cfg: AlignerConfig,
    stratification: GenomeStratification | None = None,
    n_cal: int = DEFAULT_N_CAL,
    m_cal: int = DEFAULT_M_CAL,
    window_size: int = DEFAULT_WINDOW_SIZE,
    seed: int = DEFAULT_CAL_SEED,
    workspace: SearchWorkspace | None = None,
) -> StratifiedEValueModel:
    """Calibrate per-stratum Gumbel parameters (lambda_hat_c, K_hat_c) using L_eff_c.

    For each stratum c in {0..3}:
      - Draws n_cal=200 random i.i.d. queries of length m_cal=300 from stratum c's
        empirical base frequencies.
      - Aligns against all windows in stratum c using a single reusable SearchWorkspace.
      - Filters S_k <= 0 before 20-iter Newton-Raphson Gumbel MLE.
    """
    if stratification is None:
        stratification = stratify_genome(genome, window_size=window_size)
    if workspace is None:
        workspace = SearchWorkspace(genome.L, m_max=max(1024, m_cal))

    rng = np.random.default_rng(seed)
    fitted: list[GumbelParams] = []

    for c in range(4):
        freqs = stratification.base_freqs_by_stratum[c]
        max_scores = np.empty(n_cal, dtype=np.float64)
        for k in range(n_cal):
            q = rng.choice(4, size=m_cal, p=freqs).astype(np.uint8)
            res = search_query(
                genome=genome,
                index=index,
                aligner_cfg=aligner_cfg,
                query=q,
                workspace=workspace,
                top_k=1,
                site_stratum=stratification.site_stratum,
                target_stratum=c,
                window_size=stratification.window_size,
            )
            max_scores[k] = res.max_score

        params_c = fit_gumbel_mle(
            scores=max_scores,
            m_cal=m_cal,
            db_len=float(stratification.L_eff_by_stratum[c]),
            stratum_name=STRATUM_NAMES[c],
        )
        fitted.append(params_c)

    return StratifiedEValueModel(
        stratification=stratification,
        params=(fitted[0], fitted[1], fitted[2], fitted[3]),
    )


def calibrate_global_evalues(
    genome: ProbGenome,
    index: CSRSeedIndex,
    aligner_cfg: AlignerConfig,
    use_leff: bool = False,
    n_cal: int = DEFAULT_N_CAL,
    m_cal: int = DEFAULT_M_CAL,
    seed: int = DEFAULT_CAL_SEED,
    workspace: SearchWorkspace | None = None,
) -> GlobalEValueModel:
    """Calibrate a single global unstratified Gumbel model (raw L or L_eff)."""
    if workspace is None:
        workspace = SearchWorkspace(genome.L, m_max=max(1024, m_cal))

    consensus = genome.get_consensus_array()
    counts = np.bincount(consensus, minlength=4).astype(np.float64)
    freqs = counts / counts.sum()

    rng = np.random.default_rng(seed)
    max_scores = np.empty(n_cal, dtype=np.float64)
    for k in range(n_cal):
        q = rng.choice(4, size=m_cal, p=freqs).astype(np.uint8)
        res = search_query(
            genome=genome,
            index=index,
            aligner_cfg=aligner_cfg,
            query=q,
            workspace=workspace,
            top_k=1,
        )
        max_scores[k] = res.max_score

    db_len = genome.L_eff if use_leff else float(genome.L)
    params = fit_gumbel_mle(
        scores=max_scores,
        m_cal=m_cal,
        db_len=db_len,
        stratum_name="all",
    )
    return GlobalEValueModel(params=params)
