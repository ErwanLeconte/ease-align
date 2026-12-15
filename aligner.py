"""Database-side MargLLR Banded Affine Extension and scoring models for EASE-Align.

Implements Section 3 and the alignment/scoring components of Section 5 of SPEC.md:
  - K2P substitution matrix M(q | a) (kappa=2, default d=0.20, clamp d >= 1e-6)
  - Scoring modes (all in bits, background pi = [0.25]^4):
      * SCORE_MARGLLR  (0): log2( sum_a p_{j,a} M(q|a) / pi_q )  [EASE & naive_prob]
      * SCORE_EXPSCORE (1): sum_a p_{j,a} log2( M(q|a) / pi_q )  [GNUMAP ExpScore]
      * SCORE_MAP      (2): log2( M(q | b*_j) / pi_q )           [MAP-BLAST]
  - Shared @njit bidirectional X-drop banded Gotoh affine SW kernel (extend_arm_njit)
    with B=16, g_o=4.0, g_e=1.0, X=15.0 bits
  - Non-overlapping top-K HSP extraction
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from numba import njit
import numpy as np

from data_loader import ProbGenome, get_col_probs, get_consensus_base

# ---------------------------------------------------------------------------
# Constants (SPEC.md Section 3)
# ---------------------------------------------------------------------------
DEFAULT_D: float = 0.20
DEFAULT_KAPPA: float = 2.0
MIN_D: float = 1e-6

DEFAULT_BAND_B: int = 16
DEFAULT_GAP_OPEN: float = 4.0
DEFAULT_GAP_EXTEND: float = 1.0
DEFAULT_XDROP: float = 15.0

SCORE_MARGLLR: int = 0
SCORE_EXPSCORE: int = 1
SCORE_MAP: int = 2

_NEG_INF: float = -1e30


# ---------------------------------------------------------------------------
# K2P Substitution & Log-Odds Matrices
# ---------------------------------------------------------------------------
def build_k2p_matrices(
    d: float = DEFAULT_D,
    kappa: float = DEFAULT_KAPPA,
    pi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute K2P transition matrix M(q|a), log-odds matrix, and background pi.

    Returns:
        M: float64[4, 4] where M[q, a] = P(q | a) (symmetric in q, a)
        log_odds: float64[4, 4] where log_odds[q, a] = log2(M[q, a] / pi[q])
        pi_arr: float64[4] background base frequencies (default [0.25]^4)
    """
    d_eff = max(float(d), MIN_D)
    c1 = 4.0 / (kappa + 2.0)  # 1.0 for kappa=2
    c2 = 2.0 * (kappa + 1.0) / (kappa + 2.0)  # 1.5 for kappa=2

    e1 = np.exp(-c1 * d_eff)
    e2 = np.exp(-c2 * d_eff)
    p_tv = 0.25 * (1.0 - e1)
    p_ts = 0.25 * (1.0 + e1 - 2.0 * e2)
    p_id = 0.25 * (1.0 + e1 + 2.0 * e2)

    M = np.empty((4, 4), dtype=np.float64)
    for q in range(4):
        for a in range(4):
            if q == a:
                M[q, a] = p_id
            elif (q ^ a) == 2:
                M[q, a] = p_ts
            else:
                M[q, a] = p_tv

    if pi is None:
        pi_arr = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    else:
        pi_arr = np.asarray(pi, dtype=np.float64)
        pi_arr = pi_arr / pi_arr.sum()

    log_odds = np.log2(M / pi_arr[:, np.newaxis])
    return M, log_odds, pi_arr


# ---------------------------------------------------------------------------
# Pointwise Scoring Functions (@njit)
# ---------------------------------------------------------------------------
@njit(cache=True)
def score_marg_llr(
    q_base: int,
    p_col: np.ndarray,
    M: np.ndarray,
    pi: np.ndarray,
) -> float:
    """MargLLR score in bits: log2( sum_a p_a * M(q|a) / pi_q ).

    Exact invariant: p_col = [0.25]*4 => score_marg_llr == 0.0.
    """
    num = (
        p_col[0] * M[q_base, 0]
        + p_col[1] * M[q_base, 1]
        + p_col[2] * M[q_base, 2]
        + p_col[3] * M[q_base, 3]
    )
    return np.log2(num / pi[q_base])


@njit(cache=True)
def score_exp_score(
    q_base: int,
    p_col: np.ndarray,
    log_odds: np.ndarray,
) -> float:
    """GNUMAP-style ExpScore in bits: sum_a p_a * log2( M(q|a) / pi_q )."""
    return (
        p_col[0] * log_odds[q_base, 0]
        + p_col[1] * log_odds[q_base, 1]
        + p_col[2] * log_odds[q_base, 2]
        + p_col[3] * log_odds[q_base, 3]
    )


@njit(cache=True)
def score_map_base(
    q_base: int,
    b_star: int,
    log_odds: np.ndarray,
) -> float:
    """Deterministic MAP-BLAST score in bits: log2( M(q | b*) / pi_q )."""
    return log_odds[q_base, b_star]


@njit(cache=True)
def _fill_col_scores(
    db_idx: int,
    consensus_2bit: np.ndarray,
    sparse_pos: np.ndarray,
    sparse_probs: np.ndarray,
    M: np.ndarray,
    log_odds: np.ndarray,
    pi: np.ndarray,
    score_mode: int,
    out_row: np.ndarray,
) -> None:
    """Compute the 4-element score vector [s(q=0..3, db_idx)] once per DB column."""
    if score_mode == SCORE_MAP:
        b_star = int(get_consensus_base(db_idx, consensus_2bit))
        out_row[0] = log_odds[0, b_star]
        out_row[1] = log_odds[1, b_star]
        out_row[2] = log_odds[2, b_star]
        out_row[3] = log_odds[3, b_star]
        return

    p = get_col_probs(db_idx, consensus_2bit, sparse_pos, sparse_probs)
    if score_mode == SCORE_MARGLLR:
        for q in range(4):
            num = (
                p[0] * M[q, 0]
                + p[1] * M[q, 1]
                + p[2] * M[q, 2]
                + p[3] * M[q, 3]
            )
            out_row[q] = np.log2(num / pi[q])
    else:  # SCORE_EXPSCORE
        for q in range(4):
            out_row[q] = (
                p[0] * log_odds[q, 0]
                + p[1] * log_odds[q, 1]
                + p[2] * log_odds[q, 2]
                + p[3] * log_odds[q, 3]
            )


# ---------------------------------------------------------------------------
# Reusable Banded X-Drop Gotoh Arm Extension (@njit)
# ---------------------------------------------------------------------------
@njit(cache=True)
def extend_arm_njit(
    query: np.ndarray,
    i_c: int,
    j_c: int,
    direction: int,
    db_lo: int,
    db_hi: int,
    consensus_2bit: np.ndarray,
    sparse_pos: np.ndarray,
    sparse_probs: np.ndarray,
    M: np.ndarray,
    log_odds: np.ndarray,
    pi: np.ndarray,
    score_mode: int,
    band_B: int,
    gap_open: float,
    gap_extend: float,
    xdrop: float,
) -> tuple[float, int, int]:
    """Single-arm X-drop banded Gotoh affine SW kernel (shared across all methods).

    Args:
        query: uint8[m] encoded query sequence.
        i_c, j_c: anchor midpoint coordinates in query and DB.
        direction: +1 for forward arm (q[i_c:] vs db[j_c:db_hi]),
                   -1 for backward arm (reversed q[:i_c] vs reversed db[db_lo:j_c]).
        db_lo, db_hi: half-open DB boundary [db_lo, db_hi) constraining extension.
        consensus_2bit, sparse_pos, sparse_probs: Two-Tier ProbGenome arrays.
        M, log_odds, pi: precomputed K2P scoring matrices.
        score_mode: SCORE_MARGLLR (0), SCORE_EXPSCORE (1), or SCORE_MAP (2).
        band_B: half-bandwidth (default 16; band j' - i' in [-B, B]).
        gap_open, gap_extend, xdrop: affine gap penalties and X-drop threshold (bits).

    Returns:
        (best_arm_score, best_i_prime, best_j_prime)
    """
    m = query.shape[0]
    if direction == 1:
        q_max = m - i_c
        db_max = db_hi - j_c
    else:
        q_max = i_c
        db_max = j_c - db_lo

    if q_max <= 0 or db_max <= 0:
        return 0.0, 0, 0

    # Maximum DB arm columns reachable inside band [-B, B]
    max_db_needed = q_max + band_B
    if max_db_needed > db_max:
        max_db_needed = db_max

    # Lazily populated cache of 4-base scores per DB column in this arm
    col_scores = np.empty((max_db_needed, 4), dtype=np.float64)
    col_computed = 0

    width = 2 * band_B + 1
    H_prev = np.full(width, _NEG_INF, dtype=np.float64)
    F_prev = np.full(width, _NEG_INF, dtype=np.float64)
    H_curr = np.full(width, _NEG_INF, dtype=np.float64)
    F_curr = np.full(width, _NEG_INF, dtype=np.float64)

    # Row i' = 0: H_{0,0} = 0; boundary cells initialized via recurrence (others -inf)
    H_prev[band_B] = 0.0
    max_j0 = band_B if band_B < db_max else db_max
    for jp in range(1, max_j0 + 1):
        H_prev[band_B + jp] = -(gap_open + jp * gap_extend)

    best_score = 0.0
    best_ip = 0
    best_jp = 0
    go_ge = gap_open + gap_extend

    for ip in range(1, q_max + 1):
        j_lo = ip - band_B
        if j_lo < 0:
            j_lo = 0
        j_hi = ip + band_B
        if j_hi > db_max:
            j_hi = db_max
        if j_lo > j_hi:
            break

        # Ensure DB column scores are computed up to j_hi (each column scored once!)
        while col_computed < j_hi:
            if direction == 1:
                db_idx = j_c + col_computed
            else:
                db_idx = j_c - 1 - col_computed
            _fill_col_scores(
                db_idx,
                consensus_2bit,
                sparse_pos,
                sparse_probs,
                M,
                log_odds,
                pi,
                score_mode,
                col_scores[col_computed],
            )
            col_computed += 1

        if direction == 1:
            q_base = int(query[i_c + ip - 1])
        else:
            q_base = int(query[i_c - ip])

        # Reset H_curr / F_curr in active band
        for k in range(width):
            H_curr[k] = _NEG_INF
            F_curr[k] = _NEG_INF

        E_val = _NEG_INF
        row_max = _NEG_INF

        for jp in range(j_lo, j_hi + 1):
            k = jp - ip + band_B

            # Vertical gap F_{ip, jp} from (ip-1, jp) -> index k+1 in prev row
            f_val = _NEG_INF
            if k + 1 < width:
                f_open = H_prev[k + 1] - go_ge
                f_ext = F_prev[k + 1] - gap_extend
                f_val = f_open if f_open >= f_ext else f_ext
            F_curr[k] = f_val

            if jp == 0:
                # Column jp = 0: only vertical gap from (ip-1, 0)
                h_val = f_val
                E_val = _NEG_INF
            else:
                # Horizontal gap E_{ip, jp} from (ip, jp-1) -> index k-1 in curr row
                e_open = H_curr[k - 1] - go_ge if k > 0 else _NEG_INF
                e_ext = E_val - gap_extend
                E_val = e_open if e_open >= e_ext else e_ext

                # Match/mismatch diagonal from (ip-1, jp-1) -> index k in prev row
                diag_val = H_prev[k] + col_scores[jp - 1, q_base]

                h_val = diag_val
                if E_val > h_val:
                    h_val = E_val
                if f_val > h_val:
                    h_val = f_val

            H_curr[k] = h_val
            if h_val > row_max:
                row_max = h_val
            if h_val > best_score:
                best_score = h_val
                best_ip = ip
                best_jp = jp

        # Swap rolling row buffers
        H_prev, H_curr = H_curr, H_prev
        F_prev, F_curr = F_curr, F_prev

        if row_max < best_score - xdrop:
            break

    return best_score, best_ip, best_jp


@njit(cache=True)
def extend_seed_njit(
    query: np.ndarray,
    i0: int,
    j0: int,
    ell: int,
    db_lo: int,
    db_hi: int,
    consensus_2bit: np.ndarray,
    sparse_pos: np.ndarray,
    sparse_probs: np.ndarray,
    M: np.ndarray,
    log_odds: np.ndarray,
    pi: np.ndarray,
    score_mode: int,
    band_B: int = DEFAULT_BAND_B,
    gap_open: float = DEFAULT_GAP_OPEN,
    gap_extend: float = DEFAULT_GAP_EXTEND,
    xdrop: float = DEFAULT_XDROP,
) -> tuple[float, int, int, int, int]:
    """Bidirectional X-drop banded Gotoh extension anchored at seed midpoint.

    Anchor: (i_c, j_c) = (i0 + ell // 2, j0 + ell // 2).
    Returns: (score, q_start, q_end, db_start, db_end) with half-open coordinates.
    """
    half = ell >> 1
    i_c = i0 + half
    j_c = j0 + half

    left_score, left_i, left_j = extend_arm_njit(
        query,
        i_c,
        j_c,
        -1,
        db_lo,
        db_hi,
        consensus_2bit,
        sparse_pos,
        sparse_probs,
        M,
        log_odds,
        pi,
        score_mode,
        band_B,
        gap_open,
        gap_extend,
        xdrop,
    )
    right_score, right_i, right_j = extend_arm_njit(
        query,
        i_c,
        j_c,
        1,
        db_lo,
        db_hi,
        consensus_2bit,
        sparse_pos,
        sparse_probs,
        M,
        log_odds,
        pi,
        score_mode,
        band_B,
        gap_open,
        gap_extend,
        xdrop,
    )

    total_score = left_score + right_score
    q_start = i_c - left_i
    q_end = i_c + right_i
    db_start = j_c - left_j
    db_end = j_c + right_j
    return total_score, q_start, q_end, db_start, db_end


# ---------------------------------------------------------------------------
# HSP Data Structure & Non-Overlapping Top-K Selection
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HSP:
    """High-scoring Segment Pair returned by bidirectional banded extension."""

    score: float
    q_start: int
    q_end: int
    db_start: int
    db_end: int

    @property
    def q_len(self) -> int:
        return self.q_end - self.q_start

    @property
    def db_len(self) -> int:
        return self.db_end - self.db_start


def select_top_non_overlapping_hsps(
    scores: np.ndarray,
    q_starts: np.ndarray,
    q_ends: np.ndarray,
    db_starts: np.ndarray,
    db_ends: np.ndarray,
    top_k: int = 5,
) -> list[HSP]:
    """Select up to top_k highest-scoring DB-non-overlapping HSPs."""
    n = scores.shape[0]
    if n == 0 or top_k <= 0:
        return []

    # Sort descending by score (stable tie-break by db_start ascending)
    order = np.lexsort((db_starts, -scores))
    selected: list[HSP] = []

    for idx in order:
        sc = float(scores[idx])
        if sc <= 0.0:
            break
        ds = int(db_starts[idx])
        de = int(db_ends[idx])
        qs = int(q_starts[idx])
        qe = int(q_ends[idx])

        overlaps = False
        for prev in selected:
            if ds < prev.db_end and prev.db_start < de:
                overlaps = True
                break
        if not overlaps:
            selected.append(HSP(score=sc, q_start=qs, q_end=qe, db_start=ds, db_end=de))
            if len(selected) >= top_k:
                break

    return selected


# ---------------------------------------------------------------------------
# Aligner Configuration Helper
# ---------------------------------------------------------------------------
@dataclass
class AlignerConfig:
    """Bundled alignment parameters and precomputed K2P matrices."""

    score_mode: int = SCORE_MARGLLR
    d: float = DEFAULT_D
    kappa: float = DEFAULT_KAPPA
    band_B: int = DEFAULT_BAND_B
    gap_open: float = DEFAULT_GAP_OPEN
    gap_extend: float = DEFAULT_GAP_EXTEND
    xdrop: float = DEFAULT_XDROP
    M: np.ndarray = None  # type: ignore[assignment]
    log_odds: np.ndarray = None  # type: ignore[assignment]
    pi: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.M is None or self.log_odds is None or self.pi is None:
            self.M, self.log_odds, self.pi = build_k2p_matrices(
                d=self.d, kappa=self.kappa
            )

    def extend_seed(
        self,
        genome: ProbGenome,
        query: np.ndarray,
        i0: int,
        j0: int,
        ell: int = 16,
        db_lo: int = 0,
        db_hi: int | None = None,
    ) -> HSP:
        """Convenience wrapper around extend_seed_njit."""
        hi = genome.L if db_hi is None else db_hi
        sc, qs, qe, ds, de = extend_seed_njit(
            np.ascontiguousarray(query, dtype=np.uint8),
            int(i0),
            int(j0),
            int(ell),
            int(db_lo),
            int(hi),
            genome.consensus_2bit,
            genome.sparse_pos,
            genome.sparse_probs,
            self.M,
            self.log_odds,
            self.pi,
            int(self.score_mode),
            int(self.band_B),
            float(self.gap_open),
            float(self.gap_extend),
            float(self.xdrop),
        )
        return HSP(score=float(sc), q_start=int(qs), q_end=int(qe), db_start=int(ds), db_end=int(de))
