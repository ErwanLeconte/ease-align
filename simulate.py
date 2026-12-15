"""Evolutionary query simulator and high-entropy stress block generator for EASE-Align.

Implements Section 3 (K2P model) and Section 6 (Query Simulator) of SPEC.md:
  - Kimura 2-Parameter (K2P) substitution model (kappa=2.0, divergence d)
  - Affine-gap indels (2% per-base rate, 50/50 ins/del, geometric length p=0.5, cap 5 bp)
  - Ancestral base sampling a_{j+u} ~ p_{j+u} from Two-Tier ProbGenome
  - Entropy-stratified locus selection (all, crisp, moderate, blurry)
  - Null/shuffled query generators and Recall@1 overlap evaluation
  - High-entropy stress block generator (mixed, uniform, dirichlet, periodic_spikes)
    and genome injection utility
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from data_loader import (
    DEFAULT_H_MAX,
    DEFAULT_TAU,
    ProbGenome,
    get_col_probs,
    load_prob_matrix,
)

# ---------------------------------------------------------------------------
# Default Simulation Constants (SPEC.md)
# ---------------------------------------------------------------------------
DEFAULT_SEED: int = 42
DEFAULT_KAPPA: float = 2.0
DEFAULT_DIVERGENCE: float = 0.20
DEFAULT_QUERY_LEN: int = 150
DEFAULT_INDEL_RATE: float = 0.02
DEFAULT_INS_PROB: float = 0.50
DEFAULT_INDEL_GEOM_P: float = 0.50
DEFAULT_MAX_INDEL_LEN: int = 5
MIN_QUALIFYING_WINDOWS: int = 50


# ---------------------------------------------------------------------------
# Kimura 2-Parameter (K2P) Substitution Model
# ---------------------------------------------------------------------------
def k2p_transition_matrix(
    d: float,
    kappa: float = DEFAULT_KAPPA,
    min_d: float = 0.0,
) -> np.ndarray:
    """Compute the 4x4 float64 K2P transition matrix M[a, q] = P(q | a).

    Base encoding: A=0, C=1, G=2, T=3.
      - q == a: identity (P_id)
      - (q ^ a) == 2: transition A<->G or C<->T (P_ts)
      - (q ^ a) & 1 == 1: transversion (P_tv)

    At kappa = 2.0 (default):
      P_tv(d) = 0.25 * (1 - exp(-d))
      P_ts(d) = 0.25 * (1 + exp(-d) - 2 * exp(-1.5 * d))
      P_id(d) = 0.25 * (1 + exp(-d) + 2 * exp(-1.5 * d))
    """
    if kappa <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}.")
    if d < 0.0:
        raise ValueError(f"Evolutionary distance d must be non-negative, got {d}.")

    d_eff = max(float(d), float(min_d))
    c1 = 4.0 / (kappa + 2.0)  # = 1.0 when kappa = 2.0
    c2 = 2.0 * (kappa + 1.0) / (kappa + 2.0)  # = 1.5 when kappa = 2.0

    e1 = np.exp(-c1 * d_eff)
    e2 = np.exp(-c2 * d_eff)

    p_tv = 0.25 * (1.0 - e1)
    p_ts = 0.25 * (1.0 + e1 - 2.0 * e2)
    p_id = 0.25 * (1.0 + e1 + 2.0 * e2)

    M = np.empty((4, 4), dtype=np.float64)
    for a in range(4):
        for q in range(4):
            if q == a:
                M[a, q] = p_id
            elif (q ^ a) == 2:
                M[a, q] = p_ts
            else:
                M[a, q] = p_tv
    return M


def mutate_k2p(
    ancestral_seq: np.ndarray,
    d: float,
    rng: np.random.Generator,
    kappa: float = DEFAULT_KAPPA,
) -> np.ndarray:
    """Mutate an encoded DNA sequence (uint8 in 0..3) under the K2P model."""
    anc = np.asarray(ancestral_seq, dtype=np.uint8)
    if anc.size == 0:
        return anc.copy()
    if d == 0.0:
        return anc.copy()

    M = k2p_transition_matrix(d=d, kappa=kappa, min_d=0.0)
    cdf = np.cumsum(M, axis=1)
    cdf[:, 3] = 1.0  # ensure exact upper boundary

    u = rng.random(anc.shape[0])
    row_cdfs = cdf[anc]  # shape (L, 4)
    # Vectorized inverse-CDF sampling over 4 bases
    mutated = (
        (u >= row_cdfs[:, 0]).astype(np.uint8)
        + (u >= row_cdfs[:, 1]).astype(np.uint8)
        + (u >= row_cdfs[:, 2]).astype(np.uint8)
    )
    return mutated


# ---------------------------------------------------------------------------
# Affine-Gap Indel Simulator
# ---------------------------------------------------------------------------
def apply_affine_indels(
    seq: np.ndarray,
    rng: np.random.Generator,
    indel_rate: float = DEFAULT_INDEL_RATE,
    ins_prob: float = DEFAULT_INS_PROB,
    geom_p: float = DEFAULT_INDEL_GEOM_P,
    max_indel_len: int = DEFAULT_MAX_INDEL_LEN,
) -> tuple[np.ndarray, dict[str, int]]:
    """Apply affine-gap indels (geometric length, capped) to an encoded sequence.

    At each base position u:
      - With probability indel_rate (default 0.02), trigger an indel event:
          * Length L_indel = min(Geometric(geom_p), max_indel_len)
          * With probability ins_prob (default 0.5): insert L_indel uniform DNA
            bases before seq[u], then emit seq[u] and advance u += 1.
          * Otherwise: delete L_indel bases starting at u (advance u += L_indel).
      - Otherwise emit seq[u] and advance u += 1.

    Returns:
      (indel_seq: uint8[m_obs], stats: dict with event/base counts)
    """
    src = np.asarray(seq, dtype=np.uint8)
    n = src.shape[0]
    if n == 0 or indel_rate <= 0.0:
        return src.copy(), {
            "n_ins_events": 0,
            "n_ins_bases": 0,
            "n_del_events": 0,
            "n_del_bases": 0,
        }

    out: list[int] = []
    n_ins_events = 0
    n_ins_bases = 0
    n_del_events = 0
    n_del_bases = 0

    u = 0
    while u < n:
        if rng.random() < indel_rate:
            gap_len = min(int(rng.geometric(geom_p)), max_indel_len)
            if rng.random() < ins_prob:
                ins_bases = rng.integers(0, 4, size=gap_len, dtype=np.uint8)
                out.extend(int(b) for b in ins_bases)
                out.append(int(src[u]))
                n_ins_events += 1
                n_ins_bases += gap_len
                u += 1
            else:
                actual_del = min(gap_len, n - u)
                n_del_events += 1
                n_del_bases += actual_del
                u += actual_del
        else:
            out.append(int(src[u]))
            u += 1

    return np.array(out, dtype=np.uint8), {
        "n_ins_events": n_ins_events,
        "n_ins_bases": n_ins_bases,
        "n_del_events": n_del_events,
        "n_del_bases": n_del_bases,
    }


# ---------------------------------------------------------------------------
# Ancestral Sampling & Query Simulation
# ---------------------------------------------------------------------------
@dataclass
class SimulatedQuery:
    """A simulated descendant DNA query with ground-truth ancestral provenance."""

    query_id: int
    query_seq: np.ndarray  # uint8[m_obs]
    ancestral_seq: np.ndarray  # uint8[m]
    true_db_start: int
    true_db_end: int
    divergence: float
    stratum: str
    window_mean_H: float
    n_substitutions: int
    n_ins_events: int
    n_ins_bases: int
    n_del_events: int
    n_del_bases: int


def sample_ancestral_slice(
    genome: ProbGenome,
    start: int,
    length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample true ancestral bases a_{start+u} ~ p_{start+u} from ProbGenome."""
    if start < 0 or start + length > genome.L:
        raise IndexError(
            f"Slice [{start}, {start + length}) out of bounds for genome L={genome.L}."
        )
    anc = np.empty(length, dtype=np.uint8)
    u_draws = rng.random(length)
    for u in range(length):
        p = get_col_probs(
            start + u, genome.consensus_2bit, genome.sparse_pos, genome.sparse_probs
        )
        r = u_draws[u]
        c0 = p[0]
        c1 = c0 + p[1]
        c2 = c1 + p[2]
        if r < c0:
            anc[u] = 0
        elif r < c1:
            anc[u] = 1
        elif r < c2:
            anc[u] = 2
        else:
            anc[u] = 3
    return anc


def simulate_query(
    genome: ProbGenome,
    locus: int,
    d: float = DEFAULT_DIVERGENCE,
    query_len: int = DEFAULT_QUERY_LEN,
    rng: Optional[np.random.Generator] = None,
    query_id: int = 0,
    stratum: str = "all",
    kappa: float = DEFAULT_KAPPA,
    indel_rate: float = DEFAULT_INDEL_RATE,
    ins_prob: float = DEFAULT_INS_PROB,
    geom_p: float = DEFAULT_INDEL_GEOM_P,
    max_indel_len: int = DEFAULT_MAX_INDEL_LEN,
) -> SimulatedQuery:
    """Simulate a single descendant query from probabilistic genome locus [locus, locus+query_len)."""
    if rng is None:
        rng = np.random.default_rng(DEFAULT_SEED)

    anc = sample_ancestral_slice(genome, locus, query_len, rng)
    mut = mutate_k2p(anc, d=d, rng=rng, kappa=kappa)
    n_subs = int(np.sum(mut != anc))
    q_seq, indel_stats = apply_affine_indels(
        mut,
        rng=rng,
        indel_rate=indel_rate,
        ins_prob=ins_prob,
        geom_p=geom_p,
        max_indel_len=max_indel_len,
    )
    win_h = float(np.mean(genome.entropy[locus : locus + query_len].astype(np.float64)))

    return SimulatedQuery(
        query_id=query_id,
        query_seq=q_seq,
        ancestral_seq=anc,
        true_db_start=int(locus),
        true_db_end=int(locus + query_len),
        divergence=float(d),
        stratum=stratum,
        window_mean_H=win_h,
        n_substitutions=n_subs,
        n_ins_events=indel_stats["n_ins_events"],
        n_ins_bases=indel_stats["n_ins_bases"],
        n_del_events=indel_stats["n_del_events"],
        n_del_bases=indel_stats["n_del_bases"],
    )


def is_hit_correct(
    true_start: int,
    true_end: int,
    db_start: int,
    db_end: int,
    min_overlap_frac: float = 0.5,
) -> bool:
    """Check SPEC.md Recall@1 criterion: overlap >= 50% of min(m, db_end - db_start)."""
    overlap = max(0, min(true_end, db_end) - max(true_start, db_start))
    denom = min(true_end - true_start, db_end - db_start)
    return denom > 0 and overlap >= min_overlap_frac * denom


def select_stratified_loci(
    genome: ProbGenome,
    stratum: str,
    n_queries: int,
    window_len: int = DEFAULT_QUERY_LEN,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Select n_queries locus start positions for a given entropy stratum.

    Strata (per SPEC.md Section 6):
      - "all": uniform random starts in [0, L - window_len]
      - "crisp": non-overlapping window mean H < 0.05 (fallback: bottom 2% lowest-H if < 50 qualify)
      - "moderate": 0.10 <= mean H < 0.35 (fallback: middle 20% around median if < 50 qualify)
      - "blurry": mean H >= 0.35 (fallback: top 2% highest-H if < 50 qualify)
    """
    if rng is None:
        rng = np.random.default_rng(DEFAULT_SEED)
    if genome.L < window_len:
        raise ValueError(f"Genome length L={genome.L} < window_len={window_len}.")

    if stratum == "all":
        max_start = genome.L - window_len + 1
        return rng.integers(0, max_start, size=n_queries, dtype=np.int32)

    n_windows = genome.L // window_len
    starts = np.arange(n_windows, dtype=np.int32) * window_len
    win_H = (
        genome.entropy[: n_windows * window_len]
        .astype(np.float64)
        .reshape(n_windows, window_len)
        .mean(axis=1)
    )

    if stratum == "crisp":
        qual = np.flatnonzero(win_H < 0.05)
        if qual.size < MIN_QUALIFYING_WINDOWS:
            k = max(1, int(np.ceil(0.02 * n_windows)))
            qual = np.argsort(win_H)[:k]
    elif stratum == "moderate":
        qual = np.flatnonzero((win_H >= 0.10) & (win_H < 0.35))
        if qual.size < MIN_QUALIFYING_WINDOWS:
            order = np.argsort(win_H)
            lo = int(0.40 * n_windows)
            hi = max(lo + 1, int(0.60 * n_windows))
            qual = order[lo:hi]
    elif stratum == "blurry":
        qual = np.flatnonzero(win_H >= 0.35)
        if qual.size < MIN_QUALIFYING_WINDOWS:
            k = max(1, int(np.ceil(0.02 * n_windows)))
            qual = np.argsort(win_H)[-k:]
    else:
        raise ValueError(
            f"Unknown stratum {stratum!r}; expected one of 'all', 'crisp', 'moderate', 'blurry'."
        )

    replace = qual.size < n_queries
    chosen_win = rng.choice(qual, size=n_queries, replace=replace)
    return starts[chosen_win].astype(np.int32)


def simulate_query_batch(
    genome: ProbGenome,
    n_queries: int,
    d: float = DEFAULT_DIVERGENCE,
    stratum: str = "all",
    query_len: int = DEFAULT_QUERY_LEN,
    seed: int = DEFAULT_SEED,
    rng: Optional[np.random.Generator] = None,
    kappa: float = DEFAULT_KAPPA,
    indel_rate: float = DEFAULT_INDEL_RATE,
    ins_prob: float = DEFAULT_INS_PROB,
    geom_p: float = DEFAULT_INDEL_GEOM_P,
    max_indel_len: int = DEFAULT_MAX_INDEL_LEN,
) -> list[SimulatedQuery]:
    """Generate a reproducible batch of n_queries simulated descendant queries."""
    if rng is None:
        rng = np.random.default_rng(seed)
    loci = select_stratified_loci(
        genome, stratum=stratum, n_queries=n_queries, window_len=query_len, rng=rng
    )
    return [
        simulate_query(
            genome=genome,
            locus=int(loci[idx]),
            d=d,
            query_len=query_len,
            rng=rng,
            query_id=idx,
            stratum=stratum,
            kappa=kappa,
            indel_rate=indel_rate,
            ins_prob=ins_prob,
            geom_p=geom_p,
            max_indel_len=max_indel_len,
        )
        for idx in range(n_queries)
    ]


def simulate_null_queries(
    n_queries: int,
    query_len: int = DEFAULT_QUERY_LEN,
    base_freqs: Optional[np.ndarray] = None,
    seed: int = DEFAULT_SEED,
    rng: Optional[np.random.Generator] = None,
) -> list[np.ndarray]:
    """Generate i.i.d. random DNA queries for E-value calibration / null tests."""
    if rng is None:
        rng = np.random.default_rng(seed)
    if base_freqs is None:
        probs = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    else:
        probs = np.asarray(base_freqs, dtype=np.float64)
        probs = probs / probs.sum()
    return [
        rng.choice(4, size=query_len, p=probs).astype(np.uint8)
        for _ in range(n_queries)
    ]


def shuffle_queries(
    genome: ProbGenome,
    n_queries: int,
    query_len: int = DEFAULT_QUERY_LEN,
    seed: int = DEFAULT_SEED,
    rng: Optional[np.random.Generator] = None,
) -> list[np.ndarray]:
    """Sample real genome slices and randomly permute their bases (null queries for Exp 4)."""
    if rng is None:
        rng = np.random.default_rng(seed)
    max_start = genome.L - query_len + 1
    starts = rng.integers(0, max_start, size=n_queries)
    out: list[np.ndarray] = []
    for s in starts:
        anc = sample_ancestral_slice(genome, int(s), query_len, rng)
        rng.shuffle(anc)
        out.append(anc)
    return out


# ---------------------------------------------------------------------------
# High-Entropy Stress Block Generator & Injector
# ---------------------------------------------------------------------------
def _make_crisp_block(length: int, rng: np.random.Generator) -> np.ndarray:
    """Create a [4, length] float64 crisp block (c_j in [0.99, 1.0], H_j <= 0.10)."""
    bases = rng.integers(0, 4, size=length)
    conf = rng.uniform(0.99, 1.0, size=length)
    other = (1.0 - conf) / 3.0
    P = np.broadcast_to(other[np.newaxis, :], (4, length)).copy()
    P[bases, np.arange(length)] = conf
    return P


def _make_stress_core(
    block_len: int,
    profile: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Construct the central [4, block_len] high-entropy probability block."""
    subblocks: dict[str, tuple[int, int]] = {}

    if profile == "uniform":
        P = np.full((4, block_len), 0.25, dtype=np.float64)
        subblocks["uniform_max_H"] = (0, block_len)
        return P, subblocks

    if profile == "dirichlet":
        # High alpha concentrates near uniform -> H_j typically in [1.65, 1.98] bits
        P = rng.dirichlet(np.array([6.0, 6.0, 6.0, 6.0]), size=block_len).T
        subblocks["dirichlet_high_H"] = (0, block_len)
        return P, subblocks

    if profile == "periodic_spikes":
        # Moderate-entropy background with soft-masked high-entropy spikes every 4 bp
        P = np.empty((4, block_len), dtype=np.float64)
        bg_bases = rng.integers(0, 4, size=block_len)
        for j in range(block_len):
            if j % 4 == 0:
                P[:, j] = rng.dirichlet(np.array([8.0, 8.0, 8.0, 8.0]))
            else:
                c = rng.uniform(0.82, 0.94)
                P[:, j] = (1.0 - c) / 3.0
                P[bg_bases[j], j] = c
        subblocks["periodic_spikes"] = (0, block_len)
        return P, subblocks

    if profile == "mixed":
        # Four equal regimes testing Tier-2 2-way splits, asymmetric Dirichlet high-H,
        # periodic spikes (mask routing), and pure H=2.0 uniform white-noise blocks.
        q1 = block_len // 4
        q2 = block_len // 4
        q3 = block_len // 4
        q4 = block_len - (q1 + q2 + q3)

        parts: list[np.ndarray] = []
        offset = 0

        # 1) Exact 2-way ambiguous sites (H = 1.0 bit, Tier 2, not soft-masked)
        p1 = np.zeros((4, q1), dtype=np.float64)
        for j in range(q1):
            pair = rng.choice(4, size=2, replace=False)
            p1[pair[0], j] = 0.5
            p1[pair[1], j] = 0.5
        parts.append(p1)
        subblocks["two_way_ambiguous"] = (offset, offset + q1)
        offset += q1

        # 2) Asymmetric Dirichlet high-entropy block (H ~ 1.7-1.95 bits, soft-masked)
        p2 = rng.dirichlet(np.array([6.0, 6.0, 6.0, 6.0]), size=q2).T
        parts.append(p2)
        subblocks["dirichlet_high_H"] = (offset, offset + q2)
        offset += q2

        # 3) Periodic high-entropy spikes (stress-tests complementary masks M0..M3)
        p3, _ = _make_stress_core(q3, profile="periodic_spikes", rng=rng)
        parts.append(p3)
        subblocks["periodic_spikes"] = (offset, offset + q3)
        offset += q3

        # 4) Pure maximum-entropy uniform block (H = 2.0 bits, 4^11 naive fan-out)
        p4 = np.full((4, q4), 0.25, dtype=np.float64)
        parts.append(p4)
        subblocks["uniform_max_H"] = (offset, offset + q4)

        return np.concatenate(parts, axis=1), subblocks

    raise ValueError(
        f"Unknown stress block profile {profile!r}; "
        "expected 'mixed', 'uniform', 'dirichlet', or 'periodic_spikes'."
    )


def generate_high_entropy_stress_block(
    block_len: int = 4000,
    flank_len: int = 1000,
    profile: str = "mixed",
    rng: Optional[np.random.Generator] = None,
    seed: int = DEFAULT_SEED,
    tau: float = DEFAULT_TAU,
    h_max: float = DEFAULT_H_MAX,
) -> tuple[ProbGenome, np.ndarray, dict[str, Any]]:
    """Generate a synthetic ProbGenome containing a high-entropy stress block.

    Layout: [crisp left flank (flank_len)] + [high-entropy stress block (block_len)]
            + [crisp right flank (flank_len)].

    Returns:
      (genome, P_norm, metadata)
        - genome: Two-Tier ProbGenome built via load_prob_matrix(P_norm)
        - P_norm: float32[4, L] exact column-normalized input matrix
        - metadata: dict with coordinates, sub-block ranges, and entropy stats
    """
    if block_len <= 0 or flank_len < 0:
        raise ValueError("block_len must be > 0 and flank_len must be >= 0.")
    if rng is None:
        rng = np.random.default_rng(seed)

    left = _make_crisp_block(flank_len, rng) if flank_len > 0 else np.empty((4, 0))
    core, rel_subblocks = _make_stress_core(block_len, profile=profile, rng=rng)
    right = _make_crisp_block(flank_len, rng) if flank_len > 0 else np.empty((4, 0))

    P64 = np.concatenate([left, core, right], axis=1)
    P64 = P64 / P64.sum(axis=0, keepdims=True)
    genome = load_prob_matrix(P64, tau=tau, h_max=h_max)

    block_start = flank_len
    block_end = flank_len + block_len
    block_H = genome.entropy[block_start:block_end].astype(np.float64)

    abs_subblocks = {
        name: (block_start + s, block_start + e) for name, (s, e) in rel_subblocks.items()
    }
    metadata: dict[str, Any] = {
        "profile": profile,
        "L": int(genome.L),
        "flank_len": int(flank_len),
        "block_start": int(block_start),
        "block_end": int(block_end),
        "block_len": int(block_len),
        "subblocks": abs_subblocks,
        "block_mean_H": float(np.mean(block_H)),
        "block_max_H": float(np.max(block_H)),
        "block_pct_tier2": 100.0 * float(np.mean(block_H > tau)),
        "block_pct_softmasked": 100.0 * float(np.mean(block_H > h_max)),
    }
    return genome, P64.astype(np.float32), metadata


def inject_high_entropy_stress_block(
    base_genome: ProbGenome,
    insert_pos: int,
    block_len: int = 2000,
    profile: str = "mixed",
    rng: Optional[np.random.Generator] = None,
    seed: int = DEFAULT_SEED,
) -> tuple[ProbGenome, dict[str, Any]]:
    """Splice a high-entropy stress block into a copy of base_genome at insert_pos."""
    if insert_pos < 0 or insert_pos > base_genome.L:
        raise IndexError(
            f"insert_pos={insert_pos} out of bounds for genome L={base_genome.L}."
        )
    if rng is None:
        rng = np.random.default_rng(seed)

    base_P = base_genome.to_dense_probs(dtype=np.float64)
    core, rel_subblocks = _make_stress_core(block_len, profile=profile, rng=rng)
    spliced_P = np.concatenate(
        [base_P[:, :insert_pos], core, base_P[:, insert_pos:]], axis=1
    )
    new_genome = load_prob_matrix(
        spliced_P, tau=base_genome.tau, h_max=base_genome.h_max
    )

    block_start = int(insert_pos)
    block_end = int(insert_pos + block_len)
    block_H = new_genome.entropy[block_start:block_end].astype(np.float64)
    metadata: dict[str, Any] = {
        "profile": profile,
        "L": int(new_genome.L),
        "block_start": block_start,
        "block_end": block_end,
        "block_len": int(block_len),
        "subblocks": {
            name: (block_start + s, block_start + e)
            for name, (s, e) in rel_subblocks.items()
        },
        "block_mean_H": float(np.mean(block_H)),
        "block_max_H": float(np.max(block_H)),
        "block_pct_tier2": 100.0 * float(np.mean(block_H > new_genome.tau)),
        "block_pct_softmasked": 100.0 * float(np.mean(block_H > new_genome.h_max)),
    }
    return new_genome, metadata
