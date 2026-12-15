"""Entropy-Routed Spaced Seeding, CSR Index, and Baseline Seeders for EASE-Align.

Implements Sections 2 and 5 of SPEC.md:
  - Complementary Spaced Mask Bank (r=4, weight w=11, span ell=16)
  - Soft-masking (H_j > H_max = 1.5 bits excluded from seed care-slots)
  - Dynamic per-position mask routing (maximizing total wildcard entropy)
  - Top-K joint-probability beam expansion (K=4, delta=0.05)
  - @njit-compatible flat CSR hash tables (offsets int32[R, 4**11 + 1] + positions)
  - Query lookup with f_max=64 bucket filtering and pre-allocated reusable
    rightmost_db + diag_stamp diagonal deduplication buffers (no per-query resets)
  - All 3 baselines sharing extend_arm_njit and diagonal deduplication:
      * map_blast  (contiguous k=11 MAP consensus + SCORE_MAP)
      * expscore   (EASE entropy-routed index + SCORE_EXPSCORE)
      * naive_prob (contiguous k=11 expanding p >= 0.05, hard cap 64 + SCORE_MARGLLR)
  - Ablation configurations for Exp 3
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional, Sequence

from numba import njit
import numpy as np

from aligner import (
    DEFAULT_BAND_B,
    DEFAULT_D,
    DEFAULT_GAP_EXTEND,
    DEFAULT_GAP_OPEN,
    DEFAULT_XDROP,
    HSP,
    SCORE_EXPSCORE,
    SCORE_MAP,
    SCORE_MARGLLR,
    AlignerConfig,
    extend_seed_njit,
    select_top_non_overlapping_hsps,
)
from data_loader import (
    DEFAULT_H_MAX,
    HUMAN_GENOME_BP,
    ProbGenome,
    find_sparse_index,
    get_consensus_base,
)

# ---------------------------------------------------------------------------
# Constants & Mask Definitions (SPEC.md Section 2 & 5)
# ---------------------------------------------------------------------------
EASE_MASKS: tuple[str, ...] = (
    "1101101011101101",  # M0 (0s: 2, 5, 7, 11, 14)
    "1011011101011011",  # M1 (0s: 1, 4, 8, 10, 13)
    "1110110110110101",  # M2 (0s: 3, 6, 9, 12, 14)
    "1101011011101011",  # M3 (0s: 2, 4, 7, 11, 13)
)
CONTIGUOUS_11_MASK: tuple[str, ...] = ("11111111111",)

DEFAULT_WEIGHT: int = 11
DEFAULT_K: int = 4
DEFAULT_DELTA: float = 0.05
DEFAULT_F_MAX: int = 64
DEFAULT_NAIVE_PROB_THRESH: float = 0.05
DEFAULT_NAIVE_CAP: int = 64

ROUTING_ENTROPY: int = 0
ROUTING_RANDOM: int = 1

_EMPTY_STRATUM = np.empty(0, dtype=np.int8)


def parse_masks(masks: Sequence[str]) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Parse binary mask strings ('1'=care, '0'=wildcard) into offset tables.

    Returns:
        care_offsets: int32[R, w]
        wild_offsets: int32[R, ell - w]
        weight: int (w)
        span: int (ell)
    """
    if len(masks) == 0:
        raise ValueError("masks must be non-empty.")
    span = len(masks[0])
    weight = masks[0].count("1")
    n_wild = span - weight
    R = len(masks)

    care = np.empty((R, weight), dtype=np.int32)
    wild = np.empty((R, n_wild), dtype=np.int32)
    for r_idx, mstr in enumerate(masks):
        if len(mstr) != span:
            raise ValueError(f"Mask {r_idx} length {len(mstr)} != span {span}.")
        c_list = [u for u, ch in enumerate(mstr) if ch == "1"]
        w_list = [u for u, ch in enumerate(mstr) if ch == "0"]
        if len(c_list) != weight or len(c_list) + len(w_list) != span:
            raise ValueError(f"Invalid mask {mstr!r}: expected weight {weight} of '0'/'1'.")
        care[r_idx] = c_list
        if n_wild > 0:
            wild[r_idx] = w_list
    return care, wild, weight, span


# ---------------------------------------------------------------------------
# Dynamic Per-Position Mask Routing (@njit)
# ---------------------------------------------------------------------------
@njit(cache=True)
def route_window_njit(
    j: int,
    entropy: np.ndarray,
    care_offsets: np.ndarray,
    wild_offsets: np.ndarray,
    h_max: float,
    use_softmask: bool,
) -> int:
    """Route DB window [j, j+ell) to the valid mask maximizing wildcard entropy.

    Returns r_idx in {0..R-1} (lowest r_idx on tie), or -1 if no mask is valid.
    """
    n_masks = care_offsets.shape[0]
    w = care_offsets.shape[1]
    n_wild = wild_offsets.shape[1]

    best_r = -1
    best_wild_h = -1.0

    for r_idx in range(n_masks):
        if use_softmask:
            valid = True
            for t in range(w):
                if entropy[j + care_offsets[r_idx, t]] > h_max:
                    valid = False
                    break
            if not valid:
                continue

        wild_h = 0.0
        for u in range(n_wild):
            wild_h += entropy[j + wild_offsets[r_idx, u]]

        if best_r < 0 or wild_h > best_wild_h:
            best_wild_h = wild_h
            best_r = r_idx

    return best_r


@njit(cache=True)
def route_all_windows_njit(
    L: int,
    span: int,
    entropy: np.ndarray,
    care_offsets: np.ndarray,
    wild_offsets: np.ndarray,
    h_max: float,
    use_softmask: bool,
    routing_mode: int,
    rand_u32: np.ndarray,
) -> np.ndarray:
    """Compute routed mask index r*(j) in {-1, 0..R-1} for all j in [0, L-span]."""
    n_win = L - span + 1
    routes = np.full(n_win, -1, dtype=np.int8)
    n_masks = care_offsets.shape[0]
    w = care_offsets.shape[1]

    if routing_mode == ROUTING_ENTROPY:
        for j in range(n_win):
            routes[j] = np.int8(
                route_window_njit(
                    j, entropy, care_offsets, wild_offsets, h_max, use_softmask
                )
            )
    else:  # ROUTING_RANDOM among valid masks
        valid_buf = np.empty(n_masks, dtype=np.int32)
        for j in range(n_win):
            n_valid = 0
            for r_idx in range(n_masks):
                if use_softmask:
                    ok = True
                    for t in range(w):
                        if entropy[j + care_offsets[r_idx, t]] > h_max:
                            ok = False
                            break
                    if not ok:
                        continue
                valid_buf[n_valid] = r_idx
                n_valid += 1
            if n_valid > 0:
                pick = int(rand_u32[j] % np.uint32(n_valid))
                routes[j] = np.int8(valid_buf[pick])
    return routes


# ---------------------------------------------------------------------------
# Seed Expansion Kernels (@njit)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _expand_topk_window_njit(
    j: int,
    care_row: np.ndarray,
    consensus_2bit: np.ndarray,
    sparse_pos: np.ndarray,
    sparse_probs: np.ndarray,
    K: int,
    delta: float,
    out_keys: np.ndarray,
) -> int:
    """Width-K joint-probability beam search over care slots of one window.

    Returns the number of surviving 22-bit keys (<= K) written into out_keys.
    """
    w = care_row.shape[0]
    inv255 = 1.0 / 255.0

    keys_curr = np.empty(K, dtype=np.int32)
    probs_curr = np.empty(K, dtype=np.float64)
    cand_keys = np.empty(4 * K, dtype=np.int32)
    cand_probs = np.empty(4 * K, dtype=np.float64)

    n_active = 1
    keys_curr[0] = 0
    probs_curr[0] = 1.0

    for t in range(w):
        pos = j + care_row[t]
        m_idx = find_sparse_index(pos, sparse_pos)
        if m_idx < 0:
            # Tier-1 deterministic MAP site
            b_star = int(get_consensus_base(pos, consensus_2bit))
            for a in range(n_active):
                keys_curr[a] = (keys_curr[a] << 2) | b_star
        else:
            # Tier-2 probabilistic site: expand bases with p > 0, prune < delta, keep top-K
            n_cand = 0
            for a in range(n_active):
                base_key = keys_curr[a] << 2
                base_p = probs_curr[a]
                for b in range(4):
                    qb = sparse_probs[m_idx, b]
                    if qb > 0:
                        np_val = base_p * (qb * inv255)
                        if np_val >= delta:
                            cand_keys[n_cand] = base_key | b
                            cand_probs[n_cand] = np_val
                            n_cand += 1

            if n_cand == 0:
                return 0

            if n_cand <= K:
                for c in range(n_cand):
                    keys_curr[c] = cand_keys[c]
                    probs_curr[c] = cand_probs[c]
                n_active = n_cand
            else:
                # Partial selection of top-K by prob descending (tie-break smaller key)
                for sel in range(K):
                    best_idx = sel
                    best_p = cand_probs[sel]
                    best_k = cand_keys[sel]
                    for c in range(sel + 1, n_cand):
                        cp = cand_probs[c]
                        ck = cand_keys[c]
                        if cp > best_p or (cp == best_p and ck < best_k):
                            best_p = cp
                            best_k = ck
                            best_idx = c
                    if best_idx != sel:
                        cand_probs[best_idx] = cand_probs[sel]
                        cand_keys[best_idx] = cand_keys[sel]
                        cand_probs[sel] = best_p
                        cand_keys[sel] = best_k
                    keys_curr[sel] = best_k
                    probs_curr[sel] = best_p
                n_active = K

    for a in range(n_active):
        out_keys[a] = keys_curr[a]
    return n_active


@njit(cache=True)
def _expand_naive_prob_window_njit(
    j: int,
    care_row: np.ndarray,
    consensus_2bit: np.ndarray,
    sparse_pos: np.ndarray,
    sparse_probs: np.ndarray,
    p_thresh: float,
    cap: int,
    out_keys: np.ndarray,
) -> int:
    """Naive contiguous prob-seeding: expand all bases with p >= p_thresh, hard-capped at cap."""
    w = care_row.shape[0]
    inv255 = 1.0 / 255.0

    keys_curr = np.empty(cap, dtype=np.int32)
    keys_next = np.empty(cap, dtype=np.int32)
    qual_bases = np.empty(4, dtype=np.int32)
    qual_probs = np.empty(4, dtype=np.int32)

    n_active = 1
    keys_curr[0] = 0

    for t in range(w):
        pos = j + care_row[t]
        m_idx = find_sparse_index(pos, sparse_pos)
        if m_idx < 0:
            b_star = int(get_consensus_base(pos, consensus_2bit))
            for a in range(n_active):
                keys_curr[a] = (keys_curr[a] << 2) | b_star
        else:
            # Gather bases with p >= p_thresh, sorted descending by quantized prob
            n_q = 0
            best_b = 0
            best_q = -1
            for b in range(4):
                qb = int(sparse_probs[m_idx, b])
                if qb > best_q:
                    best_q = qb
                    best_b = b
                if qb * inv255 >= p_thresh:
                    qual_bases[n_q] = b
                    qual_probs[n_q] = qb
                    n_q += 1
            if n_q == 0:
                qual_bases[0] = best_b
                qual_probs[0] = best_q
                n_q = 1
            elif n_q > 1:
                # Insertion sort descending by prob (at most 4 items)
                for a in range(1, n_q):
                    kb = qual_bases[a]
                    kp = qual_probs[a]
                    idx = a - 1
                    while idx >= 0 and qual_probs[idx] < kp:
                        qual_bases[idx + 1] = qual_bases[idx]
                        qual_probs[idx + 1] = qual_probs[idx]
                        idx -= 1
                    qual_bases[idx + 1] = kb
                    qual_probs[idx + 1] = kp

            if n_q == 1:
                b0 = qual_bases[0]
                for a in range(n_active):
                    keys_curr[a] = (keys_curr[a] << 2) | b0
            else:
                # Expand up to cap (highest-probability bases first)
                n_next = 0
                for qi in range(n_q):
                    b = qual_bases[qi]
                    for a in range(n_active):
                        keys_next[n_next] = (keys_curr[a] << 2) | b
                        n_next += 1
                        if n_next >= cap:
                            break
                    if n_next >= cap:
                        break
                for a in range(n_next):
                    keys_curr[a] = keys_next[a]
                n_active = n_next

    for a in range(n_active):
        out_keys[a] = keys_curr[a]
    return n_active


# ---------------------------------------------------------------------------
# Two-Pass CSR Index Builders (@njit)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _build_ease_csr_njit(
    L: int,
    span: int,
    weight: int,
    consensus_2bit: np.ndarray,
    sparse_pos: np.ndarray,
    sparse_probs: np.ndarray,
    care_offsets: np.ndarray,
    routes: np.ndarray,
    K: int,
    delta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-pass CSR builder for entropy-routed Top-K spaced seeding."""
    n_masks = care_offsets.shape[0]
    n_buckets = 1 << (2 * weight)
    n_win = L - span + 1

    offsets = np.zeros((n_masks, n_buckets + 1), dtype=np.int32)
    key_buf = np.empty(K, dtype=np.int32)

    # Pass 1: count bucket occurrences
    for j in range(n_win):
        r_idx = int(routes[j])
        if r_idx < 0:
            continue
        n_keys = _expand_topk_window_njit(
            j,
            care_offsets[r_idx],
            consensus_2bit,
            sparse_pos,
            sparse_probs,
            K,
            delta,
            key_buf,
        )
        for c in range(n_keys):
            offsets[r_idx, key_buf[c] + 1] += 1

    # Prefix sum per mask table
    table_starts = np.empty(n_masks, dtype=np.int32)
    total_entries = 0
    for r_idx in range(n_masks):
        table_starts[r_idx] = total_entries
        acc = 0
        for b in range(1, n_buckets + 1):
            acc += offsets[r_idx, b]
            offsets[r_idx, b] = acc
        total_entries += acc

    # Pass 2: scatter positions into flat CSR array
    positions_flat = np.empty(total_entries, dtype=np.int32)
    write_ptr = offsets[:, :-1].copy()

    for j in range(n_win):
        r_idx = int(routes[j])
        if r_idx < 0:
            continue
        n_keys = _expand_topk_window_njit(
            j,
            care_offsets[r_idx],
            consensus_2bit,
            sparse_pos,
            sparse_probs,
            K,
            delta,
            key_buf,
        )
        t_start = table_starts[r_idx]
        for c in range(n_keys):
            key = key_buf[c]
            slot = write_ptr[r_idx, key]
            positions_flat[t_start + slot] = j
            write_ptr[r_idx, key] = slot + 1

    return offsets, positions_flat, table_starts


@njit(cache=True)
def _build_map_blast_csr_njit(
    L: int,
    weight: int,
    consensus_2bit: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-pass CSR builder for contiguous k=11 MAP consensus baseline."""
    n_buckets = 1 << (2 * weight)
    n_win = L - weight + 1
    mask_bits = n_buckets - 1

    offsets = np.zeros((1, n_buckets + 1), dtype=np.int32)

    # Pass 1: rolling 22-bit key count
    if n_win > 0:
        key = 0
        for t in range(weight):
            key = (key << 2) | int(get_consensus_base(t, consensus_2bit))
        offsets[0, key + 1] += 1
        for j in range(1, n_win):
            key = ((key << 2) & mask_bits) | int(
                get_consensus_base(j + weight - 1, consensus_2bit)
            )
            offsets[0, key + 1] += 1

    acc = 0
    for b in range(1, n_buckets + 1):
        acc += offsets[0, b]
        offsets[0, b] = acc

    positions_flat = np.empty(acc, dtype=np.int32)
    write_ptr = offsets[0, :-1].copy()

    # Pass 2: scatter positions
    if n_win > 0:
        key = 0
        for t in range(weight):
            key = (key << 2) | int(get_consensus_base(t, consensus_2bit))
        slot = write_ptr[key]
        positions_flat[slot] = 0
        write_ptr[key] = slot + 1
        for j in range(1, n_win):
            key = ((key << 2) & mask_bits) | int(
                get_consensus_base(j + weight - 1, consensus_2bit)
            )
            slot = write_ptr[key]
            positions_flat[slot] = j
            write_ptr[key] = slot + 1

    table_starts = np.zeros(1, dtype=np.int32)
    return offsets, positions_flat, table_starts


@njit(cache=True)
def _build_naive_prob_csr_njit(
    L: int,
    weight: int,
    consensus_2bit: np.ndarray,
    sparse_pos: np.ndarray,
    sparse_probs: np.ndarray,
    care_row: np.ndarray,
    p_thresh: float,
    cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-pass CSR builder for naive contiguous k=11 prob-seeding (p>=0.05, cap=64)."""
    n_buckets = 1 << (2 * weight)
    n_win = L - weight + 1

    offsets = np.zeros((1, n_buckets + 1), dtype=np.int32)
    key_buf = np.empty(cap, dtype=np.int32)

    # Pass 1: count
    for j in range(n_win):
        n_keys = _expand_naive_prob_window_njit(
            j, care_row, consensus_2bit, sparse_pos, sparse_probs, p_thresh, cap, key_buf
        )
        for c in range(n_keys):
            offsets[0, key_buf[c] + 1] += 1

    acc = 0
    for b in range(1, n_buckets + 1):
        acc += offsets[0, b]
        offsets[0, b] = acc

    positions_flat = np.empty(acc, dtype=np.int32)
    write_ptr = offsets[0, :-1].copy()

    # Pass 2: scatter
    for j in range(n_win):
        n_keys = _expand_naive_prob_window_njit(
            j, care_row, consensus_2bit, sparse_pos, sparse_probs, p_thresh, cap, key_buf
        )
        for c in range(n_keys):
            key = key_buf[c]
            slot = write_ptr[key]
            positions_flat[slot] = j
            write_ptr[key] = slot + 1

    table_starts = np.zeros(1, dtype=np.int32)
    return offsets, positions_flat, table_starts


# ---------------------------------------------------------------------------
# CSR Index Container & Reusable Diagonal Deduplication Workspace
# ---------------------------------------------------------------------------
@dataclass
class CSRSeedIndex:
    """Flat @njit-compatible CSR seed index across R mask tables."""

    method: str
    masks: tuple[str, ...]
    care_offsets: np.ndarray  # int32[R, w]
    wild_offsets: np.ndarray  # int32[R, ell - w]
    weight: int
    span: int
    offsets: np.ndarray  # int32[R, 4**w + 1]
    positions_flat: np.ndarray  # int32[total_entries]
    table_starts: np.ndarray  # int32[R]
    positions: list[np.ndarray]  # zero-copy views [int32[N_r] for r in 0..R-1]
    L: int
    f_max: int = DEFAULT_F_MAX

    @property
    def n_masks(self) -> int:
        return int(self.care_offsets.shape[0])

    @property
    def total_entries(self) -> int:
        return int(self.positions_flat.shape[0])

    @property
    def offsets_bytes(self) -> int:
        return int(self.offsets.nbytes)

    @property
    def positions_bytes(self) -> int:
        return int(self.positions_flat.nbytes)

    @property
    def index_bytes(self) -> int:
        return self.offsets_bytes + self.positions_bytes

    @property
    def index_mb(self) -> float:
        return float(self.index_bytes) / 1e6

    @property
    def projected_3gb_gb(self) -> float:
        """Exact SPEC.md formula: (offsets_bytes + positions_bytes * (3e9 / L)) / 1e9."""
        return (self.offsets_bytes + self.positions_bytes * (HUMAN_GENOME_BP / self.L)) / 1e9


class SearchWorkspace:
    """Reusable pre-allocated diagonal deduplication buffers across queries.

    Avoids per-query O(L) array resets via monotonic query_id stamping:
      diag_stamp[d] != query_id is treated as empty.
    """

    def __init__(self, L: int, m_max: int = 1024) -> None:
        self.L = int(L)
        self.m_max = int(m_max)
        size = self.L + self.m_max
        self.rightmost_db = np.zeros(size, dtype=np.int32)
        self.diag_stamp = np.zeros(size, dtype=np.int32)
        self._query_id: int = 0

    def next_query_id(self, m: int) -> int:
        """Return a fresh query_id and ensure buffer covers L + m without resetting."""
        if m > self.m_max:
            self.m_max = max(m, self.m_max * 2)
            size = self.L + self.m_max
            self.rightmost_db = np.zeros(size, dtype=np.int32)
            self.diag_stamp = np.zeros(size, dtype=np.int32)
            self._query_id = 0

        if self._query_id >= 2_000_000_000:
            self.diag_stamp.fill(0)
            self._query_id = 0

        self._query_id += 1
        return self._query_id


@dataclass
class SearchResult:
    """Alignment result for one query."""

    hsps: list[HSP]
    seeds_checked: int
    seeds_extended: int
    runtime_ms: float

    @property
    def top1(self) -> Optional[HSP]:
        return self.hsps[0] if self.hsps else None

    @property
    def max_score(self) -> float:
        return self.hsps[0].score if self.hsps else 0.0


# ---------------------------------------------------------------------------
# Query Seed Lookup, Diagonal Deduplication & Banded Extension (@njit)
# ---------------------------------------------------------------------------
@njit(cache=True)
def search_query_njit(
    query: np.ndarray,
    L: int,
    consensus_2bit: np.ndarray,
    sparse_pos: np.ndarray,
    sparse_probs: np.ndarray,
    care_offsets: np.ndarray,
    span: int,
    offsets: np.ndarray,
    positions_flat: np.ndarray,
    table_starts: np.ndarray,
    f_max: int,
    M: np.ndarray,
    log_odds: np.ndarray,
    pi: np.ndarray,
    score_mode: int,
    band_B: int,
    gap_open: float,
    gap_extend: float,
    xdrop: float,
    query_id: int,
    rightmost_db: np.ndarray,
    diag_stamp: np.ndarray,
    site_stratum: np.ndarray,
    target_stratum: int,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Seed lookup + diagonal dedup + bidirectional banded Gotoh extension for one query.

    Invariants (SPEC.md Section 2):
      - m is strictly query length (query.shape[0]).
      - r_idx is strictly mask index (0 .. n_masks - 1).
      - Reuses pre-allocated rightmost_db and diag_stamp in place via query_id stamping.
      - When target_stratum >= 0, restricts hits and extensions to windows of that stratum.
    """
    m = query.shape[0]
    n_masks = care_offsets.shape[0]
    w = care_offsets.shape[1]

    cap = 64
    h_scores = np.empty(cap, dtype=np.float64)
    h_q_starts = np.empty(cap, dtype=np.int32)
    h_q_ends = np.empty(cap, dtype=np.int32)
    h_db_starts = np.empty(cap, dtype=np.int32)
    h_db_ends = np.empty(cap, dtype=np.int32)
    n_hits = 0
    seeds_checked = 0
    seeds_extended = 0

    if m < span:
        return (
            h_scores[:0],
            h_q_starts[:0],
            h_q_ends[:0],
            h_db_starts[:0],
            h_db_ends[:0],
            0,
            0,
        )

    n_q_starts = m - span + 1
    half_span = span >> 1

    for i in range(n_q_starts):
        for r_idx in range(n_masks):
            key = 0
            for t in range(w):
                key = (key << 2) | int(query[i + care_offsets[r_idx, t]])

            b_start = offsets[r_idx, key]
            b_end = offsets[r_idx, key + 1]
            count = b_end - b_start
            if count == 0 or count > f_max:
                continue

            t_start = table_starts[r_idx]
            for p_idx in range(b_start, b_end):
                j = positions_flat[t_start + p_idx]

                if target_stratum >= 0:
                    j_mid = j + half_span
                    if j_mid >= L or site_stratum[j_mid] != target_stratum:
                        continue

                seeds_checked += 1
                diag = j - i + m
                if diag_stamp[diag] == query_id and j <= rightmost_db[diag]:
                    continue

                if target_stratum >= 0:
                    win_id = (j + half_span) // window_size
                    db_lo = win_id * window_size
                    db_hi = db_lo + window_size
                    if db_hi > L:
                        db_hi = L
                else:
                    db_lo = 0
                    db_hi = L

                seeds_extended += 1
                sc, qs, qe, ds, de = extend_seed_njit(
                    query,
                    i,
                    j,
                    span,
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

                if diag_stamp[diag] == query_id:
                    if de > rightmost_db[diag]:
                        rightmost_db[diag] = de
                else:
                    diag_stamp[diag] = query_id
                    rightmost_db[diag] = de

                if sc > 0.0:
                    if n_hits == cap:
                        new_cap = cap * 2
                        ns = np.empty(new_cap, dtype=np.float64)
                        nqs = np.empty(new_cap, dtype=np.int32)
                        nqe = np.empty(new_cap, dtype=np.int32)
                        nds = np.empty(new_cap, dtype=np.int32)
                        nde = np.empty(new_cap, dtype=np.int32)
                        for k in range(cap):
                            ns[k] = h_scores[k]
                            nqs[k] = h_q_starts[k]
                            nqe[k] = h_q_ends[k]
                            nds[k] = h_db_starts[k]
                            nde[k] = h_db_ends[k]
                        h_scores = ns
                        h_q_starts = nqs
                        h_q_ends = nqe
                        h_db_starts = nds
                        h_db_ends = nde
                        cap = new_cap

                    h_scores[n_hits] = sc
                    h_q_starts[n_hits] = qs
                    h_q_ends[n_hits] = qe
                    h_db_starts[n_hits] = ds
                    h_db_ends[n_hits] = de
                    n_hits += 1

    return (
        h_scores[:n_hits],
        h_q_starts[:n_hits],
        h_q_ends[:n_hits],
        h_db_starts[:n_hits],
        h_db_ends[:n_hits],
        seeds_checked,
        seeds_extended,
    )


# ---------------------------------------------------------------------------
# High-Level Index Builders & Search API
# ---------------------------------------------------------------------------
def _make_positions_views(
    offsets: np.ndarray, positions_flat: np.ndarray, table_starts: np.ndarray
) -> list[np.ndarray]:
    """Create zero-copy per-mask views positions[r_idx] of shape (N_{r_idx},)."""
    views: list[np.ndarray] = []
    n_masks = offsets.shape[0]
    for r_idx in range(n_masks):
        start = int(table_starts[r_idx])
        length = int(offsets[r_idx, -1])
        views.append(positions_flat[start : start + length])
    return views


def build_ease_index(
    genome: ProbGenome,
    masks: Sequence[str] = EASE_MASKS,
    K: int = DEFAULT_K,
    delta: float = DEFAULT_DELTA,
    h_max: float | None = None,
    use_softmask: bool = True,
    routing_mode: int = ROUTING_ENTROPY,
    f_max: int = DEFAULT_F_MAX,
    seed: int = 42,
    method: str = "ease",
) -> CSRSeedIndex:
    """Build an EASE entropy-routed Top-K CSR spaced-seed index."""
    mask_tuple = tuple(masks)
    care, wild, weight, span = parse_masks(mask_tuple)
    h_thr = genome.h_max if h_max is None else float(h_max)

    n_win = max(0, genome.L - span + 1)
    if routing_mode == ROUTING_RANDOM:
        rng = np.random.default_rng(seed)
        rand_u32 = rng.integers(0, 2**32, size=n_win, dtype=np.uint32)
    else:
        rand_u32 = np.empty(0, dtype=np.uint32)

    routes = route_all_windows_njit(
        genome.L,
        span,
        genome.entropy,
        care,
        wild,
        h_thr,
        bool(use_softmask),
        int(routing_mode),
        rand_u32,
    )

    offsets, positions_flat, table_starts = _build_ease_csr_njit(
        genome.L,
        span,
        weight,
        genome.consensus_2bit,
        genome.sparse_pos,
        genome.sparse_probs,
        care,
        routes,
        int(K),
        float(delta),
    )

    return CSRSeedIndex(
        method=method,
        masks=mask_tuple,
        care_offsets=care,
        wild_offsets=wild,
        weight=weight,
        span=span,
        offsets=offsets,
        positions_flat=positions_flat,
        table_starts=table_starts,
        positions=_make_positions_views(offsets, positions_flat, table_starts),
        L=genome.L,
        f_max=int(f_max),
    )


def build_map_blast_index(
    genome: ProbGenome,
    f_max: int = DEFAULT_F_MAX,
) -> CSRSeedIndex:
    """Build the contiguous k=11 MAP-consensus baseline CSR index."""
    care, wild, weight, span = parse_masks(CONTIGUOUS_11_MASK)
    offsets, positions_flat, table_starts = _build_map_blast_csr_njit(
        genome.L, weight, genome.consensus_2bit
    )
    return CSRSeedIndex(
        method="map_blast",
        masks=CONTIGUOUS_11_MASK,
        care_offsets=care,
        wild_offsets=wild,
        weight=weight,
        span=span,
        offsets=offsets,
        positions_flat=positions_flat,
        table_starts=table_starts,
        positions=_make_positions_views(offsets, positions_flat, table_starts),
        L=genome.L,
        f_max=int(f_max),
    )


def build_naive_prob_index(
    genome: ProbGenome,
    p_thresh: float = DEFAULT_NAIVE_PROB_THRESH,
    cap: int = DEFAULT_NAIVE_CAP,
    f_max: int = DEFAULT_F_MAX,
) -> CSRSeedIndex:
    """Build the contiguous k=11 naive prob-seeding baseline (p>=0.05, cap=64)."""
    care, wild, weight, span = parse_masks(CONTIGUOUS_11_MASK)
    offsets, positions_flat, table_starts = _build_naive_prob_csr_njit(
        genome.L,
        weight,
        genome.consensus_2bit,
        genome.sparse_pos,
        genome.sparse_probs,
        care[0],
        float(p_thresh),
        int(cap),
    )
    return CSRSeedIndex(
        method="naive_prob",
        masks=CONTIGUOUS_11_MASK,
        care_offsets=care,
        wild_offsets=wild,
        weight=weight,
        span=span,
        offsets=offsets,
        positions_flat=positions_flat,
        table_starts=table_starts,
        positions=_make_positions_views(offsets, positions_flat, table_starts),
        L=genome.L,
        f_max=int(f_max),
    )


def build_index(
    genome: ProbGenome,
    method: str = "ease",
    f_max: int = DEFAULT_F_MAX,
    seed: int = 42,
) -> CSRSeedIndex:
    """Factory building the CSRSeedIndex for EASE, any baseline, or Exp 3 ablation."""
    if method in ("ease", "full_ease"):
        return build_ease_index(genome, method=method, f_max=f_max)
    if method in ("expscore", "expscore_ablation"):
        return build_ease_index(genome, method=method, f_max=f_max)
    if method == "map_blast":
        return build_map_blast_index(genome, f_max=f_max)
    if method == "naive_prob":
        return build_naive_prob_index(genome, f_max=f_max)
    if method == "r1_single_mask":
        return build_ease_index(
            genome, masks=(EASE_MASKS[0],), method=method, f_max=f_max
        )
    if method == "random_mask_route":
        return build_ease_index(
            genome,
            routing_mode=ROUTING_RANDOM,
            seed=seed,
            method=method,
            f_max=f_max,
        )
    if method == "K1_map_only":
        return build_ease_index(genome, K=1, method=method, f_max=f_max)
    if method == "K2_expand":
        return build_ease_index(genome, K=2, method=method, f_max=f_max)
    if method == "no_softmask":
        return build_ease_index(genome, use_softmask=False, method=method, f_max=f_max)
    raise ValueError(f"Unknown seeding method/variant {method!r}.")


def get_aligner_config(
    method: str = "ease",
    d: float = DEFAULT_D,
    band_B: int = DEFAULT_BAND_B,
    gap_open: float = DEFAULT_GAP_OPEN,
    gap_extend: float = DEFAULT_GAP_EXTEND,
    xdrop: float = DEFAULT_XDROP,
) -> AlignerConfig:
    """Return the AlignerConfig (score_mode + K2P matrices) for a method/variant."""
    if method == "map_blast":
        mode = SCORE_MAP
    elif method in ("expscore", "expscore_ablation"):
        mode = SCORE_EXPSCORE
    else:
        mode = SCORE_MARGLLR
    return AlignerConfig(
        score_mode=mode,
        d=d,
        band_B=band_B,
        gap_open=gap_open,
        gap_extend=gap_extend,
        xdrop=xdrop,
    )


def search_query(
    genome: ProbGenome,
    index: CSRSeedIndex,
    aligner_cfg: AlignerConfig,
    query: np.ndarray,
    workspace: Optional[SearchWorkspace] = None,
    top_k: int = 5,
    site_stratum: Optional[np.ndarray] = None,
    target_stratum: int = -1,
    window_size: int = 1000,
) -> SearchResult:
    """Run seed-and-extend search for one query, returning top-k non-overlapping HSPs."""
    q_arr = np.ascontiguousarray(query, dtype=np.uint8)
    m = int(q_arr.shape[0])
    if workspace is None:
        workspace = SearchWorkspace(genome.L, m_max=max(1024, m))

    qid = workspace.next_query_id(m)
    strat_arr = _EMPTY_STRATUM if site_stratum is None else site_stratum

    t0 = time.perf_counter()
    scores, qs, qe, ds, de, seeds_checked, seeds_extended = search_query_njit(
        q_arr,
        genome.L,
        genome.consensus_2bit,
        genome.sparse_pos,
        genome.sparse_probs,
        index.care_offsets,
        index.span,
        index.offsets,
        index.positions_flat,
        index.table_starts,
        index.f_max,
        aligner_cfg.M,
        aligner_cfg.log_odds,
        aligner_cfg.pi,
        int(aligner_cfg.score_mode),
        int(aligner_cfg.band_B),
        float(aligner_cfg.gap_open),
        float(aligner_cfg.gap_extend),
        float(aligner_cfg.xdrop),
        int(qid),
        workspace.rightmost_db,
        workspace.diag_stamp,
        strat_arr,
        int(target_stratum),
        int(window_size),
    )
    hsps = select_top_non_overlapping_hsps(scores, qs, qe, ds, de, top_k=top_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return SearchResult(
        hsps=hsps,
        seeds_checked=int(seeds_checked),
        seeds_extended=int(seeds_extended),
        runtime_ms=elapsed_ms,
    )
