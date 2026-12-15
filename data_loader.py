"""Input data loading, Two-Tier Sparse Storage, and 3 Gb RAM estimator for EASE-Align.

Implements Section 1 of SPEC.md:
  - Base encoding: A=0, C=1, G=2, T=3
  - Dual loaders:
      * load_professor_format(seq_path, conf_path)
      * load_prob_matrix(P)
  - Site Shannon entropy H_j in [0, 2] bits and sparsity cutoff tau = 0.10 bits
  - Two-Tier Sparse Storage (ProbGenome):
      * Tier 1: 2-bit packed MAP consensus for all L sites (ceil(L/4) bytes)
      * Tier 2: sorted int32 positions + uint8 quantized probs summing to 255 (8*M bytes)
      * Auxiliary float32[L] entropy vector
  - Numba @njit lookup kernel get_col_probs(...)
  - 3 Gb human-genome RAM estimator and data_summary.json builder
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Optional, Union

from numba import njit
import numpy as np

# ---------------------------------------------------------------------------
# Constants & Base Encoding
# ---------------------------------------------------------------------------
BASE_TO_INT: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}
INT_TO_BASE: str = "ACGT"

DEFAULT_TAU: float = 0.10  # bits; keeps c_j >= 0.99 in Tier 1
DEFAULT_H_MAX: float = 1.50  # bits; soft-masking threshold
DEFAULT_EXPECTED_LEN: int = 604_466
HUMAN_GENOME_BP: float = 3e9

# ASCII lookup table for vectorized A/C/G/T encoding (255 = invalid)
_ASCII_LUT = np.full(256, 255, dtype=np.uint8)
_ASCII_LUT[ord("A")] = 0
_ASCII_LUT[ord("C")] = 1
_ASCII_LUT[ord("G")] = 2
_ASCII_LUT[ord("T")] = 3
_ASCII_LUT[ord("a")] = 0
_ASCII_LUT[ord("c")] = 1
_ASCII_LUT[ord("g")] = 2
_ASCII_LUT[ord("t")] = 3

_INT_TO_ASCII = np.frombuffer(b"ACGT", dtype=np.uint8)


def encode_seq(seq: str) -> np.ndarray:
    """Encode a DNA string (A, C, G, T) into uint8 array with A=0, C=1, G=2, T=3."""
    raw = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    encoded = _ASCII_LUT[raw]
    if np.any(encoded == 255):
        bad_idx = int(np.flatnonzero(encoded == 255)[0])
        raise ValueError(
            f"Invalid DNA base {seq[bad_idx]!r} at index {bad_idx}; expected A/C/G/T."
        )
    return encoded.copy()


def decode_seq(arr: np.ndarray) -> str:
    """Decode an integer array (0=A, 1=C, 2=G, 3=T) back into an uppercase DNA string."""
    idx = np.asarray(arr, dtype=np.uint8)
    if idx.size == 0:
        return ""
    if np.any(idx > 3):
        raise ValueError("Encoded sequence values must be in {0, 1, 2, 3}.")
    return _INT_TO_ASCII[idx].tobytes().decode("ascii")


# ---------------------------------------------------------------------------
# 2-Bit Packing & Numba Lookup Kernels
# ---------------------------------------------------------------------------
def pack_consensus_2bit(consensus: np.ndarray) -> np.ndarray:
    """Pack uint8[L] MAP bases (0..3) into uint8[ceil(L/4)].

    Site j is stored in bits 2*(j & 3) .. 2*(j & 3) + 1 of byte j >> 2.
    """
    cons = np.asarray(consensus, dtype=np.uint8)
    if cons.ndim != 1:
        raise ValueError(f"Expected 1-D consensus array, got shape {cons.shape}.")
    L = cons.shape[0]
    n_bytes = (L + 3) // 4
    padded_len = n_bytes * 4
    if padded_len != L:
        padded = np.zeros(padded_len, dtype=np.uint8)
        padded[:L] = cons
    else:
        padded = cons
    reshaped = padded.reshape(n_bytes, 4)
    packed = (
        reshaped[:, 0]
        | (reshaped[:, 1] << np.uint8(2))
        | (reshaped[:, 2] << np.uint8(4))
        | (reshaped[:, 3] << np.uint8(6))
    ).astype(np.uint8)
    return packed


def unpack_consensus_2bit(consensus_2bit: np.ndarray, L: int) -> np.ndarray:
    """Unpack uint8[ceil(L/4)] 2-bit consensus back into uint8[L]."""
    n_bytes = (L + 3) // 4
    if consensus_2bit.shape[0] < n_bytes:
        raise ValueError(
            f"consensus_2bit has {consensus_2bit.shape[0]} bytes, need at least {n_bytes} for L={L}."
        )
    raw = consensus_2bit[:n_bytes]
    out = np.empty(n_bytes * 4, dtype=np.uint8)
    out[0::4] = raw & np.uint8(3)
    out[1::4] = (raw >> np.uint8(2)) & np.uint8(3)
    out[2::4] = (raw >> np.uint8(4)) & np.uint8(3)
    out[3::4] = (raw >> np.uint8(6)) & np.uint8(3)
    return out[:L].copy()


@njit(cache=True)
def get_consensus_base(j: int, consensus_2bit: np.ndarray) -> np.uint8:
    """Unpack the 2-bit Tier-1 MAP base at site j."""
    return np.uint8((consensus_2bit[j >> 2] >> (2 * (j & 3))) & 3)


@njit(cache=True)
def find_sparse_index(j: int, sparse_pos: np.ndarray) -> int:
    """Binary search sorted int32 sparse_pos for j; returns index m or -1."""
    lo = 0
    hi = sparse_pos.shape[0] - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        val = sparse_pos[mid]
        if val == j:
            return mid
        elif val < j:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@njit(cache=True)
def get_col_probs(
    j: int,
    consensus_2bit: np.ndarray,
    sparse_pos: np.ndarray,
    sparse_probs: np.ndarray,
) -> np.ndarray:
    """Return float64[4] base probabilities at site j via Two-Tier lookup.

    Binary-searches sparse_pos: returns sparse_probs[m] / 255.0 if found,
    otherwise the one-hot vector of the Tier-1 MAP base b*_j.
    """
    out = np.zeros(4, dtype=np.float64)
    m = find_sparse_index(j, sparse_pos)
    if m >= 0:
        inv255 = 1.0 / 255.0
        out[0] = sparse_probs[m, 0] * inv255
        out[1] = sparse_probs[m, 1] * inv255
        out[2] = sparse_probs[m, 2] * inv255
        out[3] = sparse_probs[m, 3] * inv255
    else:
        b = (consensus_2bit[j >> 2] >> (2 * (j & 3))) & 3
        out[b] = 1.0
    return out


@njit(cache=True)
def get_col_probs_into(
    j: int,
    consensus_2bit: np.ndarray,
    sparse_pos: np.ndarray,
    sparse_probs: np.ndarray,
    out: np.ndarray,
) -> None:
    """Zero-allocation variant of get_col_probs writing into preallocated out[4]."""
    m = find_sparse_index(j, sparse_pos)
    if m >= 0:
        inv255 = 1.0 / 255.0
        out[0] = sparse_probs[m, 0] * inv255
        out[1] = sparse_probs[m, 1] * inv255
        out[2] = sparse_probs[m, 2] * inv255
        out[3] = sparse_probs[m, 3] * inv255
    else:
        out[0] = 0.0
        out[1] = 0.0
        out[2] = 0.0
        out[3] = 0.0
        b = (consensus_2bit[j >> 2] >> (2 * (j & 3))) & 3
        out[b] = 1.0


@njit(cache=True)
def reconstruct_prob_matrix_njit(
    L: int,
    consensus_2bit: np.ndarray,
    sparse_pos: np.ndarray,
    sparse_probs: np.ndarray,
) -> np.ndarray:
    """Reconstruct dense float64[4, L] probability matrix from Two-Tier storage."""
    P = np.zeros((4, L), dtype=np.float64)
    for j in range(L):
        b = (consensus_2bit[j >> 2] >> (2 * (j & 3))) & 3
        P[b, j] = 1.0
    inv255 = 1.0 / 255.0
    M = sparse_pos.shape[0]
    for m in range(M):
        j = sparse_pos[m]
        P[0, j] = sparse_probs[m, 0] * inv255
        P[1, j] = sparse_probs[m, 1] * inv255
        P[2, j] = sparse_probs[m, 2] * inv255
        P[3, j] = sparse_probs[m, 3] * inv255
    return P


# ---------------------------------------------------------------------------
# Entropy & Quantization Helpers
# ---------------------------------------------------------------------------
def compute_site_entropy(P: np.ndarray) -> np.ndarray:
    """Compute per-site Shannon entropy H_j = -sum_b p_{j,b} log2(p_{j,b}) in [0, 2] bits."""
    P64 = np.asarray(P, dtype=np.float64)
    if P64.ndim != 2 or P64.shape[0] != 4:
        raise ValueError(f"Expected P of shape (4, L), got {P64.shape}.")
    safe_p = np.where(P64 > 0.0, P64, 1.0)
    H = -np.sum(np.where(P64 > 0.0, P64 * np.log2(safe_p), 0.0), axis=0)
    H = np.clip(H, 0.0, 2.0)
    return H.astype(np.float32)


@njit(cache=True)
def _quantize_probs_uint8_njit(probs_m4: np.ndarray) -> np.ndarray:
    """Quantize float64[M, 4] probability rows to uint8[M, 4] summing to exactly 255.

    Primary rule (SPEC.md Section 1): q_b = round(255 * p_b), adjusting argmax by
    255 - sum(q) so each row sums to 255. Whenever that adjustment would exceed
    the 1/255 error bound (SPEC.md Section 6 unit test), falls back to largest-
    remainder apportionment, which strictly guarantees max_b |q_b/255 - p_b| < 1/255
    and preserves MAP argmax.
    """
    M = probs_m4.shape[0]
    out = np.empty((M, 4), dtype=np.uint8)
    inv255 = 1.0 / 255.0

    for m in range(M):
        # Primary: round(255 * p) + argmax adjustment
        q = np.empty(4, dtype=np.int32)
        argmax_b = 0
        max_p = probs_m4[m, 0]
        s = 0
        for b in range(4):
            pb = probs_m4[m, b]
            if pb > max_p:
                max_p = pb
                argmax_b = b
            qb = int(np.rint(255.0 * pb))
            if qb < 0:
                qb = 0
            elif qb > 255:
                qb = 255
            q[b] = qb
            s += qb

        adj = q[argmax_b] + (255 - s)
        use_primary = False
        if 0 <= adj <= 255:
            q[argmax_b] = adj
            max_err = 0.0
            for b in range(4):
                err = abs(q[b] * inv255 - probs_m4[m, b])
                if err > max_err:
                    max_err = err
            if max_err <= inv255 + 1e-15:
                use_primary = True

        if not use_primary:
            # Fallback: largest-remainder (Hamilton) apportionment
            rem = np.empty(4, dtype=np.float64)
            s = 0
            for b in range(4):
                qb = int(np.floor(255.0 * probs_m4[m, b]))
                if qb < 0:
                    qb = 0
                elif qb > 255:
                    qb = 255
                q[b] = qb
                rem[b] = 255.0 * probs_m4[m, b] - qb
                s += qb

            diff = 255 - s
            while diff > 0:
                best_b = -1
                best_rem = -1.0
                best_p = -1.0
                for b in range(4):
                    if q[b] < 255:
                        if (rem[b] > best_rem + 1e-15) or (
                            abs(rem[b] - best_rem) <= 1e-15 and probs_m4[m, b] > best_p
                        ):
                            best_rem = rem[b]
                            best_p = probs_m4[m, b]
                            best_b = b
                q[best_b] += 1
                rem[best_b] = -2.0
                diff -= 1

            while diff < 0:
                worst_b = -1
                worst_rem = 2.0
                for b in range(4):
                    if q[b] > 0 and rem[b] < worst_rem:
                        worst_rem = rem[b]
                        worst_b = b
                q[worst_b] -= 1
                rem[worst_b] = 2.0
                diff += 1

        out[m, 0] = np.uint8(q[0])
        out[m, 1] = np.uint8(q[1])
        out[m, 2] = np.uint8(q[2])
        out[m, 3] = np.uint8(q[3])
    return out


def quantize_probs_uint8(probs_m4: np.ndarray) -> np.ndarray:
    """Quantize (M, 4) normalized probability rows to uint8[M, 4] summing to 255."""
    arr = np.ascontiguousarray(probs_m4, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected shape (M, 4), got {arr.shape}.")
    if arr.shape[0] == 0:
        return np.empty((0, 4), dtype=np.uint8)
    return _quantize_probs_uint8_njit(arr)


# ---------------------------------------------------------------------------
# Two-Tier Sparse Probabilistic Genome Container
# ---------------------------------------------------------------------------
@dataclass
class ProbGenome:
    """Two-Tier Sparse Storage for a probabilistic ancestral genome.

    Attributes:
        L: Genome length in base pairs.
        consensus_2bit: Tier-1 packed MAP consensus, uint8[ceil(L/4)].
        sparse_pos: Tier-2 sorted 0-based indices with H_j > tau, int32[M].
        sparse_probs: Tier-2 quantized probabilities summing to 255/row, uint8[M, 4].
        entropy: Auxiliary per-site Shannon entropy in bits, float32[L].
        tau: Entropy threshold separating Tier 1 and Tier 2 (default 0.10 bits).
        h_max: Soft-masking entropy threshold (default 1.50 bits).
    """

    L: int
    consensus_2bit: np.ndarray
    sparse_pos: np.ndarray
    sparse_probs: np.ndarray
    entropy: np.ndarray
    tau: float = DEFAULT_TAU
    h_max: float = DEFAULT_H_MAX
    _input_conf_stats: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def M(self) -> int:
        """Number of Tier-2 uncertain sites (H_j > tau)."""
        return int(self.sparse_pos.shape[0])

    @property
    def tier1_bytes(self) -> int:
        """Tier-1 storage footprint in bytes: ceil(L/4)."""
        return int(self.consensus_2bit.nbytes)

    @property
    def tier2_bytes(self) -> int:
        """Tier-2 storage footprint in bytes: 4*M (int32 pos) + 4*M (uint8 probs) = 8*M."""
        return int(self.sparse_pos.nbytes + self.sparse_probs.nbytes)

    @property
    def core_bytes(self) -> int:
        """Core Two-Tier storage footprint in bytes: ceil(L/4) + 8*M."""
        return self.tier1_bytes + self.tier2_bytes

    @property
    def dense_float32_bytes(self) -> int:
        """Equivalent dense float32[4, L] storage footprint in bytes: 16*L."""
        return 16 * self.L

    @property
    def compression_ratio(self) -> float:
        """Ratio of dense float32 storage to Two-Tier core storage."""
        return float(self.dense_float32_bytes) / float(self.core_bytes)

    @property
    def L_eff(self) -> float:
        """Information-weighted effective length: sum_j (1 - H_j / 2)."""
        return float(np.sum(1.0 - self.entropy.astype(np.float64) / 2.0))

    @property
    def softmasked_mask(self) -> np.ndarray:
        """Boolean mask of soft-masked sites (H_j > h_max)."""
        return self.entropy > self.h_max

    def get_probs(self, j: int) -> np.ndarray:
        """Return float64[4] base distribution at site j via Two-Tier lookup."""
        if j < 0 or j >= self.L:
            raise IndexError(f"Site index {j} out of bounds for L={self.L}.")
        return get_col_probs(j, self.consensus_2bit, self.sparse_pos, self.sparse_probs)

    def get_consensus_array(self) -> np.ndarray:
        """Return unpacked uint8[L] MAP consensus base array."""
        return unpack_consensus_2bit(self.consensus_2bit, self.L)

    def to_dense_probs(self, dtype: np.dtype = np.float64) -> np.ndarray:
        """Reconstruct dense [4, L] probability matrix from Two-Tier storage."""
        P = reconstruct_prob_matrix_njit(
            self.L, self.consensus_2bit, self.sparse_pos, self.sparse_probs
        )
        return P.astype(dtype, copy=False)

    def estimate_3gb_ram(self, genome_len: float = HUMAN_GENOME_BP) -> dict[str, float]:
        """Project Two-Tier and dense RAM footprints to a 3 Gb human genome."""
        return estimate_3gb_ram(self, genome_len=genome_len)


# ---------------------------------------------------------------------------
# Dual Loaders
# ---------------------------------------------------------------------------
def _compute_conf_stats(map_conf: np.ndarray) -> dict[str, Any]:
    """Compute exact summary statistics and 20-bin histogram for MAP confidences."""
    c = np.asarray(map_conf, dtype=np.float64)
    bin_edges = np.linspace(0.0, 1.0, 21)
    counts, edges = np.histogram(c, bins=bin_edges)
    return {
        "mean_conf": float(np.mean(c)),
        "median_conf": float(np.median(c)),
        "conf_histogram": {
            "bin_edges": [round(float(x), 6) for x in edges],
            "counts": [int(x) for x in counts],
        },
    }


def load_prob_matrix(
    P: np.ndarray,
    tau: float = DEFAULT_TAU,
    h_max: float = DEFAULT_H_MAX,
) -> ProbGenome:
    """Construct a Two-Tier ProbGenome from any general [4, L] probability matrix.

    Columns are normalized to sum to 1 before computing entropy, Tier-1 MAP
    consensus, and Tier-2 uint8 quantized distributions.
    """
    P64 = np.asarray(P, dtype=np.float64)
    if P64.ndim != 2 or P64.shape[0] != 4 or P64.shape[1] == 0:
        raise ValueError(f"Expected probability matrix of shape (4, L) with L>0, got {P64.shape}.")
    if not np.all(np.isfinite(P64)):
        raise ValueError("Probability matrix contains NaN or infinite values.")
    if np.any(P64 < 0.0):
        raise ValueError("Probability matrix contains negative entries.")

    col_sums = P64.sum(axis=0)
    if np.any(col_sums <= 0.0):
        bad = int(np.flatnonzero(col_sums <= 0.0)[0])
        raise ValueError(f"Column {bad} has zero sum; cannot normalize.")

    P_norm = P64 / col_sums[np.newaxis, :]
    L = int(P_norm.shape[1])

    entropy = compute_site_entropy(P_norm)
    consensus = np.argmax(P_norm, axis=0).astype(np.uint8)
    consensus_2bit = pack_consensus_2bit(consensus)

    sparse_pos = np.flatnonzero(entropy > tau).astype(np.int32)
    if sparse_pos.shape[0] > 0:
        probs_t2 = np.ascontiguousarray(P_norm[:, sparse_pos].T, dtype=np.float64)
        sparse_probs = quantize_probs_uint8(probs_t2)
    else:
        sparse_probs = np.empty((0, 4), dtype=np.uint8)

    conf_stats = _compute_conf_stats(P_norm.max(axis=0))

    return ProbGenome(
        L=L,
        consensus_2bit=consensus_2bit,
        sparse_pos=sparse_pos,
        sparse_probs=sparse_probs,
        entropy=entropy,
        tau=float(tau),
        h_max=float(h_max),
        _input_conf_stats=conf_stats,
    )


def load_professor_format(
    seq_path: Union[str, Path],
    conf_path: Union[str, Path],
    tau: float = DEFAULT_TAU,
    h_max: float = DEFAULT_H_MAX,
    expected_len: Optional[int] = DEFAULT_EXPECTED_LEN,
) -> ProbGenome:
    """Load the course dataset format (consensus sequence + confidence values).

    Constructs p_{j, b*_j} = c_j and p_{j, b != b*_j} = (1 - c_j) / 3, then
    builds the Two-Tier ProbGenome via load_prob_matrix.
    """
    seq_text = Path(seq_path).read_text(encoding="utf-8").strip()
    conf_text = Path(conf_path).read_text(encoding="utf-8")
    conf = np.fromstring(conf_text, sep=" ", dtype=np.float32)

    if expected_len is not None:
        assert len(seq_text) == len(conf) == expected_len, (
            f"Expected len(seq)==len(conf)=={expected_len}, "
            f"got len(seq)={len(seq_text)}, len(conf)={len(conf)}."
        )
    else:
        assert len(seq_text) == len(conf), (
            f"Length mismatch: len(seq)={len(seq_text)} != len(conf)={len(conf)}."
        )

    if np.any(np.isnan(conf)) or np.any(conf < 0.0) or np.any(conf > 1.0):
        raise ValueError("Confidence values must be finite and in [0, 1].")

    bases = encode_seq(seq_text)
    L = bases.shape[0]

    # Build [4, L] probability matrix in float64 from the float32 confidences
    c64 = conf.astype(np.float64)
    other = (1.0 - c64) / 3.0
    P = np.broadcast_to(other[np.newaxis, :], (4, L)).copy()
    P[bases, np.arange(L)] = c64

    genome = load_prob_matrix(P, tau=tau, h_max=h_max)
    # Preserve exact raw confidence stats (even if any site had c_j < 0.25)
    genome._input_conf_stats = _compute_conf_stats(c64)
    return genome


# ---------------------------------------------------------------------------
# 3 Gb Human Genome RAM Estimator & Data Summary
# ---------------------------------------------------------------------------
def estimate_3gb_ram(
    genome: ProbGenome,
    genome_len: float = HUMAN_GENOME_BP,
) -> dict[str, float]:
    """Estimate RAM footprint when scaling a ProbGenome's sparsity profile to 3 Gb.

    Follows SPEC.md:
      projected_3gb_gb = (tier1_bytes + tier2_bytes) * (3e9 / L) / 1e9
    and additionally reports dense float32 baseline, per-tier breakdown,
    auxiliary entropy array projection, and compression ratio.
    """
    scale = float(genome_len) / float(genome.L)
    tier1_bytes = genome.tier1_bytes
    tier2_bytes = genome.tier2_bytes
    core_bytes = genome.core_bytes
    aux_entropy_bytes = int(genome.entropy.nbytes)
    dense_bytes = genome.dense_float32_bytes

    projected_3gb_gb = core_bytes * scale / 1e9
    projected_3gb_tier1_gb = tier1_bytes * scale / 1e9
    projected_3gb_tier2_gb = tier2_bytes * scale / 1e9
    projected_3gb_with_entropy_gb = (core_bytes + aux_entropy_bytes) * scale / 1e9
    projected_3gb_dense_gb = dense_bytes * scale / 1e9

    return {
        "L": int(genome.L),
        "M": int(genome.M),
        "pct_uncertain_tau": 100.0 * genome.M / genome.L,
        "tier1_bytes": tier1_bytes,
        "tier2_bytes": tier2_bytes,
        "core_bytes": core_bytes,
        "aux_entropy_bytes": aux_entropy_bytes,
        "dense_float32_bytes": dense_bytes,
        "compression_ratio": float(dense_bytes) / float(core_bytes),
        "projected_3gb_gb": float(projected_3gb_gb),
        "projected_3gb_tier1_gb": float(projected_3gb_tier1_gb),
        "projected_3gb_tier2_gb": float(projected_3gb_tier2_gb),
        "projected_3gb_with_entropy_gb": float(projected_3gb_with_entropy_gb),
        "projected_3gb_dense_float32_gb": float(projected_3gb_dense_gb),
        "projected_3gb_savings_gb": float(projected_3gb_dense_gb - projected_3gb_gb),
    }


@njit(cache=True)
def _compute_naive_fanout_njit(
    L: int,
    sparse_pos: np.ndarray,
    sparse_probs: np.ndarray,
    k: int,
    prob_threshold: float,
) -> tuple[float, int]:
    """Compute exact uncapped k-mer branching fan-out over all L-k+1 windows.

    Per SPEC.md Section 5:
      fanout(j) = prod_{u=0}^{k-1} |{b : p_{j+u, b} >= prob_threshold}|
    """
    deg = np.ones(L, dtype=np.int64)
    M = sparse_pos.shape[0]
    inv255 = 1.0 / 255.0
    for m in range(M):
        cnt = 0
        for b in range(4):
            if sparse_probs[m, b] * inv255 >= prob_threshold:
                cnt += 1
        if cnt < 1:
            cnt = 1
        deg[sparse_pos[m]] = cnt

    n_windows = L - k + 1
    if n_windows <= 0:
        return 0.0, 0

    total = 0.0
    max_f = 0
    for j in range(n_windows):
        prod = 1
        for u in range(k):
            prod *= deg[j + u]
        total += prod
        if prod > max_f:
            max_f = prod
    return total / n_windows, max_f


def compute_naive_uncapped_fanout(
    genome: ProbGenome,
    k: int = 11,
    prob_threshold: float = 0.05,
) -> tuple[float, int]:
    """Return (mean_fanout, max_fanout) of uncapped contiguous k-mer expansion."""
    mean_f, max_f = _compute_naive_fanout_njit(
        genome.L, genome.sparse_pos, genome.sparse_probs, int(k), float(prob_threshold)
    )
    return float(mean_f), int(max_f)


def build_data_summary(
    genome: ProbGenome,
    out_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Build the exact ./results/data_summary.json dictionary specified in SPEC.md."""
    consensus = genome.get_consensus_array()
    gc_content = float(np.mean((consensus == 1) | (consensus == 2)))

    if genome._input_conf_stats:
        conf_stats = genome._input_conf_stats
    else:
        # Fallback if ProbGenome was constructed manually without loader stats
        P_dense = genome.to_dense_probs(dtype=np.float64)
        conf_stats = _compute_conf_stats(P_dense.max(axis=0))

    ram = estimate_3gb_ram(genome, genome_len=HUMAN_GENOME_BP)
    mean_fanout, max_fanout = compute_naive_uncapped_fanout(
        genome, k=11, prob_threshold=0.05
    )

    summary: dict[str, Any] = {
        "L": int(genome.L),
        "gc_content": gc_content,
        "mean_conf": conf_stats["mean_conf"],
        "median_conf": conf_stats["median_conf"],
        "mean_entropy": float(np.mean(genome.entropy.astype(np.float64))),
        "L_eff": genome.L_eff,
        "pct_uncertain_tau": 100.0 * float(genome.M) / float(genome.L),
        "pct_softmasked": 100.0 * float(np.mean(genome.entropy > genome.h_max)),
        "conf_histogram": conf_stats["conf_histogram"],
        "tier1_bytes": ram["tier1_bytes"],
        "tier2_bytes": ram["tier2_bytes"],
        "dense_float32_bytes": ram["dense_float32_bytes"],
        "compression_ratio": ram["compression_ratio"],
        "projected_3gb_gb": ram["projected_3gb_gb"],
        "naive_uncapped_mean_fanout": mean_fanout,
        "naive_uncapped_max_fanout": max_fanout,
    }

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary
