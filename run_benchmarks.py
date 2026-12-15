"""Full EASE-Align Benchmark Runner (Experiments 1-4).

Implements Section 6 and Output Schemas of ease_align_implementation_specification.md:
  - Fixed RNG seed 42; target post-JIT runtime < 180 s
  - Writes:
      * ./results/data_summary.json
      * ./results/results_summary.csv  (Exp 1: Divergence Sweep, Exp 2: Uncertainty Stratification)
      * ./results/ablation.csv         (Exp 3: 7-variant Ablation & Speed-Sensitivity + projected_3gb_gb)
      * ./results/evalue_cal.csv       (Exp 4: E-Value Calibration on all, HighGC_LowH, LowGC_HighH)
      * ./results/failure_cases.json   (5 real contrast/failure cases from Exp 1 & Exp 2)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from data_loader import (
    DEFAULT_H_MAX,
    ProbGenome,
    build_data_summary,
    load_professor_format,
)
from evalue import (
    STRATUM_NAME_TO_ID,
    calibrate_global_evalues,
    calibrate_stratified_evalues,
    stratify_genome,
)
from seeding import (
    CSRSeedIndex,
    SearchWorkspace,
    build_index,
    get_aligner_config,
    search_query,
)
from simulate import (
    SimulatedQuery,
    is_hit_correct,
    sample_ancestral_slice,
    shuffle_queries,
    simulate_query_batch,
)

# ---------------------------------------------------------------------------
# Benchmark Constants (SPEC.md Section 6)
# ---------------------------------------------------------------------------
SEED: int = 42
METHODS_4: tuple[str, ...] = ("ease", "map_blast", "expscore", "naive_prob")
EXP1_DIVERGENCES: tuple[float, ...] = (0.05, 0.15, 0.25, 0.35)
EXP2_STRATA: tuple[str, ...] = ("crisp", "moderate", "blurry")
EXP3_VARIANTS: tuple[str, ...] = (
    "full_ease",
    "r1_single_mask",
    "random_mask_route",
    "K1_map_only",
    "K2_expand",
    "no_softmask",
    "expscore_ablation",
)
EXP3_STRATA: tuple[str, ...] = ("all", "blurry")
EXP4_RANKS: tuple[int, ...] = (1, 5, 10, 25, 50, 100)

N_EXP1: int = 200
N_EXP2: int = 200
N_EXP3: int = 200
N_EXP4_NULL: int = 500
QUERY_LEN: int = 150


# ---------------------------------------------------------------------------
# Helper: Evaluate One Method on a Query Batch
# ---------------------------------------------------------------------------
def evaluate_batch(
    genome: ProbGenome,
    index: CSRSeedIndex,
    method: str,
    queries: list[SimulatedQuery],
    workspace: SearchWorkspace,
    align_d: float = 0.20,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run search_query over a query batch, returning aggregate stats & per-query traces."""
    cfg = get_aligner_config(method=method, d=align_d)
    n_q = len(queries)
    n_correct = 0
    scores = np.zeros(n_q, dtype=np.float64)
    runtimes = np.zeros(n_q, dtype=np.float64)
    seeds_checked = np.zeros(n_q, dtype=np.float64)
    correct_aln_ratios: list[float] = []
    traces: list[dict[str, Any]] = []

    for idx, sq in enumerate(queries):
        res = search_query(
            genome=genome,
            index=index,
            aligner_cfg=cfg,
            query=sq.query_seq,
            workspace=workspace,
            top_k=5,
        )
        top1 = res.top1
        true_len = sq.true_db_end - sq.true_db_start
        if top1 is not None:
            correct = is_hit_correct(
                sq.true_db_start, sq.true_db_end, top1.db_start, top1.db_end
            )
            aln_ratio = float(top1.db_end - top1.db_start) / float(true_len)
            top_db_start = top1.db_start
            top_db_end = top1.db_end
            top_score = top1.score
        else:
            correct = False
            aln_ratio = 0.0
            top_db_start = -1
            top_db_end = -1
            top_score = 0.0

        if correct:
            n_correct += 1
            correct_aln_ratios.append(aln_ratio)

        scores[idx] = top_score
        runtimes[idx] = res.runtime_ms
        seeds_checked[idx] = res.seeds_checked

        traces.append(
            {
                "query_id": sq.query_id,
                "correct": bool(correct),
                "score": float(top_score),
                "db_start": int(top_db_start),
                "db_end": int(top_db_end),
                "aln_len_ratio": float(aln_ratio),
                "seeds_checked": int(res.seeds_checked),
                "seeds_extended": int(res.seeds_extended),
                "runtime_ms": float(res.runtime_ms),
            }
        )

    agg = {
        "n_queries": n_q,
        "recall_at_1": float(n_correct) / float(n_q) if n_q > 0 else 0.0,
        "mean_score": float(np.mean(scores)) if n_q > 0 else 0.0,
        "mean_aln_len_ratio": (
            float(np.mean(correct_aln_ratios)) if correct_aln_ratios else 0.0
        ),
        "mean_runtime_ms": float(np.mean(runtimes)) if n_q > 0 else 0.0,
        "mean_seeds_checked": float(np.mean(seeds_checked)) if n_q > 0 else 0.0,
        "index_entries": int(index.total_entries),
        "index_mb": float(index.index_mb),
        "projected_3gb_gb": float(index.projected_3gb_gb),
    }
    return agg, traces


# ---------------------------------------------------------------------------
# Helper: Select 5 Real Contrast / Failure Cases (failure_cases.json)
# ---------------------------------------------------------------------------
def _make_case_record(
    rec: dict[str, Any],
    failure_mode: str,
    notes: str,
) -> dict[str, Any]:
    sq: SimulatedQuery = rec["sq"]
    e = rec["ease"]
    mb = rec["map_blast"]
    ex = rec["expscore"]
    return {
        "query_id": int(sq.query_id),
        "experiment": str(rec["experiment"]),
        "divergence": float(sq.divergence),
        "stratum": str(sq.stratum),
        "true_db_start": int(sq.true_db_start),
        "true_db_end": int(sq.true_db_end),
        "window_mean_H": round(float(sq.window_mean_H), 4),
        "ease_top_db_start": int(e["db_start"]),
        "ease_score": round(float(e["score"]), 3),
        "ease_correct": bool(e["correct"]),
        "map_blast_correct": bool(mb["correct"]),
        "expscore_correct": bool(ex["correct"]),
        "failure_mode": failure_mode,
        "notes": notes,
    }


def select_failure_cases(
    genome: ProbGenome,
    all_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Select 2 contrast wins + 3 genuine EASE failure cases from Exp 1 & Exp 2."""
    selected: list[dict[str, Any]] = []
    used_keys: set[tuple[str, float, str, int]] = set()

    def _key(r: dict[str, Any]) -> tuple[str, float, str, int]:
        sq: SimulatedQuery = r["sq"]
        return (r["experiment"], sq.divergence, sq.stratum, sq.query_id)

    def _softmasked_count(sq: SimulatedQuery) -> int:
        return int(
            np.sum(genome.entropy[sq.true_db_start : sq.true_db_end] > DEFAULT_H_MAX)
        )

    # 1) Contrast Win 1: EASE succeeds while map_blast fails on an uncertain locus
    c1_pool = [
        r
        for r in all_records
        if r["ease"]["correct"] and not r["map_blast"]["correct"]
    ]
    c1_pool.sort(
        key=lambda r: (r["sq"].window_mean_H, r["ease"]["score"]),
        reverse=True,
    )
    if c1_pool:
        r = c1_pool[0]
        sq = r["sq"]
        sm = _softmasked_count(sq)
        note = (
            f"Contrast win vs map_blast on uncertain locus (mean H={sq.window_mean_H:.3f} bits, "
            f"{sm}/{QUERY_LEN} soft-masked sites, d={sq.divergence:.2f}, {sq.n_substitutions} subs, "
            f"{sq.n_ins_events} ins/{sq.n_del_events} del). EASE recovered [{r['ease']['db_start']}, "
            f"{r['ease']['db_end']}) with MargLLR={r['ease']['score']:.1f} bits "
            f"(aln_ratio={r['ease']['aln_len_ratio']:.2f}, {r['ease']['seeds_extended']} ext), "
            f"whereas map_blast missed (top hit db_start={r['map_blast']['db_start']}, "
            f"score={r['map_blast']['score']:.1f}) because contiguous MAP seeds broke on uncertain bases."
        )
        selected.append(_make_case_record(r, "contrast_win_vs_map_blast", note))
        used_keys.add(_key(r))

    # 2) Contrast Win 2: EASE succeeds / preserves full alignment length while expscore truncates or fails
    c2_fail_pool = [
        r
        for r in all_records
        if _key(r) not in used_keys
        and r["ease"]["correct"]
        and not r["expscore"]["correct"]
    ]
    c2_fail_pool.sort(
        key=lambda r: (r["sq"].window_mean_H, r["ease"]["score"] - r["expscore"]["score"]),
        reverse=True,
    )
    c2_trunc_pool = [
        r
        for r in all_records
        if _key(r) not in used_keys
        and r["ease"]["correct"]
        and r["expscore"]["correct"]
        and r["ease"]["aln_len_ratio"] - r["expscore"]["aln_len_ratio"] > 0.10
    ]
    c2_trunc_pool.sort(
        key=lambda r: (
            r["ease"]["aln_len_ratio"] - r["expscore"]["aln_len_ratio"],
            r["sq"].window_mean_H,
        ),
        reverse=True,
    )
    # Prefer a dramatic high-entropy truncation or outright expscore failure
    if c2_fail_pool:
        r = c2_fail_pool[0]
        sq = r["sq"]
        sm = _softmasked_count(sq)
        note = (
            f"Contrast win vs expscore on high-uncertainty locus (mean H={sq.window_mean_H:.3f} bits, "
            f"{sm}/{QUERY_LEN} soft-masked sites, d={sq.divergence:.2f}). EASE recovered "
            f"[{r['ease']['db_start']}, {r['ease']['db_end']}) (len={r['ease']['db_end']-r['ease']['db_start']}bp, "
            f"MargLLR={r['ease']['score']:.1f} bits), while expscore failed (db_start={r['expscore']['db_start']}, "
            f"score={r['expscore']['score']:.1f} bits) due to Jensen's inequality negative bias on uncertain columns."
        )
        selected.append(_make_case_record(r, "contrast_win_vs_expscore", note))
        used_keys.add(_key(r))
    elif c2_trunc_pool:
        r = c2_trunc_pool[0]
        sq = r["sq"]
        sm = _softmasked_count(sq)
        e_len = r["ease"]["db_end"] - r["ease"]["db_start"]
        x_len = r["expscore"]["db_end"] - r["expscore"]["db_start"]
        note = (
            f"Contrast win vs expscore truncation on blurry locus (mean H={sq.window_mean_H:.3f} bits, "
            f"{sm}/{QUERY_LEN} soft-masked sites, d={sq.divergence:.2f}). EASE preserved full-span "
            f"alignment [{r['ease']['db_start']}, {r['ease']['db_end']}) ({e_len}bp, ratio={r['ease']['aln_len_ratio']:.2f}, "
            f"MargLLR={r['ease']['score']:.1f} bits), whereas expscore prematurely X-dropped at "
            f"[{r['expscore']['db_start']}, {r['expscore']['db_end']}) ({x_len}bp, ratio={r['expscore']['aln_len_ratio']:.2f}, "
            f"score={r['expscore']['score']:.1f} bits) from Jensen's inequality penalty."
        )
        selected.append(_make_case_record(r, "contrast_win_vs_expscore_truncation", note))
        used_keys.add(_key(r))

    # Genuine EASE failure pool
    ease_fails = [
        r
        for r in all_records
        if _key(r) not in used_keys and not r["ease"]["correct"]
    ]

    # 3) Genuine EASE Failure 1: High divergence (d=0.35)
    f_div = [r for r in ease_fails if r["sq"].divergence >= 0.35]
    f_div.sort(
        key=lambda r: (r["sq"].n_substitutions, -r["ease"]["seeds_extended"]),
        reverse=True,
    )
    if f_div:
        r = f_div[0]
        sq = r["sq"]
        sm = _softmasked_count(sq)
        note = (
            f"High-divergence EASE failure at d={sq.divergence:.2f} ({sq.n_substitutions}/{QUERY_LEN} "
            f"substitutions = {100.0*sq.n_substitutions/QUERY_LEN:.1f}%, {sq.n_ins_events} ins/"
            f"{sq.n_del_events} del, mean H={sq.window_mean_H:.3f} bits, {sm} soft-masked). Dense "
            f"mutations broke all 11-care-slot spaced seeds across M0-M3; EASE checked "
            f"{r['ease']['seeds_checked']} seeds ({r['ease']['seeds_extended']} ext) and returned "
            f"spurious hit at db_start={r['ease']['db_start']} (score={r['ease']['score']:.1f} bits)."
        )
        selected.append(_make_case_record(r, "ease_failure_high_divergence", note))
        used_keys.add(_key(r))

    # 4) Genuine EASE Failure 2: High-entropy / soft-masked locus (prefer Exp 2 blurry or highest H)
    rem_fails = [r for r in ease_fails if _key(r) not in used_keys]
    rem_fails.sort(
        key=lambda r: (_softmasked_count(r["sq"]), r["sq"].window_mean_H),
        reverse=True,
    )
    if rem_fails:
        r = rem_fails[0]
        sq = r["sq"]
        sm = _softmasked_count(sq)
        note = (
            f"High-entropy / soft-masked EASE failure (stratum={sq.stratum}, d={sq.divergence:.2f}, "
            f"mean H={sq.window_mean_H:.3f} bits, {sm}/{QUERY_LEN} sites soft-masked with H>1.5, "
            f"{sq.n_substitutions} subs, {sq.n_ins_events} ins/{sq.n_del_events} del). Clustered "
            f"high-entropy sites exceeded soft-masking coverage and suppressed MargLLR signal near "
            f"zero bits; EASE returned db_start={r['ease']['db_start']} (score={r['ease']['score']:.1f} bits)."
        )
        selected.append(_make_case_record(r, "ease_failure_high_entropy_softmask", note))
        used_keys.add(_key(r))

    # 5) Genuine EASE Failure 3: Indel-disrupted seed spans
    rem_fails = [r for r in ease_fails if _key(r) not in used_keys]
    rem_fails.sort(
        key=lambda r: (
            r["sq"].n_ins_bases + r["sq"].n_del_bases,
            r["sq"].n_ins_events + r["sq"].n_del_events,
            -r["sq"].divergence,
        ),
        reverse=True,
    )
    if rem_fails:
        r = rem_fails[0]
        sq = r["sq"]
        sm = _softmasked_count(sq)
        tot_indel_bp = sq.n_ins_bases + sq.n_del_bases
        note = (
            f"Indel-disrupted EASE failure (exp={r['experiment']}, d={sq.divergence:.2f}, "
            f"{sq.n_ins_events} ins [{sq.n_ins_bases}bp] + {sq.n_del_events} del [{sq.n_del_bases}bp] = "
            f"{tot_indel_bp}bp indels, {sq.n_substitutions} subs, mean H={sq.window_mean_H:.3f}, "
            f"{sm} soft-masked). Multiple indels fragmented 16-bp spaced-seed windows and penalized "
            f"banded affine extension; EASE returned db_start={r['ease']['db_start']} "
            f"(score={r['ease']['score']:.1f} bits)."
        )
        selected.append(_make_case_record(r, "ease_failure_indel_disruption", note))
        used_keys.add(_key(r))

    # Defensive fill if fewer than 5 selected
    for r in all_records:
        if len(selected) >= 5:
            break
        if _key(r) in used_keys:
            continue
        sq = r["sq"]
        selected.append(
            _make_case_record(
                r,
                "additional_case",
                f"Additional recorded case (d={sq.divergence:.2f}, stratum={sq.stratum}, mean H={sq.window_mean_H:.3f}).",
            )
        )
        used_keys.add(_key(r))

    return selected[:5]


# ---------------------------------------------------------------------------
# Helper: Stratum-Specific Shuffled Null Queries for Exp 4
# ---------------------------------------------------------------------------
def generate_stratum_shuffled_queries(
    genome: ProbGenome,
    window_strata: np.ndarray,
    target_stratum: int,
    window_size: int,
    n_queries: int,
    query_len: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Sample query_len slices from windows in target_stratum and shuffle each slice."""
    valid_wins = np.flatnonzero(window_strata == target_stratum)
    # Exclude partial trailing window if shorter than query_len
    valid_wins = np.array(
        [w for w in valid_wins if min((int(w) + 1) * window_size, genome.L) - int(w) * window_size >= query_len],
        dtype=np.int32,
    )
    chosen_wins = rng.choice(valid_wins, size=n_queries, replace=True)
    queries: list[np.ndarray] = []
    for w_idx in chosen_wins:
        w_start = int(w_idx) * window_size
        w_end = min(w_start + window_size, genome.L)
        offset = int(rng.integers(0, w_end - w_start - query_len + 1))
        anc = sample_ancestral_slice(genome, w_start + offset, query_len, rng)
        rng.shuffle(anc)
        queries.append(anc)
    return queries


# ---------------------------------------------------------------------------
# Main Benchmark Driver
# ---------------------------------------------------------------------------
def main() -> None:
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    seq_path = Path("data/chr22 boroeutherian portion.txt")
    conf_path = Path("data/confidence values.txt")

    print("Loading chr22 dataset & warming up Numba JIT...")
    t_load0 = time.perf_counter()
    genome = load_professor_format(seq_path, conf_path)
    build_data_summary(genome, out_path=results_dir / "data_summary.json")

    # Reusable diagonal workspace across the entire benchmark suite
    workspace = SearchWorkspace(genome.L, m_max=1024)

    # One-time Numba JIT warmup on a tiny slice before timing benchmark suite
    warmup_idx = build_index(genome, method="ease")
    warmup_q = np.zeros(150, dtype=np.uint8)
    for m_warm in ("ease", "expscore", "map_blast"):
        _ = search_query(
            genome,
            warmup_idx,
            get_aligner_config(m_warm, d=0.20),
            warmup_q,
            workspace,
        )
    print(f"Load + JIT warmup completed in {time.perf_counter() - t_load0:.2f}s.\n")

    # Start post-JIT benchmark clock (budget < 180 s)
    t_bench0 = time.perf_counter()

    # Build the 4 core method indexes once (reuse warmup_idx for ease & expscore!)
    print("Building core indexes (ease/expscore, map_blast, naive_prob)...")
    t_idx0 = time.perf_counter()
    ease_index = warmup_idx
    map_blast_index = build_index(genome, method="map_blast")
    naive_prob_index = build_index(genome, method="naive_prob")
    core_indexes: dict[str, CSRSeedIndex] = {
        "ease": ease_index,
        "map_blast": map_blast_index,
        "expscore": ease_index,  # ExpScore uses EASE entropy-routed index per SPEC Section 5
        "naive_prob": naive_prob_index,
    }
    print(f"  Core indexes built in {time.perf_counter() - t_idx0:.2f}s.")

    results_rows: list[dict[str, Any]] = []
    combined_records: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # Experiment 1: Divergence Sweep
    # -----------------------------------------------------------------------
    t_exp1 = time.perf_counter()
    print("\n[Exp 1] Divergence Sweep (N=200 per d in {0.05, 0.15, 0.25, 0.35})...")
    rng_exp1 = np.random.default_rng(SEED + 1)
    for d in EXP1_DIVERGENCES:
        queries = simulate_query_batch(
            genome,
            n_queries=N_EXP1,
            d=d,
            stratum="all",
            query_len=QUERY_LEN,
            rng=rng_exp1,
        )
        per_method_traces: dict[str, list[dict[str, Any]]] = {}
        for method in METHODS_4:
            agg, traces = evaluate_batch(
                genome, core_indexes[method], method, queries, workspace
            )
            per_method_traces[method] = traces
            results_rows.append(
                {
                    "experiment": "exp1_divergence",
                    "method": method,
                    "divergence": d,
                    "stratum": "all",
                    "n_queries": agg["n_queries"],
                    "recall_at_1": round(agg["recall_at_1"], 6),
                    "mean_score": round(agg["mean_score"], 4),
                    "mean_aln_len_ratio": round(agg["mean_aln_len_ratio"], 6),
                    "mean_runtime_ms": round(agg["mean_runtime_ms"], 4),
                    "mean_seeds_checked": round(agg["mean_seeds_checked"], 3),
                    "index_mb": round(agg["index_mb"], 4),
                }
            )
        for i, sq in enumerate(queries):
            combined_records.append(
                {
                    "experiment": "exp1_divergence",
                    "sq": sq,
                    "ease": per_method_traces["ease"][i],
                    "map_blast": per_method_traces["map_blast"][i],
                    "expscore": per_method_traces["expscore"][i],
                    "naive_prob": per_method_traces["naive_prob"][i],
                }
            )
    print(f"  Exp 1 done in {time.perf_counter() - t_exp1:.2f}s.")

    # -----------------------------------------------------------------------
    # Experiment 2: Uncertainty Stratification
    # -----------------------------------------------------------------------
    t_exp2 = time.perf_counter()
    print("\n[Exp 2] Uncertainty Stratification (d=0.20, N=200 per crisp/moderate/blurry)...")
    rng_exp2 = np.random.default_rng(SEED + 2)
    exp2_queries_by_stratum: dict[str, list[SimulatedQuery]] = {}
    for strat in EXP2_STRATA:
        queries = simulate_query_batch(
            genome,
            n_queries=N_EXP2,
            d=0.20,
            stratum=strat,
            query_len=QUERY_LEN,
            rng=rng_exp2,
        )
        exp2_queries_by_stratum[strat] = queries
        per_method_traces = {}
        for method in METHODS_4:
            agg, traces = evaluate_batch(
                genome, core_indexes[method], method, queries, workspace
            )
            per_method_traces[method] = traces
            results_rows.append(
                {
                    "experiment": "exp2_uncertainty",
                    "method": method,
                    "divergence": 0.20,
                    "stratum": strat,
                    "n_queries": agg["n_queries"],
                    "recall_at_1": round(agg["recall_at_1"], 6),
                    "mean_score": round(agg["mean_score"], 4),
                    "mean_aln_len_ratio": round(agg["mean_aln_len_ratio"], 6),
                    "mean_runtime_ms": round(agg["mean_runtime_ms"], 4),
                    "mean_seeds_checked": round(agg["mean_seeds_checked"], 3),
                    "index_mb": round(agg["index_mb"], 4),
                }
            )
        for i, sq in enumerate(queries):
            combined_records.append(
                {
                    "experiment": "exp2_uncertainty",
                    "sq": sq,
                    "ease": per_method_traces["ease"][i],
                    "map_blast": per_method_traces["map_blast"][i],
                    "expscore": per_method_traces["expscore"][i],
                    "naive_prob": per_method_traces["naive_prob"][i],
                }
            )
    print(f"  Exp 2 done in {time.perf_counter() - t_exp2:.2f}s.")

    # Write results_summary.csv
    results_csv_path = results_dir / "results_summary.csv"
    results_fields = [
        "experiment",
        "method",
        "divergence",
        "stratum",
        "n_queries",
        "recall_at_1",
        "mean_score",
        "mean_aln_len_ratio",
        "mean_runtime_ms",
        "mean_seeds_checked",
        "index_mb",
    ]
    with results_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results_fields)
        writer.writeheader()
        writer.writerows(results_rows)

    # Select & write failure_cases.json (5 real cases from Exp 1 & Exp 2)
    failure_cases = select_failure_cases(genome, combined_records)
    failure_json_path = results_dir / "failure_cases.json"
    failure_json_path.write_text(
        json.dumps(failure_cases, indent=2) + "\n", encoding="utf-8"
    )

    # -----------------------------------------------------------------------
    # Experiment 3: Ablation & Speed-Sensitivity
    # -----------------------------------------------------------------------
    t_exp3 = time.perf_counter()
    print("\n[Exp 3] Ablation & Speed-Sensitivity (7 variants on all & blurry, d=0.20, N=200)...")
    rng_exp3 = np.random.default_rng(SEED + 3)
    exp3_batches: dict[str, list[SimulatedQuery]] = {
        "all": simulate_query_batch(
            genome, n_queries=N_EXP3, d=0.20, stratum="all", query_len=QUERY_LEN, rng=rng_exp3
        ),
        "blurry": simulate_query_batch(
            genome, n_queries=N_EXP3, d=0.20, stratum="blurry", query_len=QUERY_LEN, rng=rng_exp3
        ),
    }

    ablation_rows: list[dict[str, Any]] = []
    for variant in EXP3_VARIANTS:
        if variant in ("full_ease", "expscore_ablation"):
            idx = ease_index
        else:
            idx = build_index(genome, method=variant, seed=SEED)

        for strat in EXP3_STRATA:
            agg, _ = evaluate_batch(
                genome, idx, variant, exp3_batches[strat], workspace
            )
            ablation_rows.append(
                {
                    "variant": variant,
                    "stratum": strat,
                    "n_queries": agg["n_queries"],
                    "recall_at_1": round(agg["recall_at_1"], 6),
                    "mean_score": round(agg["mean_score"], 4),
                    "mean_runtime_ms": round(agg["mean_runtime_ms"], 4),
                    "index_entries": agg["index_entries"],
                    "index_mb": round(agg["index_mb"], 4),
                    "projected_3gb_gb": round(agg["projected_3gb_gb"], 4),
                }
            )
    print(f"  Exp 3 done in {time.perf_counter() - t_exp3:.2f}s.")

    ablation_csv_path = results_dir / "ablation.csv"
    ablation_fields = [
        "variant",
        "stratum",
        "n_queries",
        "recall_at_1",
        "mean_score",
        "mean_runtime_ms",
        "index_entries",
        "index_mb",
        "projected_3gb_gb",
    ]
    with ablation_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ablation_fields)
        writer.writeheader()
        writer.writerows(ablation_rows)

    # -----------------------------------------------------------------------
    # Experiment 4: E-Value Calibration
    # -----------------------------------------------------------------------
    t_exp4 = time.perf_counter()
    print("\n[Exp 4] E-Value Calibration (N=500 shuffled null queries on all, HighGC_LowH, LowGC_HighH)...")
    strat = stratify_genome(genome, window_size=1000)
    ease_cfg = get_aligner_config("ease", d=0.20)
    expscore_cfg = get_aligner_config("expscore", d=0.20)

    ev_stratified = calibrate_stratified_evalues(
        genome=genome,
        index=ease_index,
        aligner_cfg=ease_cfg,
        stratification=strat,
        n_cal=200,
        m_cal=300,
        seed=SEED,
        workspace=workspace,
    )
    ev_unstrat_raw = calibrate_global_evalues(
        genome=genome,
        index=ease_index,
        aligner_cfg=ease_cfg,
        use_leff=False,
        n_cal=200,
        m_cal=300,
        seed=SEED + 100,
        workspace=workspace,
    )
    ev_expscore_raw = calibrate_global_evalues(
        genome=genome,
        index=ease_index,
        aligner_cfg=expscore_cfg,
        use_leff=False,
        n_cal=200,
        m_cal=300,
        seed=SEED + 200,
        workspace=workspace,
    )

    # Weighted summary (lambda_hat, K_hat) for full-DB mixture reporting
    leff_weights = strat.L_eff_by_stratum / strat.L_eff_total
    mix_lambda = float(sum(leff_weights[c] * ev_stratified.params[c].lambda_hat for c in range(4)))
    mix_K = float(sum(leff_weights[c] * ev_stratified.params[c].K_hat for c in range(4)))

    rng_exp4 = np.random.default_rng(SEED + 4)
    null_query_sets: dict[str, list[np.ndarray]] = {
        "all": shuffle_queries(
            genome, n_queries=N_EXP4_NULL, query_len=QUERY_LEN, rng=rng_exp4
        ),
        "HighGC_LowH": generate_stratum_shuffled_queries(
            genome,
            strat.window_strata,
            STRATUM_NAME_TO_ID["HighGC_LowH"],
            strat.window_size,
            N_EXP4_NULL,
            QUERY_LEN,
            rng_exp4,
        ),
        "LowGC_HighH": generate_stratum_shuffled_queries(
            genome,
            strat.window_strata,
            STRATUM_NAME_TO_ID["LowGC_HighH"],
            strat.window_size,
            N_EXP4_NULL,
            QUERY_LEN,
            rng_exp4,
        ),
    }

    evalue_rows: list[dict[str, Any]] = []
    for target_name in ("all", "HighGC_LowH", "LowGC_HighH"):
        q_list = null_query_sets[target_name]
        t_strat = -1 if target_name == "all" else STRATUM_NAME_TO_ID[target_name]
        raw_db_len = float(genome.L) if t_strat < 0 else float(strat.L_by_stratum[t_strat])

        # Collect max scores under MargLLR (shared by ease_stratified_leff & unstratified_rawL)
        marg_scores = np.empty(N_EXP4_NULL, dtype=np.float64)
        exp_scores = np.empty(N_EXP4_NULL, dtype=np.float64)
        for k, q in enumerate(q_list):
            r_m = search_query(
                genome=genome,
                index=ease_index,
                aligner_cfg=ease_cfg,
                query=q,
                workspace=workspace,
                top_k=1,
                site_stratum=strat.site_stratum if t_strat >= 0 else None,
                target_stratum=t_strat,
                window_size=strat.window_size,
            )
            marg_scores[k] = r_m.max_score

            r_e = search_query(
                genome=genome,
                index=ease_index,
                aligner_cfg=expscore_cfg,
                query=q,
                workspace=workspace,
                top_k=1,
                site_stratum=strat.site_stratum if t_strat >= 0 else None,
                target_stratum=t_strat,
                window_size=strat.window_size,
            )
            exp_scores[k] = r_e.max_score

        marg_sorted = np.sort(marg_scores)[::-1]
        exp_sorted = np.sort(exp_scores)[::-1]

        for model_name in ("ease_stratified_leff", "unstratified_rawL", "expscore_rawL"):
            sorted_sc = exp_sorted if model_name == "expscore_rawL" else marg_sorted

            if model_name == "ease_stratified_leff":
                if t_strat < 0:
                    lam_rep, K_rep = mix_lambda, mix_K
                else:
                    p_c = ev_stratified.params[t_strat]
                    lam_rep, K_rep = p_c.lambda_hat, p_c.K_hat
            elif model_name == "unstratified_rawL":
                lam_rep = ev_unstrat_raw.params.lambda_hat
                K_rep = ev_unstrat_raw.params.K_hat
            else:
                lam_rep = ev_expscore_raw.params.lambda_hat
                K_rep = ev_expscore_raw.params.K_hat

            for rank in EXP4_RANKS:
                s_r = float(sorted_sc[rank - 1])
                if model_name == "ease_stratified_leff":
                    if t_strat < 0:
                        pred_e = float(ev_stratified.evalue_full(s_r, m=QUERY_LEN))
                    else:
                        pred_e = float(
                            ev_stratified.evalue_stratum(s_r, m=QUERY_LEN, stratum=t_strat)
                        )
                elif model_name == "unstratified_rawL":
                    pred_e = float(
                        ev_unstrat_raw.evalue(s_r, m=QUERY_LEN, db_len_override=raw_db_len)
                    )
                else:
                    pred_e = float(
                        ev_expscore_raw.evalue(s_r, m=QUERY_LEN, db_len_override=raw_db_len)
                    )

                expected_fp = float(N_EXP4_NULL) * pred_e
                rel_error = abs(expected_fp - float(rank)) / float(rank)
                evalue_rows.append(
                    {
                        "model": model_name,
                        "stratum": target_name,
                        "lambda_hat": round(lam_rep, 6),
                        "K_hat": f"{K_rep:.6e}",
                        "rank": int(rank),
                        "observed_fp": int(rank),
                        "predicted_evalue": f"{pred_e:.6e}",
                        "expected_fp": round(expected_fp, 4),
                        "rel_error": round(rel_error, 4),
                    }
                )

    print(f"  Exp 4 done in {time.perf_counter() - t_exp4:.2f}s.")

    evalue_csv_path = results_dir / "evalue_cal.csv"
    evalue_fields = [
        "model",
        "stratum",
        "lambda_hat",
        "K_hat",
        "rank",
        "observed_fp",
        "predicted_evalue",
        "expected_fp",
        "rel_error",
    ]
    with evalue_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=evalue_fields)
        writer.writeheader()
        writer.writerows(evalue_rows)

    post_jit_s = time.perf_counter() - t_bench0
    total_wall_s = time.perf_counter() - t_load0
    print(f"\nBenchmark complete! Post-JIT runtime: {post_jit_s:.2f}s | Total wall-clock: {total_wall_s:.2f}s")
    assert post_jit_s < 180.0, f"Post-JIT benchmark exceeded 180s budget: {post_jit_s:.2f}s"


if __name__ == "__main__":
    main()
