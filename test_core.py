"""Core unit & smoke test suite for EASE-Align (SPEC.md Sections 2-6).

Verifies:
  1. Scoring invariants: |s_marg(q, [0.25]^4)| < 1e-12 and s_exp(q, [0.25]^4) < -0.5
  2. Effective length L_eff == L when H == 0, and Tier-2 quantization error <= 1/255
  3. Dynamic per-position mask routing hides every interior high-entropy slot (1..14),
     maximizes wildcard entropy, skips windows with soft-masked care slots, and breaks
     ties toward lowest r_idx
  4. EASE + all 3 baselines (map_blast, expscore, naive_prob with p>=0.05, cap=64)
     build valid CSR indexes, reuse pre-allocated rightmost_db/diag_stamp without
     resets, and achieve EASE recall_at_1 >= 0.85 on 20 smoke queries (d=0.10) in
     < 5.0 s post-JIT
  5. Stratified Gumbel MLE calibration (m_cal=300, N_cal=200, S<=0 filtered) yields
     finite positive lambda_hat and K_hat across all 4 strata, and exact full-DB
     mixture E-value identity E_full(S) == sum_c E_c(S)
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from aligner import (
    build_k2p_matrices,
    score_exp_score,
    score_marg_llr,
)
from data_loader import (
    DEFAULT_H_MAX,
    encode_seq,
    load_prob_matrix,
    load_professor_format,
)
from evalue import (
    STRATUM_NAMES,
    calibrate_stratified_evalues,
    fit_gumbel_mle,
    stratify_genome,
)
from seeding import (
    EASE_MASKS,
    SearchWorkspace,
    build_index,
    get_aligner_config,
    parse_masks,
    route_window_njit,
    search_query,
)
from simulate import is_hit_correct, simulate_query_batch


def test_scoring_invariants() -> str:
    uniform = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    max_marg_abs = 0.0
    max_exp_val = -1e9
    for d in (0.05, 0.15, 0.20, 0.35):
        M, log_odds, pi = build_k2p_matrices(d=d)
        for q in range(4):
            s_m = float(score_marg_llr(q, uniform, M, pi))
            s_e = float(score_exp_score(q, uniform, log_odds))
            assert abs(s_m) < 1e-12, f"MargLLR on uniform != 0 at d={d}, q={q}: {s_m}"
            if abs(s_m) > max_marg_abs:
                max_marg_abs = abs(s_m)
            if d == 0.20:
                assert s_e < -0.5, f"ExpScore on uniform not < -0.5 at d=0.20, q={q}: {s_e}"
                if s_e > max_exp_val:
                    max_exp_val = s_e
    return f"PASS (max |MargLLR|={max_marg_abs:.2e}, ExpScore@d=0.20={max_exp_val:.4f} < -0.5)"


def test_leff_and_quantization(genome, seq_path: Path, conf_path: Path) -> str:
    # Deterministic genome -> L_eff == L
    rng = np.random.default_rng(42)
    P_det = np.zeros((4, 2000), dtype=np.float32)
    P_det[rng.integers(0, 4, size=2000), np.arange(2000)] = 1.0
    g_det = load_prob_matrix(P_det)
    assert g_det.M == 0
    assert abs(g_det.L_eff - g_det.L) < 1e-12

    # Tier-2 quantization error <= 1/255 on chr22
    seq = seq_path.read_text(encoding="utf-8").strip()
    conf = np.fromstring(conf_path.read_text(encoding="utf-8"), sep=" ", dtype=np.float32).astype(
        np.float64
    )
    bases = encode_seq(seq)
    pos = genome.sparse_pos
    c_t2 = conf[pos]
    other_t2 = (1.0 - c_t2) / 3.0
    P_exact = np.broadcast_to(other_t2[:, np.newaxis], (pos.shape[0], 4)).copy()
    P_exact[np.arange(pos.shape[0]), bases[pos]] = c_t2
    max_q_err = float(np.max(np.abs(genome.sparse_probs.astype(np.float64) / 255.0 - P_exact)))
    assert max_q_err <= 1.0 / 255.0 + 1e-15
    return f"PASS (L_eff==L exact, chr22 Tier-2 max err={max_q_err:.6f} <= {1/255:.6f})"


def test_dynamic_mask_routing() -> str:
    care, wild, w, ell = parse_masks(EASE_MASKS)
    assert w == 11 and ell == 16 and care.shape == (4, 11)

    # 1) Soft-masked spike (H=1.9 > 1.5) at every interior slot u in 1..14 must be hidden in a wildcard slot
    for u in range(1, 15):
        ent = np.full(16, 0.05, dtype=np.float32)
        ent[u] = 1.90
        r_idx = int(route_window_njit(0, ent, care, wild, DEFAULT_H_MAX, True))
        assert r_idx >= 0, f"Interior spike at slot {u} had no valid mask!"
        assert EASE_MASKS[r_idx][u] == "0", (
            f"Routed mask M{r_idx} did not hide high-entropy slot {u}!"
        )

    # 2) Moderate entropy placed on M2's wildcards {3,6,9,12,14} -> must route to r_idx=2
    ent_m2 = np.full(16, 0.05, dtype=np.float32)
    for u in (3, 6, 9, 12, 14):
        ent_m2[u] = 1.20
    assert int(route_window_njit(0, ent_m2, care, wild, DEFAULT_H_MAX, True)) == 2

    # 3) Tie-breaking -> lowest r_idx (0)
    ent_flat = np.full(16, 0.20, dtype=np.float32)
    assert int(route_window_njit(0, ent_flat, care, wild, DEFAULT_H_MAX, True)) == 0

    # 4) Soft-masked spike at slot 0 (care in all 4 masks) -> skipped (-1) with softmask, valid without
    ent_edge = np.full(16, 0.05, dtype=np.float32)
    ent_edge[0] = 1.90
    assert int(route_window_njit(0, ent_edge, care, wild, DEFAULT_H_MAX, True)) == -1
    assert int(route_window_njit(0, ent_edge, care, wild, DEFAULT_H_MAX, False)) == 0

    return "PASS (all interior slots 1..14 hidden, M2 wildcard argmax, tie->M0, edge softmask->-1)"


def test_smoke_search_and_baselines(genome) -> tuple[str, object, object, SearchWorkspace]:
    # Build EASE + all 3 baselines
    methods = ("ease", "map_blast", "expscore", "naive_prob")
    indexes = {}
    configs = {}
    for m_name in methods:
        indexes[m_name] = build_index(genome, method=m_name)
        configs[m_name] = get_aligner_config(method=m_name, d=0.20)

    # Verify index bounds
    assert indexes["ease"].offsets.shape == (4, 4**11 + 1)
    assert indexes["ease"].total_entries <= 4 * genome.L
    assert indexes["map_blast"].offsets.shape == (1, 4**11 + 1)
    assert indexes["map_blast"].total_entries == genome.L - 10
    assert indexes["naive_prob"].offsets.shape == (1, 4**11 + 1)
    assert indexes["naive_prob"].total_entries <= 64 * (genome.L - 10)

    # Pre-allocate ONE reusable workspace across all queries
    ws = SearchWorkspace(genome.L, m_max=1024)
    rm_id = id(ws.rightmost_db)
    ds_id = id(ws.diag_stamp)

    # 20 smoke queries at d=0.10 (SPEC.md Section 6)
    smoke_queries = simulate_query_batch(genome, n_queries=20, d=0.10, stratum="all", seed=42)

    # One-time Numba JIT warmup on a single query per score mode
    for m_name in methods:
        _ = search_query(genome, indexes[m_name], configs[m_name], smoke_queries[0].query_seq, ws)

    # Timed post-JIT smoke run across all 4 methods
    summary_parts = []
    for m_name in methods:
        t0 = time.perf_counter()
        n_correct = 0
        for sq in smoke_queries:
            res = search_query(genome, indexes[m_name], configs[m_name], sq.query_seq, ws)
            if res.top1 is not None and is_hit_correct(
                sq.true_db_start, sq.true_db_end, res.top1.db_start, res.top1.db_end
            ):
                n_correct += 1
        elapsed_s = time.perf_counter() - t0
        recall = n_correct / len(smoke_queries)
        summary_parts.append(f"{m_name}: R@1={recall:.2f} ({elapsed_s:.3f}s, {indexes[m_name].index_mb:.1f}MB)")
        if m_name == "ease":
            assert recall >= 0.85, f"EASE smoke recall_at_1={recall:.3f} < 0.85!"
            assert elapsed_s < 5.0, f"EASE post-JIT smoke runtime={elapsed_s:.3f}s >= 5.0s!"

    # Confirm SearchWorkspace arrays were NEVER reallocated across all queries
    assert id(ws.rightmost_db) == rm_id and id(ws.diag_stamp) == ds_id
    return "PASS (" + "; ".join(summary_parts) + ")", indexes["ease"], configs["ease"], ws


def test_evalue_calibration(genome, ease_index, ease_cfg, ws: SearchWorkspace) -> str:
    # 1) Verify S <= 0 filtering in fit_gumbel_mle
    rng = np.random.default_rng(123)
    raw_pos = rng.gumbel(loc=22.0, scale=2.5, size=150)
    raw_pos = raw_pos[raw_pos > 0.0]
    raw_with_zeros = np.concatenate([raw_pos, np.array([0.0, 0.0, -3.5, 0.0])])
    p1 = fit_gumbel_mle(raw_pos, m_cal=300, db_len=100_000.0)
    p2 = fit_gumbel_mle(raw_with_zeros, m_cal=300, db_len=100_000.0)
    assert abs(p1.lambda_hat - p2.lambda_hat) < 1e-12
    assert abs(p1.K_hat - p2.K_hat) < 1e-12
    assert p2.n_pos == len(raw_pos) and p2.n_total == len(raw_with_zeros)

    # 2) Full 2x2 stratified calibration (m_cal=300, N_cal=200) on chr22
    t0 = time.perf_counter()
    strat = stratify_genome(genome, window_size=1000)
    assert abs(strat.L_eff_total - genome.L_eff) < 1e-6
    assert np.all(strat.n_windows_by_stratum > 0)

    ev_model = calibrate_stratified_evalues(
        genome=genome,
        index=ease_index,
        aligner_cfg=ease_cfg,
        stratification=strat,
        n_cal=200,
        m_cal=300,
        seed=42,
        workspace=ws,
    )
    cal_time = time.perf_counter() - t0

    stratum_strs = []
    for c, name in enumerate(STRATUM_NAMES):
        p = ev_model.params[c]
        assert np.isfinite(p.lambda_hat) and p.lambda_hat > 0.0, f"Invalid lambda_hat in {name}: {p.lambda_hat}"
        assert np.isfinite(p.K_hat) and p.K_hat > 0.0, f"Invalid K_hat in {name}: {p.K_hat}"
        assert p.m_cal == 300 and p.n_pos > 0
        stratum_strs.append(
            f"{name}(n_pos={p.n_pos}/200, lam={p.lambda_hat:.4f}, K={p.K_hat:.4e}, Leff={p.L_used:.0f})"
        )

    # 3) Exact mixture identity: E_full(S, m) == sum_c E_c(S, m) & monotonicity
    test_scores = np.array([15.0, 25.0, 35.0, 50.0])
    e_full = ev_model.evalue_full(test_scores, m=150)
    e_sum = sum(ev_model.evalue_stratum(test_scores, m=150, stratum=c) for c in range(4))
    assert np.allclose(e_full, e_sum, rtol=1e-12, atol=0.0)
    assert np.all(np.diff(e_full) < 0.0), "E_full must strictly decrease with score!"

    return f"PASS ({cal_time:.2f}s) | " + "; ".join(stratum_strs)


def main() -> None:
    t_start = time.perf_counter()
    seq_path = Path("data/chr22 boroeutherian portion.txt")
    conf_path = Path("data/confidence values.txt")
    genome = load_professor_format(seq_path, conf_path)

    print("=== EASE-Align Core Verification Suite (test_core.py) ===")
    r1 = test_scoring_invariants()
    print(f"[1/5] Scoring Invariants       : {r1}")

    r2 = test_leff_and_quantization(genome, seq_path, conf_path)
    print(f"[2/5] L_eff & Quantization     : {r2}")

    r3 = test_dynamic_mask_routing()
    print(f"[3/5] Dynamic Mask Routing     : {r3}")

    r4, ease_idx, ease_cfg, ws = test_smoke_search_and_baselines(genome)
    print(f"[4/5] Smoke Search & Baselines : {r4}")

    r5 = test_evalue_calibration(genome, ease_idx, ease_cfg, ws)
    print(f"[5/5] Stratified E-Value Cal.  : {r5}")

    print(f"\nALL 5 CORE TEST GROUPS PASSED in {time.perf_counter() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
