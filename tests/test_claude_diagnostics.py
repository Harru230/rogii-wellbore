"""Unit tests for `src/claude_diagnostics.py`."""
from __future__ import annotations

import json

import numpy as np

from src.claude_diagnostics import (
    aggregate_claude_diagnostics,
    analyze_claude_well_diagnostics,
    compute_window_chimera_split_oracle,
    split_runs_by_gt_oracle,
)
from src.reeb_v9_fast import _extract_runs


def _line_poly(x0: float, x1: float, y0: float = 10.0, y1: float = 190.0, n: int = 181) -> list[list[float]]:
    ys = np.linspace(y0, y1, n)
    xs = np.linspace(x0, x1, n)
    return [[float(x), float(y)] for x, y in zip(xs, ys)]


def test_split_runs_by_gt_oracle_splits_chimera_preserves_shared_stem():
    H, W = 120, 100
    fg = np.zeros((H, W), dtype=bool)
    # Rows 10..49: two separated curves touching in one wide run [x=20..30], GT at x=22 and x=28 (dx=6)
    fg[10:50, 20:31] = True
    # Rows 50..89: exact coinciding shared stem [x=48..52], GT at x=50.0 and x=50.4 (dx=0.4 < 1.5)
    fg[50:90, 48:53] = True
    # Rows 90..109: isolated single curve [x=78..82], GT at x=80
    fg[90:110, 78:83] = True

    gt = [
        _line_poly(22.0, 22.0, 10.0, 49.0, 40) + [None] + _line_poly(50.0, 50.0, 50.0, 89.0, 40),
        _line_poly(28.0, 28.0, 10.0, 49.0, 40) + [None] + _line_poly(50.4, 50.4, 50.0, 89.0, 40),
        _line_poly(80.0, 80.0, 90.0, 109.0, 20),
    ]
    run_y, run_x0, run_x1, row_ptr, y_min, H_sub = _extract_runs(fg)
    ny, nx0, nx1, new_rp, nside, nvx = split_runs_by_gt_oracle(
        run_y, run_x0, run_x1, row_ptr, y_min, H_sub, json.dumps(gt), tau=4.0, same_pixel_tol=1.5
    )

    assert nside is not None and nvx is not None
    # Rows 10..49 (40 rows) split into 2 runs each -> 80 runs; rows 50..89 (40 rows) untouched -> 40; rows 90..109 -> 20
    assert len(ny) == 140
    top_mask = (ny >= 10) & (ny < 50)
    assert int(top_mask.sum()) == 80
    assert set(nside[top_mask].tolist()) == {-1, 1}
    stem_mask = (ny >= 50) & (ny < 90)
    assert int(stem_mask.sum()) == 40
    assert set(nside[stem_mask].tolist()) == {0}
    iso_mask = ny >= 90
    assert int(iso_mask.sum()) == 20
    assert set(nside[iso_mask].tolist()) == {0}


def test_window_chimera_split_oracle_recovers_pq():
    zone = [[0.0, 0.0, 200.0, 220.0]]
    gt1 = _line_poly(40.0, 40.0, 10.0, 190.0, 181)
    gt2 = _line_poly(120.0, 120.0, 10.0, 190.0, 181)
    # Single chimera prediction tracing gt1 for y=10..95 then jumping across to gt2 for y=105..190
    chimera = _line_poly(40.0, 40.0, 10.0, 95.0, 86) + _line_poly(120.0, 120.0, 105.0, 190.0, 86)
    res = compute_window_chimera_split_oracle([gt1, gt2], [chimera], zone)
    assert res["n_windows"] == 1
    assert res["n_chimeras_split"] == 1
    assert res["well_pq_base"] == 0.0
    assert res["well_pq_oracle"] is not None and res["well_pq_oracle"] > 0.60


def test_shared_stem_matched_f_and_ranker_filtered_diagnostics():
    H, W = 300, 300
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    v2_c10 = np.zeros((H, W), dtype=np.uint8)
    ens_mix = np.zeros((H, W), dtype=np.uint8)
    mult2_u8 = np.zeros((H, W), dtype=np.uint8)
    zone = [[0.0, 0.0, float(W), float(H)]]

    # GT curves:
    # g0 (x=30): matched cleanly, EXCEPT swaps identity onto g1 for last 30% -> F < 0.90 crossing_identity_swap
    # g1 (x=50): missed via ranker_filtered (present in raw_pool, dropped from pred)
    # g2 (x=90): matched cleanly -> pred p2 steals g3 (shared stem) -> g3 missed (low mult2 -> bucket 1)
    # g3 (x=90.5): shared_stem_stolen by p2 (low mult2_u8 = 0)
    # g4 (x=150): matched cleanly -> pred p4 steals g5 -> g5 missed (high mult2_u8 = 220, arc flow=1 -> bucket 2 detected_mcf_no_clone)
    # g5 (x=150.5): shared_stem_stolen (high mult2, no clone)
    # g6 (x=210): matched cleanly (partial coverage truncation: prec=1.0, rec=0.70 -> F=0.824)
    gt = [
        _line_poly(30.0, 30.0, 20.0, 220.0, 201),
        _line_poly(50.0, 50.0, 20.0, 220.0, 201),
        _line_poly(90.0, 90.0, 20.0, 220.0, 201),
        _line_poly(90.5, 90.5, 20.0, 220.0, 201),
        _line_poly(150.0, 150.0, 20.0, 220.0, 201),
        _line_poly(150.5, 150.5, 20.0, 220.0, 201),
        _line_poly(210.0, 210.0, 20.0, 220.0, 201),
    ]
    for c in gt:
        for x, y in c:
            v2_c10[int(round(y)), max(0, int(round(x)) - 1):min(W, int(round(x)) + 2)] = 230
            ens_mix[int(round(y)), max(0, int(round(x)) - 1):min(W, int(round(x)) + 2)] = 230
    mult2_u8[20:221, 148:153] = 220

    # Predictions:
    p0_swap = _line_poly(30.0, 30.0, 20.0, 150.0, 131) + _line_poly(50.0, 50.0, 151.0, 220.0, 70)
    p2_stem = _line_poly(90.0, 90.0, 20.0, 220.0, 201)
    p4_stem = _line_poly(150.0, 150.0, 20.0, 220.0, 201)
    p6_trunc = _line_poly(210.0, 210.0, 20.0, 160.0, 141)
    preds = [p0_swap, p2_stem, p4_stem, p6_trunc]

    raw_pool = [{"poly": p} for p in preds] + [{"poly": _line_poly(50.0, 50.0, 20.0, 220.0, 201)}]
    graph = {
        "arcs": [
            {"arc_id": 0, "y_top": 20.0, "y_bot": 220.0, "stem_mult": 1, "pts": np.asarray(p2_stem, dtype=np.float64)},
            {"arc_id": 1, "y_top": 20.0, "y_bot": 220.0, "stem_mult": 2, "pts": np.asarray(p4_stem, dtype=np.float64)},
        ]
    }
    mcf_flow_info = {"arc_flow_tot": [1, 1], "arc_allow_k2": [False, True]}

    diag = analyze_claude_well_diagnostics(
        gt_curves_raw=gt,
        zone_raw=zone,
        img=img,
        maps={"v2_c10": v2_c10, "ens_mix": ens_mix, "mult2_u8": mult2_u8},
        graph=graph,
        tr_k2=[],
        mcf_flow_info=mcf_flow_info,
        raw_pool_tracks=raw_pool,
        pred_curves_raw=preds,
    )
    agg = aggregate_claude_diagnostics([diag])

    assert agg["missed_buckets"]["4_ranker_filtered"]["count"] == 1
    assert agg["ranker_filtered"]["pos_loo_gt0"] == 1
    assert agg["ranker_filtered"]["mean_pos_delta_pq_per_win"] > 0.05
    assert agg["ranker_filtered"]["joint_ge005_n_cands"] == 1
    assert agg["ranker_filtered"]["joint_ge005_mean_delta_pq_per_win"] > 0.05
    assert agg["ranker_filtered"]["joint_ge005_mean_delta_pq_per_well"] > 0.05

    assert agg["missed_buckets"]["5_shared_stem_stolen"]["count"] == 2
    assert agg["shared_stem_stolen"]["buckets"]["1_stem_not_detected_low_m2"]["count"] == 1
    assert agg["shared_stem_stolen"]["buckets"]["2_detected_mcf_no_clone"]["count"] == 1

    assert agg["matched_f"]["tail_lt_090_total"] == 2
    assert agg["matched_f"]["tail_causes"]["1_crossing_identity_swap"]["count"] == 1
    assert agg["matched_f"]["tail_causes"]["2_partial_coverage_truncation"]["count"] == 1


def test_ranker_filtered_joint_loo_is_non_additive():
    H, W = 250, 120
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    v2_c10 = np.full((H, W), 230, dtype=np.uint8)
    ens_mix = np.full((H, W), 230, dtype=np.uint8)
    zone = [[0.0, 0.0, float(W), float(H)]]

    # Two close GT curves missed via ranker_filtered, and two overlapping rejected candidates
    g0 = _line_poly(30.0, 30.0, 20.0, 200.0, 181)
    g1 = _line_poly(31.0, 31.0, 20.0, 200.0, 181)
    g2 = _line_poly(90.0, 90.0, 20.0, 200.0, 181)
    # Candidate r0 covers both g0 & g1; candidate r1 covers only g1 (overlapping r0!)
    r0 = _line_poly(30.5, 30.5, 20.0, 200.0, 181)
    r1 = _line_poly(31.0, 31.0, 20.0, 200.0, 181)
    preds = [_line_poly(90.0, 90.0, 20.0, 200.0, 181)]
    raw_pool = [{"poly": preds[0]}, {"poly": r0}, {"poly": r1}]

    diag = analyze_claude_well_diagnostics(
        gt_curves_raw=[g0, g1, g2],
        zone_raw=zone,
        img=img,
        maps={"v2_c10": v2_c10, "ens_mix": ens_mix, "mult2_u8": np.zeros((H, W), dtype=np.uint8)},
        graph={"arcs": []},
        tr_k2=[],
        mcf_flow_info={"arc_flow_tot": [], "arc_allow_k2": []},
        raw_pool_tracks=raw_pool,
        pred_curves_raw=preds,
    )
    agg = aggregate_claude_diagnostics([diag])
    rf = agg["ranker_filtered"]
    assert rf["pos_loo_ge005"] == 2
    assert rf["joint_ge005_n_cands"] >= 1
    assert rf["joint_ge005_mean_delta_pq_per_win"] < rf["mean_pos_delta_pq_per_win"]


def _bruteforce_split_runs_ref(
    run_y: np.ndarray,
    run_x0: np.ndarray,
    run_x1: np.ndarray,
    row_ptr: np.ndarray,
    y_min: int,
    H_sub: int,
    gt_curves_raw,
    split_side=None,
    valley_x=None,
    tau: float = 4.0,
    same_pixel_tol: float = 1.5,
):
    from src.claude_diagnostics import _flatten_gt_points_sorted

    n_runs = len(run_y)
    gt_y, gt_x, gt_gid, n_gt = _flatten_gt_points_sorted(gt_curves_raw)
    if n_runs == 0 or H_sub <= 0 or n_gt < 2 or len(gt_y) == 0:
        return run_y, run_x0, run_x1, row_ptr, split_side, valley_x
    cand_indices = np.flatnonzero((run_x1 - run_x0 + 1) >= 3)
    replacements = {}
    for idx in cand_indices.tolist():
        y, x0, x1 = int(run_y[idx]), int(run_x0[idx]), int(run_x1[idx])
        w = x1 - x0 + 1
        lo = int(np.searchsorted(gt_y, y - tau, "left"))
        hi = int(np.searchsorted(gt_y, y + tau, "right"))
        if hi <= lo:
            continue
        sub_gids = gt_gid[lo:hi]
        uniq_gids = np.unique(sub_gids)
        if len(uniq_gids) < 2:
            continue
        sub_gx, sub_gy = gt_x[lo:hi], gt_y[lo:hi]
        xs = np.arange(x0, x1 + 1, dtype=np.float64)
        dy2 = (float(y) - sub_gy) ** 2
        d2_all = (xs[:, None] - sub_gx[None, :]) ** 2 + dy2[None, :]
        min_d_by_g = np.empty((w, len(uniq_gids)), dtype=np.float64)
        for gi, g_val in enumerate(uniq_gids):
            min_d_by_g[:, gi] = np.sqrt(d2_all[:, sub_gids == g_val].min(axis=1))
        order_g = np.argsort(min_d_by_g, axis=1)
        best_i, sec_i = order_g[:, 0], order_g[:, 1]
        d1 = min_d_by_g[np.arange(w), best_i]
        d2_val = min_d_by_g[np.arange(w), sec_i]
        labels = np.full(w, -1, dtype=np.int32)
        within = d1 <= float(tau)
        ambig = within & (d2_val <= float(tau)) & ((d2_val - d1) < float(same_pixel_tol))
        clean = within & ~ambig
        labels[ambig] = -2
        labels[clean] = uniq_gids[best_i[clean]]
        clean_pos = np.flatnonzero(labels >= 0)
        if len(clean_pos) < 2:
            continue
        clean_gids = np.unique(labels[clean_pos])
        if len(clean_gids) < 2:
            continue
        mean_xs = [float(xs[labels == g].mean()) for g in clean_gids]
        if max(mean_xs) - min(mean_xs) < float(same_pixel_tol):
            continue
        nearest_idx = np.abs(np.arange(w)[:, None] - clean_pos[None, :]).argmin(axis=1)
        filled = labels[clean_pos][nearest_idx]
        cuts = np.flatnonzero(filled[1:] != filled[:-1]) + 1
        starts = np.concatenate([[0], cuts])
        ends = np.concatenate([cuts - 1, [w - 1]])
        if len(starts) < 2:
            continue
        segs = []
        for si, (pa, pb) in enumerate(zip(starts.tolist(), ends.tolist())):
            sx0, sx1 = x0 + pa, x0 + pb
            segs.append((sx0, sx1, -1 if si < len(starts) - 1 else 1, float(sx1) + 0.5 if si < len(starts) - 1 else float(sx0) - 0.5))
        replacements[idx] = segs
    if not replacements:
        return run_y, run_x0, run_x1, row_ptr, split_side, valley_x
    has_existing = split_side is not None and valley_x is not None
    ny_l, nx0_l, nx1_l, ns_l, nv_l = [], [], [], [], []
    for idx in range(n_runs):
        y = int(run_y[idx])
        if idx in replacements:
            for sx0, sx1, side, vx in replacements[idx]:
                ny_l.append(y); nx0_l.append(sx0); nx1_l.append(sx1); ns_l.append(side); nv_l.append(vx)
        else:
            ny_l.append(y); nx0_l.append(int(run_x0[idx])); nx1_l.append(int(run_x1[idx]))
            ns_l.append(int(split_side[idx]) if has_existing else 0)
            nv_l.append(float(valley_x[idx]) if has_existing else -1.0)
    ny = np.asarray(ny_l, dtype=np.int32)
    counts = np.bincount(ny - y_min, minlength=H_sub)
    new_rp = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    return ny, np.asarray(nx0_l, dtype=np.int32), np.asarray(nx1_l, dtype=np.int32), new_rp, np.asarray(ns_l, dtype=np.int8), np.asarray(nv_l, dtype=np.float64)


def test_split_runs_by_gt_oracle_matches_bruteforce_reference():
    H, W = 180, 140
    fg = np.zeros((H, W), dtype=bool)
    # Crossing X-shape from y=10..80
    for y in range(10, 81):
        x_a = int(round(30 + (y - 10) * 0.5))
        x_b = int(round(65 - (y - 10) * 0.5))
        fg[y, max(0, x_a - 2):min(W, x_a + 3)] = True
        fg[y, max(0, x_b - 2):min(W, x_b + 3)] = True
    # Near-crossing parallel pair dx=4 (within merged wide run)
    fg[90:130, 80:91] = True
    # Shared stem dx=0.5 < 1.5
    fg[135:165, 98:103] = True
    # Isolated curve
    fg[20:160, 120:124] = True

    gt = [
        _line_poly(30.0, 65.0, 10.0, 80.0, 71),
        _line_poly(65.0, 30.0, 10.0, 80.0, 71),
        _line_poly(82.0, 82.0, 90.0, 129.0, 40) + [None] + _line_poly(100.0, 100.0, 135.0, 164.0, 30),
        _line_poly(88.0, 88.0, 90.0, 129.0, 40) + [None] + _line_poly(100.5, 100.5, 135.0, 164.0, 30),
        _line_poly(122.0, 122.0, 20.0, 159.0, 140),
    ]
    gt_s = json.dumps(gt)
    run_y, run_x0, run_x1, row_ptr, y_min, H_sub = _extract_runs(fg)

    for use_existing in (False, True):
        in_side = np.ones(len(run_y), dtype=np.int8) if use_existing else None
        in_vx = np.full(len(run_y), 5.0, dtype=np.float64) if use_existing else None
        got = split_runs_by_gt_oracle(
            run_y, run_x0, run_x1, row_ptr, y_min, H_sub, gt_s, split_side=in_side, valley_x=in_vx, tau=4.0, same_pixel_tol=1.5
        )
        ref = _bruteforce_split_runs_ref(
            run_y, run_x0, run_x1, row_ptr, y_min, H_sub, gt_s, split_side=in_side, valley_x=in_vx, tau=4.0, same_pixel_tol=1.5
        )
        for a, b in zip(got, ref):
            assert np.array_equal(a, b)


def test_split_runs_by_gt_oracle_speed_100k_runs():
    import time

    H_sub = 25000
    n_runs = 100000
    ys = np.repeat(np.arange(H_sub, dtype=np.int32), 4)
    x0s = np.tile(np.array([10, 40, 80, 120], dtype=np.int32), H_sub)
    x1s = x0s + np.tile(np.array([5, 12, 5, 5], dtype=np.int32), H_sub)
    row_ptr = np.arange(0, n_runs + 1, 4, dtype=np.int32)
    gt = [
        _line_poly(30.0, 60.0, 0.0, 12500.0, 1251) + _line_poly(60.0, 30.0, 12500.0, float(H_sub - 1), 1251),
        _line_poly(60.0, 30.0, 0.0, 12500.0, 1251) + _line_poly(30.0, 60.0, 12500.0, float(H_sub - 1), 1251),
        _line_poly(82.0, 82.0, 0.0, float(H_sub - 1), 2501),
        _line_poly(122.0, 122.0, 0.0, float(H_sub - 1), 2501),
    ]
    t0 = time.perf_counter()
    ny, nx0, nx1, new_rp, nside, nvx = split_runs_by_gt_oracle(
        ys, x0s, x1s, row_ptr, 0, H_sub, json.dumps(gt), tau=4.0, same_pixel_tol=1.5
    )
    dt = time.perf_counter() - t0
    assert len(ny) > n_runs
    assert dt < 6.0, f"100k-run split_runs_by_gt_oracle took {dt:.3f}s (expected < 6.0s)"
