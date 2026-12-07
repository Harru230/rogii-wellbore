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
