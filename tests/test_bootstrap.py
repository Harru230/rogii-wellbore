"""Unit tests for Solar-protocol well-level bootstrap and non-truncated Oracle helpers."""
from __future__ import annotations

import numpy as np

from oracle import break_at_jumping_lines, break_at_null_gaps, jumps_as_null_gaps
from src.bootstrap import bootstrap_mean, paired_bootstrap


def test_paired_bootstrap_detects_consistent_gain():
    ref = {f"w{i}": 0.65 + 0.01 * (i % 5) for i in range(30)}
    cand = {k: v + 0.08 for k, v in ref.items()}
    bm = bootstrap_mean(ref)
    assert bm["n_wells"] == 30
    assert abs(bm["mean"] - 0.67) < 1e-6
    pb = paired_bootstrap(ref, cand)
    assert pb["n_wells"] == 30
    assert abs(pb["delta"] - 0.08) < 1e-9
    assert pb["p_better"] == 1.0


def test_break_null_sorts_long_curves_ahead_of_short_dashes():
    # 350 tiny 5px dashes + 1 long 1000px real curve -> real curve must NOT be dropped by MAX_CURVES=300!
    dashes = [[[10, y * 10], [10, y * 10 + 5]] for y in range(350)]
    dashed_curve = []
    for i, d in enumerate(dashes):
        if i > 0:
            dashed_curve.append(None)
        dashed_curve.extend(d)
    long_curve = [[200, 0], [200, 1000]]
    out = break_at_null_gaps([dashed_curve, long_curve])
    assert len(out) == 300
    assert out[0] == [[200, 0], [200, 1000]]


def test_jumps_as_null_vs_split_are_distinct():
    # Single curve with a 300px horizontal wrap-around step at y=500 -> y=505
    c = [[350, 100], [380, 500], [80, 505], [120, 900]]
    as_null, n_no_null, n_null = jumps_as_null_gaps([c], jump_dx=150.0, jump_dy=30.0)
    as_split = break_at_jumping_lines([c], jump_dx=150.0, jump_dy=30.0)
    assert n_no_null == 1 and n_null == 0
    assert len(as_null) == 1  # remains ONE curve with a `None` separator
    assert None in as_null[0]
    assert len(as_split) == 2  # becomes TWO separate curves


def test_sparse_bipartite_matching_equals_global_hungarian():
    from scipy.optimize import linear_sum_assignment
    from src.tracker import INF, _solve_sparse_bipartite_matching

    rng = np.random.default_rng(42)
    n_r, n_c, max_cost = 40, 40, 28.0
    triples = []
    dense = np.full((n_r, n_c), INF, dtype=np.float64)
    # Create 5 independent local crossing clusters
    for cl in range(5):
        base = cl * 8
        for _ in range(18):
            i = int(base + rng.integers(0, 8))
            j = int(base + rng.integers(0, 8))
            w = float(rng.uniform(2.0, 35.0))
            if w < max_cost:
                triples.append((i, j, w))
            if w < dense[i, j]:
                dense[i, j] = w

    slack = np.full((n_r, n_r), INF, dtype=np.float64)
    np.fill_diagonal(slack, max_cost)
    ri, ci = linear_sum_assignment(np.hstack([dense, slack]))
    expected = {int(r): int(c) for r, c in zip(ri, ci) if c < n_c and dense[r, c] < max_cost}

    got_next, _ = _solve_sparse_bipartite_matching(n_r, n_c, triples, max_cost=max_cost)
    assert got_next == expected


def test_gaussian_centerline_and_junction_targets():
    from src.dataset import build_crop_targets

    c1 = [[100, 20], [100, 180]]
    c2 = [[20, 100], [180, 100]]
    zone = [[10, 10, 190, 190]]
    tg, zm = build_crop_targets([c1, c2], zone, x0=0, y0=0, crop_w=200, crop_h=200, gaussian_sigma=1.5)
    assert tg.shape == (4, 200, 200)
    assert zm.shape == (1, 200, 200)
    # Exact centerline pixel has peak 1.0; 2px away has smooth decay `exp(-2 / 2.25) ~ 0.41`
    assert abs(float(tg[0, 50, 100]) - 1.0) < 1e-5
    assert 0.30 < float(tg[0, 50, 102]) < 0.55
    # Crossing at (100, 100) has junction peak 1.0; outside zone (5, 5) is strictly masked to 0
    assert abs(float(tg[1, 100, 100]) - 1.0) < 1e-5
    assert float(zm[0, 5, 5]) == 0.0


def test_cap_part_length_splits_overlong_curve():
    from src import curve_pq
    from src.tracker import cap_part_length

    # ~2,550,000 px continuous zig-zag polyline within valid coordinate bounds (< MAX_COORD=1M)
    poly = [[100 if i % 2 == 0 else 1600, i * 2] for i in range(1701)]
    capped = cap_part_length(poly, max_len=1_500_000.0)
    assert None in capped
    # Every `None`-separated continuous sub-part has <= 1,500,000 px and passes official validation
    parsed = curve_pq._parse_curves([capped], curve_pq.ParticipantVisibleError, "overlong_test")
    assert len(parsed) == 1 and len(parsed[0]) == 2
    for arr in parsed[0]:
        seg_len = float(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1])).sum())
        assert seg_len <= 1_500_000.0
