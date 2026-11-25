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
