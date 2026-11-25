"""Unit tests for Curve-PQ metric (pure Python + compiled Rust kernel parity & edge cases)."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest

from src import curve_pq


def _make_df(rows):
    return pd.DataFrame(rows)


def test_python_vs_rust_exact_parity():
    """Verify compiled Rust kernel (`metric_native.rs`) matches pure-Python Curve-PQ to 1e-10."""
    zone = [[50.0, 0.0, 450.0, 3200.0]]
    gt_curves = [
        [[100, 20], [120, 1500], [110, 3100]],
        [[250, 50], [260, 800], None, [262, 950], [255, 2900]],
    ]
    # Prediction: curve 0 slightly shifted by 2 px (< TAU=4 px -> F=1.0), curve 1 broken into 2 pieces + 1 spurious
    pred_curves = [
        [[102, 20], [122, 1500], [112, 3100]],
        [[251, 50], [261, 800]],
        [[263, 950], [256, 2900]],
        [[380, 100], [385, 1400]],  # spurious inside zone!
        [[520, 100], [525, 1400]],  # outside zone -> MUST be ignored!
    ]
    sol = _make_df([{
        "id": "w01",
        "curves": json.dumps(gt_curves, separators=(",", ":")),
        "zone": json.dumps(zone, separators=(",", ":")),
    }])
    sub = _make_df([{
        "id": "w01",
        "curves": json.dumps(pred_curves, separators=(",", ":")),
    }])

    s_py = curve_pq.score(sol, sub, "id", n_jobs=1, use_native=False)
    s_rs = curve_pq.score(sol, sub, "id", n_jobs=1, use_native=True)
    assert np.isclose(s_py, s_rs, atol=1e-9), f"Mismatch: py={s_py}, rs={s_rs}"

    # Verify prediction outside zone [520..525] had zero effect
    sub_no_outside = _make_df([{
        "id": "w01",
        "curves": json.dumps(pred_curves[:-1], separators=(",", ":")),
    }])
    assert np.isclose(s_py, curve_pq.score(sol, sub_no_outside, "id", n_jobs=1, use_native=False), atol=1e-12)


def test_junction_merging_penalty_math():
    """Verify mathematically how merging 2 crossing GT curves of equal length hurts 1:1 Hungarian Curve-PQ."""
    zone = [[0.0, 0.0, 500.0, 1600.0]]
    g1 = [[100, 100], [300, 1500]]
    g2 = [[300, 100], [100, 1500]]
    # Merged prediction containing both curves separated by `None` (exactly what baseline `curves_from_mask` outputs!)
    p_merged = [[[100, 100], [300, 1500], None, [300, 100], [100, 1500]]]

    sol = _make_df([{"id": "w_cross", "curves": json.dumps([g1, g2]), "zone": json.dumps(zone)}])
    sub_merged = _make_df([{"id": "w_cross", "curves": json.dumps(p_merged)}])
    sub_split = _make_df([{"id": "w_cross", "curves": json.dumps([g1, g2])}])

    s_merged = curve_pq.score(sol, sub_merged, "id", n_jobs=1)
    s_split = curve_pq.score(sol, sub_split, "id", n_jobs=1)
    assert np.isclose(s_split, 1.0, atol=1e-6)
    # 1 merged curve matches at most 1 GT curve with recall=1.0, precision~0.50 -> F~0.667, missed=1 -> S ~ 0.667 / 1.5 = 0.444
    assert 0.43 < s_merged < 0.47, f"Expected ~0.444 on 2 merged crossing curves, got {s_merged}"


def test_min_len_50px_dropping():
    """Segments shorter than MIN_LEN=50 px inside the zone are dropped."""
    zone = [[0.0, 0.0, 500.0, 1600.0]]
    gt = [[[100, 100], [100, 500]]]  # 400 px long
    # Spurious fragment of 35 px (< 50 px) should be dropped and NOT penalize score!
    pred = [[[100, 100], [100, 500]], [[250, 200], [250, 235]]]
    sol = _make_df([{"id": "w_min", "curves": json.dumps(gt), "zone": json.dumps(zone)}])
    sub = _make_df([{"id": "w_min", "curves": json.dumps(pred)}])
    assert np.isclose(curve_pq.score(sol, sub, "id", n_jobs=1), 1.0, atol=1e-6)


def test_submission_limits_validation():
    """Exceeding MAX_CURVES=300 raises ParticipantVisibleError."""
    sol = _make_df([{"id": "w_lim", "curves": "[[[10,10],[10,200]]]", "zone": "[[0,0,500,1600]]"}])
    too_many = [[[10, 10], [10, 100]] for _ in range(301)]
    sub = _make_df([{"id": "w_lim", "curves": json.dumps(too_many)}])
    with pytest.raises(curve_pq.ParticipantVisibleError):
        curve_pq.score(sol, sub, "id", n_jobs=1)
