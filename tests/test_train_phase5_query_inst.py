"""CPU-only tests for `scripts/train_phase5_query_inst.py` (no torch required)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_phase5_query_inst import (
    _curve_y_counts,
    _select_overfit_samples,
    build_window_index,
    collect_wells,
)


def _well(wid: str, width: int, height: int, n_curves: int) -> dict:
    curves = []
    for k in range(n_curves):
        x0 = 30.0 + 40.0 * k
        pts = [[x0, float(y)] for y in range(0, height, 8)]
        curves.append(pts)
    return {
        "wid": wid,
        "batch": "b01",
        "path": f"/tmp/{wid}.tif",
        "curves": json.dumps(curves),
        "zone": json.dumps([[0.0, 0.0, float(width), float(height)]]),
        "width": int(width),
        "height": int(height),
    }


def test_collect_wells_rejects_b11_and_b12() -> None:
    for bad in ("b11", "b12", "b01,b11"):
        with pytest.raises(ValueError):
            collect_wells("/nonexistent", tuple(bad.split(",")))


def test_curve_y_counts_counts_curves_per_band() -> None:
    parsed = [
        [np.array([[10.0, 0.0], [10.0, 100.0]])],
        [np.array([[20.0, 500.0], [20.0, 900.0]])],
        [np.array([[30.0, 1500.0], [30.0, 1700.0]])],
    ]
    assert _curve_y_counts(parsed, 0, 1600) == 3  # third curve starts at y=1500 inside the window
    assert _curve_y_counts(parsed, 1600, 3200) == 1
    assert _curve_y_counts(parsed, 3200, 4800) == 0


def test_build_window_index_weights_and_cache(tmp_path: Path) -> None:
    wells = [_well("w1", 200, 3300, 2), _well("w2", 200, 1000, 5)]
    idx = build_window_index(wells, tmp_path)
    assert idx["n_windows"] == 4  # 3 windows on the tall well + 1 on the small one
    assert idx["n_wells"] == 2
    assert len(idx["weights"]) == idx["n_windows"]
    assert max(idx["n_curves"]) == 5
    assert all(w >= 1.0 for w in idx["weights"])

    cache = tmp_path / "phase5_window_index.json"
    assert cache.is_file()
    again = build_window_index(wells, tmp_path)
    assert again["n_windows"] == idx["n_windows"]

    subset = build_window_index(wells, tmp_path, max_wells=1)
    assert subset["n_windows"] == 3  # tall well only
    full_again = build_window_index(wells, tmp_path, max_wells=0)
    assert full_again["n_windows"] == 4


def test_select_overfit_samples_prefers_many_curves(tmp_path: Path) -> None:
    wells = [_well("w1", 200, 3300, 1), _well("w2", 200, 3300, 6)]
    idx = build_window_index(wells, tmp_path)
    picks = _select_overfit_samples(wells, idx, 3)
    assert len(picks) == 3
    assert picks[0][0]["wid"] == "w2"
    assert all(isinstance(p[1], int) and isinstance(p[2], int) for p in picks)
