"""Unit tests comparing unmodified baseline `curves_from_mask` vs `curves_from_mask_v2` on crossing curves."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from src import curve_pq
from src.baseline_post import curves_from_mask, rasterize_curves
from src.tracker import curves_from_mask_v2


def test_tracker_v2_resolves_x_crossing_where_baseline_merges():
    """On two X-crossing curves, baseline merges them (~0.45 PQ), while `curves_from_mask_v2` separates them (>0.95 PQ)."""
    H, W = 1600, 500
    zone = [[20.0, 20.0, 480.0, 1580.0]]
    g1 = [[80, 60], [420, 1540]]
    g2 = [[420, 60], [80, 1540]]
    gt_curves = [g1, g2]

    for lw in (1, 5):
        mask, rgb = rasterize_curves(gt_curves, H, W, line_width=lw)
        white = np.full((H, W, 3), 255, dtype=np.uint8)

        pred_base = curves_from_mask(mask, white)
        pred_v2_gray = curves_from_mask_v2(mask, image=None)
        pred_v2_rgb = curves_from_mask_v2(mask, image=rgb)

        sol = pd.DataFrame([{"id": "x1", "curves": json.dumps(gt_curves), "zone": json.dumps(zone)}])
        s_base = curve_pq.score(sol, pd.DataFrame([{"id": "x1", "curves": json.dumps(pred_base)}]), "id", n_jobs=1)
        s_v2_gray = curve_pq.score(sol, pd.DataFrame([{"id": "x1", "curves": json.dumps(pred_v2_gray)}]), "id", n_jobs=1)
        s_v2_rgb = curve_pq.score(sol, pd.DataFrame([{"id": "x1", "curves": json.dumps(pred_v2_rgb)}]), "id", n_jobs=1)

        assert s_base < 0.50, f"Baseline should suffer merge penalty at width={lw}, got {s_base}"
        assert s_v2_gray > 0.95, f"Tracker v2 (gray) should separate crossing at width={lw}, got {s_v2_gray}"
        assert s_v2_rgb > 0.95, f"Tracker v2 (rgb) should separate crossing at width={lw}, got {s_v2_rgb}"
