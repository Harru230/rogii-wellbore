"""Unit tests for Phase 3b2 Post-Stitch Host-Stem Bridge (`S2`) and Window-Bounded Graft (`S3`)."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import curve_pq

ROOT = Path(__file__).resolve().parents[1]
P3B2_PATH = ROOT / "scripts" / "kaggle_phase3b2_poststitch_graft_png.py"


def _load_p3b2():
    spec = importlib.util.spec_from_file_location("kaggle_phase3b2_poststitch_graft_png", P3B2_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _score_single_well(gt_curves: list, pred_curves: list, W: int, H: int) -> float:
    sol = pd.DataFrame({
        "id": ["synth"],
        "curves": [json.dumps(gt_curves)],
        "zone": [json.dumps([[0.0, 0.0, float(W), float(H)]])],
        "Usage": ["Public"],
    })
    sub = pd.DataFrame({"id": ["synth"], "curves": [json.dumps(pred_curves)]})
    return float(curve_pq.score(sol, sub, "id"))


def test_p3b2_parses_cleanly():
    ast.parse(P3B2_PATH.read_text(encoding="utf-8"), filename=str(P3B2_PATH))


def test_s2_multi_crossing_host_stem_bridge():
    p3b2 = _load_p3b2()
    H, W = 3100, 700
    fg = np.zeros((H, W), dtype=np.uint8)
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    # Curved host stem (y=50..2950) with >1200-row inter-crossing arc so Pass 2 cannot bridge it
    y_host = np.arange(50, 2951, dtype=np.float64)
    host_pts = np.column_stack([350.0 + 110.0 * np.sin((y_host - 50.0) / 420.0), y_host])

    # Red curve merges onto host at y=250, rides 2,400 rows across 2 crossings, splits at y=2650
    y_rt = np.arange(50, 251, dtype=np.float64)
    red_top = np.column_stack([host_pts[200, 0] - 0.55 * (250.0 - y_rt), y_rt])
    y_rb = np.arange(2650, 2951, dtype=np.float64)
    red_bot = np.column_stack([host_pts[2600, 0] + 0.55 * (y_rb - 2650.0), y_rb])
    red_gt = np.vstack([red_top, host_pts[201:2600], red_bot])

    # Two diagonal crossings at y=600 and y=2000 (1,400-row middle arc > max_stem_h=1200)
    y_c1 = np.arange(480, 721, dtype=np.float64)
    cross1 = np.column_stack([host_pts[550, 0] + 0.75 * (y_c1 - 600.0), y_c1])
    y_c2 = np.arange(1880, 2121, dtype=np.float64)
    cross2 = np.column_stack([host_pts[1950, 0] - 0.75 * (y_c2 - 2000.0), y_c2])

    for pts, col in (
        (host_pts, (50, 50, 50)),
        (red_top, (65, 50, 50)),
        (red_bot, (65, 50, 50)),
        (cross1, (20, 160, 20)),
        (cross2, (20, 40, 190)),
    ):
        arr_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(fg, [arr_i], False, 255, thickness=3)
        cv2.polylines(img, [arr_i], False, col, thickness=3)

    stages, _ = p3b2.extract_all_stages_p3b2(fg > 0, image=img)
    gt_list = [host_pts.tolist(), red_gt.tolist(), cross1.tolist(), cross2.tolist()]
    pq_s0 = _score_single_well(gt_list, stages["S0_v7_ref"], W=W, H=H)
    pq_s2 = _score_single_well(gt_list, stages["S2_host_bridge"], W=W, H=H)
    assert pq_s2 >= 0.96, f"Expected S2_host_bridge PQ >= 0.96, got {pq_s2:.4f} (S0={pq_s0:.4f})"
    assert pq_s2 > pq_s0 + 0.10, f"Expected S2 >> S0 on crossed 2400-row stem: S0={pq_s0:.4f}, S2={pq_s2:.4f}"


def test_s3_win_graft_multi_crossing_and_zero_window_leakage():
    p3b2 = _load_p3b2()
    H, W = 2500, 500
    fg = np.zeros((H, W), dtype=np.uint8)
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    # Curve A (host) spans y=50..2400
    y_a = np.arange(50, 2401, dtype=np.float64)
    curve_a = np.column_stack([250.0 + 10.0 * np.sin(y_a / 250.0), y_a])

    # Curve B (y=100..450) merges gently onto Curve A at y=450
    y_b = np.arange(100, 451, dtype=np.float64)
    idx_450 = int(y_b[-1] - 50.0)
    curve_b_top = np.column_stack([curve_a[idx_450, 0] - 0.16 * (450.0 - y_b), y_b])
    gt_b = np.vstack([curve_b_top, curve_a[idx_450 + 1:]])

    # Curve C crosses Curve A at y=480 (30 rows below merge -> defeats single-arc V9b2)
    y_c = np.arange(380, 581, dtype=np.float64)
    idx_480 = 480 - 50
    curve_c = np.column_stack([curve_a[idx_480, 0] + 0.8 * (y_c - 480.0), y_c])

    for pts, col in ((curve_a, (40, 40, 40)), (curve_b_top, (45, 40, 40)), (curve_c, (20, 150, 20))):
        arr_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(fg, [arr_i], False, 255, thickness=3)
        cv2.polylines(img, [arr_i], False, col, thickness=3)

    stages, _ = p3b2.extract_all_stages_p3b2(fg > 0, image=img)
    s3 = stages["S3_win_graft"]

    # Curve B started near x=194, y=100; find it and verify it reaches y=1500..1599 cleanly with ZERO y>=1600 leakage!
    b_matches = [c for c in s3 if min(pt[1] for pt in c if pt is not None) >= 85 and min(pt[1] for pt in c if pt is not None) <= 115 and abs(c[0][0] - curve_b_top[0, 0]) < 20.0]
    assert len(b_matches) == 1, f"Expected grafted Curve B, got {len(b_matches)} matches"
    ys_b = [pt[1] for pt in b_matches[0] if pt is not None]
    assert max(ys_b) >= 1580, f"Expected Curve B grafted down to ~1599, got max y={max(ys_b)}"
    assert max(ys_b) < 1600, f"S3_win_graft leaked across window boundary y>=1600: max y={max(ys_b)}"

    # Check window 0 [0, 1600] score improved massively over S0
    sol0 = pd.DataFrame({
        "id": ["w0"],
        "curves": [json.dumps([curve_a.tolist(), gt_b.tolist(), curve_c.tolist()])],
        "zone": [json.dumps([[0.0, 0.0, float(W), 1600.0]])],
        "Usage": ["Public"],
    })
    pq0_s0 = float(curve_pq.score(sol0, pd.DataFrame({"id": ["w0"], "curves": [json.dumps(stages["S0_v7_ref"])]}), "id"))
    pq0_s3 = float(curve_pq.score(sol0, pd.DataFrame({"id": ["w0"], "curves": [json.dumps(s3)]}), "id"))
    assert pq0_s3 >= 0.96 and pq0_s3 > pq0_s0 + 0.10, f"Expected win0 PQ >= 0.96 (S0={pq0_s0:.4f}, S3={pq0_s3:.4f})"


def test_s3_short_tick_guard():
    p3b2 = _load_p3b2()
    H, W = 1600, 400
    fg = np.zeros((H, W), dtype=np.uint8)
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    y_main = np.arange(50, 1550, dtype=np.float64)
    main_pts = np.column_stack([200.0 + 8.0 * np.sin(y_main / 180.0), y_main])
    y_tick = np.arange(375, 401, dtype=np.float64)
    tick_pts = np.column_stack([main_pts[350, 0] - 0.5 * (400.0 - y_tick), y_tick])

    for pts in (main_pts, tick_pts):
        arr_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(fg, [arr_i], False, 255, thickness=3)
        cv2.polylines(img, [arr_i], False, (40, 40, 40), thickness=3)

    stages, _ = p3b2.extract_all_stages_p3b2(fg > 0, image=img)
    assert len(stages["S3_win_graft"]) == 1, f"Short 25-row tick triggered graft: n={len(stages['S3_win_graft'])}"
