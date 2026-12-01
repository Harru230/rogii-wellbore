"""Unit tests for Phase 3b `Reeb v9` improvements (Bug A/B/C/D + integer Slot Recycling)."""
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
P3B_PATH = ROOT / "scripts" / "kaggle_phase3b_reeb_v9_png.py"


def _load_p3b():
    spec = importlib.util.spec_from_file_location("kaggle_phase3b_reeb_v9_png", P3B_PATH)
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


def test_p3b_parses_cleanly():
    ast.parse(P3B_PATH.read_text(encoding="utf-8"), filename=str(P3B_PATH))


def test_v9a_shallow_crossing_unswapped():
    p3b = _load_p3b()
    H, W = 320, 400
    fg = np.zeros((H, W), dtype=np.uint8)
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    # Two curved shallow same-color X-crossing lines with a thick ~40-row crossing wedge
    ys = np.arange(20, 260, dtype=np.float64)
    pts_a = np.column_stack([120.0 + 0.35 * (ys - 20.0) + 6.0 * np.sin((ys - 20.0) / 40.0), ys])
    pts_b = np.column_stack([210.0 - 0.35 * (ys - 20.0) - 6.0 * np.sin((ys - 20.0) / 40.0), ys])
    for pts in (pts_a, pts_b):
        arr_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(fg, [arr_i], False, 255, thickness=4)
        cv2.polylines(img, [arr_i], False, (30, 30, 30), thickness=4)

    out_v9a = p3b.extract_reeb_v9(fg > 0, image=img, preset="V9a_midpoint_ols")
    assert len(out_v9a) == 2
    pq = _score_single_well([pts_a.tolist(), pts_b.tolist()], out_v9a, W=W, H=H)
    assert pq >= 0.96, f"Expected V9a shallow crossing PQ >= 0.96, got {pq:.4f}"


def test_v9b1_shared_stem_color_preserving_clones():
    p3b = _load_p3b()
    H, W = 900, 400
    fg = np.zeros((H, W), dtype=np.uint8)
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    # Red branch (top-left -> merge at y=150 -> curved 500-row stem y=150..650 -> bot-left)
    # Blue branch (top-right -> same curved stem -> bot-right)
    y_top = np.arange(20, 151, dtype=np.float64)
    y_stem = np.arange(150, 651, dtype=np.float64)
    y_bot = np.arange(650, 820, dtype=np.float64)

    x_stem = 200.0 + 35.0 * np.sin((y_stem - 150.0) / 110.0)
    red_top = np.column_stack([200.0 - 0.55 * (150.0 - y_top), y_top])
    blue_top = np.column_stack([200.0 + 0.55 * (150.0 - y_top), y_top])
    stem_pts = np.column_stack([x_stem, y_stem])
    red_bot = np.column_stack([x_stem[-1] - 0.55 * (y_bot - 650.0), y_bot])
    blue_bot = np.column_stack([x_stem[-1] + 0.55 * (y_bot - 650.0), y_bot])

    gt_red = np.vstack([red_top, stem_pts[1:-1], red_bot])
    gt_blue = np.vstack([blue_top, stem_pts[1:-1], blue_bot])

    # Paint stem first in neutral dark, then top/bot distinct red vs blue branches
    for pts, col in (
        (stem_pts, (60, 60, 60)),
        (red_top, (220, 20, 20)),
        (red_bot, (220, 20, 20)),
        (blue_top, (20, 20, 220)),
        (blue_bot, (20, 20, 220)),
    ):
        arr_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(fg, [arr_i], False, 255, thickness=3)
        cv2.polylines(img, [arr_i], False, col, thickness=3)

    out_b1 = p3b.extract_reeb_v9(fg > 0, image=img, preset="V9b1_stem_bal")
    assert len(out_b1) == 2, f"Expected 2 duplicated full curves, got {len(out_b1)}"
    for c in out_b1:
        ys = [pt[1] for pt in c if pt is not None]
        assert min(ys) <= 30 and max(ys) >= 810, "Cloned stem curve missing end-to-end extent"
    pq = _score_single_well([gt_red.tolist(), gt_blue.tolist()], out_b1, W=W, H=H)
    assert pq >= 0.96, f"Expected V9b1 color-preserving curved stem PQ >= 0.96, got {pq:.4f}"


def test_v9b2_unbalanced_y_merge_and_tick_guard():
    p3b = _load_p3b()
    H, W = 1350, 400

    # Case 1: Two substantial 300-row branches merge into a 900-row shared stem
    fg1 = np.zeros((H, W), dtype=np.uint8)
    img1 = np.full((H, W, 3), 255, dtype=np.uint8)
    y_br = np.arange(20, 321, dtype=np.float64)
    y_st = np.arange(320, 1221, dtype=np.float64)
    x_st = 200.0 + 25.0 * np.sin((y_st - 320.0) / 140.0)
    br_a = np.column_stack([200.0 - 0.15 * (320.0 - y_br), y_br])
    br_b = np.column_stack([200.0 + 0.15 * (320.0 - y_br), y_br])
    stem = np.column_stack([x_st, y_st])
    gt1 = np.vstack([br_a, stem[1:]])
    gt2 = np.vstack([br_b, stem[1:]])
    for pts in (br_a, br_b, stem):
        arr_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(fg1, [arr_i], False, 255, thickness=3)
        cv2.polylines(img1, [arr_i], False, (40, 40, 40), thickness=3)

    out_y = p3b.extract_reeb_v9(fg1 > 0, image=img1, preset="V9b2_stem_full_I4")
    pq_y = _score_single_well([gt1.tolist(), gt2.tolist()], out_y, W=W, H=H)
    assert len(out_y) == 2 and pq_y >= 0.96, f"Expected 2 Y-merged curves (PQ>=0.96), got n={len(out_y)}, PQ={pq_y:.4f}"

    # Case 2: 20-row short tick touching a 900-row main curve must NOT duplicate
    fg2 = np.zeros((H, W), dtype=np.uint8)
    img2 = np.full((H, W, 3), 255, dtype=np.uint8)
    y_main = np.arange(100, 1200, dtype=np.float64)
    main_pts = np.column_stack([200.0 + 15.0 * np.sin(y_main / 120.0), y_main])
    y_tick = np.arange(300, 321, dtype=np.float64)
    idx_m = int(np.searchsorted(y_main, 320.0))
    tick_pts = np.column_stack([main_pts[idx_m, 0] - 0.4 * (320.0 - y_tick), y_tick])
    for pts in (main_pts, tick_pts):
        arr_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(fg2, [arr_i], False, 255, thickness=3)
        cv2.polylines(img2, [arr_i], False, (40, 40, 40), thickness=3)

    out_tick = p3b.extract_reeb_v9(fg2 > 0, image=img2, preset="V9b2_stem_full_I4")
    assert len(out_tick) == 1, f"Short 20px tick triggered spurious stem duplication: {len(out_tick)}"


def test_v9c2_wrap_around_straight_chord_and_v9d_slot_pack():
    p3b = _load_p3b()
    H, W = 2000, 1600
    fg = np.zeros((H, W), dtype=np.uint8)
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    # Curve moves right x: 1200->1500 over y: 100..300, wraps to x=100, y=304, continues x: 100->400 over y: 304..504
    y1 = np.arange(100, 301, dtype=np.float64)
    seg1 = np.column_stack([1200.0 + 1.5 * (y1 - 100.0), y1])
    y2 = np.arange(304, 505, dtype=np.float64)
    seg2 = np.column_stack([100.0 + 1.5 * (y2 - 304.0), y2])

    for pts in (seg1, seg2):
        arr_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(fg, [arr_i], False, 255, thickness=3)
        cv2.polylines(img, [arr_i], False, (20, 120, 20), thickness=3)

    out_c2 = p3b.extract_reeb_v9(fg > 0, image=img, preset="V9c2_wrap_chord")
    assert len(out_c2) == 1, f"Expected wrap legs joined into 1 curve, got {len(out_c2)}"
    assert None not in out_c2[0], "V9c2_wrap_chord must NOT insert None on wrap jump"

    # Integer Slot Recycling check across y=1600 boundary with eps_y=0.6
    test_curves = [[[100.4, 1500.2], [100.4, 1700.8], None, [500.2, 1620.1], [500.2, 1800.9]]]
    packed, n_sl = p3b.slice_and_pack_window_slots(test_curves, eps_y=0.6, round_decimals=0)
    assert n_sl >= 1
    win_k1_ys = []
    cur_part = []
    for pt in packed[0] + [None]:
        if pt is None:
            if cur_part and all(p[1] >= 1600 for p in cur_part):
                win_k1_ys.extend(p[1] for p in cur_part)
            cur_part = []
        else:
            assert isinstance(pt[0], int) and isinstance(pt[1], int)
            cur_part.append(pt)
    if win_k1_ys:
        assert min(win_k1_ys) >= 1601, f"Window k=1 rounded onto boundary y<=1600: {min(win_k1_ys)}"
