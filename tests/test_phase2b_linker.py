"""Unit tests for Phase 2b 2D ridge suppression and Linker v8 (prob-bridge & wrap-around jump)."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
P2B_PATH = ROOT / "scripts" / "kaggle_phase2b_b12_ablation.py"


def _load_p2b():
    spec = importlib.util.spec_from_file_location("kaggle_phase2b_b12_ablation", P2B_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase2b_parses_cleanly():
    ast.parse(P2B_PATH.read_text(encoding="utf-8"), filename=str(P2B_PATH))


def test_ridge_suppress_thins_vertical_stroke_and_keeps_horizontal_jump():
    mod = _load_p2b()
    H, W = 220, 320
    yy, xx = np.mgrid[0:H, 0:W]
    # Vertical broad stroke centered at x=60 (sigma=2.0 -> 6-7px wide above thr)
    vert_p = 230.0 * np.exp(-0.5 * ((xx - 60.0) / 2.0) ** 2) * ((yy >= 10) & (yy <= 200))
    # Faint 200px horizontal wrap jump at y=110 with peak ~130
    horz_p = 130.0 * np.exp(-0.5 * ((yy - 110.0) / 1.4) ** 2) * ((xx >= 60) & (xx <= 260))
    prob_u8 = np.clip(np.rint(np.maximum(vert_p, horz_p)), 0, 255).astype(np.uint8)

    thinned = mod.ridge_suppress_prob_u8(prob_u8)
    assert thinned.dtype == np.uint8

    # Vertical stroke at y=50 should be <=3px wide above 110/255 (down from 6-7px)
    row_50_w = int((thinned[50, 50:70] >= 110).sum())
    assert 1 <= row_50_w <= 3, f"Expected thinned width in [1, 3], got {row_50_w}"

    # Horizontal jump along x=100..220 at y=110 must stay preserved above 100
    assert int((thinned[110, 100:220] >= 100).sum()) >= 100


def test_linker_v8_bridges_diagonal_prob_dip_continuously():
    mod = _load_p2b()
    H, W = 420, 420
    prob_u8 = np.zeros((H, W), dtype=np.uint8)
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    # Top segment y=20..180 drifting right (vx=+1.0) from x=30 to x=190 (arc ~226 px > min_track_len=120)
    for y in range(20, 181):
        x = 30 + (y - 20)
        prob_u8[y, x - 1:x + 2] = 220
        img[y, x - 1:x + 2] = (20, 40, 200)

    # Bottom segment y=210..370 drifting right from x=220 to x=380 (dx=30 at gap=30 > 20 + 0.08*30=22.4 -> v7 rejects)
    for y in range(210, 371):
        x = 220 + (y - 210)
        prob_u8[y, x - 1:x + 2] = 220
        img[y, x - 1:x + 2] = (20, 40, 200)

    # Faint continuous probability bridge (prob=50/255 < lo=0.42=107, >= 0.04 and mean >= 0.14)
    for k in range(1, 30):
        yb = 180 + k
        xb = 190 + k
        prob_u8[yb, xb - 1:xb + 2] = 50

    fg = mod.hysteresis_mask(prob_u8, hi_thr=0.65, lo_thr=0.42)
    sc_v7 = mod._extract_reeb_core(fg, image=img, prob_u8=prob_u8, linker_mode="v7")
    sc_v8 = mod._extract_reeb_core(fg, image=img, prob_u8=prob_u8, linker_mode="v8")

    # v7 sees 2 separate pieces because dx=30 > 20 + 0.08*30
    assert len(sc_v7) == 2
    # v8 bridges them into 1 continuous polyline WITHOUT None!
    assert len(sc_v8) == 1
    assert None not in sc_v8[0][2]


def test_linker_v8_connects_wraparound_jump_across_null():
    mod = _load_p2b()
    H, W = 420, 1000
    prob_u8 = np.zeros((H, W), dtype=np.uint8)
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    # Top vertical segment y=20..180 at x=900 (green curve, arc=160 px > min_track_len=120)
    for y in range(20, 181):
        prob_u8[y, 899:902] = 230
        img[y, 899:902] = (20, 180, 40)

    # Horizontal wrap-around jump from x=900 back to x=100 at y=180..185 (dark scan ink + faint prob=35)
    for k in range(1, 800):
        t = k / 800.0
        xj = int(round(900.0 * (1.0 - t) + 100.0 * t))
        yj = int(round(180.0 * (1.0 - t) + 185.0 * t))
        prob_u8[yj, xj] = 35
        img[yj, xj] = (30, 175, 45)

    # Wrapped continuation at x=100, y=186..350 (matching green color, arc=164 px > 120)
    for y in range(186, 351):
        prob_u8[y, 99:102] = 230
        img[y, 99:102] = (20, 180, 40)

    fg = mod.hysteresis_mask(prob_u8, hi_thr=0.65, lo_thr=0.42)
    sc_v7 = mod._extract_reeb_core(fg, image=img, prob_u8=prob_u8, linker_mode="v7")
    sc_v8 = mod._extract_reeb_core(fg, image=img, prob_u8=prob_u8, linker_mode="v8")

    # v7 splits at dx=800
    assert len(sc_v7) == 2
    # v8 merges both segments into 1 curve with a clean None wrap separator!
    assert len(sc_v8) == 1
    assert None in sc_v8[0][2]


def test_spurious_windowed_multi_matches_single():
    mod = _load_p2b()
    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    img[20:201, 179:182] = (20, 20, 20)  # unannotated dark ink line
    zones = np.array([[0.0, 0.0, 300.0, 300.0]], dtype=np.float64)
    gt = [[[50, 20], [50, 220]]]
    pred_a = [[[50, 20], [50, 120]], [[50, 130], [50, 220]], [[180, 20], [180, 180], [194, 200]]]
    pred_b = [[[50, 20], [50, 220]]]

    multi = mod.analyze_spurious_windowed_multi_well(gt, {"a": pred_a, "b": pred_b}, zones, img)
    single_a = mod.analyze_spurious_windowed_single_well(gt, pred_a, zones, img)
    single_b = mod.analyze_spurious_windowed_single_well(gt, pred_b, zones, img)

    assert multi["a"] == single_a
    assert multi["b"] == single_b
    assert multi["b"]["n_matched_win"] == 1
    assert multi["a"]["unannotated_ink"] == 1
