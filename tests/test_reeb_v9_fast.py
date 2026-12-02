"""Unit tests for production-fast vectorized `src/reeb_v9_fast.py`."""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import curve_pq, reeb_v9_fast as rfast

ROOT = Path(__file__).resolve().parents[1]
P3C_PATH = ROOT / "scripts" / "kaggle_phase3c_reeb_v9_dev280.py"


def _load_p3c():
    spec = importlib.util.spec_from_file_location("kaggle_phase3c_reeb_v9_dev280", P3C_PATH)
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


def _build_complex_scene():
    H, W = 900, 760
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    prob_f = np.zeros((H, W), dtype=np.float64)

    # 1. Two tilted parallel sigma=1.6 ribbons merged in binary fg
    ys_p = np.arange(30, 381, dtype=np.float64)
    gt_p1 = np.column_stack([80.0 + 0.75 * (ys_p - 30.0), ys_p])
    gt_p2 = np.column_stack([85.4 + 0.75 * (ys_p - 30.0), ys_p])
    in_p = (yy >= 30.0) & (yy <= 380.0)
    x1_y = 80.0 + 0.75 * (yy - 30.0)
    x2_y = 85.4 + 0.75 * (yy - 30.0)
    prob_f += 0.92 * np.exp(-((xx - x1_y) ** 2) / (2.0 * 1.6 ** 2)) * in_p
    prob_f += 0.92 * np.exp(-((xx - x2_y) ** 2) / (2.0 * 1.6 ** 2)) * in_p

    # 2. Shared stem + crossing curve (exercises S2 + S3)
    y_h = np.arange(50, 860, dtype=np.float64)
    host = np.column_stack([460.0 + 18.0 * np.sin(y_h / 180.0), y_h])
    y_b = np.arange(140, 311, dtype=np.float64)
    br_top = np.column_stack([host[310 - 50, 0] - 0.18 * (310.0 - y_b), y_b])
    y_c = np.arange(280, 420, dtype=np.float64)
    cross = np.column_stack([host[350 - 50, 0] + 0.8 * (y_c - 350.0), y_c])

    # 3. prob-supported horizontal step jump (C1b)
    y_j1 = np.arange(480, 651, dtype=np.float64)
    j1 = np.column_stack([np.full_like(y_j1, 140.0), y_j1])
    y_j2 = np.arange(656, 851, dtype=np.float64)
    j2 = np.column_stack([np.full_like(y_j2, 620.0), y_j2])

    prob_u8 = np.clip(np.rint(np.clip(prob_f, 0.0, 0.99) * 255.0), 0, 255).astype(np.uint8)
    for pts, val, col in (
        (host, int(round(0.95 * 255)), (35, 35, 35)),
        (br_top, int(round(0.88 * 255)), (40, 35, 35)),
        (cross, int(round(0.95 * 255)), (25, 145, 25)),
        (j1, int(round(0.92 * 255)), (175, 30, 30)),
        (j2, int(round(0.92 * 255)), (175, 30, 30)),
    ):
        ai = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(prob_u8, [ai], False, val, thickness=3)
        cv2.polylines(img, [ai], False, col, thickness=3)
    for pts in (gt_p1, gt_p2):
        cv2.polylines(img, [np.rint(pts).astype(np.int32).reshape(-1, 1, 2)], False, (45, 45, 45), thickness=2)
    cv2.line(prob_u8, (140, 650), (620, 656), int(round(0.34 * 255)), thickness=2)
    return prob_u8, img


def test_fast_c4b_exact_parity_with_phase3c():
    p3c = _load_p3c()
    prob_u8, img = _build_complex_scene()

    fg_c = p3c.hysteresis_mask(prob_u8, 0.65, 0.42)
    scored_map_p3c, _ = p3c.extract_all_stages_p3c(fg_c, image=img, prob_u8=prob_u8)
    noslot_p3c = p3c.format_curves_at_conf(scored_map_p3c["C4b_noslot"], 0.74, linear_rank=True)
    full_p3c, _ = p3c.slice_and_pack_window_slots(noslot_p3c, eps_y=0.6, round_decimals=0)

    noslot_fast, _ = rfast.extract_c4b_curves(prob_u8, image=img, min_conf=0.74, enable_slot_pack=False)
    full_fast, _ = rfast.extract_c4b_curves(prob_u8, image=img, min_conf=0.74, enable_slot_pack=True)

    assert noslot_fast == noslot_p3c
    assert full_fast == full_p3c


def test_fast_c4b_speedup_on_large_well():
    p3c = _load_p3c()
    H, W = 4000, 1200
    prob_u8 = np.zeros((H, W), dtype=np.uint8)
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    ys = np.arange(40, H - 40, dtype=np.float64)
    for k in range(6):
        xs = 120.0 + k * 165.0 + 45.0 * np.sin(ys / (180.0 + 25.0 * k) + k)
        ai = np.rint(np.column_stack([xs, ys])).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(prob_u8, [ai], False, int(round(0.92 * 255)), thickness=3)
        cv2.polylines(img, [ai], False, (30 + 20 * k, 40, 180 - 20 * k), thickness=3)

    # Fair apples-to-apples timing of the single C4b extraction path (excluding C0/C3a)
    fg = p3c.hysteresis_mask(prob_u8, 0.65, 0.42)
    t_p3c0 = time.perf_counter()
    pmax3 = cv2.dilate(prob_u8, np.ones((3, 3), dtype=np.uint8))
    st_p = p3c.extract_prob_chain_state(
        fg, image=img, prob_u8=prob_u8,
        valley_cfg={"split_valleys": True, "min_prom": 0.08, "min_peak_p": 0.48, "max_valley_p": 0.86, "use_prob_centroid": True},
    )
    c1 = p3c._apply_wrap_or_prob_chord(st_p["chains"], image=img, prob_max3_u8=pmax3, allow_prob_chord=True)
    c2 = p3c._apply_s2_host_bridge(st_p, c1, image=img)
    c3 = p3c._apply_s3_win_graft(st_p, c2, image=img)
    curves_p3c = p3c.format_curves_at_conf(p3c.chains_to_scored_tracks(c3, use_orig_conf=True), 0.74, linear_rank=True)
    curves_p3c, _ = p3c.slice_and_pack_window_slots(curves_p3c, eps_y=0.6, round_decimals=0)
    dt_p3c = time.perf_counter() - t_p3c0

    t_fast0 = time.perf_counter()
    curves_fast, _ = rfast.extract_c4b_curves(prob_u8, image=img, min_conf=0.74, enable_slot_pack=True)
    dt_fast = time.perf_counter() - t_fast0

    assert curves_fast == curves_p3c
    assert dt_fast < dt_p3c, f"Expected vectorized reeb_v9_fast ({dt_fast*1000:.1f}ms) < Phase 3c ({dt_p3c*1000:.1f}ms)"


def test_v2_valley_sep_and_in_zone_integration():
    H, W = 380, 420
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    # Two ultra-close parallel vertical curves 4.3 px apart (d > TAU=4.0), unimodal sum under sigma=1.9
    ys = np.arange(30, 341, dtype=np.float64)
    gt1 = np.column_stack([np.full_like(ys, 120.0), ys])
    gt2 = np.column_stack([np.full_like(ys, 124.3), ys])
    in_y = (yy >= 30.0) & (yy <= 340.0)
    sigma = 1.9
    p1 = 0.90 * np.exp(-((xx - 120.0) ** 2) / (2.0 * sigma ** 2)) * in_y
    p2 = 0.90 * np.exp(-((xx - 124.3) ** 2) / (2.0 * sigma ** 2)) * in_y

    # Unannotated out-of-zone header curve at x=280
    hdr = np.column_stack([np.full_like(ys, 280.0), ys])
    p3 = 0.95 * np.exp(-((xx - 280.0) ** 2) / (2.0 * 1.4 ** 2)) * in_y

    prob_u8 = np.clip(np.rint(np.clip(p1 + p2 + p3, 0.0, 0.99) * 255.0), 0, 255).astype(np.uint8)
    valley_f = 0.90 * np.exp(-((xx - 122.15) ** 2) / (2.0 * 0.85 ** 2)) * in_y
    valley_u8 = np.clip(np.rint(valley_f * 255.0), 0, 255).astype(np.uint8)

    in_zone_u8 = np.full((H, W), 5, dtype=np.uint8)
    in_zone_u8[:, :200] = 250
    mult2_u8 = np.zeros((H, W), dtype=np.uint8)
    mult2_u8[30:341, 118:127] = 220

    # Without valley_u8 or in_zone_u8: parallel curves merge AND header curve leaks in
    curves_no_v2, _ = rfast.extract_c4b_curves(prob_u8, image=img, min_conf=0.74, enable_slot_pack=False)
    pq_no_v2 = _score_single_well([gt1.tolist(), gt2.tolist()], curves_no_v2, W=W, H=H)
    assert pq_no_v2 <= 0.60, f"Expected merged parallel + header leak without v2 channels, got {pq_no_v2:.4f}"

    # With v2 valley_u8 + in_zone_u8 + mult2_u8: clean 2-curve split + header suppressed + mult2 propagated
    curves_v2, meta = rfast.extract_c4b_curves(
        prob_u8,
        image=img,
        valley_u8=valley_u8,
        in_zone_u8=in_zone_u8,
        mult2_u8=mult2_u8,
        min_conf=0.74,
        valley_alpha=0.65,
        min_in_zone=0.35,
        enable_slot_pack=False,
    )
    pq_v2 = _score_single_well([gt1.tolist(), gt2.tolist()], curves_v2, W=W, H=H)
    assert len(curves_v2) == 2 and pq_v2 >= 0.95, f"Expected v2 valley+in_zone recovery (len=2, PQ>=0.95), got len={len(curves_v2)}, PQ={pq_v2:.4f}"
    kept_m2 = [c["mean_mult2"] for c in meta["chains"] if c["mean_in_zone"] >= 0.35]
    assert len(kept_m2) == 2 and all(m > 0.70 for m in kept_m2), f"Expected mult2 propagation > 0.70, got {kept_m2}"
