"""Unit tests for Phase 2a 6-epoch B0 submission & Phase 3a prob2x diagnostics / non-destructive oracles."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from src import curve_pq

ROOT = Path(__file__).resolve().parents[1]
SUB_PATH = ROOT / "scripts" / "kaggle_sub_v1_6ep_b0.py"
P3A_PATH = ROOT / "scripts" / "kaggle_phase3a_prob2x_oracles.py"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scripts_parse_cleanly():
    ast.parse(SUB_PATH.read_text(encoding="utf-8"), filename=str(SUB_PATH))
    ast.parse(P3A_PATH.read_text(encoding="utf-8"), filename=str(P3A_PATH))


def test_sub_constants_and_lpt_sorting(tmp_path: Path):
    sub = _load_mod("kaggle_sub_v1_6ep_b0", SUB_PATH)
    assert sub.SEL_HI == 0.65
    assert sub.SEL_LO == 0.42
    assert sub.SEL_CONF == 0.74
    assert sub.LINEAR_RANK is True
    assert sub.EXPECTED_SHA_PREFIX == "87af2f3f"

    p_small = tmp_path / "small.tif"
    p_large = tmp_path / "large.tif"
    p_mid = tmp_path / "mid.tif"
    Image.new("RGB", (100, 100), (255, 255, 255)).save(p_small)
    Image.new("RGB", (300, 400), (255, 255, 255)).save(p_large)
    Image.new("RGB", (200, 200), (255, 255, 255)).save(p_mid)

    ordered = sub.sort_paths_lpt([str(p_small), str(p_mid), str(p_large)])
    assert ordered == [str(p_large), str(p_mid), str(p_small)]


def test_dual_accumulator_matches_single():
    sub = _load_mod("kaggle_sub_v1_6ep_b0", SUB_PATH)
    p3a = _load_mod("kaggle_phase3a_prob2x_oracles", P3A_PATH)

    H, W = 900, 2000
    rng = np.random.default_rng(42)
    single = sub.BlendStripAccumulatorSingle(H, W, ov=64, th=640, ramp_px=128)
    dual = p3a.BlendStripAccumulatorDual(H, W, ov=64, th=640, ramp_px=128)

    ys = list(range(0, H, 640))
    xs = list(range(0, W, 1664))
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            y0, x0 = max(0, y - 64), max(0, x - 64)
            y1, x1 = min(H, y + 640 + 64), min(W, x + 1664 + 64)
            hh, ww = y1 - y0, x1 - x0
            l1 = rng.normal(0.0, 2.0, size=(hh, ww))
            l2 = rng.normal(0.0, 2.0, size=(hh, ww))
            flags = dict(
                top_ramp=(yi > 0),
                bot_ramp=(yi + 1 < len(ys)),
                left_ramp=(xi > 0),
                right_ramp=(xi + 1 < len(xs)),
            )
            single.add_tile(y0, x0, l2, **flags)
            dual.add_tile(y0, x0, l1, l2, **flags)
        y_flush = y + 640 - 64 if yi + 1 < len(ys) else H
        single.flush_up_to(y_flush)
        dual.flush_up_to(y_flush)

    p2_single = single.finish()
    p1_dual, p2_dual = dual.finish()
    assert p1_dual.shape == (H, W)
    assert np.array_equal(p2_dual, p2_single)


def test_mask_covered_bool_exact_kdtree_parity():
    p3a = _load_mod("kaggle_phase3a_prob2x_oracles", P3A_PATH)
    rng = np.random.default_rng(123)
    H, W = 120, 140
    mask = np.zeros((H, W), dtype=bool)
    mask[rng.random((H, W)) < 0.04] = True
    pts = np.column_stack([
        rng.uniform(-2.0, W + 2.0, size=600),
        rng.uniform(-2.0, H + 2.0, size=600),
    ])

    fast_cov = p3a._mask_covered_bool(pts, mask, tau=4.0)
    ys, xs = np.nonzero(mask)
    tree = cKDTree(np.column_stack([xs.astype(np.float64), ys.astype(np.float64)]))
    ref_cov = np.isfinite(tree.query(pts, distance_upper_bound=4.0 + 1e-9)[0])
    assert np.array_equal(fast_cov, ref_cov)


def _draw_poly(canvas_img: np.ndarray, canvas_prob: np.ndarray, pts: list[tuple[int, int]], color: tuple[int, int, int], p_val: int = 240):
    arr = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas_img, [arr], False, color, thickness=2)
    cv2.polylines(canvas_prob, [arr], False, int(p_val), thickness=2)


def test_synthetic_shared_stem_hole_census_and_oracle_ordering():
    p3a = _load_mod("kaggle_phase3a_prob2x_oracles", P3A_PATH)

    H, W = 1600, 520
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    prob = np.zeros((H, W), dtype=np.uint8)

    # GT0 & GT1: Y-merge with 1280px shared stem at x=120 (>1200px, forcing stolen stem on B0 & O_both_1to1)
    c0 = [(80, 60), (120, 240), (120, 1520)]
    c1 = [(160, 60), (120, 240), (120, 1520)]
    # GT2: vertical curve with a 10px probability hole at y=795..805
    c2 = [(260, 100), (260, 1500)]
    # GT3 & GT4: crossing X curves
    c3 = [(330, 200), (410, 1400)]
    c4 = [(410, 200), (330, 1400)]
    gt_curves = [c0, c1, c2, c3, c4]

    _draw_poly(img, prob, c0, (20, 20, 180), 240)
    _draw_poly(img, prob, c1, (20, 140, 20), 240)
    _draw_poly(img, prob, c2, (180, 40, 40), 240)
    _draw_poly(img, prob, c3, (120, 40, 160), 240)
    _draw_poly(img, prob, c4, (30, 120, 180), 240)

    # Inject a 12px dip (< 0.42) along GT2 around y=794..806
    prob[794:806, 255:266] = 50
    # Inject unannotated dark ink line far from GT (bent >10px so it is not classified as grid_line)
    _draw_poly(img, prob, [(465, 120), (485, 420), (465, 720)], (30, 30, 30), 235)

    zone = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    fg_p20 = prob >= int(round(0.20 * 255))
    fg_042 = p3a.hysteresis_mask(prob, 0.65, 0.42)

    raw_scored_2x = p3a.extract_reeb_v7_from_fg(fg_042, image=img, prob_u8=prob)
    b0_2x = p3a.format_curves_at_conf(raw_scored_2x, 0.74, linear_rank=True)

    forensics, _ = p3a.analyze_prob2x_windows_exact(gt_curves, b0_2x, raw_scored_2x, prob, fg_p20, fg_042, zone, img)

    df = pd.DataFrame({"id": ["syn0"], "curves": [json.dumps(gt_curves)], "zone": [json.dumps(zone.tolist())], "Usage": ["Public"]})
    b0_pq = curve_pq.score(df, pd.DataFrame({"id": ["syn0"], "curves": [json.dumps(b0_2x)]}), use_native=False)
    assert abs(forensics["well_pq"] - b0_pq) < 1e-6

    tot_missed = forensics["n_gt_win"] - forensics["n_matched_win"]
    tot_spur = forensics["n_pred_win"] - forensics["n_matched_win"]
    assert sum(forensics["missed_cnt"].values()) == tot_missed
    assert sum(forensics["spur_cnt"].values()) == tot_spur
    assert forensics["missed_cnt"]["5_shared_stem_stolen"] >= 1
    assert forensics["spur_cnt"]["5_unannotated_ink"] >= 1
    assert forensics["total_holes_042"] >= 1
    assert forensics["dil3_lt042_pts"] > 0

    o_mask_020 = p3a.build_o_mask_curves(gt_curves, fg_p20, tau=4.0)
    o_mask_042 = p3a.build_o_mask_curves(gt_curves, fg_042, tau=4.0)
    nd = p3a.build_non_destructive_gt_oracles(gt_curves, zone, img, prob, fg_042)

    s_m020 = curve_pq.score(df, pd.DataFrame({"id": ["syn0"], "curves": [json.dumps(o_mask_020)]}), use_native=False)
    s_m042 = curve_pq.score(df, pd.DataFrame({"id": ["syn0"], "curves": [json.dumps(o_mask_042)]}), use_native=False)
    s_both_mult = curve_pq.score(df, pd.DataFrame({"id": ["syn0"], "curves": [json.dumps(nd["O_both_mult_042"])]}), use_native=False)
    s_both_1to1 = curve_pq.score(df, pd.DataFrame({"id": ["syn0"], "curves": [json.dumps(nd["O_both_1to1_042"])]}), use_native=False)

    assert nd["n_mult2_042"] >= 1
    assert 1.0001 >= s_m020 >= s_m042 >= s_both_mult > s_both_1to1 >= b0_pq
    assert s_both_mult >= 0.95
