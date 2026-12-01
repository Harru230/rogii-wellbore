"""Unit tests for Phase 3c: C0 parity, 1D bimodal valley splitter + DAG guard, intrinsic conf guard & C1b prob2x chord."""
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
P3C_PATH = ROOT / "scripts" / "kaggle_phase3c_reeb_v9_dev280.py"
P3A_PATH = ROOT / "scripts" / "kaggle_phase3a_prob2x_oracles.py"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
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


def test_p3c_parses_and_matches_p3a_c0_exact():
    ast.parse(P3C_PATH.read_text(encoding="utf-8"), filename=str(P3C_PATH))
    p3c = _load_mod("kaggle_phase3c_reeb_v9_dev280", P3C_PATH)
    p3a = _load_mod("kaggle_phase3a_prob2x_oracles", P3A_PATH)

    H, W = 900, 600
    prob_f = np.zeros((H, W), dtype=np.float64)
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    ys = np.arange(40, 820, dtype=np.float64)
    c1 = np.column_stack([220.0 + 70.0 * np.sin(ys / 140.0), ys])
    c2 = np.column_stack([360.0 - 0.35 * (ys - 40.0), ys])
    yc_cap = np.arange(120, 420, dtype=np.float64)
    c3 = np.column_stack([430.0 + 55.0 * np.sin((yc_cap - 120.0) / 95.0), yc_cap])
    mask_u8 = np.zeros((H, W), dtype=np.uint8)
    for pts, col in ((c1, (30, 30, 30)), (c2, (20, 140, 30)), (c3, (170, 30, 30))):
        ai = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask_u8, [ai], False, 255, thickness=3)
        cv2.polylines(img, [ai], False, col, thickness=3)
    prob_f = cv2.GaussianBlur(mask_u8.astype(np.float64) / 255.0, (0, 0), 1.0)
    prob_u8 = np.clip(np.rint(np.maximum(prob_f, (mask_u8 > 0) * 0.90) * 255.0), 0, 255).astype(np.uint8)

    fg_c = p3c.hysteresis_mask(prob_u8, p3c.SEL_HI, p3c.SEL_LO)
    fg_a = p3a.hysteresis_mask(prob_u8, p3a.SEL_HI, p3a.SEL_LO)
    assert np.array_equal(fg_c, fg_a)

    st_a = p3a.build_reeb_arcs_state_prob(fg_a, image=img, prob_u8=prob_u8)
    scored_a = p3a.link_subset_arcs_reeb_v7(st_a, allowed_arc_ids=None, image=img)
    curves_a = p3a.format_curves_at_conf(scored_a, 0.74, linear_rank=True)

    scored_map_c, _ = p3c.extract_all_stages_p3c(fg_c, image=img, prob_u8=prob_u8)
    curves_c = p3c.format_curves_at_conf(scored_map_c["C0_b0_ref"], 0.74, linear_rank=True)
    assert curves_c == curves_a


def test_valley_splitter_and_dag_guard_tilted_parallel():
    p3c = _load_mod("kaggle_phase3c_reeb_v9_dev280", P3C_PATH)
    H, W = 400, 460
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    ys = np.arange(30, 351, dtype=np.float64)
    gt1 = np.column_stack([80.0 + 0.8 * (ys - 30.0), ys])
    gt2 = np.column_stack([85.2 + 0.8 * (ys - 30.0), ys])

    x1_y = 80.0 + 0.8 * (yy - 30.0)
    x2_y = 85.2 + 0.8 * (yy - 30.0)
    in_y = (yy >= 30.0) & (yy <= 350.0)
    sigma = 1.6
    p1 = 0.92 * np.exp(-((xx - x1_y) ** 2) / (2.0 * sigma * sigma)) * in_y
    p2 = 0.92 * np.exp(-((xx - x2_y) ** 2) / (2.0 * sigma * sigma)) * in_y
    prob_f = np.clip(p1 + p2, 0.0, 0.99)
    prob_u8 = np.clip(np.rint(prob_f * 255.0), 0, 255).astype(np.uint8)

    for pts, col in ((gt1, (40, 40, 40)), (gt2, (40, 40, 40))):
        cv2.polylines(img, [np.rint(pts).astype(np.int32).reshape(-1, 1, 2)], False, col, thickness=2)

    fg = p3c.hysteresis_mask(prob_u8, 0.65, 0.42)
    n_cc, _ = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
    assert n_cc - 1 == 1, f"Expected merged bimodal fg ribbon (1 CC), got {n_cc - 1}"

    scored_map, _ = p3c.extract_all_stages_p3c(fg, image=img, prob_u8=prob_u8)
    c0_curves = p3c.format_curves_at_conf(scored_map["C0_b0_ref"], 0.64, linear_rank=True)
    c3a_curves = p3c.format_curves_at_conf(scored_map["C3a_valley_cons"], 0.64, linear_rank=True)

    pq_c0 = _score_single_well([gt1.tolist(), gt2.tolist()], c0_curves, W=W, H=H)
    pq_c3a = _score_single_well([gt1.tolist(), gt2.tolist()], c3a_curves, W=W, H=H)
    assert pq_c0 <= 0.70, f"Expected C0 baseline to merge parallel curves (PQ <= 0.70), got {pq_c0:.4f}"
    assert len(c3a_curves) == 2 and pq_c3a >= 0.95, f"Expected C3a valley splitter to recover 2 curves (PQ >= 0.95), got len={len(c3a_curves)}, PQ={pq_c3a:.4f}"


def test_unimodal_wide_curve_not_falsely_split():
    p3c = _load_mod("kaggle_phase3c_reeb_v9_dev280", P3C_PATH)
    H, W = 380, 420
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    ys = np.arange(30, 341, dtype=np.float64)
    gt = np.column_stack([90.0 + 0.7 * (ys - 30.0), ys])
    xc_y = 90.0 + 0.7 * (yy - 30.0)
    in_y = (yy >= 30.0) & (yy <= 340.0)
    sigma = 2.2
    prob_f = 0.95 * np.exp(-((xx - xc_y) ** 2) / (2.0 * sigma * sigma)) * in_y
    prob_u8 = np.clip(np.rint(prob_f * 255.0), 0, 255).astype(np.uint8)
    cv2.polylines(img, [np.rint(gt).astype(np.int32).reshape(-1, 1, 2)], False, (40, 40, 40), thickness=3)

    fg = p3c.hysteresis_mask(prob_u8, 0.65, 0.42)
    scored_map, _ = p3c.extract_all_stages_p3c(fg, image=img, prob_u8=prob_u8)
    c3a_curves = p3c.format_curves_at_conf(scored_map["C3a_valley_cons"], 0.64, linear_rank=True)
    pq = _score_single_well([gt.tolist()], c3a_curves, W=W, H=H)
    assert len(c3a_curves) == 1 and pq >= 0.98, f"Unimodal wide curve falsely split: len={len(c3a_curves)}, PQ={pq:.4f}"


def _run_graft_branch_conf_scene(p3c, branch_peak_p: float) -> tuple[list, list, list, int, int]:
    H, W = 1550, 460
    prob_u8 = np.zeros((H, W), dtype=np.uint8)
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    y_h = np.arange(40, 1510, dtype=np.float64)
    host = np.column_stack([240.0 + 8.0 * np.sin(y_h / 200.0), y_h])
    y_b = np.arange(140, 291, dtype=np.float64)
    idx_290 = 290 - 40
    branch_top = np.column_stack([host[idx_290, 0] - 0.16 * (290.0 - y_b), y_b])
    gt_branch = np.vstack([branch_top, host[idx_290 + 1:]])

    y_c = np.arange(260, 410, dtype=np.float64)
    idx_325 = 325 - 40
    cross = np.column_stack([host[idx_325, 0] + 0.8 * (y_c - 325.0), y_c])

    for pts, val, col in (
        (host, int(round(0.95 * 255)), (40, 40, 40)),
        (cross, int(round(0.95 * 255)), (20, 150, 20)),
    ):
        ai = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(prob_u8, [ai], False, val, thickness=3)
        cv2.polylines(img, [ai], False, col, thickness=3)

    # Draw branch with controlled peak confidence and a small 0.70 seed tip so hysteresis captures it cleanly
    b_ai = np.rint(branch_top).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(prob_u8, [b_ai], False, int(round(branch_peak_p * 255)), thickness=3)
    cv2.polylines(prob_u8, [b_ai[:12]], False, int(round(0.70 * 255)), thickness=3)
    cv2.polylines(img, [b_ai], False, (45, 40, 40), thickness=3)

    fg = p3c.hysteresis_mask(prob_u8, 0.65, 0.42)
    scored_map, _ = p3c.extract_all_stages_p3c(fg, image=img, prob_u8=prob_u8)
    curves_074 = p3c.format_curves_at_conf(scored_map["C2_poststitch_graft"], 0.74, linear_rank=True)
    return curves_074, [host.tolist(), cross.tolist()], [host.tolist(), gt_branch.tolist(), cross.tolist()], H, W


def test_s3_win_graft_intrinsic_conf_guard():
    p3c = _load_mod("kaggle_phase3c_reeb_v9_dev280", P3C_PATH)

    # Low-confidence spur (prob=0.52) touches 0.95 host: must NOT be inflated above 0.74!
    curves_low, gt_no_spur, _, H, W = _run_graft_branch_conf_scene(p3c, branch_peak_p=0.52)
    pq_low = _score_single_well(gt_no_spur, curves_low, W=W, H=H)
    assert len(curves_low) == 2 and pq_low >= 0.95, f"Low-conf spur leaked past orig_mean_conf guard: n={len(curves_low)}, PQ={pq_low:.4f}"

    # High-confidence true branch (prob=0.88): MUST be grafted down and kept at 0.74!
    curves_hi, _, gt_with_branch, H, W = _run_graft_branch_conf_scene(p3c, branch_peak_p=0.88)
    pq_hi = _score_single_well(gt_with_branch, curves_hi, W=W, H=H)
    assert len(curves_hi) == 3 and pq_hi >= 0.95, f"True 0.88 branch failed graft/keep: n={len(curves_hi)}, PQ={pq_hi:.4f}"


def test_c1b_wrap_prob_chord_supported_vs_empty_gap():
    p3c = _load_mod("kaggle_phase3c_reeb_v9_dev280", P3C_PATH)

    def _run(bridge_p: float) -> tuple[list, float]:
        H, W = 560, 720
        prob_u8 = np.zeros((H, W), dtype=np.uint8)
        img = np.full((H, W, 3), 255, dtype=np.uint8)
        y1 = np.arange(40, 251, dtype=np.float64)
        p1 = np.column_stack([np.full_like(y1, 140.0), y1])
        y2 = np.arange(256, 481, dtype=np.float64)
        p2 = np.column_stack([np.full_like(y2, 540.0), y2])
        gt = np.vstack([p1, p2])

        for pts in (p1, p2):
            ai = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(prob_u8, [ai], False, int(round(0.92 * 255)), thickness=3)
            cv2.polylines(img, [ai], False, (35, 35, 35), thickness=3)

        if bridge_p > 0.0:
            cv2.line(prob_u8, (140, 250), (540, 256), int(round(bridge_p * 255)), thickness=2)

        fg = p3c.hysteresis_mask(prob_u8, 0.65, 0.42)
        scored_map, _ = p3c.extract_all_stages_p3c(fg, image=img, prob_u8=prob_u8)
        curves = p3c.format_curves_at_conf(scored_map["C1b_wrap_prob_chord"], 0.74, linear_rank=True)
        pq = _score_single_well([gt.tolist()], curves, W=W, H=H)
        return curves, pq

    c_sup, pq_sup = _run(0.34)
    c_emp, pq_emp = _run(0.01)
    assert len(c_sup) == 1 and pq_sup >= 0.95, f"Supported prob=0.34 chord failed to bridge: n={len(c_sup)}, PQ={pq_sup:.4f}"
    assert len(c_emp) == 2 and pq_emp <= 0.70, f"Empty prob=0.01 gap falsely bridged: n={len(c_emp)}, PQ={pq_emp:.4f}"
