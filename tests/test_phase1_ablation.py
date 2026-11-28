"""Unit tests for Phase 1 ablation helpers (strip blending, GT orientation audit, windowed spurious breakdown, linear cap)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_phase1_b12_ablation.py"


def _load_p1_module():
    spec = importlib.util.spec_from_file_location("kaggle_phase1_b12_ablation", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_blend_strip_accumulator_matches_full_canvas_reference():
    mod = _load_p1_module()
    H, W = 1600, 2200
    ov, th, tw = 64, 640, 1664
    rng = np.random.default_rng(42)

    yy, xx = np.meshgrid(np.linspace(-2.0, 2.0, H), np.linspace(-2.0, 2.0, W), indexing="ij")
    full_l1 = (np.sin(3.0 * yy) + 0.7 * np.cos(2.0 * xx) + 0.15 * rng.normal(size=(H, W))).astype(np.float64)
    full_l2 = (0.8 * full_l1 + 0.3 * np.cos(yy - xx)).astype(np.float64)

    ref_a1 = np.zeros((H, W), dtype=np.float64)
    ref_a2 = np.zeros((H, W), dtype=np.float64)
    ref_w = np.zeros((H, W), dtype=np.float64)
    acc = mod.BlendStripAccumulator(H, W, ov=ov, th=th, ramp_px=2 * ov)

    ys = list(range(0, H, th))
    xs = list(range(0, W, tw))
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            y0, x0 = max(0, y - ov), max(0, x - ov)
            y1, x1 = min(H, y + th + ov), min(W, x + tw + ov)
            t1 = full_l1[y0:y1, x0:x1]
            t2 = full_l2[y0:y1, x0:x1]
            tr, br, lr, rr = (yi > 0), (yi + 1 < len(ys)), (xi > 0), (xi + 1 < len(xs))
            w = mod.make_tile_blend_weights(y1 - y0, x1 - x0, tr, br, lr, rr, ramp_px=2 * ov)
            ref_a1[y0:y1, x0:x1] += w * t1
            ref_a2[y0:y1, x0:x1] += w * t2
            ref_w[y0:y1, x0:x1] += w
            acc.add_tile(y0, x0, t1, t2, tr, br, lr, rr)
        if yi + 1 < len(ys):
            acc.flush_up_to(y + th - ov)
        else:
            acc.flush_up_to(H)

    got1, got2 = acc.finish()
    ref_p1 = np.clip(np.rint(1.0 / (1.0 + np.exp(-np.clip(ref_a1 / np.maximum(ref_w, 1e-6), -20.0, 20.0))) * 255.0), 0, 255).astype(np.uint8)
    ref_p2 = np.clip(np.rint(1.0 / (1.0 + np.exp(-np.clip(ref_a2 / np.maximum(ref_w, 1e-6), -20.0, 20.0))) * 255.0), 0, 255).astype(np.uint8)
    assert np.array_equal(got1, ref_p1)
    assert np.array_equal(got2, ref_p2)


def test_gt_orientation_sampling_and_angular_error():
    mod = _load_p1_module()
    # Curve 0: purely vertical at x=100; Curve 1: near-horizontal jumping segment at y=200
    c_vert = [[100, 20], [100, 380]]
    c_horz = [[20, 200], [300, 200]]
    zones = np.array([[0.0, 0.0, 400.0, 400.0]], dtype=np.float64)

    xs, ys, c2, s2, is_h = mod.sample_gt_orientation_points([c_vert, c_horz], zones, step_px=4.0, excl_junc_px=10.0)
    assert len(xs) > 50
    assert is_h.any() and (~is_h).any()
    # Crossing neighborhood around (100, 200) must be excluded
    assert np.min(np.hypot(xs - 100.0, ys - 200.0)) > 9.5

    # Exact & 180deg reversed tangents give 0 deg; 45 deg gives 45 deg; perpendicular gives 90 deg
    err_exact = mod.compute_orientation_error_deg(c2, s2, c2, s2)
    err_perp = mod.compute_orientation_error_deg(-c2, -s2, c2, s2)
    err_45 = mod.compute_orientation_error_deg(-s2, c2, c2, s2)
    assert np.max(np.abs(err_exact)) < 1e-6
    assert np.max(np.abs(err_perp - 90.0)) < 1e-6
    assert np.max(np.abs(err_45 - 45.0)) < 1e-6


def test_windowed_spurious_breakdown_classifies_all_five_buckets():
    mod = _load_p1_module()
    H, W = 3200, 400
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    # Dark ink along unannotated curve at x=250 in window 0 ([100..600])
    img[100:601, 249:252, :] = 30

    # Window 0 [0..1600]:
    #   gt0: x=80, y=50..1550 (matched cleanly)
    #   gt1: x=150, y=50..1550 (shattered into two short <0.5 pieces -> unmatched GT!)
    gt_curves = [
        [[80, 50], [80, 1550]],
        [[150, 50], [150, 1550]],
    ]
    pred_curves = [
        [[80, 50], [80, 1550]],        # matches gt0
        [[82, 200], [82, 420]],        # frag_of_matched_gt (within 2 px of gt0, F < 0.5)
        [[150, 50], [150, 350]],       # frag_of_unmatched_gt (piece 1 of gt1)
        [[150, 1100], [150, 1400]],    # frag_of_unmatched_gt (piece 2 of gt1)
        [[300, 100], [300, 400]],      # grid_line (straight vertical x_span=0 <= 10)
        [[250, 100], [268, 600]],      # unannotated_ink? Keep mostly at x=250 with small wiggle!
        [[330, 100], [350, 500]],      # bg_noise (on white img, x_span=20 > 10, y_span=400 > 10)
    ]
    # Make unannotated_ink curve have x_span=14 > 10 while spending almost all length on dark ink at x=250:
    pred_curves[5] = [[250, 100], [250, 580], [264, 600]]

    zones = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    res = mod.analyze_spurious_windowed_single_well(gt_curves, pred_curves, zones, img, win_h=1600)
    assert res["n_windows"] == 2
    assert res["n_gt_win"] == 2
    assert res["n_matched_win"] == 1
    assert res["frag_of_matched_gt"] == 1
    assert res["frag_of_unmatched_gt"] == 2
    assert res["grid_line"] == 1
    assert res["unannotated_ink"] == 1
    assert res["bg_noise"] == 1


def test_linear_vs_log_rank_at_max_curves_cap():
    mod = _load_p1_module()
    # 300 high-conf medium-short fragments (conf=0.95, arc=800 -> log1p score ~6.35, linear ~760)
    # vs 1 long medium-conf curve (conf=0.55, arc=15000 -> log1p score ~5.29, linear ~8250)
    frags = [(0.95, 800.0, [[10, i * 10], [10, i * 10 + 800]]) for i in range(300)]
    long_c = (0.55, 15000.0, [[200, 0], [200, 15000]])
    scored_log = sorted(frags + [long_c], key=lambda t: -(t[0] * np.log1p(t[1])))
    # Confirm log1p keeps all 300 short high-conf fragments ahead of the long curve, dropping it!
    out_log = mod.format_curves_at_conf(scored_log, 0.50, linear_rank=False)
    out_lin = mod.format_curves_at_conf(scored_log, 0.50, linear_rank=True)
    assert len(out_log) == 300
    assert long_c[2] not in out_log
    assert len(out_lin) == 300
    assert out_lin[0] == long_c[2]
