"""Unit tests for `curves_from_mask_v3` and Directed Depth-Sweep Reeb Graph tracker `curves_from_mask_reeb`."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize

from src.baseline_post import curves_from_mask, rasterize_curves
from src.curve_pq import score_well
from src.tracker import curves_from_mask_v2
from src.tracker_reeb import (
    curves_from_mask_reeb,
    extract_scored_curves_reeb,
    format_curves_at_conf,
    hysteresis_mask,
    skeletonize_cropped,
)
from src.tracker_v3 import curves_from_mask_v3


def _to_parts(curves):
    out = []
    for c in curves:
        parts, buf = [], []
        for pt in c:
            if pt is None:
                if len(buf) >= 2:
                    parts.append(np.asarray(buf, dtype=float))
                buf = []
            else:
                buf.append(pt)
        if len(buf) >= 2:
            parts.append(np.asarray(buf, dtype=float))
        if parts:
            out.append(parts)
    return out


def test_v3_resolves_smooth_crossings_at_w1_and_w5():
    H, W = 1200, 700
    c1 = [[120 + 20 * np.sin(y / 90.0), float(y)] for y in range(40, 1160, 20)]
    c2 = [[520 - 0.35 * (y - 40), float(y)] for y in range(40, 1160, 20)]
    c3 = [[160 + 0.32 * (y - 40), float(y)] for y in range(40, 1160, 20)]
    gt = [c1, c2, c3]
    zone = [[40.0, 20.0, 660.0, 1180.0]]

    for lw in (1, 5):
        mask, rgb = rasterize_curves(gt, H, W, line_width=lw)
        pred_v3 = curves_from_mask_v3(mask, image=rgb)
        pq = float(score_well(_to_parts(gt), _to_parts(pred_v3), np.array(zone)))
        assert pq > 0.96, f"Expected v3 Curve-PQ > 0.96 at lw={lw}, got {pq:.4f}"


def test_reeb_resolves_smooth_and_dense_zigzag_crossings():
    """Tests `curves_from_mask_reeb` on smooth X-crossings (lw=1,5) AND brutal oscillating zig-zag logs (lw=1,3)."""
    # 1. Smooth X-crossings at lw=1 and lw=5
    H_s, W_s = 1200, 700
    gt_s = [
        [[120 + 20 * np.sin(y / 90.0), float(y)] for y in range(40, 1160, 20)],
        [[520 - 0.35 * (y - 40), float(y)] for y in range(40, 1160, 20)],
        [[160 + 0.32 * (y - 40), float(y)] for y in range(40, 1160, 20)],
    ]
    z_s = np.array([[40.0, 20.0, 660.0, 1180.0]])
    for lw in (1, 5):
        mask, rgb = rasterize_curves(gt_s, H_s, W_s, line_width=lw)
        pq = float(score_well(_to_parts(gt_s), _to_parts(curves_from_mask_reeb(mask, image=rgb)), z_s))
        assert pq > 0.96, f"Expected Reeb smooth Curve-PQ > 0.96 at lw={lw}, got {pq:.4f}"

    # 2. Brutal high-frequency zig-zag well logs crossing every ~35-50 px with shallow overlaps
    H, W = 1600, 800
    ys = np.arange(40.0, 1560.0, 8.0)
    c1 = [[400.0 + 180.0 * np.sin(2.0 * np.pi * y / 72.0), float(y)] for y in ys]
    c2 = [[400.0 + 180.0 * np.cos(2.0 * np.pi * y / 110.0), float(y)] for y in ys]
    gt = [c1, c2]
    zone = np.array([[100.0, 20.0, 700.0, 1580.0]])

    for lw in (1, 3):
        mask = np.zeros((H, W), dtype=np.uint8)
        rgb = np.full((H, W, 3), 252, dtype=np.uint8)
        for curve, col in ((c1, (20, 20, 20)), (c2, (20, 60, 210))):
            arr = np.rint(np.array(curve)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(mask, [arr], False, 1, thickness=lw, lineType=cv2.LINE_8)
            cv2.polylines(rgb, [arr], False, col, thickness=lw, lineType=cv2.LINE_8)

        pq_base = float(score_well(_to_parts(gt), _to_parts(curves_from_mask(mask > 0, rgb)), zone))
        pq_v2 = float(score_well(_to_parts(gt), _to_parts(curves_from_mask_v2(mask > 0, rgb)), zone))
        pq_reeb_rgb = float(score_well(_to_parts(gt), _to_parts(curves_from_mask_reeb(mask > 0, rgb)), zone))
        pq_reeb_gray = float(score_well(_to_parts(gt), _to_parts(curves_from_mask_reeb(mask > 0, None)), zone))
        assert pq_reeb_rgb > 0.92, f"Expected Reeb RGB > 0.92 at lw={lw}, got {pq_reeb_rgb:.4f}"
        assert pq_reeb_gray >= 0.78, f"Expected Reeb gray >= 0.78 at lw={lw}, got {pq_reeb_gray:.4f}"
        assert pq_reeb_rgb > pq_base and pq_reeb_rgb > pq_v2


def test_reeb_preserves_wraparound_jump_crossing_vertical_curves():
    """Wrap-around horizontal jump crossing two vertical curves at lw=3 must stay intact."""
    H, W = 1000, 620
    c_black = [[220.0, float(y)] for y in range(60, 940, 10)]
    c_green = [[360.0, float(y)] for y in range(60, 940, 10)]
    c_blue = (
        [[100.0, float(y)] for y in range(60, 501, 10)]
        + [[500.0, float(y)] for y in range(500, 940, 10)]
    )
    gt = [c_black, c_green, c_blue]
    zone = np.array([[40.0, 40.0, 580.0, 960.0]])

    mask = np.zeros((H, W), dtype=np.uint8)
    rgb = np.full((H, W, 3), 252, dtype=np.uint8)
    for curve, col in ((c_black, (20, 20, 20)), (c_green, (30, 150, 40)), (c_blue, (30, 80, 210))):
        arr = np.rint(np.array(curve)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [arr], False, 1, thickness=3, lineType=cv2.LINE_8)
        cv2.polylines(rgb, [arr], False, col, thickness=3, lineType=cv2.LINE_8)

    pred = curves_from_mask_reeb(mask > 0, rgb)
    pq = float(score_well(_to_parts(gt), _to_parts(pred), zone))
    assert pq > 0.96, f"Expected Reeb wrap-around jump Curve-PQ > 0.96, got {pq:.4f}"


def test_reeb_resolves_3curve_sequential_shared_stem():
    """Three colored curves merging sequentially onto a 200px shared stem must all be recovered."""
    H, W = 1000, 500
    ys = np.arange(50.0, 950.0, 4.0)
    k1 = [
        [180.0 + (70.0 if 300 <= y <= 500 else (70.0 * (y - 200) / 100 if 200 < y < 300 else (70.0 * (600 - y) / 100 if 500 < y < 600 else 0.0))), float(y)]
        for y in ys
    ]
    k2 = [[250.0, float(y)] for y in ys]
    k3 = [
        [320.0 - (70.0 if 330 <= y <= 470 else (70.0 * (y - 230) / 100 if 230 < y < 330 else (70.0 * (570 - y) / 100 if 470 < y < 570 else 0.0))), float(y)]
        for y in ys
    ]
    gt = [k1, k2, k3]
    zone = np.array([[50.0, 20.0, 450.0, 980.0]])

    mask = np.zeros((H, W), dtype=np.uint8)
    rgb = np.full((H, W, 3), 250, dtype=np.uint8)
    for curve, col in ((k1, (200, 30, 30)), (k2, (20, 20, 20)), (k3, (30, 80, 210))):
        arr = np.rint(np.array(curve)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [arr], False, 1, thickness=3, lineType=cv2.LINE_8)
        cv2.polylines(rgb, [arr], False, col, thickness=3, lineType=cv2.LINE_8)

    pred = curves_from_mask_reeb(mask > 0, rgb, max_stem_h=240, max_super_zone_h=280)
    pq = float(score_well(_to_parts(gt), _to_parts(pred), zone))
    assert pq > 0.95, f"Expected Reeb 3-curve shared-stem Curve-PQ > 0.95, got {pq:.4f}"


def test_hysteresis_mask_recovers_faint_bridge_without_isolated_noise():
    """Hysteresis must reconnect a faint bridge on a strong curve while dropping isolated faint noise."""
    prob_u8 = np.zeros((400, 300), dtype=np.uint8)
    prob_u8[40:180, 120:123] = int(round(0.85 * 255))
    prob_u8[180:215, 120:123] = int(round(0.26 * 255))
    prob_u8[215:360, 120:123] = int(round(0.85 * 255))
    prob_u8[120:180, 220:225] = int(round(0.28 * 255))

    fg = hysteresis_mask(prob_u8, hi_thr=0.40, lo_thr=0.22)
    assert fg[100, 121] and fg[195, 121] and fg[300, 121], "Expected bridged curve pixels to stay connected"
    assert not fg[150, 222], "Expected isolated faint noise blob to be discarded"


def test_extract_scored_curves_reeb_ranks_true_curves_above_spurious_faint_curves():
    """Confidence ranking should separate true high-prob crossing curves from faint spurious predictions."""
    H, W = 1000, 520
    c1 = [[140.0 + 0.28 * (y - 50), float(y)] for y in range(50, 950, 20)]
    c2 = [[380.0 - 0.28 * (y - 50), float(y)] for y in range(50, 950, 20)]
    c_spurious = [[450.0, float(y)] for y in range(80, 900, 20)]
    gt = [c1, c2]
    zone = np.array([[40.0, 20.0, 490.0, 980.0]])

    prob_u8 = np.zeros((H, W), dtype=np.uint8)
    rgb = np.full((H, W, 3), 252, dtype=np.uint8)
    for curve, col, pval in (
        (c1, (20, 20, 20), 0.88),
        (c2, (30, 80, 210), 0.88),
        (c_spurious, (120, 120, 120), 0.36),
    ):
        arr = np.rint(np.array(curve)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(prob_u8, [arr], False, int(round(pval * 255)), thickness=3, lineType=cv2.LINE_8)
        cv2.polylines(rgb, [arr], False, col, thickness=3, lineType=cv2.LINE_8)

    scored = extract_scored_curves_reeb(prob_u8, image=rgb, pixel_thresh=0.32, lo_thresh=0.20)
    assert len(scored) == 3, f"Expected 3 extracted tracks, got {len(scored)}"
    confs = sorted([c for c, _, _ in scored], reverse=True)
    assert confs[0] > 0.75 and confs[1] > 0.75 and confs[2] < 0.50, f"Unexpected confidences: {confs}"

    filtered = format_curves_at_conf(scored, min_conf=0.55)
    pq = float(score_well(_to_parts(gt), _to_parts(filtered), zone))
    assert pq > 0.96, f"Expected filtered Reeb Curve-PQ > 0.96, got {pq:.4f}"


def test_reeb_resolves_u_turn_touching_crossing_curve():
    """U-turn peak tangent-touching a vertical crossing curve (Z has in=3, out=1) must pair residual cap."""
    H, W = 1000, 500
    c_vert = [[250.0, float(y)] for y in range(40, 960, 10)]
    c_u = (
        [[250.0 - 0.15 * (500.0 - y), float(y)] for y in range(40, 501, 10)]
        + [[250.0 + 0.15 * (500.0 - y), float(y)] for y in range(500, 39, -10)]
    )
    gt = [c_vert, c_u]
    zone = np.array([[40.0, 20.0, 460.0, 980.0]])

    mask = np.zeros((H, W), dtype=np.uint8)
    rgb = np.full((H, W, 3), 252, dtype=np.uint8)
    for curve, col in ((c_vert, (20, 20, 20)), (c_u, (30, 80, 210))):
        arr = np.rint(np.array(curve)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [arr], False, 1, thickness=3, lineType=cv2.LINE_8)
        cv2.polylines(rgb, [arr], False, col, thickness=3, lineType=cv2.LINE_8)

    pred = curves_from_mask_reeb(mask > 0, rgb, enable_residual_caps=True)
    pq = float(score_well(_to_parts(gt), _to_parts(pred), zone))
    assert pq > 0.96, f"Expected Reeb residual U-cap Curve-PQ > 0.96, got {pq:.4f}"


def test_reeb_no_backward_cycles_in_tall_super_zone():
    """Tall super-zone (>250 px) containing multiple exits/entries must never form backward cycles."""
    H, W = 900, 500
    ys = np.arange(40.0, 860.0, 4.0)
    # 3 colored curves forming a tall ~300px multi-junction super-zone (exits at y~300,550,650 and entries at y~150,200,450)
    k1 = [[170.0 + (80.0 if 200 <= y <= 550 else (80.0 * (y - 140) / 60 if 140 < y < 200 else (80.0 * (610 - y) / 60 if 550 < y < 610 else 0.0))), float(y)] for y in ys]
    k2 = [[330.0 - (80.0 if 450 <= y <= 650 else (80.0 * (y - 390) / 60 if 390 < y < 450 else (80.0 * (710 - y) / 60 if 650 < y < 710 else 0.0))), float(y)] for y in ys]
    k3 = [[250.0 + (0.0 if 150 <= y <= 300 else (-75.0 * (150 - y) / 60 if 90 < y < 150 else (-75.0 if y <= 90 else (75.0 * (y - 300) / 60 if y < 360 else 75.0)))), float(y)] for y in ys]
    gt = [k1, k2, k3]
    zone = np.array([[40.0, 20.0, 460.0, 880.0]])

    mask = np.zeros((H, W), dtype=np.uint8)
    rgb = np.full((H, W, 3), 252, dtype=np.uint8)
    for curve, col in ((k1, (200, 30, 30)), (k2, (30, 80, 210)), (k3, (20, 140, 40))):
        arr = np.rint(np.array(curve)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [arr], False, 1, thickness=3, lineType=cv2.LINE_8)
        cv2.polylines(rgb, [arr], False, col, thickness=3, lineType=cv2.LINE_8)

    stats = {}
    pred = curves_from_mask_reeb(mask > 0, rgb, return_stats=stats)
    assert stats["n_cycles"] == 0, f"Expected 0 cycles, got {stats}"
    pq = float(score_well(_to_parts(gt), _to_parts(pred), zone))
    assert pq > 0.95, f"Expected Curve-PQ > 0.95 in tall super-zone, got {pq:.4f} (stats={stats})"


def test_skeletonize_cropped_chunked_equivalence():
    """Chunked cropped skeletonization must exactly match full-frame skimage skeletonize."""
    H, W = 220, 160
    fg = np.zeros((H, W), dtype=np.uint8)
    c1 = np.rint([[40 + 0.35 * (y - 20), y] for y in range(20, 200, 10)]).astype(np.int32).reshape(-1, 1, 2)
    c2 = np.rint([[120 - 0.35 * (y - 20), y] for y in range(20, 200, 10)]).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(fg, [c1], False, 1, thickness=5, lineType=cv2.LINE_8)
    cv2.polylines(fg, [c2], False, 1, thickness=5, lineType=cv2.LINE_8)
    fg_b = fg > 0
    assert np.array_equal(skeletonize_cropped(fg_b, chunk_rows=64, pad=16), skeletonize(fg_b))


def test_reeb_pre_thin_thick_sigma15_zigzag():
    """Pre-thinning thick noisy sigma=1.5 probability maps before Reeb must preserve zig-zag accuracy."""
    H, W = 1200, 640
    ys = np.arange(40.0, 1160.0, 8.0)
    c1 = [[320.0 + 140.0 * np.sin(2.0 * np.pi * y / 96.0), float(y)] for y in ys]
    c2 = [[320.0 + 140.0 * np.cos(2.0 * np.pi * y / 132.0), float(y)] for y in ys]
    gt = [c1, c2]
    zone = np.array([[60.0, 20.0, 580.0, 1180.0]])

    raw = np.zeros((H, W), dtype=np.uint8)
    rgb = np.full((H, W, 3), 252, dtype=np.uint8)
    for curve, col in ((c1, (20, 20, 20)), (c2, (20, 60, 210))):
        arr = np.rint(np.array(curve)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(raw, [arr], False, 1, thickness=1, lineType=cv2.LINE_8)
        cv2.polylines(rgb, [arr], False, col, thickness=3, lineType=cv2.LINE_8)

    dist = cv2.distanceTransform(1 - raw, cv2.DIST_L2, 5)
    prob = np.exp(-0.5 * (dist / 1.5) ** 2) * 0.92
    rng = np.random.default_rng(42)
    prob = np.clip(prob + rng.normal(0.0, 0.03, size=prob.shape), 0.0, 1.0)
    prob_u8 = np.rint(prob * 255.0).astype(np.uint8)

    scored = extract_scored_curves_reeb(prob_u8, rgb, pixel_thresh=0.45, lo_thresh=0.25, pre_thin=True)
    pred = format_curves_at_conf(scored, min_conf=0.35)
    pq = float(score_well(_to_parts(gt), _to_parts(pred), zone))
    assert pq >= 0.90, f"Expected pre-thinned sigma=1.5 zig-zag Curve-PQ >= 0.90, got {pq:.4f}"
