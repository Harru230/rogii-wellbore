"""Numpy-core tests for Phase 5 (`src/window_query_segmenter.py`).

The torch half (backbone, query decoder, loss) is covered by
`test_window_query_segmenter_torch.py`, which is skipped on CPU-only hosts.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.window_query_segmenter import (
    CONTEXT_PX,
    DEFAULT_ATTN_STRIDES,
    MULTISCALE_ATTN_STRIDES,
    WINDOW_H,
    ScoringWindow,
    estimate_attention_tokens,
    build_window_instance_targets,
    decode_masks_to_curves,
    globalize_parts,
    local_zone_rects,
    localize_curves,
    overfit_gate_decision,
    parts_to_curve,
    plan_scoring_windows,
    rasterize_parts,
    rel_x_values,
    score_window_pq,
    snap_parts_to_ridge,
    trace_mask_polylines,
    zone_mask,
)


def _diag(n: int = 200, x0: float = 20.0, slope: float = 0.5) -> np.ndarray:
    y = np.arange(n, dtype=np.float64)
    return np.column_stack([x0 + slope * y, y])


def test_plan_scoring_windows_cuts_exactly_at_1600() -> None:
    zone = [[0.0, 0.0, 500.0, 3700.0]]
    wins = plan_scoring_windows(3700, zone)
    assert [w.y_score0 for w in wins] == [0, WINDOW_H, 2 * WINDOW_H]
    assert [w.y_score1 for w in wins] == [WINDOW_H, 2 * WINDOW_H, 3700]
    assert wins[0].y_ctx0 == 0
    assert wins[1].y_ctx0 == WINDOW_H - CONTEXT_PX
    assert wins[-1].y_ctx1 == 3700
    assert wins[1].height == WINDOW_H + 2 * CONTEXT_PX


def test_plan_scoring_windows_respects_zone_rows() -> None:
    zone = [[0.0, 1700.0, 500.0, 3000.0]]
    wins = plan_scoring_windows(5000, zone)
    assert len(wins) == 1
    assert wins[0].y_score0 == WINDOW_H


def test_plan_scoring_windows_rejects_bad_zone() -> None:
    with pytest.raises(ValueError):
        plan_scoring_windows(100, [[0.0, 0.0, 10.0]])


def test_rel_x_values_are_normalized() -> None:
    rx = rel_x_values(11)
    assert rx.shape == (11,)
    assert rx[0] == 0.0 and rx[-1] == 1.0
    assert np.all(np.diff(rx) > 0)
    assert np.all(rel_x_values(1) == 0.0)


def test_globalize_and_localize_roundtrip() -> None:
    parts = [_diag(50, x0=10.0, slope=0.25)]
    off = 1234
    glob = globalize_parts(parts, off)
    assert np.allclose(glob[0][:, 1], parts[0][:, 1] + off)
    back = localize_curves([glob], off)
    assert np.allclose(back[0][0], parts[0])


def test_rasterize_band_follows_polyline() -> None:
    h, w = 200, 120
    line = _diag(180, x0=10.0, slope=0.5)
    m = rasterize_parts([line], h, w, stride=4, radius=2.5)
    assert m.any()
    ys, xs = np.nonzero(m)
    assert xs.max() <= w // 4 + 1
    # each visible column must be within ~2 px (stride scaled) of the line
    for x in np.unique(xs):
        yy = ys[xs == x]
        expected = (x * 4.0 - 10.0) / 0.5
        assert np.min(np.abs(yy * 4.0 - expected)) <= 8.0


def test_instance_targets_split_crossing_and_flag_overlap() -> None:
    h, w = 400, 300
    c1 = [np.column_stack([np.linspace(40, 260, 350), np.linspace(10, 390, 350)])]
    c2 = [np.column_stack([np.linspace(260, 40, 350), np.linspace(10, 390, 350)])]
    win = ScoringWindow(0, 0, h, 0, h)
    tgt = build_window_instance_targets([c1, c2], [[0, 0, w, h]], win, w)
    assert tgt["n_curves"] == 2
    assert tgt["masks"].shape[0] == 2
    assert tgt["objectness"].shape == (2,)
    assert float(tgt["overlap"].max()) == 1.0
    ys, xs = np.nonzero(tgt["overlap"])
    assert len(xs) > 0
    # crossing sits near the middle of the image
    assert abs(float(xs.mean()) * 4.0 - 150.0) < 40.0


def test_instance_targets_drop_curves_outside_zone() -> None:
    h, w = 400, 300
    c_in = [np.column_stack([np.linspace(40, 260, 300), np.linspace(10, 390, 300)])]
    c_out = [np.column_stack([np.full(300, 5.0), np.linspace(10, 390, 300)])]
    win = ScoringWindow(0, 0, h, 0, h)
    tgt = build_window_instance_targets([c_in, c_out], [[20, 0, w, h]], win, w)
    assert tgt["n_curves"] == 1


def test_zone_mask_respects_stride() -> None:
    win = ScoringWindow(0, 0, 200, 0, 200)
    zm = zone_mask([[10, 50, 100, 150]], win, 200, stride=4)
    assert zm.shape == (50, 50)
    assert zm[0, 0] is np.False_ or not zm[0, 0]
    assert zm[13:37, 3:25].all()


def test_trace_mask_polylines_recovers_diagonal() -> None:
    h, w = 300, 200
    mask = rasterize_parts([_diag(280, x0=20.0, slope=0.5)], h, w, stride=1, radius=1.0)
    parts = trace_mask_polylines(mask)
    assert len(parts) == 1
    p = parts[0]
    assert len(p) >= 100
    assert abs(p[0, 0] - 20.0) < 6.0 and abs(p[-1, 0] - (20.0 + 0.5 * p[-1, 1])) < 6.0


def test_trace_mask_polylines_splits_y_gaps_without_none_inside_part() -> None:
    h, w = 300, 120
    a = np.column_stack([np.full(80, 40.0), np.arange(10, 90, dtype=float)])
    b = np.column_stack([np.full(80, 50.0), np.arange(180, 260, dtype=float)])
    mask = rasterize_parts([a, b], h, w, stride=1, radius=1.0)
    parts = trace_mask_polylines(mask, max_row_gap=3)
    assert len(parts) == 2


def test_trace_mask_polylines_keeps_wide_jump_segment() -> None:
    h, w = 120, 400
    mask = np.zeros((h, w), dtype=bool)
    mask[40:60, 30:40] = True
    mask[40:60, 360:370] = True
    mask[40, 30:370] = True  # horizontal jumping line
    parts = trace_mask_polylines(mask, wide_run_px=48)
    spans = [np.ptp(p[:, 0]) for p in parts]
    assert max(spans) > 300, "horizontal jump segment must be emitted"
    assert any(
        np.ptp(p[p[:, 1] == y][:, 0]) > 300 for p in parts for y in np.unique(p[:, 1]) if (p[:, 1] == y).sum() > 1
    ), "jump row must contain a real horizontal seam"


def test_trace_mask_polylines_crossing_keeps_two_tracks() -> None:
    h = w = 200
    mask = np.zeros((h, w), dtype=bool)
    for k in range(20, 180):
        mask[k, k] = True
        mask[k, 199 - k] = True
    parts = trace_mask_polylines(mask, min_points=20, single_instance=False)
    assert len(parts) == 2


def test_bridge_wrap_jump_stays_in_one_part() -> None:
    h, w = 100, 600
    mask = np.zeros((h, w), dtype=bool)
    mask[30:50, 10:20] = True   # ends near left
    mask[30:50, 580:590] = True  # starts near right
    mask[49, 15:585] = True      # the direct transition line
    parts = trace_mask_polylines(mask, wide_run_px=48)
    spans = [np.ptp(p[:, 0]) for p in parts]
    assert max(spans) > 500


def test_snap_parts_to_ridge_finds_subpixel_peak() -> None:
    h, w = 80, 120
    yy, xx = np.mgrid[0:h, 0:w]
    centre = 70.3
    ridge = np.exp(-((xx - centre) ** 2) / (2.0 * 1.2**2)).astype(np.float32)
    line = np.column_stack([np.full(h, 64.0), np.arange(h, dtype=float)])
    snapped = snap_parts_to_ridge([line], ridge, tau=8.0)
    assert len(snapped) == 1
    assert np.allclose(snapped[0][:, 0], centre, atol=0.35)


def test_parts_to_curve_uses_none_between_parts() -> None:
    p1 = _diag(80, x0=10.0, slope=0.2)
    p2 = _diag(80, x0=200.0, slope=0.2)
    curve = parts_to_curve([p1, p2], min_len=50)
    assert curve is not None
    assert sum(1 for c in curve if c is None) == 1
    assert len(curve) == len(p1) + len(p2) + 1
    assert parts_to_curve([np.array([[0.0, 0.0], [1.0, 1.0]])], min_len=50) is None
    assert parts_to_curve([], min_len=50) is None


def test_decode_and_score_near_perfect_window() -> None:
    h, w = 240, 200
    yy, xx = np.mgrid[0:h, 0:w]
    centres = 40.0 + 0.4 * yy
    ridge = np.exp(-((xx - centres) ** 2) / (2.0 * 1.1**2)).astype(np.float32)
    gt = [_diag(h - 10, x0=40.0, slope=0.4)]
    mask = ridge > 0.5
    curves = decode_masks_to_curves([mask], ridge, mask_stride=1, mask_thr=0.5)
    assert len(curves) == 1
    pq = score_window_pq([gt], curves, h, w)
    assert pq is not None and pq > 0.95


def test_decode_stride4_mask_backmaps_to_full_resolution() -> None:
    h, w = 240, 200
    yy, xx = np.mgrid[0:h, 0:w]
    centres = 40.0 + 0.4 * yy
    ridge = np.exp(-((xx - centres) ** 2) / (2.0 * 1.1**2)).astype(np.float32)
    gt = [_diag(h - 10, x0=40.0, slope=0.4)]
    m4 = (ridge > 0.5)[::4, ::4]
    curves = decode_masks_to_curves([m4], ridge, mask_stride=4, mask_thr=0.5)
    assert len(curves) == 1
    pq = score_window_pq([gt], curves, h, w)
    assert pq is not None and pq > 0.90


def test_attention_token_budget_documents_multiscale_cost() -> None:
    full = (WINDOW_H + 2 * CONTEXT_PX, 3500)
    s32 = estimate_attention_tokens(*full, strides=DEFAULT_ATTN_STRIDES)
    ms = estimate_attention_tokens(*full, strides=MULTISCALE_ATTN_STRIDES)
    assert DEFAULT_ATTN_STRIDES == (32,)
    assert 5_000 < s32["total"] < 7_000, s32
    assert ms["per_stride"][32] == s32["per_stride"][32]
    # ceil() makes stride-16 ≈ 4x stride-32 (exact only for multiples of 32).
    assert abs(ms["per_stride"][16] - 4 * ms["per_stride"][32]) <= (3500 + 31) // 32
    assert ms["total"] == ms["per_stride"][16] + ms["per_stride"][32]
    # multi-scale is ~5x the tokens but still far below the ~93k of a stride-4
    # decoder pass (which was never used for attention); keeps the contract visible.
    assert ms["total"] < 40_000
    assert estimate_attention_tokens(0, 0)["total"] == 1


def _shared_stem_crossing_wrap_fixture():
    """3 curves on one stem, one crossing, one horizontal wrap-style jump (no `None`)."""
    h, w = 800, 600
    stem = [(300.0, 20.0), (300.0, 260.0)]
    a = [np.asarray(stem + [(60.0, 760.0)], dtype=np.float64)]
    b = [np.asarray(stem + [(300.0, 300.0), (560.0, 300.0), (560.0, 720.0)], dtype=np.float64)]
    c = [np.asarray([(70.0, 700.0), (530.0, 100.0)], dtype=np.float64)]
    curves = [a, b, c]

    def _ridge():
        import cv2

        acc = np.zeros((h, w), dtype=np.uint8)
        for curve in curves:
            for part in curve:
                acc = cv2.polylines(acc, [np.round(part).astype(np.int32)], False, 255, 3)
        return np.clip(cv2.GaussianBlur(acc.astype(np.float32) / 255.0, (0, 0), 1.4), 0.0, 1.0)

    masks = [rasterize_parts(curve, h, w, stride=1, radius=1.4) for curve in curves]
    return h, w, curves, b, masks, _ridge()


def test_shared_stem_crossing_and_wrap_jump_scores_above_098() -> None:
    h, w, curves, wrap_curve, masks, ridge = _shared_stem_crossing_wrap_fixture()
    pred = decode_masks_to_curves(masks, ridge, mask_stride=1, mask_thr=0.5)
    assert len(pred) == 3, "each instance must survive as its own curve"
    pq = score_window_pq(curves, pred, h, w)
    assert pq is not None and pq > 0.98, pq
    # I1: the horizontal jump must be inside one part, not a `None` gap.
    wrap_pred = decode_masks_to_curves([masks[1]], ridge, mask_stride=1, mask_thr=0.5)
    assert len(wrap_pred) == 1
    assert not any(x is None for x in wrap_pred[0]), "wrap jump must not insert None"
    parts = trace_mask_polylines(masks[1])
    assert any(float(np.ptp(p[:, 0])) > 200.0 for p in parts)
    assert score_window_pq([wrap_curve], wrap_pred, h, w) > 0.98


def test_score_window_pq_returns_none_without_gt() -> None:
    ridge = np.zeros((50, 50), dtype=np.float32)
    assert score_window_pq([], [], 50, 50) is None
    assert decode_masks_to_curves([np.zeros((50, 50), bool)], ridge) == []


def test_local_zone_rects_clip_to_scored_band() -> None:
    win = ScoringWindow(1, 1600, 3200, 1600 - CONTEXT_PX, 3200 + CONTEXT_PX)
    rects = local_zone_rects([[0, 1000, 300, 4000]], win, 300)
    assert rects.shape == (1, 4)
    assert rects[0, 1] == win.y_score0 - win.y_ctx0
    assert rects[0, 3] == win.y_score1 - win.y_ctx0


def test_overfit_gate_requires_threshold_and_min_windows() -> None:
    ok = overfit_gate_decision([0.95] * 12, threshold=0.90, min_windows=10)
    assert ok["passed"] is True
    assert ok["n_windows"] == 12
    too_few = overfit_gate_decision([0.99] * 5, threshold=0.90, min_windows=10)
    assert too_few["passed"] is False
    too_low = overfit_gate_decision([0.85] * 12, threshold=0.90, min_windows=10)
    assert too_low["passed"] is False
    nothing = overfit_gate_decision([None, None], threshold=0.90, min_windows=1)
    assert nothing["passed"] is False and nothing["mean_pq"] == 0.0


def test_augment_v2_channels_only_touches_frozen_maps() -> None:
    from src.window_query_segmenter import augment_v2_channels

    rng0 = np.random.default_rng(0)
    x7 = rng0.random((7, 24, 32)).astype(np.float32)
    before = x7.copy()
    out = augment_v2_channels(x7, np.random.default_rng(1), channel_drop_p=0.0)
    assert out is x7
    # RGB + rel_x must be untouched, the three frozen v2 channels must move.
    assert np.array_equal(x7[:4], before[:4])
    assert not np.array_equal(x7[4:], before[4:])
    assert float(x7[4:].min()) >= 0.0 and float(x7[4:].max()) <= 1.0


def test_augment_v2_channels_dropout_can_zero_a_channel() -> None:
    from src.window_query_segmenter import augment_v2_channels

    x7 = np.ones((7, 8, 8), dtype=np.float32)
    augment_v2_channels(x7, np.random.default_rng(0), noise_std=0.0, channel_drop_p=1.0)
    assert np.array_equal(x7[4:], np.zeros((3, 8, 8), dtype=np.float32))
    assert np.array_equal(x7[:4], np.ones((4, 8, 8), dtype=np.float32))


# --- Oracle decode regression: GT band -> decode -> Curve-PQ ----------------

def _oracle_pq(curve_parts, h: int, w: int) -> tuple[float, int]:
    """Rasterise one GT curve at stride 4, decode it and score it at full resolution."""
    import cv2

    acc = np.zeros((h, w), dtype=np.uint8)
    for part in curve_parts:
        acc = cv2.polylines(acc, [np.round(part).astype(np.int32)], False, 255, 3)
    ridge = np.clip(cv2.GaussianBlur(acc.astype(np.float32) / 255.0, (0, 0), 1.4), 0.0, 1.0)
    mask = rasterize_parts(curve_parts, h, w)
    pred = decode_masks_to_curves([mask], ridge, mask_stride=4, mask_thr=0.5)
    pq = score_window_pq([curve_parts], pred, h, w)
    assert pq is not None
    return float(pq), len(pred)


def _spiky_sawtooth(amp_fn, y_spikes, *, x0: float = 300.0, y_end: float = 620.0, rise: int = 6):
    pts = [(x0, 20.0)]
    for i, y in enumerate(y_spikes):
        a = amp_fn(i)
        pts += [(x0, float(y)), (x0 + a, float(y + rise // 2)), (x0, float(y + rise))]
    pts.append((x0 + 30.0, y_end))
    return [np.asarray(pts, dtype=np.float64)]


def test_oracle_sawtooth_short_spikes_20_40px() -> None:
    parts = _spiky_sawtooth(lambda i: (20.0, 40.0, 30.0, -25.0, -40.0)[i % 5], range(80, 600, 60))
    pq, n = _oracle_pq(parts, 640, 800)
    assert n == 1 and pq > 0.96, pq


def test_oracle_sawtooth_long_spikes_60_200px() -> None:
    parts = _spiky_sawtooth(lambda i: (60.0, 200.0, 120.0, -90.0, -200.0)[i % 5], range(80, 600, 80))
    pq, n = _oracle_pq(parts, 640, 800)
    assert n == 1 and pq > 0.96, pq


def test_oracle_slanted_curve() -> None:
    parts = [np.asarray([(100.0, 20.0), (500.0, 620.0)], dtype=np.float64)]
    pq, n = _oracle_pq(parts, 640, 800)
    assert n == 1 and pq > 0.96, pq
    steep = [np.asarray([(100.0, 20.0), (140.0, 300.0), (60.0, 620.0)], dtype=np.float64)]
    pq, n = _oracle_pq(steep, 640, 800)
    assert n == 1 and pq > 0.96, pq


def test_oracle_wrap_around_jump_stays_one_part() -> None:
    parts = [
        np.asarray(
            [(700.0, 20.0), (700.0, 300.0), (60.0, 310.0), (60.0, 620.0)],
            dtype=np.float64,
        )
    ]
    pq, n = _oracle_pq(parts, 640, 800)
    assert n == 1 and pq > 0.96, pq
    import cv2

    mask = rasterize_parts(parts, 640, 800)
    assert not any(x is None for x in decode_masks_to_curves([mask], np.zeros((640, 800), np.float32), mask_stride=4, mask_thr=0.5)[0])


def test_trace_single_instance_centres_slanted_run_and_keeps_spike_apex() -> None:
    m = np.zeros((40, 100), dtype=bool)
    for y in range(40):
        m[y, 20 + y : 24 + y] = True  # 4-px wide slanted band, centre = 21.5 + y
    p = trace_mask_polylines(m, min_points=3)[0]
    assert np.allclose(p[:, 0], 21.5 + p[:, 1], atol=0.51)
    s = np.zeros((20, 100), dtype=bool)
    s[:, 30] = True
    s[10, 30:41] = True  # one-row spike to x=40
    q = trace_mask_polylines(s, min_points=3)[0]
    assert q[:, 0].max() == 40.0


def test_snap_parts_to_ridge_keeps_point_below_min_prob() -> None:
    ridge = np.zeros((20, 60), dtype=np.float32)
    ridge[:, 35] = 0.05
    line = np.column_stack([np.full(20, 32.0), np.arange(20, dtype=float)])
    assert np.allclose(snap_parts_to_ridge([line], ridge, tau=4.0)[0], line)
    ridge[:, 35] = 0.6
    assert np.allclose(snap_parts_to_ridge([line], ridge, tau=4.0)[0][:, 0], 35.0, atol=0.51)


def test_snap_parts_to_ridge_preserves_y_and_skips_horizontal_jump() -> None:
    h, w = 80, 300
    ridge = np.ones((h, w), dtype=np.float32) * 0.9
    # Horizontal jump from x=40 to x=260 on y=40.5: |dx/dy| >> 6 -> untouched, dy=0 everywhere.
    jump = np.array([[40.0, 10.5], [40.0, 40.5], [260.0, 40.5], [260.0, 70.5]], dtype=np.float64)
    snapped = snap_parts_to_ridge([jump], ridge, tau=2.5, min_prob=0.18)[0]
    assert np.allclose(snapped[:, 1], jump[:, 1]), "y coordinates must never shift (dy=0)"
    assert snapped[1, 0] == 40.0 and snapped[2, 0] == 260.0, "horizontal jump endpoints must not be snapped"


def test_trace_mask_polylines_single_instance_ignores_distant_noise_island() -> None:
    h, w = 320, 560
    curve = [np.column_stack([np.full(260, 60.0), np.arange(30, 290, dtype=np.float64)])]
    mask = rasterize_parts(curve, h, w, stride=4, radius=2.5)
    # Inject a stray noise island ~400 px (100 stride-4 cells) away on overlapping rows.
    mask[25:28, 115:118] = True
    ridge = rasterize_parts(curve, h, w, stride=1, radius=1.5).astype(np.float32)
    decoded = decode_masks_to_curves([mask], ridge, mask_stride=4, mask_thr=0.5)
    assert len(decoded) == 1
    xs = [pt[0] for pt in decoded[0] if pt is not None]
    assert max(xs) < 100.0, f"noise island pulled curve to x={max(xs)}"
    pq = score_window_pq([curve], decoded, h, w)
    assert pq is not None and pq > 0.98, pq


def test_instance_targets_drop_short_boundary_stubs_below_min_len() -> None:
    h, w = 400, 300
    win = ScoringWindow(index=1, y_score0=64, y_score1=336, y_ctx0=0, y_ctx1=h)
    valid_curve = [np.column_stack([np.full(250, 80.0), np.arange(80, 330, dtype=np.float64)])]
    # Spans 85 px in context+band, but only 20 px inside [y_score0=64, y_score1=336] (< MIN_LEN=50).
    short_stub = [np.column_stack([np.full(85, 200.0), np.arange(0, 85, dtype=np.float64)])]
    tgt = build_window_instance_targets([valid_curve, short_stub], [[0, 0, w, h]], win, w)
    assert tgt["n_curves"] == 1
