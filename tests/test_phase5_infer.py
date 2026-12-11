"""CPU/mock tests for the Phase 5 whole-well inference core (`src/phase5_infer.py`)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase5_infer import (
    clip_parts_to_band,
    constant_map_fn,
    curves_to_json,
    fuse_predictions,
    infer_well,
    numpy_select_masks,
    pad_to_stride,
    predict_window,
    ridge_predictor,
)
from src.window_query_segmenter import plan_scoring_windows, rasterize_parts, score_window_pq


def _fixture(h: int = 640, w: int = 480):
    """Two curves sharing a stem plus a horizontal jump; ridge matches the drawing."""
    import cv2

    stem = [(0.30 * w, 10.0), (0.30 * w, 0.42 * h)]
    a = [np.asarray(stem + [(0.10 * w, h - 10.0)], dtype=np.float64)]
    b = [np.asarray(stem + [(0.30 * w, 0.45 * h), (0.92 * w, 0.45 * h), (0.92 * w, h - 10.0)], dtype=np.float64)]
    curves = [a, b]
    masks = [rasterize_parts(c, h, w, stride=1, radius=1.3) for c in curves]
    acc = np.zeros((h, w), dtype=np.uint8)
    for c in curves:
        for part in c:
            acc = cv2.polylines(acc, [np.round(part).astype(np.int32)], False, 255, 3)
    ridge = np.clip(cv2.GaussianBlur(acc.astype(np.float32) / 255.0, (0, 0), 1.3), 0.0, 1.0)
    image = np.full((h, w, 3), 250, dtype=np.uint8)
    image[:, :, 1] = np.clip(255.0 - 80.0 * ridge, 0, 255).astype(np.uint8)
    zone = np.asarray([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)
    return image, zone, curves, ridge


def test_pad_to_stride_is_zero_padding_and_reports_original() -> None:
    x = np.ones((7, 101, 77), dtype=np.float32)
    padded, orig = pad_to_stride(x, 32)
    assert orig == (101, 77)
    assert padded.shape == (7, 128, 96)
    assert np.all(padded[:, :101, :77] == 1.0)
    assert np.all(padded[:, 101:, :] == 0.0)
    same, _ = pad_to_stride(np.ones((7, 64, 96), dtype=np.float32), 32)
    assert same.shape == (7, 64, 96)


def test_fuse_predictions_averages_masks_and_objectness() -> None:
    p1 = {"mask_prob": np.zeros((2, 4, 5), np.float32), "obj": np.array([0.2, 0.8], np.float32)}
    p2 = {"mask_prob": np.ones((2, 4, 5), np.float32), "obj": np.array([0.4, 0.6], np.float32)}
    fused = fuse_predictions([p1, p2])
    assert fused["n_passes"] == 2
    assert np.allclose(fused["mask_prob"], 0.5)
    assert np.allclose(fused["obj"], [0.3, 0.7])


def test_vflip_tta_is_equivariant_for_flip_symmetric_predictor() -> None:
    _, _, _, ridge = _fixture()
    x7 = np.zeros((7, ridge.shape[0], ridge.shape[1]), np.float32)
    x7[4] = ridge
    pred = predict_window(ridge_predictor(stride=4), x7, tta_vflip=True)
    base = ridge_predictor(stride=4)(x7)
    assert pred["n_passes"] == 2
    assert np.allclose(pred["mask_prob"], base["mask_prob"], atol=1e-5)
    assert np.allclose(pred["obj"], base["obj"])


def test_numpy_select_masks_crops_padded_border() -> None:
    prob = np.zeros((2, 10, 10), np.float32)
    prob[0, :8, :8] = 1.0
    prob[1, 9, 9] = 1.0
    masks = numpy_select_masks(
        {"mask_prob": prob, "obj": np.ones(2, np.float32)},
        obj_thr=0.5,
        mask_thr=0.5,
        min_area=1,
        crop_hw=(34, 34),  # ceil(34/4)=9 -> last row/col dropped
    )
    assert len(masks) == 1
    assert masks[0].shape == (9, 9)


def test_clip_parts_to_band_keeps_boundary_and_removes_context() -> None:
    part = np.asarray([[0.0, 0.0], [10.0, 100.0]], dtype=np.float64)
    clipped = clip_parts_to_band([part], 25.0, 75.0)
    assert len(clipped) == 1
    assert np.isclose(clipped[0][0, 1], 25.0) and np.isclose(clipped[0][-1, 1], 75.0)
    assert np.isclose(clipped[0][0, 0], 2.5) and np.isclose(clipped[0][-1, 0], 7.5)
    assert clip_parts_to_band([part], 200.0, 300.0) == []


def _single_fixture():
    """One curve: vertical stem -> horizontal wrap-style jump -> vertical drop."""
    import cv2

    h, w = 640, 480
    curve = [np.asarray(
        [(0.30 * w, 10.0), (0.30 * w, 0.42 * h), (0.30 * w, 0.50 * h),
         (0.92 * w, 0.50 * h), (0.92 * w, h - 10.0)],
        dtype=np.float64,
    )]
    acc = cv2.polylines(np.zeros((h, w), np.uint8), [np.round(curve[0]).astype(np.int32)], False, 255, 3)
    ridge = np.clip(cv2.GaussianBlur(acc.astype(np.float32) / 255.0, (0, 0), 1.3), 0.0, 1.0)
    image = np.full((h, w, 3), 250, np.uint8)
    image[:, :, 1] = np.clip(255.0 - 80.0 * ridge, 0, 255).astype(np.uint8)
    zone = np.asarray([[0.0, 0.0, float(w), float(h)]], np.float64)
    return image, zone, [curve], ridge


def test_infer_well_end_to_end_with_vflip_tta_and_window_clipping() -> None:
    image, zone, curves, ridge = _single_fixture()
    out, diag = infer_well(
        image,
        zone,
        ridge_predictor(stride=4, channel=4, thr=0.5),
        constant_map_fn(
            ridge,
            width=image.shape[1],
            y_offsets=[w.y_ctx0 for w in plan_scoring_windows(image.shape[0], zone, window_h=400, context=32)],
        ),
        window_h=400,
        context=32,
        tta_vflip=True,
        return_diagnostics=True,
    )
    assert diag["n_windows"] == 2
    assert diag["tta_vflip"] is True
    assert all(w["n_passes"] == 2 for w in diag["windows"])
    assert len(out) == 1, "the two window halves must stitch into one instance"
    # window clipping means the two windows contribute disjoint y ranges
    ys = [pt[1] for c in out for pt in c if pt is not None]
    assert min(ys) >= 0.0 and max(ys) <= image.shape[0]
    pq = score_window_pq(curves, out, image.shape[0], image.shape[1], zone=zone)
    assert pq is not None and pq > 0.95, pq
    # the horizontal jump must remain a real segment, never a None gap
    jump = [c for c in out if any(pt is not None and abs(pt[1] - 0.45 * image.shape[0]) < 2.0 for pt in c)]
    assert jump and not any(x is None for x in jump[0])


def test_curves_to_json_rounds_and_keeps_none() -> None:
    curves = [[[1.4, 2.6], None, [3.6, 4.4]]]
    assert curves_to_json(curves) == "[[[1,3],null,[4,4]]]"
    assert curves_to_json([], round_decimals=None) == "[]"


def test_chains_to_curves_keeps_objectness_aligned() -> None:
    from src.phase5_infer import chains_to_curves

    a = np.asarray([[10.0, 0.0], [10.0, 100.0]])
    b = np.asarray([[50.0, 0.0], [50.0, 100.0]])
    chains = [
        {"pieces": {0: [a]}, "objs": [0.9]},
        {"pieces": {0: [np.zeros((1, 2))]}, "objs": [0.1]},  # too short -> no curve
        {"pieces": {0: [b]}, "objs": [0.7, 0.5]},
    ]
    curves, objs = chains_to_curves(chains, return_objs=True)
    assert len(curves) == len(objs) == 2
    assert objs == [pytest.approx(0.9), pytest.approx(0.6)]
