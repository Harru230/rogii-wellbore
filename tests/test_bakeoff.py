"""CPU unit tests for `scripts/run_bakeoff.py`."""
from __future__ import annotations

import numpy as np

from scripts.run_bakeoff import (
    DEFAULT_B11_WINDOWS_JSON,
    apply_flip_aug_c2t,
    apply_flip_aug_denseflux,
    apply_v2_trap1_dropout,
    check_disk_guard,
    load_b11_eval_windows,
    parse_stop_hhmm_deadline,
)
import pytest
from src.dense_flux_emb import build_dense_flux_emb_targets
from src.window_query_segmenter import ScoringWindow


def test_flip_aug_denseflux_exact_equivariance():
    H, W = 128, 128
    win = ScoringWindow(index=0, y_score0=0, y_score1=H, y_ctx0=0, y_ctx1=H)
    c1 = [np.array([[30.0, 10.0], [90.0, 118.0]])]
    rgb = np.full((H, W, 3), 255, dtype=np.uint8)
    zone = [[0.0, 0.0, float(W), float(H)]]
    tg = build_dense_flux_emb_targets([c1], zone, win, W, rgb)

    x8 = np.zeros((8, H, W), dtype=np.float32)
    x8[3] = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]

    # H-flip: flux_x must negate and point toward flipped curve; rel_x -> 1 - rel_x
    x_h, tg_h = apply_flip_aug_denseflux(x8, tg, do_hflip=True, do_vflip=False)
    assert np.allclose(x_h[3, 0], np.linspace(0.0, 1.0, W), atol=1e-6)
    c1_h = [np.array([[W - 2 - 30.0, 10.0], [W - 2 - 90.0, 118.0]])]
    tg_ref_h = build_dense_flux_emb_targets([c1_h], zone, win, W, rgb)
    both_m = (tg_h["flux_mask"] > 0) & (tg_ref_h["flux_mask"] > 0)
    assert both_m.sum() > 20
    fh = tg_h["flux_gt"].astype(np.float32)
    fr = tg_ref_h["flux_gt"].astype(np.float32)
    cos_h = float((fh[0, both_m] * fr[0, both_m] + fh[1, both_m] * fr[1, both_m]).mean())
    cos_h_wrong = float(((-fh[0, both_m]) * fr[0, both_m] + fh[1, both_m] * fr[1, both_m]).mean())
    assert cos_h > 0.94 and cos_h_wrong < 0.0, f"H-flip DeepFlux mismatch: cos={cos_h}, wrong={cos_h_wrong}"

    # V-flip: flux_y must negate and align with vertically flipped curve
    _, tg_v = apply_flip_aug_denseflux(x8, tg, do_hflip=False, do_vflip=True)
    c1_v = [np.array([[30.0, H - 2 - 10.0], [90.0, H - 2 - 118.0]])]
    tg_ref_v = build_dense_flux_emb_targets([c1_v], zone, win, W, rgb)
    both_v = (tg_v["flux_mask"] > 0) & (tg_ref_v["flux_mask"] > 0)
    assert both_v.sum() > 20
    fv = tg_v["flux_gt"].astype(np.float32)
    frv = tg_ref_v["flux_gt"].astype(np.float32)
    cos_v = float((fv[0, both_v] * frv[0, both_v] + fv[1, both_v] * frv[1, both_v]).mean())
    cos_v_wrong = float((fv[0, both_v] * frv[0, both_v] + (-fv[1, both_v]) * frv[1, both_v]).mean())
    assert cos_v > 0.94 and cos_v > cos_v_wrong + 0.30, f"V-flip DeepFlux alignment={cos_v} vs wrong={cos_v_wrong}"


def test_trap1_v2_dropout_preserves_rgb_relx_inzone():
    rng = np.random.default_rng(7)
    x8 = np.full((8, 64, 64), 0.75, dtype=np.float32)
    out = apply_v2_trap1_dropout(x8, rng, p_drop=1.0)
    assert np.array_equal(out[:4], x8[:4])
    assert np.array_equal(out[7], x8[7])
    assert not np.array_equal(out[4:7], x8[4:7])


def test_flip_aug_c2t_rel_x_and_masks():
    x8 = np.zeros((8, 32, 32), dtype=np.float32)
    x8[3] = np.linspace(0.0, 1.0, 32, dtype=np.float32)[None, :]
    m = np.zeros((1, 8, 8), dtype=np.float32)
    m[0, 1, 2] = 1.0
    ov = np.zeros((8, 8), dtype=np.float32)
    vz = np.ones((8, 8), dtype=np.float32)
    xf, mf, _, _ = apply_flip_aug_c2t(x8, m, ov, vz, do_hflip=True, do_vflip=True)
    assert np.allclose(xf[3, 0], np.linspace(0.0, 1.0, 32), atol=1e-6)
    assert mf[0, 6, 5] == 1.0 and mf[0, 1, 2] == 0.0


def test_load_b11_eval_windows_parses_80_windows():
    import os
    if not os.path.isdir("/home/adamp/rogii_data/train_images_b11"):
        return
    wins = load_b11_eval_windows("/home/adamp/rogii_data", DEFAULT_B11_WINDOWS_JSON)
    assert len(wins) == 80
    assert all(w["win"].height > 0 and w["w"] > 0 for w in wins)


def test_disk_guard_and_stop_hhmm(tmp_path):
    res = check_disk_guard(min_free_gb=0.01, paths=(str(tmp_path),))
    assert str(tmp_path) in res and res[str(tmp_path)] > 0.01
    with pytest.raises(RuntimeError):
        check_disk_guard(min_free_gb=1e9, paths=(str(tmp_path),))
    assert parse_stop_hhmm_deadline("") == float("inf")
    import time
    dl = parse_stop_hhmm_deadline("05:25")
    assert dl > time.time() + 60.0
