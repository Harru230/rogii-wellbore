"""Unit tests for `v2 convnext_tiny.fb_in1k` 10-channel multi-task targets, flip equivariance & gradients."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
V2_TRAIN_PATH = ROOT / "scripts" / "train_a100_convnext_v2.py"
V2_COLAB_PATH = ROOT / "scripts" / "colab_run_a100_convnext_v2.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v2_scripts_parse_and_split_hygiene():
    ast.parse(V2_TRAIN_PATH.read_text(encoding="utf-8"), filename=str(V2_TRAIN_PATH))
    ast.parse(V2_COLAB_PATH.read_text(encoding="utf-8"), filename=str(V2_COLAB_PATH))
    m2 = _load("train_a100_convnext_v2", V2_TRAIN_PATH)
    c2 = _load("colab_run_a100_convnext_v2", V2_COLAB_PATH)

    assert m2.validate_train_batches(["b01", "b10"]) == ["b01", "b10"]
    with pytest.raises(ValueError):
        m2.validate_train_batches(["b01", "b11"])
    with pytest.raises(ValueError):
        m2.validate_train_batches(["b12"])

    assert c2.should_extract_train_member("train_curves_b01.csv") is True
    assert c2.should_extract_train_member("train_images_b10/abc.tif") is True
    assert c2.should_extract_train_member("train_curves_b11.csv") is False
    assert c2.should_extract_train_member("train_images_b11/abc.tif") is False
    assert c2.should_extract_train_member("train_masks_b01/abc.png") is False


def test_valley_sep_mult2_and_hard_neg_ink():
    m2 = _load("train_a100_convnext_v2", V2_TRAIN_PATH)
    hh, ww = 256, 256
    z_arr = np.array([[20.0, 20.0, 236.0, 236.0]], dtype=np.float64)

    # 1. Single isolated zig-zag curve: valley_sep and mult2_prob must be identically 0.0
    img1 = np.full((hh, ww, 3), 255, dtype=np.uint8)
    # Dark grid ink inside zone away (>5 px) from GT, plus outside-zone dark ink
    img1[60:200, 180:182] = (30, 30, 30)  # dark vertical ink far inside zone
    img1[5:12, 30:100] = (30, 30, 30)     # dark ink outside zone

    iso_curve = [np.array([[80.0, 30.0], [110.0, 120.0], [75.0, 210.0]], dtype=np.float64)]
    tg1, zm1 = m2.build_crop_targets_v2_f16(img1, [iso_curve], z_arr, 0, 0, hh, ww, crop_w=256, crop_h=256)
    assert float(tg1[2].max()) == 0.0, f"Single curve had non-zero valley_sep={float(tg1[2].max())}"
    assert float(tg1[3].max()) == 0.0, f"Single curve had non-zero mult2_prob={float(tg1[3].max())}"
    assert zm1[1, 120, 180] == 1, "Dark ink far inside zone should trigger hard_neg_ink"
    assert zm1[1, 8, 60] == 0, "Dark ink outside zone must NOT trigger hard_neg_ink"

    # 2. Two parallel GT curves 5 px apart (x=90 and x=95): valley_sep peaks > 0.70 in gap x=92..93
    par_a = [np.array([[90.0, 40.0], [90.0, 200.0]], dtype=np.float64)]
    par_b = [np.array([[95.0, 40.0], [95.0, 200.0]], dtype=np.float64)]
    tg2, _ = m2.build_crop_targets_v2_f16(img1, [par_a, par_b], z_arr, 0, 0, hh, ww, crop_w=256, crop_h=256)
    gap_peak = float(tg2[2, 100:140, 92:94].max())
    assert gap_peak > 0.70, f"Expected valley_sep gap peak > 0.70, got {gap_peak:.4f}"

    # 3. Shared stem where two curves overlap: mult2_prob > 0.85
    stem_a = [np.array([[100.0, 40.0], [120.0, 100.0], [120.0, 200.0]], dtype=np.float64)]
    stem_b = [np.array([[140.0, 40.0], [120.0, 100.0], [120.0, 200.0]], dtype=np.float64)]
    tg3, _ = m2.build_crop_targets_v2_f16(img1, [stem_a, stem_b], z_arr, 0, 0, hh, ww, crop_w=256, crop_h=256)
    assert float(tg3[3, 150, 120]) > 0.85, f"Expected mult2_prob > 0.85 on shared stem, got {float(tg3[3, 150, 120]):.4f}"


def test_flip_equivariance_all_10_channels():
    m2 = _load("train_a100_convnext_v2", V2_TRAIN_PATH)
    hh, ww = 600, 1200
    crop_h, crop_w = m2.CROP_H, m2.CROP_W

    # Asymmetric crossing curves + wrap-jump segment strictly inside active (hh, ww)
    img_act = np.full((hh, ww, 3), 255, dtype=np.uint8)
    img_act[100:500, 900] = (40, 40, 40)
    z_arr = np.array([[50.0, 40.0, 1100.0, 560.0]], dtype=np.float64)

    curves = [
        [np.array([[200.0, 60.0], [500.0, 480.0]], dtype=np.float64)],
        [np.array([[520.0, 80.0], [260.0, 460.0]], dtype=np.float64)],
        [np.array([[800.0, 300.0], [220.0, 305.0], [260.0, 500.0]], dtype=np.float64)],
    ]
    tg_orig, zm_orig = m2.build_crop_targets_v2_f16(img_act, curves, z_arr, 0, 0, hh, ww)
    x_batch = np.full((1, crop_h, crop_w, 4), 255, dtype=np.uint8)
    x_batch[0, :hh, :ww, :3] = img_act
    gx = np.rint(np.linspace(0.0, 255.0, ww)).astype(np.uint8)
    x_batch[0, :, :ww, 3] = gx[None, :]
    hw_b = np.array([[hh, ww]], dtype=np.int16)

    for do_v, do_h in ((True, False), (False, True), (True, True)):
        _, tg_f, zm_f = m2.flip_active_crops_v2_np(x_batch, tg_orig[None], zm_orig[None], hw_b, do_vflip=do_v, do_hflip=do_h)

        # Geometrically flip curves, zone, and image around active [:hh, :ww]
        img_g = img_act.copy()
        z_g = z_arr.copy()
        curves_g = [[p.copy() for p in c] for c in curves]
        if do_v:
            img_g = img_g[::-1, :, :]
            y0_z, y1_z = z_g[:, 1].copy(), z_g[:, 3].copy()
            z_g[:, 1] = hh - y1_z
            z_g[:, 3] = hh - y0_z
            for c in curves_g:
                for p in c:
                    p[:, 1] = (hh - 1.0) - p[:, 1]
        if do_h:
            img_g = img_g[:, ::-1, :]
            x0_z, x1_z = z_g[:, 0].copy(), z_g[:, 2].copy()
            z_g[:, 0] = ww - x1_z
            z_g[:, 2] = ww - x0_z
            for c in curves_g:
                for p in c:
                    p[:, 0] = (ww - 1.0) - p[:, 0]

        tg_reb, zm_reb = m2.build_crop_targets_v2_f16(img_g, curves_g, z_g, 0, 0, hh, ww)

        # Scalar density channels + in_zone + active masks match tightly
        for ch in (0, 1, 2, 3, 4, 5):
            diff = np.abs(tg_f[0, ch, :hh, :ww].astype(np.float32) - tg_reb[ch, :hh, :ww].astype(np.float32))
            assert float(diff.mean()) < 1e-3, f"Mean flip mismatch ch={ch} ({do_v},{do_h}): {diff.mean():.5f}"

        # Dual downward tangents match everywhere both targets are valid away from 1px rasterized edges
        valid_both = (
            ((tg_f[0, 6:8, :hh, :ww].astype(np.float32) ** 2).sum(axis=0) > 0.5)
            & ((tg_reb[6:8, :hh, :ww].astype(np.float32) ** 2).sum(axis=0) > 0.5)
            & (tg_reb[0, :hh, :ww].astype(np.float32) > 0.85)
        )
        assert valid_both.sum() > 200
        for ch in (6, 7, 8, 9):
            t_diff = np.abs(tg_f[0, ch, :hh, :ww].astype(np.float32)[valid_both] - tg_reb[ch, :hh, :ww].astype(np.float32)[valid_both])
            assert float(np.median(t_diff)) <= 0.02, f"Tangent flip mismatch ch={ch} ({do_v},{do_h}): med={np.median(t_diff):.4f}"


def test_v2_architecture_and_fp16_guards():
    src = V2_TRAIN_PATH.read_text(encoding="utf-8")
    assert 'BACKBONE = "convnext_tiny.fb_in1k"' in src
    assert "OUT_CHANNELS = 10" in src
    assert 'dtype=torch.float16' in src
    assert "torch.bfloat16" not in src
    assert "clip_grad_norm_(net.parameters(), 2.0)" in src
    assert "nn.Conv2d(48, OUT_CHANNELS, kernel_size=1)" in src

    nb = (ROOT / "notebooks" / "rogii_a100_colab_v2_convnext.ipynb").read_text(encoding="utf-8")
    assert "rogii_repo_bundle_v2.tar.gz" in nb
    assert "runtime.unassign()" in nb


def test_convnext_v2_forward_and_loss_finite():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    m2 = _load("train_a100_convnext_v2", V2_TRAIN_PATH)
    net = m2.build_convnext_v2_unet(pretrained=False)
    x = torch.rand(1, 4, 256, 256, dtype=torch.float32)
    tg = torch.zeros(1, m2.OUT_CHANNELS, 256, 256, dtype=torch.float32)
    tg[:, 0, 100:150, 128] = 1.0
    tg[:, 1, 100:150, 128] = 1.0
    tg[:, 4, 20:230, 20:230] = 1.0
    tg[:, 7, 100:150, 128] = 1.0
    tg[:, 9, 100:150, 128] = 1.0
    zm = torch.zeros(1, 3, 256, 256, dtype=torch.uint8)
    zm[:, 0, 20:230, 20:230] = 1
    zm[:, 2, :, :] = 1

    out = net(x)
    assert out.shape == (1, 10, 256, 256)
    loss = m2.zone_loss_v2(out, tg, zm)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert len(grads) > 10
    assert all(torch.isfinite(g).all() for g in grads)
