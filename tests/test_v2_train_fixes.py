"""Unit tests for v2 ConvNeXt training fixes (active-region flips, OneCycleLR step budget, GroupNorm)."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
from PIL import Image


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_train_v2_convnext.py"


def _load_v2_module():
    spec = importlib.util.spec_from_file_location("kaggle_train_v2_convnext", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_flip_active_crops_preserves_right_and_bottom_padding():
    mod = _load_v2_module()
    B, H, W = 2, 64, 80
    hw = np.array([[30, 40], [64, 48]], dtype=np.int16)

    rng = np.random.default_rng(7)
    x = np.full((B, H, W, 4), 255, dtype=np.uint8)
    tg = np.zeros((B, 4, H, W), dtype=np.float16)
    zm = np.zeros((B, 1, H, W), dtype=np.uint8)

    # Crop 0: active partial height (30) & width (40), wide-well partial x/W CoordConv [0..150]
    x[0, :30, :40, :3] = rng.integers(0, 200, size=(30, 40, 3), dtype=np.uint8)
    x[0, :, :40, 3] = np.rint(np.linspace(0, 150, 40)).astype(np.uint8)[None, :]
    tg[0, 0, :30, :40] = rng.uniform(0.1, 1.0, size=(30, 40)).astype(np.float16)
    tg[0, 1, :30, :40] = rng.uniform(0.0, 0.8, size=(30, 40)).astype(np.float16)
    tg[0, 2, :30, :40] = rng.uniform(-1.0, 1.0, size=(30, 40)).astype(np.float16)
    tg[0, 3, :30, :40] = rng.uniform(-1.0, 1.0, size=(30, 40)).astype(np.float16)
    zm[0, 0, :30, :40] = 1

    # Crop 1: full height (64), narrow-well partial width (48), full x/W CoordConv [0..255]
    x[1, :64, :48, :3] = rng.integers(10, 220, size=(64, 48, 3), dtype=np.uint8)
    x[1, :, :48, 3] = np.rint(np.linspace(0, 255, 48)).astype(np.uint8)[None, :]
    tg[1, :, :64, :48] = rng.uniform(-0.9, 0.9, size=(4, 64, 48)).astype(np.float16)
    zm[1, 0, :64, :48] = 1

    # H-flip only
    xh, tgh, zmh = mod.flip_active_crops_np(x, tg, zm, hw, do_vflip=False, do_hflip=True)
    for arr in (xh, tgh, zmh):
        assert arr.flags["C_CONTIGUOUS"]
    for i, (hh, ww) in enumerate(hw.tolist()):
        assert (xh[i, :, ww:, :] == 255).all()
        assert (xh[i, hh:, :, :3] == 255).all()
        assert (tgh[i, :, :, ww:] == 0).all()
        assert (tgh[i, :, hh:, :] == 0).all()
        assert (zmh[i, :, :, ww:] == 0).all()
        assert (zmh[i, :, hh:, :] == 0).all()
        np.testing.assert_array_equal(xh[i, :hh, :ww, :3], x[i, :hh, :ww, :3][:, ::-1, :])
        expected_coord = np.uint8(255) - x[i, :, :ww, 3][:, ::-1]
        np.testing.assert_array_equal(xh[i, :, :ww, 3], expected_coord)
        assert np.all(np.diff(xh[i, 0, :ww, 3].astype(np.int32)) >= 0)
        np.testing.assert_array_equal(tgh[i, :3, :hh, :ww], tg[i, :3, :hh, :ww][:, :, ::-1])
        np.testing.assert_array_equal(tgh[i, 3, :hh, :ww], -tg[i, 3, :hh, :ww][:, ::-1])
        np.testing.assert_array_equal(zmh[i, :, :hh, :ww], zm[i, :, :hh, :ww][:, :, ::-1])

    # V-flip only
    xv, tgv, zmv = mod.flip_active_crops_np(x, tg, zm, hw, do_vflip=True, do_hflip=False)
    for i, (hh, ww) in enumerate(hw.tolist()):
        assert (xv[i, :, ww:, :] == 255).all()
        assert (xv[i, hh:, :, :3] == 255).all()
        assert (tgv[i, :, :, ww:] == 0).all()
        assert (tgv[i, :, hh:, :] == 0).all()
        assert (zmv[i, :, :, ww:] == 0).all()
        assert (zmv[i, :, hh:, :] == 0).all()
        np.testing.assert_array_equal(xv[i, :hh, :ww, :3], x[i, :hh, :ww, :3][::-1, :, :])
        np.testing.assert_array_equal(xv[i, :, :ww, 3], x[i, :, :ww, 3])
        np.testing.assert_array_equal(tgv[i, :3, :hh, :ww], tg[i, :3, :hh, :ww][:, ::-1, :])
        np.testing.assert_array_equal(tgv[i, 3, :hh, :ww], -tg[i, 3, :hh, :ww][::-1, :])
        np.testing.assert_array_equal(zmv[i, :, :hh, :ww], zm[i, :, :hh, :ww][:, ::-1, :])

    # Both V-flip and H-flip restore sin(2*theta) sign after double reflection
    xvh, tgvh, zmvh = mod.flip_active_crops_np(x, tg, zm, hw, do_vflip=True, do_hflip=True)
    for i, (hh, ww) in enumerate(hw.tolist()):
        assert (xvh[i, :, ww:, :] == 255).all()
        assert (xvh[i, hh:, :, :3] == 255).all()
        np.testing.assert_array_equal(tgvh[i, 3, :hh, :ww], tg[i, 3, :hh, :ww][::-1, ::-1])
        np.testing.assert_array_equal(zmvh[i, :, :hh, :ww], zm[i, :, :hh, :ww][:, ::-1, ::-1])


def test_worker_sample_well_returns_active_hw_and_clean_padding(tmp_path: Path):
    mod = _load_v2_module()
    W, H = 600, 500
    rng = np.random.default_rng(123)
    img = rng.integers(20, 230, size=(H, W, 3), dtype=np.uint8)
    img_path = tmp_path / "small_well.tif"
    Image.fromarray(img).save(img_path)

    curves = [[[120, 20], [180, 250], [140, 480]]]
    zones = [[0, 0, W, H]]
    xs, tg, zm, hw = mod.worker_sample_well(
        (str(img_path), json.dumps(curves), json.dumps(zones), "small_well", 0)
    )

    assert hw.shape == (mod.CROPS_PER_WELL, 2)
    assert np.all(hw == np.array([[H, W]], dtype=np.int16))
    assert (xs[:, :, W:, :] == 255).all()
    assert (xs[:, H:, :, :3] == 255).all()
    assert (zm[:, :, :, W:] == 0).all()
    assert (zm[:, :, H:, :] == 0).all()

    xf, tgf, zmf = mod.flip_active_crops_np(xs, tg, zm, hw, do_vflip=True, do_hflip=True)
    assert (xf[:, :, W:, :] == 255).all()
    assert (xf[:, H:, :, :3] == 255).all()
    assert (tgf[:, :, :, W:] == 0).all()
    assert (tgf[:, :, H:, :] == 0).all()
    assert (zmf[:, :, :, W:] == 0).all()
    assert (zmf[:, :, H:, :] == 0).all()


def test_compute_total_optimizer_steps_matches_simulated_loop():
    mod = _load_v2_module()
    cases = [
        (5498, 1100, 4, 16, 6, 2),
        (5498, 5498, 6, 16, 6, 1),
        (50, 17, 3, 8, 5, 2),  # odd remainder chunk drops trailing b_len < n_gpus=2
        (10, 10, 2, 16, 6, 1),
    ]
    for n_train, wpe, epochs, chunk, cpw, n_gpus in cases:
        total_steps, steps_per_ep, micro_batch, grad_accum = mod.compute_total_optimizer_steps(
            n_train, wpe, epochs, chunk, cpw, n_gpus
        )
        ep_n = min(wpe, n_train)
        sim_total = 0
        sim_sched_calls = 0
        for _ in range(epochs):
            sim_ep = 0
            for c0 in range(0, ep_n, chunk):
                n_crops = min(chunk, ep_n - c0) * cpw
                accum_cnt = 0
                for s_idx in range(0, n_crops, micro_batch):
                    b_len = min(micro_batch, n_crops - s_idx)
                    if n_gpus > 1 and b_len < n_gpus:
                        continue
                    accum_cnt += 1
                    if accum_cnt == grad_accum:
                        sim_ep += 1
                        if sim_sched_calls + 1 < total_steps:
                            sim_sched_calls += 1
                        accum_cnt = 0
                if accum_cnt > 0:
                    sim_ep += 1
                    if sim_sched_calls + 1 < total_steps:
                        sim_sched_calls += 1
            assert sim_ep == steps_per_ep
            sim_total += sim_ep
        assert sim_total == total_steps
        assert sim_sched_calls == total_steps - 1


def test_v2_uses_groupnorm_and_sigma_c_15():
    mod = _load_v2_module()
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_convnext_tiny_unet"
    )
    fn_src = ast.get_source_segment(src, fn_node)
    assert fn_src is not None
    assert "BatchNorm2d" not in fn_src
    assert "GroupNorm" in fn_src

    for ch in (32, 48, 64, 96, 128, 256):
        g = mod._gn_groups(ch)
        assert ch % g == 0
        assert g == 8

    sig = inspect.signature(mod.build_crop_targets_f16)
    assert sig.parameters["sigma_c"].default == 1.5
