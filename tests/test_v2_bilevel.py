"""Unit tests for Step 0 (`scripts/finetune_v2_bilevel.py`)."""
from __future__ import annotations

import numpy as np
from PIL import Image
import pytest

from scripts.finetune_v2_bilevel import (
    _read_crops_from_well,
    augment_domain_crop_rgb,
    build_stratified_epoch_schedule,
    compute_schedule_steps,
)
from scripts.train_a100_convnext_v2 import validate_train_batches


def test_augment_domain_crop_rgb_real_modes_preserved():
    rng = np.random.default_rng(123)
    img = np.full((64, 96, 3), 255, dtype=np.uint8)
    img[10:20, 10:80] = 0
    for src_mode, exp_tag in (("1", 1), ("P", 2), ("L", 3)):
        out, tag = augment_domain_crop_rgb(img, src_mode, rng, p_domain_aug=1.0)
        assert tag == exp_tag
        assert np.array_equal(out, img)


def test_augment_domain_crop_rgb_synthetic_modes_valid():
    rng = np.random.default_rng(42)
    # Build a synthetic color log with white background, gray grid, red and blue curves
    img = np.full((128, 160, 3), 250, dtype=np.uint8)
    img[:, ::16] = (180, 180, 180)
    img[20:110, 40:43] = (200, 20, 20)
    img[20:110, 90:93] = (20, 40, 210)

    seen_tags = set()
    for _ in range(120):
        out, tag = augment_domain_crop_rgb(img, "RGB", rng, p_domain_aug=0.80)
        assert out.shape == img.shape and out.dtype == np.uint8
        seen_tags.add(tag)
        if tag == 1:
            uniq = np.unique(out)
            assert set(uniq.tolist()).issubset({0, 255})
            assert np.array_equal(out[:, :, 0], out[:, :, 1])
            assert np.array_equal(out[:, :, 1], out[:, :, 2])
        elif tag == 2:
            n_col = len(np.unique(out.reshape(-1, 3), axis=0))
            assert n_col <= 32
        elif tag == 3:
            assert np.array_equal(out[:, :, 0], out[:, :, 1])
            assert np.array_equal(out[:, :, 1], out[:, :, 2])
    assert seen_tags == {0, 1, 2, 3}


def test_stratified_epoch_schedule_coverage_and_counts():
    jobs = []
    for i in range(10):
        jobs.append((f"p1_{i}", "[]", "[]", f"w1_{i}", "1", 1800, 10000))
    for i in range(8):
        jobs.append((f"pp_{i}", "[]", "[]", f"wp_{i}", "P", 900, 10000))
    for i in range(2):
        jobs.append((f"pl_{i}", "[]", "[]", f"wl_{i}", "L", 1700, 10000))
    for i in range(60):
        jobs.append((f"pr_{i}", "[]", "[]", f"wr_{i}", "RGB", 1700, 10000))

    scheds = build_stratified_epoch_schedule(
        jobs, epochs=3, mode_1_mult=3, mode_p_mult=3, mode_l_mult=5, rgb_per_epoch=20, seed=7
    )
    assert len(scheds) == 3
    seen_rgb = set()
    for ep_list in scheds:
        modes = [jobs[i][4] for i in ep_list]
        assert modes.count("1") == 30
        assert modes.count("P") == 24
        assert modes.count("L") == 10
        assert modes.count("RGB") == 20
        ep_rgb = [i for i in ep_list if jobs[i][4] == "RGB"]
        assert len(set(ep_rgb)) == 20
        seen_rgb.update(ep_rgb)
    # 3 epochs * 20 RGB/ep covers all 60 RGB wells exactly once!
    assert len(seen_rgb) == 60

    tot, per_ep = compute_schedule_steps(scheds, 0, well_chunk=16, crops_per_well=6, micro_batch=8, grad_accum=1)
    assert tot == sum(per_ep) and tot > 0


def test_forbids_b11_b12():
    with pytest.raises(ValueError):
        validate_train_batches(["b01", "b11"])
    with pytest.raises(ValueError):
        validate_train_batches(["b01", "b12"])


def test_read_crops_from_well_matches_pil_all_modes(tmp_path):
    rng = np.random.default_rng(99)
    rgb = rng.integers(0, 256, size=(120, 140, 3), dtype=np.uint8)
    boxes = [(0, 0, 64, 48), (30, 50, 80, 60)]

    for mode_tag, im in (
        ("rgb", Image.fromarray(rgb, mode="RGB")),
        ("pal", Image.fromarray(rgb, mode="RGB").quantize(colors=16)),
        ("bit1", Image.fromarray(rgb, mode="RGB").convert("1")),
    ):
        p = tmp_path / f"sample_{mode_tag}.tif"
        im.save(p, compression="tiff_deflate" if mode_tag != "bit1" else "raw")
        got = _read_crops_from_well(str(p), 140, 120, boxes)
        with Image.open(p) as ref_im:
            for (x0, y0, ww, hh), c in zip(boxes, got):
                ref = np.asarray(ref_im.crop((x0, y0, x0 + ww, y0 + hh)).convert("RGB"), dtype=np.uint8)
                assert c.shape == ref.shape and c.dtype == np.uint8
                assert np.array_equal(c, ref), f"Mismatch for {mode_tag}"
