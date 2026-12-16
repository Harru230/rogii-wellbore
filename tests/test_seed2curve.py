"""Unit tests for Seed2Curve (TEST A)."""
import numpy as np
import torch

from src.seed2curve import (
    Seed2CurveNet,
    apply_synthetic_1bit_palette_aug,
    build_4ch_strip_input,
    build_4ch_window_input,
    decode_seed2curve_1d_guided,
    decode_seed2curve_dual,
    plan_vertical_strips,
    seed2curve_loss,
)


def test_seed2curve_forward_loss_and_decode():
    net = Seed2CurveNet(pretrained=False, grad_checkpointing=False).eval()
    rgb = np.full((128, 160, 3), 240, dtype=np.uint8)
    rgb[:, 40:43] = 20
    rgb[:, 100:103] = 30
    x4 = build_4ch_window_input(rgb)
    x_t = torch.from_numpy(x4[None])

    enc = net.encode_image(x_t)
    seeds = torch.tensor([[41.0, 64.0], [101.0, 80.0]], dtype=torch.float32)
    out = net.decode_seeds(enc, seeds, chunk_k=2)

    assert out["mask_logit"].shape == (2, 64, 80)
    assert out["row_x_logit"].shape == (2, 64, 80)
    assert out["row_present_logit"].shape == (2, 64)

    mask_gt = torch.zeros((2, 64, 80), dtype=torch.float32)
    mask_gt[0, :, 20] = 1.0
    mask_gt[1, :, 50] = 1.0
    other_gt = torch.zeros_like(mask_gt)
    other_gt[0, :, 50] = 1.0
    other_gt[1, :, 20] = 1.0
    z = torch.ones((64, 80), dtype=torch.float32)
    rp = torch.ones((2, 64), dtype=torch.float32)
    rx = torch.full((2, 64), 20, dtype=torch.long)
    rx[1, :] = 50
    rx[0, 10] = -100  # wrap row ignored

    loss, met = seed2curve_loss(out, mask_gt, other_gt, z, rp, rx)
    assert torch.isfinite(loss)
    assert "f1_2d" in met

    # Verify decoder produces valid curve from clean synthetic prediction
    mp = np.zeros((64, 80), dtype=np.float32)
    mp[5:58, 20] = 0.9
    rxl = np.full((64, 80), -5.0, dtype=np.float32)
    rxl[5:58, 20] = 5.0
    rpp = np.zeros(64, dtype=np.float32)
    rpp[5:58] = 0.95
    c = decode_seed2curve_dual(mp, rxl, rpp, stride=2, min_len=50.0)
    assert c is not None and len(c) >= 20
    ml = np.where(mp > 0.5, 4.0, -4.0).astype(np.float32)
    c1d = decode_seed2curve_1d_guided(ml, rxl, rpp, stride=2, min_len=50.0)
    assert c1d is not None and len(c1d) >= 20

    strips = plan_vertical_strips(1700, strip_w=1024, overlap=64)
    assert strips == [(0, 1024), (676, 1700)]
    x4s = build_4ch_strip_input(rgb[:, :100], x0=50, full_w=160)
    assert x4s.shape == (4, 128, 100)

    rng = np.random.default_rng(7)
    aug = apply_synthetic_1bit_palette_aug(rgb, rng, p_aug=1.0)
    assert aug.shape == rgb.shape and aug.dtype == np.uint8
