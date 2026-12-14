"""CPU unit tests for Priority 2 (`src/dense_flux_emb.py`)."""
from __future__ import annotations

import numpy as np
import torch

from src.dense_flux_emb import (
    build_dense_flux_emb_net,
    build_dense_flux_emb_targets,
    decode_flux_emb_window,
    dense_flux_emb_loss,
)
from src.window_query_segmenter import ScoringWindow, score_window_pq


def test_build_targets_flux_points_toward_centerline():
    H, W = 256, 256
    win = ScoringWindow(index=0, y_score0=0, y_score1=H, y_ctx0=0, y_ctx1=H)
    c1 = [np.array([[80.0, 20.0], [80.0, 230.0]])]
    c2 = [np.array([[92.0, 20.0], [92.0, 230.0]])]
    rgb = np.full((H, W, 3), 255, dtype=np.uint8)
    rgb[20:230, 180:182] = 0  # unannotated dark gridline -> hard_neg_ink
    zone = [[0.0, 0.0, float(W), float(H)]]

    tg = build_dense_flux_emb_targets([c1, c2], zone, win, W, rgb)
    assert tg["n_curves"] == 2
    assert tg["pair_dist"][0, 1] < 8.0  # 12px = 6 cells at stride=2
    assert tg["hard_neg_ink"][60, 90] == 1  # x=180 -> s2=90

    # On centerline (x=40), DeepFlux must be supervised as (0, 0) so centerline mass stays pinned!
    assert tg["flux_mask"][60, 40] == 1
    assert abs(float(tg["flux_gt"][0, 60, 40])) < 1e-5 and abs(float(tg["flux_gt"][1, 60, 40])) < 1e-5
    # At s2 x=38 (left of curve 1 at x=40), DeepFlux fx must point RIGHT (+1.0)!
    assert tg["flux_mask"][60, 38] == 1
    assert float(tg["flux_gt"][0, 60, 38]) > 0.95
    # At s2 x=48 (right of curve 2 at x=46), DeepFlux fx must point LEFT (-1.0)!
    assert tg["flux_mask"][60, 48] == 1
    assert float(tg["flux_gt"][0, 60, 48]) < -0.95


def test_dense_flux_emb_net_forward_backward():
    torch.manual_seed(0)
    net = build_dense_flux_emb_net(backbone="resnet18", pretrained=False, emb_dim=16)
    x8 = torch.rand(1, 8, 128, 128)
    out = net(x8)
    assert out["fg_logit"].shape == (1, 1, 64, 64)
    assert out["flux_xy"].shape == (1, 2, 64, 64)
    assert out["emb_16"].shape == (1, 16, 64, 64)
    assert out["mult2_logit"].shape == (1, 1, 64, 64)

    win = ScoringWindow(index=0, y_score0=0, y_score1=128, y_ctx0=0, y_ctx1=128)
    c1 = [np.array([[30.0, 10.0], [90.0, 118.0]])]
    c2 = [np.array([[90.0, 10.0], [30.0, 118.0]])]
    rgb = np.full((128, 128, 3), 255, dtype=np.uint8)
    tg_np = build_dense_flux_emb_targets([c1, c2], [[0.0, 0.0, 128.0, 128.0]], win, 128, rgb)
    tg_t = {k: torch.from_numpy(v) for k, v in tg_np.items() if isinstance(v, np.ndarray)}

    loss, met = dense_flux_emb_loss(out, tg_t)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in net.parameters())


def test_oracle_decode_flux_emb_crossing_and_parallel():
    """Oracle GT test: X-crossing + parallel curve must decode cleanly with PQ > 0.95."""
    H, W = 400, 400
    win = ScoringWindow(index=0, y_score0=0, y_score1=H, y_ctx0=0, y_ctx1=H)
    c1 = [np.array([[80.0, 20.0], [220.0, 380.0]])]
    c2 = [np.array([[220.0, 20.0], [80.0, 380.0]])]
    c3 = [np.array([[300.0, 20.0], [300.0, 380.0]])]
    c4 = [np.array([[314.0, 20.0], [314.0, 380.0]])]  # 14px parallel close curve!
    gt_curves = [c1, c2, c3, c4]
    rgb = np.full((H, W, 3), 255, dtype=np.uint8)
    zone = [[0.0, 0.0, float(W), float(H)]]

    tg = build_dense_flux_emb_targets(gt_curves, zone, win, W, rgb)
    fg = tg["fg_gt"].astype(np.float32)
    flux = tg["flux_gt"].astype(np.float32)
    h2, w2 = fg.shape
    emb = np.zeros((16, h2, w2), dtype=np.float32)
    for k in range(4):
        m = tg["inst_id"] == (k + 1)
        emb[k, m] = 1.0

    # Upsample fg to full-res ridge proxy
    ridge = np.repeat(np.repeat(fg, 2, axis=0), 2, axis=1)
    pred_curves = decode_flux_emb_window(fg, flux, emb, ridge, hi_thr=0.50, lo_thr=0.30)
    pq = score_window_pq(gt_curves, pred_curves, H, W, zone=zone)
    assert pq is not None and pq >= 0.95, f"Expected oracle PQ >= 0.95 on crossing+parallel, got {pq}"
