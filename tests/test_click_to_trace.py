"""CPU unit tests for Priority 1 (`src/click_to_trace.py`)."""
from __future__ import annotations

import numpy as np
import torch

from src.click_to_trace import (
    build_8ch_window_input,
    build_click_to_trace_net,
    click_to_trace_loss,
    infer_window_click_to_trace,
    pad_to_multiple,
    sample_training_prompts,
)
from src.window_query_segmenter import ScoringWindow, rasterize_parts


def test_sample_training_prompts_isolated_and_hard_negatives():
    h4, w4 = 64, 64
    m1 = np.zeros((h4, w4), dtype=np.float32)
    m2 = np.zeros((h4, w4), dtype=np.float32)
    # Shared stem in y=20..40, x=30; distinct branches in y=5..20 and y=40..60
    m1[5:21, 15] = 1.0
    m1[20:41, 30] = 1.0
    m1[40:60, 15] = 1.0
    m2[5:21, 45] = 1.0
    m2[20:41, 30] = 1.0
    m2[40:60, 45] = 1.0
    gt_masks = np.stack([m1, m2], axis=0)
    overlap = ((m1 + m2) >= 2).astype(np.float32)
    valid_zone = np.zeros((h4, w4), dtype=np.float32)
    valid_zone[4:60, 8:56] = 1.0
    v2_c10_s4 = np.clip(m1 + m2, 0.0, 1.0)
    v2_c10_s4[10:50, 2] = 0.8  # outside-zone curve
    v2_c10_s4[10:50, 52] = 0.6  # unannotated ink inside zone
    rgb_s4 = np.full((h4, w4, 3), 255, dtype=np.uint8)
    rgb_s4[10:50, 2] = 0
    rgb_s4[10:50, 52] = 0

    rng = np.random.default_rng(123)
    res = sample_training_prompts(
        gt_masks, overlap, valid_zone, (4, 60), v2_c10_s4, rgb_s4, rng, max_pos=8, n_neg=4
    )
    assert res["prompt_xy"].shape == (8, 2)  # 4 pos + 4 neg
    assert int((res["gt_valid"] > 0.5).sum()) == 4
    assert int((res["gt_valid"] < 0.5).sum()) == 4
    assert res["gt_masks"][res["gt_valid"] < 0.5].max() == 0.0


def test_click_to_trace_net_forward_backward_and_chimera_penalty():
    torch.manual_seed(0)
    # Use tiny convnext_atto / resnet18 for fast CPU unit test
    net = build_click_to_trace_net(backbone="resnet18", pretrained=False, grad_checkpointing=False)
    x8 = torch.rand(1, 8, 128, 128)
    pts = torch.tensor([[8.0, 10.0], [20.0, 16.0], [2.0, 2.0]], dtype=torch.float32)
    out = net(x8, pts)
    assert out["mask_logits"].shape == (3, 32, 32)
    assert out["valid_logits"].shape == (3,)
    assert out["fg_logit"].shape == (1, 1, 32, 32)

    m1 = torch.zeros(32, 32)
    m1[4:28, 8] = 1.0
    m2 = torch.zeros(32, 32)
    m2[4:28, 20] = 1.0
    gt_m = torch.stack([m1, m2, torch.zeros(32, 32)], dim=0)
    gt_v = torch.tensor([1.0, 1.0, 0.0])
    all_u = torch.clamp(m1 + m2, 0.0, 1.0)
    ov = torch.zeros(32, 32)
    vz = torch.ones(32, 32)

    loss, met = click_to_trace_loss(out, gt_m, gt_v, all_u, ov, vz, num_bce_pts=512)
    assert torch.isfinite(loss)
    loss.backward()
    grad_ok = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in net.parameters())
    assert grad_ok

    # Verify clean single-curve logit beats chimera (union of m1+m2) on prompt 0
    clean_logits = torch.where(m1 > 0.5, 4.0, -4.0)
    chim_logits = torch.where(all_u > 0.5, 4.0, -4.0)
    out_clean = {
        "mask_logits": torch.stack([clean_logits, torch.where(m2 > 0.5, 4.0, -4.0), torch.full((32, 32), -4.0)]),
        "valid_logits": torch.tensor([4.0, 4.0, -4.0]),
        "fg_logit": torch.zeros(1, 1, 32, 32),
    }
    out_chim = {
        "mask_logits": torch.stack([chim_logits, chim_logits, torch.full((32, 32), -4.0)]),
        "valid_logits": torch.tensor([4.0, 4.0, -4.0]),
        "fg_logit": torch.zeros(1, 1, 32, 32),
    }
    l_clean, m_clean = click_to_trace_loss(out_clean, gt_m, gt_v, all_u, ov, vz, num_bce_pts=512)
    l_chim, m_chim = click_to_trace_loss(out_chim, gt_m, gt_v, all_u, ov, vz, num_bce_pts=512)
    assert l_clean.item() < l_chim.item() - 1.0
    assert m_clean["dice_coef"] > m_chim["dice_coef"] + 0.25


def test_greedy_inference_recovers_shared_stem_pair():
    """Verify greedy uncovered-ridge inference natively outputs BOTH curves sharing a stem."""
    H, W = 256, 256
    h4, w4 = H // 4, W // 4
    # Curve A: left branch y=16..100 x=40, shared stem y=100..220 x=128
    p_a = np.array([[40.0, 16.0], [40.0, 96.0], [128.0, 104.0], [128.0, 224.0]])
    # Curve B: right branch y=16..100 x=216, shared stem y=100..220 x=128
    p_b = np.array([[216.0, 16.0], [216.0, 96.0], [128.0, 104.0], [128.0, 224.0]])
    m_a = rasterize_parts([p_a], H, W, stride=4, radius=2.5)
    m_b = rasterize_parts([p_b], H, W, stride=4, radius=2.5)

    class _OracleClickModel:
        def encode(self, x8):
            return {
                "fg_logit": torch.full((1, 1, h4, w4), -4.0),
                "v2_s4": x8[:, 4:8, ::4, ::4],
            }

        def decode_prompts(self, enc, pts):
            cx, cy = int(round(float(pts[0, 0]))), int(round(float(pts[0, 1])))
            # Return curve A if click is closer to left branch, else curve B
            if cx < w4 // 2:
                m = m_a
            else:
                m = m_b
            ml = torch.where(torch.from_numpy(m), 5.0, -5.0).unsqueeze(0)
            return {"mask_logits": ml, "valid_logits": torch.tensor([5.0])}

    rgb = np.full((H, W, 3), 255, dtype=np.uint8)
    v2 = np.zeros((4, H, W), dtype=np.float32)
    v2[0] = np.repeat(np.repeat((m_a | m_b).astype(np.float32), 4, axis=0), 4, axis=1)
    v2[2] = np.repeat(np.repeat((m_a & m_b).astype(np.float32), 4, axis=0), 4, axis=1)
    v2[3] = 1.0  # all in zone
    x8 = build_8ch_window_input(rgb, v2)
    win = ScoringWindow(index=0, y_score0=0, y_score1=H, y_ctx0=0, y_ctx1=H)
    curves, info = infer_window_click_to_trace(_OracleClickModel(), x8, v2[0], win, device="cpu", use_bf16=False)
    assert len(curves) == 2
    assert info["n_masks"] == 2
