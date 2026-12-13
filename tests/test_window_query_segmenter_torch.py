"""Torch tests for Phase 5 (model shapes, loss, frozen v2 channels).

Skipped on CPU-only hosts without torch/timm; runs on the A6000 machine:
    pytest -q tests/test_window_query_segmenter_torch.py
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
    INPUT_CHANNEL_NAMES,
    MULTISCALE_ATTN_STRIDES,
    N_QUERIES,
    build_window_query_segmenter,
    compute_frozen_v2_maps,
    estimate_attention_tokens,
    hungarian_curve_matching,
    select_query_masks,
    window_query_loss,
)


def _tiny_input(h: int = 256, w: int = 320):
    torch = pytest.importorskip("torch")
    return torch.rand(1, len(INPUT_CHANNEL_NAMES), h, w)


def test_model_forward_shapes_and_independent_sigmoid_masks() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    model = build_window_query_segmenter(pretrained=False, n_queries=N_QUERIES).eval()
    x = _tiny_input()
    with torch.no_grad():
        out = model(x)
    assert out["mask_logits"].shape == (1, N_QUERIES, 256 // 4, 320 // 4)
    assert out["objectness_logits"].shape == (1, N_QUERIES)
    probs = torch.sigmoid(out["mask_logits"])
    assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0
    # independent sigmoid: a softmax across queries would force rows to sum to 1
    assert not torch.allclose(probs.sum(dim=1), torch.ones_like(probs[:, 0]), atol=1e-3)


def test_multiscale_attention_shapes_and_memory_contract() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    model = build_window_query_segmenter(
        pretrained=False, n_queries=N_QUERIES, attn_strides=MULTISCALE_ATTN_STRIDES
    ).eval()
    assert model.attn_strides == (16, 32)
    assert len(model.mem_proj) == 2
    assert model.level_emb.shape == (2, 256)
    x = _tiny_input()
    # No `no_grad` here: this test also checks that both levels reach the loss.
    out = model(x)
    assert out["mask_logits"].shape == (1, N_QUERIES, 256 // 4, 320 // 4)
    # The decoder key/value length must be exactly the sum of both levels.
    budget = estimate_attention_tokens(256, 320, MULTISCALE_ATTN_STRIDES)
    with torch.no_grad():
        tokens = [f.shape[-2] * f.shape[-1] for f in model.encoder(x)]
    assert budget["per_stride"][16] == tokens[2]
    assert budget["per_stride"][32] == tokens[3]
    # Level embeddings and per-level projections must receive gradients.
    out["mask_logits"].float().mean().backward()
    assert model.mem_proj[0].weight.grad is not None
    assert model.mem_proj[1].weight.grad is not None
    assert model.level_emb.grad is not None


def test_loss_is_finite_and_backpropagates() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    model = build_window_query_segmenter(pretrained=False, n_queries=N_QUERIES)
    x = _tiny_input()
    out = model(x)
    q, h4, w4 = out["mask_logits"].shape[1:]
    k = 3
    gt = torch.zeros(1, k, h4, w4)
    gt[0, 0, 10:120, 20:40] = 1.0
    gt[0, 1, 30:200, 60:90] = 1.0
    gt[0, 2, 5:200, 200:230] = 1.0
    obj = torch.ones(1, k)
    overlap = ((gt.sum(1, keepdim=True) > 1).float())
    valid = torch.ones(1, h4, w4)
    loss, parts = window_query_loss(out, gt, obj, overlap, valid)
    assert np.isfinite(parts["loss"])
    assert parts["n_matched"] >= 1
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_hungarian_pairs_are_one_to_one() -> None:
    torch = pytest.importorskip("torch")
    prob = torch.rand(1, 5, 8, 8)
    gt = torch.zeros(1, 3, 8, 8)
    gt[0, :, 1:4, 1:4] = 1.0
    pairs = hungarian_curve_matching(prob, gt, torch.rand(1, 5))
    assert len(pairs) == 3
    assert len({qi for qi, _ in pairs}) == 3
    assert len({kj for _, kj in pairs}) == 3


def test_padded_window_keeps_model_and_gt_masks_aligned() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from scripts.train_phase5_query_inst import _to_torch

    model = build_window_query_segmenter(pretrained=False, n_queries=6).eval()
    x = np.random.rand(len(INPUT_CHANNEL_NAMES), 250, 310).astype(np.float32)
    tgt = {
        "masks": np.zeros((2, 63, 78), dtype=np.float16),
        "objectness": np.ones(2, dtype=np.float32),
        "overlap": np.zeros((63, 78), dtype=np.float16),
        "valid": np.ones((63, 78), dtype=np.float16),
    }
    x_t, gt = _to_torch([x], [tgt], "cpu")
    assert x_t.shape[-2:] == (256, 320)
    with torch.no_grad():
        out = model(x_t)
    # The model emits `n_queries` masks while GT has `k` curves; only the batch
    # and the spatial size (padded to /32) have to agree.
    assert out["mask_logits"].shape[0] == gt["masks"].shape[0] == 1
    assert out["mask_logits"].shape[-2:] == gt["masks"].shape[-2:]
    loss, parts = window_query_loss(out, gt["masks"], gt["obj"], gt["overlap"], gt["valid"])
    assert np.isfinite(parts["loss"])


def test_select_query_masks_crops_padding() -> None:
    torch = pytest.importorskip("torch")
    pred = {
        "mask_logits": torch.full((1, 2, 10, 10), 10.0),
        "objectness_logits": torch.full((1, 2), 5.0),
    }
    masks = select_query_masks(pred, obj_thr=0.5, mask_thr=0.5, min_area=1, crop_hw=(21, 21))
    assert len(masks) == 2
    assert masks[0].shape == (6, 6)


def test_select_query_masks_respects_thresholds() -> None:
    torch = pytest.importorskip("torch")
    pred = {
        "mask_logits": torch.tensor([[[[10.0, -10.0], [-10.0, -10.0]]] * 2]),
        "objectness_logits": torch.tensor([[5.0, -5.0]]),
    }
    masks = select_query_masks(pred, obj_thr=0.5, mask_thr=0.5, min_area=1)
    assert len(masks) == 1
    assert bool(masks[0][0, 0])


def test_compute_frozen_v2_maps_shape_and_range() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from scripts.train_a100_convnext_v2 import build_convnext_v2_unet

    v2 = build_convnext_v2_unet(pretrained=False).eval()
    for p in v2.parameters():
        p.requires_grad_(False)
    rgb = np.full((96, 160, 3), 240, dtype=np.uint8)
    rx = np.rint(np.linspace(0.0, 255.0, 160)).astype(np.uint8)
    maps = compute_frozen_v2_maps(v2, rgb, rx, "cpu", tile_h=64, context=16, amp_dtype="")
    assert maps.shape == (3, 96, 160)
    assert maps.dtype == np.float16
    assert float(maps.min()) >= 0.0 and float(maps.max()) <= 1.0
    assert torch.isfinite(torch.from_numpy(maps.astype(np.float32))).all()


def test_loss_recovers_sparse_masks_in_a_few_steps() -> None:
    """Regression for the A6000 plateau: dice froze at 0.94-0.99 (coefficient ~0.02).

    The un-normalised focal term summed ~99 % background and collapsed every
    logit before Dice could pull the matched queries up. With class balancing
    the same tiny problem must be solved in ~100 Adam steps.
    """
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    q, h, w = 6, 96, 128
    logits = torch.nn.Parameter(torch.full((1, q, h, w), -4.0))
    obj_logits = torch.nn.Parameter(torch.zeros(1, q))
    gt = torch.zeros(1, 2, h, w)
    gt[0, 0, 8:88, 20:21] = 1.0  # ~1.3 % foreground, like a real curve band
    gt[0, 1, 8:88, 100:101] = 1.0
    gt_obj = torch.ones(1, 2)
    overlap = torch.zeros(1, h, w)
    valid = torch.ones(1, h, w)
    opt = torch.optim.Adam([logits, obj_logits], lr=0.05)
    parts: dict[str, float] = {}
    for _ in range(120):
        opt.zero_grad()
        loss, parts = window_query_loss(
            {"mask_logits": logits, "objectness_logits": obj_logits},
            gt,
            gt_obj,
            overlap,
            valid,
        )
        loss.backward()
        opt.step()
    # Point sampling stratifies half the cells onto GT foreground, so the
    # class-balanced BCE must fall and Dice must rise without a huge pos_weight.
    assert parts["n_matched"] == 2
    assert parts["mask_bce"] < 2.5, parts
    assert parts["dice_coef"] > 0.5, parts
    pred = {"mask_logits": logits.detach(), "objectness_logits": obj_logits.detach()}
    masks = select_query_masks(pred, obj_thr=0.5, mask_thr=0.45, min_area=1)
    assert len(masks) >= 2, "objectness must clear the inference threshold after the overfit steps"


def test_objectness_targets_follow_non_diagonal_hungarian_matches() -> None:
    """Regression for P0-1: matched queries 17 & 29 must receive positive obj targets, not 0 & 1."""
    torch = pytest.importorskip("torch")
    q, h, w = 36, 32, 32
    gt = torch.zeros(1, 2, h, w)
    gt[0, 0, 4:28, 6:8] = 1.0
    gt[0, 1, 4:28, 22:24] = 1.0
    mask_logits = torch.full((1, q, h, w), -8.0)
    mask_logits[0, 17] = torch.where(gt[0, 0] > 0.5, 8.0, -8.0)
    mask_logits[0, 29] = torch.where(gt[0, 1] > 0.5, 8.0, -8.0)
    obj_logits = torch.zeros((1, q), requires_grad=True)
    loss, parts = window_query_loss(
        {"mask_logits": mask_logits, "objectness_logits": obj_logits},
        gt,
        torch.ones(1, 2),
        torch.zeros(1, h, w),
        torch.ones(1, h, w),
    )
    assert parts["n_matched"] == 2
    loss.backward()
    grad = obj_logits.grad[0]
    # Negative gradient wrt logit pushes logit UP (target = 1.0); positive pushes DOWN (target = 0.0).
    assert float(grad[17]) < 0.0 and float(grad[29]) < 0.0
    assert float(grad[0]) > 0.0 and float(grad[1]) > 0.0


def test_chimera_union_mask_has_much_higher_dice_and_bce_loss_than_single_curve() -> None:
    """Regression for P0-2: copying all 4 curves as one chimera must incur far worse Dice and BCE."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(7)
    q, k, h, w = 8, 4, 128, 256
    gt = torch.zeros(1, k, h, w)
    for i, x0 in enumerate((30, 90, 150, 210)):
        gt[0, i, 8:120, x0 : x0 + 1] = 1.0
    union_gt = gt[0].max(dim=0).values
    clean_logits = torch.full((1, q, h, w), -10.0)
    for i in range(k):
        clean_logits[0, i] = torch.where(gt[0, i] > 0.5, 10.0, -10.0)
    chimera_logits = clean_logits.clone()
    chimera_logits[0, 0] = torch.where(union_gt > 0.5, 10.0, -10.0)

    obj_logits = torch.full((1, q), -4.0)
    obj_logits[0, :k] = 4.0
    overlap = torch.zeros(1, h, w)
    valid = torch.ones(1, h, w)
    gt_obj = torch.ones(1, k)

    _, parts_clean = window_query_loss(
        {"mask_logits": clean_logits, "objectness_logits": obj_logits}, gt, gt_obj, overlap, valid
    )
    _, parts_chimera = window_query_loss(
        {"mask_logits": chimera_logits, "objectness_logits": obj_logits}, gt, gt_obj, overlap, valid
    )
    assert parts_chimera["dice"] > parts_clean["dice"] + 0.12, (parts_clean, parts_chimera)
    assert parts_chimera["mask_bce"] > parts_clean["mask_bce"] * 3.0, (parts_clean, parts_chimera)


def test_compute_frozen_v2_maps_batched_matches_single_tile_batch() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from scripts.train_a100_convnext_v2 import build_convnext_v2_unet

    v2 = build_convnext_v2_unet(pretrained=False).eval()
    for p in v2.parameters():
        p.requires_grad_(False)
    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 255, size=(224, 128, 3), dtype=np.uint8)
    rx = np.rint(np.linspace(0.0, 255.0, 128)).astype(np.uint8)
    m_batched = compute_frozen_v2_maps(v2, rgb, rx, "cpu", tile_h=64, context=16, amp_dtype="", tile_batch=8)
    m_single = compute_frozen_v2_maps(v2, rgb, rx, "cpu", tile_h=64, context=16, amp_dtype="", tile_batch=1)
    assert m_batched.shape == (3, 224, 128) and m_batched.dtype == np.float16
    assert np.allclose(m_batched.astype(np.float32), m_single.astype(np.float32), atol=1e-2)
