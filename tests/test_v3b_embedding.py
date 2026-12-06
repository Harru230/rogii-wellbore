"""Tests for `src/v3b_embedding.py` (12D embedding head, instance targets, chimera run splitter, stop-gate)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase4_linker_ranker import extract_atomic_reeb_graph
from src.reeb_v9_fast import _extract_runs, split_bimodal_runs_fast
from src.v3b_embedding import (
    EMB_DIM,
    EMB_EDGE_FEATURE_NAMES,
    build_convnext_v3b_unet,
    build_crop_instance_targets_v3b,
    compute_arc_embeddings,
    compute_edge_embedding_features,
    discriminative_embedding_loss_v3b,
    evaluate_v3b_stopgate_decision,
    load_v2_weights_into_v3b,
    split_runs_by_embedding,
)


def test_v3b_weight_transfer_and_unit_norm(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from scripts.train_a100_convnext_v2 import build_convnext_v2_unet

    v2_net = build_convnext_v2_unet(pretrained=False).eval()
    ckpt_p = tmp_path / "v2_mock.pt"
    torch.save({"model": v2_net.state_dict()}, ckpt_p)

    v3b_net = build_convnext_v3b_unet(pretrained=False, emb_dim=EMB_DIM).eval()
    info = load_v2_weights_into_v3b(v3b_net, ckpt_p)
    assert info["loaded"] > 0
    assert info["emb_head_init"] > 0

    x = torch.rand(1, 4, 128, 128)
    with torch.no_grad():
        out_v2 = v2_net(x)
        out_v3, emb = v3b_net(x, return_emb=True)

    assert torch.max(torch.abs(out_v2 - out_v3)).item() < 1e-5
    assert emb.shape == (1, EMB_DIM, 128, 128)
    norms = torch.linalg.norm(emb, dim=1)
    assert torch.max(torch.abs(norms - 1.0)).item() < 1e-4


def test_build_crop_instance_targets_v3b_crossing() -> None:
    H, W = 128, 128
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    c1 = [np.array([[20.0, 20.0], [108.0, 108.0]], dtype=np.float64)]
    c2 = [np.array([[108.0, 20.0], [20.0, 108.0]], dtype=np.float64)]

    tg, zm, inst_id, ov_mask = build_crop_instance_targets_v3b(
        img, [c1, c2], z_arr, x0=0, y0=0, hh=H, ww=W, crop_w=W, crop_h=H
    )
    assert tg.shape == (10, H, W)
    assert zm.shape == (3, H, W)
    assert inst_id.shape == (H, W)
    assert ov_mask.shape == (H, W)

    # Center crossing (64, 64) must be in overlap_mask and excluded from single-owner inst_id
    assert ov_mask[64, 64] == 1
    assert inst_id[64, 64] == 0

    # Non-overlapping arms must preserve distinct instance IDs 1 and 2
    assert inst_id[25, 25] == 1
    assert inst_id[25, 103] == 2


def test_discriminative_embedding_loss_v3b_gradient_descent() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    H, W, D = 64, 64, EMB_DIM
    inst_id = torch.zeros((1, H, W), dtype=torch.long)
    inst_id[0, 8:56, 12:24] = 1
    inst_id[0, 8:56, 40:52] = 2
    ov_mask = torch.zeros((1, H, W), dtype=torch.uint8)
    ov_mask[0, 24:40, :] = 1
    z_mask = torch.ones((1, H, W), dtype=torch.uint8)

    torch.manual_seed(42)
    raw = torch.randn((1, D, H, W), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.SGD([raw], lr=0.8)

    losses = []
    for _ in range(15):
        opt.zero_grad()
        emb = F.normalize(raw, dim=1, eps=1e-6)
        loss, _ = discriminative_embedding_loss_v3b(emb, inst_id, ov_mask, z_mask)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]
    emb_fin = F.normalize(raw.detach(), dim=1, eps=1e-6)[0]
    mu1 = F.normalize(emb_fin[:, 24:40, 12:24].mean(dim=(1, 2)), dim=0)
    mu2 = F.normalize(emb_fin[:, 24:40, 40:52].mean(dim=(1, 2)), dim=0)
    dist = torch.linalg.norm(mu1 - mu2).item()
    assert dist > 1.0


def test_split_runs_by_embedding_breaks_chimera_without_false_splits() -> None:
    H, W, D = 40, 60, EMB_DIM
    fg = np.zeros((H, W), dtype=bool)
    fg[5:35, 20:32] = True  # 12-px wide flat horizontal blob

    # Completely flat probability map -> bimodal splitter sees ZERO valley!
    prob_u8 = np.full((H, W), 240, dtype=np.uint8)
    ry, rx0, rx1, rp, y_min, H_sub = _extract_runs(fg)
    ry_b, rx0_b, rx1_b, rp_b, side_b, vx_b = split_bimodal_runs_fast(ry, rx0, rx1, rp, y_min, H_sub, prob_u8)
    assert len(ry_b) == 30  # 0 splits!

    # Construct chimera embedding: left 6 px = e1, right 6 px = orthogonal e2
    e1 = np.zeros(D, dtype=np.float32)
    e1[0] = 1.0
    e2 = np.zeros(D, dtype=np.float32)
    e2[1] = 1.0
    emb = np.zeros((D, H, W), dtype=np.float32)
    emb[:, :, 20:26] = e1[:, None, None]
    emb[:, :, 26:32] = e2[:, None, None]
    emb_i8 = np.clip(np.rint(emb * 127.0), -127, 127).astype(np.int8)

    ry_s, rx0_s, rx1_s, rp_s, side_s, vx_s = split_runs_by_embedding(
        ry_b, rx0_b, rx1_b, rp_b, y_min, H_sub, emb_i8, split_side=side_b, valley_x=vx_b
    )
    assert len(ry_s) == 60  # Every row split into 2 runs!
    assert np.all(rx0_s[0::2] == 20)
    assert np.all(rx1_s[0::2] == 25)
    assert np.all(rx0_s[1::2] == 26)
    assert np.all(rx1_s[1::2] == 31)
    assert side_s is not None and vx_s is not None

    # End-to-end graph extraction with emb_i8 must yield 2 separate vertical arcs instead of 1 chimera
    graph_chimera = extract_atomic_reeb_graph(fg, prob_u8=prob_u8, emb_i8=None)
    graph_split = extract_atomic_reeb_graph(fg, prob_u8=prob_u8, emb_i8=emb_i8)
    assert len(graph_chimera["arcs"]) == 1
    assert len(graph_split["arcs"]) == 2

    # Uniform single-curve embedding (+ tiny noise) must produce ZERO false splits
    rng = np.random.default_rng(7)
    emb_uni = np.broadcast_to(e1[:, None, None], (D, H, W)).copy()
    emb_uni += rng.normal(0.0, 0.03, size=emb_uni.shape).astype(np.float32)
    emb_uni /= np.linalg.norm(emb_uni, axis=0, keepdims=True)
    emb_uni_i8 = np.clip(np.rint(emb_uni * 127.0), -127, 127).astype(np.int8)

    ry_u, rx0_u, rx1_u, _, _, _ = split_runs_by_embedding(ry_b, rx0_b, rx1_b, rp_b, y_min, H_sub, emb_uni_i8)
    assert len(ry_u) == 30


def test_arc_embeddings_and_stopgate_decision() -> None:
    H, W, D = 60, 40, EMB_DIM
    fg = np.zeros((H, W), dtype=bool)
    fg[5:25, 10:14] = True
    fg[30:50, 10:14] = True
    prob_u8 = np.full((H, W), 240, dtype=np.uint8)
    graph = extract_atomic_reeb_graph(fg, prob_u8=prob_u8, min_arc_len=5.0)
    assert len(graph["arcs"]) == 2

    emb_i8 = np.zeros((D, H, W), dtype=np.int8)
    emb_i8[0, 5:25, 10:14] = 127
    emb_i8[0, 30:50, 10:14] = 127
    arc_embs = compute_arc_embeddings(graph, emb_i8)
    assert len(arc_embs) == 2

    feats = compute_edge_embedding_features(graph, [(0, 1, 1)], arc_embs)
    assert feats.shape == (1, len(EMB_EDGE_FEATURE_NAMES))
    assert np.isclose(feats[0, 0], 1.0, atol=1e-4)

    p = evaluate_v3b_stopgate_decision(0.82, 0.85, 0.90, 0.012, 0.99)
    assert p["gate_a_pass"] is True and p["gate_b_pass"] is True and p["decision"] == "PASS"

    a1 = evaluate_v3b_stopgate_decision(0.65, 0.85, 0.90, 0.012, 0.99)
    assert a1["decision"] == "ABORT"

    a2 = evaluate_v3b_stopgate_decision(0.82, 0.85, 0.90, 0.008, 0.99)
    assert a2["decision"] == "ABORT"
