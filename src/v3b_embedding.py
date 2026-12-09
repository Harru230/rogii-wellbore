"""v3-B Discriminative 12D Embedding Head, Chimera Run Splitter & Stop-Gate Primitives.

Conscious exception to Branch A ("no new backbone"):
  - Warm-starts from frozen `v2 convnext_tiny.fb_in1k` weights (`b01..b10` only).
  - Adds a 12D L2-normalized embedding head trained with pull-push loss masked on crossings.
  - Breaks chimeras *before* Reeb graph construction via `split_runs_by_embedding`.
  - Evaluated strictly against Claude's `2026-12-09` stop-gate on `b11` OOF.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scripts.train_a100_convnext_v2 import (
    CROP_H,
    CROP_W,
    _clip_seg_to_box,
    build_convnext_v2_unet,
    build_crop_targets_v2_f16,
)

EMB_DIM = 12
EMB_EDGE_FEATURE_NAMES: tuple[str, ...] = (
    "emb_cos_end",
    "emb_cos_mean",
    "emb_cos_cross_min",
    "emb_spread_i",
    "emb_spread_j",
)


def build_convnext_v3b_unet(pretrained: bool = False, emb_dim: int = EMB_DIM):
    """`v2 convnext_tiny.fb_in1k` UNet + 12D L2-normalized discriminative embedding head."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    base = build_convnext_v2_unet(pretrained=pretrained)

    class FullResConvNeXtV3bUNet(nn.Module):
        def __init__(self, v2_net: nn.Module, out_emb_dim: int):
            super().__init__()
            self.encoder = v2_net.encoder
            self.stem_s1 = v2_net.stem_s1
            self.stem_s2 = v2_net.stem_s2
            self.dec = v2_net.dec
            self.fuse_s2 = v2_net.fuse_s2
            self.fuse_s1 = v2_net.fuse_s1
            self.head = v2_net.head
            self.emb_dim = int(out_emb_dim)
            self.emb_head = nn.Sequential(
                nn.Conv2d(48, 48, 3, padding=1, bias=False),
                nn.BatchNorm2d(48),
                nn.SiLU(inplace=True),
                nn.Conv2d(48, self.emb_dim, kernel_size=1),
            )

        def forward_features(self, x4):
            rgb = x4[:, :3]
            s1 = self.stem_s1((x4 - 0.5) / 0.5)
            s2 = self.stem_s2(s1)
            mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            feats = [f.clamp(-1e4, 1e4) if f.dtype == torch.float16 else f for f in self.encoder((rgb - mean) / std)]
            h = feats[-1]
            for idx, blk in enumerate(self.dec):
                sk = feats[len(feats) - 2 - idx]
                h = blk(torch.cat([F.interpolate(h, size=sk.shape[-2:], mode="bilinear", align_corners=False), sk], dim=1))
            if h.shape[-2:] != s2.shape[-2:]:
                h = F.interpolate(h, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            h = self.fuse_s2(torch.cat([h, s2], dim=1))
            h = self.fuse_s1(torch.cat([F.interpolate(h, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
            return h

        def forward(self, x4, return_emb: bool = True):
            h = self.forward_features(x4)
            logits = self.head(h)
            if not return_emb:
                return logits
            emb_norm = F.normalize(self.emb_head(h).float(), dim=1, eps=1e-6)
            return logits, emb_norm

    return FullResConvNeXtV3bUNet(base, emb_dim)


def load_v2_weights_into_v3b(model: Any, v2_ckpt_path: str | Path) -> dict[str, int]:
    """Warm-start `v3-B` UNet strictly from `v2` EMA weights (`emb_head.*` freshly initialized)."""
    import torch

    ck = torch.load(str(v2_ckpt_path), map_location="cpu", weights_only=False)
    sd = ck["model"] if (isinstance(ck, dict) and "model" in ck) else ck
    incompat = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in incompat.missing_keys if not k.startswith("emb_head.")]
    if bad_missing:
        raise RuntimeError(f"Missing non-emb_head keys when loading v2 into v3-B: {bad_missing}")
    if incompat.unexpected_keys:
        raise RuntimeError(f"Unexpected keys when loading v2 into v3-B: {incompat.unexpected_keys}")
    return {"loaded": len(sd), "emb_head_init": len(incompat.missing_keys)}


def build_crop_instance_targets_v3b(
    img_crop: np.ndarray,
    parsed_curves: list[list[np.ndarray]],
    z_arr: np.ndarray,
    x0: int,
    y0: int,
    hh: int,
    ww: int,
    crop_w: int = CROP_W,
    crop_h: int = CROP_H,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build `(tg_v2_f16, zm_u8, inst_id_u16, overlap_mask_u8)` for `v3-B` training."""
    tg_v2_f16, zm_u8 = build_crop_targets_v2_f16(
        img_crop, parsed_curves, z_arr, x0, y0, hh, ww, crop_w=crop_w, crop_h=crop_h
    )
    zone_mask = zm_u8[0]

    inst_id = np.zeros((crop_h, crop_w), dtype=np.uint16)
    multi_2px = np.zeros((crop_h, crop_w), dtype=np.uint8)
    curve_count_r3 = np.zeros((crop_h, crop_w), dtype=np.uint16)
    touched_2 = np.zeros((crop_h, crop_w), dtype=np.uint8)
    touched_3 = np.zeros((crop_h, crop_w), dtype=np.uint8)

    x_lo, x_hi = float(x0) - 16.0, float(x0 + ww) + 16.0
    y_lo, y_hi = float(y0) - 16.0, float(y0 + hh) + 16.0
    bx_max, by_max = float(crop_w + 8), float(crop_h + 8)

    for c_idx, parts in enumerate(parsed_curves):
        cid1 = c_idx + 1
        touched_2.fill(0)
        touched_3.fill(0)
        any_seg = False
        for part in parts:
            if (
                part[:, 0].max() < x_lo
                or part[:, 0].min() > x_hi
                or part[:, 1].max() < y_lo
                or part[:, 1].min() > y_hi
            ):
                continue
            p0, p1 = part[:-1], part[1:]
            in_box = (
                (np.maximum(p0[:, 1], p1[:, 1]) >= y_lo)
                & (np.minimum(p0[:, 1], p1[:, 1]) <= y_hi)
                & (np.maximum(p0[:, 0], p1[:, 0]) >= x_lo)
                & (np.minimum(p0[:, 0], p1[:, 0]) <= x_hi)
            )
            for s_idx in np.flatnonzero(in_box).tolist():
                clipped = _clip_seg_to_box(
                    float(p0[s_idx, 0] - x0),
                    float(p0[s_idx, 1] - y0),
                    float(p1[s_idx, 0] - x0),
                    float(p1[s_idx, 1] - y0),
                    -8.0,
                    -8.0,
                    bx_max,
                    by_max,
                )
                if clipped is None:
                    continue
                pa, pb = clipped
                any_seg = True
                cv2.line(touched_2, pa, pb, 1, thickness=5, lineType=cv2.LINE_8)
                cv2.line(touched_3, pa, pb, 1, thickness=7, lineType=cv2.LINE_8)
        if any_seg:
            m2 = touched_2 > 0
            clash = m2 & (inst_id > 0) & (inst_id != cid1)
            multi_2px[clash] = 1
            assign = m2 & (inst_id == 0)
            inst_id[assign] = cid1
            curve_count_r3 += touched_3

    inst_id[multi_2px > 0] = 0
    inst_id[zone_mask == 0] = 0

    ov_seed = ((curve_count_r3 >= 2) | (multi_2px > 0)).astype(np.uint8)
    if ov_seed.any():
        k17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        overlap_mask = (cv2.dilate(ov_seed, k17) > 0).astype(np.uint8) & zone_mask
    else:
        overlap_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)

    return tg_v2_f16, zm_u8, inst_id, overlap_mask


def discriminative_embedding_loss_v3b(
    emb_12,
    inst_id,
    overlap_mask,
    zone_mask,
    delta_v: float = 0.35,
    delta_d: float = 1.25,
    overlap_pair_mult: float = 3.0,
    local_push_w: float = 0.5,
) -> tuple[Any, dict[str, float]]:
    """Float32 discriminative pull/push + crossing-weighted local push loss."""
    import torch
    import torch.nn.functional as F

    emb_f = emb_12.float()
    B, D, _, _ = emb_f.shape
    pull_losses = []
    push_losses = []
    local_push_losses = []
    n_valid_crops = 0
    n_overlap_pairs = 0

    for b in range(B):
        z_b = zone_mask[b] > 0
        ids_b = inst_id[b]
        ov_b = overlap_mask[b] > 0
        e_hw = emb_f[b].permute(1, 2, 0)  # (H, W, D)

        uniq = torch.unique(ids_b[z_b])
        uniq = uniq[uniq > 0]
        if len(uniq) == 0:
            continue

        mus = []
        has_ov = []
        ov_mus = []
        crop_pulls = []
        for cid in uniq:
            m_c = (ids_b == cid) & z_b
            n_px = int(m_c.sum().item())
            if n_px < 8:
                continue
            e_c = e_hw[m_c]
            mu_c = F.normalize(e_c.mean(dim=0), dim=0, eps=1e-6)
            dists = torch.linalg.norm(e_c - mu_c.unsqueeze(0), dim=1)
            crop_pulls.append(F.relu(dists - float(delta_v)).square().mean())
            mus.append(mu_c)

            m_ov = m_c & ov_b
            n_ov = int(m_ov.sum().item())
            has_ov.append(n_ov > 0)
            if n_ov >= 4:
                ov_mus.append(F.normalize(e_hw[m_ov].mean(dim=0), dim=0, eps=1e-6))

        if not crop_pulls:
            continue
        n_valid_crops += 1
        pull_losses.append(torch.stack(crop_pulls).mean())

        k_inst = len(mus)
        if k_inst >= 2:
            mu_mat = torch.stack(mus, dim=0)  # (K, D)
            diff = mu_mat.unsqueeze(1) - mu_mat.unsqueeze(0)
            pdist = torch.linalg.norm(diff + 1e-12, dim=-1)
            margin = float(2.0 * delta_d)
            push_mat = F.relu(margin - pdist).square()

            ov_t = torch.tensor(has_ov, device=emb_f.device, dtype=torch.bool)
            pair_ov = ov_t.unsqueeze(1) & ov_t.unsqueeze(0)
            triu = torch.triu(torch.ones((k_inst, k_inst), device=emb_f.device, dtype=torch.bool), diagonal=1)
            weights = torch.where(pair_ov, float(overlap_pair_mult), 1.0)
            n_overlap_pairs += int((pair_ov & triu).sum().item())
            w_triu = weights[triu]
            push_losses.append((push_mat[triu] * w_triu).sum() / w_triu.sum().clamp_min(1.0))

        if len(ov_mus) >= 2:
            ov_mat = torch.stack(ov_mus, dim=0)
            diff_ov = ov_mat.unsqueeze(1) - ov_mat.unsqueeze(0)
            pdist_ov = torch.linalg.norm(diff_ov + 1e-12, dim=-1)
            triu_ov = torch.triu(torch.ones((len(ov_mus), len(ov_mus)), device=emb_f.device, dtype=torch.bool), diagonal=1)
            local_push_losses.append(F.relu(float(2.0 * delta_d) - pdist_ov[triu_ov]).square().mean())

    zero = emb_f.sum() * 0.0
    l_pull = torch.stack(pull_losses).mean() if pull_losses else zero
    l_push = torch.stack(push_losses).mean() if push_losses else zero
    l_lpush = torch.stack(local_push_losses).mean() if local_push_losses else zero
    total = l_pull + l_push + float(local_push_w) * l_lpush
    return total, {
        "loss_pull": float(l_pull.detach().item()),
        "loss_push": float(l_push.detach().item()),
        "loss_local_push": float(l_lpush.detach().item()),
        "n_valid_crops": float(n_valid_crops),
        "n_overlap_pairs": float(n_overlap_pairs),
    }


def _find_best_emb_split_1d(
    E: np.ndarray,
    cos_split_thr: float,
    min_half_coh: float,
) -> tuple[int, float] | None:
    """Exact vectorized O(w * D) prefix-sum 1D 2-means cosine split on `(w, D)` unit embeddings."""
    w = int(E.shape[0])
    if w < 4:
        return None
    csum = np.cumsum(E, axis=0)
    tot = csum[-1]
    sL = csum[1:w - 2]  # corresponds to split s in 2..w-2
    sR = tot[None, :] - sL
    nL = np.linalg.norm(sL, axis=1)
    nR = np.linalg.norm(sR, axis=1)
    lenL = np.arange(2, w - 1, dtype=np.float64)
    lenR = float(w) - lenL
    cohL = nL / lenL
    cohR = nR / lenR
    min_coh_f = float(min_half_coh)
    valid = (nL >= 1e-6) & (nR >= 1e-6) & (cohL >= min_coh_f) & (cohR >= min_coh_f)
    if not np.any(valid):
        return None
    v_idx = np.flatnonzero(valid)
    dots = np.einsum("ij,ij->i", sL[v_idx], sR[v_idx])
    cos_lr = dots / (nL[v_idx] * nR[v_idx])
    ok = v_idx[cos_lr <= float(cos_split_thr)]
    if len(ok) == 0:
        return None
    objs = nL[ok] + nR[ok]
    best_i = int(np.argmax(objs))
    return int(ok[best_i]) + 2, float(objs[best_i])


def split_runs_by_embedding(
    run_y: np.ndarray,
    run_x0: np.ndarray,
    run_x1: np.ndarray,
    row_ptr: np.ndarray,
    y_min: int,
    H_sub: int,
    emb_i8: np.ndarray | None,
    split_side: np.ndarray | None = None,
    valley_x: np.ndarray | None = None,
    min_width: int = 5,
    max_width: int = 32,
    cos_split_thr: float = 0.55,
    min_half_coh: float = 0.72,
    max_splits_per_run: int = 2,
):
    """Split chimera horizontal runs by 12D embedding before Reeb graph DAG construction."""
    n_runs = len(run_y)
    if emb_i8 is None or n_runs == 0 or H_sub <= 0:
        return run_y, run_x0, run_x1, row_ptr, split_side, valley_x

    scale = (1.0 / 127.0) if np.issubdtype(emb_i8.dtype, np.integer) else 1.0
    widths = run_x1 - run_x0 + 1
    cand_idx = np.flatnonzero((widths >= int(min_width)) & (widths <= int(max_width)))
    if len(cand_idx) == 0:
        return run_y, run_x0, run_x1, row_ptr, split_side, valley_x

    def _split_interval(ry: int, a: int, b: int, depth: int) -> list[tuple[int, int]]:
        w = b - a + 1
        if depth >= int(max_splits_per_run) or w < int(min_width):
            return [(a, b)]
        E = (emb_i8[:, ry, a:b + 1].astype(np.float64) * scale).T  # (w, D)
        norms = np.linalg.norm(E, axis=1, keepdims=True)
        if not np.all(norms[:, 0] > 1e-4):
            return [(a, b)]
        E = E / norms
        res = _find_best_emb_split_1d(E, cos_split_thr=cos_split_thr, min_half_coh=min_half_coh)
        if res is None:
            return [(a, b)]
        s, _ = res
        return _split_interval(ry, a, a + s - 1, depth + 1) + _split_interval(ry, a + s, b, depth + 1)

    replacements: dict[int, list[tuple[int, int, int, float]]] = {}
    for idx in cand_idx.tolist():
        ry = int(run_y[idx])
        xa = int(run_x0[idx])
        xb = int(run_x1[idx])
        segs = _split_interval(ry, xa, xb, 0)
        if len(segs) <= 1:
            continue
        rep_segs: list[tuple[int, int, int, float]] = []
        n_segs = len(segs)
        for k_seg, (sa, sb) in enumerate(segs):
            if k_seg == 0:
                side, vx = -1, float(sb) + 0.5
            elif k_seg == n_segs - 1:
                side, vx = 1, float(sa) - 0.5
            else:
                side, vx = 2, float(sa) - 0.5
            rep_segs.append((sa, sb, side, vx))
        replacements[idx] = rep_segs

    if not replacements:
        return run_y, run_x0, run_x1, row_ptr, split_side, valley_x

    has_existing = split_side is not None and valley_x is not None
    y_chunks: list[np.ndarray] = []
    x0_chunks: list[np.ndarray] = []
    x1_chunks: list[np.ndarray] = []
    side_chunks: list[np.ndarray] = []
    vx_chunks: list[np.ndarray] = []

    prev = 0
    for idx in sorted(replacements.keys()):
        if idx > prev:
            y_chunks.append(run_y[prev:idx])
            x0_chunks.append(run_x0[prev:idx])
            x1_chunks.append(run_x1[prev:idx])
            if has_existing:
                side_chunks.append(split_side[prev:idx])
                vx_chunks.append(valley_x[prev:idx].astype(np.float64, copy=False))
            else:
                k_unchanged = idx - prev
                side_chunks.append(np.zeros(k_unchanged, dtype=np.int8))
                vx_chunks.append(np.full(k_unchanged, -1.0, dtype=np.float64))
        segs = replacements[idx]
        y_val = int(run_y[idx])
        n_s = len(segs)
        y_chunks.append(np.full(n_s, y_val, dtype=np.int32))
        x0_chunks.append(np.asarray([s[0] for s in segs], dtype=np.int32))
        x1_chunks.append(np.asarray([s[1] for s in segs], dtype=np.int32))
        side_chunks.append(np.asarray([s[2] for s in segs], dtype=np.int8))
        vx_chunks.append(np.asarray([s[3] for s in segs], dtype=np.float64))
        prev = idx + 1

    if prev < n_runs:
        y_chunks.append(run_y[prev:n_runs])
        x0_chunks.append(run_x0[prev:n_runs])
        x1_chunks.append(run_x1[prev:n_runs])
        if has_existing:
            side_chunks.append(split_side[prev:n_runs])
            vx_chunks.append(valley_x[prev:n_runs].astype(np.float64, copy=False))
        else:
            k_unchanged = n_runs - prev
            side_chunks.append(np.zeros(k_unchanged, dtype=np.int8))
            vx_chunks.append(np.full(k_unchanged, -1.0, dtype=np.float64))

    ry_out = np.concatenate(y_chunks).astype(np.int32, copy=False)
    x0_out = np.concatenate(x0_chunks).astype(np.int32, copy=False)
    x1_out = np.concatenate(x1_chunks).astype(np.int32, copy=False)
    side_out = np.concatenate(side_chunks).astype(np.int8, copy=False)
    vx_out = np.concatenate(vx_chunks).astype(np.float64, copy=False)
    counts = np.bincount(ry_out - int(y_min), minlength=int(H_sub))
    rp_out = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    return ry_out, x0_out, x1_out, rp_out, side_out, vx_out


def compute_arc_embeddings(graph: dict[str, Any], emb_i8: np.ndarray | None) -> list[dict[str, Any]]:
    """Compute per-arc normalized `(e_top, e_bot, e_mean, intra_spread)` from `emb_i8` `(D, H, W)`."""
    arcs = graph.get("arcs", [])
    if not arcs:
        return []
    if emb_i8 is None:
        return [{"e_top": np.zeros(EMB_DIM, dtype=np.float64), "e_bot": np.zeros(EMB_DIM, dtype=np.float64), "e_mean": np.zeros(EMB_DIM, dtype=np.float64), "spread": 0.0} for _ in arcs]

    D, H, W = emb_i8.shape
    scale = (1.0 / 127.0) if np.issubdtype(emb_i8.dtype, np.integer) else 1.0
    out: list[dict[str, Any]] = []
    for a in arcs:
        pts = a["pts"]
        ys = np.clip(np.rint(pts[:, 1]).astype(np.int32), 0, H - 1)
        xs = np.clip(np.rint(pts[:, 0]).astype(np.int32), 0, W - 1)
        E = (emb_i8[:, ys, xs].astype(np.float64) * scale).T  # (N, D)
        norms = np.linalg.norm(E, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-4
        if not np.any(valid):
            out.append({"e_top": np.zeros(D), "e_bot": np.zeros(D), "e_mean": np.zeros(D), "spread": 0.0})
            continue
        E_v = E[valid] / norms[valid]
        k = min(6, len(E_v))
        e_top = E_v[:k].mean(axis=0)
        e_top /= max(1e-6, float(np.linalg.norm(e_top)))
        e_bot = E_v[-k:].mean(axis=0)
        e_bot /= max(1e-6, float(np.linalg.norm(e_bot)))
        e_mean = E_v.mean(axis=0)
        nm = float(np.linalg.norm(e_mean))
        if nm > 1e-6:
            e_mean = e_mean / nm
            spread = float(np.mean(1.0 - np.clip(E_v @ e_mean, -1.0, 1.0)))
        else:
            spread = 1.0
        out.append({"e_top": e_top, "e_bot": e_bot, "e_mean": e_mean, "spread": spread})
    return out


def compute_edge_embedding_features(
    graph: dict[str, Any],
    cand_edges: list[tuple[int, int, int]],
    arc_embs: list[dict[str, Any]],
) -> np.ndarray:
    """Compute `(E, 5)` float32 edge features `[emb_cos_end, emb_cos_mean, emb_cos_cross_min, emb_spread_i, emb_spread_j]`."""
    n_e = len(cand_edges)
    out = np.zeros((n_e, len(EMB_EDGE_FEATURE_NAMES)), dtype=np.float32)
    if n_e == 0 or not arc_embs:
        return out
    for idx, (i, j, _) in enumerate(cand_edges):
        ai = arc_embs[i]
        aj = arc_embs[j]
        cos_end = float(np.dot(ai["e_bot"], aj["e_top"]))
        cos_mean = float(np.dot(ai["e_mean"], aj["e_mean"]))
        cos_cross_min = min(
            float(np.dot(ai["e_bot"], aj["e_mean"])),
            float(np.dot(ai["e_mean"], aj["e_top"])),
            cos_end,
        )
        out[idx, 0] = cos_end
        out[idx, 1] = cos_mean
        out[idx, 2] = cos_cross_min
        out[idx, 3] = float(ai["spread"])
        out[idx, 4] = float(aj["spread"])
    return out


def evaluate_v3b_stopgate_decision(
    raw_emb_cos_auc: float,
    base_linker_cross_auc: float,
    v3b_linker_cross_auc: float,
    delta_b11_oof: float,
    p_improve: float,
) -> dict[str, Any]:
    """Evaluate Claude's hard `2026-12-09` stop-gate for `v3-B`."""
    gate_a_pass = bool((float(v3b_linker_cross_auc) > float(base_linker_cross_auc)) and (float(raw_emb_cos_auc) >= 0.70))
    gate_b_pass = bool((float(delta_b11_oof) >= 0.010) and (float(p_improve) > 0.95))
    decision = "PASS" if (gate_a_pass and gate_b_pass) else "ABORT"
    return {
        "gate_a_pass": gate_a_pass,
        "gate_b_pass": gate_b_pass,
        "decision": decision,
        "raw_emb_cos_auc": float(raw_emb_cos_auc),
        "base_linker_cross_auc": float(base_linker_cross_auc),
        "v3b_linker_cross_auc": float(v3b_linker_cross_auc),
        "delta_b11_oof": float(delta_b11_oof),
        "p_improve": float(p_improve),
    }
