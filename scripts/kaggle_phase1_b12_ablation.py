# Self-contained Kaggle GPU (`2x T4`) Phase 1 Ablation on 200 Fresh Unseen `b12` Wells
# Reuses `resnet34d_v1_ema.pt` (0h new training) to isolate:
#   A0 -> A1 -> A2: smooth logit tile blending + active-region 2x V-flip logit TTA + y%640 seam hits
#   MAX_CURVES=300 ranking: `conf * log1p(arc)` vs `conf * arc`
#   GT Orientation Head `(cos 2*theta, sin 2*theta)` angular error audit (overall / vertical / horizontal jumps)
#   Window-level (1600 px) spurious breakdown (frag_matched / frag_unmatched / grid / unannotated_ink / bg_noise)
#   Lean 4x4 hysteresis grid strictly [nested] (`100 -> 100`) on `[b12-fresh200-oof]`.
from __future__ import annotations

from collections import deque
import copy
import gc
import json
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None

CROP_H, CROP_W = 768, 1792
OVERLAP = 64
CORE_H, CORE_W = CROP_H - 2 * OVERLAP, CROP_W - 2 * OVERLAP  # 640, 1664
RAMP_PX = 2 * OVERLAP  # 128
TILE_BATCH = 4
SEEN80_LIMIT = 80
FRESH_LIMIT = 200
SEED = 2026
MAX_RUN_S = 3.5 * 3600

MAX_CURVES, MAX_POINTS, INF = 300, 4_800_000, 1e6
REEB_MAX_STEM_H = 1200
REEB_MAX_SUPER_H = 1500
REEB_MAX_HOPS = 8
REEB_MAX_SUPER_DEG = 28
REEB_RESIDUAL_CAPS = True
REEB_GAP_MAX = 2500.0
REEB_GAP_DX_BASE = 20.0
REEB_GAP_DX_SLOPE = 0.08

MASK_CONFIGS = [
    (0.36, 0.20),
    (0.50, 0.20),
    (0.60, 0.20),
    (0.50, 0.30),
]
CAND_CONFS = [0.50, 0.64, 0.72, 0.78]


def find(name: str, root: str = "/kaggle/input") -> str:
    for dp, dns, fns in os.walk(root):
        if name in dns or name in fns:
            return os.path.join(dp, name)
    raise FileNotFoundError(name)


def build_resnet34d_unet(pretrained: bool = False):
    """Lazy-imported FullRes `resnet34d` UNet matching `resnet34d_v1_ema.pt` verbatim."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm

    class ResBlock(nn.Module):
        def __init__(self, in_ch, out_ch, stride=1):
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.skip = nn.Identity() if (in_ch == out_ch and stride == 1) else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)

        def forward(self, x):
            h = F.silu(self.bn1(self.conv1(x)), inplace=True)
            return F.silu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)

    class FullResTimmUNet(nn.Module):
        def __init__(self, backbone="resnet34d", is_pretrained=False):
            super().__init__()
            self.encoder = timm.create_model(backbone, pretrained=is_pretrained, features_only=True, in_chans=3)
            enc_ch = self.encoder.feature_info.channels()
            self.stem_s1 = ResBlock(4, 32, stride=1)
            self.stem_s2 = ResBlock(32, 48, stride=2)
            dec_ch = (256, 128, 96, 64)
            blocks, cur = [], enc_ch[-1]
            for k in range(len(enc_ch) - 2, -1, -1):
                out_c = dec_ch[min(len(dec_ch) - 1, len(enc_ch) - 2 - k)]
                blocks.append(ResBlock(cur + enc_ch[k], out_c))
                cur = out_c
            self.dec = nn.ModuleList(blocks)
            self.fuse_s2 = ResBlock(cur + 48, 48)
            self.fuse_s1 = ResBlock(48 + 32, 32)
            self.head = nn.Conv2d(32, 4, kernel_size=1)

        def forward(self, x4):
            rgb = x4[:, :3]
            s1 = self.stem_s1((x4 - 0.5) / 0.5)
            s2 = self.stem_s2(s1)
            mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            feats = self.encoder((rgb - mean) / std)
            h = feats[-1]
            for idx, blk in enumerate(self.dec):
                sk = feats[len(feats) - 2 - idx]
                h = blk(torch.cat([F.interpolate(h, size=sk.shape[-2:], mode="bilinear", align_corners=False), sk], dim=1))
            if h.shape[-2:] != s2.shape[-2:]:
                h = F.interpolate(h, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            h = self.fuse_s2(torch.cat([h, s2], dim=1))
            h = self.fuse_s1(torch.cat([F.interpolate(h, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
            return self.head(h)

    return FullResTimmUNet("resnet34d", is_pretrained=pretrained)


def make_tile_blend_weights(
    hh: int,
    ww: int,
    top_ramp: bool,
    bot_ramp: bool,
    left_ramp: bool,
    right_ramp: bool,
    ramp_px: int = RAMP_PX,
    min_w: float = 0.05,
) -> np.ndarray:
    """Separable raised-cosine window across overlap edges, unit weight along outer canvas borders."""
    wy = np.ones(hh, dtype=np.float64)
    if top_ramp and hh > 0:
        k = min(ramp_px, hh)
        wy[:k] *= min_w + (1.0 - min_w) * 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, k)))
    if bot_ramp and hh > 0:
        k = min(ramp_px, hh)
        wy[-k:] *= min_w + (1.0 - min_w) * 0.5 * (1.0 - np.cos(np.pi * np.linspace(1.0, 0.0, k)))
    wx = np.ones(ww, dtype=np.float64)
    if left_ramp and ww > 0:
        k = min(ramp_px, ww)
        wx[:k] *= min_w + (1.0 - min_w) * 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, k)))
    if right_ramp and ww > 0:
        k = min(ramp_px, ww)
        wx[-k:] *= min_w + (1.0 - min_w) * 0.5 * (1.0 - np.cos(np.pi * np.linspace(1.0, 0.0, k)))
    return np.outer(wy, wx)


class BlendStripAccumulator:
    """Bounded-RAM rolling logit accumulator blending overlapping tiles row-band by row-band."""

    def __init__(self, H: int, W: int, ov: int = OVERLAP, th: int = CORE_H, ramp_px: int = RAMP_PX):
        self.H = int(H)
        self.W = int(W)
        self.ov = int(ov)
        self.th = int(th)
        self.ramp_px = int(ramp_px)
        self.band_h = min(self.H, self.th + 4 * self.ov)
        self.strip_y0 = 0
        self.acc1 = np.zeros((self.band_h, self.W), dtype=np.float64)
        self.acc2 = np.zeros((self.band_h, self.W), dtype=np.float64)
        self.w_acc = np.zeros((self.band_h, self.W), dtype=np.float64)
        self.prob1x = np.zeros((self.H, self.W), dtype=np.uint8)
        self.prob2x = np.zeros((self.H, self.W), dtype=np.uint8)

    def add_tile(
        self,
        y0: int,
        x0: int,
        logit1_hw: np.ndarray,
        logit2_hw: np.ndarray,
        top_ramp: bool,
        bot_ramp: bool,
        left_ramp: bool,
        right_ramp: bool,
    ) -> None:
        hh, ww = logit1_hw.shape
        ry0 = y0 - self.strip_y0
        ry1 = ry0 + hh
        if ry0 < 0 or ry1 > self.band_h:
            raise ValueError(f"Tile [{y0}:{y0 + hh}] exceeds strip [{self.strip_y0}:{self.strip_y0 + self.band_h}]")
        w = make_tile_blend_weights(hh, ww, top_ramp, bot_ramp, left_ramp, right_ramp, ramp_px=self.ramp_px)
        self.acc1[ry0:ry1, x0:x0 + ww] += w * logit1_hw
        self.acc2[ry0:ry1, x0:x0 + ww] += w * logit2_hw
        self.w_acc[ry0:ry1, x0:x0 + ww] += w

    def flush_up_to(self, y_ready: int) -> None:
        y_ready = min(self.H, max(self.strip_y0, int(y_ready)))
        n_rows = y_ready - self.strip_y0
        if n_rows <= 0:
            return
        w_sub = np.maximum(self.w_acc[:n_rows], 1e-6)
        l1 = np.clip(self.acc1[:n_rows] / w_sub, -20.0, 20.0)
        l2 = np.clip(self.acc2[:n_rows] / w_sub, -20.0, 20.0)
        p1 = 1.0 / (1.0 + np.exp(-l1))
        p2 = 1.0 / (1.0 + np.exp(-l2))
        self.prob1x[self.strip_y0:y_ready] = np.clip(np.rint(p1 * 255.0), 0.0, 255.0).astype(np.uint8)
        self.prob2x[self.strip_y0:y_ready] = np.clip(np.rint(p2 * 255.0), 0.0, 255.0).astype(np.uint8)
        tail = self.band_h - n_rows
        if tail > 0:
            self.acc1[:tail] = self.acc1[n_rows:]
            self.acc2[:tail] = self.acc2[n_rows:]
            self.w_acc[:tail] = self.w_acc[n_rows:]
        self.acc1[tail:] = 0.0
        self.acc2[tail:] = 0.0
        self.w_acc[tail:] = 0.0
        self.strip_y0 = y_ready

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        self.flush_up_to(self.H)
        return self.prob1x, self.prob2x


def _split_segments_in_zones(curves_list: list, zones_arr: np.ndarray, step_px: float = 4.0) -> list[np.ndarray]:
    """Per-curve resampled arrays [x, y, ux, uy] for segments inside union of `zones_arr`."""
    per_curve: list[np.ndarray] = []
    for c in curves_list:
        bufs: list[np.ndarray] = []
        cur: list = []
        for pt in list(c) + [None]:
            if pt is None:
                if len(cur) >= 2:
                    arr = np.asarray(cur, dtype=np.float64)
                    diffs = arr[1:] - arr[:-1]
                    segs = np.hypot(diffs[:, 0], diffs[:, 1])
                    for s_i, sl in enumerate(segs.tolist()):
                        if sl < 1e-6:
                            continue
                        ux, uy = float(diffs[s_i, 0] / sl), float(diffs[s_i, 1] / sl)
                        n_sub = max(2, int(np.ceil(sl / step_px)) + 1)
                        xs_s = np.linspace(arr[s_i, 0], arr[s_i + 1, 0], n_sub)
                        ys_s = np.linspace(arr[s_i, 1], arr[s_i + 1, 1], n_sub)
                        if len(zones_arr) > 0:
                            in_z = (
                                (xs_s[:, None] >= zones_arr[:, 0][None, :])
                                & (xs_s[:, None] <= zones_arr[:, 2][None, :])
                                & (ys_s[:, None] >= zones_arr[:, 1][None, :])
                                & (ys_s[:, None] <= zones_arr[:, 3][None, :])
                            ).any(axis=1)
                        else:
                            in_z = np.ones(len(xs_s), dtype=bool)
                        if in_z.any():
                            k = int(in_z.sum())
                            bufs.append(
                                np.column_stack([
                                    xs_s[in_z],
                                    ys_s[in_z],
                                    np.full(k, ux, dtype=np.float64),
                                    np.full(k, uy, dtype=np.float64),
                                ])
                            )
                cur = []
            else:
                cur.append(pt)
        if bufs:
            per_curve.append(np.vstack(bufs))
    return per_curve


def sample_gt_orientation_points(
    curves_list: list,
    zones_arr: np.ndarray,
    step_px: float = 4.0,
    excl_junc_px: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample non-junction GT centerline points in `zones_arr` returning `(xs, ys, c2, s2, is_horiz)`."""
    per_curve = _split_segments_in_zones(curves_list, zones_arr, step_px=step_px)
    if not per_curve:
        ef, eb = np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)
        return ef, ef, ef, ef, eb

    trees = [cKDTree(arr[:, :2]) for arr in per_curve]
    bboxes = [(arr[:, 0].min(), arr[:, 1].min(), arr[:, 0].max(), arr[:, 1].max()) for arr in per_curve]
    kept = []
    pad = float(excl_junc_px) + 1.0
    for i, arr in enumerate(per_curve):
        keep = np.ones(len(arr), dtype=bool)
        if excl_junc_px > 0.0:
            ix0, iy0, ix1, iy1 = bboxes[i]
            for j, (jx0, jy0, jx1, jy1) in enumerate(bboxes):
                if i == j or ix1 < jx0 - pad or ix0 > jx1 + pad or iy1 < jy0 - pad or iy0 > jy1 + pad:
                    continue
                d, _ = trees[j].query(arr[:, :2], k=1)
                keep &= d > excl_junc_px
                if not keep.any():
                    break
        if keep.any():
            kept.append(arr[keep])
    if not kept:
        ef, eb = np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)
        return ef, ef, ef, ef, eb
    cat = np.vstack(kept)
    ux, uy = cat[:, 2], cat[:, 3]
    c2 = ux * ux - uy * uy
    s2 = 2.0 * ux * uy
    is_horiz = np.abs(ux) > 0.7071067811865476
    return cat[:, 0], cat[:, 1], c2, s2, is_horiz


def compute_orientation_error_deg(
    c2_pred: np.ndarray,
    s2_pred: np.ndarray,
    c2_gt: np.ndarray,
    s2_gt: np.ndarray,
) -> np.ndarray:
    """Undirected axial orientation error in `[0, 90]` degrees from doubled-angle predictions."""
    nrm = np.maximum(np.hypot(c2_pred, s2_pred), 1e-6)
    dot = np.clip((c2_pred / nrm) * c2_gt + (s2_pred / nrm) * s2_gt, -1.0, 1.0)
    return 0.5 * np.degrees(np.arccos(dot))


def count_seam_hits(curves_list: list, stride: int = CORE_H, tol: float = 4.0) -> tuple[int, int]:
    hits, total = 0, 0
    for c in curves_list:
        pts = [pt for pt in c if pt is not None]
        if len(pts) < 2:
            continue
        for y_end in (float(pts[0][1]), float(pts[-1][1])):
            total += 1
            rem = y_end % float(stride)
            if min(rem, float(stride) - rem) <= tol:
                hits += 1
    return hits, total


def _curve_to_segments(curves_list: list) -> list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float, float]]]]:
    out = []
    for c in curves_list:
        parts = []
        cur = []
        for pt in list(c) + [None]:
            if pt is None:
                if len(cur) >= 2:
                    arr = np.asarray(cur, dtype=np.float64)
                    p0, p1 = arr[:-1], arr[1:]
                    sl = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])
                    nz = sl >= 1e-6
                    if nz.any():
                        p0, p1, sl = p0[nz], p1[nz], sl[nz]
                        bbox = (float(min(p0[:, 0].min(), p1[:, 0].min())), float(min(p0[:, 1].min(), p1[:, 1].min())), float(max(p0[:, 0].max(), p1[:, 0].max())), float(max(p0[:, 1].max(), p1[:, 1].max())))
                        parts.append((p0, p1, sl, bbox))
                cur = []
            else:
                cur.append(pt)
        if parts:
            out.append(parts)
    return out


def _resample_pre_split_in_rect(
    pre_curves: list,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
    step_px: float = 2.0,
) -> list[np.ndarray]:
    res: list[np.ndarray] = []
    for parts in pre_curves:
        pts_acc, arc_acc = [], 0.0
        for p0, p1, sl, (bx0, by0, bx1, by1) in parts:
            if bx1 < rx0 or bx0 > rx1 or by1 < ry0 or by0 > ry1:
                continue
            in_b = (
                (np.maximum(p0[:, 0], p1[:, 0]) >= rx0)
                & (np.minimum(p0[:, 0], p1[:, 0]) <= rx1)
                & (np.maximum(p0[:, 1], p1[:, 1]) >= ry0)
                & (np.minimum(p0[:, 1], p1[:, 1]) <= ry1)
            )
            for idx in np.flatnonzero(in_b).tolist():
                seg_l = float(sl[idx])
                n_sub = max(2, int(np.ceil(seg_l / step_px)) + 1)
                xs_s = np.linspace(p0[idx, 0], p1[idx, 0], n_sub)
                ys_s = np.linspace(p0[idx, 1], p1[idx, 1], n_sub)
                in_r = (xs_s >= rx0) & (xs_s <= rx1) & (ys_s >= ry0) & (ys_s <= ry1)
                if in_r.any():
                    pts_acc.append(np.column_stack([xs_s[in_r], ys_s[in_r]]))
                    arc_acc += seg_l * float(in_r.mean())
        if arc_acc >= 50.0 and pts_acc:
            res.append(np.vstack(pts_acc))
    return res


def analyze_spurious_windowed_single_well(
    gt_curves: list,
    pred_curves: list,
    zones_arr: np.ndarray,
    img: np.ndarray,
    win_h: int = 1600,
    tau: float = 4.0,
    step_px: float = 2.0,
) -> dict[str, int]:
    """Exact 1,600-row window spurious classification: frag_matched / frag_unmatched / grid / unannotated / bg."""
    H, W = img.shape[:2]
    if zones_arr.ndim != 2 or len(zones_arr) == 0:
        zones_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    gt_pre = _curve_to_segments(gt_curves)
    pr_pre = _curve_to_segments(pred_curves)
    out = {
        "n_windows": 0,
        "n_gt_win": 0,
        "n_pred_win": 0,
        "n_matched_win": 0,
        "frag_of_matched_gt": 0,
        "frag_of_unmatched_gt": 0,
        "grid_line": 0,
        "unannotated_ink": 0,
        "bg_noise": 0,
    }
    for zx0, zy0, zx1, zy1 in zones_arr.tolist():
        if zx1 <= zx0 or zy1 <= zy0:
            continue
        wy0 = float(zy0)
        while wy0 < zy1 - 1e-6:
            wy1 = min(float(zy1), wy0 + float(win_h))
            out["n_windows"] += 1
            gt_pts = _resample_pre_split_in_rect(gt_pre, float(zx0), wy0, float(zx1), wy1, step_px=step_px)
            pr_pts = _resample_pre_split_in_rect(pr_pre, float(zx0), wy0, float(zx1), wy1, step_px=step_px)
            out["n_gt_win"] += len(gt_pts)
            out["n_pred_win"] += len(pr_pts)
            if not pr_pts:
                wy0 = wy1
                continue

            gt_trees = [cKDTree(g) for g in gt_pts]
            all_gt_tree = cKDTree(np.vstack(gt_pts)) if gt_pts else None
            gt_bboxes = [(g[:, 0].min(), g[:, 1].min(), g[:, 0].max(), g[:, 1].max()) for g in gt_pts]

            cands, p_meta = [], []
            for p_idx, pp in enumerate(pr_pts):
                prec_gt = float((all_gt_tree.query(pp, k=1)[0] <= tau).mean()) if all_gt_tree is not None else 0.0
                px0, py0 = float(pp[:, 0].min()), float(pp[:, 1].min())
                px1, py1 = float(pp[:, 0].max()), float(pp[:, 1].max())
                ys_i = np.clip(np.rint(pp[:, 1]).astype(np.int32), 0, H - 1)
                xs_i = np.clip(np.rint(pp[:, 0]).astype(np.int32), 0, W - 1)
                dark_ink = float((img[ys_i, xs_i].min(axis=1) < 210).mean())

                best_g_idx, best_prec_g, p_tree = None, 0.0, None
                for g_idx, (gx0, gy0, gx1, gy1) in enumerate(gt_bboxes):
                    if px1 < gx0 - 8.0 or px0 > gx1 + 8.0 or py1 < gy0 - 8.0 or py0 > gy1 + 8.0:
                        continue
                    prec_g = float((gt_trees[g_idx].query(pp, k=1)[0] <= tau).mean())
                    if prec_g > best_prec_g:
                        best_prec_g, best_g_idx = prec_g, g_idx
                    if prec_g < 0.15:
                        continue
                    if p_tree is None:
                        p_tree = cKDTree(pp)
                    rec_g = float((p_tree.query(gt_pts[g_idx], k=1)[0] <= tau).mean())
                    f_val = (2.0 * prec_g * rec_g / (prec_g + rec_g)) if (prec_g + rec_g) > 0.0 else 0.0
                    if f_val >= 0.50:
                        cands.append((f_val, p_idx, g_idx))
                p_meta.append((prec_gt, best_g_idx, px1 - px0, py1 - py0, dark_ink))

            cands.sort(key=lambda t: -t[0])
            matched_p, matched_g = set(), set()
            for _, p_idx, g_idx in cands:
                if p_idx not in matched_p and g_idx not in matched_g:
                    matched_p.add(p_idx)
                    matched_g.add(g_idx)
            out["n_matched_win"] += len(matched_p)

            for p_idx, (prec_gt, best_g_idx, x_span, y_span, dark_ink) in enumerate(p_meta):
                if p_idx in matched_p:
                    continue
                if prec_gt >= 0.45:
                    if best_g_idx is not None and best_g_idx in matched_g:
                        out["frag_of_matched_gt"] += 1
                    else:
                        out["frag_of_unmatched_gt"] += 1
                elif x_span <= 10.0 or y_span <= 10.0:
                    out["grid_line"] += 1
                elif dark_ink >= 0.35:
                    out["unannotated_ink"] += 1
                else:
                    out["bg_noise"] += 1
            wy0 = wy1
    return out


# --- Embedded Finalized Reeb Extractor (`src/tracker_reeb.py`) ---

def cap_part_length(poly: list, max_len: float = 1_500_000.0) -> list:
    out, cur, cur_len = [], [], 0.0
    for pt in poly:
        if pt is None:
            if len(cur) >= 2:
                if out:
                    out.append(None)
                out.extend(cur)
            cur, cur_len = [], 0.0
            continue
        if not cur:
            cur, cur_len = [pt], 0.0
            continue
        prev = cur[-1]
        seg = float(np.hypot(pt[0] - prev[0], pt[1] - prev[1]))
        if len(cur) >= 2 and cur_len + seg > max_len:
            if out:
                out.append(None)
            out.extend(cur)
            cur, cur_len = [prev, pt], seg
        else:
            cur.append(pt)
            cur_len += seg
    if len(cur) >= 2:
        if out:
            out.append(None)
        out.extend(cur)
    return out


def _arc_length(pts: np.ndarray) -> float:
    return 0.0 if len(pts) < 2 else float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())


def _simplify_poly(pts: np.ndarray, dp_tol: float) -> np.ndarray:
    if len(pts) <= 2 or dp_tol <= 0.0:
        return pts
    simp = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), epsilon=float(dp_tol), closed=False).reshape(-1, 2).astype(np.float64)
    return simp if len(simp) >= 2 else pts[[0, -1]]


def _extract_runs(fg: np.ndarray, chunk_rows: int = 16384):
    row_any = fg.any(axis=1)
    if not row_any.any():
        empty_i = np.zeros(0, dtype=np.int32)
        return empty_i, empty_i, empty_i, np.zeros(1, dtype=np.int32), 0, 0
    r_idx = np.flatnonzero(row_any)
    y_min, y_max = int(r_idx[0]), int(r_idx[-1]) + 1
    H_sub = y_max - y_min
    ry_c, x0_c, x1_c = [], [], []
    for y0 in range(y_min, y_max, chunk_rows):
        y1 = min(y_max, y0 + chunk_rows)
        padded = np.pad((fg[y0:y1] > 0).astype(np.uint8), ((0, 0), (1, 1)), constant_values=0)
        ys_s, x0_s = np.nonzero(padded[:, 1:] > padded[:, :-1])
        _, x1_ex = np.nonzero(padded[:, 1:] < padded[:, :-1])
        if len(ys_s) > 0:
            ry_c.append((ys_s + y0).astype(np.int32))
            x0_c.append(x0_s.astype(np.int32))
            x1_c.append((x1_ex - 1).astype(np.int32))
    run_y = np.concatenate(ry_c) if len(ry_c) > 1 else (ry_c[0] if ry_c else np.zeros(0, dtype=np.int32))
    run_x0 = np.concatenate(x0_c) if len(x0_c) > 1 else (x0_c[0] if x0_c else np.zeros(0, dtype=np.int32))
    run_x1 = np.concatenate(x1_c) if len(x1_c) > 1 else (x1_c[0] if x1_c else np.zeros(0, dtype=np.int32))
    counts = np.bincount(run_y - y_min, minlength=H_sub) if len(run_y) > 0 else np.zeros(H_sub, dtype=np.int64)
    return run_y, run_x0, run_x1, np.concatenate([[0], np.cumsum(counts)]).astype(np.int32), y_min, H_sub


def _build_overlap_dag(run_x0: np.ndarray, run_x1: np.ndarray, row_ptr: np.ndarray, H_sub: int):
    n_runs = len(run_x0)
    out_edges: list[list[int]] = [[] for _ in range(n_runs)]
    in_edges: list[list[int]] = [[] for _ in range(n_runs)]
    e_u, e_v = [], []
    for dy in range(H_sub - 1):
        a0, a1 = int(row_ptr[dy]), int(row_ptr[dy + 1])
        b0, b1 = int(row_ptr[dy + 1]), int(row_ptr[dy + 2])
        if a0 == a1 or b0 == b1:
            continue
        i, j = a0, b0
        while i < a1 and j < b1:
            xa0, xa1 = int(run_x0[i]), int(run_x1[i])
            xb0, xb1 = int(run_x0[j]), int(run_x1[j])
            if xb0 <= xa1 + 1 and xb1 >= xa0 - 1:
                out_edges[i].append(j); in_edges[j].append(i); e_u.append(i); e_v.append(j)
            if xa1 < xb1:
                i += 1
            elif xb1 < xa1:
                j += 1
            else:
                i += 1; j += 1
    in_deg = np.array([len(lst) for lst in in_edges], dtype=np.int32)
    out_deg = np.array([len(lst) for lst in out_edges], dtype=np.int32)
    return in_edges, out_edges, in_deg, out_deg, np.array(e_u, dtype=np.int32), np.array(e_v, dtype=np.int32)


def _runs_to_polyline_and_meta(runs, run_y, run_x0, run_x1, has_top_zone, has_bot_zone, vel_win, image):
    L = len(runs)
    ry = run_y[runs].astype(np.float64)
    rx0 = run_x0[runs].astype(np.float64)
    rx1 = run_x1[runs].astype(np.float64)
    rxm, rw = 0.5 * (rx0 + rx1), rx1 - rx0
    pts_list = []
    for k in range(L):
        xm_prev = rxm[k - 1] if k > 0 else rxm[0]
        xm_next = rxm[k + 1] if k + 1 < L else rxm[-1]
        if rw[k] <= 6.0 or (rw[k] <= 18.0 and abs(xm_next - xm_prev) <= 4.0):
            pts_list.append([rxm[k], ry[k]])
        elif xm_prev <= xm_next:
            pts_list.extend([[rx0[k], ry[k]], [rx1[k], ry[k]]])
        else:
            pts_list.extend([[rx1[k], ry[k]], [rx0[k], ry[k]]])
    pts = np.asarray(pts_list, dtype=np.float64)
    y_top, y_bot = ry[0], ry[-1]
    ins_t = 1.0 if (has_top_zone and L > 3) else 0.0
    ins_b = 1.0 if (has_bot_zone and L > 3) else 0.0
    pt_t = pts[(pts[:, 1] >= y_top + ins_t) & (pts[:, 1] <= y_top + ins_t + vel_win)]
    if len(pt_t) >= 2 and (pt_t[-1, 1] - pt_t[0, 1]) >= 1.0:
        vx_top = float(np.clip((pt_t[-1, 0] - pt_t[0, 0]) / (pt_t[-1, 1] - pt_t[0, 1]), -40.0, 40.0))
    else:
        vx_top = float(np.clip((pts[-1, 0] - pts[0, 0]) / max(0.5, float(pts[-1, 1] - pts[0, 1])), -40.0, 40.0))
    pt_b = pts[(pts[:, 1] <= y_bot - ins_b) & (pts[:, 1] >= y_bot - ins_b - vel_win)]
    if len(pt_b) >= 2 and (pt_b[-1, 1] - pt_b[0, 1]) >= 1.0:
        vx_bot = float(np.clip((pt_b[-1, 0] - pt_b[0, 0]) / (pt_b[-1, 1] - pt_b[0, 1]), -40.0, 40.0))
    else:
        vx_bot = float(np.clip((pts[-1, 0] - pts[0, 0]) / max(0.5, float(pts[-1, 1] - pts[0, 1])), -40.0, 40.0))
    if image is not None:
        med_w = float(np.median(rw))
        skip_t = 2 if (has_top_zone and L > 6) else 0
        if has_top_zone and L > 12:
            lim_t = min(50, L - 6)
            while skip_t < lim_t and rw[skip_t] > med_w + 1.5:
                skip_t += 1
        skip_b = 2 if (has_bot_zone and L > 6) else 0
        if has_bot_zone and L > 12:
            lim_b = min(50, L - skip_t - 6)
            while skip_b < lim_b and rw[L - 1 - skip_b] > med_w + 1.5:
                skip_b += 1
        clean_runs = runs[skip_t:L - skip_b if skip_b > 0 else L] or runs

        def _median_rgb(sel_runs: list[int]) -> np.ndarray:
            pix = [image[int(run_y[r]), int(run_x0[r]) + 1:int(run_x1[r])] if int(run_x1[r]) - int(run_x0[r]) >= 2 else image[int(run_y[r]), int(run_x0[r]):int(run_x1[r]) + 1] for r in sel_runs]
            return np.median(np.concatenate(pix, axis=0).astype(np.float64), axis=0)

        col_top = _median_rgb(clean_runs[:20])
        col_bot = _median_rgb(clean_runs[-20:])
        col_all = _median_rgb(clean_runs[::max(1, len(clean_runs) // 32)])
    else:
        z3 = np.zeros(3, dtype=np.float64)
        col_top, col_bot, col_all = z3, z3.copy(), z3.copy()
    return pts, vx_top, vx_bot, col_top, col_bot, col_all


def _build_zones_and_chains(is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr):
    j_nodes = np.flatnonzero(is_junc)
    n_zones, zone_of = 0, np.full(n_runs, -1, dtype=np.int32)
    if len(j_nodes) > 0:
        je = is_junc[eu_arr] & is_junc[ev_arr]
        ju, jv = eu_arr[je], ev_arr[je]
        j_adj = coo_matrix((np.ones(2 * len(ju), dtype=np.int8), (np.concatenate([ju, jv]), np.concatenate([jv, ju]))), shape=(n_runs, n_runs))
        _, raw_zc = connected_components(j_adj, directed=False)
        uniq_zc, z_comp = np.unique(raw_zc[j_nodes], return_inverse=True)
        n_zones = len(uniq_zc)
        zone_of[j_nodes] = z_comp.astype(np.int32)
    chains_runs, c_in_z, c_out_z = [], [], []
    z_in, z_out = [[] for _ in range(n_zones)], [[] for _ in range(n_zones)]
    visited = np.zeros(n_runs, dtype=bool)
    for r0 in range(n_runs):
        if is_junc[r0] or visited[r0] or (in_deg[r0] == 1 and not is_junc[in_edges[r0][0]]):
            continue
        runs, cur = [], r0
        while True:
            visited[cur] = True; runs.append(cur)
            if out_deg[cur] != 1:
                break
            nxt = out_edges[cur][0]
            if is_junc[nxt] or visited[nxt]:
                break
            cur = nxt
        iz = int(zone_of[in_edges[runs[0]][0]]) if in_deg[runs[0]] == 1 else -1
        oz = int(zone_of[out_edges[runs[-1]][0]]) if out_deg[runs[-1]] == 1 else -1
        cid = len(chains_runs)
        chains_runs.append(runs); c_in_z.append(iz); c_out_z.append(oz)
        if oz >= 0: z_in[oz].append(cid)
        if iz >= 0: z_out[iz].append(cid)
    return j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out


def hysteresis_mask(prob_u8: np.ndarray, hi_thr: float, lo_thr: float | None = None) -> np.ndarray:
    hi_m = prob_u8 >= int(round(hi_thr * 255))
    if lo_thr is None or lo_thr >= hi_thr or not hi_m.any():
        return hi_m
    lo_m = prob_u8 >= int(round(lo_thr * 255))
    r_idx = np.flatnonzero(lo_m.any(axis=1))
    y0, y1 = int(r_idx[0]), int(r_idx[-1]) + 1
    c_idx = np.flatnonzero(lo_m[y0:y1].any(axis=0))
    x0, x1 = int(c_idx[0]), int(c_idx[-1]) + 1
    n_cc, labels = cv2.connectedComponents(lo_m[y0:y1, x0:x1].astype(np.uint8), connectivity=8)
    keep = np.zeros(n_cc, dtype=bool)
    keep[labels[hi_m[y0:y1, x0:x1]]] = True
    keep[0] = False
    out = np.zeros(prob_u8.shape, dtype=bool)
    out[y0:y1, x0:x1] = keep[labels]
    return out


def format_curves_at_conf(
    scored_list: list[tuple[float, float, list]],
    min_conf: float,
    linear_rank: bool = False,
) -> list:
    items = (
        sorted((t for t in scored_list if t[0] >= min_conf), key=lambda t: -(t[0] * t[1]))
        if linear_rank
        else [t for t in scored_list if t[0] >= min_conf]
    )
    out, total_pts = [], 0
    for _, _, poly in items:
        poly = cap_part_length(poly)
        n_pts = sum(1 for pt in poly if pt is not None)
        if n_pts < 2 or len(out) >= MAX_CURVES:
            continue
        if total_pts + n_pts > MAX_POINTS:
            break
        out.append(poly)
        total_pts += n_pts
    return out


def _extract_reeb_core(
    fg: np.ndarray,
    image: np.ndarray | None = None,
    prob_u8: np.ndarray | None = None,
    absorb_h: int = 8,
    stub_h: int = 3,
    max_stem_h: int = REEB_MAX_STEM_H,
    max_super_zone_h: int = REEB_MAX_SUPER_H,
    max_hops: int = REEB_MAX_HOPS,
    max_super_deg: int = REEB_MAX_SUPER_DEG,
    enable_residual_caps: bool = REEB_RESIDUAL_CAPS,
    vel_win: int = 8,
    max_zone_cost: float = 12.0,
    min_track_len: float = 120.0,
    gap_max: float = REEB_GAP_MAX,
    gap_dx_base: float = REEB_GAP_DX_BASE,
    gap_dx_slope: float = REEB_GAP_DX_SLOPE,
    col_max: float = 110.0,
    dp_tol: float = 1.0,
) -> list[tuple[float, float, list]]:
    run_y, run_x0, run_x1, row_ptr, _, H_sub = _extract_runs(fg)
    del fg
    n_runs = len(run_y)
    if n_runs < 10:
        return []
    in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr = _build_overlap_dag(run_x0, run_x1, row_ptr, H_sub)
    is_junc = (in_deg > 1) | (out_deg > 1)
    visited_init = np.zeros(n_runs, dtype=bool)
    for r0 in range(n_runs):
        if is_junc[r0] or visited_init[r0] or (in_deg[r0] == 1 and not is_junc[in_edges[r0][0]]):
            continue
        chain, cur = [], r0
        while True:
            visited_init[cur] = True; chain.append(cur)
            if out_deg[cur] != 1:
                break
            nxt = out_edges[cur][0]
            if is_junc[nxt] or visited_init[nxt]:
                break
            cur = nxt
        top_junc = (in_deg[chain[0]] == 1) and is_junc[in_edges[chain[0]][0]]
        bot_junc = (out_deg[chain[-1]] == 1) and is_junc[out_edges[chain[-1]][0]]
        if top_junc and bot_junc and len(chain) <= absorb_h:
            is_junc[chain] = True
        elif (top_junc or bot_junc) and (in_deg[chain[0]] == 0 or out_deg[chain[-1]] == 0) and len(chain) <= stub_h:
            is_junc[chain] = True
    j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out = _build_zones_and_chains(
        is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr
    )
    if n_zones > 1 and max_stem_h > absorb_h:
        z_ymin, z_ymax = np.full(n_zones, 1 << 30, dtype=np.int32), np.full(n_zones, -1, dtype=np.int32)
        for r_id in j_nodes.tolist():
            z, y_val = int(zone_of[r_id]), int(run_y[r_id])
            if y_val < z_ymin[z]: z_ymin[z] = y_val
            if y_val > z_ymax[z]: z_ymax[z] = y_val
        mult = [1] * len(chains_runs)
        f_in, f_out = [len(z_in[z]) for z in range(n_zones)], [len(z_out[z]) for z in range(n_zones)]
        for z_src in sorted(range(n_zones), key=lambda z: int(z_ymin[z])):
            while f_in[z_src] > f_out[z_src]:
                q, best_path, visited_z = deque([(z_src, 0, [])]), None, {z_src}
                while q:
                    z_cur, hops, path = q.popleft()
                    if hops >= max_hops:
                        continue
                    for cid in z_out[z_cur]:
                        if mult[cid] >= 4 or len(chains_runs[cid]) > max_stem_h:
                            continue
                        z_nxt = c_out_z[cid]
                        if z_nxt < 0 or z_nxt in visited_z or int(z_ymax[z_nxt]) - int(z_ymin[z_src]) > max_super_zone_h:
                            continue
                        new_path = path + [cid]
                        if f_out[z_nxt] > f_in[z_nxt]:
                            best_path = (z_nxt, new_path); break
                        visited_z.add(z_nxt); q.append((z_nxt, hops + 1, new_path))
                    if best_path is not None:
                        break
                if best_path is None:
                    break
                z_dst, path_cids = best_path
                involved_zs = {z_src, z_dst} | {c_out_z[c] for c in path_cids if c_out_z[c] >= 0}
                if sum(1 for z in involved_zs for c in z_in[z] if c not in path_cids) > max_super_deg or sum(1 for z in involved_zs for c in z_out[z] if c not in path_cids) > max_super_deg:
                    break
                for cid in path_cids:
                    mult[cid] += 1
                f_out[z_src] += 1; f_in[z_dst] += 1
        if any(m >= 2 for m in mult):
            for cid, m in enumerate(mult):
                if m >= 2: is_junc[chains_runs[cid]] = True
            j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out = _build_zones_and_chains(
                is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr
            )
    zone_row_runs: list[dict[int, list[int]]] = [{} for _ in range(n_zones)]
    for r_id in j_nodes.tolist():
        zone_row_runs[int(zone_of[r_id])].setdefault(int(run_y[r_id]), []).append(r_id)
    arcs, zone_in, zone_out = [], {}, {}
    for cid, runs in enumerate(chains_runs):
        in_z, out_z = c_in_z[cid], c_out_z[cid]
        pts, vx_t, vx_b, col_t, col_b, col_a = _runs_to_polyline_and_meta(
            runs, run_y, run_x0, run_x1, has_top_zone=(in_z >= 0), has_bot_zone=(out_z >= 0), vel_win=vel_win, image=image
        )
        conf_sum = float(prob_u8[run_y[runs], (run_x0[runs] + run_x1[runs]) >> 1].astype(np.float64).sum()) / 255.0 if prob_u8 is not None else float(len(runs))
        a_id = len(arcs)
        arcs.append({
            "pts": pts, "arc": _arc_length(pts), "vx_top": vx_t, "vx_bot": vx_b,
            "ang_top": float(np.arctan(vx_t)), "ang_bot": float(np.arctan(vx_b)),
            "col_top": col_t, "col_bot": col_b, "col_all": col_a,
            "conf_sum": conf_sum, "n_px": len(runs), "in_z": in_z, "out_z": out_z,
        })
        if out_z >= 0: zone_in.setdefault(out_z, []).append(a_id)
        if in_z >= 0: zone_out.setdefault(in_z, []).append(a_id)
    if not arcs:
        return []
    next_arc, prev_arc, same_side_caps = {}, {}, []
    for zid in range(n_zones):
        in_list, out_list = zone_in.get(zid, []), zone_out.get(zid, [])
        if len(in_list) == 2 and len(out_list) == 0:
            a0, a1 = in_list[0], in_list[1]
            if abs(float(arcs[a0]["pts"][-1, 0] - arcs[a1]["pts"][-1, 0])) <= 80.0 and (image is None or float(np.linalg.norm(arcs[a0]["col_bot"] - arcs[a1]["col_bot"])) <= 95.0):
                same_side_caps.append((zid, 0, a0, a1))
            continue
        if len(in_list) == 0 and len(out_list) == 2:
            b0, b1 = out_list[0], out_list[1]
            if abs(float(arcs[b0]["pts"][0, 0] - arcs[b1]["pts"][0, 0])) <= 80.0 and (image is None or float(np.linalg.norm(arcs[b0]["col_top"] - arcs[b1]["col_top"])) <= 95.0):
                same_side_caps.append((zid, 1, b0, b1))
            continue
        if not in_list or not out_list:
            continue
        ni, no = len(in_list), len(out_list)
        C = np.full((ni, no), INF, dtype=np.float64)
        for ii, a in enumerate(in_list):
            pa, vxa, anga, cola = arcs[a]["pts"][-1], arcs[a]["vx_bot"], arcs[a]["ang_bot"], arcs[a]["col_bot"]
            for jj, b in enumerate(out_list):
                if a == b: continue
                pb = arcs[b]["pts"][0]
                dy_raw = float(pb[1] - pa[1])
                if dy_raw < -2.0: continue
                dy, dx_raw = max(1.0, dy_raw), abs(float(pb[0] - pa[0]))
                cd = float(np.linalg.norm(cola - arcs[b]["col_top"])) if image is not None else 0.0
                if not (dx_raw <= max(200.0, 35.0 * dy) or (dx_raw <= 1600.0 and dy <= 35.0 and (image is None or cd <= 75.0))):
                    continue
                vxb, angb = arcs[b]["vx_top"], arcs[b]["ang_top"]
                dy_ext = min(dy, 6.0)
                err_f = min(abs(float(pb[0]) - (float(pa[0]) + vxa * dy_ext)), dx_raw)
                err_b = min(abs(float(pa[0]) - (float(pb[0]) - vxb * dy_ext)), dx_raw)
                pos_err = 0.5 * (err_f + err_b) / max(8.0, dy)
                ang_w = 1.4 * float(np.exp(-max(0.0, dy - 6.0) / 14.0))
                C[ii, jj] = ang_w * abs(anga - angb) + 0.55 * min(pos_err, 6.0) + (5.0 * cd / 255.0 if image is not None else 0.0)
        slack = np.full((ni, ni), INF, dtype=np.float64); np.fill_diagonal(slack, max_zone_cost)
        ri, ci = linear_sum_assignment(np.hstack([C, slack]))
        for r_i, c_i in zip(ri.tolist(), ci.tolist()):
            if c_i < no and C[r_i, c_i] < max_zone_cost:
                next_arc[in_list[r_i]] = out_list[c_i]; prev_arc[out_list[c_i]] = in_list[r_i]
        if enable_residual_caps:
            for side_list, is_top_cap, used_map, pt_idx, col_key in ((in_list, 0, next_arc, -1, "col_bot"), (out_list, 1, prev_arc, 0, "col_top")):
                unm = [u for u in side_list if u not in used_map]
                if len(unm) >= 2:
                    cands = []
                    for i0 in range(len(unm)):
                        u0 = unm[i0]
                        for i1 in range(i0 + 1, len(unm)):
                            u1 = unm[i1]
                            dx_c = abs(float(arcs[u0]["pts"][pt_idx, 0] - arcs[u1]["pts"][pt_idx, 0]))
                            if dx_c > 90.0: continue
                            cd_c = float(np.linalg.norm(arcs[u0][col_key] - arcs[u1][col_key])) if image is not None else 0.0
                            if image is not None and cd_c > 95.0: continue
                            cands.append((dx_c + 0.5 * cd_c, u0, u1))
                    cands.sort(); used_res = set()
                    for _, u0, u1 in cands:
                        if u0 not in used_res and u1 not in used_res:
                            used_res.add(u0); used_res.add(u1)
                            same_side_caps.append((zid, is_top_cap, u0, u1))

    def _zone_bridge_pts(zid, p_start, p_end):
        y_a, y_b = int(np.rint(p_start[1])), int(np.rint(p_end[1]))
        if y_b <= y_a + 1: return None
        row_dict = zone_row_runs[zid] if 0 <= zid < len(zone_row_runs) else {}
        out_p, span = [], float(y_b - y_a)
        for yr in range(y_a + 1, y_b):
            t = float(yr - y_a) / span
            x_lin = float(p_start[0]) * (1.0 - t) + float(p_end[0]) * t
            cands = row_dict.get(yr)
            if cands:
                if len(cands) == 1:
                    r_id = cands[0]
                    x0_r, x1_r = float(run_x0[r_id]), float(run_x1[r_id])
                    out_p.append([0.5 * (x0_r + x1_r) if x1_r - x0_r <= 6.0 else min(max(x_lin, x0_r), x1_r), float(yr)])
                else:
                    best_x, best_d = x_lin, 1e18
                    for r_id in cands:
                        xc = min(max(x_lin, float(run_x0[r_id])), float(run_x1[r_id]))
                        d = abs(xc - x_lin)
                        if d < best_d: best_d, best_x = d, xc
                    out_p.append([best_x, float(yr)])
            else:
                out_p.append([x_lin, float(yr)])
        return np.asarray(out_p, dtype=np.float64) if out_p else None

    stitched_seqs, visited_s = [], set()
    for pass_u in (True, False):
        for a_i in range(len(arcs)):
            if a_i not in visited_s and ((a_i not in prev_arc) if pass_u else True):
                seq, cur = [], a_i
                while cur is not None and cur not in visited_s:
                    visited_s.add(cur); seq.append(cur); cur = next_arc.get(cur)
                stitched_seqs.append(seq)
    super_curves, arc_to_sc = [], {}
    for seq in stitched_seqs:
        pts_blocks, col_blocks = [], []
        for idx_s, a_id in enumerate(seq):
            if idx_s > 0:
                bp = _zone_bridge_pts(arcs[seq[idx_s - 1]]["out_z"], arcs[seq[idx_s - 1]]["pts"][-1], arcs[a_id]["pts"][0])
                if bp is not None: pts_blocks.append(bp)
            pts_blocks.append(arcs[a_id]["pts"]); col_blocks.append(arcs[a_id]["col_all"])
        cat_pts = np.concatenate(pts_blocks, axis=0) if len(pts_blocks) > 1 else pts_blocks[0]
        sc_idx = len(super_curves)
        super_curves.append({
            "pts": cat_pts, "arc": _arc_length(cat_pts), "col": np.mean(col_blocks, axis=0),
            "conf_sum": sum(arcs[a_id]["conf_sum"] for a_id in seq), "n_px": sum(arcs[a_id]["n_px"] for a_id in seq),
            "head_arc": seq[0], "tail_arc": seq[-1],
        })
        arc_to_sc[seq[0]] = sc_idx; arc_to_sc[seq[-1]] = sc_idx
    merged_alive = [True] * len(super_curves)
    for zid, is_top_cap, a0, a1 in same_side_caps:
        s0, s1 = arc_to_sc.get(a0, -1), arc_to_sc.get(a1, -1)
        if s0 < 0 or s1 < 0 or s0 == s1 or not (merged_alive[s0] and merged_alive[s1]): continue
        c0, c1 = super_curves[s0], super_curves[s1]
        if a0 not in (c0["head_arc"], c0["tail_arc"]) or a1 not in (c1["head_arc"], c1["tail_arc"]): continue
        a0_h = (c0["head_arc"] != c0["tail_arc"] and a0 == c0["head_arc"]) or (c0["head_arc"] == c0["tail_arc"] and is_top_cap == 1)
        a1_t = (c1["head_arc"] != c1["tail_arc"] and a1 == c1["tail_arc"]) or (c1["head_arc"] == c1["tail_arc"] and is_top_cap == 0)
        pts0, new_head = (c0["pts"][::-1], c0["tail_arc"]) if a0_h else (c0["pts"], c0["head_arc"])
        pts1, new_tail = (c1["pts"][::-1], c1["head_arc"]) if a1_t else (c1["pts"], c1["tail_arc"])
        row_dict = zone_row_runs[zid] if 0 <= zid < len(zone_row_runs) else {}
        cap_pts = []
        if row_dict:
            y_cap = min(row_dict.keys()) if is_top_cap == 1 else max(row_dict.keys())
            x_mid = 0.5 * (float(pts0[-1, 0]) + float(pts1[0, 0]))
            r_cap = min(row_dict[y_cap], key=lambda r: abs(0.5 * (run_x0[r] + run_x1[r]) - x_mid))
            cap_pts.append([min(max(x_mid, float(run_x0[r_cap])), float(run_x1[r_cap])), float(y_cap)])
        comb = np.concatenate([pts0] + ([np.asarray(cap_pts, dtype=np.float64)] if cap_pts else []) + [pts1], axis=0)
        c0["pts"] = comb; c0["arc"] = _arc_length(comb); c0["col"] = 0.5 * (c0["col"] + c1["col"])
        c0["conf_sum"] += c1["conf_sum"]; c0["n_px"] += c1["n_px"]
        c0["head_arc"] = new_head; c0["tail_arc"] = new_tail
        arc_to_sc[new_head] = s0; arc_to_sc[new_tail] = s0; merged_alive[s1] = False
    active_sc = [sc for idx, sc in enumerate(super_curves) if merged_alive[idx]]
    n_sc = len(active_sc)
    if n_sc == 0: return []
    for sc in active_sc:
        pts = sc["pts"]
        if pts[0, 1] > pts[-1, 1] or (pts[0, 1] == pts[-1, 1] and pts[0, 0] > pts[-1, 0]):
            sc["pts"] = pts[::-1]
    parent = list(range(n_sc))
    def find_root(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    next_sc, prev_sc = {}, {}
    if n_sc > 1 and gap_max > 0:
        ty, tx = np.array([sc["pts"][0, 1] for sc in active_sc]), np.array([sc["pts"][0, 0] for sc in active_sc])
        by, bx = np.array([sc["pts"][-1, 1] for sc in active_sc]), np.array([sc["pts"][-1, 0] for sc in active_sc])
        cols = np.array([sc["col"] for sc in active_sc], dtype=np.float64)
        by_top = np.argsort(ty); tys = ty[by_top]; cand = []
        for i in range(n_sc):
            js = by_top[np.searchsorted(tys, by[i] - 15.0, "left"):np.searchsorted(tys, by[i] + gap_max, "right")]
            js = js[js != i]
            if len(js) == 0: continue
            gap, dx = np.maximum(ty[js] - by[i], 0.0), np.abs(tx[js] - bx[i])
            cd = np.linalg.norm(cols[js] - cols[i], axis=1)
            ok = (dx <= gap_dx_base + gap_dx_slope * gap) & (image is None or cd <= col_max)
            for j, g_, d_, c_ in zip(js[ok].tolist(), gap[ok].tolist(), dx[ok].tolist(), cd[ok].tolist()):
                cand.append((d_ + 0.05 * g_ + 0.3 * c_, i, int(j)))
        cand.sort()
        for _, i, j in cand:
            if i in next_sc or j in prev_sc: continue
            ri, rj = find_root(i), find_root(j)
            if ri == rj: continue
            parent[rj] = ri; next_sc[i] = j; prev_sc[j] = i
    tracks, visited_t = [], set()
    for pass_u in (True, False):
        for i in range(n_sc):
            if i not in visited_t and ((i not in prev_sc) if pass_u else True):
                seq, cur = [], i
                while cur is not None and cur not in visited_t:
                    visited_t.add(cur); seq.append(cur); cur = next_sc.get(cur)
                tracks.append(seq)
    scored_tracks = []
    for seq in tracks:
        total_arc = sum(active_sc[k]["arc"] for k in seq)
        if total_arc < min_track_len: continue
        mean_conf = sum(active_sc[k]["conf_sum"] for k in seq) / max(1, sum(active_sc[k]["n_px"] for k in seq))
        poly = []
        for idx_s, k in enumerate(seq):
            if idx_s > 0: poly.append(None)
            poly.extend(np.rint(_simplify_poly(active_sc[k]["pts"], dp_tol)).astype(int).tolist())
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
            scored_tracks.append((mean_conf, total_arc, poly))
    scored_tracks.sort(key=lambda t: -(t[0] * np.log1p(t[1])))
    return scored_tracks


def extract_scored_curves_reeb(
    prob_u8: np.ndarray,
    image: np.ndarray | None = None,
    pixel_thresh: float = 0.36,
    lo_thresh: float | None = 0.20,
    **reeb_kwargs,
) -> list[tuple[float, float, list]]:
    fg = hysteresis_mask(prob_u8, hi_thr=pixel_thresh, lo_thr=lo_thresh)
    return _extract_reeb_core(fg, image=image, prob_u8=prob_u8, **reeb_kwargs)


_WORKER_METRIC = None


def _init_worker(metric_dir: str):
    global _WORKER_METRIC
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric as m_mod
    _WORKER_METRIC = m_mod


def _score_one(sol_1: pd.DataFrame, wid: str, curves_list: list) -> tuple[float, float, float, float] | None:
    sub_1 = pd.DataFrame({"id": [wid], "curves": [json.dumps(curves_list, separators=(",", ":"))]})
    det = _WORKER_METRIC.score_per_well(sol_1, sub_1, "id", details=True, n_jobs=1).get(wid)
    return tuple(float(v) for v in det) if det is not None else None


def _trace_phase1_worker(item: tuple) -> dict:
    wid, img_p, gt_curves_str, gt_zone_str, hard1x_p, blend1x_p, blend2x_p = item
    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    H, W = img.shape[:2]
    gt_curves = json.loads(gt_curves_str)
    z_ok = isinstance(gt_zone_str, str) and bool(gt_zone_str.strip())
    z_arr = np.asarray(json.loads(gt_zone_str), dtype=np.float64) if z_ok else np.array([[0.0, 0.0, float(W), float(H)]])
    if z_arr.ndim != 2 or len(z_arr) == 0:
        z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    sol_1 = pd.DataFrame({"id": [wid], "curves": [gt_curves_str], "zone": [gt_zone_str if z_ok else json.dumps(z_arr.tolist())], "Usage": ["Public"]})

    scores: dict = {}
    seams: dict = {}
    spur_out: dict = {}
    over_300: dict = {}

    # A0: Hard-crop 1x @ (0.36, 0.20) conf=0.64 (log rank & linear conf*arc rank)
    p_hard1x = np.load(hard1x_p)
    sc_h1 = extract_scored_curves_reeb(p_hard1x, img, pixel_thresh=0.36, lo_thresh=0.20)
    os.remove(hard1x_p); del p_hard1x
    over_300["A0"] = int(sum(1 for t in sc_h1 if t[0] >= 0.64) > MAX_CURVES)
    c_h1_log = format_curves_at_conf(sc_h1, 0.64, linear_rank=False)
    c_h1_lin = format_curves_at_conf(sc_h1, 0.64, linear_rank=True)
    scores["A0_hard1x"] = _score_one(sol_1, wid, c_h1_log)
    scores["A0_hard1x_linrank"] = _score_one(sol_1, wid, c_h1_lin)
    seams["A0_hard1x"] = count_seam_hits(c_h1_log)
    spur_out["A0_hard1x"] = analyze_spurious_windowed_single_well(gt_curves, c_h1_log, z_arr, img)
    del sc_h1, c_h1_log, c_h1_lin

    # A1: Smooth logit tile blend 1x @ (0.36, 0.20) conf=0.64
    p_blend1x = np.load(blend1x_p)
    sc_b1 = extract_scored_curves_reeb(p_blend1x, img, pixel_thresh=0.36, lo_thresh=0.20)
    os.remove(blend1x_p); del p_blend1x
    c_b1_log = format_curves_at_conf(sc_b1, 0.64, linear_rank=False)
    scores["A1_blend1x"] = _score_one(sol_1, wid, c_b1_log)
    seams["A1_blend1x"] = count_seam_hits(c_b1_log)
    del sc_b1, c_b1_log

    # A2: Blend + active-region 2x V-flip logit TTA + lean 4x4 grid
    p_blend2x = np.load(blend2x_p)
    grid_scores: dict = {}
    for cfg in MASK_CONFIGS:
        hi, lo = cfg
        sc_g = extract_scored_curves_reeb(p_blend2x, img, pixel_thresh=hi, lo_thresh=lo)
        if cfg == (0.36, 0.20):
            over_300["A2"] = int(sum(1 for t in sc_g if t[0] >= 0.64) > MAX_CURVES)
            c_b2_log = format_curves_at_conf(sc_g, 0.64, linear_rank=False)
            c_b2_lin = format_curves_at_conf(sc_g, 0.64, linear_rank=True)
            scores["A2_blend2x"] = _score_one(sol_1, wid, c_b2_log)
            scores["A2_blend2x_linrank"] = _score_one(sol_1, wid, c_b2_lin)
            seams["A2_blend2x"] = count_seam_hits(c_b2_log)
            spur_out["A2_blend2x"] = analyze_spurious_windowed_single_well(gt_curves, c_b2_log, z_arr, img)
            grid_scores[(cfg, 0.64)] = scores["A2_blend2x_linrank"]
            for cf in CAND_CONFS:
                if abs(cf - 0.64) > 1e-6:
                    grid_scores[(cfg, cf)] = _score_one(sol_1, wid, format_curves_at_conf(sc_g, cf, linear_rank=True))
            del c_b2_log, c_b2_lin
        else:
            for cf in CAND_CONFS:
                grid_scores[(cfg, cf)] = _score_one(sol_1, wid, format_curves_at_conf(sc_g, cf, linear_rank=True))
        del sc_g
    os.remove(blend2x_p); del p_blend2x, img
    gc.collect()
    return {"wid": wid, "scores": scores, "grid": grid_scores, "seams": seams, "spur": spur_out, "over_300": over_300}


if __name__ == "__main__":
    t_global = time.time()
    metric_dir = os.path.dirname(find("metric.py"))
    import torch

    try:
        ckpt_path = find("resnet34d_v1_ema.pt")
    except FileNotFoundError:
        ckpt_path = find("resnet34d_v1.pt")

    dev0 = "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev0 != "cpu":
        torch.backends.cudnn.benchmark = True
    n_gpus = torch.cuda.device_count()
    devices = [f"cuda:{i}" for i in range(max(1, n_gpus))] if dev0 != "cpu" else ["cpu"]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    base_net = build_resnet34d_unet(pretrained=False)
    base_net.load_state_dict(state)
    base_net.eval()
    nets = [copy.deepcopy(base_net).to(d).eval() for d in devices]
    del base_net, ckpt, state
    gc.collect()
    for m in nets:
        assert not m.training

    b12_csv = find("train_curves_b12.csv")
    b12_img = find("train_images_b12")
    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    seen80 = set(sol_full.sample(min(SEEN80_LIMIT, len(sol_full)), random_state=SEED)["id"])
    sol_pool = sol_full[~sol_full["id"].isin(seen80)]
    sol = sol_pool.sample(min(FRESH_LIMIT, len(sol_pool)), random_state=SEED).reset_index(drop=True)
    sol["Usage"] = "Public"
    print(f"Loaded {ckpt_path} on {devices} | Fresh unseen b12 cohort: {len(sol)} wells (excluded {len(seen80)} seen Phase 0 wells).", flush=True)

    @torch.inference_mode()
    def predict_well_phase1(row_tuple, gpu_i: int) -> tuple:
        wid, gt_curves_str, gt_zone_str = row_tuple
        img_p = os.path.join(b12_img, f"{wid}.tif")
        d, m = devices[gpu_i], nets[gpu_i]
        img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
        H, W, _ = img.shape
        gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)

        gt_curves = json.loads(gt_curves_str)
        z_ok = isinstance(gt_zone_str, str) and bool(gt_zone_str.strip())
        z_arr = np.asarray(json.loads(gt_zone_str), dtype=np.float64) if z_ok else np.array([[0.0, 0.0, float(W), float(H)]])
        if z_arr.ndim != 2 or len(z_arr) == 0:
            z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
        gt_x, gt_y, gt_c2, gt_s2, gt_h = sample_gt_orientation_points(gt_curves, z_arr)
        sort_y = np.argsort(gt_y) if len(gt_y) > 0 else np.zeros(0, dtype=np.int64)
        gt_ys_sorted = gt_y[sort_y] if len(gt_y) > 0 else np.zeros(0, dtype=np.float64)

        ys = list(range(0, H, CORE_H))
        xs = list(range(0, W, CORE_W))
        prob_hard1x = np.zeros((H, W), dtype=np.uint8)
        acc = BlendStripAccumulator(H, W, ov=OVERLAP, th=CORE_H, ramp_px=RAMP_PX)
        err_all, err_vert, err_horz, gt_p_vals = [], [], [], []

        for yi, y in enumerate(ys):
            row_tiles = [(xi, x) for xi, x in enumerate(xs)]
            for b0 in range(0, len(row_tiles), TILE_BATCH):
                sel = row_tiles[b0:b0 + TILE_BATCH]
                batch = np.full((len(sel), CROP_H, CROP_W, 4), 255, dtype=np.uint8)
                meta = []
                for j, (xi, x) in enumerate(sel):
                    y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)
                    y1, x1 = min(H, y + CORE_H + OVERLAP), min(W, x + CORE_W + OVERLAP)
                    crop = img[y0:y1, x0:x1]
                    hh, ww = crop.shape[:2]
                    batch[j, :hh, :ww, :3] = crop
                    batch[j, :, :ww, 3] = gx_lut[x0:x0 + ww][None, :]
                    meta.append((xi, x, y0, x0, hh, ww))

                t = torch.from_numpy(batch).to(d).permute(0, 3, 1, 2).float() / 255.0
                t_vf = t.clone()
                for j, (_, _, _, _, hh, ww) in enumerate(meta):
                    t_vf[j, :, :hh, :ww] = t[j, :, :hh, :ww].flip(1)

                with torch.autocast("cuda", dtype=torch.float16, enabled=(d != "cpu")):
                    out1 = m(t).float()
                    out_vf = m(t_vf).float()

                out1_np = out1.cpu().numpy()
                vf_l0 = out_vf[:, 0].cpu().numpy()
                for j, (xi, x, y0, x0, hh, ww) in enumerate(meta):
                    l1 = out1_np[j, 0, :hh, :ww]
                    lv = vf_l0[j, :hh, :ww][::-1, :]
                    l2 = 0.5 * (l1 + lv)

                    hh_c, ww_c = min(CORE_H, H - y), min(CORE_W, W - x)
                    oy, ox = y - y0, x - x0
                    p1_core = 1.0 / (1.0 + np.exp(-np.clip(l1[oy:oy + hh_c, ox:ox + ww_c], -20.0, 20.0)))
                    prob_hard1x[y:y + hh_c, x:x + ww_c] = np.clip(np.rint(p1_core * 255.0), 0.0, 255.0).astype(np.uint8)

                    acc.add_tile(
                        y0, x0, l1, l2,
                        top_ramp=(yi > 0), bot_ramp=(yi + 1 < len(ys)),
                        left_ramp=(xi > 0), right_ramp=(xi + 1 < len(xs)),
                    )

                    if len(gt_ys_sorted) > 0:
                        lo_i = np.searchsorted(gt_ys_sorted, float(y), "left")
                        hi_i = np.searchsorted(gt_ys_sorted, float(y + hh_c) - 1e-4, "right")
                        if hi_i > lo_i:
                            idxs = sort_y[lo_i:hi_i]
                            in_x = (gt_x[idxs] >= float(x)) & (gt_x[idxs] < float(x + ww_c) - 1e-4)
                            idxs = idxs[in_x]
                            if len(idxs) > 0:
                                py_loc = np.clip(np.rint(gt_y[idxs] - y0).astype(np.int32), 0, hh - 1)
                                px_loc = np.clip(np.rint(gt_x[idxs] - x0).astype(np.int32), 0, ww - 1)
                                c2_p = out1_np[j, 2, py_loc, px_loc]
                                s2_p = out1_np[j, 3, py_loc, px_loc]
                                degs = compute_orientation_error_deg(c2_p, s2_p, gt_c2[idxs], gt_s2[idxs])
                                err_all.append(degs)
                                mh = gt_h[idxs]
                                if mh.any(): err_horz.append(degs[mh])
                                if (~mh).any(): err_vert.append(degs[~mh])
                                py_c = np.clip(np.rint(gt_y[idxs] - y).astype(np.int32), 0, hh_c - 1)
                                px_c = np.clip(np.rint(gt_x[idxs] - x).astype(np.int32), 0, ww_c - 1)
                                gt_p_vals.append(p1_core[py_c, px_c].astype(np.float32))

            if yi + 1 < len(ys):
                acc.flush_up_to(y + CORE_H - OVERLAP)
            else:
                acc.flush_up_to(H)

        prob_blend1x, prob_blend2x = acc.finish()
        os.makedirs("/tmp/rogii_phase1", exist_ok=True)
        h1_p = f"/tmp/rogii_phase1/{wid}_hard1x.npy"
        b1_p = f"/tmp/rogii_phase1/{wid}_blend1x.npy"
        b2_p = f"/tmp/rogii_phase1/{wid}_blend2x.npy"
        np.save(h1_p, prob_hard1x)
        np.save(b1_p, prob_blend1x)
        np.save(b2_p, prob_blend2x)
        del img, prob_hard1x, prob_blend1x, prob_blend2x

        orient_stats = {
            "all": np.concatenate(err_all).astype(np.float32) if err_all else np.zeros(0, dtype=np.float32),
            "vert": np.concatenate(err_vert).astype(np.float32) if err_vert else np.zeros(0, dtype=np.float32),
            "horz": np.concatenate(err_horz).astype(np.float32) if err_horz else np.zeros(0, dtype=np.float32),
            "gt_p": np.concatenate(gt_p_vals).astype(np.float32) if gt_p_vals else np.zeros(0, dtype=np.float32),
        }
        return (wid, img_p, gt_curves_str, gt_zone_str, h1_p, b1_p, b2_p), orient_stats

    work_q: queue.Queue = queue.Queue()
    for r in sol.itertuples(index=False):
        work_q.put((str(r.id), r.curves, getattr(r, "zone", "")))

    cpu_pool = mp.get_context("spawn").Pool(processes=2, maxtasksperchild=8, initializer=_init_worker, initargs=(metric_dir,))
    sem = threading.Semaphore(4)
    lock = threading.Lock()
    worker_results: list[dict] = []
    orient_all, orient_vert, orient_horz, gt_probs = [], [], [], []
    errors: list[BaseException] = []
    done_cnt = [0]

    def _gpu_driver(gpu_i: int):
        while not errors:
            if (time.time() - t_global) > MAX_RUN_S:
                break
            try:
                item = work_q.get_nowait()
            except queue.Empty:
                break
            sem.acquire()
            try:
                trace_item, ostats = predict_well_phase1(item, gpu_i)
            except BaseException as exc:
                sem.release()
                with lock:
                    errors.append(exc)
                break
            with lock:
                orient_all.append(ostats["all"])
                orient_vert.append(ostats["vert"])
                orient_horz.append(ostats["horz"])
                gt_probs.append(ostats["gt_p"])

            def _on_done(res):
                with lock:
                    worker_results.append(res)
                    done_cnt[0] += 1
                    c_done = done_cnt[0]
                sem.release()
                if c_done == 1 or c_done % 25 == 0 or c_done == len(sol):
                    print(f"  Phase 1 processed {c_done}/{len(sol)} fresh b12 wells ({time.time() - t_global:.1f}s)", flush=True)

            def _on_err(exc):
                with lock:
                    errors.append(exc)
                sem.release()

            cpu_pool.apply_async(_trace_phase1_worker, (trace_item,), callback=_on_done, error_callback=_on_err)

    threads = [threading.Thread(target=_gpu_driver, args=(gi,), daemon=True) for gi in range(len(devices))]
    for th in threads: th.start()
    for th in threads: th.join()
    cpu_pool.close()
    cpu_pool.join()
    if errors:
        raise errors[0]

    by_wid = {r["wid"]: r for r in worker_results}
    ordered_wids = [str(wid) for wid in sol["id"] if str(wid) in by_wid]
    rng = np.random.default_rng(SEED)

    def _boot_vals(vals_list: list[float]):
        arr = np.array(vals_list, dtype=np.float64)
        bm = arr[rng.integers(0, len(arr), size=(10_000, len(arr)))].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return float(arr.mean()), float(bm.std(ddof=1)), float(lo), float(hi)

    def _paired(ref_map: dict[str, float | None], cand_map: dict[str, float | None]):
        pkeys = [k for k in ordered_wids if ref_map.get(k) is not None and cand_map.get(k) is not None]
        diffs = np.array([cand_map[k] - ref_map[k] for k in pkeys], dtype=np.float64)
        bd = diffs[rng.integers(0, len(pkeys), size=(10_000, len(pkeys)))].mean(axis=1)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        return len(pkeys), float(np.mean([ref_map[k] for k in pkeys])), float(np.mean([cand_map[k] for k in pkeys])), float(diffs.mean()), float(bd.std(ddof=1)), float(lo), float(hi), float((bd > 0).mean())

    lines = [
        f"=== ROGII PHASE 1 ABLATION ON {len(ordered_wids)} FRESH UNSEEN `b12` WELLS ({time.time() - t_global:.1f}s) ===",
        "\n=== 1. PARAMETER-FREE & RANKING ABLATIONS (`(0.36, 0.20) @ min_conf=0.64`, `[b12-fresh200-oof]`) ===",
        "stage              | curve_pq | boot_se | 95%_CI           | pairs | missed | spurious | seam_y%640 | over300",
        "-" * 108,
    ]
    stage_maps = {}
    for st in ("A0_hard1x", "A0_hard1x_linrank", "A1_blend1x", "A2_blend2x", "A2_blend2x_linrank"):
        det_vals = [by_wid[w]["scores"][st] for w in ordered_wids if by_wid[w]["scores"][st] is not None]
        arr = np.array(det_vals, dtype=np.float64)
        m, se, lo, hi = _boot_vals(arr[:, 0].tolist())
        stage_maps[st] = {w: (by_wid[w]["scores"][st][0] if by_wid[w]["scores"][st] is not None else None) for w in ordered_wids}
        if st in ("A0_hard1x", "A1_blend1x", "A2_blend2x"):
            sh = sum(by_wid[w]["seams"][st][0] for w in ordered_wids)
            stot = max(1, sum(by_wid[w]["seams"][st][1] for w in ordered_wids))
            seam_s = f"{100.0 * sh / stot:5.2f}%"
        else:
            seam_s = "  same"
        o3_key = "A2" if st.startswith("A2") else ("A0" if st.startswith("A0") else None)
        o3_s = f"{sum(by_wid[w]['over_300'][o3_key] for w in ordered_wids):3d}" if o3_key else "  -"
        lines.append(
            f"{st:18s} |   {m:.4f} |  {se:.4f} | [{lo:.4f}, {hi:.4f}] | {arr[:,1].mean():5.2f} | {arr[:,2].mean():6.2f} | {arr[:,3].mean():8.2f} | {seam_s:10s} | {o3_s:7s}"
        )

    lines.append("\n=== 10,000x PAIRED WELL-LEVEL BOOTSTRAP (PARAMETER-FREE CHANGES) ===")
    for label, r_k, c_k in (
        ("A1_blend1x vs A0_hard1x (tile logit blend)", "A0_hard1x", "A1_blend1x"),
        ("A2_blend2x vs A1_blend1x (2x active logit TTA)", "A1_blend1x", "A2_blend2x"),
        ("A2_blend2x vs A0_hard1x (blend + 2x logit TTA)", "A0_hard1x", "A2_blend2x"),
        ("Linear rank (A0_lin vs A0_log)", "A0_hard1x", "A0_hard1x_linrank"),
        ("Linear rank (A2_lin vs A2_log)", "A2_blend2x", "A2_blend2x_linrank"),
    ):
        n_p, rm, cm, d, se, lo, hi, pval = _paired(stage_maps[r_k], stage_maps[c_k])
        lines.append(f"  {label:46s} (n={n_p}): {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")

    lines.append("\n=== 2. GT ORIENTATION HEAD `(cos 2*theta, sin 2*theta)` & CENTERLINE PROB AUDIT ===")
    for lbl, chunks in (("ALL non-junc GT", orient_all), ("Near-vertical (<45deg)", orient_vert), ("Near-horiz jumping (>45deg)", orient_horz)):
        arr = np.concatenate([c for c in chunks if len(c) > 0]) if any(len(c) > 0 for c in chunks) else np.zeros(0, dtype=np.float32)
        if len(arr) > 0:
            q50, q75, q90 = np.percentile(arr, [50.0, 75.0, 90.0])
            lines.append(f"  {lbl:28s}: n={len(arr):8d} | mean={arr.mean():5.2f}deg | med={q50:5.2f}deg | p75={q75:5.2f}deg | p90={q90:5.2f}deg | <15deg={100*(arr<15).mean():5.1f}% | <30deg={100*(arr<30).mean():5.1f}%")
    gp = np.concatenate([c for c in gt_probs if len(c) > 0]) if any(len(c) > 0 for c in gt_probs) else np.zeros(0, dtype=np.float32)
    if len(gp) > 0:
        p10, p25, p50 = np.percentile(gp, [10.0, 25.0, 50.0])
        lines.append(f"  GT centerline p1x prob      : n={len(gp):8d} | p10={p10:.3f} | p25={p25:.3f} | med={p50:.3f} | frac<0.20={100*(gp<0.20).mean():5.1f}% | frac<0.36={100*(gp<0.36).mean():5.1f}% | frac<0.50={100*(gp<0.50).mean():5.1f}%")

    lines.append("\n=== 3. WINDOW-LEVEL (`1,600 px`) SPURIOUS BREAKDOWN ===")
    for st in ("A0_hard1x", "A2_blend2x"):
        tot = {k: sum(by_wid[w]["spur"][st][k] for w in ordered_wids) for k in ("n_windows", "n_gt_win", "n_pred_win", "n_matched_win", "frag_of_matched_gt", "frag_of_unmatched_gt", "grid_line", "unannotated_ink", "bg_noise")}
        n_sp = max(1, tot["frag_of_matched_gt"] + tot["frag_of_unmatched_gt"] + tot["grid_line"] + tot["unannotated_ink"] + tot["bg_noise"])
        tot_sp = tot["frag_of_matched_gt"] + tot["frag_of_unmatched_gt"] + tot["grid_line"] + tot["unannotated_ink"] + tot["bg_noise"]
        lines.append(f"  [{st}] windows={tot['n_windows']} | gt={tot['n_gt_win']} | pred={tot['n_pred_win']} | matched={tot['n_matched_win']} | spurious={tot_sp}")
        for k in ("frag_of_matched_gt", "frag_of_unmatched_gt", "grid_line", "unannotated_ink", "bg_noise"):
            lines.append(f"    {k:22s}: {tot[k]:5d} ({100.0 * tot[k] / n_sp:5.1f}%)")

    lines.append("\n=== 4. LEAN 4x4 HYSTERESIS GRID ON `blend2x` (`conf*arc` rank, `[b12-fresh200-oof]`) ===")
    lines.append("cfg         | conf | tag              | curve_pq | pairs | missed | spurious")
    lines.append("-" * 76)
    grid_pw = {}
    for cfg in MASK_CONFIGS:
        for cf in CAND_CONFS:
            det_list = [(w, by_wid[w]["grid"][(cfg, cf)]) for w in ordered_wids]
            grid_pw[(cfg, cf)] = {w: (d[0] if d is not None else None) for w, d in det_list}
            arr = np.array([d for _, d in det_list if d is not None], dtype=np.float64)
            tag = "[b12-oof-apriori]" if (cfg == (0.36, 0.20) and abs(cf - 0.64) < 1e-6) else "[b12-in-sample]"
            lines.append(f"({cfg[0]:.2f},{cfg[1]:.2f}) | {cf:.2f} | {tag:16s} |   {arr[:,0].mean():.4f} | {arr[:,1].mean():5.2f} | {arr[:,2].mean():6.2f} | {arr[:,3].mean():8.2f}")

    mid = len(ordered_wids) // 2
    half_a, half_b = set(ordered_wids[:mid]), set(ordered_wids[mid:])
    all_keys = list(grid_pw.keys())
    best_for_b = max(all_keys, key=lambda kk: np.mean([grid_pw[kk][w] for w in half_a if grid_pw[kk][w] is not None]))
    best_for_a = max(all_keys, key=lambda kk: np.mean([grid_pw[kk][w] for w in half_b if grid_pw[kk][w] is not None]))
    nested_map = {w: (grid_pw[best_for_a][w] if w in half_a else grid_pw[best_for_b][w]) for w in ordered_wids}
    nested_det = np.array([by_wid[w]["grid"][best_for_a if w in half_a else best_for_b] for w in ordered_wids if nested_map[w] is not None], dtype=np.float64)
    nm, nse, nlo, nhi = _boot_vals([v for v in nested_map.values() if v is not None])
    lines.append(f"\nSTRICT [nested] (`100 -> 100`) [b12-fresh200-oof]: curve_pq={nm:.4f} (SE={nse:.4f}, CI=[{nlo:.4f}, {nhi:.4f}], pairs={nested_det[:,1].mean():.2f}, missed={nested_det[:,2].mean():.2f}, spurious={nested_det[:,3].mean():.2f}, for_A={best_for_a}, for_B={best_for_b})")
    for lbl, r_k in (("Nested Grid vs A0_hard1x", "A0_hard1x"), ("Nested Grid vs A2_blend2x", "A2_blend2x")):
        n_p, rm, cm, d, se, lo, hi, pval = _paired(stage_maps[r_k], nested_map)
        lines.append(f"  {lbl:28s} (n={n_p}): {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")

    lines.append(f"\nDONE Phase 1 ablation in {(time.time() - t_global) / 60:.1f} min")
    for ln in lines:
        print(ln, flush=True)
    with open("/kaggle/working/phase1_b12_ablation_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
