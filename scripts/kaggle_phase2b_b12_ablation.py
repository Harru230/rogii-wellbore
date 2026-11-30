# Self-contained Kaggle GPU (`2x T4`) Phase 2b Ablation on 280 Dev Wells (`b12-dev280`)
# Uses full 6-epoch `resnet34d_b01_b10_ema.pt` (`adamppal/rogii-v1-weights`, sha256=87af2f3f...)
# Isolates strictly on `dev280` (`140 -> 140` [nested], keeping `holdout135` untouched):
#   B0_v7_ref     : Reeb v7 baseline at `(0.65, 0.42) @ 0.74` (Phase 2a reference `0.7030`)
#   B1_v7_upper   : Expanded upper hysteresis grid `(0.65..0.82, 0.42..0.58)` (check `EDGE_WARNING`)
#   B2_ridge2d_v7 : Parameter-free 2D separable ridge peak suppression + Reeb v7
#   B3_v8_linker  : Tangent + Prob-Bridge + Wrap-Around Stage-2 Linker `v8` (fixing 81.1% fragmentation)
#   B4_ridge2d_v8 : 2D ridge suppression + Linker `v8`
from __future__ import annotations

from collections import deque
import copy
import gc
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import subprocess
import sys
import threading
import time
import zlib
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

BACKBONE = "resnet34d"
CROP_H, CROP_W = 768, 1792
OVERLAP = 64
CORE_H, CORE_W = CROP_H - 2 * OVERLAP, CROP_W - 2 * OVERLAP  # 640, 1664
RAMP_PX = 2 * OVERLAP  # 128
TILE_BATCH = 4
SEEN80_LIMIT = 80
FRESH200_LIMIT = 200
SEED = 2026
EXPECTED_SHA_PREFIX = "87af2f3f"

MAX_CURVES, MAX_POINTS, INF = 300, 4_800_000, 1e6
REEB_MAX_STEM_H = 1200
REEB_MAX_SUPER_H = 1500
REEB_MAX_HOPS = 8
REEB_MAX_SUPER_DEG = 28
REEB_RESIDUAL_CAPS = True
REEB_GAP_MAX = 2500.0
REEB_GAP_DX_BASE = 20.0
REEB_GAP_DX_SLOPE = 0.08

B0_CFGS = [(0.65, 0.42)]
B0_CONFS = [0.74]

B1_CFGS = [(0.60, 0.38), (0.65, 0.42), (0.68, 0.46), (0.72, 0.48), (0.75, 0.52), (0.78, 0.55), (0.82, 0.58)]
B2_CFGS = [(0.55, 0.28), (0.65, 0.35), (0.72, 0.42), (0.78, 0.48)]
B3_CFGS = [(0.60, 0.38), (0.65, 0.42), (0.72, 0.48), (0.75, 0.52), (0.78, 0.55), (0.82, 0.58)]
B4_CFGS = [(0.55, 0.28), (0.65, 0.35), (0.72, 0.42), (0.78, 0.48)]
CAND_CONFS = [0.68, 0.74, 0.78, 0.82]


def find(name: str, root: str = "/kaggle/input") -> str:
    for dp, dns, fns in os.walk(root):
        if name in dns or name in fns:
            return os.path.join(dp, name)
    raise FileNotFoundError(f"{name} not found under {root}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def split_b12_cohorts(sol_full: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic 3-way partition matching Phase 2a: seen80 + fresh200 = dev280; holdout135 stays locked."""
    seen80 = sol_full.sample(min(SEEN80_LIMIT, len(sol_full)), random_state=seed).reset_index(drop=True)
    seen_ids = set(seen80["id"].astype(str))
    pool = sol_full[~sol_full["id"].astype(str).isin(seen_ids)]
    fresh200 = pool.sample(min(FRESH200_LIMIT, len(pool)), random_state=seed).reset_index(drop=True)
    dev280 = pd.concat([seen80, fresh200], ignore_index=True)
    dev_ids = set(dev280["id"].astype(str))
    holdout135 = sol_full[~sol_full["id"].astype(str).isin(dev_ids)].reset_index(drop=True)
    return seen80, fresh200, dev280, holdout135


def compute_nested_split_ids(ordered_wids: list[str], seen80_ids: list[str], fresh200_ids: list[str]) -> tuple[set[str], set[str]]:
    half_a = set(seen80_ids[:40]) | set(fresh200_ids[:100])
    half_b = set(ordered_wids) - half_a
    return half_a, half_b


def build_resnet34d_unet(pretrained: bool = False):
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

    return FullResTimmUNet(BACKBONE, is_pretrained=pretrained)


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


class BlendStripAccumulatorSingle:
    def __init__(self, H: int, W: int, ov: int = OVERLAP, th: int = CORE_H, ramp_px: int = RAMP_PX):
        self.H = int(H)
        self.W = int(W)
        self.ov = int(ov)
        self.th = int(th)
        self.ramp_px = int(ramp_px)
        self.band_h = min(self.H, self.th + 4 * self.ov)
        self.strip_y0 = 0
        self.acc2 = np.zeros((self.band_h, self.W), dtype=np.float64)
        self.w_acc = np.zeros((self.band_h, self.W), dtype=np.float64)
        self.prob2x = np.zeros((self.H, self.W), dtype=np.uint8)

    def add_tile(self, y0: int, x0: int, logit2_hw: np.ndarray, top_ramp: bool, bot_ramp: bool, left_ramp: bool, right_ramp: bool) -> None:
        hh, ww = logit2_hw.shape
        ry0 = y0 - self.strip_y0
        ry1 = ry0 + hh
        if ry0 < 0 or ry1 > self.band_h:
            raise ValueError(f"Tile [{y0}:{y0 + hh}] exceeds strip [{self.strip_y0}:{self.strip_y0 + self.band_h}]")
        w = make_tile_blend_weights(hh, ww, top_ramp, bot_ramp, left_ramp, right_ramp, ramp_px=self.ramp_px)
        self.acc2[ry0:ry1, x0:x0 + ww] += w * logit2_hw
        self.w_acc[ry0:ry1, x0:x0 + ww] += w

    def flush_up_to(self, y_ready: int) -> None:
        y_ready = min(self.H, max(self.strip_y0, int(y_ready)))
        n_rows = y_ready - self.strip_y0
        if n_rows <= 0:
            return
        w_sub = np.maximum(self.w_acc[:n_rows], 1e-6)
        l2 = np.clip(self.acc2[:n_rows] / w_sub, -20.0, 20.0)
        p2 = 1.0 / (1.0 + np.exp(-l2))
        self.prob2x[self.strip_y0:y_ready] = np.clip(np.rint(p2 * 255.0), 0.0, 255.0).astype(np.uint8)
        tail = self.band_h - n_rows
        if tail > 0:
            self.acc2[:tail] = self.acc2[n_rows:]
            self.w_acc[:tail] = self.w_acc[n_rows:]
        self.acc2[tail:] = 0.0
        self.w_acc[tail:] = 0.0
        self.strip_y0 = y_ready

    def finish(self) -> np.ndarray:
        self.flush_up_to(self.H)
        return self.prob2x


# --- Window-Level Spurious Forensics ---

def _curve_to_segments(curves_list: list) -> list[list]:
    per_curve: list[list] = []
    for c in curves_list:
        parts, cur = [], []
        for pt in list(c) + [None]:
            if pt is None:
                if len(cur) >= 2:
                    arr = np.asarray(cur, dtype=np.float64)
                    p0, p1 = arr[:-1], arr[1:]
                    sl = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])
                    keep = sl >= 1e-6
                    if keep.any():
                        p0, p1, sl = p0[keep], p1[keep], sl[keep]
                        bx0, by0 = float(min(p0[:, 0].min(), p1[:, 0].min())), float(min(p0[:, 1].min(), p1[:, 1].min()))
                        bx1, by1 = float(max(p0[:, 0].max(), p1[:, 0].max())), float(max(p0[:, 1].max(), p1[:, 1].max()))
                        parts.append((p0, p1, sl, (bx0, by0, bx1, by1)))
                cur = []
            else:
                cur.append(pt)
        if parts:
            per_curve.append(parts)
    return per_curve


def _resample_pre_split_in_rect(pre_curves: list, rx0: float, ry0: float, rx1: float, ry1: float, step_px: float = 2.0) -> list[np.ndarray]:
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


def _new_spur_stats() -> dict[str, int]:
    return {
        "n_windows": 0, "n_gt_win": 0, "n_pred_win": 0, "n_matched_win": 0,
        "frag_of_matched_gt": 0, "frag_of_unmatched_gt": 0, "grid_line": 0, "unannotated_ink": 0, "bg_noise": 0,
    }


def analyze_spurious_windowed_multi_well(
    gt_curves: list,
    curves_by_tag: dict[str, list],
    zones_arr: np.ndarray,
    img: np.ndarray,
    win_h: int = 1600,
    tau: float = 4.0,
    step_px: float = 2.0,
) -> dict[str, dict[str, int]]:
    """Compute window-level spurious breakdowns for multiple candidate curve sets sharing one GT/image."""
    H, W = img.shape[:2]
    if zones_arr.ndim != 2 or len(zones_arr) == 0:
        zones_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    gt_pre = _curve_to_segments(gt_curves)
    pr_pre_by_tag = {tag: _curve_to_segments(cl) for tag, cl in curves_by_tag.items()}
    out = {tag: _new_spur_stats() for tag in curves_by_tag}

    for zx0, zy0, zx1, zy1 in zones_arr.tolist():
        if zx1 <= zx0 or zy1 <= zy0:
            continue
        wy0 = float(zy0)
        while wy0 < zy1 - 1e-6:
            wy1 = min(float(zy1), wy0 + float(win_h))
            gt_pts = _resample_pre_split_in_rect(gt_pre, float(zx0), wy0, float(zx1), wy1, step_px=step_px)
            pr_by_tag = {
                tag: _resample_pre_split_in_rect(pr_pre, float(zx0), wy0, float(zx1), wy1, step_px=step_px)
                for tag, pr_pre in pr_pre_by_tag.items()
            }
            for tag in curves_by_tag:
                out[tag]["n_windows"] += 1
                out[tag]["n_gt_win"] += len(gt_pts)

            if any(pr_by_tag.values()):
                gt_trees = [cKDTree(g) for g in gt_pts]
                all_gt_tree = cKDTree(np.vstack(gt_pts)) if gt_pts else None
                gt_bboxes = [(g[:, 0].min(), g[:, 1].min(), g[:, 0].max(), g[:, 1].max()) for g in gt_pts]

                for tag, pr_pts in pr_by_tag.items():
                    if not pr_pts:
                        continue
                    t_out = out[tag]
                    t_out["n_pred_win"] += len(pr_pts)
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
                    t_out["n_matched_win"] += len(matched_p)
                    for p_idx, (prec_gt, best_g_idx, x_span, y_span, dark_ink) in enumerate(p_meta):
                        if p_idx in matched_p:
                            continue
                        if prec_gt >= 0.45:
                            if best_g_idx is not None and best_g_idx in matched_g:
                                t_out["frag_of_matched_gt"] += 1
                            else:
                                t_out["frag_of_unmatched_gt"] += 1
                        elif x_span <= 10.0 or y_span <= 10.0:
                            t_out["grid_line"] += 1
                        elif dark_ink >= 0.35:
                            t_out["unannotated_ink"] += 1
                        else:
                            t_out["bg_noise"] += 1
            wy0 = wy1
    return out


def analyze_spurious_windowed_single_well(
    gt_curves: list,
    pred_curves: list,
    zones_arr: np.ndarray,
    img: np.ndarray,
    win_h: int = 1600,
    tau: float = 4.0,
    step_px: float = 2.0,
) -> dict[str, int]:
    return analyze_spurious_windowed_multi_well(
        gt_curves, {"_single": pred_curves}, zones_arr, img, win_h=win_h, tau=tau, step_px=step_px
    )["_single"]


# --- Parameter-Free 2D Separable Ridge Suppression ---

def ridge_suppress_prob_u8(prob_u8: np.ndarray, prom_u8: int = 12, tol_u8: int = 28) -> np.ndarray:
    """Thin broad Gaussian ridges (sigma_c=1.5) via separable H/V prominence while preserving crossings."""
    kh = np.ones((1, 5), dtype=np.uint8)
    kv = np.ones((5, 1), dtype=np.uint8)
    h_max = cv2.dilate(prob_u8, kh)
    h_min = cv2.erode(prob_u8, kh)
    v_max = cv2.dilate(prob_u8, kv)
    v_min = cv2.erode(prob_u8, kv)
    p16 = prob_u8.astype(np.int16)
    on_h = (p16 + int(tol_u8) >= h_max) & (p16 >= h_min.astype(np.int16) + int(prom_u8))
    on_v = (p16 + int(tol_u8) >= v_max) & (p16 >= v_min.astype(np.int16) + int(prom_u8))
    on_junc = prob_u8 >= 204
    return np.where(on_h | on_v | on_junc, prob_u8, 0).astype(np.uint8)


# --- Reeb Extractor v7 & Linker v8 ---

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


def format_curves_at_conf(scored_list: list[tuple[float, float, list]], min_conf: float) -> list:
    items = sorted((t for t in scored_list if t[0] >= min_conf), key=lambda t: -(t[0] * t[1]))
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


def _sample_bridge_prob_and_ink(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    prob_u8: np.ndarray | None,
    image: np.ndarray | None,
) -> tuple[float, float, float]:
    d = float(np.hypot(x1 - x0, y1 - y0))
    K = min(48, max(5, int(d / 3.0)))
    t = np.linspace(0.1, 0.9, K)
    xs = np.rint(x0 + t * (x1 - x0)).astype(np.int32)
    ys = np.rint(y0 + t * (y1 - y0)).astype(np.int32)
    H, W = prob_u8.shape if prob_u8 is not None else image.shape[:2]
    xs_c = np.clip(xs, 0, W - 1)
    ys_c = np.clip(ys, 0, H - 1)
    dy_off = np.array([-1, 0, 1], dtype=np.int32)

    mean_p, min_p = 0.0, 0.0
    if prob_u8 is not None:
        yy = np.clip(ys_c[:, None, None] + dy_off[:, None], 0, H - 1)
        xx = np.clip(xs_c[:, None, None] + dy_off[None, :], 0, W - 1)
        p_vals = prob_u8[yy, xx].reshape(K, 9).max(axis=1).astype(np.float64) / 255.0
        mean_p = float(p_vals.mean())
        min_p = float(p_vals.min())

    ink_frac = 0.0
    if image is not None:
        yy_i = np.clip(ys_c[:, None] + dy_off[None, :], 0, H - 1)
        dark = image[yy_i, xs_c[:, None]].min(axis=(1, 2)) < 205
        ink_frac = float(dark.mean())
    return mean_p, min_p, ink_frac


def _sc_endpoint_colors_and_vel(active_sc: list[dict], image: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_sc = len(active_sc)
    vx_top = np.zeros(n_sc, dtype=np.float64)
    vx_bot = np.zeros(n_sc, dtype=np.float64)
    col_top = np.array([sc["col"] for sc in active_sc], dtype=np.float64)
    col_bot = col_top.copy()
    H, W = image.shape[:2] if image is not None else (0, 0)

    for i, sc in enumerate(active_sc):
        pts = sc["pts"]
        pts_t = pts[pts[:, 1] <= pts[0, 1] + 20.0]
        if len(pts_t) >= 2:
            vx_top[i] = float(np.clip((pts_t[-1, 0] - pts_t[0, 0]) / max(1.0, float(pts_t[-1, 1] - pts_t[0, 1])), -25.0, 25.0))
        pts_b = pts[pts[:, 1] >= pts[-1, 1] - 20.0]
        if len(pts_b) >= 2:
            vx_bot[i] = float(np.clip((pts_b[-1, 0] - pts_b[0, 0]) / max(1.0, float(pts_b[-1, 1] - pts_b[0, 1])), -25.0, 25.0))
        if image is not None and len(pts) > 0:
            k_t = pts[:min(25, len(pts))]
            k_b = pts[-min(25, len(pts)):]
            yt = np.clip(np.rint(k_t[:, 1]).astype(np.int32), 0, H - 1)
            xt = np.clip(np.rint(k_t[:, 0]).astype(np.int32), 0, W - 1)
            yb = np.clip(np.rint(k_b[:, 1]).astype(np.int32), 0, H - 1)
            xb = np.clip(np.rint(k_b[:, 0]).astype(np.int32), 0, W - 1)
            col_top[i] = np.median(image[yt, xt].astype(np.float64), axis=0)
            col_bot[i] = np.median(image[yb, xb].astype(np.float64), axis=0)
    return vx_top, vx_bot, col_top, col_bot


def _interp_bridge_pts(p_start: np.ndarray, p_end: np.ndarray, step_px: float = 4.0) -> list[list[int]]:
    d = float(np.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1]))
    n_seg = max(2, int(np.ceil(d / step_px)))
    out = []
    for k in range(1, n_seg):
        t = float(k) / float(n_seg)
        x = int(np.rint(float(p_start[0]) * (1.0 - t) + float(p_end[0]) * t))
        y = int(np.rint(float(p_start[1]) * (1.0 - t) + float(p_end[1]) * t))
        out.append([x, y])
    return out


def _extract_reeb_core(
    fg: np.ndarray,
    image: np.ndarray | None = None,
    prob_u8: np.ndarray | None = None,
    linker_mode: str = "v7",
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
    if n_sc == 0:
        return []
    for sc in active_sc:
        pts = sc["pts"]
        if pts[0, 1] > pts[-1, 1] or (pts[0, 1] == pts[-1, 1] and pts[0, 0] > pts[-1, 0]):
            sc["pts"] = pts[::-1]

    parent = list(range(n_sc))

    def find_root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    next_sc, prev_sc = {}, {}
    bridge_flag: dict[tuple[int, int], bool] = {}

    if n_sc > 1 and gap_max > 0:
        ty = np.array([sc["pts"][0, 1] for sc in active_sc])
        tx = np.array([sc["pts"][0, 0] for sc in active_sc])
        by = np.array([sc["pts"][-1, 1] for sc in active_sc])
        bx = np.array([sc["pts"][-1, 0] for sc in active_sc])
        by_top = np.argsort(ty)
        tys = ty[by_top]

        if linker_mode == "v8":
            vx_top, vx_bot, col_top, col_bot = _sc_endpoint_colors_and_vel(active_sc, image)
            cand_v8: list[tuple[float, int, int, bool]] = []
            for i in range(n_sc):
                js = by_top[np.searchsorted(tys, by[i] - 8.0, "left"):np.searchsorted(tys, by[i] + gap_max, "right")]
                for j_val in js.tolist():
                    if j_val == i:
                        continue
                    raw_dy = float(ty[j_val] - by[i])
                    gap = max(0.0, raw_dy)
                    dx = abs(float(tx[j_val] - bx[i]))
                    cd = float(np.linalg.norm(col_bot[i] - col_top[j_val])) if image is not None else 0.0

                    if raw_dy >= -8.0 and gap <= gap_max and dx <= gap_dx_base + gap_dx_slope * gap and (image is None or cd <= col_max):
                        use_interp = False
                        if 2.0 <= raw_dy <= 90.0 and dx <= 50.0:
                            if prob_u8 is None:
                                use_interp = True
                            else:
                                mean_p, min_p, _ = _sample_bridge_prob_and_ink(bx[i], by[i], tx[j_val], ty[j_val], prob_u8, image)
                                use_interp = (mean_p >= 0.14 and min_p >= 0.04)
                        cand_v8.append((dx + 0.05 * gap + 0.3 * cd, i, j_val, use_interp))
                    elif 0.0 <= raw_dy <= 220.0 and dx <= min(260.0, max(45.0, 12.0 * max(2.0, gap))) and (image is None or cd <= col_max):
                        pred_f = float(bx[i]) + float(vx_bot[i]) * gap
                        pred_b = float(tx[j_val]) - float(vx_top[j_val]) * gap
                        err_tan = 0.5 * (abs(float(tx[j_val]) - pred_f) + abs(float(bx[i]) - pred_b))
                        if err_tan <= 22.0 + 0.18 * gap:
                            if prob_u8 is not None:
                                mean_p, min_p, _ = _sample_bridge_prob_and_ink(bx[i], by[i], tx[j_val], ty[j_val], prob_u8, image)
                                ok_p = mean_p >= 0.14
                                use_interp = (2.0 <= raw_dy <= 140.0 and min_p >= 0.04)
                                p_pen = 40.0 * (1.0 - mean_p)
                            else:
                                ok_p, use_interp, p_pen = True, (2.0 <= raw_dy <= 140.0), 0.0
                            if ok_p:
                                cost = err_tan + 0.15 * gap + 0.35 * cd + p_pen
                                cand_v8.append((cost, i, j_val, use_interp))
                    elif 150.0 <= dx <= 3200.0 and -4.0 <= raw_dy <= 35.0 and active_sc[i]["arc"] >= 45.0 and active_sc[j_val]["arc"] >= 45.0 and (image is None or cd <= 70.0):
                        mean_p, _, ink_frac = _sample_bridge_prob_and_ink(bx[i], by[i], tx[j_val], ty[j_val], prob_u8, image)
                        if (prob_u8 is not None and mean_p >= 0.05) or (image is not None and ink_frac >= 0.35):
                            cost = 15.0 + 0.02 * dx + 1.2 * max(0.0, raw_dy) + 0.5 * cd
                            cand_v8.append((cost, i, j_val, False))

            cand_v8.sort()
            for _, i, j, use_interp in cand_v8:
                if i in next_sc or j in prev_sc:
                    continue
                ri, rj = find_root(i), find_root(j)
                if ri == rj:
                    continue
                parent[rj] = ri
                next_sc[i] = j
                prev_sc[j] = i
                bridge_flag[(i, j)] = use_interp
        else:
            cols = np.array([sc["col"] for sc in active_sc], dtype=np.float64)
            cand = []
            for i in range(n_sc):
                js = by_top[np.searchsorted(tys, by[i] - 15.0, "left"):np.searchsorted(tys, by[i] + gap_max, "right")]
                js = js[js != i]
                if len(js) == 0:
                    continue
                gap, dx = np.maximum(ty[js] - by[i], 0.0), np.abs(tx[js] - bx[i])
                cd = np.linalg.norm(cols[js] - cols[i], axis=1)
                ok = (dx <= gap_dx_base + gap_dx_slope * gap) & (image is None or cd <= col_max)
                for j, g_, d_, c_ in zip(js[ok].tolist(), gap[ok].tolist(), dx[ok].tolist(), cd[ok].tolist()):
                    cand.append((d_ + 0.05 * g_ + 0.3 * c_, i, int(j)))
            cand.sort()
            for _, i, j in cand:
                if i in next_sc or j in prev_sc:
                    continue
                ri, rj = find_root(i), find_root(j)
                if ri == rj:
                    continue
                parent[rj] = ri
                next_sc[i] = j
                prev_sc[j] = i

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
        if total_arc < min_track_len:
            continue
        mean_conf = sum(active_sc[k]["conf_sum"] for k in seq) / max(1, sum(active_sc[k]["n_px"] for k in seq))
        poly = []
        for idx_s, k in enumerate(seq):
            if idx_s > 0:
                prev_k = seq[idx_s - 1]
                if bridge_flag.get((prev_k, k), False):
                    poly.extend(_interp_bridge_pts(active_sc[prev_k]["pts"][-1], active_sc[k]["pts"][0]))
                else:
                    poly.append(None)
            poly.extend(np.rint(_simplify_poly(active_sc[k]["pts"], dp_tol)).astype(int).tolist())
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
            scored_tracks.append((mean_conf, total_arc, poly))
    scored_tracks.sort(key=lambda t: -(t[0] * np.log1p(t[1])))
    return scored_tracks


def extract_scored_curves_reeb(
    prob_u8: np.ndarray,
    image: np.ndarray | None = None,
    pixel_thresh: float = 0.65,
    lo_thresh: float | None = 0.42,
    use_ridge: bool = False,
    linker_mode: str = "v7",
    **reeb_kwargs,
) -> list[tuple[float, float, list]]:
    mask_src = ridge_suppress_prob_u8(prob_u8) if use_ridge else prob_u8
    fg = hysteresis_mask(mask_src, hi_thr=pixel_thresh, lo_thr=lo_thresh)
    return _extract_reeb_core(fg, image=image, prob_u8=prob_u8, linker_mode=linker_mode, **reeb_kwargs)


# --- Kaggle Worker Pool & Scoring ---

_WORKER_METRIC = None


def _init_eval_worker(metric_dir: str):
    global _WORKER_METRIC
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric as m_mod
    _WORKER_METRIC = m_mod


def _score_one(sol_1: pd.DataFrame, wid: str, curves_list: list) -> tuple[float, float, float, float] | None:
    sub_1 = pd.DataFrame({"id": [wid], "curves": [json.dumps(curves_list, separators=(",", ":"))]})
    det = _WORKER_METRIC.score_per_well(sol_1, sub_1, "id", details=True, n_jobs=1).get(wid)
    return tuple(float(v) for v in det) if det is not None else None


def _eval_phase2b_worker(item: tuple) -> dict:
    wid, img_p, gt_curves_str, gt_zone_str, prob_p = item
    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    H, W = img.shape[:2]
    z_ok = isinstance(gt_zone_str, str) and bool(gt_zone_str.strip())
    z_arr = np.asarray(json.loads(gt_zone_str), dtype=np.float64) if z_ok else np.array([[0.0, 0.0, float(W), float(H)]])
    if z_arr.ndim != 2 or len(z_arr) == 0:
        z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    sol_1 = pd.DataFrame({"id": [wid], "curves": [gt_curves_str], "zone": [gt_zone_str if z_ok else json.dumps(z_arr.tolist())], "Usage": ["Public"]})

    prob2x = np.load(prob_p)
    prob_ridge = ridge_suppress_prob_u8(prob2x)

    stage_specs = [
        ("B0", B0_CFGS, B0_CONFS, False, "v7"),
        ("B1", B1_CFGS, CAND_CONFS, False, "v7"),
        ("B2", B2_CFGS, CAND_CONFS, True, "v7"),
        ("B3", B3_CFGS, CAND_CONFS, False, "v8"),
        ("B4", B4_CFGS, CAND_CONFS, True, "v8"),
    ]
    scores: dict = {}
    curves_z: dict = {}
    cache_masks: dict = {}
    for st_name, cfgs, confs, is_ridge, l_mode in stage_specs:
        src_u8 = prob_ridge if is_ridge else prob2x
        for cfg in cfgs:
            hi, lo = cfg
            ckey = (is_ridge, l_mode, cfg)
            if ckey not in cache_masks:
                fg = hysteresis_mask(src_u8, hi_thr=hi, lo_thr=lo)
                cache_masks[ckey] = _extract_reeb_core(fg, image=img, prob_u8=prob2x, linker_mode=l_mode)
            sc_g = cache_masks[ckey]
            for cf in confs:
                gkey = (st_name, cfg, cf)
                c_list = format_curves_at_conf(sc_g, cf)
                scores[gkey] = _score_one(sol_1, wid, c_list)
                curves_z[gkey] = zlib.compress(pickle.dumps(c_list, protocol=pickle.HIGHEST_PROTOCOL), level=1)

    cache_masks.clear()
    os.remove(prob_p)
    del prob2x, prob_ridge, img
    gc.collect()
    return {"wid": wid, "scores": scores, "curves_z": curves_z}


def _eval_spur_multi_worker(item: tuple) -> tuple[str, dict[str, dict[str, int]]]:
    wid, img_p, gt_curves_str, gt_zone_str, curves_z_by_tag = item
    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    H, W = img.shape[:2]
    gt_curves = json.loads(gt_curves_str)
    z_ok = isinstance(gt_zone_str, str) and bool(gt_zone_str.strip())
    z_arr = np.asarray(json.loads(gt_zone_str), dtype=np.float64) if z_ok else np.array([[0.0, 0.0, float(W), float(H)]])
    if z_arr.ndim != 2 or len(z_arr) == 0:
        z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    curves_by_tag = {tag: pickle.loads(zlib.decompress(cz)) for tag, cz in curves_z_by_tag.items()}
    res = analyze_spurious_windowed_multi_well(gt_curves, curves_by_tag, z_arr, img)
    del img, curves_by_tag, gt_curves
    gc.collect()
    return wid, res


def _predict_well_blend2x(img_p: str, model_eval, dev: str, tile_batch: int) -> np.ndarray:
    import torch

    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    H, W, _ = img.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)

    ys = list(range(0, H, CORE_H))
    xs = list(range(0, W, CORE_W))
    acc = BlendStripAccumulatorSingle(H, W, ov=OVERLAP, th=CORE_H, ramp_px=RAMP_PX)

    with torch.inference_mode():
        for yi, y in enumerate(ys):
            row_tiles = [(xi, x) for xi, x in enumerate(xs)]
            for b0 in range(0, len(row_tiles), tile_batch):
                sel = row_tiles[b0:b0 + tile_batch]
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

                t = torch.from_numpy(batch).to(dev).permute(0, 3, 1, 2).float() / 255.0
                t_vf = t.clone()
                for j, (_, _, _, _, hh, ww) in enumerate(meta):
                    t_vf[j, :, :hh, :ww] = t[j, :, :hh, :ww].flip(1)

                with torch.autocast("cuda", dtype=torch.float16, enabled=(dev != "cpu")):
                    l1_all = model_eval(t)[:, 0].float()
                    lv_all = model_eval(t_vf)[:, 0].float()

                l1_np = l1_all.cpu().numpy()
                lv_np = lv_all.cpu().numpy()
                for j, (xi, _, y0, x0, hh, ww) in enumerate(meta):
                    l2 = 0.5 * (l1_np[j, :hh, :ww] + lv_np[j, :hh, :ww][::-1, :])
                    acc.add_tile(
                        y0, x0, l2,
                        top_ramp=(yi > 0), bot_ramp=(yi + 1 < len(ys)),
                        left_ramp=(xi > 0), right_ramp=(xi + 1 < len(xs)),
                    )
            acc.flush_up_to(y + CORE_H - OVERLAP if yi + 1 < len(ys) else H)

    prob2x = acc.finish()
    del img
    return prob2x


def _prepare_metric_dir() -> str:
    src_metric = Path(find("metric.py"))
    dst_dir = Path("/tmp/rogii_metric")
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_metric, dst_dir / "metric.py")
    src_rs = src_metric.parent / "metric_native.rs"
    if not src_rs.is_file():
        try:
            src_rs = Path(find("metric_native.rs"))
        except FileNotFoundError:
            src_rs = None
    rustc = shutil.which("rustc")
    if src_rs is not None and src_rs.is_file() and rustc:
        so_path = dst_dir / "libmetric_native.so"
        res = subprocess.run([rustc, "--crate-type", "cdylib", "-C", "opt-level=3", str(src_rs), "-o", str(so_path)], check=False)
        if res.returncode == 0 and so_path.is_file():
            print(f"Compiled native Rust metric -> {so_path}", flush=True)
    return str(dst_dir)


def main():
    import torch

    t0 = time.time()
    metric_dir = _prepare_metric_dir()
    b12_csv = find("train_curves_b12.csv")
    b12_img = find("train_images_b12")
    w_path = Path(find("resnet34d_b01_b10_ema.pt"))
    w_sha = sha256_file(w_path)
    assert w_sha.startswith(EXPECTED_SHA_PREFIX), f"Weight SHA mismatch: {w_sha}"

    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    seen80, fresh200, dev280, _ = split_b12_cohorts(sol_full, seed=SEED)
    dev280["Usage"] = "Public"

    ckpt = torch.load(w_path, map_location="cpu", weights_only=False)
    assert isinstance(ckpt, dict) and ckpt.get("is_ema", True) is True, "Non-EMA weights!"
    state = ckpt["model"]

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    eval_devs = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    base_net = build_resnet34d_unet(pretrained=False)
    base_net.load_state_dict(state)
    base_net.eval()
    nets = [copy.deepcopy(base_net).to(d).eval() for d in eval_devs]
    del base_net, ckpt, state
    gc.collect()
    print(f"Loaded EMA weights {w_path.name} (sha256={w_sha[:12]}) across {eval_devs}", flush=True)

    tmp_prob_dir = Path("/tmp/rogii_phase2b_prob")
    tmp_prob_dir.mkdir(parents=True, exist_ok=True)
    work_q: queue.Queue = queue.Queue()
    for r in dev280.itertuples(index=False):
        work_q.put((str(r.id), r.curves, getattr(r, "zone", "")))

    n_workers = min(4, max(2, (os.cpu_count() or 4) - 1))
    cpu_pool = mp.get_context("spawn").Pool(processes=n_workers, maxtasksperchild=8, initializer=_init_eval_worker, initargs=(metric_dir,))
    sem = threading.Semaphore(max(4, n_workers * 2))
    lock = threading.Lock()
    worker_results: list[dict] = []
    errors: list[BaseException] = []
    done_cnt = [0]

    def _gpu_driver(gi: int):
        while not errors:
            try:
                wid, gt_c, gt_z = work_q.get_nowait()
            except queue.Empty:
                break
            sem.acquire()
            img_p = os.path.join(b12_img, f"{wid}.tif")
            try:
                prob2x = _predict_well_blend2x(img_p, nets[gi], eval_devs[gi], TILE_BATCH)
                prob_p = str(tmp_prob_dir / f"{wid}.npy")
                np.save(prob_p, prob2x)
                del prob2x
            except BaseException as exc:
                sem.release()
                with lock:
                    errors.append(exc)
                break

            def _on_done(res):
                with lock:
                    worker_results.append(res)
                    done_cnt[0] += 1
                    c_done = done_cnt[0]
                sem.release()
                if c_done == 1 or c_done % 25 == 0 or c_done == len(dev280):
                    print(f"  Phase 2b eval {c_done}/{len(dev280)} wells ({(time.time() - t0)/60:.1f} min)", flush=True)

            def _on_err(exc):
                with lock:
                    errors.append(exc)
                sem.release()

            cpu_pool.apply_async(_eval_phase2b_worker, ((wid, img_p, gt_c, gt_z, prob_p),), callback=_on_done, error_callback=_on_err)

    threads = [threading.Thread(target=_gpu_driver, args=(gi,), daemon=True) for gi in range(len(eval_devs))]
    for th in threads: th.start()
    for th in threads: th.join()
    cpu_pool.close()
    cpu_pool.join()
    if errors:
        raise errors[0]

    by_wid = {r["wid"]: r for r in worker_results}
    ordered_wids = [str(w) for w in dev280["id"] if str(w) in by_wid]
    half_a, half_b = compute_nested_split_ids(ordered_wids, seen80["id"].astype(str).tolist(), fresh200["id"].astype(str).tolist())
    rng = np.random.default_rng(SEED)

    def _boot(vals):
        arr = np.array(vals, dtype=np.float64)
        bm = arr[rng.integers(0, len(arr), size=(10_000, len(arr)))].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return float(arr.mean()), float(bm.std(ddof=1)), float(lo), float(hi)

    def _paired(ref_map, cand_map):
        pkeys = [k for k in ordered_wids if ref_map.get(k) is not None and cand_map.get(k) is not None]
        diffs = np.array([cand_map[k] - ref_map[k] for k in pkeys], dtype=np.float64)
        bd = diffs[rng.integers(0, len(pkeys), size=(10_000, len(pkeys)))].mean(axis=1)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        return len(pkeys), float(np.mean([ref_map[k] for k in pkeys])), float(np.mean([cand_map[k] for k in pkeys])), float(diffs.mean()), float(bd.std(ddof=1)), float(lo), float(hi), float((bd > 0).mean())

    lines = [
        f"=== PHASE 2B DEV280 ABLATION (n={len(ordered_wids)}, weights=resnet34d_b01_b10_ema.pt, sha256={w_sha[:12]}, {(time.time()-t0)/60:.1f} min) ===",
    ]

    stage_defs = [
        ("B0", "B0_v7_ref (0.65,0.42)@0.74", B0_CFGS, B0_CONFS),
        ("B1", "B1_v7_upper (expanded hi/lo grid)", B1_CFGS, CAND_CONFS),
        ("B2", "B2_ridge2d_v7 (2D ridge + v7)", B2_CFGS, CAND_CONFS),
        ("B3", "B3_v8_linker (tangent + prob-bridge + wrap jump)", B3_CFGS, CAND_CONFS),
        ("B4", "B4_ridge2d_v8 (2D ridge + v8 linker)", B4_CFGS, CAND_CONFS),
    ]

    nested_maps: dict[str, dict] = {}
    best_keys: dict[str, tuple] = {}
    for st_name, title, cfgs, confs in stage_defs:
        lines.append(f"\n=== {title} (`[b12-dev280]`, `train_curves_b12.csv` / `curve_pq`) ===")
        lines.append("cfg         | conf | tag             | curve_pq | pairs | missed | spurious")
        lines.append("-" * 76)
        grid_pw = {}
        for cfg in cfgs:
            for cf in confs:
                gkey = (st_name, cfg, cf)
                det = [by_wid[w]["scores"][gkey] for w in ordered_wids]
                grid_pw[gkey] = {w: (by_wid[w]["scores"][gkey][0] if by_wid[w]["scores"][gkey] is not None else None) for w in ordered_wids}
                arr = np.array([d for d in det if d is not None], dtype=np.float64)
                tag = "[b12-oof-apriori]" if st_name == "B0" else "[b12-in-sample]"
                lines.append(f"({cfg[0]:.2f},{cfg[1]:.2f}) | {cf:.2f} | {tag:15s} |   {arr[:,0].mean():.4f} | {arr[:,1].mean():5.2f} | {arr[:,2].mean():6.2f} | {arr[:,3].mean():8.2f}")

        all_k = list(grid_pw.keys())
        best_b = max(all_k, key=lambda k: np.mean([grid_pw[k][w] for w in half_a if grid_pw[k][w] is not None]))
        best_a = max(all_k, key=lambda k: np.mean([grid_pw[k][w] for w in half_b if grid_pw[k][w] is not None]))
        best_f = max(all_k, key=lambda k: np.mean([grid_pw[k][w] for w in ordered_wids if grid_pw[k][w] is not None]))
        best_keys[st_name] = best_f
        nmap = {w: (grid_pw[best_a][w] if w in half_a else grid_pw[best_b][w]) for w in ordered_wids}
        nested_maps[st_name] = nmap
        ndet = np.array([by_wid[w]["scores"][best_a if w in half_a else best_b] for w in ordered_wids if nmap[w] is not None], dtype=np.float64)
        nm, nse, nlo, nhi = _boot([v for v in nmap.values() if v is not None])
        lines.append(
            f"STRICT [nested] (`140 -> 140`) [{st_name}]: curve_pq={nm:.4f} (SE={nse:.4f}, CI=[{nlo:.4f}, {nhi:.4f}], "
            f"pairs={ndet[:,1].mean():.2f}, missed={ndet[:,2].mean():.2f}, spurious={ndet[:,3].mean():.2f}, "
            f"for_A={best_a[1:]}, for_B={best_b[1:]}, full={best_f[1:]})"
        )
        hi_vals = sorted({c[0] for c in cfgs})
        lo_vals = sorted({c[1] for c in cfgs})
        cf_vals = sorted(confs)
        edges = []
        if len(hi_vals) > 1 and best_f[1][0] in (hi_vals[0], hi_vals[-1]): edges.append(f"hi={best_f[1][0]:.2f}")
        if len(lo_vals) > 1 and best_f[1][1] in (lo_vals[0], lo_vals[-1]): edges.append(f"lo={best_f[1][1]:.2f}")
        if len(cf_vals) > 1 and best_f[2] in (cf_vals[0], cf_vals[-1]): edges.append(f"min_conf={best_f[2]:.2f}")
        if len(all_k) > 1:
            lines.append(f"  {'EDGE_WARNING: ' + ', '.join(edges) if edges else 'GRID_INTERIOR_OK: strictly inside grid'}")

    lines.append("\n=== 10,000x PAIRED WELL-LEVEL BOOTSTRAP (`[b12-dev280-nested]`, `seed=2026`) ===")
    b3_fixed_065 = {
        w: (by_wid[w]["scores"][("B3", (0.65, 0.42), 0.74)][0] if by_wid[w]["scores"][("B3", (0.65, 0.42), 0.74)] is not None else None)
        for w in ordered_wids
    }
    for lbl, r_map, c_map in (
        ("B1_upper vs B0_ref", nested_maps["B0"], nested_maps["B1"]),
        ("B2_ridge vs B1_upper", nested_maps["B1"], nested_maps["B2"]),
        ("B3_v8_at_065 vs B0_ref", nested_maps["B0"], b3_fixed_065),
        ("B3_v8_nested vs B1_upper", nested_maps["B1"], nested_maps["B3"]),
        ("B3_v8_nested vs B0_ref", nested_maps["B0"], nested_maps["B3"]),
        ("B4_ridge_v8 vs B1_upper", nested_maps["B1"], nested_maps["B4"]),
        ("B4_ridge_v8 vs B3_v8", nested_maps["B3"], nested_maps["B4"]),
    ):
        n_p, rm, cm, d, se, lo, hi, pval = _paired(r_map, c_map)
        lines.append(f"  {lbl:26s} (n={n_p}): {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")

    lines.append("\n=== WINDOW-LEVEL (`1,600 px`) SPURIOUS BREAKDOWN AT EACH STAGE'S WINNER ===")
    row_by_wid = {str(r.id): (r.curves, getattr(r, "zone", "")) for r in dev280.itertuples(index=False)}
    stage_names = ("B0", "B1", "B2", "B3", "B4")
    spur_items = [
        (
            w,
            os.path.join(b12_img, f"{w}.tif"),
            row_by_wid[w][0],
            row_by_wid[w][1],
            {st_name: by_wid[w]["curves_z"][best_keys[st_name]] for st_name in stage_names},
        )
        for w in ordered_wids
    ]
    with mp.get_context("spawn").Pool(processes=min(4, os.cpu_count() or 4), maxtasksperchild=8) as sp_pool:
        sp_map = dict(sp_pool.map(_eval_spur_multi_worker, spur_items))
    for st_name in stage_names:
        win_k = best_keys[st_name]
        tot = {k: sum(sp_map[w][st_name][k] for w in ordered_wids) for k in ("n_windows", "n_gt_win", "n_pred_win", "n_matched_win", "frag_of_matched_gt", "frag_of_unmatched_gt", "grid_line", "unannotated_ink", "bg_noise")}
        tot_sp = tot["frag_of_matched_gt"] + tot["frag_of_unmatched_gt"] + tot["grid_line"] + tot["unannotated_ink"] + tot["bg_noise"]
        n_sp = max(1, tot_sp)
        lines.append(f"  [{st_name} {win_k[1:]}] windows={tot['n_windows']} | gt={tot['n_gt_win']} | pred={tot['n_pred_win']} | matched={tot['n_matched_win']} | spurious={tot_sp}")
        lines.append(
            f"    frag_matched={tot['frag_of_matched_gt']} ({100*tot['frag_of_matched_gt']/n_sp:.1f}%), "
            f"frag_unmatched={tot['frag_of_unmatched_gt']} ({100*tot['frag_of_unmatched_gt']/n_sp:.1f}%), "
            f"unannot={tot['unannotated_ink']} ({100*tot['unannotated_ink']/n_sp:.1f}%), "
            f"grid={tot['grid_line']} ({100*tot['grid_line']/n_sp:.1f}%), "
            f"bg={tot['bg_noise']} ({100*tot['bg_noise']/n_sp:.1f}%)"
        )

    out_path = Path("/kaggle/working/phase2b_b12_ablation_report.txt")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln, flush=True)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
