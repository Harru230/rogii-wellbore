"""Self-contained Kaggle GPU (`2x T4`) Phase 3d: `v2 convnext_tiny` + `1x v1 + 1x v2` Ensemble on `b12-dev280`.

Strictly evaluates on `b12-dev280` (`holdout135` 100% locked/untouched; `b11` untouched):
  - Loads `resnet34d_b01_b10_ema.pt` (`sha256=87af2f3f...`, 4-ch `v1`)
  - Loads `convnext_tiny_v2_b01_b10_ema.pt` (`sha256=c4987bd4...`, 10-ch `v2`)
  - Evaluates 9 stages with vectorized Reeb v9 / `C4b` + `v2` heads (`valley_sep`, `in_zone_prob`, `S5` slot packing)
  - Logs `v2` multi-task head diagnostics & `10,000x` paired bootstrap deltas (`[b12-dev280-nested]`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import copy
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue
import shutil
import subprocess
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

V1_BACKBONE = "resnet34d"
V2_BACKBONE = "convnext_tiny.fb_in1k"
V2_OUT_CHANNELS = 10
EXPECTED_V1_SHA_PREFIX = "87af2f3f"
EXPECTED_V2_SHA_PREFIX = "c4987bd4"

CROP_H, CROP_W = 768, 1792
OVERLAP = 64
CORE_H, CORE_W = CROP_H - 2 * OVERLAP, CROP_W - 2 * OVERLAP  # 640, 1664
RAMP_PX = 2 * OVERLAP  # 128
TILE_BATCH = 4
SEEN80_LIMIT = 80
FRESH200_LIMIT = 200
SEED = 2026
TMP_PROB_DIR = "/kaggle/working/_p3d_prob"

WINDOW = 1600
MAX_CURVES = 300
MAX_POINTS = 4_800_000
MAX_CURVE_LENGTH = 1_500_000.0
INF = 1e6

SEL_HI = 0.65
SEL_LO = 0.42
REF_CONF = 0.74
CAND_CONFS = [0.68, 0.74, 0.78, 0.82]

MAP_NAMES = ["v1_ref", "v2_c15", "v2_c10", "ens_c15", "ens_mix", "valley_u8", "in_zone_u8"]

STAGE_ORDER = [
    "D0_v1_c4b_ref",
    "D1_v2_c15_c4b",
    "D2_v2_c10_c4b",
    "D3_ens_c15_c4b",
    "D4_ens_mix_c4b",
    "D5_ens_c15_vsep",
    "D6_ens_c15_vsep_iz",
    "D7_ens_mix_vsep_iz",
    "D8_ens_mix_full_slot",
]


def find(name: str, root: str = "/kaggle/input") -> str:
    for dp, dns, fns in os.walk(root):
        if name in dns or name in fns:
            return os.path.join(dp, name)
    raise FileNotFoundError(f"{name} not found under {root}")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def split_b12_cohorts(sol_full: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic 3-way partition: seen80 + fresh200 = dev280; holdout135 untouched."""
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


def sort_rows_lpt(rows: list[tuple[str, str, str, str]]) -> list[tuple[str, str, str, str]]:
    sized: list[tuple[int, tuple[str, str, str, str]]] = []
    for row in rows:
        with Image.open(row[1]) as im:
            w, h = im.size
        sized.append((int(h) * int(w), row))
    sized.sort(key=lambda t: (-t[0], t[1][0]))
    return [row for _, row in sized]


def build_resnet34d_unet(pretrained: bool = False):
    """v1 `resnet34d` UNet builder matching `resnet34d_b01_b10_ema.pt` with fp16 encoder clamp."""
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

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
        def __init__(self, backbone=V1_BACKBONE, is_pretrained=False):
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
            feats = [f.clamp(-1e4, 1e4) if f.dtype == torch.float16 else f for f in self.encoder((rgb - mean) / std)]
            h = feats[-1]
            for idx, blk in enumerate(self.dec):
                sk = feats[len(feats) - 2 - idx]
                h = blk(torch.cat([F.interpolate(h, size=sk.shape[-2:], mode="bilinear", align_corners=False), sk], dim=1))
            if h.shape[-2:] != s2.shape[-2:]:
                h = F.interpolate(h, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            h = self.fuse_s2(torch.cat([h, s2], dim=1))
            h = self.fuse_s1(torch.cat([F.interpolate(h, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
            return self.head(h)

    return FullResTimmUNet(V1_BACKBONE, is_pretrained=pretrained)


def build_convnext_v2_unet(pretrained: bool = False):
    """FullRes `convnext_tiny.fb_in1k` UNet with 10-ch multi-task head matching `convnext_tiny_v2_b01_b10_ema.pt`."""
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.skip = nn.Identity() if (in_ch == out_ch and stride == 1) else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)

        def forward(self, x):
            h = F.silu(self.bn1(self.conv1(x)), inplace=True)
            return F.silu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)

    class FullResConvNeXtV2UNet(nn.Module):
        def __init__(self, backbone: str = V2_BACKBONE, is_pretrained: bool = False):
            super().__init__()
            self.encoder = timm.create_model(backbone, pretrained=is_pretrained, features_only=True, in_chans=3)
            enc_ch = self.encoder.feature_info.channels()  # [96, 192, 384, 768]
            self.stem_s1 = ResBlock(4, 32, stride=1)
            self.stem_s2 = ResBlock(32, 64, stride=2)
            dec_ch = (256, 160, 96)
            blocks, cur = [], enc_ch[-1]
            for k in range(len(enc_ch) - 2, -1, -1):
                out_c = dec_ch[min(len(dec_ch) - 1, len(enc_ch) - 2 - k)]
                blocks.append(ResBlock(cur + enc_ch[k], out_c))
                cur = out_c
            self.dec = nn.ModuleList(blocks)
            self.fuse_s2 = ResBlock(cur + 64, 64)
            self.fuse_s1 = ResBlock(64 + 32, 48)
            self.head = nn.Conv2d(48, V2_OUT_CHANNELS, kernel_size=1)

        def forward(self, x4):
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
            return self.head(h)

    return FullResConvNeXtV2UNet(V2_BACKBONE, is_pretrained=pretrained)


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


class MultiMapStripAccumulator:
    """Simultaneous bounded-RAM float32 strip accumulator across `M` uint8 logit-blended maps."""

    def __init__(self, H: int, W: int, n_maps: int, ov: int = OVERLAP, th: int = CORE_H, ramp_px: int = RAMP_PX):
        self.H, self.W, self.n_maps = int(H), int(W), int(n_maps)
        self.band_h = min(self.H, int(th) + 4 * int(ov))
        self.ramp_px = int(ramp_px)
        self.strip_y0 = 0
        self.acc = np.zeros((self.n_maps, self.band_h, self.W), dtype=np.float32)
        self.w_acc = np.zeros((self.band_h, self.W), dtype=np.float32)
        self.probs = np.zeros((self.n_maps, self.H, self.W), dtype=np.uint8)

    def add_tile(self, y0: int, x0: int, logits_mhw: np.ndarray, top_ramp: bool, bot_ramp: bool, left_ramp: bool, right_ramp: bool) -> None:
        _, hh, ww = logits_mhw.shape
        ry0 = y0 - self.strip_y0
        ry1 = ry0 + hh
        if ry0 < 0 or ry1 > self.band_h:
            raise ValueError(f"Tile [{y0}:{y0 + hh}] exceeds strip [{self.strip_y0}:{self.strip_y0 + self.band_h}]")
        w = make_tile_blend_weights(hh, ww, top_ramp, bot_ramp, left_ramp, right_ramp, ramp_px=self.ramp_px).astype(np.float32)
        self.acc[:, ry0:ry1, x0:x0 + ww] += w[None, :, :] * logits_mhw.astype(np.float32, copy=False)
        self.w_acc[ry0:ry1, x0:x0 + ww] += w

    def flush_up_to(self, y_ready: int, row_chunk: int = 128) -> None:
        y_ready = min(self.H, max(self.strip_y0, int(y_ready)))
        n_rows = y_ready - self.strip_y0
        if n_rows <= 0:
            return
        for r0 in range(0, n_rows, row_chunk):
            r1 = min(n_rows, r0 + row_chunk)
            w_sub = np.maximum(self.w_acc[r0:r1], 1e-6)
            l_sub = np.clip(self.acc[:, r0:r1] / w_sub[None, :, :], -20.0, 20.0)
            p_sub = 1.0 / (1.0 + np.exp(-l_sub))
            self.probs[:, self.strip_y0 + r0:self.strip_y0 + r1] = np.clip(np.rint(p_sub * 255.0), 0.0, 255.0).astype(np.uint8)
        tail = self.band_h - n_rows
        if tail > 0:
            self.acc[:, :tail] = self.acc[:, n_rows:]
            self.w_acc[:tail] = self.w_acc[n_rows:]
        self.acc[:, tail:] = 0.0
        self.w_acc[tail:] = 0.0
        self.strip_y0 = y_ready

    def finish(self) -> np.ndarray:
        self.flush_up_to(self.H)
        self.acc = np.zeros(0, dtype=np.float32)
        self.w_acc = np.zeros(0, dtype=np.float32)
        return self.probs


def fuse_vflip_tile_logits(
    o1_hw: np.ndarray,
    o1_vf_hw: np.ndarray,
    o2_chw: np.ndarray,
    o2_vf_chw: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Fuse active `[:hh, :ww]` logits from `v1` and 10-ch `v2` under exact V-flip equivariant TTA."""
    l1 = 0.5 * (o1_hw + o1_vf_hw[::-1, :])
    l2_c10 = 0.5 * (o2_chw[0] + o2_vf_chw[0, ::-1, :])
    l2_c15 = 0.5 * (o2_chw[1] + o2_vf_chw[1, ::-1, :])
    l2_val = 0.5 * (o2_chw[2] + o2_vf_chw[2, ::-1, :])
    l2_m2 = 0.5 * (o2_chw[3] + o2_vf_chw[3, ::-1, :])
    l2_iz = 0.5 * (o2_chw[4] + o2_vf_chw[4, ::-1, :])
    l_ens15 = 0.50 * l1 + 0.50 * l2_c15
    l_ens_mix = 0.45 * l1 + 0.30 * l2_c15 + 0.25 * l2_c10

    # V-flip equivariance: y flips => downward tangent swaps left/right and negates ux!
    ulx = 0.5 * (o2_chw[6] - o2_vf_chw[8, ::-1, :])
    uly = 0.5 * (o2_chw[7] + o2_vf_chw[9, ::-1, :])
    urx = 0.5 * (o2_chw[8] - o2_vf_chw[6, ::-1, :])
    ury = 0.5 * (o2_chw[9] + o2_vf_chw[7, ::-1, :])

    stacked = np.stack([l1, l2_c15, l2_c10, l_ens15, l_ens_mix, l2_val, l2_iz], axis=0)
    aux = {
        "l2_c10": l2_c10,
        "l2_c15": l2_c15,
        "l2_val": l2_val,
        "l2_m2": l2_m2,
        "l2_iz": l2_iz,
        "ulx": ulx,
        "uly": uly,
        "urx": urx,
        "ury": ury,
    }
    return stacked, aux


# --- Embedded Fast Vectorized `Reeb v9 / C4b` Extractor (`src/reeb_v9_fast.py`) ---

def carve_valley_prob_u8(
    prob_u8: np.ndarray,
    valley_u8: np.ndarray | None,
    alpha: float = 0.65,
    chunk_rows: int = 4096,
) -> np.ndarray:
    """Attenuate center probability along `v2` `valley_sep` saddles in bounded row chunks."""
    if valley_u8 is None or alpha <= 0.0:
        return prob_u8
    H = prob_u8.shape[0]
    out = np.empty_like(prob_u8)
    k = float(alpha) / 255.0
    for y0 in range(0, H, chunk_rows):
        y1 = min(H, y0 + chunk_rows)
        eff = prob_u8[y0:y1].astype(np.float32) * (1.0 - k * valley_u8[y0:y1].astype(np.float32))
        out[y0:y1] = np.clip(np.rint(eff), 0.0, 255.0).astype(np.uint8)
    return out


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


def cap_part_length(
    poly: list,
    max_len: float = MAX_CURVE_LENGTH,
    prefer_interior_after: float = 1_200_000.0,
) -> list:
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
        in_win_interior = 600.0 <= (float(pt[1]) % float(WINDOW)) <= 1000.0
        must_split = (cur_len + seg > max_len) or (
            prefer_interior_after > 0.0 and cur_len >= prefer_interior_after and in_win_interior
        )
        if len(cur) >= 2 and must_split:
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
    simp = cv2.approxPolyDP(
        pts.astype(np.float32).reshape(-1, 1, 2),
        epsilon=float(dp_tol),
        closed=False,
    ).reshape(-1, 2).astype(np.float64)
    return simp if len(simp) >= 2 else pts[[0, -1]]


def _split_parts_np(curve: list) -> list[np.ndarray]:
    parts, cur = [], []
    for pt in list(curve) + [None]:
        if pt is None:
            if len(cur) >= 2:
                parts.append(np.asarray(cur, dtype=np.float64))
            cur = []
        else:
            cur.append(pt)
    return parts


def slice_curves_by_window(curves: list, window_h: float = float(WINDOW), eps_y: float = 0.6) -> dict[int, list[list[np.ndarray]]]:
    win_pieces: dict[int, list[list[np.ndarray]]] = {}
    for c in curves:
        parts = _split_parts_np(c)
        if not parts:
            continue
        c_by_win: dict[int, list[list[list[float]]]] = {}
        for arr in parts:
            for i in range(len(arr) - 1):
                x0, y0 = float(arr[i, 0]), float(arr[i, 1])
                x1, y1 = float(arr[i + 1, 0]), float(arr[i + 1, 1])
                if abs(y1 - y0) <= 1e-6:
                    if abs(x1 - x0) <= 1e-7:
                        continue
                    ym = 0.5 * (y0 + y1)
                    k = int(math.floor(ym / window_h))
                    targets = [(k, max(k * window_h + eps_y, min((k + 1) * window_h - eps_y, ym)))]
                    if k > 0 and abs(ym - k * window_h) <= 1e-4:
                        targets.append((k - 1, k * window_h - eps_y))
                    for tk, yc in targets:
                        q0, q1 = [x0, float(yc)], [x1, float(yc)]
                        lst = c_by_win.setdefault(tk, [])
                        if lst and math.hypot(lst[-1][-1][0] - q0[0], lst[-1][-1][1] - q0[1]) < 1e-5:
                            lst[-1].append(q1)
                        else:
                            lst.append([q0, q1])
                    continue
                ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)
                k0 = int(math.floor(ymin / window_h))
                k1 = int(math.floor(ymax / window_h))
                dy = y1 - y0
                for k in range(k0, k1 + 1):
                    ya, yb = k * window_h + eps_y, (k + 1) * window_h - eps_y
                    if ya >= yb:
                        continue
                    ta, tb = (ya - y0) / dy, (yb - y0) / dy
                    t0, t1 = max(0.0, min(ta, tb)), min(1.0, max(ta, tb))
                    if t0 >= t1 - 1e-12:
                        continue
                    qx0, qy0 = x0 + t0 * (x1 - x0), min(yb, max(ya, y0 + t0 * dy))
                    qx1, qy1 = x0 + t1 * (x1 - x0), min(yb, max(ya, y0 + t1 * dy))
                    if math.hypot(qx1 - qx0, qy1 - qy0) <= 1e-6:
                        continue
                    q0, q1 = [qx0, qy0], [qx1, qy1]
                    lst = c_by_win.setdefault(k, [])
                    if lst and math.hypot(lst[-1][-1][0] - q0[0], lst[-1][-1][1] - q0[1]) < 1e-5:
                        lst[-1].append(q1)
                    else:
                        lst.append([q0, q1])
        for k, seg_lists in c_by_win.items():
            np_parts = [np.asarray(s, dtype=np.float64) for s in seg_lists if len(s) >= 2]
            if np_parts:
                win_pieces.setdefault(k, []).append(np_parts)
    return win_pieces


def pack_window_pieces_to_slots(
    win_pieces: dict[int, list[list[np.ndarray]]],
    perm_seed: int | None = None,
    round_decimals: int | None = 0,
    max_curves: int = MAX_CURVES,
) -> tuple[list, int]:
    if not win_pieces:
        return [], 0
    rng = np.random.default_rng(perm_seed) if perm_seed is not None else None
    max_slots = min(max_curves, max(len(v) for v in win_pieces.values()))
    slots: list[list] = [[] for _ in range(max_slots)]
    for k in sorted(win_pieces.keys()):
        pcs = list(win_pieces[k])
        order = rng.permutation(len(pcs)).tolist() if rng is not None else list(range(len(pcs)))
        for slot_idx, piece_idx in enumerate(order[:max_slots]):
            for arr in pcs[piece_idx]:
                if len(arr) < 2:
                    continue
                if round_decimals is None:
                    pts_l = arr.tolist()
                elif round_decimals == 0:
                    pts_l = np.rint(arr).astype(int).tolist()
                else:
                    pts_l = np.round(arr, round_decimals).tolist()
                if slots[slot_idx]:
                    slots[slot_idx].append(None)
                slots[slot_idx].extend(pts_l)
    out, total_pts = [], 0
    for s in slots:
        if not s:
            continue
        c = cap_part_length(s)
        n_pts = sum(1 for pt in c if pt is not None)
        if n_pts >= 2 and total_pts + n_pts <= MAX_POINTS:
            out.append(c)
            total_pts += n_pts
    return out, len(out)


def slice_and_pack_window_slots(
    curves: list,
    window_h: float = float(WINDOW),
    eps_y: float = 0.6,
    round_decimals: int | None = 0,
) -> tuple[list, int]:
    return pack_window_pieces_to_slots(slice_curves_by_window(curves, window_h=window_h, eps_y=eps_y), round_decimals=round_decimals)


def _slice_parts_y(parts: list[np.ndarray], y_lo: float, y_hi: float) -> list[np.ndarray]:
    if y_hi <= y_lo + 1e-6 or not parts:
        return []
    out: list[list[list[float]]] = []
    for arr in parts:
        for i in range(len(arr) - 1):
            x0, y0 = float(arr[i, 0]), float(arr[i, 1])
            x1, y1 = float(arr[i + 1, 0]), float(arr[i + 1, 1])
            if abs(y1 - y0) <= 1e-6:
                if y_lo - 1e-6 <= 0.5 * (y0 + y1) <= y_hi + 1e-6 and math.hypot(x1 - x0, y1 - y0) > 1e-6:
                    yc0 = min(y_hi, max(y_lo, y0))
                    yc1 = min(y_hi, max(y_lo, y1))
                    q0, q1 = [x0, yc0], [x1, yc1]
                    if out and math.hypot(out[-1][-1][0] - q0[0], out[-1][-1][1] - q0[1]) < 1e-4:
                        out[-1].append(q1)
                    else:
                        out.append([q0, q1])
                continue
            dy = y1 - y0
            ta, tb = (y_lo - y0) / dy, (y_hi - y0) / dy
            t0, t1 = max(0.0, min(ta, tb)), min(1.0, max(ta, tb))
            if t0 >= t1 - 1e-12:
                continue
            qx0, qy0 = x0 + t0 * (x1 - x0), min(y_hi, max(y_lo, y0 + t0 * dy))
            qx1, qy1 = x0 + t1 * (x1 - x0), min(y_hi, max(y_lo, y0 + t1 * dy))
            if math.hypot(qx1 - qx0, qy1 - qy0) <= 1e-6:
                continue
            q0, q1 = [qx0, qy0], [qx1, qy1]
            if out and math.hypot(out[-1][-1][0] - q0[0], out[-1][-1][1] - q0[1]) < 1e-4:
                out[-1].append(q1)
            else:
                out.append([q0, q1])
    np_out = [np.asarray(p, dtype=np.float64) for p in out if len(p) >= 2]
    for k in range(len(np_out)):
        p = np_out[k]
        if p[0, 1] > p[-1, 1] or (p[0, 1] == p[-1, 1] and p[0, 0] > p[-1, 0]):
            np_out[k] = p[::-1]
    np_out.sort(key=lambda a: (float(a[0, 1]), float(a[0, 0])))
    return np_out


def _arc_in_y_band(parts: list[np.ndarray], y_lo: float, y_hi: float) -> float:
    return sum(_arc_length(p) for p in _slice_parts_y(parts, y_lo, y_hi))


def _join_parts_list(
    parts_a: list[np.ndarray],
    parts_b: list[np.ndarray],
    dy_join: float = 25.0,
    dx_join: float = 60.0,
) -> list[np.ndarray]:
    if not parts_a:
        return [p.copy() for p in parts_b]
    if not parts_b:
        return [p.copy() for p in parts_a]
    res = [p.copy() for p in parts_a]
    p_end = res[-1][-1]
    p_beg = parts_b[0][0]
    dy = float(p_beg[1] - p_end[1])
    dx = abs(float(p_beg[0] - p_end[0]))
    if -2.0 <= dy <= dy_join and dx <= dx_join:
        res[-1] = np.vstack([res[-1], parts_b[0]])
        res.extend([p.copy() for p in parts_b[1:]])
    else:
        res.extend([p.copy() for p in parts_b])
    return res


def format_curves_at_conf(scored_list: list[tuple[float, float, list]], min_conf: float, linear_rank: bool = True) -> list:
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


def split_bimodal_runs_fast(
    run_y: np.ndarray,
    run_x0: np.ndarray,
    run_x1: np.ndarray,
    row_ptr: np.ndarray,
    y_min: int,
    H_sub: int,
    prob_u8: np.ndarray,
    min_prom: float = 0.08,
    min_peak_p: float = 0.48,
    max_valley_p: float = 0.86,
):
    n_runs = len(run_y)
    widths = run_x1 - run_x0 + 1
    cand_idx = np.flatnonzero((widths >= 7) & (widths <= 26))
    if len(cand_idx) == 0:
        return run_y, run_x0, run_x1, row_ptr, None, None

    splits: list[tuple[int, int, int, int]] = []
    for idx in cand_idx.tolist():
        ry = int(run_y[idx])
        x0 = int(run_x0[idx])
        x1 = int(run_x1[idx])
        w = x1 - x0 + 1
        p = prob_u8[ry, x0:x1 + 1].astype(np.float64) / 255.0
        ps = p.copy()
        ps[1:-1] = 0.25 * p[:-2] + 0.50 * p[1:-1] + 0.25 * p[2:]
        peaks = [
            m for m in range(1, w - 1)
            if ps[m] >= ps[m - 1] and ps[m] >= ps[m + 1] and (ps[m] > ps[m - 1] or ps[m] > ps[m + 1])
        ]
        if len(peaks) < 2:
            continue
        best_prom = -1.0
        best_v = -1
        for i_l in range(len(peaks)):
            m_l = peaks[i_l]
            for i_r in range(i_l + 1, len(peaks)):
                m_r = peaks[i_r]
                if m_r - m_l < 3 or min(ps[m_l], ps[m_r]) < min_peak_p:
                    continue
                seg = ps[m_l + 1:m_r]
                v_off = int(np.argmin(seg))
                v_p = float(seg[v_off])
                if v_p > max_valley_p:
                    continue
                prom = min(float(ps[m_l]), float(ps[m_r])) - v_p
                if prom >= min_prom and prom > best_prom:
                    best_prom = prom
                    best_v = m_l + 1 + v_off
        if best_v > 0 and x0 + best_v - 1 >= x0 and x0 + best_v + 1 <= x1:
            splits.append((idx, x0, x1, x0 + best_v))

    if not splits:
        return run_y, run_x0, run_x1, row_ptr, None, None

    rep = np.ones(n_runs, dtype=np.int32)
    split_indices = np.array([s[0] for s in splits], dtype=np.int32)
    rep[split_indices] = 2
    dst = np.concatenate([[0], np.cumsum(rep[:-1])]).astype(np.int32)

    ny = np.repeat(run_y, rep)
    nx0 = np.repeat(run_x0, rep)
    nx1 = np.repeat(run_x1, rep)
    nside = np.zeros(len(ny), dtype=np.int8)
    nvx = np.full(len(ny), -1.0, dtype=np.float64)

    for idx, x0, x1, x_v in splits:
        p0 = int(dst[idx])
        nx0[p0], nx1[p0], nside[p0], nvx[p0] = x0, x_v - 1, -1, float(x_v)
        nx0[p0 + 1], nx1[p0 + 1], nside[p0 + 1], nvx[p0 + 1] = x_v + 1, x1, 1, float(x_v)

    counts = np.bincount(ny - y_min, minlength=H_sub)
    new_row_ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    return ny, nx0, nx1, new_row_ptr, nside, nvx


def _compute_all_run_centroids(
    run_y: np.ndarray,
    run_x0: np.ndarray,
    run_x1: np.ndarray,
    prob_u8: np.ndarray | None,
    use_prob_centroid: bool = True,
    chunk_rows: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    n_runs = len(run_y)
    if n_runs == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32)
    if (not use_prob_centroid) or prob_u8 is None:
        return 0.5 * (run_x0.astype(np.float64) + run_x1.astype(np.float64)), (run_x0 + run_x1) >> 1

    W_img = prob_u8.shape[1]
    xs_f = np.arange(W_img, dtype=np.float64)[None, :]
    run_xc = run_x0.astype(np.float64)
    multi = run_x1 > run_x0
    if multi.any():
        y_start = int(run_y[0])
        y_end = int(run_y[-1]) + 1
        for y0 in range(y_start, y_end, chunk_rows):
            y1 = min(y_end, y0 + chunk_rows)
            lo = int(np.searchsorted(run_y, y0, "left"))
            hi = int(np.searchsorted(run_y, y1, "left"))
            if hi <= lo:
                continue
            sub_m = multi[lo:hi]
            if not sub_m.any():
                continue
            sub_rows = prob_u8[y0:y1].astype(np.float64)
            wp = np.maximum(sub_rows - 64.0, 1.0)
            cs_w = np.empty((y1 - y0, W_img + 1), dtype=np.float64)
            cs_w[:, 0] = 0.0
            np.cumsum(wp, axis=1, out=cs_w[:, 1:])

            xwp = wp * xs_f
            cs_xw = np.empty((y1 - y0, W_img + 1), dtype=np.float64)
            cs_xw[:, 0] = 0.0
            np.cumsum(xwp, axis=1, out=cs_xw[:, 1:])

            idxs = np.flatnonzero(sub_m) + lo
            rr = run_y[idxs] - y0
            x0s = run_x0[idxs]
            x1s = run_x1[idxs]
            w_tot = cs_w[rr, x1s + 1] - cs_w[rr, x0s]
            xw_tot = cs_xw[rr, x1s + 1] - cs_xw[rr, x0s]
            run_xc[idxs] = xw_tot / np.maximum(w_tot, 1e-12)

    sample_x = np.clip(np.rint(run_xc).astype(np.int32), run_x0, run_x1)
    return run_xc, sample_x


def _build_overlap_dag_guarded(
    run_x0: np.ndarray,
    run_x1: np.ndarray,
    row_ptr: np.ndarray,
    H_sub: int,
    split_side: np.ndarray | None = None,
    valley_x: np.ndarray | None = None,
    valley_guard_dx: float = 3.0,
):
    n_runs = len(run_x0)
    out_edges: list[list[int]] = [[] for _ in range(n_runs)]
    in_edges: list[list[int]] = [[] for _ in range(n_runs)]
    e_u, e_v = [], []
    use_guard = split_side is not None and valley_x is not None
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
                skip = False
                if use_guard:
                    si = int(split_side[i])
                    sj = int(split_side[j])
                    if si != 0 and sj != 0 and si != sj and abs(float(valley_x[i]) - float(valley_x[j])) <= valley_guard_dx:
                        skip = True
                if not skip:
                    out_edges[i].append(j)
                    in_edges[j].append(i)
                    e_u.append(i)
                    e_v.append(j)
            if xa1 < xb1:
                i += 1
            elif xb1 < xa1:
                j += 1
            else:
                i += 1
                j += 1
    in_deg = np.array([len(lst) for lst in in_edges], dtype=np.int32)
    out_deg = np.array([len(lst) for lst in out_edges], dtype=np.int32)
    return in_edges, out_edges, in_deg, out_deg, np.array(e_u, dtype=np.int32), np.array(e_v, dtype=np.int32)


def _build_zones_and_chains(is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr):
    j_nodes = np.flatnonzero(is_junc)
    n_zones, zone_of = 0, np.full(n_runs, -1, dtype=np.int32)
    if len(j_nodes) > 0:
        je = is_junc[eu_arr] & is_junc[ev_arr]
        ju, jv = eu_arr[je], ev_arr[je]
        j_adj = coo_matrix(
            (np.ones(2 * len(ju), dtype=np.int8), (np.concatenate([ju, jv]), np.concatenate([jv, ju]))),
            shape=(n_runs, n_runs),
        )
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
            visited[cur] = True
            runs.append(cur)
            if out_deg[cur] != 1:
                break
            nxt = out_edges[cur][0]
            if is_junc[nxt] or visited[nxt]:
                break
            cur = nxt
        iz = int(zone_of[in_edges[runs[0]][0]]) if in_deg[runs[0]] == 1 else -1
        oz = int(zone_of[out_edges[runs[-1]][0]]) if out_deg[runs[-1]] == 1 else -1
        cid = len(chains_runs)
        chains_runs.append(runs)
        c_in_z.append(iz)
        c_out_z.append(oz)
        if oz >= 0:
            z_in[oz].append(cid)
        if iz >= 0:
            z_out[iz].append(cid)
    return j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out


def _runs_to_polyline_and_meta_fast(
    runs: list[int],
    run_y: np.ndarray,
    run_x0: np.ndarray,
    run_x1: np.ndarray,
    run_xc: np.ndarray,
    run_conf: np.ndarray,
    run_iz: np.ndarray | None,
    run_m2: np.ndarray | None,
    has_top_zone: bool,
    has_bot_zone: bool,
    vel_win: int,
    image: np.ndarray | None,
    vert_w_max: float = 8.0,
):
    L = len(runs)
    ry = run_y[runs].astype(np.float64)
    rx0 = run_x0[runs].astype(np.float64)
    rx1 = run_x1[runs].astype(np.float64)
    rxm = run_xc[runs]
    rw = rx1 - rx0

    if bool((rw <= vert_w_max).all()):
        pts = np.column_stack([rxm, ry])
    else:
        pts_list = []
        for k in range(L):
            xm_prev = rxm[k - 1] if k > 0 else rxm[0]
            xm_next = rxm[k + 1] if k + 1 < L else rxm[-1]
            if rw[k] <= vert_w_max or (rw[k] <= 18.0 and abs(xm_next - xm_prev) <= 4.0):
                pts_list.append([rxm[k], ry[k]])
            elif xm_prev <= xm_next:
                pts_list.extend([[rx0[k], ry[k]], [rx1[k], ry[k]]])
            else:
                pts_list.extend([[rx1[k], ry[k]], [rx0[k], ry[k]]])
        pts = np.asarray(pts_list, dtype=np.float64)

    conf_sum = float(run_conf[runs].sum())
    iz_sum = float(run_iz[runs].sum()) if run_iz is not None else float(L)
    m2_sum = float(run_m2[runs].sum()) if run_m2 is not None else 0.0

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

        def _median_rgb(sel_runs):
            pix = [
                image[int(run_y[r]), int(run_x0[r]) + 1:int(run_x1[r])]
                if int(run_x1[r]) - int(run_x0[r]) >= 2
                else image[int(run_y[r]), int(run_x0[r]):int(run_x1[r]) + 1]
                for r in sel_runs
            ]
            return np.median(np.concatenate(pix, axis=0).astype(np.float64), axis=0)

        col_top = _median_rgb(clean_runs[:20])
        col_bot = _median_rgb(clean_runs[-20:])
        col_all = _median_rgb(clean_runs[::max(1, len(clean_runs) // 32)])
    else:
        z3 = np.zeros(3, dtype=np.float64)
        col_top, col_bot, col_all = z3, z3.copy(), z3.copy()
    return pts, vx_top, vx_bot, col_top, col_bot, col_all, conf_sum, iz_sum, m2_sum


def _v7_zone_cost(a_arc: dict, b_arc: dict, has_image: bool) -> float:
    pa, vxa, anga, cola = a_arc["pts"][-1], a_arc["vx_bot"], a_arc["ang_bot"], a_arc["col_bot"]
    pb = b_arc["pts"][0]
    dy_raw = float(pb[1] - pa[1])
    if dy_raw < -2.0:
        return INF
    dy = max(1.0, dy_raw)
    dx_raw = abs(float(pb[0] - pa[0]))
    cd = float(np.linalg.norm(cola - b_arc["col_top"])) if has_image else 0.0
    if not (dx_raw <= max(200.0, 35.0 * dy) or (dx_raw <= 1600.0 and dy <= 35.0 and (not has_image or cd <= 75.0))):
        return INF
    vxb, angb = b_arc["vx_top"], b_arc["ang_top"]
    dy_ext = min(dy, 6.0)
    err_f = min(abs(float(pb[0]) - (float(pa[0]) + vxa * dy_ext)), dx_raw)
    err_b = min(abs(float(pa[0]) - (float(pb[0]) - vxb * dy_ext)), dx_raw)
    pos_err = 0.5 * (err_f + err_b) / max(8.0, dy)
    ang_w = 1.4 * float(np.exp(-max(0.0, dy - 6.0) / 14.0))
    return ang_w * abs(anga - angb) + 0.55 * min(pos_err, 6.0) + (5.0 * cd / 255.0 if has_image else 0.0)


def extract_fast_chain_state(
    fg: np.ndarray,
    image: np.ndarray | None = None,
    prob_u8: np.ndarray | None = None,
    split_prob_u8: np.ndarray | None = None,
    in_zone_u8: np.ndarray | None = None,
    mult2_u8: np.ndarray | None = None,
    split_valleys: bool = True,
    min_prom: float = 0.08,
    min_peak_p: float = 0.48,
    max_valley_p: float = 0.86,
    use_prob_centroid: bool = True,
    min_chain_arc: float = 80.0,
) -> dict:
    run_y, run_x0, run_x1, row_ptr, y_min, H_sub = _extract_runs(fg)
    if len(run_y) < 10:
        return {"empty": True}

    split_side, valley_x = None, None
    p_split_src = split_prob_u8 if split_prob_u8 is not None else prob_u8
    if split_valleys and p_split_src is not None:
        run_y, run_x0, run_x1, row_ptr, split_side, valley_x = split_bimodal_runs_fast(
            run_y, run_x0, run_x1, row_ptr, y_min, H_sub, p_split_src,
            min_prom=min_prom, min_peak_p=min_peak_p, max_valley_p=max_valley_p,
        )

    n_runs = len(run_y)
    if n_runs < 10:
        return {"empty": True}

    run_xc, sample_x = _compute_all_run_centroids(
        run_y, run_x0, run_x1, prob_u8, use_prob_centroid=use_prob_centroid
    )
    run_conf = prob_u8[run_y, sample_x].astype(np.float64) / 255.0 if prob_u8 is not None else np.ones(n_runs, dtype=np.float64)
    run_iz = in_zone_u8[run_y, sample_x].astype(np.float64) / 255.0 if in_zone_u8 is not None else None
    run_m2 = mult2_u8[run_y, sample_x].astype(np.float64) / 255.0 if mult2_u8 is not None else None

    in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr = _build_overlap_dag_guarded(
        run_x0, run_x1, row_ptr, H_sub, split_side=split_side, valley_x=valley_x, valley_guard_dx=3.0
    )
    is_junc = (in_deg > 1) | (out_deg > 1)
    visited_init = np.zeros(n_runs, dtype=bool)
    for r0 in range(n_runs):
        if is_junc[r0] or visited_init[r0] or (in_deg[r0] == 1 and not is_junc[in_edges[r0][0]]):
            continue
        chain, cur = [], r0
        while True:
            visited_init[cur] = True
            chain.append(cur)
            if out_deg[cur] != 1:
                break
            nxt = out_edges[cur][0]
            if is_junc[nxt] or visited_init[nxt]:
                break
            cur = nxt
        top_junc = (in_deg[chain[0]] == 1) and is_junc[in_edges[chain[0]][0]]
        bot_junc = (out_deg[chain[-1]] == 1) and is_junc[out_edges[chain[-1]][0]]
        if top_junc and bot_junc and len(chain) <= 8:
            is_junc[chain] = True
        elif (top_junc or bot_junc) and (in_deg[chain[0]] == 0 or out_deg[chain[-1]] == 0) and len(chain) <= 3:
            is_junc[chain] = True

    j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out = _build_zones_and_chains(
        is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr
    )
    if n_zones > 1:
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
                    if hops >= 8: continue
                    for cid in z_out[z_cur]:
                        if mult[cid] >= 4 or len(chains_runs[cid]) > 1200: continue
                        z_nxt = c_out_z[cid]
                        if z_nxt < 0 or z_nxt in visited_z or int(z_ymax[z_nxt]) - int(z_ymin[z_src]) > 1500: continue
                        new_path = path + [cid]
                        if f_out[z_nxt] > f_in[z_nxt]:
                            best_path = (z_nxt, new_path)
                            break
                        visited_z.add(z_nxt)
                        q.append((z_nxt, hops + 1, new_path))
                    if best_path is not None: break
                if best_path is None: break
                z_dst, path_cids = best_path
                involved_zs = {z_src, z_dst} | {c_out_z[c] for c in path_cids if c_out_z[c] >= 0}
                if (
                    sum(1 for z in involved_zs for c in z_in[z] if c not in path_cids) > 28
                    or sum(1 for z in involved_zs for c in z_out[z] if c not in path_cids) > 28
                ):
                    break
                for cid in path_cids: mult[cid] += 1
                f_out[z_src] += 1
                f_in[z_dst] += 1
        if any(m >= 2 for m in mult):
            for cid, m in enumerate(mult):
                if m >= 2: is_junc[chains_runs[cid]] = True
            j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out = _build_zones_and_chains(
                is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr
            )

    zone_row_runs: list[dict[int, list[int]]] = [{} for _ in range(n_zones)]
    for r_id in j_nodes.tolist():
        zone_row_runs[int(zone_of[r_id])].setdefault(int(run_y[r_id]), []).append(r_id)

    has_img = image is not None
    vert_w_max = 8.0 if (use_prob_centroid and prob_u8 is not None) else 6.0
    arcs, zone_in, zone_out = [], {}, {}
    for cid, runs in enumerate(chains_runs):
        in_z, out_z = c_in_z[cid], c_out_z[cid]
        pts, vx_t, vx_b, col_t, col_b, col_a, conf_sum, iz_sum, m2_sum = _runs_to_polyline_and_meta_fast(
            runs, run_y, run_x0, run_x1, run_xc, run_conf, run_iz, run_m2,
            has_top_zone=(in_z >= 0), has_bot_zone=(out_z >= 0), vel_win=8, image=image, vert_w_max=vert_w_max,
        )
        a_id = len(arcs)
        n_r = len(runs)
        arcs.append({
            "pts": pts, "arc": _arc_length(pts),
            "vx_top": vx_t, "vx_bot": vx_b, "ang_top": float(np.arctan(vx_t)), "ang_bot": float(np.arctan(vx_b)),
            "col_top": col_t, "col_bot": col_b, "col_all": col_a,
            "conf_sum": conf_sum, "iz_sum": iz_sum, "m2_sum": m2_sum, "mean_mult2": m2_sum / max(1, n_r),
            "n_px": n_r, "in_z": in_z, "out_z": out_z,
        })
        if out_z >= 0: zone_in.setdefault(out_z, []).append(a_id)
        if in_z >= 0: zone_out.setdefault(in_z, []).append(a_id)

    if not arcs:
        return {"empty": True}

    next_arc, prev_arc, same_side_caps = {}, {}, []
    for zid in range(n_zones):
        in_list, out_list = zone_in.get(zid, []), zone_out.get(zid, [])
        if len(in_list) == 2 and len(out_list) == 0:
            a0, a1 = in_list[0], in_list[1]
            if abs(float(arcs[a0]["pts"][-1, 0] - arcs[a1]["pts"][-1, 0])) <= 80.0 and (
                not has_img or float(np.linalg.norm(arcs[a0]["col_bot"] - arcs[a1]["col_bot"])) <= 95.0
            ):
                same_side_caps.append((zid, 0, a0, a1))
            continue
        if len(in_list) == 0 and len(out_list) == 2:
            b0, b1 = out_list[0], out_list[1]
            if abs(float(arcs[b0]["pts"][0, 0] - arcs[b1]["pts"][0, 0])) <= 80.0 and (
                not has_img or float(np.linalg.norm(arcs[b0]["col_top"] - arcs[b1]["col_top"])) <= 95.0
            ):
                same_side_caps.append((zid, 1, b0, b1))
            continue
        if not in_list or not out_list:
            continue
        ni, no = len(in_list), len(out_list)
        C = np.full((ni, no), INF, dtype=np.float64)
        for ii, a in enumerate(in_list):
            for jj, b in enumerate(out_list):
                if a != b:
                    C[ii, jj] = _v7_zone_cost(arcs[a], arcs[b], has_img)
        slack = np.full((ni, ni), INF, dtype=np.float64)
        np.fill_diagonal(slack, 12.0)
        ri, ci = linear_sum_assignment(np.hstack([C, slack]))
        for r_i, c_i in zip(ri.tolist(), ci.tolist()):
            if c_i < no and C[r_i, c_i] < 12.0:
                next_arc[in_list[r_i]] = out_list[c_i]
                prev_arc[out_list[c_i]] = in_list[r_i]
        for side_list, is_top_cap, used_map, pt_idx, col_key in (
            (in_list, 0, next_arc, -1, "col_bot"),
            (out_list, 1, prev_arc, 0, "col_top"),
        ):
            unm = [u for u in side_list if u not in used_map]
            if len(unm) >= 2:
                cands = []
                for i0 in range(len(unm)):
                    u0 = unm[i0]
                    for i1 in range(i0 + 1, len(unm)):
                        u1 = unm[i1]
                        dx_c = abs(float(arcs[u0]["pts"][pt_idx, 0] - arcs[u1]["pts"][pt_idx, 0]))
                        if dx_c > 90.0: continue
                        cd_c = float(np.linalg.norm(arcs[u0][col_key] - arcs[u1][col_key])) if has_img else 0.0
                        if has_img and cd_c > 95.0: continue
                        cands.append((dx_c + 0.5 * cd_c, u0, u1))
                cands.sort()
                used_res = set()
                for _, u0, u1 in cands:
                    if u0 not in used_res and u1 not in used_res:
                        used_res.add(u0); used_res.add(u1)
                        same_side_caps.append((zid, is_top_cap, u0, u1))

    def _zone_bridge_pts(zid, p_start, p_end):
        y_a, y_b = int(np.rint(p_start[1])), int(np.rint(p_end[1]))
        if y_b <= y_a + 1:
            return None
        row_dict = zone_row_runs[zid] if 0 <= zid < len(zone_row_runs) else {}
        out_p, span = [], float(y_b - y_a)
        for yr in range(y_a + 1, y_b):
            t = float(yr - y_a) / span
            x_lin = float(p_start[0]) * (1.0 - t) + float(p_end[0]) * t
            cands = row_dict.get(yr)
            if cands:
                best_x, best_d = x_lin, 1e18
                for r_id in cands:
                    x0_r, x1_r = float(run_x0[r_id]), float(run_x1[r_id])
                    xc = 0.5 * (x0_r + x1_r) if (len(cands) == 1 and x1_r - x0_r <= 6.0) else min(max(x_lin, x0_r), x1_r)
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
            pts_blocks.append(arcs[a_id]["pts"])
            col_blocks.append(arcs[a_id]["col_all"])
        cat_pts = np.concatenate(pts_blocks, axis=0) if len(pts_blocks) > 1 else pts_blocks[0]
        sc_idx = len(super_curves)
        super_curves.append({
            "pts": cat_pts, "arc": _arc_length(cat_pts), "col": np.mean(col_blocks, axis=0),
            "conf_sum": sum(arcs[a_id]["conf_sum"] for a_id in seq),
            "iz_sum": sum(arcs[a_id]["iz_sum"] for a_id in seq),
            "m2_sum": sum(arcs[a_id]["m2_sum"] for a_id in seq),
            "n_px": sum(arcs[a_id]["n_px"] for a_id in seq),
            "head_arc": seq[0], "tail_arc": seq[-1], "arc_ids": list(seq),
        })
        arc_to_sc[seq[0]] = sc_idx
        arc_to_sc[seq[-1]] = sc_idx

    merged_alive = [True] * len(super_curves)
    cap_used_arcs: set[int] = set()
    for zid, is_top_cap, a0, a1 in same_side_caps:
        s0, s1 = arc_to_sc.get(a0, -1), arc_to_sc.get(a1, -1)
        if s0 < 0 or s1 < 0 or s0 == s1 or not (merged_alive[s0] and merged_alive[s1]):
            continue
        c0, c1 = super_curves[s0], super_curves[s1]
        if a0 not in (c0["head_arc"], c0["tail_arc"]) or a1 not in (c1["head_arc"], c1["tail_arc"]):
            continue
        a0_h = (c0["head_arc"] != c0["tail_arc"] and a0 == c0["head_arc"]) or (c0["head_arc"] == c0["tail_arc"] and is_top_cap == 1)
        a1_t = (c1["head_arc"] != c1["tail_arc"] and a1 == c1["tail_arc"]) or (c1["head_arc"] == c1["tail_arc"] and is_top_cap == 0)
        if a0_h: pts0, new_head, a0_ids = c0["pts"][::-1], c0["tail_arc"], list(reversed(c0["arc_ids"]))
        else: pts0, new_head, a0_ids = c0["pts"], c0["head_arc"], list(c0["arc_ids"])
        if a1_t: pts1, new_tail, a1_ids = c1["pts"][::-1], c1["head_arc"], list(reversed(c1["arc_ids"]))
        else: pts1, new_tail, a1_ids = c1["pts"], c1["tail_arc"], list(c1["arc_ids"])

        row_dict = zone_row_runs[zid] if 0 <= zid < len(zone_row_runs) else {}
        cap_pts = []
        if row_dict:
            y_cap = min(row_dict.keys()) if is_top_cap == 1 else max(row_dict.keys())
            x_mid = 0.5 * (float(pts0[-1, 0]) + float(pts1[0, 0]))
            r_cap = min(row_dict[y_cap], key=lambda r: abs(0.5 * (run_x0[r] + run_x1[r]) - x_mid))
            cap_pts.append([min(max(x_mid, float(run_x0[r_cap])), float(run_x1[r_cap])), float(y_cap)])
        comb = np.concatenate([pts0] + ([np.asarray(cap_pts, dtype=np.float64)] if cap_pts else []) + [pts1], axis=0)
        c0["pts"], c0["arc"], c0["col"] = comb, _arc_length(comb), 0.5 * (c0["col"] + c1["col"])
        c0["conf_sum"] += c1["conf_sum"]; c0["iz_sum"] += c1["iz_sum"]; c0["m2_sum"] += c1["m2_sum"]; c0["n_px"] += c1["n_px"]
        c0["head_arc"], c0["tail_arc"], c0["arc_ids"] = new_head, new_tail, a0_ids + a1_ids
        arc_to_sc[new_head] = s0; arc_to_sc[new_tail] = s0
        merged_alive[s1] = False
        cap_used_arcs.add(a0); cap_used_arcs.add(a1)

    active_sc = [sc for idx, sc in enumerate(super_curves) if merged_alive[idx]]
    n_sc = len(active_sc)
    if n_sc == 0:
        return {"empty": True}
    for sc in active_sc:
        pts = sc["pts"]
        if pts[0, 1] > pts[-1, 1] or (pts[0, 1] == pts[-1, 1] and pts[0, 0] > pts[-1, 0]):
            sc["pts"] = pts[::-1]
            sc["arc_ids"] = list(reversed(sc["arc_ids"]))
            sc["head_arc"], sc["tail_arc"] = sc["tail_arc"], sc["head_arc"]

    parent = list(range(n_sc))
    def find_root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    next_sc, prev_sc = {}, {}
    if n_sc > 1:
        ty = np.array([sc["pts"][0, 1] for sc in active_sc], dtype=np.float64)
        tx = np.array([sc["pts"][0, 0] for sc in active_sc], dtype=np.float64)
        by = np.array([sc["pts"][-1, 1] for sc in active_sc], dtype=np.float64)
        bx = np.array([sc["pts"][-1, 0] for sc in active_sc], dtype=np.float64)
        cols = np.array([sc["col"] for sc in active_sc], dtype=np.float64)
        by_top = np.argsort(ty)
        tys = ty[by_top]
        cand = []
        for i in range(n_sc):
            js = by_top[np.searchsorted(tys, by[i] - 15.0, "left"):np.searchsorted(tys, by[i] + 2500.0, "right")]
            js = js[js != i]
            if len(js) == 0: continue
            gap = np.maximum(ty[js] - by[i], 0.0)
            dx = np.abs(tx[js] - bx[i])
            cd = np.linalg.norm(cols[js] - cols[i], axis=1)
            ok = (dx <= 20.0 + 0.08 * gap) & ((not has_img) or (cd <= 110.0))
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

    has_inzone = in_zone_u8 is not None
    chains = []
    for seq in tracks:
        total_arc = sum(active_sc[k]["arc"] for k in seq)
        if total_arc < min_chain_arc:
            continue
        conf_sum = sum(active_sc[k]["conf_sum"] for k in seq)
        iz_sum = sum(active_sc[k]["iz_sum"] for k in seq)
        m2_sum = sum(active_sc[k]["m2_sum"] for k in seq)
        n_px = sum(active_sc[k]["n_px"] for k in seq)
        chains.append({
            "parts": [active_sc[k]["pts"] for k in seq],
            "part_arcs": [(active_sc[k]["head_arc"], active_sc[k]["tail_arc"]) for k in seq],
            "arc": total_arc, "conf_sum": conf_sum, "iz_sum": iz_sum, "m2_sum": m2_sum, "n_px": n_px,
            "orig_mean_conf": conf_sum / max(1, n_px),
            "mean_in_zone": (iz_sum / max(1, n_px)) if has_inzone else 0.0,
            "mean_mult2": m2_sum / max(1, n_px),
            "head_arc": active_sc[seq[0]]["head_arc"], "tail_arc": active_sc[seq[-1]]["tail_arc"],
            "arc_ids": [aid for k in seq for aid in active_sc[k]["arc_ids"]],
        })

    return {
        "empty": len(chains) == 0, "has_inzone": has_inzone,
        "arcs": arcs, "zone_in": zone_in, "zone_out": zone_out,
        "next_arc": next_arc, "prev_arc": prev_arc, "cap_used_arcs": cap_used_arcs,
        "chains": chains,
    }


def _ols_end_slope_pts(pts: np.ndarray, from_top: bool, max_pts: int = 36) -> float:
    if len(pts) < 2: return 0.0
    pts_c = pts[2:-2] if len(pts) >= 12 else pts
    if from_top:
        sub = pts_c[pts_c[:, 1] <= pts_c[0, 1] + 40.0]
        if len(sub) < 2: sub = pts_c[:min(max_pts, len(pts_c))]
        elif len(sub) > max_pts: sub = sub[:max_pts]
    else:
        sub = pts_c[pts_c[:, 1] >= pts_c[-1, 1] - 40.0]
        if len(sub) < 2: sub = pts_c[-min(max_pts, len(pts_c)):]
        elif len(sub) > max_pts: sub = sub[-max_pts:]
    yr, xr = sub[:, 1].astype(np.float64), sub[:, 0].astype(np.float64)
    if float(yr.max() - yr.min()) < 1.5 or len(sub) < 3:
        return float(np.clip((xr[-1] - xr[0]) / max(0.5, float(yr[-1] - yr[0])), -40.0, 40.0))
    ym, xm = float(yr.mean()), float(xr.mean())
    vy = yr - ym
    return float(np.clip(np.dot(vy, xr - xm) / max(1e-6, float(np.dot(vy, vy))), -40.0, 40.0))


def _parts_median_rgb(pts: np.ndarray, image: np.ndarray | None, from_top: bool | None) -> np.ndarray:
    if image is None or len(pts) == 0:
        return np.zeros(3, dtype=np.float64)
    H, W = image.shape[:2]
    pts_c = pts[2:-2] if len(pts) >= 12 else pts
    if from_top is True: sel = pts_c[:min(25, len(pts_c))]
    elif from_top is False: sel = pts_c[-min(25, len(pts_c)):]
    else: sel = pts_c[::max(1, len(pts_c) // 32)]
    ys = np.clip(np.rint(sel[:, 1]).astype(np.int32), 0, H - 1)
    xs = np.clip(np.rint(sel[:, 0]).astype(np.int32), 0, W - 1)
    return np.median(image[ys, xs].astype(np.float64), axis=0)


def _apply_wrap_or_prob_chord(
    chains_in: list[dict],
    image: np.ndarray | None,
    prob_max3_u8: np.ndarray | None = None,
    has_inzone: bool = False,
) -> list[dict]:
    n_ch = len(chains_in)
    if n_ch < 2:
        return copy.deepcopy(chains_in)
    has_img = image is not None
    has_p3 = prob_max3_u8 is not None
    if has_p3:
        H_p, W_p = prob_max3_u8.shape
        t_samp = np.linspace(0.06, 0.94, 32)
    meta = []
    for ch in chains_in:
        p0, p1 = ch["parts"][0], ch["parts"][-1]
        meta.append({
            "tx": float(p0[0, 0]), "ty": float(p0[0, 1]),
            "bx": float(p1[-1, 0]), "by": float(p1[-1, 1]),
            "vxt": _ols_end_slope_pts(p0, from_top=True),
            "vxb": _ols_end_slope_pts(p1, from_top=False),
            "ct": _parts_median_rgb(p0, image, from_top=True),
            "cb": _parts_median_rgb(p1, image, from_top=False),
            "arc": ch["arc"],
        })

    MAX_W_COST = 32.0
    C = np.full((n_ch, n_ch), INF, dtype=np.float64)
    for i in range(n_ch):
        ci = meta[i]
        if ci["arc"] < 80.0: continue
        for j in range(n_ch):
            if i == j: continue
            cj = meta[j]
            if cj["arc"] < 80.0: continue
            dy = cj["ty"] - ci["by"]
            dx_signed = cj["tx"] - ci["bx"]
            abs_dx = abs(dx_signed)
            cd = float(np.linalg.norm(ci["cb"] - cj["ct"])) if has_img else 0.0
            best_ij = INF

            if (
                -3.0 <= dy <= 26.0 and 180.0 <= abs_dx <= 2200.0
                and abs(ci["vxb"]) >= 0.16 and abs(cj["vxt"]) >= 0.16
                and ci["vxb"] * cj["vxt"] > 0.0 and dx_signed * ci["vxb"] < 0.0
                and ((not has_img) or cd <= 48.0)
            ):
                cost_a = abs(dy) + 8.0 * abs(math.atan(ci["vxb"]) - math.atan(cj["vxt"])) + (0.15 * cd if has_img else 0.0)
                if cost_a < MAX_W_COST:
                    best_ij = cost_a

            if (
                has_p3 and -2.0 <= dy <= 20.0 and 80.0 <= abs_dx <= 2200.0
                and abs_dx >= 4.0 * max(1.0, abs(dy)) and ((not has_img) or cd <= 42.0)
            ):
                xs = np.clip(np.rint(ci["bx"] + t_samp * dx_signed).astype(np.int32), 0, W_p - 1)
                ys = np.clip(np.rint(ci["by"] + t_samp * dy).astype(np.int32), 0, H_p - 1)
                p3 = prob_max3_u8[ys, xs].astype(np.float64) / 255.0
                if float((p3 >= 0.18).mean()) >= 0.75:
                    mean_p3 = float(p3.mean())
                    if mean_p3 >= 0.28:
                        d_ang = abs(math.atan(ci["vxb"]) - math.atan(cj["vxt"]))
                        cost_b = 0.6 * abs(dy) + 18.0 * (1.0 - mean_p3) + (0.18 * cd if has_img else 0.0) + 2.0 * min(d_ang, 1.5)
                        if cost_b < 24.0 and cost_b < best_ij:
                            best_ij = cost_b

            if best_ij < MAX_W_COST:
                C[i, j] = best_ij

    slack = np.full((n_ch, n_ch), INF, dtype=np.float64)
    np.fill_diagonal(slack, MAX_W_COST)
    ri, ci_idx = linear_sum_assignment(np.hstack([C, slack]))
    edges = [(float(C[r_i, c_i]), r_i, c_i) for r_i, c_i in zip(ri.tolist(), ci_idx.tolist()) if c_i < n_ch and C[r_i, c_i] < MAX_W_COST]
    edges.sort()
    parent = list(range(n_ch))
    def find_r(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    nxt, prv = {}, {}
    for _, u, v in edges:
        ru, rv = find_r(u), find_r(v)
        if ru != rv and u not in nxt and v not in prv:
            parent[rv] = ru; nxt[u] = v; prv[v] = u

    out_chains, vis = [], set()
    for pass_u in (True, False):
        for i in range(n_ch):
            if i not in vis and ((i not in prv) if pass_u else True):
                seq, cur = [], i
                while cur is not None and cur not in vis:
                    vis.add(cur); seq.append(cur); cur = nxt.get(cur)
                if len(seq) == 1:
                    c = chains_in[seq[0]]
                    out_chains.append({
                        "parts": [p.copy() for p in c["parts"]], "part_arcs": list(c["part_arcs"]),
                        "arc": c["arc"], "conf_sum": c["conf_sum"], "iz_sum": c["iz_sum"], "m2_sum": c["m2_sum"],
                        "n_px": c["n_px"], "orig_mean_conf": c["orig_mean_conf"],
                        "mean_in_zone": c["mean_in_zone"], "mean_mult2": c["mean_mult2"],
                        "head_arc": c["head_arc"], "tail_arc": c["tail_arc"], "arc_ids": list(c["arc_ids"]),
                    })
                else:
                    merged_parts: list[np.ndarray] = []
                    merged_pas: list[tuple[int, int]] = []
                    merged_aids: list[int] = []
                    tot_arc, tot_conf, tot_iz, tot_m2, tot_npx = 0.0, 0.0, 0.0, 0.0, 0
                    for idx_s, c_idx in enumerate(seq):
                        ch_s = chains_in[c_idx]
                        merged_aids.extend(ch_s["arc_ids"])
                        tot_arc += ch_s["arc"]; tot_conf += ch_s["conf_sum"]
                        tot_iz += ch_s["iz_sum"]; tot_m2 += ch_s["m2_sum"]; tot_npx += ch_s["n_px"]
                        if idx_s == 0:
                            merged_parts.extend([p.copy() for p in ch_s["parts"]])
                            merged_pas.extend(list(ch_s["part_arcs"]))
                        else:
                            p_end = merged_parts[-1][-1]; p_beg = ch_s["parts"][0][0]
                            tot_arc += float(np.hypot(p_beg[0] - p_end[0], p_beg[1] - p_end[1]))
                            merged_parts[-1] = np.vstack([merged_parts[-1], ch_s["parts"][0]])
                            merged_pas[-1] = (merged_pas[-1][0], ch_s["part_arcs"][0][1])
                            merged_parts.extend([p.copy() for p in ch_s["parts"][1:]])
                            merged_pas.extend(list(ch_s["part_arcs"][1:]))
                    out_chains.append({
                        "parts": merged_parts, "part_arcs": merged_pas, "arc": tot_arc,
                        "conf_sum": tot_conf, "iz_sum": tot_iz, "m2_sum": tot_m2, "n_px": tot_npx,
                        "orig_mean_conf": tot_conf / max(1, tot_npx),
                        "mean_in_zone": (tot_iz / max(1, tot_npx)) if has_inzone else 0.0,
                        "mean_mult2": tot_m2 / max(1, tot_npx),
                        "head_arc": chains_in[seq[0]]["head_arc"], "tail_arc": chains_in[seq[-1]]["tail_arc"],
                        "arc_ids": merged_aids,
                    })
    return out_chains


def _build_arc_to_chain(chains: list[dict]) -> dict[int, int]:
    a2c: dict[int, int] = {}
    for cid, ch in enumerate(chains):
        for aid in ch["arc_ids"]:
            a2c[aid] = cid
    return a2c


def _best_tail_host(ta: int, y_bot: float, self_cid: int, arcs, zone_out, next_arc, cap_used, arc_to_chain, chains, has_img: bool):
    if ta < 0 or ta in next_arc or ta in cap_used:
        return None
    oz = arcs[ta]["out_z"]
    if oz < 0 or abs(float(arcs[ta]["pts"][-1, 1]) - y_bot) > 2.0:
        return None
    best_h, best_c = -1, INF
    for bh in zone_out.get(oz, []):
        h = arc_to_chain.get(bh, -1)
        if h < 0 or h == self_cid or chains[h]["arc"] < 160.0:
            continue
        cost = _v7_zone_cost(arcs[ta], arcs[bh], has_img)
        if cost < best_c:
            best_c, best_h = cost, h
    return (best_h, best_c, oz) if (best_h >= 0 and best_c < 3.5) else None


def _best_head_host(ha: int, y_top: float, self_cid: int, arcs, zone_in, prev_arc, cap_used, arc_to_chain, chains, has_img: bool):
    if ha < 0 or ha in prev_arc or ha in cap_used:
        return None
    iz = arcs[ha]["in_z"]
    if iz < 0 or abs(float(arcs[ha]["pts"][0, 1]) - y_top) > 2.0:
        return None
    best_h, best_c = -1, INF
    for ah in zone_in.get(iz, []):
        h = arc_to_chain.get(ah, -1)
        if h < 0 or h == self_cid or chains[h]["arc"] < 160.0:
            continue
        cost = _v7_zone_cost(arcs[ah], arcs[ha], has_img)
        if cost < best_c:
            best_c, best_h = cost, h
    return (best_h, best_c, iz) if (best_h >= 0 and best_c < 3.5) else None


def _find_orphan_host_attachments(state: dict, chains: list[dict], image: np.ndarray | None):
    arcs, zone_in, zone_out = state["arcs"], state["zone_in"], state["zone_out"]
    next_arc, prev_arc, cap_used = state["next_arc"], state["prev_arc"], state["cap_used_arcs"]
    has_img = image is not None
    arc_to_chain = _build_arc_to_chain(chains)
    orphan_tails, orphan_heads = {}, {}
    for c_idx, ch in enumerate(chains):
        if ch["arc"] < 80.0:
            continue
        y_bot, x_bot = float(ch["parts"][-1][-1, 1]), float(ch["parts"][-1][-1, 0])
        th = _best_tail_host(ch["tail_arc"], y_bot, c_idx, arcs, zone_out, next_arc, cap_used, arc_to_chain, chains, has_img)
        if th is not None:
            orphan_tails[c_idx] = (th[0], th[1], y_bot, x_bot, th[2])
        y_top, x_top = float(ch["parts"][0][0, 1]), float(ch["parts"][0][0, 0])
        hh = _best_head_host(ch["head_arc"], y_top, c_idx, arcs, zone_in, prev_arc, cap_used, arc_to_chain, chains, has_img)
        if hh is not None:
            orphan_heads[c_idx] = (hh[0], hh[1], y_top, x_top, hh[2])
    return orphan_tails, orphan_heads


def _apply_s2_host_bridge(state: dict, chains_in: list[dict], image: np.ndarray | None) -> list[dict]:
    has_img = image is not None
    has_inzone = bool(state.get("has_inzone", False))
    arcs, zone_in, zone_out = state["arcs"], state["zone_in"], state["zone_out"]
    next_arc, prev_arc, cap_used = state["next_arc"], state["prev_arc"], state["cap_used_arcs"]
    arc_to_chain = _build_arc_to_chain(chains_in)

    chains_work = copy.deepcopy(chains_in)
    for c_idx, ch in enumerate(chains_work):
        if len(ch["parts"]) < 2 or ch["arc"] < 80.0:
            continue
        new_parts: list[np.ndarray] = [ch["parts"][0]]
        new_pas: list[tuple[int, int]] = [ch["part_arcs"][0]]
        for p_k in range(len(ch["parts"]) - 1):
            p_left, p_right = new_parts[-1], ch["parts"][p_k + 1]
            pa_left, pa_right = new_pas[-1], ch["part_arcs"][p_k + 1]
            y_bi, y_tj = float(p_left[-1, 1]), float(p_right[0, 1])
            span_y = y_tj - y_bi
            bridged = False
            if 10.0 <= span_y <= 4800.0:
                th = _best_tail_host(pa_left[1], y_bi, c_idx, arcs, zone_out, next_arc, cap_used, arc_to_chain, chains_in, has_img)
                hh = _best_head_host(pa_right[0], y_tj, c_idx, arcs, zone_in, prev_arc, cap_used, arc_to_chain, chains_in, has_img)
                if th is not None and hh is not None and th[0] == hh[0]:
                    h = th[0]
                    cd = float(np.linalg.norm(_parts_median_rgb(p_left, image, from_top=False) - _parts_median_rgb(p_right, image, from_top=True))) if has_img else 0.0
                    if (not has_img) or cd <= 55.0:
                        bp = _slice_parts_y(chains_in[h]["parts"], y_bi, y_tj)
                        bp_arc = sum(_arc_length(p) for p in bp)
                        if bp and bp_arc >= 0.75 * span_y:
                            new_parts = _join_parts_list(new_parts, bp, dy_join=25.0, dx_join=60.0)
                            new_parts = _join_parts_list(new_parts, [p_right], dy_join=25.0, dx_join=60.0)
                            new_pas[-1] = (pa_left[0], pa_right[1])
                            while len(new_pas) < len(new_parts):
                                new_pas.append((pa_right[0], pa_right[1]))
                            ch["arc"] += bp_arc
                            bridged = True
            if not bridged:
                new_parts.append(p_right)
                new_pas.append(pa_right)
        ch["parts"], ch["part_arcs"] = new_parts, new_pas

    orphan_tails, orphan_heads = _find_orphan_host_attachments(state, chains_work, image)
    tail_ids, head_ids = sorted(orphan_tails.keys()), sorted(orphan_heads.keys())
    if not tail_ids or not head_ids:
        return chains_work

    tail_cols = {i: _parts_median_rgb(chains_work[i]["parts"][-1], image, from_top=False) for i in tail_ids}
    head_cols = {j: _parts_median_rgb(chains_work[j]["parts"][0], image, from_top=True) for j in head_ids}

    nt, nh = len(tail_ids), len(head_ids)
    MAX_B_COST = 8.0
    C = np.full((nt, nh), INF, dtype=np.float64)
    bridge_cache: dict[tuple[int, int], tuple[list[np.ndarray], float]] = {}
    for ti, i in enumerate(tail_ids):
        h_i, c_i, y_bi, _, _ = orphan_tails[i]
        for hj, j in enumerate(head_ids):
            if i == j: continue
            h_j, c_j, y_tj, _, _ = orphan_heads[j]
            if h_i != h_j: continue
            span_y = y_tj - y_bi
            if span_y < 10.0 or span_y > 4800.0: continue
            cd = float(np.linalg.norm(tail_cols[i] - head_cols[j])) if has_img else 0.0
            if has_img and cd > 55.0: continue
            bp = _slice_parts_y(chains_work[h_i]["parts"], y_bi, y_tj)
            bp_arc = sum(_arc_length(p) for p in bp)
            if bp_arc < 0.75 * span_y or not bp: continue
            cost = c_i + c_j + 0.0005 * span_y + (0.06 * cd if has_img else 0.0)
            if cost < MAX_B_COST:
                C[ti, hj] = cost
                bridge_cache[(i, j)] = (bp, bp_arc)
    if not bridge_cache:
        return chains_work

    slack = np.full((nt, nt), INF, dtype=np.float64)
    np.fill_diagonal(slack, MAX_B_COST)
    ri, ci_idx = linear_sum_assignment(np.hstack([C, slack]))
    edges = [(float(C[r_i, c_i]), tail_ids[r_i], head_ids[c_i]) for r_i, c_i in zip(ri.tolist(), ci_idx.tolist()) if c_i < nh and C[r_i, c_i] < MAX_B_COST]
    edges.sort()

    n_ch = len(chains_work)
    parent = list(range(n_ch))
    def find_r(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    nxt, prv = {}, {}
    for _, u, v in edges:
        ru, rv = find_r(u), find_r(v)
        if ru != rv and u not in nxt and v not in prv:
            parent[rv] = ru; nxt[u] = v; prv[v] = u
    if not nxt:
        return chains_work

    out_chains, vis = [], set()
    for pass_u in (True, False):
        for i in range(n_ch):
            if i not in vis and ((i not in prv) if pass_u else True):
                seq, cur = [], i
                while cur is not None and cur not in vis:
                    vis.add(cur); seq.append(cur); cur = nxt.get(cur)
                if len(seq) == 1:
                    c = chains_work[seq[0]]
                    out_chains.append({
                        "parts": [p.copy() for p in c["parts"]], "part_arcs": list(c["part_arcs"]),
                        "arc": c["arc"], "conf_sum": c["conf_sum"], "iz_sum": c["iz_sum"], "m2_sum": c["m2_sum"],
                        "n_px": c["n_px"], "orig_mean_conf": c["orig_mean_conf"],
                        "mean_in_zone": c["mean_in_zone"], "mean_mult2": c["mean_mult2"],
                        "head_arc": c["head_arc"], "tail_arc": c["tail_arc"], "arc_ids": list(c["arc_ids"]),
                    })
                else:
                    merged_parts = [p.copy() for p in chains_work[seq[0]]["parts"]]
                    merged_pas = list(chains_work[seq[0]]["part_arcs"])
                    merged_aids = list(chains_work[seq[0]]["arc_ids"])
                    tot_arc = chains_work[seq[0]]["arc"]
                    tot_conf, tot_iz, tot_m2, tot_npx = chains_work[seq[0]]["conf_sum"], chains_work[seq[0]]["iz_sum"], chains_work[seq[0]]["m2_sum"], chains_work[seq[0]]["n_px"]
                    for idx_s in range(len(seq) - 1):
                        u_id, v_id = seq[idx_s], seq[idx_s + 1]
                        bp, bp_arc = bridge_cache[(u_id, v_id)]
                        merged_parts = _join_parts_list(merged_parts, bp, dy_join=25.0, dx_join=60.0)
                        merged_parts = _join_parts_list(merged_parts, chains_work[v_id]["parts"], dy_join=25.0, dx_join=60.0)
                        merged_pas = [(merged_pas[0][0], chains_work[v_id]["part_arcs"][-1][1])]
                        while len(merged_pas) < len(merged_parts):
                            merged_pas.append(merged_pas[0])
                        merged_aids.extend(chains_work[v_id]["arc_ids"])
                        tot_arc += bp_arc + chains_work[v_id]["arc"]
                        tot_conf += chains_work[v_id]["conf_sum"]; tot_iz += chains_work[v_id]["iz_sum"]
                        tot_m2 += chains_work[v_id]["m2_sum"]; tot_npx += chains_work[v_id]["n_px"]
                    out_chains.append({
                        "parts": merged_parts, "part_arcs": merged_pas, "arc": tot_arc,
                        "conf_sum": tot_conf, "iz_sum": tot_iz, "m2_sum": tot_m2, "n_px": tot_npx,
                        "orig_mean_conf": tot_conf / max(1, tot_npx),
                        "mean_in_zone": (tot_iz / max(1, tot_npx)) if has_inzone else 0.0,
                        "mean_mult2": tot_m2 / max(1, tot_npx),
                        "head_arc": chains_work[seq[0]]["head_arc"], "tail_arc": chains_work[seq[-1]]["tail_arc"],
                        "arc_ids": merged_aids,
                    })
    return out_chains


def _apply_s3_win_graft(state: dict, chains_in: list[dict], image: np.ndarray | None) -> list[dict]:
    host_ref = copy.deepcopy(chains_in)
    orphan_tails, orphan_heads = _find_orphan_host_attachments(state, host_ref, image)
    out = copy.deepcopy(chains_in)

    best_by_h_oz: dict[tuple[int, int], tuple[float, int, float]] = {}
    for c_i, (h, cost_i, y_z, _, oz) in orphan_tails.items():
        if cost_i >= 2.6: continue
        k_hz = (h, oz)
        if k_hz not in best_by_h_oz or cost_i < best_by_h_oz[k_hz][0]:
            best_by_h_oz[k_hz] = (cost_i, c_i, y_z)
    for (h, _), (_, c_i, y_z) in best_by_h_oz.items():
        k_w = int(math.floor(y_z / float(WINDOW)))
        yw_lo, yw_hi = k_w * float(WINDOW) + 1.0, (k_w + 1) * float(WINDOW) - 1.0
        if _arc_in_y_band(host_ref[c_i]["parts"], yw_lo, yw_hi) < 80.0 or (yw_hi - y_z) < 45.0:
            continue
        graft = _slice_parts_y(host_ref[h]["parts"], y_z + 1.0, yw_hi)
        g_arc = sum(_arc_length(p) for p in graft)
        if g_arc >= 40.0:
            out[c_i]["parts"] = _join_parts_list(out[c_i]["parts"], graft, dy_join=25.0, dx_join=60.0)
            out[c_i]["arc"] += g_arc

    best_by_h_iz: dict[tuple[int, int], tuple[float, int, float]] = {}
    for c_j, (h, cost_j, y_z, _, iz) in orphan_heads.items():
        if cost_j >= 2.6: continue
        k_hz = (h, iz)
        if k_hz not in best_by_h_iz or cost_j < best_by_h_iz[k_hz][0]:
            best_by_h_iz[k_hz] = (cost_j, c_j, y_z)
    for (h, _), (_, c_j, y_z) in best_by_h_iz.items():
        k_w = int(math.floor(y_z / float(WINDOW)))
        yw_lo, yw_hi = k_w * float(WINDOW) + 1.0, (k_w + 1) * float(WINDOW) - 1.0
        if _arc_in_y_band(host_ref[c_j]["parts"], yw_lo, yw_hi) < 80.0 or (y_z - yw_lo) < 45.0:
            continue
        graft = _slice_parts_y(host_ref[h]["parts"], yw_lo, y_z - 1.0)
        g_arc = sum(_arc_length(p) for p in graft)
        if g_arc >= 40.0:
            out[c_j]["parts"] = _join_parts_list(graft, out[c_j]["parts"], dy_join=25.0, dx_join=60.0)
            out[c_j]["arc"] += g_arc

    return out


def chains_to_scored_tracks(
    chains: list[dict],
    min_track_len: float = 120.0,
    dp_tol: float = 1.0,
    min_in_zone: float = 0.0,
    has_inzone: bool = False,
) -> list[tuple[float, float, list]]:
    scored: list[tuple[float, float, list]] = []
    for ch in chains:
        if ch["arc"] < min_track_len:
            continue
        if has_inzone and min_in_zone > 0.0 and float(ch.get("mean_in_zone", 0.0)) < min_in_zone:
            continue
        mean_conf = float(ch["orig_mean_conf"])
        poly: list = []
        for idx_p, arr in enumerate(ch["parts"]):
            if idx_p > 0:
                poly.append(None)
            poly.extend(np.rint(_simplify_poly(arr, dp_tol)).astype(int).tolist())
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
            scored.append((mean_conf, ch["arc"], poly))
    return scored


def extract_c4b_scored(
    prob_u8: np.ndarray,
    image: np.ndarray | None = None,
    valley_u8: np.ndarray | None = None,
    in_zone_u8: np.ndarray | None = None,
    mult2_u8: np.ndarray | None = None,
    hi_thr: float = SEL_HI,
    lo_thr: float = SEL_LO,
    valley_alpha: float = 0.65,
    min_prom: float = 0.08,
    min_peak_p: float = 0.48,
    max_valley_p: float = 0.86,
    min_in_zone: float = 0.0,
) -> tuple[list[tuple[float, float, list]], dict]:
    t0 = time.perf_counter()
    prob_eff = carve_valley_prob_u8(prob_u8, valley_u8, alpha=valley_alpha)
    fg = hysteresis_mask(prob_eff, hi_thr=hi_thr, lo_thr=lo_thr)
    st = extract_fast_chain_state(
        fg, image=image, prob_u8=prob_u8, split_prob_u8=prob_eff, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8,
        split_valleys=True, min_prom=min_prom, min_peak_p=min_peak_p, max_valley_p=max_valley_p,
        use_prob_centroid=True, min_chain_arc=80.0,
    )
    if st.get("empty", True):
        return [], {"elapsed_ms": (time.perf_counter() - t0) * 1000.0, "chains": [], "has_inzone": bool(in_zone_u8 is not None)}

    prob_max3 = cv2.dilate(prob_eff, np.ones((3, 3), dtype=np.uint8))
    c_1b = _apply_wrap_or_prob_chord(st["chains"], image=image, prob_max3_u8=prob_max3, has_inzone=st["has_inzone"])
    c_s2 = _apply_s2_host_bridge(st, c_1b, image=image)
    c_s3 = _apply_s3_win_graft(st, c_s2, image=image)
    scored = chains_to_scored_tracks(c_s3, min_in_zone=min_in_zone, has_inzone=st["has_inzone"])
    return scored, {"elapsed_ms": (time.perf_counter() - t0) * 1000.0, "chains": c_s3, "has_inzone": st["has_inzone"]}


# --- Metric & Neural Diagnostics ---

def _prepare_metric_dir(data_root: str = "/kaggle/input") -> str:
    src_metric = Path(find("metric.py", data_root))
    dst_dir = Path("/tmp/rogii_metric_p3d")
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_metric, dst_dir / "metric.py")
    src_so = src_metric.parent / "libmetric_native.so"
    dst_so = dst_dir / "libmetric_native.so"
    if src_so.is_file():
        shutil.copy2(src_so, dst_so)
        return str(dst_dir)
    src_rs = src_metric.parent / "metric_native.rs"
    if not src_rs.is_file():
        try:
            src_rs = Path(find("metric_native.rs", data_root))
        except FileNotFoundError:
            src_rs = None
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo" / "bin" / "rustc")
    if src_rs is not None and src_rs.is_file() and Path(rustc).is_file():
        res = subprocess.run([rustc, "--crate-type", "cdylib", "-C", "opt-level=3", str(src_rs), "-o", str(dst_so)], check=False)
        if res.returncode == 0 and dst_so.is_file():
            print(f"Compiled native Rust metric -> {dst_so}", flush=True)
    return str(dst_dir)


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


def _sample_gt_diag_sets(
    gt_curves: list,
    z_arr: np.ndarray,
    H: int,
    W: int,
    step_px: float = 8.0,
    max_pts: int = 2400,
) -> dict[str, tuple]:
    """Sample isolated, near-saddle [1.5..6px], overlap <=2px, inside-zone, and outside-zone GT points."""
    per_curve = []
    for c in gt_curves:
        bufs = []
        for arr in _split_parts_np(c):
            diffs = arr[1:] - arr[:-1]
            sl = np.hypot(diffs[:, 0], diffs[:, 1])
            s_arr = np.concatenate([[0.0], np.cumsum(sl)])
            for si, L in enumerate(sl.tolist()):
                if L < 1e-6:
                    continue
                s_mid = 0.5 * float(s_arr[si] + s_arr[si + 1])
                xa = float(np.interp(max(0.0, s_mid - 6.0), s_arr, arr[:, 0]))
                ya = float(np.interp(max(0.0, s_mid - 6.0), s_arr, arr[:, 1]))
                xb = float(np.interp(min(float(s_arr[-1]), s_mid + 6.0), s_arr, arr[:, 0]))
                yb = float(np.interp(min(float(s_arr[-1]), s_mid + 6.0), s_arr, arr[:, 1]))
                dx_m, dy_m = xb - xa, yb - ya
                Lm = math.hypot(dx_m, dy_m)
                if Lm < 1e-6:
                    continue
                if dy_m < 0.0:
                    dx_m, dy_m = -dx_m, -dy_m
                if dy_m / Lm < 0.08:
                    continue
                n_s = max(2, int(np.ceil(L / step_px)) + 1)
                xs_s = np.linspace(arr[si, 0], arr[si + 1, 0], n_s)
                ys_s = np.linspace(arr[si, 1], arr[si + 1, 1], n_s)
                in_z = (
                    (xs_s[:, None] >= z_arr[:, 0][None, :]) & (xs_s[:, None] <= z_arr[:, 2][None, :])
                    & (ys_s[:, None] >= z_arr[:, 1][None, :]) & (ys_s[:, None] <= z_arr[:, 3][None, :])
                ).any(axis=1)
                if in_z.any():
                    k = int(in_z.sum())
                    bufs.append(np.column_stack([xs_s[in_z], ys_s[in_z], np.full(k, dx_m / Lm), np.full(k, dy_m / Lm)]))
        if bufs:
            per_curve.append(np.vstack(bufs))

    def _cap(arr_xy_uv):
        if len(arr_xy_uv) > max_pts:
            idx = np.linspace(0, len(arr_xy_uv) - 1, max_pts).astype(np.int64)
            return arr_xy_uv[idx]
        return arr_xy_uv

    if not per_curve:
        e = np.zeros((0, 4), dtype=np.float64)
        iso_cat, near_cat, ov_cat = e, e, e
    else:
        trees = [cKDTree(a[:, :2]) for a in per_curve]
        iso_l, near_l, ov_l = [], [], []
        for i, a in enumerate(per_curve):
            d_min = np.full(len(a), 1e9, dtype=np.float64)
            for j, tr in enumerate(trees):
                if i != j:
                    d_min = np.minimum(d_min, tr.query(a[:, :2], k=1)[0])
            m_iso = d_min > 6.0
            m_near = (d_min >= 1.5) & (d_min <= 6.0)
            m_ov = d_min <= 2.0
            if m_iso.any():
                iso_l.append(a[m_iso])
            if m_near.any():
                near_l.append(a[m_near])
            if m_ov.any():
                ov_l.append(a[m_ov])
        iso_cat = _cap(np.vstack(iso_l)) if iso_l else np.zeros((0, 4), dtype=np.float64)
        near_cat = _cap(np.vstack(near_l)) if near_l else np.zeros((0, 4), dtype=np.float64)
        ov_cat = _cap(np.vstack(ov_l)) if ov_l else np.zeros((0, 4), dtype=np.float64)

    # Sample coarse canvas grid outside & inside zone boxes for in_zone_prob diagnostic
    gy_g = np.linspace(16, max(16, H - 17), min(40, max(1, H // 64)), dtype=np.float64)
    gx_g = np.linspace(16, max(16, W - 17), min(32, max(1, W // 64)), dtype=np.float64)
    gxx, gyy = np.meshgrid(gx_g, gy_g)
    pts_g = np.column_stack([gxx.ravel(), gyy.ravel()])
    in_z_g = (
        (pts_g[:, 0:1] >= z_arr[:, 0][None, :]) & (pts_g[:, 0:1] <= z_arr[:, 2][None, :])
        & (pts_g[:, 1:2] >= z_arr[:, 1][None, :]) & (pts_g[:, 1:2] <= z_arr[:, 3][None, :])
    ).any(axis=1)
    iz_in_xy = pts_g[in_z_g] if in_z_g.any() else np.zeros((0, 2), dtype=np.float64)
    iz_out_xy = pts_g[~in_z_g] if (~in_z_g).any() else np.zeros((0, 2), dtype=np.float64)

    def _pack_sorted(arr2d):
        if len(arr2d) == 0:
            return None
        sy = np.argsort(arr2d[:, 1])
        s = arr2d[sy]
        return (s, s[:, 1])

    return {
        "iso": _pack_sorted(iso_cat),
        "near": _pack_sorted(near_cat),
        "ov": _pack_sorted(ov_cat),
        "iz_in": _pack_sorted(iz_in_xy),
        "iz_out": _pack_sorted(iz_out_xy),
    }


def _sigmoid_np(arr: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -20.0, 20.0)))


def _predict_well_phase3d(
    img_p: str,
    v1_net,
    v2_net,
    dev: str,
    tile_batch: int,
    gt_curves_str: str,
    gt_zone_str: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    import torch

    with Image.open(img_p) as im:
        img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    H, W, _ = img.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)

    gt_curves = json.loads(gt_curves_str)
    z_ok = isinstance(gt_zone_str, str) and bool(gt_zone_str.strip())
    z_arr = np.asarray(json.loads(gt_zone_str), dtype=np.float64) if z_ok else np.array([[0.0, 0.0, float(W), float(H)]])
    if z_arr.ndim != 2 or len(z_arr) == 0:
        z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)

    diag_sets = _sample_gt_diag_sets(gt_curves, z_arr, H, W)
    diag_bufs: dict[str, list[np.ndarray]] = defaultdict(list)

    acc = MultiMapStripAccumulator(H, W, n_maps=len(MAP_NAMES), ov=OVERLAP, th=CORE_H, ramp_px=RAMP_PX)
    ys = list(range(0, H, CORE_H))
    xs = list(range(0, W, CORE_W))

    def _query_core(pack, y_c: int, x_c: int, hh_c: int, ww_c: int):
        if pack is None:
            return None
        arr_s, ys_s = pack
        lo_i = int(np.searchsorted(ys_s, float(y_c), "left"))
        hi_i = int(np.searchsorted(ys_s, float(y_c + hh_c) - 1e-4, "right"))
        if hi_i <= lo_i:
            return None
        sub = arr_s[lo_i:hi_i]
        m = (sub[:, 0] >= float(x_c)) & (sub[:, 0] < float(x_c + ww_c) - 1e-4)
        return sub[m] if m.any() else None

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
                    o1_1 = v1_net(t)[:, 0].float()
                    o1_vf = v1_net(t_vf)[:, 0].float()
                    o2_1 = v2_net(t).float()
                    o2_vf = v2_net(t_vf).float()

                o1_1_np = o1_1.cpu().numpy()
                o1_vf_np = o1_vf.cpu().numpy()
                o2_1_np = o2_1.cpu().numpy()
                o2_vf_np = o2_vf.cpu().numpy()

                for j, (xi, x, y0, x0, hh, ww) in enumerate(meta):
                    stacked, aux = fuse_vflip_tile_logits(
                        o1_1_np[j, :hh, :ww],
                        o1_vf_np[j, :hh, :ww],
                        o2_1_np[j, :, :hh, :ww],
                        o2_vf_np[j, :, :hh, :ww],
                    )
                    acc.add_tile(
                        y0, x0, stacked,
                        top_ramp=(yi > 0), bot_ramp=(yi + 1 < len(ys)),
                        left_ramp=(xi > 0), right_ramp=(xi + 1 < len(xs)),
                    )

                    hh_c, ww_c = min(CORE_H, H - y), min(CORE_W, W - x)
                    sub_iso = _query_core(diag_sets["iso"], y, x, hh_c, ww_c)
                    if sub_iso is not None:
                        py = np.clip(np.rint(sub_iso[:, 1] - y0).astype(np.int32), 0, hh - 1)
                        px = np.clip(np.rint(sub_iso[:, 0] - x0).astype(np.int32), 0, ww - 1)
                        diag_bufs["c10_iso_gt"].append(_sigmoid_np(aux["l2_c10"][py, px]).astype(np.float32))
                        diag_bufs["c15_iso_gt"].append(_sigmoid_np(aux["l2_c15"][py, px]).astype(np.float32))
                        diag_bufs["val_iso_gt"].append(_sigmoid_np(aux["l2_val"][py, px]).astype(np.float32))
                        diag_bufs["m2_iso_gt"].append(_sigmoid_np(aux["l2_m2"][py, px]).astype(np.float32))
                        ulx, uly = aux["ulx"][py, px], aux["uly"][py, px]
                        urx, ury = aux["urx"][py, px], aux["ury"][py, px]
                        ax = 0.5 * (ulx / np.maximum(np.hypot(ulx, uly), 1e-6) + urx / np.maximum(np.hypot(urx, ury), 1e-6))
                        ay = 0.5 * (uly / np.maximum(np.hypot(ulx, uly), 1e-6) + ury / np.maximum(np.hypot(urx, ury), 1e-6))
                        anrm = np.maximum(np.hypot(ax, ay), 1e-6)
                        dot = np.clip((ax / anrm) * sub_iso[:, 2] + (ay / anrm) * sub_iso[:, 3], -1.0, 1.0)
                        diag_bufs["tan_deg_iso_gt"].append(np.degrees(np.arccos(dot)).astype(np.float32))

                    sub_near = _query_core(diag_sets["near"], y, x, hh_c, ww_c)
                    if sub_near is not None:
                        py = np.clip(np.rint(sub_near[:, 1] - y0).astype(np.int32), 0, hh - 1)
                        px = np.clip(np.rint(sub_near[:, 0] - x0).astype(np.int32), 0, ww - 1)
                        diag_bufs["val_near_gt"].append(_sigmoid_np(aux["l2_val"][py, px]).astype(np.float32))

                    sub_ov = _query_core(diag_sets["ov"], y, x, hh_c, ww_c)
                    if sub_ov is not None:
                        py = np.clip(np.rint(sub_ov[:, 1] - y0).astype(np.int32), 0, hh - 1)
                        px = np.clip(np.rint(sub_ov[:, 0] - x0).astype(np.int32), 0, ww - 1)
                        diag_bufs["m2_overlap_gt"].append(_sigmoid_np(aux["l2_m2"][py, px]).astype(np.float32))

                    for k_iz, dk in (("iz_in", "iz_in_gt"), ("iz_out", "iz_out_gt")):
                        sub_z = _query_core(diag_sets[k_iz], y, x, hh_c, ww_c)
                        if sub_z is not None:
                            py = np.clip(np.rint(sub_z[:, 1] - y0).astype(np.int32), 0, hh - 1)
                            px = np.clip(np.rint(sub_z[:, 0] - x0).astype(np.int32), 0, ww - 1)
                            diag_bufs[dk].append(_sigmoid_np(aux["l2_iz"][py, px]).astype(np.float32))

            acc.flush_up_to(y + CORE_H - OVERLAP if yi + 1 < len(ys) else H)

    probs = acc.finish()
    del img
    out_maps = {nm: probs[idx] for idx, nm in enumerate(MAP_NAMES)}
    diag = {
        k: (np.concatenate(diag_bufs[k]) if diag_bufs[k] else np.zeros(0, dtype=np.float32))
        for k in ("c10_iso_gt", "c15_iso_gt", "val_iso_gt", "val_near_gt", "m2_iso_gt", "m2_overlap_gt", "iz_in_gt", "iz_out_gt", "tan_deg_iso_gt")
    }
    return out_maps, diag


def _eval_phase3d_worker(item: tuple) -> dict:
    wid, img_p, gt_c, gt_z, prob_paths = item
    img = None
    try:
        with Image.open(img_p) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        H, W = img.shape[:2]
        z_ok = isinstance(gt_z, str) and bool(gt_z.strip())
        sol_1 = pd.DataFrame({
            "id": [wid],
            "curves": [gt_c],
            "zone": [gt_z if z_ok else json.dumps([[0.0, 0.0, float(W), float(H)]])],
            "Usage": ["Public"],
        })

        scores_by_stage: dict[str, dict[float, tuple[float, float, float, float] | None]] = {sk: {} for sk in STAGE_ORDER}
        timings_ms: dict[str, float] = {}
        n_curves_ref: dict[str, int] = {}

        def _score_list(sk: str, scored_list: list, slot_pack: bool = False):
            for cf in CAND_CONFS:
                t_p = time.perf_counter()
                curves_cf = format_curves_at_conf(scored_list, cf, linear_rank=True)
                if slot_pack and curves_cf:
                    curves_cf, _ = slice_and_pack_window_slots(curves_cf, eps_y=0.6, round_decimals=0)
                if cf == REF_CONF:
                    n_curves_ref[sk] = len(curves_cf)
                    if slot_pack:
                        timings_ms[sk] = timings_ms.get(sk, 0.0) + (time.perf_counter() - t_p) * 1000.0
                scores_by_stage[sk][cf] = _score_one(sol_1, wid, curves_cf)

        def _load_and_unlink(key: str) -> np.ndarray:
            p_m = prob_paths.pop(key, "")
            arr = np.load(p_m)
            if p_m and os.path.exists(p_m):
                try:
                    os.remove(p_m)
                except OSError:
                    pass
            return arr

        # D0..D2: single-map baseline stages (unlink & free each map immediately)
        for sk, mk, hi, lo in (
            ("D0_v1_c4b_ref", "v1_ref", 0.65, 0.42),
            ("D1_v2_c15_c4b", "v2_c15", 0.65, 0.42),
            ("D2_v2_c10_c4b", "v2_c10", 0.60, 0.36),
        ):
            p_arr = _load_and_unlink(mk)
            sc, meta = extract_c4b_scored(p_arr, image=img, hi_thr=hi, lo_thr=lo)
            timings_ms[sk] = float(meta["elapsed_ms"])
            del p_arr, meta
            _score_list(sk, sc, slot_pack=False)
            del sc

        # D3 + D5 + D6 sharing `ens_c15` (plus `valley_u8` and `in_zone_u8`)
        ens_c15 = _load_and_unlink("ens_c15")
        sc_d3, meta_d3 = extract_c4b_scored(ens_c15, image=img, hi_thr=0.65, lo_thr=0.42)
        timings_ms["D3_ens_c15_c4b"] = float(meta_d3["elapsed_ms"])
        del meta_d3
        _score_list("D3_ens_c15_c4b", sc_d3, slot_pack=False)
        del sc_d3

        valley_u8 = _load_and_unlink("valley_u8")
        in_zone_u8 = _load_and_unlink("in_zone_u8")

        sc_d5, meta_d5 = extract_c4b_scored(
            ens_c15, image=img, valley_u8=valley_u8, in_zone_u8=in_zone_u8,
            hi_thr=0.65, lo_thr=0.42, valley_alpha=0.45, min_in_zone=0.0,
        )
        del ens_c15
        timings_ms["D5_ens_c15_vsep"] = float(meta_d5["elapsed_ms"])
        _score_list("D5_ens_c15_vsep", sc_d5, slot_pack=False)
        del sc_d5

        t_iz = time.perf_counter()
        sc_d6 = chains_to_scored_tracks(meta_d5["chains"], min_in_zone=0.45, has_inzone=True)
        timings_ms["D6_ens_c15_vsep_iz"] = float(meta_d5["elapsed_ms"]) + (time.perf_counter() - t_iz) * 1000.0
        del meta_d5
        _score_list("D6_ens_c15_vsep_iz", sc_d6, slot_pack=False)
        del sc_d6
        gc.collect()

        # D4 + D7 + D8 sharing `ens_mix`
        ens_mix = _load_and_unlink("ens_mix")
        sc_d4, meta_d4 = extract_c4b_scored(ens_mix, image=img, hi_thr=0.63, lo_thr=0.40)
        timings_ms["D4_ens_mix_c4b"] = float(meta_d4["elapsed_ms"])
        del meta_d4
        _score_list("D4_ens_mix_c4b", sc_d4, slot_pack=False)
        del sc_d4

        sc_d7, meta_d7 = extract_c4b_scored(
            ens_mix, image=img, valley_u8=valley_u8, in_zone_u8=in_zone_u8,
            hi_thr=0.63, lo_thr=0.40, valley_alpha=0.45, min_in_zone=0.45,
        )
        d7_ms = float(meta_d7["elapsed_ms"])
        del ens_mix, valley_u8, in_zone_u8, meta_d7
        timings_ms["D7_ens_mix_vsep_iz"] = d7_ms
        timings_ms["D8_ens_mix_full_slot"] = d7_ms
        _score_list("D7_ens_mix_vsep_iz", sc_d7, slot_pack=False)
        _score_list("D8_ens_mix_full_slot", sc_d7, slot_pack=True)
        del sc_d7

        return {
            "wid": wid,
            "scores": scores_by_stage,
            "timings_ms": timings_ms,
            "n_curves_ref": n_curves_ref,
        }
    finally:
        if img is not None:
            del img
        for p_m in prob_paths.values():
            if p_m and os.path.exists(p_m):
                try:
                    os.remove(p_m)
                except OSError:
                    pass
        gc.collect()


def run_phase3d_eval(
    out_report_path: str | Path = "/kaggle/working/phase3d_v2_ensemble_dev280_report.txt",
    out_summary_path: str | Path = "/kaggle/working/phase3d_v2_ensemble_dev280_summary.json",
    data_root: str | Path = "/kaggle/input",
    v1_weights: str | Path | None = None,
    v2_weights: str | Path | None = None,
    tmp_prob_dir: str | Path = TMP_PROB_DIR,
    cpu_workers: int = 2,
    max_inflight: int = 3,
    tile_batch: int = TILE_BATCH,
    limit: int = 0,
) -> dict:
    import torch

    t0 = time.time()
    data_root_str = str(data_root)
    tmp_prob_str = str(tmp_prob_dir)
    n_cpu = max(1, int(cpu_workers))
    inflight_lim = max(int(max_inflight), n_cpu)
    batch_sz = max(1, int(tile_batch))

    metric_dir = _prepare_metric_dir(data_root_str)
    b12_csv = find("train_curves_b12.csv", data_root_str)
    b12_img = find("train_images_b12", data_root_str)

    v1_path = Path(v1_weights) if v1_weights else Path(find("resnet34d_b01_b10_ema.pt", data_root_str))
    v1_sha = sha256_file(v1_path)
    assert v1_sha.startswith(EXPECTED_V1_SHA_PREFIX), f"v1 SHA mismatch: {v1_sha}"

    v2_path = Path(v2_weights) if v2_weights else Path(find("convnext_tiny_v2_b01_b10_ema.pt", data_root_str))
    v2_sha = sha256_file(v2_path)
    assert v2_sha.startswith(EXPECTED_V2_SHA_PREFIX), f"v2 SHA mismatch: {v2_sha}"

    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    seen80, fresh200, dev280, holdout135 = split_b12_cohorts(sol_full, seed=SEED)
    if len(sol_full) == 415:
        assert len(dev280) == 280 and len(holdout135) == 135
    assert set(dev280["id"].astype(str)).isdisjoint(set(holdout135["id"].astype(str))), "dev280/holdout135 overlap!"
    dev280_run = dev280.head(int(limit)).reset_index(drop=True) if limit and int(limit) > 0 else dev280

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    eval_devs = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    if n_gpus > 0:
        torch.backends.cudnn.benchmark = True

    ck1 = torch.load(v1_path, map_location="cpu", weights_only=False)
    assert isinstance(ck1, dict) and ck1.get("is_ema", True) is True, "Expected v1 EMA weights!"
    base_v1 = build_resnet34d_unet(pretrained=False)
    base_v1.load_state_dict(ck1["model"] if "model" in ck1 else ck1)
    base_v1.eval()
    v1_nets = [copy.deepcopy(base_v1).to(d).eval() for d in eval_devs]
    del base_v1, ck1

    ck2 = torch.load(v2_path, map_location="cpu", weights_only=False)
    assert isinstance(ck2, dict) and ck2.get("is_ema", True) is True, "Expected v2 EMA weights!"
    base_v2 = build_convnext_v2_unet(pretrained=False)
    base_v2.load_state_dict(ck2["model"] if "model" in ck2 else ck2)
    base_v2.eval()
    v2_nets = [copy.deepcopy(base_v2).to(d).eval() for d in eval_devs]
    del base_v2, ck2
    gc.collect()
    print(
        f"Loaded v1 ({v1_path.name}, sha={v1_sha[:12]}) & v2 ({v2_path.name}, sha={v2_sha[:12]}) "
        f"across {eval_devs} | dev280_run={len(dev280_run)} (holdout135 locked={len(holdout135)}) | "
        f"cpu_workers={n_cpu}, inflight={inflight_lim}, tile_batch={batch_sz}",
        flush=True,
    )

    Path(tmp_prob_str).mkdir(parents=True, exist_ok=True)
    raw_rows = [
        (str(r.id), os.path.join(b12_img, f"{r.id}.tif"), r.curves, getattr(r, "zone", ""))
        for r in dev280_run.itertuples(index=False)
    ]
    lpt_rows = sort_rows_lpt(raw_rows)
    work_q: queue.Queue = queue.Queue()
    for row in lpt_rows:
        work_q.put(row)

    cpu_pool = mp.get_context("spawn").Pool(processes=n_cpu, maxtasksperchild=4, initializer=_init_eval_worker, initargs=(metric_dir,))
    sem = threading.Semaphore(inflight_lim)
    lock = threading.Lock()
    worker_results: list[dict] = []
    diags_all: dict[str, list[np.ndarray]] = defaultdict(list)
    errors: list[BaseException] = []
    done_cnt = [0]

    def _gpu_driver(gi: int):
        while not errors:
            try:
                wid, img_p, gt_c, gt_z = work_q.get_nowait()
            except queue.Empty:
                break
            sem.acquire()
            try:
                out_maps, diag = _predict_well_phase3d(img_p, v1_nets[gi], v2_nets[gi], eval_devs[gi], batch_sz, gt_c, gt_z)
                p_paths = {}
                for mk in list(out_maps.keys()):
                    arr_m = out_maps.pop(mk)
                    p_m = f"{tmp_prob_str}/{wid}_{mk}.npy"
                    np.save(p_m, arr_m)
                    p_paths[mk] = p_m
                    del arr_m
                del out_maps
                gc.collect()
            except BaseException as exc:
                sem.release()
                with lock:
                    errors.append(exc)
                break
            with lock:
                for kd, vd in diag.items():
                    if len(vd) > 0:
                        diags_all[kd].append(vd)

            def _on_done(res):
                with lock:
                    worker_results.append(res)
                    done_cnt[0] += 1
                    c_done = done_cnt[0]
                sem.release()
                if c_done <= 5 or c_done % 25 == 0 or c_done == len(lpt_rows):
                    print(f"  Phase 3d {c_done}/{len(lpt_rows)} wells ({(time.time() - t0) / 60:.1f} min)", flush=True)

            def _on_err(exc):
                with lock:
                    errors.append(exc)
                sem.release()

            cpu_pool.apply_async(_eval_phase3d_worker, ((wid, img_p, gt_c, gt_z, p_paths),), callback=_on_done, error_callback=_on_err)

    try:
        threads = [threading.Thread(target=_gpu_driver, args=(gi,), daemon=True) for gi in range(len(eval_devs))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        cpu_pool.close()
        cpu_pool.join()
        if errors:
            raise errors[0]
    finally:
        shutil.rmtree(tmp_prob_str, ignore_errors=True)

    by_wid = {r["wid"]: r for r in worker_results}
    ordered_wids = [str(w) for w in dev280_run["id"] if str(w) in by_wid]
    half_a, half_b = compute_nested_split_ids(ordered_wids, seen80["id"].astype(str).tolist(), fresh200["id"].astype(str).tolist())
    rng = np.random.default_rng(SEED)

    def _boot(vals):
        arr = np.asarray(vals, dtype=np.float64)
        bm = arr[rng.integers(0, len(arr), size=(10_000, len(arr)))].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return float(arr.mean()), float(bm.std(ddof=1)), float(lo), float(hi)

    def _paired(ref_map, cand_map):
        keys = [w for w in ordered_wids if ref_map.get(w) is not None and cand_map.get(w) is not None]
        diffs = np.array([cand_map[w] - ref_map[w] for w in keys], dtype=np.float64)
        bd = diffs[rng.integers(0, len(keys), size=(10_000, len(keys)))].mean(axis=1)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        return len(keys), float(np.mean([ref_map[w] for w in keys])), float(np.mean([cand_map[w] for w in keys])), float(diffs.mean()), float(bd.std(ddof=1)), float(lo), float(hi), float((bd > 0).mean())

    nested_pw: dict[str, dict[str, float | None]] = {}
    nested_det: dict[str, tuple] = {}
    fixed_pw: dict[str, dict[str, float | None]] = {}
    summary_rows: dict[str, dict] = {}
    diag_summary: dict[str, dict] = {}

    for sk in STAGE_ORDER:
        grid = {cf: {w: (by_wid[w]["scores"][sk][cf][0] if by_wid[w]["scores"][sk][cf] is not None else None) for w in ordered_wids} for cf in CAND_CONFS}
        pool_a = [w for w in half_a if grid[REF_CONF].get(w) is not None] or ordered_wids
        pool_b = [w for w in half_b if grid[REF_CONF].get(w) is not None] or ordered_wids
        best_b = max(CAND_CONFS, key=lambda c: np.mean([grid[c][w] for w in pool_a if grid[c][w] is not None]))
        best_a = max(CAND_CONFS, key=lambda c: np.mean([grid[c][w] for w in pool_b if grid[c][w] is not None]))
        best_f = max(CAND_CONFS, key=lambda c: np.mean([grid[c][w] for w in ordered_wids if grid[c][w] is not None]))
        nmap = {w: (grid[best_a][w] if w in half_a else grid[best_b][w]) for w in ordered_wids}
        ndet = np.array([by_wid[w]["scores"][sk][best_a if w in half_a else best_b] for w in ordered_wids if nmap[w] is not None], dtype=np.float64)
        nested_pw[sk] = nmap
        nested_det[sk] = (best_a, best_b, best_f, ndet)
        fixed_pw[sk] = grid[REF_CONF]

    lines: list[str] = [
        f"=== PHASE 3D `v2 convnext_tiny` + `1x v1 + 1x v2` EVAL ON `b12-dev280` "
        f"(n={len(ordered_wids)}, holdout135 locked, v1={v1_sha[:12]}, v2={v2_sha[:12]}, {(time.time() - t0)/60:.1f} min) ===",
        "\n=== 1. V2 MULTI-TASK NEURAL HEAD DIAGNOSTICS (`b12-dev280`) ===",
    ]
    for kd, lbl in (
        ("c10_iso_gt", "center_10 on iso GT"),
        ("c15_iso_gt", "center_15 on iso GT"),
        ("val_iso_gt", "valley_sep on iso GT"),
        ("val_near_gt", "valley_sep near [1.5..6px]"),
        ("m2_iso_gt", "mult2_prob on iso GT"),
        ("m2_overlap_gt", "mult2_prob on overlap<=2px"),
        ("iz_in_gt", "in_zone_prob inside zone"),
        ("iz_out_gt", "in_zone_prob outside zone"),
        ("tan_deg_iso_gt", "macro tangent err (deg)"),
    ):
        arr = np.concatenate(diags_all[kd]) if diags_all[kd] else np.zeros(0, dtype=np.float32)
        if len(arr) > 0:
            q10, q50, q90 = np.percentile(arr, [10.0, 50.0, 90.0])
            diag_summary[kd] = {"n": int(len(arr)), "mean": float(arr.mean()), "p10": float(q10), "p50": float(q50), "p90": float(q90)}
            lines.append(f"  {lbl:26s}: n={len(arr):8d} | mean={arr.mean():.4f} | p10={q10:.4f} | p50={q50:.4f} | p90={q90:.4f}")

    lines.append(f"\n=== 2. NESTED `[140->140]` SELECTION (`CAND_CONFS = {CAND_CONFS}`) ===")
    lines.append("stage                  | tag                  | curve_pq | boot_se | 95%_CI           | pairs/w | missed/w | spur/w | med_ms | p95_ms | med_nc | confs(A/B/F)")
    lines.append("-" * 146)
    for sk in STAGE_ORDER:
        best_a, best_b, best_f, arr = nested_det[sk]
        m, se, lo, hi = _boot(arr[:, 0])
        ts = np.array([by_wid[w]["timings_ms"][sk] for w in ordered_wids], dtype=np.float64)
        ncs = np.array([by_wid[w]["n_curves_ref"][sk] for w in ordered_wids], dtype=np.float64)
        med_ms, p95_ms, med_nc = float(np.median(ts)), float(np.percentile(ts, 95)), float(np.median(ncs))
        lines.append(
            f"{sk:22s} | [b12-dev280-nested]  | {m:8.4f} | {se:7.4f} | [{lo:.4f}, {hi:.4f}] | "
            f"{arr[:,1].mean():7.2f} | {arr[:,2].mean():8.2f} | {arr[:,3].mean():6.2f} | "
            f"{med_ms:6.1f} | {p95_ms:6.1f} | {med_nc:6.1f} | {best_a:.2f}/{best_b:.2f}/{best_f:.2f}"
        )
        summary_rows[sk] = {
            "nested_pq": m, "nested_se": se, "nested_ci": [lo, hi],
            "pairs": float(arr[:, 1].mean()), "missed": float(arr[:, 2].mean()), "spur": float(arr[:, 3].mean()),
            "for_A": best_a, "for_B": best_b, "full_conf": best_f,
            "med_ms": med_ms, "p95_ms": p95_ms, "med_nc_074": med_nc,
        }

    lines.append("\n=== 3. FROZEN `@ 0.74` COMPARISON VS `D0_v1_c4b_ref` ===")
    lines.append("stage                  | fixed_074 | boot_se | 95%_CI           | delta_vs_D0 | P(>0)  | nested_delta_vs_D0 | P_nest(>0)")
    lines.append("-" * 124)
    for sk in STAGE_ORDER:
        arr_f = np.array([by_wid[w]["scores"][sk][REF_CONF] for w in ordered_wids if by_wid[w]["scores"][sk][REF_CONF] is not None], dtype=np.float64)
        mf, sef, lof, hif = _boot(arr_f[:, 0])
        summary_rows[sk]["fixed_074"] = mf
        if sk == "D0_v1_c4b_ref":
            lines.append(f"{sk:22s} | {mf:9.4f} | {sef:7.4f} | [{lof:.4f}, {hif:.4f}] |     +0.0000 |      - |            +0.0000 |          -")
        else:
            _, _, _, df, _, _, _, pvf = _paired(fixed_pw["D0_v1_c4b_ref"], fixed_pw[sk])
            _, _, _, dn, _, _, _, pvn = _paired(nested_pw["D0_v1_c4b_ref"], nested_pw[sk])
            lines.append(f"{sk:22s} | {mf:9.4f} | {sef:7.4f} | [{lof:.4f}, {hif:.4f}] |     {df:+.4f} | {pvf:.4f} |            {dn:+.4f} |     {pvn:.4f}")
            summary_rows[sk]["fixed_delta_vs_D0"] = df
            summary_rows[sk]["fixed_P"] = pvf
            summary_rows[sk]["nested_delta_vs_D0"] = dn
            summary_rows[sk]["nested_P"] = pvn

    lines.append("\n=== 4. KEY ORTHOGONAL PAIRED BOOTSTRAP STEP DELTAS (`[b12-dev280-nested]`) ===")
    for lbl, rk, ck in (
        ("D1_v2_c15 vs D0_v1", "D0_v1_c4b_ref", "D1_v2_c15_c4b"),
        ("D2_v2_c10 vs D0_v1", "D0_v1_c4b_ref", "D2_v2_c10_c4b"),
        ("D3_ens_c15 vs D0_v1", "D0_v1_c4b_ref", "D3_ens_c15_c4b"),
        ("D3_ens_c15 vs D1_v2_c15", "D1_v2_c15_c4b", "D3_ens_c15_c4b"),
        ("D4_ens_mix vs D3_ens_c15", "D3_ens_c15_c4b", "D4_ens_mix_c4b"),
        ("D5_ens_c15_vsep vs D3", "D3_ens_c15_c4b", "D5_ens_c15_vsep"),
        ("D6_ens_c15_vsep_iz vs D5", "D5_ens_c15_vsep", "D6_ens_c15_vsep_iz"),
        ("D7_ens_mix_vsep_iz vs D4", "D4_ens_mix_c4b", "D7_ens_mix_vsep_iz"),
        ("D8_slot vs D7", "D7_ens_mix_vsep_iz", "D8_ens_mix_full_slot"),
        ("D8_slot vs D0_v1", "D0_v1_c4b_ref", "D8_ens_mix_full_slot"),
    ):
        n_p, rm, cm, d, se, lo, hi, pval = _paired(nested_pw[rk], nested_pw[ck])
        lines.append(f"  {lbl:27s} (n={n_p}): {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")

    out_txt = Path(out_report_path)
    out_json = Path(out_summary_path)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    summary_payload = {"diagnostics": diag_summary, "stages": summary_rows}
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln, flush=True)
    print(f"\nSaved -> {out_txt} and {out_json}", flush=True)
    return summary_payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 3d v2 + v1+v2 ensemble eval on b12-dev280")
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--v1-weights", default=None)
    ap.add_argument("--v2-weights", default=None)
    ap.add_argument("--out-dir", default="/kaggle/working")
    ap.add_argument("--out-report", default=None)
    ap.add_argument("--out-summary", default=None)
    ap.add_argument("--tmp-dir", default=TMP_PROB_DIR)
    ap.add_argument("--cpu-workers", type=int, default=2)
    ap.add_argument("--max-inflight", type=int, default=3)
    ap.add_argument("--tile-batch", type=int, default=TILE_BATCH)
    ap.add_argument("--limit", type=int, default=0)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_report = args.out_report or str(out_dir / "phase3d_v2_ensemble_dev280_report.txt")
    out_summary = args.out_summary or str(out_dir / "phase3d_v2_ensemble_dev280_summary.json")
    run_phase3d_eval(
        out_report_path=out_report,
        out_summary_path=out_summary,
        data_root=args.data_root,
        v1_weights=args.v1_weights,
        v2_weights=args.v2_weights,
        tmp_prob_dir=args.tmp_dir,
        cpu_workers=args.cpu_workers,
        max_inflight=args.max_inflight,
        tile_batch=args.tile_batch,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()

