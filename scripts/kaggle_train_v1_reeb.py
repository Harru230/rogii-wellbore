# Self-contained Kaggle GPU (`2x T4`) Phase 1 Unified Fast Training + Reeb v7 Evaluation & Submission
# Key fixes over `rogii-train-v1-resnet34d`:
#   1. 29x faster overflow-proof `build_crop_targets_f16` (Liang-Barsky segment clipping + direct `cv2.line` on c2/s2)
#   2. 4-thread async chunk prefetching overlapping CPU sampling with GPU training + `EMA(0.998)` + V/H/RGB augmentations
#   3. Finalized Reeb v7 (`stem1200 + widegap`) post-processing + 2x V-flip TTA + nested (40->40) `b12` eval + test sub.
from __future__ import annotations

from collections import deque
import copy
import gc
import json
import multiprocessing as mp
import os
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

Image.MAX_IMAGE_PIXELS = None

BACKBONE = "resnet34d"
CROP_H, CROP_W = 768, 1792
WELLS_PER_EPOCH = 1000
CROPS_PER_WELL, POS_CROPS = 6, 4
EPOCHS = 6
WELL_CHUNK = 16
VAL_LIMIT = 80
LR = 8e-4
WEIGHT_DECAY = 1e-3
EMA_DECAY = 0.998
SEED = 2026
MAX_TRAIN_S = 3.5 * 3600
MAX_TOTAL_S = 10.5 * 3600

MIN_LINK, MIN_TRACK, MAX_CURVES, MAX_POINTS = 20, 100, 300, 4_800_000
GAP_MAX, COL_MAX, INF = 1500, 110, 1e6

# Tunable Reeb parameters (`rogii-b12-reeb-v7` winner: stem1200 + widegap)
REEB_MAX_STEM_H = 1200
REEB_MAX_SUPER_H = 1500
REEB_MAX_HOPS = 8
REEB_MAX_SUPER_DEG = 28
REEB_RESIDUAL_CAPS = True
REEB_GAP_MAX = 2500.0
REEB_GAP_DX_BASE = 20.0
REEB_GAP_DX_SLOPE = 0.08
USE_VFLIP_TTA = True

MASK_CONFIGS = [
    (0.36, 0.20, False),  # a-priori baseline hysteresis (~6px wide)
    (0.45, 0.28, False),  # medium hysteresis (~4.5px)
    (0.52, 0.36, False),  # tight hysteresis (~3.8px)
    (0.50, None, False),  # single threshold (~4.0px, no lo-contour fattening)
    (0.60, None, False),  # crisp single threshold (~3.2px, PNG-like thickness)
    (0.70, None, False),  # razor-crisp single threshold (~2.4px)
]
CAND_CONFS = [0.32, 0.44, 0.56, 0.68, 0.78]


def find(name, root="/kaggle/input"):
    for dp, dns, fns in os.walk(root):
        if name in dns or name in fns:
            return os.path.join(dp, name)
    raise FileNotFoundError(name)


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


def _safe_randint(rng, lo, hi):
    return int(lo) if hi <= lo else int(rng.integers(lo, hi))


def split_parts(c):
    parts, buf = [], []
    for pt in c:
        if pt is None:
            if len(buf) >= 2:
                parts.append(np.asarray(buf, dtype=np.float64))
            buf = []
        else:
            buf.append(pt)
    if len(buf) >= 2:
        parts.append(np.asarray(buf, dtype=np.float64))
    return parts


def _clip_seg_to_box(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Liang-Barsky segment clipping preventing int16/int32 OpenCV overflow on tall wells."""
    dx = bx - ax
    dy = by - ay
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, ax - xmin), (dx, xmax - ax), (-dy, ay - ymin), (dy, ymax - ay)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
        else:
            t = q / p
            if p < 0.0:
                if t > t1:
                    return None
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return None
                if t < t1:
                    t1 = t
    return (
        (int(round(ax + t0 * dx)), int(round(ay + t0 * dy))),
        (int(round(ax + t1 * dx)), int(round(ay + t1 * dy))),
    )


def build_crop_targets_f16(parsed_curves, z_arr, x0, y0, crop_w=CROP_W, crop_h=CROP_H, sigma_c=1.5, sigma_j=2.5):
    zone_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    for zx0, zy0, zx1, zy1 in z_arr:
        ix0, iy0 = max(0, int(np.floor(zx0 - x0))), max(0, int(np.floor(zy0 - y0)))
        ix1, iy1 = min(crop_w, int(np.ceil(zx1 - x0))), min(crop_h, int(np.ceil(zy1 - y0)))
        if ix1 > ix0 and iy1 > iy0:
            zone_mask[iy0:iy1, ix0:ix1] = 1

    raw_1px = np.zeros((crop_h, crop_w), dtype=np.uint8)
    junc_count = np.zeros((crop_h, crop_w), dtype=np.uint16)
    touched_j = np.zeros((crop_h, crop_w), dtype=np.uint8)
    c2 = np.zeros((crop_h, crop_w), dtype=np.float32)
    s2 = np.zeros((crop_h, crop_w), dtype=np.float32)

    x_lo, x_hi = float(x0) - 16.0, float(x0 + crop_w) + 16.0
    y_lo, y_hi = float(y0) - 16.0, float(y0 + crop_h) + 16.0
    bx_max, by_max = float(crop_w + 8), float(crop_h + 8)

    for parts in parsed_curves:
        touched_j.fill(0)
        has_any = False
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
            idxs = np.flatnonzero(in_box)
            if len(idxs) == 0:
                continue
            diffs = p1 - p0
            norms = np.hypot(diffs[:, 0], diffs[:, 1])
            for s_idx in idxs.tolist():
                nrm = float(norms[s_idx])
                if nrm < 1e-6:
                    continue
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
                cv2.line(raw_1px, pa, pb, 1, thickness=1, lineType=cv2.LINE_8)
                cv2.line(touched_j, pa, pb, 1, thickness=5, lineType=cv2.LINE_8)
                has_any = True
                ux, uy = float(diffs[s_idx, 0] / nrm), float(diffs[s_idx, 1] / nrm)
                cv2.line(c2, pa, pb, float(ux * ux - uy * uy), thickness=4, lineType=cv2.LINE_8)
                cv2.line(s2, pa, pb, float(2.0 * ux * uy), thickness=4, lineType=cv2.LINE_8)
        if has_any:
            junc_count += touched_j

    zf = zone_mask.astype(np.float32)
    if raw_1px.any():
        dc = cv2.distanceTransform(1 - raw_1px, cv2.DIST_L2, 5)
        cm = (np.exp(-0.5 * (dc / sigma_c) ** 2) * (dc <= 3.5 * sigma_c)).astype(np.float32) * zf
    else:
        cm = np.zeros((crop_h, crop_w), dtype=np.float32)

    js = (junc_count >= 2).astype(np.uint8)
    if js.any():
        dj = cv2.distanceTransform(1 - js, cv2.DIST_L2, 5)
        jm = (np.exp(-0.5 * (dj / sigma_j) ** 2) * (dj <= 3.0 * sigma_j)).astype(np.float32) * zf
    else:
        jm = np.zeros((crop_h, crop_w), dtype=np.float32)

    invalid = (junc_count >= 2) | (zone_mask == 0)
    c2[invalid] = 0.0
    s2[invalid] = 0.0
    return np.stack([cm, jm, c2, s2], axis=0).astype(np.float16), zone_mask[None, :, :]


def worker_sample_well(args):
    img_path, curves_str, zone_str, wid, ep_seed = args
    rng = np.random.default_rng((zlib.crc32(wid.encode("utf-8")) + ep_seed * 1_000_003) & 0xFFFFFFFF)
    img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    H, W = img.shape[:2]
    parsed_curves = [split_parts(c) for c in json.loads(curves_str)]
    z_arr = np.asarray(json.loads(zone_str), dtype=np.float64)
    if z_arr.ndim != 2 or len(z_arr) == 0:
        z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    all_pts = [p for parts in parsed_curves for p in parts]
    pts_cat = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 2))

    xs = np.full((CROPS_PER_WELL, CROP_H, CROP_W, 4), 255, dtype=np.uint8)
    tg = np.zeros((CROPS_PER_WELL, 4, CROP_H, CROP_W), dtype=np.float16)
    zm = np.zeros((CROPS_PER_WELL, 1, CROP_H, CROP_W), dtype=np.uint8)
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)

    for k in range(CROPS_PER_WELL):
        if k < POS_CROPS and len(pts_cat) > 0:
            pt = pts_cat[rng.integers(len(pts_cat))]
            off_x = _safe_randint(rng, 64, max(65, CROP_W - 64))
            off_y = _safe_randint(rng, 64, max(65, CROP_H - 64))
            x0 = int(pt[0]) - off_x if W > CROP_W else 0
            y0 = int(pt[1]) - off_y if H > CROP_H else 0
        else:
            zr = z_arr[rng.integers(len(z_arr))]
            if W > CROP_W:
                lo_x = max(0, min(int(zr[0]) - 32, W - CROP_W))
                hi_x = max(lo_x + 1, min(W - CROP_W + 1, max(1, int(zr[2]))))
                x0 = _safe_randint(rng, lo_x, hi_x)
            else:
                x0 = 0
            if H > CROP_H:
                lo_y = max(0, min(int(zr[1]), H - CROP_H))
                hi_y = max(lo_y + 1, min(H - CROP_H + 1, max(1, int(zr[3]))))
                y0 = _safe_randint(rng, lo_y, hi_y)
            else:
                y0 = 0
        x0 = max(0, min(x0, max(0, W - CROP_W)))
        y0 = max(0, min(y0, max(0, H - CROP_H)))
        hh, ww = min(CROP_H, H - y0), min(CROP_W, W - x0)
        xs[k, :hh, :ww, :3] = img[y0:y0 + hh, x0:x0 + ww]
        xs[k, :, :ww, 3] = gx_lut[x0:x0 + ww][None, :]
        tg[k], zm[k] = build_crop_targets_f16(parsed_curves, z_arr, x0, y0)
    del img
    return xs, tg, zm


def build_resnet34d_unet(pretrained: bool = True):
    """Lazy-imported FullRes `resnet34d` UNet matching `scripts/kaggle_train_v1.py` weights verbatim."""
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
        def __init__(self, backbone="resnet34d", is_pretrained=True):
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


# --- Official Baseline Reference Extractor from Prob Map ---

def baseline_from_prob(prob_u8: np.ndarray, image: np.ndarray | None = None, pixel_thresh: float = 0.32) -> list:
    H, W = prob_u8.shape
    fg = prob_u8 >= int(round(pixel_thresh * 255))
    row_any = fg.any(axis=1)
    if not row_any.any():
        return []
    r_idx = np.flatnonzero(row_any)
    y0, y1 = max(0, int(r_idx[0]) - 2), min(H, int(r_idx[-1]) + 3)
    c_idx = np.flatnonzero(fg[y0:y1].any(axis=0))
    x0, x1 = max(0, int(c_idx[0]) - 2), min(W, int(c_idx[-1]) + 3)
    sk = skeletonize(fg[y0:y1, x0:x1])
    del fg
    ys, xs = np.nonzero(sk)
    del sk
    ys = (ys + y0).astype(np.int32)
    xs = (xs + x0).astype(np.int32)
    if len(ys) < MIN_LINK:
        return []
    key = ys.astype(np.int64) * W + xs
    n = len(key)
    edges = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H)
        nk = key[ok] + dy * W + dx
        pos = np.searchsorted(key, nk)
        pos[pos >= n] = n - 1
        hit = key[pos] == nk
        edges.append((np.flatnonzero(ok)[hit], pos[hit]))
    if not any(len(e[0]) for e in edges):
        return []
    a = np.concatenate([e[0] for e in edges])
    b = np.concatenate([e[1] for e in edges])
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    ncomp, comp = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)
    nj = (deg[a] < 3) & (deg[b] < 3)
    _, chain = connected_components(coo_matrix((np.ones(nj.sum(), np.int8), (a[nj], b[nj])), shape=(n, n)), directed=False)
    order = np.argsort(chain, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(chain[order])) + 1)
    size = np.bincount(comp)
    parts = {}
    for g in groups:
        if len(g) < 3 or deg[g[0]] >= 3 or size[comp[g[0]]] < MIN_LINK:
            continue
        pts = approximate_polygon(np.column_stack([xs[g], ys[g]]).astype(float), 1.0)
        if len(pts) >= 2:
            parts.setdefault(int(comp[g[0]]), []).append(pts)
    comps = np.array(sorted(parts))
    if len(comps) == 0:
        return []
    root = {int(c): int(c) for c in comps}

    def find_root(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    if len(comps) > 1:
        o = np.argsort(comp, kind="stable")
        sc = comp[o]
        st = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
        en = np.r_[st[1:], n] - 1
        first = dict(zip(sc[st].tolist(), o[st].tolist()))
        last = dict(zip(sc[st].tolist(), o[en].tolist()))
        fi = np.array([first[int(c)] for c in comps])
        la = np.array([last[int(c)] for c in comps])
        ty, tx, by, bx = ys[fi].astype(float), xs[fi].astype(float), ys[la].astype(float), xs[la].astype(float)
        if image is not None:
            pix_rgb = image[ys, xs].astype(float)
            colour = np.stack([np.bincount(comp, weights=pix_rgb[:, k], minlength=ncomp) / np.maximum(size, 1) for k in range(3)], 1)[comps]
        else:
            colour = np.zeros((len(comps), 3), dtype=float)
        by_top = np.argsort(ty)
        tys = ty[by_top]
        cand = []
        for i in range(len(comps)):
            js = by_top[np.searchsorted(tys, by[i] - 15):np.searchsorted(tys, by[i] + GAP_MAX, side="right")]
            js = js[js != i]
            if len(js) == 0:
                continue
            gap = np.maximum(ty[js] - by[i], 0)
            dx = np.abs(tx[js] - bx[i])
            cd = np.linalg.norm(colour[js] - colour[i], axis=1)
            m = (dx <= 12 + 0.06 * gap) & (cd <= COL_MAX)
            cand += [(d + 0.05 * g_ + 0.3 * c, i, int(j)) for j, g_, d, c in zip(js[m], gap[m], dx[m], cd[m])]
        cand.sort()
        has_next, has_prev = set(), set()
        for _, i, j in cand:
            if i in has_next or j in has_prev:
                continue
            ri, rj = find_root(int(comps[i])), find_root(int(comps[j]))
            if ri == rj:
                continue
            root[ri] = rj
            has_next.add(i)
            has_prev.add(j)
    tracks = {}
    for c in comps:
        tracks.setdefault(find_root(int(c)), []).append(int(c))
    items = sorted([(sum(int(size[c]) for c in v), v) for v in tracks.values() if sum(int(size[c]) for c in v) >= MIN_TRACK], key=lambda t: -t[0])
    out, total_pts = [], 0
    for _, v in items[:MAX_CURVES]:
        cur, first_part = [], True
        for c in v:
            for p in parts[c]:
                if not first_part:
                    cur.append(None)
                first_part = False
                cur += np.rint(p).astype(int).tolist()
        cur = cap_part_length(cur)
        n_pts = sum(1 for pt in cur if pt is not None)
        if n_pts >= 2 and total_pts + n_pts <= MAX_POINTS:
            out.append(cur)
            total_pts += n_pts
    return out


# --- Embedded Finalized `src/tracker_reeb.py` ---

def _arc_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())


def _simplify_poly(pts: np.ndarray, dp_tol: float) -> np.ndarray:
    if len(pts) <= 2 or dp_tol <= 0.0:
        return pts
    simp = cv2.approxPolyDP(
        pts.astype(np.float32).reshape(-1, 1, 2),
        epsilon=float(dp_tol),
        closed=False,
    ).reshape(-1, 2).astype(np.float64)
    return simp if len(simp) >= 2 else pts[[0, -1]]


def _extract_runs(fg: np.ndarray, chunk_rows: int = 16384):
    row_any = fg.any(axis=1)
    if not row_any.any():
        empty_i = np.zeros(0, dtype=np.int32)
        return empty_i, empty_i, empty_i, np.zeros(1, dtype=np.int32), 0, 0
    r_idx = np.flatnonzero(row_any)
    y_min = int(r_idx[0])
    y_max = int(r_idx[-1]) + 1
    H_sub = y_max - y_min
    ry_chunks, x0_chunks, x1_chunks = [], [], []
    for y0 in range(y_min, y_max, chunk_rows):
        y1 = min(y_max, y0 + chunk_rows)
        sub = (fg[y0:y1] > 0).astype(np.uint8)
        padded = np.pad(sub, ((0, 0), (1, 1)), constant_values=0)
        ys_s, x0_s = np.nonzero(padded[:, 1:] > padded[:, :-1])
        _, x1_ex = np.nonzero(padded[:, 1:] < padded[:, :-1])
        if len(ys_s) > 0:
            ry_chunks.append((ys_s + y0).astype(np.int32))
            x0_chunks.append(x0_s.astype(np.int32))
            x1_chunks.append((x1_ex - 1).astype(np.int32))
    run_y = np.concatenate(ry_chunks) if len(ry_chunks) > 1 else (ry_chunks[0] if ry_chunks else np.zeros(0, dtype=np.int32))
    run_x0 = np.concatenate(x0_chunks) if len(x0_chunks) > 1 else (x0_chunks[0] if x0_chunks else np.zeros(0, dtype=np.int32))
    run_x1 = np.concatenate(x1_chunks) if len(x1_chunks) > 1 else (x1_chunks[0] if x1_chunks else np.zeros(0, dtype=np.int32))
    counts = np.bincount(run_y - y_min, minlength=H_sub) if len(run_y) > 0 else np.zeros(H_sub, dtype=np.int64)
    row_ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    return run_y, run_x0, run_x1, row_ptr, y_min, H_sub


def _build_overlap_dag(run_x0: np.ndarray, run_x1: np.ndarray, row_ptr: np.ndarray, H_sub: int):
    n_runs = len(run_x0)
    out_edges: list[list[int]] = [[] for _ in range(n_runs)]
    in_edges: list[list[int]] = [[] for _ in range(n_runs)]
    e_u: list[int] = []
    e_v: list[int] = []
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


def _runs_to_polyline_and_meta(runs, run_y, run_x0, run_x1, has_top_zone, has_bot_zone, vel_win, image):
    L = len(runs)
    ry = run_y[runs].astype(np.float64)
    rx0 = run_x0[runs].astype(np.float64)
    rx1 = run_x1[runs].astype(np.float64)
    rxm = 0.5 * (rx0 + rx1)
    rw = rx1 - rx0

    pts_list = []
    for k in range(L):
        xm_prev = rxm[k - 1] if k > 0 else rxm[0]
        xm_next = rxm[k + 1] if k + 1 < L else rxm[-1]
        if rw[k] <= 6.0 or (rw[k] <= 18.0 and abs(xm_next - xm_prev) <= 4.0):
            pts_list.append([rxm[k], ry[k]])
        else:
            if xm_prev <= xm_next:
                pts_list.append([rx0[k], ry[k]])
                pts_list.append([rx1[k], ry[k]])
            else:
                pts_list.append([rx1[k], ry[k]])
                pts_list.append([rx0[k], ry[k]])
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
            pix = []
            for r_id in sel_runs:
                y_r = int(run_y[r_id])
                x0_r, x1_r = int(run_x0[r_id]), int(run_x1[r_id])
                pix.append(image[y_r, x0_r + 1:x1_r] if x1_r - x0_r >= 2 else image[y_r, x0_r:x1_r + 1])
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
    n_zones = 0
    zone_of = np.full(n_runs, -1, dtype=np.int32)
    if len(j_nodes) > 0:
        j_edge = is_junc[eu_arr] & is_junc[ev_arr]
        ju, jv = eu_arr[j_edge], ev_arr[j_edge]
        j_adj = coo_matrix(
            (np.ones(2 * len(ju), dtype=np.int8), (np.concatenate([ju, jv]), np.concatenate([jv, ju]))),
            shape=(n_runs, n_runs),
        )
        _, raw_zc = connected_components(j_adj, directed=False)
        uniq_zc, z_comp = np.unique(raw_zc[j_nodes], return_inverse=True)
        n_zones = len(uniq_zc)
        zone_of[j_nodes] = z_comp.astype(np.int32)

    chains_runs, c_in_z, c_out_z = [], [], []
    z_in = [[] for _ in range(n_zones)]
    z_out = [[] for _ in range(n_zones)]
    visited = np.zeros(n_runs, dtype=bool)
    for r0 in range(n_runs):
        if is_junc[r0] or visited[r0]:
            continue
        if in_deg[r0] == 1 and not is_junc[in_edges[r0][0]]:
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


def hysteresis_mask(prob_u8: np.ndarray, hi_thr: float, lo_thr: float | None = None) -> np.ndarray:
    """Two-threshold hysteresis mask keeping 8-connected `>= lo_thr` components seeded by `>= hi_thr`."""
    hi_u8 = int(round(hi_thr * 255))
    hi_m = prob_u8 >= hi_u8
    if lo_thr is None or lo_thr >= hi_thr:
        return hi_m
    if not hi_m.any():
        return hi_m
    lo_u8 = int(round(lo_thr * 255))
    lo_m = prob_u8 >= lo_u8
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


def skeletonize_cropped(fg: np.ndarray, chunk_rows: int = 16384, pad: int = 16) -> np.ndarray:
    fg_b = fg if fg.dtype == bool else (fg > 0)
    row_any = fg_b.any(axis=1)
    if not row_any.any():
        return fg.astype(bool, copy=False)
    r_idx = np.flatnonzero(row_any)
    by0, by1 = int(r_idx[0]), int(r_idx[-1]) + 1
    c_idx = np.flatnonzero(fg_b[by0:by1].any(axis=0))
    bx0, bx1 = int(c_idx[0]), int(c_idx[-1]) + 1
    out = np.zeros(fg_b.shape, dtype=bool)
    for y0 in range(by0, by1, chunk_rows):
        y1 = min(by1, y0 + chunk_rows)
        py0 = max(by0, y0 - pad)
        py1 = min(by1, y1 + pad)
        sk = skeletonize(fg_b[py0:py1, bx0:bx1])
        out[y0:y1, bx0:bx1] = sk[y0 - py0 : y1 - py0]
    return out


def format_curves_at_conf(scored_list: list[tuple[float, float, list]], min_conf: float) -> list:
    out, total_pts = [], 0
    for conf, _, poly in scored_list:
        if conf < min_conf:
            continue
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
    run_y, run_x0, run_x1, row_ptr, y_min, H_sub = _extract_runs(fg)
    del fg
    n_runs = len(run_y)
    if n_runs < 10:
        return []

    in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr = _build_overlap_dag(run_x0, run_x1, row_ptr, H_sub)
    is_junc = (in_deg > 1) | (out_deg > 1)

    visited_init = np.zeros(n_runs, dtype=bool)
    for r0 in range(n_runs):
        if is_junc[r0] or visited_init[r0]:
            continue
        if in_deg[r0] == 1 and not is_junc[in_edges[r0][0]]:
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
        if top_junc and bot_junc and len(chain) <= absorb_h:
            is_junc[chain] = True
        elif (top_junc or bot_junc) and (in_deg[chain[0]] == 0 or out_deg[chain[-1]] == 0) and len(chain) <= stub_h:
            is_junc[chain] = True

    j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out = _build_zones_and_chains(
        is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr
    )

    if n_zones > 1 and max_stem_h > absorb_h:
        z_ymin = np.full(n_zones, 1 << 30, dtype=np.int32)
        z_ymax = np.full(n_zones, -1, dtype=np.int32)
        for r_id in j_nodes.tolist():
            z = int(zone_of[r_id])
            y_val = int(run_y[r_id])
            if y_val < z_ymin[z]:
                z_ymin[z] = y_val
            if y_val > z_ymax[z]:
                z_ymax[z] = y_val
        mult = [1] * len(chains_runs)
        f_in = [len(z_in[z]) for z in range(n_zones)]
        f_out = [len(z_out[z]) for z in range(n_zones)]
        for z_src in sorted(range(n_zones), key=lambda z: int(z_ymin[z])):
            while f_in[z_src] > f_out[z_src]:
                q = deque([(z_src, 0, [])])
                best_path = None
                visited_z = {z_src}
                while q:
                    z_cur, hops, path = q.popleft()
                    if hops >= max_hops:
                        continue
                    for cid in z_out[z_cur]:
                        if mult[cid] >= 4 or len(chains_runs[cid]) > max_stem_h:
                            continue
                        z_nxt = c_out_z[cid]
                        if z_nxt < 0 or z_nxt in visited_z:
                            continue
                        if int(z_ymax[z_nxt]) - int(z_ymin[z_src]) > max_super_zone_h:
                            continue
                        new_path = path + [cid]
                        if f_out[z_nxt] > f_in[z_nxt]:
                            best_path = (z_nxt, new_path)
                            break
                        visited_z.add(z_nxt)
                        q.append((z_nxt, hops + 1, new_path))
                    if best_path is not None:
                        break
                if best_path is None:
                    break
                z_dst, path_cids = best_path
                involved_zs = {z_src, z_dst} | {c_out_z[c] for c in path_cids if c_out_z[c] >= 0}
                ext_in = sum(1 for z in involved_zs for c in z_in[z] if c not in path_cids)
                ext_out = sum(1 for z in involved_zs for c in z_out[z] if c not in path_cids)
                if ext_in > max_super_deg or ext_out > max_super_deg:
                    break
                for cid in path_cids:
                    mult[cid] += 1
                f_out[z_src] += 1
                f_in[z_dst] += 1
        if any(m >= 2 for m in mult):
            for cid, m in enumerate(mult):
                if m >= 2:
                    is_junc[chains_runs[cid]] = True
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
            runs, run_y, run_x0, run_x1,
            has_top_zone=(in_z >= 0), has_bot_zone=(out_z >= 0),
            vel_win=vel_win, image=image,
        )
        if prob_u8 is not None:
            ym = run_y[runs]
            xm = (run_x0[runs] + run_x1[runs]) >> 1
            conf_sum = float(prob_u8[ym, xm].astype(np.float64).sum()) / 255.0
        else:
            conf_sum = float(len(runs))
        a_id = len(arcs)
        arcs.append({
            "pts": pts, "arc": _arc_length(pts),
            "vx_top": vx_t, "vx_bot": vx_b,
            "ang_top": float(np.arctan(vx_t)), "ang_bot": float(np.arctan(vx_b)),
            "col_top": col_t, "col_bot": col_b, "col_all": col_a,
            "conf_sum": conf_sum, "n_px": len(runs),
            "in_z": in_z, "out_z": out_z,
        })
        if out_z >= 0:
            zone_in.setdefault(out_z, []).append(a_id)
        if in_z >= 0:
            zone_out.setdefault(in_z, []).append(a_id)

    if not arcs:
        return []

    next_arc, prev_arc, same_side_caps = {}, {}, []
    for zid in range(n_zones):
        in_list, out_list = zone_in.get(zid, []), zone_out.get(zid, [])
        if len(in_list) == 2 and len(out_list) == 0:
            a0, a1 = in_list[0], in_list[1]
            dx_cap = abs(float(arcs[a0]["pts"][-1, 0] - arcs[a1]["pts"][-1, 0]))
            cd_cap = float(np.linalg.norm(arcs[a0]["col_bot"] - arcs[a1]["col_bot"]))
            if dx_cap <= 80.0 and (image is None or cd_cap <= 95.0):
                same_side_caps.append((zid, 0, a0, a1))
            continue
        if len(in_list) == 0 and len(out_list) == 2:
            b0, b1 = out_list[0], out_list[1]
            dx_cap = abs(float(arcs[b0]["pts"][0, 0] - arcs[b1]["pts"][0, 0]))
            cd_cap = float(np.linalg.norm(arcs[b0]["col_top"] - arcs[b1]["col_top"]))
            if dx_cap <= 80.0 and (image is None or cd_cap <= 95.0):
                same_side_caps.append((zid, 1, b0, b1))
            continue
        if not in_list or not out_list:
            continue

        ni, no = len(in_list), len(out_list)
        C = np.full((ni, no), INF, dtype=np.float64)
        for ii, a in enumerate(in_list):
            pa, vxa, anga, cola = arcs[a]["pts"][-1], arcs[a]["vx_bot"], arcs[a]["ang_bot"], arcs[a]["col_bot"]
            for jj, b in enumerate(out_list):
                if a == b:
                    continue
                pb = arcs[b]["pts"][0]
                dy_raw = float(pb[1] - pa[1])
                if dy_raw < -2.0:
                    continue
                dy = max(1.0, dy_raw)
                dx_raw = abs(float(pb[0] - pa[0]))
                col_diff = float(np.linalg.norm(cola - arcs[b]["col_top"])) if image is not None else 0.0
                if not (dx_raw <= max(200.0, 35.0 * dy) or (dx_raw <= 1600.0 and dy <= 35.0 and (image is None or col_diff <= 75.0))):
                    continue
                vxb, angb = arcs[b]["vx_top"], arcs[b]["ang_top"]
                dy_ext = min(dy, 6.0)
                err_f = min(abs(float(pb[0]) - (float(pa[0]) + vxa * dy_ext)), dx_raw)
                err_b = min(abs(float(pa[0]) - (float(pb[0]) - vxb * dy_ext)), dx_raw)
                pos_err = 0.5 * (err_f + err_b) / max(8.0, dy)
                ang_w = 1.4 * float(np.exp(-max(0.0, dy - 6.0) / 14.0))
                col_err = col_diff / 255.0 if image is not None else 0.0
                C[ii, jj] = ang_w * abs(anga - angb) + 0.55 * min(pos_err, 6.0) + (5.0 * col_err if image is not None else 0.0)

        slack = np.full((ni, ni), INF, dtype=np.float64)
        np.fill_diagonal(slack, max_zone_cost)
        ri, ci = linear_sum_assignment(np.hstack([C, slack]))
        for r_i, c_i in zip(ri.tolist(), ci.tolist()):
            if c_i < no and C[r_i, c_i] < max_zone_cost:
                next_arc[in_list[r_i]] = out_list[c_i]
                prev_arc[out_list[c_i]] = in_list[r_i]

        if enable_residual_caps:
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
                            if dx_c > 90.0:
                                continue
                            cd_c = float(np.linalg.norm(arcs[u0][col_key] - arcs[u1][col_key])) if image is not None else 0.0
                            if image is not None and cd_c > 95.0:
                                continue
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
                if len(cands) == 1:
                    r_id = cands[0]
                    x0_r, x1_r = float(run_x0[r_id]), float(run_x1[r_id])
                    out_p.append([0.5 * (x0_r + x1_r) if x1_r - x0_r <= 6.0 else min(max(x_lin, x0_r), x1_r), float(yr)])
                else:
                    best_x, best_d = x_lin, 1e18
                    for r_id in cands:
                        xc = min(max(x_lin, float(run_x0[r_id])), float(run_x1[r_id]))
                        d = abs(xc - x_lin)
                        if d < best_d:
                            best_d, best_x = d, xc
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
                if bp is not None:
                    pts_blocks.append(bp)
            pts_blocks.append(arcs[a_id]["pts"])
            col_blocks.append(arcs[a_id]["col_all"])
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
        if s0 < 0 or s1 < 0 or s0 == s1 or not (merged_alive[s0] and merged_alive[s1]):
            continue
        c0, c1 = super_curves[s0], super_curves[s1]
        if a0 not in (c0["head_arc"], c0["tail_arc"]) or a1 not in (c1["head_arc"], c1["tail_arc"]):
            continue
        a0_at_head = (c0["head_arc"] != c0["tail_arc"] and a0 == c0["head_arc"]) or (c0["head_arc"] == c0["tail_arc"] and is_top_cap == 1)
        a1_at_tail = (c1["head_arc"] != c1["tail_arc"] and a1 == c1["tail_arc"]) or (c1["head_arc"] == c1["tail_arc"] and is_top_cap == 0)
        pts0, new_head = (c0["pts"][::-1], c0["tail_arc"]) if a0_at_head else (c0["pts"], c0["head_arc"])
        pts1, new_tail = (c1["pts"][::-1], c1["head_arc"]) if a1_at_tail else (c1["pts"], c1["tail_arc"])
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
        arc_to_sc[new_head] = s0; arc_to_sc[new_tail] = s0
        merged_alive[s1] = False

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
    if n_sc > 1 and gap_max > 0:
        ty = np.array([sc["pts"][0, 1] for sc in active_sc], dtype=np.float64)
        tx = np.array([sc["pts"][0, 0] for sc in active_sc], dtype=np.float64)
        by = np.array([sc["pts"][-1, 1] for sc in active_sc], dtype=np.float64)
        bx = np.array([sc["pts"][-1, 0] for sc in active_sc], dtype=np.float64)
        cols = np.array([sc["col"] for sc in active_sc], dtype=np.float64)
        by_top = np.argsort(ty)
        tys = ty[by_top]
        cand = []
        for i in range(n_sc):
            js = by_top[np.searchsorted(tys, by[i] - 15.0, "left"):np.searchsorted(tys, by[i] + gap_max, "right")]
            js = js[js != i]
            if len(js) == 0:
                continue
            gap = np.maximum(ty[js] - by[i], 0.0)
            dx = np.abs(tx[js] - bx[i])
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
            next_sc[i] = j; prev_sc[j] = i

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
                poly.append(None)
            simp = _simplify_poly(active_sc[k]["pts"], dp_tol)
            poly.extend(np.rint(simp).astype(int).tolist())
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
    pre_thin: bool = False,
    **reeb_kwargs,
) -> list[tuple[float, float, list]]:
    fg = hysteresis_mask(prob_u8, hi_thr=pixel_thresh, lo_thr=lo_thresh)
    if pre_thin:
        fg = skeletonize_cropped(fg)
    return _extract_reeb_core(fg, image=image, prob_u8=prob_u8, **reeb_kwargs)


def _trace_b12_worker(item):
    wid, img_p, npy_p = item
    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    prob_u8 = np.load(npy_p)
    base_poly = baseline_from_prob(prob_u8, img, pixel_thresh=0.32)
    base_json = json.dumps([c for c in base_poly if len(c) >= 2], separators=(",", ":"))
    reeb_by_cfg = {}
    for cfg in MASK_CONFIGS:
        hi, lo, pre_thin = cfg
        reeb_by_cfg[cfg] = extract_scored_curves_reeb(
            prob_u8, img, pixel_thresh=hi, lo_thresh=lo, pre_thin=pre_thin
        )
    os.remove(npy_p)
    del img, prob_u8
    gc.collect()
    return wid, base_json, reeb_by_cfg


def _trace_test_worker(item):
    wid, img_p, npy_p, sel_hi, sel_lo, sel_thin, sel_conf = item
    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    prob_u8 = np.load(npy_p)
    scored = extract_scored_curves_reeb(
        prob_u8, img, pixel_thresh=sel_hi, lo_thresh=sel_lo, pre_thin=sel_thin
    )
    out_json = json.dumps(format_curves_at_conf(scored, sel_conf), separators=(",", ":"))
    os.remove(npy_p)
    del img, prob_u8, scored
    gc.collect()
    return wid, out_json


if __name__ == "__main__":
    t_global = time.time()
    sys.path.insert(0, os.path.dirname(find("metric.py")))
    import metric  # unmodified official competition metric

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    train_jobs = []
    for b_idx in range(1, 12):
        b_name = f"b{b_idx:02d}"
        csv_p = find(f"train_curves_{b_name}.csv")
        img_d = find(f"train_images_{b_name}")
        df_b = pd.read_csv(csv_p, dtype={"id": str})
        for r in df_b.itertuples(index=False):
            p = os.path.join(img_d, f"{r.id}.tif")
            if os.path.isfile(p):
                train_jobs.append((p, r.curves, r.zone, str(r.id)))
    print(f"Discovered {len(train_jobs)} training wells across b01..b11 (b12 strictly held out).", flush=True)

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    def zone_loss(preds, targets, zm):
        preds = preds.float()
        targets = targets.float()
        z = zm[:, 0].float()
        z_sum = z.sum().clamp_min(1.0)
        c_logit, c_gt = preds[:, 0], targets[:, 0]
        bce_c = F.binary_cross_entropy_with_logits(c_logit, c_gt, reduction="none") * (1.0 + 4.0 * c_gt)
        c_prob = torch.sigmoid(c_logit) * z
        c_gt_z = c_gt * z
        dice_c = 1.0 - (2.0 * (c_prob * c_gt_z).sum(dim=(1, 2)) + 1.0) / (
            c_prob.square().sum(dim=(1, 2)) + c_gt_z.square().sum(dim=(1, 2)) + 1.0
        )
        j_logit, j_gt = preds[:, 1], targets[:, 1]
        bce_j = F.binary_cross_entropy_with_logits(j_logit, j_gt, reduction="none") * (1.0 + 11.0 * j_gt)
        dir_pred = F.normalize(preds[:, 2:4], dim=1, eps=1e-6)
        dir_gt = targets[:, 2:4]
        valid_d = ((dir_gt.square().sum(dim=1) > 0.25) & (z > 0.5)).float()
        loss_d = ((1.0 - (dir_pred * dir_gt).sum(dim=1)) * valid_d).sum() / valid_d.sum().clamp_min(1.0)
        return (bce_c * z).sum() / z_sum + dice_c.mean() + 0.5 * (bce_j * z).sum() / z_sum + 0.3 * loss_d

    dev0 = "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev0 != "cpu":
        torch.backends.cudnn.benchmark = True
    net = build_resnet34d_unet(pretrained=True).to(dev0)
    ema_net = copy.deepcopy(net).eval()
    for p_e in ema_net.parameters():
        p_e.requires_grad_(False)

    n_gpus = torch.cuda.device_count()
    model = nn.DataParallel(net) if n_gpus > 1 else net
    MICRO_BATCH = 2 * max(1, n_gpus)
    GRAD_ACCUM = 2 if n_gpus <= 1 else 1
    EFF_BATCH = MICRO_BATCH * GRAD_ACCUM
    print(f"Initialized {BACKBONE} + EMA({EMA_DECAY}) on {n_gpus} GPU(s) (eff_batch={EFF_BATCH}).", flush=True)

    ep_n = min(WELLS_PER_EPOCH, len(train_jobs))
    steps_per_ep = sum(
        (min(WELL_CHUNK, ep_n - c0) * CROPS_PER_WELL + EFF_BATCH - 1) // EFF_BATCH
        for c0 in range(0, ep_n, WELL_CHUNK)
    )
    total_steps = EPOCHS * max(1, steps_per_ep)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=max(1, total_steps), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev0 != "cpu"))
    sched_steps = 0
    order_all = rng.permutation(len(train_jobs))

    @torch.no_grad()
    def update_ema():
        for pe, p in zip(ema_net.parameters(), net.parameters()):
            pe.lerp_(p.detach(), 1.0 - EMA_DECAY)
        for be, b in zip(ema_net.buffers(), net.buffers()):
            be.copy_(b)

    cpu_pool = ThreadPoolExecutor(max_workers=4)
    prefetch_exec = ThreadPoolExecutor(max_workers=1)

    def _fetch_chunk(sub_jobs):
        sampled = list(cpu_pool.map(worker_sample_well, sub_jobs))
        return (
            np.concatenate([s[0] for s in sampled], axis=0),
            np.concatenate([s[1] for s in sampled], axis=0),
            np.concatenate([s[2] for s in sampled], axis=0),
        )

    for ep in range(EPOCHS):
        if ep >= 1 and (time.time() - t_global) > MAX_TRAIN_S:
            print(f"Training budget reached at epoch {ep}/{EPOCHS} ({(time.time()-t_global)/3600:.2f}h); moving to eval.", flush=True)
            break
        model.train()
        ep_t0 = time.time()
        start_w = (ep * ep_n) % len(train_jobs)
        order_w = np.take(order_all, np.arange(start_w, start_w + ep_n), mode="wrap")
        chunk_starts = list(range(0, len(order_w), WELL_CHUNK))

        def _jobs_for(c0):
            return [(*train_jobs[i], ep * 1000 + c0) for i in order_w[c0:c0 + WELL_CHUNK]]

        ep_loss, ep_steps, wait_t, gpu_t = 0.0, 0, 0.0, 0.0
        next_fut = prefetch_exec.submit(_fetch_chunk, _jobs_for(chunk_starts[0])) if chunk_starts else None
        for ch_idx, c0 in enumerate(chunk_starts):
            t_w0 = time.time()
            Xc, Tc, Zc = next_fut.result()
            wait_t += time.time() - t_w0
            if ch_idx + 1 < len(chunk_starts):
                next_fut = prefetch_exec.submit(_fetch_chunk, _jobs_for(chunk_starts[ch_idx + 1]))
            else:
                next_fut = None

            t_g0 = time.time()
            perm = rng.permutation(len(Xc))
            opt.zero_grad(set_to_none=True)
            accum_cnt = 0
            for s_idx in range(0, len(perm), MICRO_BATCH):
                b_id = perm[s_idx:s_idx + MICRO_BATCH]
                if n_gpus > 1 and len(b_id) < n_gpus:
                    continue
                x = torch.from_numpy(Xc[b_id]).to(dev0, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                tg = torch.from_numpy(Tc[b_id]).to(dev0, non_blocking=True)
                zm = torch.from_numpy(Zc[b_id]).to(dev0, non_blocking=True)
                if rng.random() < 0.5:
                    x = x.flip(2); tg = tg.flip(2); tg[:, 3] = -tg[:, 3]; zm = zm.flip(2)
                if rng.random() < 0.5:
                    x = x.flip(3); x[:, 3] = 1.0 - x[:, 3]; tg = tg.flip(3); tg[:, 3] = -tg[:, 3]; zm = zm.flip(3)
                if rng.random() < 0.5:
                    ch_perm = torch.tensor(rng.permutation(3), device=dev0, dtype=torch.long)
                    x[:, :3] = x[:, ch_perm]
                alpha = 0.85 + 0.30 * torch.rand(len(x), 1, 1, 1, device=dev0)
                beta = torch.empty(len(x), 1, 1, 1, device=dev0).uniform_(-0.08, 0.08)
                x[:, :3] = (x[:, :3] * alpha + beta).clamp_(0.0, 1.0)
                with torch.autocast("cuda", dtype=torch.float16, enabled=(dev0 != "cpu")):
                    loss = zone_loss(model(x), tg, zm)
                ep_loss += float(loss.item()); ep_steps += 1
                scaler.scale(loss / GRAD_ACCUM).backward()
                accum_cnt += 1
                if accum_cnt == GRAD_ACCUM:
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    update_ema()
                    if sched_steps < total_steps:
                        sched.step()
                        sched_steps += 1
                    accum_cnt = 0
            if accum_cnt > 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                update_ema()
                if sched_steps < total_steps:
                    sched.step()
                    sched_steps += 1
            gpu_t += time.time() - t_g0
            if ep == 0 and ch_idx == 0:
                print(
                    f"  [Ep 1 chunk 1/{len(chunk_starts)}] wait={wait_t:.1f}s gpu={gpu_t:.1f}s loss={ep_loss/max(1,ep_steps):.4f}",
                    flush=True,
                )
            del Xc, Tc, Zc
            gc.collect()

        torch.save(
            {"arch": BACKBONE, "epoch": ep, "model": ema_net.state_dict(), "raw_model": net.state_dict()},
            "/kaggle/working/resnet34d_v1_ema.pt",
        )
        print(
            f"Epoch {ep+1}/{EPOCHS} | loss={ep_loss/max(1,ep_steps):.4f} | total={time.time()-ep_t0:.1f}s | wait={wait_t:.1f}s | gpu={gpu_t:.1f}s",
            flush=True,
        )

    prefetch_exec.shutdown(wait=True)
    cpu_pool.shutdown(wait=True)

    # 1. Held-out `b12` (`n=80`) head-to-head comparison (EMA model, 2x V-flip TTA, spawn Pool + Reeb v7)
    ema_net.eval()
    assert not ema_net.training
    devices = [f"cuda:{i}" for i in range(max(1, n_gpus))] if dev0 != "cpu" else ["cpu"]
    nets = [copy.deepcopy(ema_net).to(d).eval() for d in devices]

    @torch.no_grad()
    def predict_prob_u8(img_path: str, gpu_i: int) -> tuple[np.ndarray, np.ndarray]:
        d, m = devices[gpu_i], nets[gpu_i]
        assert not m.training
        img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        H, W, _ = img.shape
        prob_out = np.zeros((H, W), dtype=np.uint8)
        gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)
        ov = 64
        th, tw = CROP_H - 2 * ov, CROP_W - 2 * ov
        tiles = [(y, x) for y in range(0, H, th) for x in range(0, W, tw)]
        for b0 in range(0, len(tiles), 2):
            sel = tiles[b0:b0 + 2]
            batch = np.full((len(sel), CROP_H, CROP_W, 4), 255, dtype=np.uint8)
            origins = []
            for j, (y, x) in enumerate(sel):
                y0, x0 = max(0, y - ov), max(0, x - ov)
                crop = img[y0:min(H, y + th + ov), x0:min(W, x + tw + ov)]
                hh, ww = crop.shape[:2]
                batch[j, :hh, :ww, :3] = crop
                batch[j, :, :ww, 3] = gx_lut[x0:x0 + ww][None, :]
                origins.append((y - y0, x - x0))
            t = torch.from_numpy(batch).to(d).permute(0, 3, 1, 2).float() / 255.0
            with torch.autocast("cuda", dtype=torch.float16, enabled=(d != "cpu")):
                p = torch.sigmoid(m(t).float()[:, 0])
                if USE_VFLIP_TTA:
                    p = 0.5 * (p + torch.sigmoid(m(t.flip(2)).float()[:, 0]).flip(1))
                pc = (p * 255.0).round().byte().cpu().numpy()
            for j, (y, x) in enumerate(sel):
                hh, ww = min(th, H - y), min(tw, W - x)
                oy, ox = origins[j]
                prob_out[y:y + hh, x:x + ww] = pc[j, oy:oy + hh, ox:ox + ww]
        return img, prob_out

    b12_csv = find("train_curves_b12.csv")
    b12_img = find("train_images_b12")
    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    sol = sol_full.sample(min(VAL_LIMIT, len(sol_full)), random_state=SEED).reset_index(drop=True)
    sol["Usage"] = "Public"
    val_paths = [os.path.join(b12_img, f"{wid}.tif") for wid in sol["id"]]

    os.makedirs("/tmp/rogii_prob", exist_ok=True)
    gpu_execs = [ThreadPoolExecutor(max_workers=1) for _ in devices]
    prob_files = []
    step = max(2, len(devices) * 2)
    for c0 in range(0, len(val_paths), step):
        ch = val_paths[c0:c0 + step]
        futs = [gpu_execs[i % len(devices)].submit(predict_prob_u8, p, i % len(devices)) for i, p in enumerate(ch)]
        for p, fut in zip(ch, futs):
            wid = Path(p).stem
            img_tmp, prob_u8 = fut.result()
            del img_tmp
            npy_p = f"/tmp/rogii_prob/{wid}.npy"
            np.save(npy_p, prob_u8)
            prob_files.append((wid, p, npy_p))
            del prob_u8
        if c0 == 0 or (c0 + len(ch)) % 20 == 0 or (c0 + len(ch)) == len(val_paths):
            print(f"  b12 GPU probs {c0 + len(ch)}/{len(val_paths)} ({time.time()-t_global:.1f}s)", flush=True)

    trace_pool = mp.get_context("spawn").Pool(processes=3, maxtasksperchild=20)
    b12_traces = list(trace_pool.map(_trace_b12_worker, prob_files))

    base_sub = pd.DataFrame({"id": [t[0] for t in b12_traces], "curves": [t[1] for t in b12_traces]})
    base_det = metric.score_per_well(sol, base_sub, "id", details=True, n_jobs=1)
    base_pw = {k: (v[0] if v is not None else None) for k, v in base_det.items()}
    base_arr = np.array([v for v in base_det.values() if v is not None], dtype=np.float64)

    def _boot(pw_d):
        vals = np.array([v for v in pw_d.values() if v is not None], dtype=np.float64)
        bm = vals[rng.integers(0, len(vals), size=(10_000, len(vals)))].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return float(vals.mean()), float(bm.std(ddof=1)), float(lo), float(hi)

    b_m, b_se, b_lo, b_hi = _boot(base_pw)
    report_lines = [
        f"=== ROGII PHASE 1 UNIFIED REPORT (arch={BACKBONE}, EMA={EMA_DECAY}, wells/ep={ep_n}/{len(train_jobs)}, crops/well={CROPS_PER_WELL}, stem={REEB_MAX_STEM_H}, wg={int(REEB_GAP_MAX)}, VFLIP_TTA={USE_VFLIP_TTA}) ===",
        f"Baseline on resnet34d_v1_ema prob (thr=0.32) [b12-oof-apriori]: curve_pq={b_m:.4f} (SE={b_se:.4f}, CI=[{b_lo:.4f}, {b_hi:.4f}], "
        f"pairs={base_arr[:,1].mean():.2f}, missed={base_arr[:,2].mean():.2f}, spurious={base_arr[:,3].mean():.2f})",
        "\n=== REEB GRID OVER `(hi_thr, lo_thr, pre_thin) x min_conf` ON HELD-OUT `b12` (`n=80`) ===",
        "cfg                  | conf | tag                    | curve_pq | pairs/win | missed/win | spurious/win",
        "-" * 100,
    ]
    for l in report_lines:
        print(l, flush=True)

    grid_pw, grid_det = {}, {}
    for cfg in MASK_CONFIGS:
        lo_s = f"{cfg[1]:.2f}" if cfg[1] is not None else "None"
        thin_s = "skel" if cfg[2] else "raw "
        cfg_lbl = f"({cfg[0]:.2f},{lo_s:>4s},{thin_s})"
        for cf in CAND_CONFS:
            sub_hc = pd.DataFrame({
                "id": [t[0] for t in b12_traces],
                "curves": [json.dumps(format_curves_at_conf(t[2][cfg], cf), separators=(",", ":")) for t in b12_traces],
            })
            det = metric.score_per_well(sol, sub_hc, "id", details=True, n_jobs=1)
            grid_det[(cfg, cf)] = det
            grid_pw[(cfg, cf)] = {k: (v[0] if v is not None else None) for k, v in det.items()}
            arr = np.array([v for v in det.values() if v is not None], dtype=np.float64)
            tag = "[b12-oof-apriori]" if (cfg == (0.36, 0.20, False) and abs(cf - 0.44) < 1e-6) else "[b12-in-sample]"
            line = f"{cfg_lbl:20s} | {cf:.2f} | {tag:22s} | {arr[:,0].mean():8.4f} | {arr[:,1].mean():9.2f} | {arr[:,2].mean():10.2f} | {arr[:,3].mean():12.2f}"
            print(line, flush=True)
            report_lines.append(line)

    ids_all = list(sol["id"])
    mid = len(ids_all) // 2
    half_a, half_b = set(ids_all[:mid]), set(ids_all[mid:])
    all_keys = list(grid_pw.keys())
    best_for_b = max(all_keys, key=lambda kk: np.mean([grid_pw[kk][k] for k in half_a if grid_pw[kk][k] is not None]))
    best_for_a = max(all_keys, key=lambda kk: np.mean([grid_pw[kk][k] for k in half_b if grid_pw[kk][k] is not None]))
    nested_pw = {k: (grid_pw[best_for_a][k] if k in half_a else grid_pw[best_for_b][k]) for k in ids_all}
    nested_det = np.array(
        [grid_det[best_for_a][k] if k in half_a else grid_det[best_for_b][k] for k in ids_all if (grid_det[best_for_a][k] if k in half_a else grid_det[best_for_b][k]) is not None],
        dtype=np.float64,
    )
    nm, nse, nlo, nhi = _boot(nested_pw)

    pkeys = sorted(k for k in ids_all if base_pw.get(k) is not None and nested_pw.get(k) is not None)
    diffs = np.array([nested_pw[k] - base_pw[k] for k in pkeys], dtype=np.float64)
    bd = diffs[rng.integers(0, len(pkeys), size=(10_000, len(pkeys)))].mean(axis=1)
    dlo, dhi = np.percentile(bd, [2.5, 97.5])

    summary_lines = [
        f"\n=== STRICT [nested] [b12-oof] SCORE (file=train_curves_b12.csv, key=curve_pq) ===",
        f"  Reeb [nested] : curve_pq={nm:.4f} (SE={nse:.4f}, CI=[{nlo:.4f}, {nhi:.4f}], pairs={nested_det[:,1].mean():.2f}, missed={nested_det[:,2].mean():.2f}, spurious={nested_det[:,3].mean():.2f})",
        f"  Half choices  : for_A={best_for_a}, for_B={best_for_b}",
        f"  Reeb vs Base  : delta={diffs.mean():+.4f} (SE={bd.std(ddof=1):.4f}, CI=[{dlo:+.4f}, {dhi:+.4f}], P={(bd > 0).mean():.4f})",
    ]
    best_full = max(all_keys, key=lambda kk: np.mean([v for v in grid_pw[kk].values() if v is not None]))
    sel_hi, sel_lo, sel_thin = best_full[0]
    sel_conf = best_full[1]
    summary_lines.append(
        f"Selected test config: hi={sel_hi:.2f}, lo={sel_lo}, pre_thin={sel_thin}, min_conf={sel_conf:.2f} -> running 1,000 test wells..."
    )
    for l in summary_lines:
        print(l, flush=True)
        report_lines.append(l)

    with open("/kaggle/working/train_v1_reeb_report.txt", "w", encoding="utf-8") as rf:
        rf.write("\n".join(report_lines) + "\n")

    # 2. Streaming 2x T4 Test Inference -> `/kaggle/working/submission.csv.zip`
    sample = pd.read_csv(find("sample_submission.csv"), dtype={"id": str})
    t_dirs = [find("test_images_01"), find("test_images_02")]
    t_paths = sorted(os.path.join(d, f) for d in t_dirs for f in os.listdir(d) if f.endswith(".tif"))

    os.makedirs("/tmp/rogii_test_prob", exist_ok=True)
    pred_map, waiting = {}, []
    for c0 in range(0, len(t_paths), step):
        if (time.time() - t_global) > MAX_TOTAL_S:
            print(f"Runtime guard triggered at {c0}/{len(t_paths)} test wells; flushing.", flush=True)
            break
        ch = t_paths[c0:c0 + step]
        futs = [gpu_execs[i % len(devices)].submit(predict_prob_u8, p, i % len(devices)) for i, p in enumerate(ch)]
        for wid_p, rp in waiting:
            _, out_json = rp.get()
            pred_map[wid_p] = out_json
        new_waiting = []
        for p, f in zip(ch, futs):
            wid = Path(p).stem
            img_tmp, prob_u8 = f.result()
            del img_tmp
            npy_p = f"/tmp/rogii_test_prob/{wid}.npy"
            np.save(npy_p, prob_u8)
            del prob_u8
            new_waiting.append((wid, trace_pool.apply_async(_trace_test_worker, ((wid, p, npy_p, sel_hi, sel_lo, sel_thin, sel_conf),))))
        waiting = new_waiting
        if c0 == 0 or (c0 + len(ch)) % 50 == 0 or (c0 + len(ch)) == len(t_paths):
            print(f"  test inferred {c0 + len(ch)}/{len(t_paths)} ({time.time()-t_global:.1f}s)", flush=True)
    for wid_p, rp in waiting:
        _, out_json = rp.get()
        pred_map[wid_p] = out_json

    sub = pd.DataFrame({"id": sample["id"], "curves": [pred_map.get(i, "[]") for i in sample["id"]]})
    assert len(sub) == len(sample) and list(sub["id"]) == list(sample["id"]), "ID mismatch!"
    for r in sub.itertuples(index=False):
        metric._parse_curves(r.curves, metric.ParticipantVisibleError, f"well {r.id}")
    with zipfile.ZipFile("/kaggle/working/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("submission.csv", sub.to_csv(index=False))
    trace_pool.close()
    trace_pool.join()
    for ex in gpu_execs:
        ex.shutdown(wait=True)
    print(f"DONE in {(time.time()-t_global)/60:.1f} min -> /kaggle/working/submission.csv.zip", flush=True)
