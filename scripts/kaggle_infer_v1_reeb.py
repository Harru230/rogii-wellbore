# Self-contained Kaggle GPU (`2x T4`) Phase 1 Inference, Evaluation & Submission with Reeb Graph Post-Processing
# Mounts `adamppal/rogii-train-v1-resnet34d` (`/kaggle/input/.../resnet34d_v1.pt`), requires NO internet!
# Head-to-head `[b12]` comparison (`baseline_from_prob` vs hysteresis + `extract_scored_curves_reeb`) + 1,000-well test sub.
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
from scipy.spatial import cKDTree
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

Image.MAX_IMAGE_PIXELS = None

# Tunable Reeb parameters (`rogii-b12-reeb-v7` winner: stem1200 + widegap)
REEB_MAX_STEM_H = 1200
REEB_MAX_SUPER_H = 1500
REEB_MAX_HOPS = 8
REEB_MAX_SUPER_DEG = 28
REEB_RESIDUAL_CAPS = True
REEB_GAP_MAX = 2500.0
REEB_GAP_DX_BASE = 20.0
REEB_GAP_DX_SLOPE = 0.08
TILE_BATCH = 4
TEST_USE_VFLIP_TTA = False
MAX_TOTAL_S = 10.0 * 3600

MASK_CONFIGS = [
    (0.36, 0.20, False),  # a-priori baseline hysteresis (~6px wide)
    (0.50, None, False),  # single threshold (~4.0px, no lo-contour fattening)
    (0.60, None, False),  # crisp single threshold (~3.2px, PNG-like thickness)
    (0.70, None, False),  # razor-crisp single threshold (~2.4px)
]
CAND_CONFS = [0.36, 0.50, 0.64]
TTA_AUDIT_CFGS = [(0.50, None, False), (0.60, None, False)]

CROP_H, CROP_W = 768, 1792
VAL_LIMIT = 80
SEED = 2026
MIN_LINK, MIN_TRACK, MAX_CURVES, MAX_POINTS = 20, 100, 300, 4_800_000
GAP_MAX, COL_MAX, INF = 1500, 110, 1e6


def find(name, root="/kaggle/input"):
    for dp, dns, fns in os.walk(root):
        if name in dns or name in fns:
            return os.path.join(dp, name)
    raise FileNotFoundError(name)


def build_resnet34d_unet(pretrained: bool = False):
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
    eu_arr = np.array(e_u, dtype=np.int32)
    ev_arr = np.array(e_v, dtype=np.int32)
    return in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr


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

    m_top = (pts[:, 1] >= y_top + ins_t) & (pts[:, 1] <= y_top + ins_t + vel_win)
    pt_t = pts[m_top]
    if len(pt_t) >= 2 and (pt_t[-1, 1] - pt_t[0, 1]) >= 1.0:
        vx_top = float(np.clip((pt_t[-1, 0] - pt_t[0, 0]) / (pt_t[-1, 1] - pt_t[0, 1]), -40.0, 40.0))
    else:
        dy_a = max(0.5, float(pts[-1, 1] - pts[0, 1]))
        vx_top = float(np.clip((pts[-1, 0] - pts[0, 0]) / dy_a, -40.0, 40.0))

    m_bot = (pts[:, 1] <= y_bot - ins_b) & (pts[:, 1] >= y_bot - ins_b - vel_win)
    pt_b = pts[m_bot]
    if len(pt_b) >= 2 and (pt_b[-1, 1] - pt_b[0, 1]) >= 1.0:
        vx_bot = float(np.clip((pt_b[-1, 0] - pt_b[0, 0]) / (pt_b[-1, 1] - pt_b[0, 1]), -40.0, 40.0))
    else:
        dy_a = max(0.5, float(pts[-1, 1] - pts[0, 1]))
        vx_bot = float(np.clip((pts[-1, 0] - pts[0, 0]) / dy_a, -40.0, 40.0))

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
                if x1_r - x0_r >= 2:
                    pix.append(image[y_r, x0_r + 1:x1_r])
                else:
                    pix.append(image[y_r, x0_r:x1_r + 1])
            cat = np.concatenate(pix, axis=0)
            return np.median(cat.astype(np.float64), axis=0)

        col_top = _median_rgb(clean_runs[:20])
        col_bot = _median_rgb(clean_runs[-20:])
        stride = max(1, len(clean_runs) // 32)
        col_all = _median_rgb(clean_runs[::stride])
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

    chains_runs: list[list[int]] = []
    c_in_z: list[int] = []
    c_out_z: list[int] = []
    z_in: list[list[int]] = [[] for _ in range(n_zones)]
    z_out: list[list[int]] = [[] for _ in range(n_zones)]
    visited = np.zeros(n_runs, dtype=bool)
    for r0 in range(n_runs):
        if is_junc[r0] or visited[r0]:
            continue
        if in_deg[r0] == 1 and not is_junc[in_edges[r0][0]]:
            continue
        runs = []
        cur = r0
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
    """Crop active bounding box and skeletonize in overlapping row chunks to bound RAM."""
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
    n_runs = len(run_y)
    if n_runs < 10:
        return []

    in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr = _build_overlap_dag(
        run_x0, run_x1, row_ptr, H_sub
    )
    is_junc = (in_deg > 1) | (out_deg > 1)

    visited_init = np.zeros(n_runs, dtype=bool)
    for r0 in range(n_runs):
        if is_junc[r0] or visited_init[r0]:
            continue
        if in_deg[r0] == 1 and not is_junc[in_edges[r0][0]]:
            continue
        chain = []
        cur = r0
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
        zid = int(zone_of[r_id])
        zone_row_runs[zid].setdefault(int(run_y[r_id]), []).append(r_id)

    arcs = []
    zone_in: dict[int, list[int]] = {}
    zone_out: dict[int, list[int]] = {}
    for cid, runs in enumerate(chains_runs):
        in_z = c_in_z[cid]
        out_z = c_out_z[cid]
        pts, vx_t, vx_b, col_t, col_b, col_a = _runs_to_polyline_and_meta(
            runs, run_y, run_x0, run_x1,
            has_top_zone=(in_z >= 0), has_bot_zone=(out_z >= 0),
            vel_win=vel_win, image=image,
        )
        if prob_u8 is not None:
            ym = run_y[runs]
            xm = (run_x0[runs] + run_x1[runs]) >> 1
            conf_sum = float(prob_u8[ym, xm].astype(np.float64).sum()) / 255.0
            n_px = len(runs)
        else:
            conf_sum = float(len(runs))
            n_px = len(runs)
        a_id = len(arcs)
        arcs.append({
            "pts": pts,
            "arc": _arc_length(pts),
            "vx_top": vx_t, "vx_bot": vx_b,
            "ang_top": float(np.arctan(vx_t)), "ang_bot": float(np.arctan(vx_b)),
            "col_top": col_t, "col_bot": col_b, "col_all": col_a,
            "conf_sum": conf_sum, "n_px": n_px,
            "in_z": in_z, "out_z": out_z,
        })
        if out_z >= 0:
            zone_in.setdefault(out_z, []).append(a_id)
        if in_z >= 0:
            zone_out.setdefault(in_z, []).append(a_id)

    if not arcs:
        return []

    next_arc: dict[int, int] = {}
    prev_arc: dict[int, int] = {}
    same_side_caps: list[tuple[int, int, int, int]] = []

    for zid in range(n_zones):
        in_list = zone_in.get(zid, [])
        out_list = zone_out.get(zid, [])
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
            pa = arcs[a]["pts"][-1]
            vxa = arcs[a]["vx_bot"]
            anga = arcs[a]["ang_bot"]
            cola = arcs[a]["col_bot"]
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
                normal_ok = dx_raw <= max(200.0, 35.0 * dy)
                jump_ok = dx_raw <= 1600.0 and dy <= 35.0 and (image is None or col_diff <= 75.0)
                if not (normal_ok or jump_ok):
                    continue
                vxb = arcs[b]["vx_top"]
                angb = arcs[b]["ang_top"]
                dy_ext = min(dy, 6.0)
                x_fwd = float(pa[0]) + vxa * dy_ext
                x_bwd = float(pb[0]) - vxb * dy_ext
                err_f = min(abs(float(pb[0]) - x_fwd), dx_raw)
                err_b = min(abs(float(pa[0]) - x_bwd), dx_raw)
                pos_err = 0.5 * (err_f + err_b) / max(8.0, dy)
                ang_w = 1.4 * float(np.exp(-max(0.0, dy - 6.0) / 14.0))
                ang_err = abs(anga - angb)
                col_err = col_diff / 255.0 if image is not None else 0.0
                C[ii, jj] = ang_w * ang_err + 0.55 * min(pos_err, 6.0) + (5.0 * col_err if image is not None else 0.0)

        slack = np.full((ni, ni), INF, dtype=np.float64)
        np.fill_diagonal(slack, max_zone_cost)
        aug = np.hstack([C, slack])
        ri, ci = linear_sum_assignment(aug)
        for r_i, c_i in zip(ri.tolist(), ci.tolist()):
            if c_i < no and C[r_i, c_i] < max_zone_cost:
                a_id, b_id = in_list[r_i], out_list[c_i]
                next_arc[a_id] = b_id
                prev_arc[b_id] = a_id

        if enable_residual_caps:
            unmatched_in = [a for a in in_list if a not in next_arc]
            if len(unmatched_in) >= 2:
                cap_cands = []
                for idx0 in range(len(unmatched_in)):
                    a0 = unmatched_in[idx0]
                    for idx1 in range(idx0 + 1, len(unmatched_in)):
                        a1 = unmatched_in[idx1]
                        dx_cap = abs(float(arcs[a0]["pts"][-1, 0] - arcs[a1]["pts"][-1, 0]))
                        if dx_cap > 90.0:
                            continue
                        cd_cap = float(np.linalg.norm(arcs[a0]["col_bot"] - arcs[a1]["col_bot"])) if image is not None else 0.0
                        if image is not None and cd_cap > 95.0:
                            continue
                        cap_cands.append((dx_cap + 0.5 * cd_cap, a0, a1))
                cap_cands.sort()
                used_res = set()
                for _, a0, a1 in cap_cands:
                    if a0 not in used_res and a1 not in used_res:
                        used_res.add(a0)
                        used_res.add(a1)
                        same_side_caps.append((zid, 0, a0, a1))

            unmatched_out = [b for b in out_list if b not in prev_arc]
            if len(unmatched_out) >= 2:
                cap_cands = []
                for idx0 in range(len(unmatched_out)):
                    b0 = unmatched_out[idx0]
                    for idx1 in range(idx0 + 1, len(unmatched_out)):
                        b1 = unmatched_out[idx1]
                        dx_cap = abs(float(arcs[b0]["pts"][0, 0] - arcs[b1]["pts"][0, 0]))
                        if dx_cap > 90.0:
                            continue
                        cd_cap = float(np.linalg.norm(arcs[b0]["col_top"] - arcs[b1]["col_top"])) if image is not None else 0.0
                        if image is not None and cd_cap > 95.0:
                            continue
                        cap_cands.append((dx_cap + 0.5 * cd_cap, b0, b1))
                cap_cands.sort()
                used_res = set()
                for _, b0, b1 in cap_cands:
                    if b0 not in used_res and b1 not in used_res:
                        used_res.add(b0)
                        used_res.add(b1)
                        same_side_caps.append((zid, 1, b0, b1))

    def _zone_bridge_pts(zid: int, p_start: np.ndarray, p_end: np.ndarray) -> np.ndarray | None:
        y_a = int(np.rint(p_start[1]))
        y_b = int(np.rint(p_end[1]))
        if y_b <= y_a + 1:
            return None
        row_dict = zone_row_runs[zid] if 0 <= zid < len(zone_row_runs) else {}
        out_p = []
        span = float(y_b - y_a)
        for yr in range(y_a + 1, y_b):
            t = float(yr - y_a) / span
            x_lin = float(p_start[0]) * (1.0 - t) + float(p_end[0]) * t
            cands = row_dict.get(yr)
            if cands:
                if len(cands) == 1:
                    r_id = cands[0]
                    x0_r, x1_r = float(run_x0[r_id]), float(run_x1[r_id])
                    if x1_r - x0_r <= 6.0:
                        out_p.append([0.5 * (x0_r + x1_r), float(yr)])
                    else:
                        out_p.append([min(max(x_lin, x0_r), x1_r), float(yr)])
                else:
                    best_x = x_lin
                    best_d = 1e18
                    for r_id in cands:
                        x0_r, x1_r = float(run_x0[r_id]), float(run_x1[r_id])
                        xc = min(max(x_lin, x0_r), x1_r)
                        d = abs(xc - x_lin)
                        if d < best_d:
                            best_d = d
                            best_x = xc
                    out_p.append([best_x, float(yr)])
            else:
                out_p.append([x_lin, float(yr)])
        return np.asarray(out_p, dtype=np.float64) if out_p else None

    stitched_seqs: list[list[int]] = []
    visited_s = set()
    for a_i in range(len(arcs)):
        if a_i in visited_s or a_i in prev_arc:
            continue
        seq = []
        cur = a_i
        while cur is not None and cur not in visited_s:
            visited_s.add(cur)
            seq.append(cur)
            cur = next_arc.get(cur)
        stitched_seqs.append(seq)
    for a_i in range(len(arcs)):
        if a_i not in visited_s:
            seq = []
            cur = a_i
            while cur is not None and cur not in visited_s:
                visited_s.add(cur)
                seq.append(cur)
                cur = next_arc.get(cur)
            stitched_seqs.append(seq)

    super_curves = []
    arc_to_sc: dict[int, int] = {}
    for seq in stitched_seqs:
        pts_blocks = []
        col_blocks = []
        for idx_s, a_id in enumerate(seq):
            if idx_s > 0:
                prev_id = seq[idx_s - 1]
                zid = arcs[prev_id]["out_z"]
                bp = _zone_bridge_pts(zid, arcs[prev_id]["pts"][-1], arcs[a_id]["pts"][0])
                if bp is not None:
                    pts_blocks.append(bp)
            pts_blocks.append(arcs[a_id]["pts"])
            col_blocks.append(arcs[a_id]["col_all"])
        cat_pts = np.concatenate(pts_blocks, axis=0) if len(pts_blocks) > 1 else pts_blocks[0]
        sc_idx = len(super_curves)
        super_curves.append({
            "pts": cat_pts,
            "arc": _arc_length(cat_pts),
            "col": np.mean(col_blocks, axis=0),
            "conf_sum": sum(arcs[a_id]["conf_sum"] for a_id in seq),
            "n_px": sum(arcs[a_id]["n_px"] for a_id in seq),
            "head_arc": seq[0],
            "tail_arc": seq[-1],
        })
        arc_to_sc[seq[0]] = sc_idx
        arc_to_sc[seq[-1]] = sc_idx

    merged_alive = [True] * len(super_curves)
    for zid, is_top_cap, a0, a1 in same_side_caps:
        s0 = arc_to_sc.get(a0, -1)
        s1 = arc_to_sc.get(a1, -1)
        if s0 < 0 or s1 < 0 or s0 == s1 or not (merged_alive[s0] and merged_alive[s1]):
            continue
        c0 = super_curves[s0]
        c1 = super_curves[s1]
        if a0 not in (c0["head_arc"], c0["tail_arc"]) or a1 not in (c1["head_arc"], c1["tail_arc"]):
            continue
        a0_at_head = (c0["head_arc"] != c0["tail_arc"] and a0 == c0["head_arc"]) or (
            c0["head_arc"] == c0["tail_arc"] and is_top_cap == 1
        )
        a1_at_tail = (c1["head_arc"] != c1["tail_arc"] and a1 == c1["tail_arc"]) or (
            c1["head_arc"] == c1["tail_arc"] and is_top_cap == 0
        )
        if a0_at_head:
            pts0 = c0["pts"][::-1]
            new_head = c0["tail_arc"]
        else:
            pts0 = c0["pts"]
            new_head = c0["head_arc"]
        if a1_at_tail:
            pts1 = c1["pts"][::-1]
            new_tail = c1["head_arc"]
        else:
            pts1 = c1["pts"]
            new_tail = c1["tail_arc"]

        row_dict = zone_row_runs[zid] if 0 <= zid < len(zone_row_runs) else {}
        cap_pts = []
        if row_dict:
            y_cap = min(row_dict.keys()) if is_top_cap == 1 else max(row_dict.keys())
            x_mid = 0.5 * (float(pts0[-1, 0]) + float(pts1[0, 0]))
            r_cap = min(row_dict[y_cap], key=lambda r: abs(0.5 * (run_x0[r] + run_x1[r]) - x_mid))
            cap_pts.append([min(max(x_mid, float(run_x0[r_cap])), float(run_x1[r_cap])), float(y_cap)])
        mid = [pts0] + ([np.asarray(cap_pts, dtype=np.float64)] if cap_pts else []) + [pts1]
        comb = np.concatenate(mid, axis=0)
        c0["pts"] = comb
        c0["arc"] = _arc_length(comb)
        c0["col"] = 0.5 * (c0["col"] + c1["col"])
        c0["conf_sum"] += c1["conf_sum"]
        c0["n_px"] += c1["n_px"]
        c0["head_arc"] = new_head
        c0["tail_arc"] = new_tail
        arc_to_sc[new_head] = s0
        arc_to_sc[new_tail] = s0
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

    def find_root(x: int) -> int:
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
            lo = np.searchsorted(tys, by[i] - 15.0, side="left")
            hi = np.searchsorted(tys, by[i] + gap_max, side="right")
            js = by_top[lo:hi]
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
            next_sc[i] = j
            prev_sc[j] = i

    tracks = []
    visited_t = set()
    for pass_unrooted in (True, False):
        for i in range(n_sc):
            if i not in visited_t and ((i not in prev_sc) if pass_unrooted else True):
                seq = []
                cur = i
                while cur is not None and cur not in visited_t:
                    visited_t.add(cur)
                    seq.append(cur)
                    cur = next_sc.get(cur)
                tracks.append(seq)

    scored_tracks = []
    for seq in tracks:
        total_arc = sum(active_sc[k]["arc"] for k in seq)
        if total_arc < min_track_len:
            continue
        conf_sum = sum(active_sc[k]["conf_sum"] for k in seq)
        n_px = sum(active_sc[k]["n_px"] for k in seq)
        mean_conf = conf_sum / max(1, n_px) if prob_u8 is not None else 1.0
        poly = []
        for idx_s, k in enumerate(seq):
            if idx_s > 0:
                poly.append(None)
            simp = _simplify_poly(active_sc[k]["pts"], dp_tol)
            poly.extend(np.rint(simp).astype(int).tolist())
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
            scored_tracks.append((mean_conf, total_arc, poly))

    if prob_u8 is not None:
        scored_tracks.sort(key=lambda t: -(t[0] * np.log1p(t[1])))
    else:
        scored_tracks.sort(key=lambda t: -t[1])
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


def _resample_in_zone(curves_list: list, zones_arr: np.ndarray, step_px: float = 2.0) -> tuple[list[np.ndarray], list[float]]:
    """Sample curves at ~step_px resolution strictly inside union of `zone` rectangles without large masks."""
    out_pts: list[np.ndarray] = []
    out_arcs: list[float] = []
    for c in curves_list:
        pts_acc, arc_acc = [], 0.0
        cur_pts = []
        for pt in c:
            if pt is None:
                if len(cur_pts) >= 2:
                    arr = np.asarray(cur_pts, dtype=np.float64)
                    segs = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
                    for s_i, sl in enumerate(segs):
                        if sl < 1e-6:
                            continue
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
                            pts_acc.append(np.column_stack([xs_s[in_z], ys_s[in_z]]))
                            arc_acc += float(sl) * float(in_z.mean())
                cur_pts = []
            else:
                cur_pts.append(pt)
        if len(cur_pts) >= 2:
            arr = np.asarray(cur_pts, dtype=np.float64)
            segs = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
            for s_i, sl in enumerate(segs):
                if sl < 1e-6:
                    continue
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
                    pts_acc.append(np.column_stack([xs_s[in_z], ys_s[in_z]]))
                    arc_acc += float(sl) * float(in_z.mean())
        if arc_acc >= 50.0 and pts_acc:
            out_pts.append(np.vstack(pts_acc))
            out_arcs.append(arc_acc)
    return out_pts, out_arcs


def analyze_b12_spurious(sol_df: pd.DataFrame, pred_map: dict[str, str], b12_img_dir: str) -> list[str]:
    """Memory-safe cKDTree spurious error breakdown: fragment vs grid line vs unannotated ink vs bg noise."""
    counts = {
        "n_wells": 0,
        "n_gt": 0,
        "n_pred_zone": 0,
        "n_matched": 0,
        "spurious_fragment": 0,
        "spurious_grid_line": 0,
        "spurious_unannotated_ink": 0,
        "spurious_bg_noise": 0,
    }
    for r in sol_df.itertuples(index=False):
        wid = str(r.id)
        img_p = os.path.join(b12_img_dir, f"{wid}.tif")
        if not os.path.isfile(img_p):
            continue
        img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
        H, W = img.shape[:2]
        gt_raw = json.loads(r.curves)
        pred_raw = json.loads(pred_map.get(wid, "[]"))
        z_str = getattr(r, "zone", None)
        z_arr = np.asarray(json.loads(z_str), dtype=np.float64) if z_str else np.array([[0.0, 0.0, float(W), float(H)]])
        if z_arr.ndim != 2 or len(z_arr) == 0:
            z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)

        gt_pts, _ = _resample_in_zone(gt_raw, z_arr)
        pred_pts, _ = _resample_in_zone(pred_raw, z_arr)
        counts["n_wells"] += 1
        counts["n_gt"] += len(gt_pts)
        counts["n_pred_zone"] += len(pred_pts)

        gt_trees = [cKDTree(g) for g in gt_pts]
        all_gt_tree = cKDTree(np.vstack(gt_pts)) if gt_pts else None
        gt_bboxes = [(g[:, 0].min(), g[:, 1].min(), g[:, 0].max(), g[:, 1].max()) for g in gt_pts]

        cands = []
        p_meta = []
        for p_idx, pp in enumerate(pred_pts):
            if all_gt_tree is not None:
                d_all, _ = all_gt_tree.query(pp, k=1)
                prec_gt = float((d_all <= 4.5).mean())
            else:
                prec_gt = 0.0
            px0, py0 = float(pp[:, 0].min()), float(pp[:, 1].min())
            px1, py1 = float(pp[:, 0].max()), float(pp[:, 1].max())
            ys_i = np.clip(np.rint(pp[:, 1]).astype(np.int32), 0, H - 1)
            xs_i = np.clip(np.rint(pp[:, 0]).astype(np.int32), 0, W - 1)
            dark_ink_frac = float((img[ys_i, xs_i].min(axis=1) < 210).mean())
            p_meta.append((prec_gt, px1 - px0, py1 - py0, dark_ink_frac))

            p_tree = None
            for g_idx, (gx0, gy0, gx1, gy1) in enumerate(gt_bboxes):
                if px1 < gx0 - 8.0 or px0 > gx1 + 8.0 or py1 < gy0 - 8.0 or py0 > gy1 + 8.0:
                    continue
                dp, _ = gt_trees[g_idx].query(pp, k=1)
                prec_g = float((dp <= 4.5).mean())
                if prec_g < 0.15:
                    continue
                if p_tree is None:
                    p_tree = cKDTree(pp)
                dg, _ = p_tree.query(gt_pts[g_idx], k=1)
                rec_g = float((dg <= 4.5).mean())
                f_score = (2.0 * prec_g * rec_g / (prec_g + rec_g)) if (prec_g + rec_g) > 0.0 else 0.0
                if f_score >= 0.50:
                    cands.append((f_score, p_idx, g_idx))

        cands.sort(key=lambda t: -t[0])
        matched_p, matched_g = set(), set()
        for _, p_idx, g_idx in cands:
            if p_idx not in matched_p and g_idx not in matched_g:
                matched_p.add(p_idx)
                matched_g.add(g_idx)
        counts["n_matched"] += len(matched_p)

        for p_idx, (prec_gt, x_span, y_span, dark_ink_frac) in enumerate(p_meta):
            if p_idx in matched_p:
                continue
            if prec_gt >= 0.45:
                counts["spurious_fragment"] += 1
            elif x_span <= 10.0 or y_span <= 10.0:
                counts["spurious_grid_line"] += 1
            elif dark_ink_frac >= 0.35:
                counts["spurious_unannotated_ink"] += 1
            else:
                counts["spurious_bg_noise"] += 1
        del img
        gc.collect()

    n_spur = max(
        1,
        counts["spurious_fragment"]
        + counts["spurious_grid_line"]
        + counts["spurious_unannotated_ink"]
        + counts["spurious_bg_noise"],
    )
    tot_spur = (
        counts["spurious_fragment"]
        + counts["spurious_grid_line"]
        + counts["spurious_unannotated_ink"]
        + counts["spurious_bg_noise"]
    )
    return [
        f"\n=== REAL NEURAL SPURIOUS BREAKDOWN ({counts['n_wells']} wells | gt={counts['n_gt']} | pred_in_zone={counts['n_pred_zone']} | matched={counts['n_matched']} | spurious={tot_spur}) ===",
        f"  spurious_fragment       : {counts['spurious_fragment']:4d} ({100.0 * counts['spurious_fragment'] / n_spur:5.1f}%)",
        f"  spurious_grid_line      : {counts['spurious_grid_line']:4d} ({100.0 * counts['spurious_grid_line'] / n_spur:5.1f}%)",
        f"  spurious_unannotated_ink: {counts['spurious_unannotated_ink']:4d} ({100.0 * counts['spurious_unannotated_ink'] / n_spur:5.1f}%)",
        f"  spurious_bg_noise       : {counts['spurious_bg_noise']:4d} ({100.0 * counts['spurious_bg_noise'] / n_spur:5.1f}%)",
    ]


def _trace_b12_worker(item):
    wid, img_p, raw_npy_p, tta_npy_p = item
    img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    prob_raw = np.load(raw_npy_p)
    base_poly = baseline_from_prob(prob_raw, img, pixel_thresh=0.32)
    base_json = json.dumps([c for c in base_poly if len(c) >= 2], separators=(",", ":"))
    raw_jsons = {}
    for cfg in MASK_CONFIGS:
        hi, lo, pre_thin = cfg
        scored = extract_scored_curves_reeb(prob_raw, img, pixel_thresh=hi, lo_thresh=lo, pre_thin=pre_thin)
        for cf in CAND_CONFS:
            raw_jsons[(cfg, cf)] = json.dumps(format_curves_at_conf(scored, cf), separators=(",", ":"))
        del scored
    del prob_raw
    os.remove(raw_npy_p)

    prob_tta = np.load(tta_npy_p)
    tta_jsons = {}
    for cfg in TTA_AUDIT_CFGS:
        hi, lo, pre_thin = cfg
        scored = extract_scored_curves_reeb(prob_tta, img, pixel_thresh=hi, lo_thresh=lo, pre_thin=pre_thin)
        for cf in CAND_CONFS:
            tta_jsons[(cfg, cf)] = json.dumps(format_curves_at_conf(scored, cf), separators=(",", ":"))
        del scored
    del prob_tta, img
    os.remove(tta_npy_p)
    gc.collect()
    return wid, base_json, raw_jsons, tta_jsons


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
    print(f"Loaded {ckpt_path} on {len(devices)} device(s): {devices} | TILE_BATCH={TILE_BATCH} | TEST_TTA={TEST_USE_VFLIP_TTA}", flush=True)

    @torch.inference_mode()
    def predict_prob_u8(img_path: str, gpu_i: int, return_both_tta: bool = False):
        d, m = devices[gpu_i], nets[gpu_i]
        assert not m.training
        img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        H, W, _ = img.shape
        prob_raw = np.zeros((H, W), dtype=np.uint8)
        prob_tta = np.zeros((H, W), dtype=np.uint8) if return_both_tta else None
        gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)
        ov = 64
        th, tw = CROP_H - 2 * ov, CROP_W - 2 * ov
        tiles = [(y, x) for y in range(0, H, th) for x in range(0, W, tw)]
        for b0 in range(0, len(tiles), TILE_BATCH):
            sel = tiles[b0:b0 + TILE_BATCH]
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
                p1 = torch.sigmoid(m(t).float()[:, 0])
                if return_both_tta:
                    p_vf = torch.sigmoid(m(t.flip(2)).float()[:, 0]).flip(1)
                    pc1 = (p1 * 255.0).round().byte().cpu().numpy()
                    pc2 = (0.5 * (p1 + p_vf) * 255.0).round().byte().cpu().numpy()
                elif TEST_USE_VFLIP_TTA:
                    p_vf = torch.sigmoid(m(t.flip(2)).float()[:, 0]).flip(1)
                    pc1 = (0.5 * (p1 + p_vf) * 255.0).round().byte().cpu().numpy()
                else:
                    pc1 = (p1 * 255.0).round().byte().cpu().numpy()
            for j, (y, x) in enumerate(sel):
                hh, ww = min(th, H - y), min(tw, W - x)
                oy, ox = origins[j]
                prob_raw[y:y + hh, x:x + ww] = pc1[j, oy:oy + hh, ox:ox + ww]
                if return_both_tta:
                    prob_tta[y:y + hh, x:x + ww] = pc2[j, oy:oy + hh, ox:ox + ww]
        del img
        return (prob_raw, prob_tta) if return_both_tta else prob_raw

    # 1. Held-out `b12` (`n=80`) head-to-head comparison + `1x` vs `2x` TTA audit + spurious breakdown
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
        futs = [gpu_execs[i % len(devices)].submit(predict_prob_u8, p, i % len(devices), True) for i, p in enumerate(ch)]
        for p, fut in zip(ch, futs):
            wid = Path(p).stem
            prob_raw, prob_tta = fut.result()
            raw_p = f"/tmp/rogii_prob/{wid}_raw.npy"
            tta_p = f"/tmp/rogii_prob/{wid}_tta.npy"
            np.save(raw_p, prob_raw)
            np.save(tta_p, prob_tta)
            prob_files.append((wid, p, raw_p, tta_p))
            del prob_raw, prob_tta
        if c0 == 0 or (c0 + len(ch)) % 20 == 0 or (c0 + len(ch)) == len(val_paths):
            print(f"  b12 GPU probs {c0 + len(ch)}/{len(val_paths)} ({time.time()-t_global:.1f}s)", flush=True)

    cpu_pool = mp.get_context("spawn").Pool(processes=2, maxtasksperchild=4)
    b12_traces = list(cpu_pool.map(_trace_b12_worker, prob_files))

    base_sub = pd.DataFrame({"id": [t[0] for t in b12_traces], "curves": [t[1] for t in b12_traces]})
    base_det = metric.score_per_well(sol, base_sub, "id", details=True, n_jobs=1)
    base_pw = {k: (v[0] if v is not None else None) for k, v in base_det.items()}
    base_arr = np.array([v for v in base_det.values() if v is not None], dtype=np.float64)

    rng = np.random.default_rng(SEED)
    def _boot(pw_d):
        vals = np.array([v for v in pw_d.values() if v is not None], dtype=np.float64)
        bm = vals[rng.integers(0, len(vals), size=(10_000, len(vals)))].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return float(vals.mean()), float(bm.std(ddof=1)), float(lo), float(hi)

    def _paired(ref_d, cand_d):
        pkeys = sorted(k for k in ref_d if ref_d.get(k) is not None and cand_d.get(k) is not None)
        diffs = np.array([cand_d[k] - ref_d[k] for k in pkeys], dtype=np.float64)
        bd = diffs[rng.integers(0, len(pkeys), size=(10_000, len(pkeys)))].mean(axis=1)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        return float(np.mean([ref_d[k] for k in pkeys])), float(np.mean([cand_d[k] for k in pkeys])), float(diffs.mean()), float(bd.std(ddof=1)), float(lo), float(hi), float((bd > 0).mean())

    b_m, b_se, b_lo, b_hi = _boot(base_pw)
    report_lines = [
        f"=== ROGII PHASE 1 INFER v1 + REEB REPORT (ckpt={ckpt_path}, stem={REEB_MAX_STEM_H}, wg={int(REEB_GAP_MAX)}, caps={REEB_RESIDUAL_CAPS}, TILE_BATCH={TILE_BATCH}) ===",
        f"Baseline on resnet34d 1x prob (thr=0.32) [b12-oof-apriori]: curve_pq={b_m:.4f} (SE={b_se:.4f}, CI=[{b_lo:.4f}, {b_hi:.4f}], "
        f"pairs={base_arr[:,1].mean():.2f}, missed={base_arr[:,2].mean():.2f}, spurious={base_arr[:,3].mean():.2f})",
        "\n=== LEAN 12-CONFIG REEB GRID ON HELD-OUT `b12` (`n=80`, `1x` prob) ===",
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
                "curves": [t[2][(cfg, cf)] for t in b12_traces],
            })
            det = metric.score_per_well(sol, sub_hc, "id", details=True, n_jobs=1)
            grid_det[(cfg, cf)] = det
            grid_pw[(cfg, cf)] = {k: (v[0] if v is not None else None) for k, v in det.items()}
            arr = np.array([v for v in det.values() if v is not None], dtype=np.float64)
            tag = "[b12-oof-apriori]" if (cfg == (0.36, 0.20, False) and abs(cf - 0.50) < 1e-6) else "[b12-in-sample]"
            line = f"{cfg_lbl:20s} | {cf:.2f} | {tag:22s} | {arr[:,0].mean():8.4f} | {arr[:,1].mean():9.2f} | {arr[:,2].mean():10.2f} | {arr[:,3].mean():12.2f}"
            print(line, flush=True)
            report_lines.append(line)

    # Strictly nested 2-fold `(40 -> 40)` mask config & min_conf selection -> `[nested]` `[b12-oof]`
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
    rm_rb, cm_rb, dm_rb, se_rb, dlo_rb, dhi_rb, p_rb = _paired(base_pw, nested_pw)

    best_full = max(all_keys, key=lambda kk: np.mean([v for v in grid_pw[kk].values() if v is not None]))
    sel_cfg = best_full[0]
    sel_hi, sel_lo, sel_thin = sel_cfg
    sel_conf = best_full[1]

    summary_lines = [
        "\n=== STRICT [nested] [b12-oof] SCORE (file=train_curves_b12.csv, key=curve_pq) ===",
        f"  Reeb [nested] : curve_pq={nm:.4f} (SE={nse:.4f}, CI=[{nlo:.4f}, {nhi:.4f}], pairs={nested_det[:,1].mean():.2f}, missed={nested_det[:,2].mean():.2f}, spurious={nested_det[:,3].mean():.2f})",
        f"  Half choices  : for_A={best_for_a}, for_B={best_for_b}",
        f"  Reeb vs Base  : {rm_rb:.4f} -> {cm_rb:.4f} | delta={dm_rb:+.4f} (SE={se_rb:.4f}, CI=[{dlo_rb:+.4f}, {dhi_rb:+.4f}], P={p_rb:.4f})",
        "\n=== 2x V-FLIP TTA vs 1x PAIRED AUDIT (`b12`, at selected min_conf) ===",
    ]
    for acfg in TTA_AUDIT_CFGS:
        sub_tta = pd.DataFrame({"id": [t[0] for t in b12_traces], "curves": [t[3][(acfg, sel_conf)] for t in b12_traces]})
        det_tta = metric.score_per_well(sol, sub_tta, "id", details=True, n_jobs=1)
        pw_tta = {k: (v[0] if v is not None else None) for k, v in det_tta.items()}
        r_m, c_m, d_m, d_se, d_lo, d_hi, p_v = _paired(grid_pw[(acfg, sel_conf)], pw_tta)
        summary_lines.append(
            f"  cfg=({acfg[0]:.2f},None)@{sel_conf:.2f}: 1x={r_m:.4f} -> 2x_Vflip={c_m:.4f} | delta={d_m:+.4f} (SE={d_se:.4f}, CI=[{d_lo:+.4f}, {d_hi:+.4f}], P={p_v:.4f})"
        )

    b12_win_map = {t[0]: t[2][best_full] for t in b12_traces}
    pd.DataFrame({"id": list(sol["id"]), "curves": [b12_win_map[i] for i in sol["id"]]}).to_csv(
        "/kaggle/working/b12_v1_pred_curves.csv", index=False
    )
    summary_lines.extend(analyze_b12_spurious(sol, b12_win_map, b12_img))

    summary_lines.append("\n=== TOP 10 WORST `b12` WELLS (`curve_pq`, winning Reeb config) ===")
    summary_lines.append("wid      | n_gt | n_pred | base_pq | reeb_pq |  delta  | pairs | missed | spurious")
    summary_lines.append("-" * 82)
    worst = []
    win_det = grid_det[best_full]
    for r_row in sol.itertuples(index=False):
        wid = str(r_row.id)
        dr = win_det.get(wid)
        if dr is None:
            continue
        bpq = float(base_pw[wid]) if base_pw.get(wid) is not None else float("nan")
        n_gt_w = len(json.loads(r_row.curves))
        n_pr_w = len(json.loads(b12_win_map[wid]))
        worst.append((float(dr[0]), bpq, wid, n_gt_w, n_pr_w, dr))
    worst.sort(key=lambda t: t[0])
    for rpq, bpq, wid, n_gt_w, n_pr_w, dr in worst[:10]:
        summary_lines.append(
            f"{wid:8s} | {n_gt_w:4d} | {n_pr_w:6d} | {bpq:7.4f} | {rpq:7.4f} | {rpq - bpq:+7.4f} | {dr[1]:5.1f} | {dr[2]:6.1f} | {dr[3]:8.1f}"
        )

    summary_lines.append(
        f"\nSelected test config: hi={sel_hi:.2f}, lo={sel_lo}, pre_thin={sel_thin}, min_conf={sel_conf:.2f}, TEST_TTA={TEST_USE_VFLIP_TTA} -> running 1,000 test wells..."
    )
    for l in summary_lines:
        print(l, flush=True)
        report_lines.append(l)

    with open("/kaggle/working/infer_v1_reeb_report.txt", "w", encoding="utf-8") as rf:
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
        futs = [gpu_execs[i % len(devices)].submit(predict_prob_u8, p, i % len(devices), False) for i, p in enumerate(ch)]
        for wid_p, rp in waiting:
            _, out_json = rp.get()
            pred_map[wid_p] = out_json
        new_waiting = []
        for p, f in zip(ch, futs):
            wid = Path(p).stem
            prob_u8 = f.result()
            npy_p = f"/tmp/rogii_test_prob/{wid}.npy"
            np.save(npy_p, prob_u8)
            del prob_u8
            new_waiting.append((wid, cpu_pool.apply_async(_trace_test_worker, ((wid, p, npy_p, sel_hi, sel_lo, sel_thin, sel_conf),))))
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
    cpu_pool.close()
    cpu_pool.join()
    for ex in gpu_execs:
        ex.shutdown(wait=True)
    print(f"DONE in {(time.time()-t_global)/60:.1f} min -> /kaggle/working/submission.csv.zip", flush=True)
