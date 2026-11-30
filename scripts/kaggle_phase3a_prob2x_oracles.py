# Self-contained Kaggle GPU (`2x T4`) Phase 3a Exact `prob2x` Diagnostic & Clean Oracle Ceilings
# Runs strictly on `b12-dev280` (keeping `holdout135` 100% locked/untouched) with `resnet34d_b01_b10_ema.pt` (`sha256=87af2f3f...`).
# Delivers:
#   1. Paired `1x` vs `2x` V-flip TTA check at frozen `B0_v7_ref` `(0.65, 0.42) @ 0.74`.
#   2. Exact `y=0`-aligned `1600px` window forensics (verified `max |local_pq - official_metric_pq| == 0`):
#      - Single-GT vs Multi-GT window breakdown
#      - Matched-pair `F`, `prec`, `rec` quantiles (`p10/p25/p50/p75/p90`) + `PQ_if_F=1.0` numerator gap
#      - Disjoint 7-bucket `missed` waterfall + 6-bucket `spurious` breakdown (sum == exact totals)
#      - GT Centerline Hole Census (`prob2x < 0.42`, `3x3-max < 0.42`, `< 0.25`) + 4 hole contexts
#   3. Clean, non-hallucinating oracle ladder decomposing `0.7030 -> 1.0000`:
#      `B0_v7_2x` -> `O_r_win_on_B0` -> `O_ranker_global_all` -> `O_ranker_win_all`
#      -> `O_linker_1to1_042 [nested]` / `O_linker_mult_042 [nested]`
#      -> `O_both_1to1_042` -> `O_both_mult_042` -> `O_both_mult_025`
#      -> `O_mask_hyst042` -> `O_mask_p30` -> `O_mask_p20` -> `1.0000`.
from __future__ import annotations

from collections import deque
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
TMP_PROB_DIR = "/tmp/rogii_phase3a_prob"

TAU = 4.0
STEP = 1.0
MIN_LEN = 50
PAIR_F_MIN = 0.5
WINDOW = 1600
MAX_CURVES = 300
MAX_POINTS = 4_800_000
MAX_CURVE_LENGTH = 1_500_000.0
INF = 1e6

SEL_HI = 0.65
SEL_LO = 0.42
SEL_CONF = 0.74
CAND_CONFS = [0.60, 0.68, 0.74, 0.78, 0.82]

MISSED_BUCKETS = (
    "1_neural_fn",
    "2_hyst_thresh_fn",
    "3_reeb_or_minlen_fn",
    "4_ranker_filtered",
    "5_shared_stem_stolen",
    "6_chimera_or_merged",
    "7_over_fragmented",
)
SPUR_BUCKETS = (
    "1_dup_of_matched_gt",
    "2_frag_of_unmatched_gt",
    "3_mixed_multi_gt_chimera",
    "4_grid_line",
    "5_unannotated_ink",
    "6_bg_noise",
)
HOLE_CTX_KEYS = (
    "1_at_gt_crossing_or_close",
    "2_at_horiz_or_wrap",
    "3_dashed_white_gap",
    "4_faint_or_grid_ink",
)
HOLE_LEN_KEYS = ("3..10", "11..40", "41..150", ">150")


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
    """Deterministic 3-way partition matching Phase 2a/2b: seen80 + fresh200 = dev280; holdout135 untouched."""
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
    """Sort (wid, img_p, gt_c, gt_z) tuples by descending H * W via TIFF header read."""
    sized: list[tuple[int, tuple[str, str, str, str]]] = []
    for row in rows:
        with Image.open(row[1]) as im:
            w, h = im.size
        sized.append((int(h) * int(w), row))
    sized.sort(key=lambda t: (-t[0], t[1][0]))
    return [row for _, row in sized]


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


class BlendStripAccumulatorDual:
    """Rolling-buffer logit blender emitting both `prob1x` and `prob2x` in one GPU pass."""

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
        hh, ww = logit2_hw.shape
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


# --- Shared Metric & Geometry Helpers ---

def _prepare_metric_dir() -> str:
    src_metric = Path(find("metric.py"))
    dst_dir = Path("/tmp/rogii_metric_p3a")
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


def cap_part_length(poly: list, max_len: float = MAX_CURVE_LENGTH) -> list:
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


def slice_curves_by_window(
    curves: list,
    window_h: float = float(WINDOW),
    eps_y: float = 0.01,
) -> dict[int, list[list[np.ndarray]]]:
    """Split each curve across global `y = window_h * k` planes using exact segment clipping."""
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
                    ta = (ya - y0) / dy
                    tb = (yb - y0) / dy
                    t0 = max(0.0, min(ta, tb))
                    t1 = min(1.0, max(ta, tb))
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
    round_decimals: int | None = 1,
    max_curves: int = MAX_CURVES,
) -> tuple[list, int]:
    """Pack per-window curve pieces into minimal recycled slots joined across windows via `None`."""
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
    out = []
    for s in slots:
        if not s:
            continue
        c = cap_part_length(s)
        if sum(1 for pt in c if pt is not None) >= 2:
            out.append(c)
    return out, len(out)


def _sample_curve(arrays: list[np.ndarray]):
    k = len(arrays)
    lens = np.array([len(a) for a in arrays])
    P = np.concatenate(arrays)
    pid = np.repeat(np.arange(k), lens)
    same = pid[1:] == pid[:-1]
    seg = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(np.where(same, seg, 2.0))])
    first = np.cumsum(lens) - lens
    last = first + lens - 1
    length = s[last] - s[first]
    n = np.ceil(length / STEP).astype(np.int64) + 1
    part = np.repeat(np.arange(k), n)
    j = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    is_last = j == n[part] - 1
    S = np.where(is_last, s[last][part], s[first][part] + j * STEP)
    return np.column_stack([np.interp(S, s, P[:, 0]), np.interp(S, s, P[:, 1])]), part


class _Sampled:
    __slots__ = ("pts", "part", "order", "ys")

    def __init__(self, pts, part=None):
        self.pts = pts
        self.part = np.zeros(len(pts), np.int32) if part is None else part
        self.order = np.argsort(pts[:, 1], kind="stable")
        self.ys = pts[self.order, 1]


def _clip_window(sp: _Sampled, zone: np.ndarray) -> np.ndarray:
    ya, yb = zone[:, 1].min(), zone[:, 3].max()
    lo, hi = np.searchsorted(sp.ys, ya, "left"), np.searchsorted(sp.ys, yb, "right")
    if hi <= lo:
        return sp.pts[:0]
    idx = np.sort(sp.order[lo:hi])
    pts = sp.pts[idx]
    inside = np.zeros(len(pts), bool)
    for x0, y0, x1, y1 in zone:
        inside |= (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    if not inside.any():
        return pts[:0]
    contiguous = np.concatenate([[False], (np.diff(idx) == 1) & (sp.part[idx][1:] == sp.part[idx][:-1])])
    start = inside & ~(np.concatenate([[False], inside[:-1]]) & contiguous)
    run = np.cumsum(start)
    counts = np.bincount(run[inside], minlength=run[-1] + 1)
    keep = inside & (counts[run] >= MIN_LEN / STEP)
    return pts[keep]


def _parse_parts_list(curves: list) -> list[list[np.ndarray]]:
    out = []
    for c in curves:
        parts = [a for a in _split_parts_np(c) if len(a) >= 2]
        if parts:
            out.append(parts)
    return out


class _PartsIndexed:
    def __init__(self, curves: list):
        self.raw = _parse_parts_list(curves)
        self.sampled = [_Sampled(*_sample_curve(arrays)) for arrays in self.raw]
        self.ymin = np.array([sp.ys[0] for sp in self.sampled]) if self.sampled else np.zeros(0)
        self.ymax = np.array([sp.ys[-1] for sp in self.sampled]) if self.sampled else np.zeros(0)

    def window(self, zone: np.ndarray) -> list[tuple[int, np.ndarray]]:
        cand = np.flatnonzero((self.ymax >= zone[:, 1].min()) & (self.ymin <= zone[:, 3].max()))
        out = []
        for i in cand.tolist():
            pts = _clip_window(self.sampled[i], zone)
            if len(pts) >= MIN_LEN / STEP:
                out.append((i, pts))
        return out


def _compute_prf_matrices(g_pts_list: list[np.ndarray], p_pts_list: list[np.ndarray], tau: float = TAU):
    n_g, n_p = len(g_pts_list), len(p_pts_list)
    if n_g == 0 or n_p == 0:
        z = np.zeros((n_p, n_g), dtype=np.float64)
        return z, z.copy(), z.copy()
    reach = tau + 1e-9
    gl = np.array([len(g) for g in g_pts_list], dtype=np.float64)
    pl = np.array([len(p) for p in p_pts_list], dtype=np.float64)
    tg = cKDTree(np.concatenate(g_pts_list), balanced_tree=False, compact_nodes=False)
    tp = cKDTree(np.concatenate(p_pts_list), balanced_tree=False, compact_nodes=False)
    if tp.count_neighbors(tg, reach) > 5_000_000:
        prec = np.zeros((n_p, n_g), dtype=np.float64)
        rec = np.zeros((n_p, n_g), dtype=np.float64)
        g_trees = [cKDTree(g) for g in g_pts_list]
        for pi, pp in enumerate(p_pts_list):
            pt = cKDTree(pp)
            for gi, gt_pts in enumerate(g_pts_list):
                prec[pi, gi] = float(np.isfinite(g_trees[gi].query(pp, distance_upper_bound=reach)[0]).mean())
                rec[pi, gi] = float(np.isfinite(pt.query(gt_pts, distance_upper_bound=reach)[0]).mean())
    else:
        g_of = np.repeat(np.arange(n_g), gl.astype(np.int64))
        p_of = np.repeat(np.arange(n_p), pl.astype(np.int64))
        m = tp.sparse_distance_matrix(tg, reach, output_type="ndarray")
        i, j = m["i"], m["j"]
        u = np.unique(i * n_g + g_of[j])
        prec = np.bincount(p_of[u // n_g] * n_g + u % n_g, minlength=n_p * n_g).reshape(n_p, n_g) / pl[:, None]
        u = np.unique(j * n_p + p_of[i])
        rec = np.bincount(g_of[u // n_p] * n_p + u % n_p, minlength=n_p * n_g).reshape(n_g, n_p).T / gl[None, :]
    tot = prec + rec
    F = np.where(tot > 0.0, 2.0 * prec * rec / np.where(tot > 0.0, tot, 1.0), 0.0)
    return prec, rec, F


def _assign_from_f(F_raw: np.ndarray):
    F = F_raw.copy()
    F[F < PAIR_F_MIN] = 0.0
    n_p, n_g = F.shape
    if n_p == 0:
        return 0.0, {}, {}, 0, n_g, 0
    r, c = linear_sum_assignment(-F)
    ok = F[r, c] >= PAIR_F_MIN
    p_to_g, g_to_p = {}, {}
    f_sum = 0.0
    for ri, ci, is_ok in zip(r.tolist(), c.tolist(), ok.tolist()):
        if is_ok:
            p_to_g[ri] = ci
            g_to_p[ci] = ri
            f_sum += float(F[ri, ci])
    pairs = len(p_to_g)
    missed = n_g - pairs
    spurious = n_p - pairs
    val = f_sum / (pairs + 0.5 * missed + 0.5 * spurious)
    return val, p_to_g, g_to_p, pairs, missed, spurious


# --- Fast Exact Mask Coverage & `O_mask` Builder ---

_OFFSET_CACHE: dict[float, list[tuple[int, int]]] = {}


def _tau_offsets(tau: float) -> list[tuple[int, int]]:
    key = round(float(tau), 6)
    if key not in _OFFSET_CACHE:
        r_max = int(math.ceil(tau + 0.5))
        reach2 = (tau + 1e-9) ** 2
        offs = []
        for dy in range(-r_max, r_max + 1):
            for dx in range(-r_max, r_max + 1):
                dx_min = max(0.0, abs(dx) - 0.5)
                dy_min = max(0.0, abs(dy) - 0.5)
                if dx_min * dx_min + dy_min * dy_min <= reach2:
                    offs.append((dx, dy))
        _OFFSET_CACHE[key] = offs
    return _OFFSET_CACHE[key]


def _mask_covered_bool(pts: np.ndarray, mask: np.ndarray, tau: float = TAU) -> np.ndarray:
    """Bit-identical to `cKDTree(fg_coords).query(pts, distance_upper_bound=tau+1e-9) <= tau` without building KDTrees."""
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    H, W = mask.shape
    out = np.zeros(n, dtype=bool)
    if not mask.any():
        return out
    reach2 = (tau + 1e-9) ** 2
    offs = _tau_offsets(tau)
    chunk = 16384
    for s0 in range(0, n, chunk):
        c = pts[s0:s0 + chunk]
        cx = c[:, 0]
        cy = c[:, 1]
        ix = np.rint(cx).astype(np.int32)
        iy = np.rint(cy).astype(np.int32)
        hit = np.zeros(len(c), dtype=bool)
        for dx, dy in offs:
            px = ix + dx
            py = iy + dy
            inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
            px_c = np.clip(px, 0, W - 1)
            py_c = np.clip(py, 0, H - 1)
            d2 = (px.astype(np.float64) - cx) ** 2 + (py.astype(np.float64) - cy) ** 2
            hit |= inb & (d2 <= reach2) & mask[py_c, px_c]
        out[s0:s0 + chunk] = hit
    return out


def build_o_mask_curves(gt_curves: list, mask: np.ndarray, tau: float = TAU) -> list:
    """Intersect each GT curve with foreground mask (precision=1 upper bound on detected mask pixels)."""
    out = []
    for c in gt_curves:
        parts = _split_parts_np(c)
        if not parts:
            continue
        runs_pts: list[list[list[float]]] = []
        for arr in parts:
            s_pts, _ = _sample_curve([arr])
            if len(s_pts) < 2:
                continue
            cov = _mask_covered_bool(s_pts, mask, tau=tau)
            if not cov.any():
                continue
            padded = np.concatenate([[False], cov, [False]])
            starts = np.flatnonzero(padded[1:] & ~padded[:-1])
            ends = np.flatnonzero(~padded[1:] & padded[:-1])
            for s0, s1 in zip(starts.tolist(), ends.tolist()):
                if s1 - s0 >= 2:
                    simp = _simplify_poly(s_pts[s0:s1], 0.25)
                    runs_pts.append(np.round(simp, 2).tolist())
        if not runs_pts:
            continue
        poly = []
        for rp in runs_pts:
            if poly:
                poly.append(None)
            poly.extend(rp)
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
            out.append(poly)
    return out[:MAX_CURVES]


# --- Reeb Graph Core & Oracle Construction ---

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
    linear_rank: bool = True,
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


def build_reeb_arcs_state_prob(
    fg: np.ndarray,
    image: np.ndarray | None = None,
    prob_u8: np.ndarray | None = None,
    absorb_h: int = 8,
    stub_h: int = 3,
    max_stem_h: int = 1200,
    max_super_zone_h: int = 1500,
    max_hops: int = 8,
    max_super_deg: int = 28,
    vel_win: int = 8,
) -> dict:
    """Build atomic Reeb arcs & crossing zones (`max_stem_h=0` keeps shared stems intact as arcs)."""
    run_y, run_x0, run_x1, row_ptr, _, H_sub = _extract_runs(fg)
    n_runs = len(run_y)
    if n_runs < 10:
        return {"empty": True}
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

    return {
        "empty": len(arcs) == 0,
        "arcs": arcs,
        "n_zones": n_zones,
        "zone_in": zone_in,
        "zone_out": zone_out,
        "zone_row_runs": zone_row_runs,
        "run_x0": run_x0,
        "run_x1": run_x1,
    }


def _zone_bridge_pts_from_state(zone_row_runs: list, run_x0: np.ndarray, run_x1: np.ndarray, zid: int, p_start: np.ndarray, p_end: np.ndarray) -> np.ndarray | None:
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
                if d < best_d:
                    best_d, best_x = d, xc
            out_p.append([best_x, float(yr)])
        else:
            out_p.append([x_lin, float(yr)])
    return np.asarray(out_p, dtype=np.float64) if out_p else None


def link_subset_arcs_reeb_v7(
    state: dict,
    allowed_arc_ids: set[int] | None = None,
    image: np.ndarray | None = None,
    enable_residual_caps: bool = True,
    max_zone_cost: float = 12.0,
    min_track_len: float = 120.0,
    gap_max: float = 2500.0,
    gap_dx_base: float = 20.0,
    gap_dx_slope: float = 0.08,
    col_max: float = 110.0,
    dp_tol: float = 1.0,
) -> list[tuple[float, float, list]]:
    """Run exact Reeb v7 zone + Stage-2 linking restricted to `allowed_arc_ids` (all arcs if None)."""
    if state.get("empty", True):
        return []
    arcs = state["arcs"]
    allowed = set(range(len(arcs))) if allowed_arc_ids is None else set(allowed_arc_ids)
    if not allowed:
        return []
    n_zones = state["n_zones"]
    zone_in, zone_out = state["zone_in"], state["zone_out"]
    zone_row_runs = state["zone_row_runs"]
    run_x0, run_x1 = state["run_x0"], state["run_x1"]

    next_arc, prev_arc, same_side_caps = {}, {}, []
    for zid in range(n_zones):
        in_list = [a for a in zone_in.get(zid, []) if a in allowed]
        out_list = [b for b in zone_out.get(zid, []) if b in allowed]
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

    stitched_seqs, visited_s = [], set()
    ordered_allowed = sorted(allowed)
    for pass_u in (True, False):
        for a_i in ordered_allowed:
            if a_i not in visited_s and ((a_i not in prev_arc) if pass_u else True):
                seq, cur = [], a_i
                while cur is not None and cur in allowed and cur not in visited_s:
                    visited_s.add(cur); seq.append(cur); cur = next_arc.get(cur)
                stitched_seqs.append(seq)
    super_curves, arc_to_sc = [], {}
    for seq in stitched_seqs:
        pts_blocks, col_blocks = [], []
        for idx_s, a_id in enumerate(seq):
            if idx_s > 0:
                bp = _zone_bridge_pts_from_state(zone_row_runs, run_x0, run_x1, arcs[seq[idx_s - 1]]["out_z"], arcs[seq[idx_s - 1]]["pts"][-1], arcs[a_id]["pts"][0])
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
    return scored_tracks


def extract_reeb_v7_from_fg(fg: np.ndarray, image: np.ndarray | None = None, prob_u8: np.ndarray | None = None) -> list[tuple[float, float, list]]:
    state = build_reeb_arcs_state_prob(fg, image=image, prob_u8=prob_u8, max_stem_h=1200)
    return link_subset_arcs_reeb_v7(state, allowed_arc_ids=None, image=image)


def apply_oracle_r_win(curves: list, gt_curves: list, zone_arr: np.ndarray, round_decimals: int | None = 1) -> list:
    """Oracle Window Ranker (R-win): in each `1600px` window with GT, keep ONLY pred pieces winning `_assign`."""
    G_all = _PartsIndexed(gt_curves)
    P_all = _PartsIndexed(curves)
    per_curve_win = [slice_curves_by_window([c], window_h=float(WINDOW)) for c in curves]
    kept_win_pieces: dict[int, list[list[np.ndarray]]] = {}
    for ya in np.arange(math.floor(zone_arr[:, 1].min() / WINDOW) * WINDOW, zone_arr[:, 3].max(), WINDOW):
        zc = zone_arr.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        Gw = G_all.window(zc)
        if not Gw:
            continue
        Pw = P_all.window(zc)
        if not Pw:
            continue
        _, _, F = _compute_prf_matrices([g[1] for g in Gw], [p[1] for p in Pw], tau=TAU)
        _, p_to_g, _, _, _, _ = _assign_from_f(F)
        k = int(round(ya / WINDOW))
        slot_list = kept_win_pieces.setdefault(k, [])
        for pi in sorted(p_to_g.keys()):
            orig_cid = Pw[pi][0]
            slot_list.extend(per_curve_win[orig_cid].get(k, []))
    packed, _ = pack_window_pieces_to_slots(kept_win_pieces, round_decimals=round_decimals)
    return packed


def _compute_arc_purity_matrix(arcs: list[dict], gt_curves: list, tau: float = TAU) -> tuple[np.ndarray, list[cKDTree | None]]:
    """Compute exact `[n_arcs, n_gt]` purity (precision within `tau`) using 1.0px-sampled arcs & GTs."""
    n_arcs = len(arcs)
    n_gt = len(gt_curves)
    gt_trees: list[cKDTree | None] = []
    gt_pts_list: list[np.ndarray] = []
    gt_ids_present: list[int] = []
    for gi, gc_poly in enumerate(gt_curves):
        pts_l = [_sample_curve([a])[0] for a in _split_parts_np(gc_poly)]
        if pts_l:
            g_arr = np.vstack(pts_l)
            gt_trees.append(cKDTree(g_arr))
            gt_pts_list.append(g_arr)
            gt_ids_present.append(gi)
        else:
            gt_trees.append(None)

    purity = np.zeros((n_arcs, n_gt), dtype=np.float64)
    if n_arcs == 0 or not gt_ids_present:
        return purity, gt_trees

    arc_pts_list = [_sample_curve([a["pts"]])[0] for a in arcs]
    al = np.array([len(p) for p in arc_pts_list], dtype=np.int64)
    gl = np.array([len(g) for g in gt_pts_list], dtype=np.int64)
    ta = cKDTree(np.concatenate(arc_pts_list), balanced_tree=False, compact_nodes=False)
    tg = cKDTree(np.concatenate(gt_pts_list), balanced_tree=False, compact_nodes=False)
    reach = tau + 1e-9
    n_sub = len(gt_ids_present)
    if ta.count_neighbors(tg, reach) > 10_000_000:
        for ai, ap in enumerate(arc_pts_list):
            for col_j, gi in enumerate(gt_ids_present):
                purity[ai, gi] = float(np.isfinite(gt_trees[gi].query(ap, distance_upper_bound=reach)[0]).mean())
    else:
        a_of = np.repeat(np.arange(n_arcs, dtype=np.int64), al)
        g_of = np.repeat(np.arange(n_sub, dtype=np.int64), gl)
        m = ta.sparse_distance_matrix(tg, reach, output_type="ndarray")
        u = np.unique(m["i"] * n_sub + g_of[m["j"]])
        counts = np.bincount(a_of[u // n_sub] * n_sub + (u % n_sub), minlength=n_arcs * n_sub).reshape(n_arcs, n_sub)
        purity[:, gt_ids_present] = counts / np.maximum(1, al[:, None])
    return purity, gt_trees


def _stitch_gt_oracle_tracks(
    state: dict,
    purity: np.ndarray,
    gt_trees: list[cKDTree | None],
    mult: bool,
    purity_thr: float = 0.70,
    max_zone_dy: float = 120.0,
) -> tuple[list[tuple[float, float, list]], set[int], int]:
    """Build GT-purity-guarded oracle tracks across intact arcs + verified pure crossing bridges."""
    if state.get("empty", True) or purity.shape[1] == 0:
        return [], set(), 0
    arcs = state["arcs"]
    zone_row_runs = state["zone_row_runs"]
    run_x0, run_x1 = state["run_x0"], state["run_x1"]
    n_arcs, n_gt = purity.shape
    n_mult2_arcs = int(((purity >= purity_thr).sum(axis=1) >= 2).sum())

    gt_to_arcs: list[list[int]] = [[] for _ in range(n_gt)]
    used_arc_ids: set[int] = set()
    if mult:
        for ai in range(n_arcs):
            gs = np.flatnonzero(purity[ai] >= purity_thr)
            if len(gs) > 0:
                used_arc_ids.add(ai)
                for gi in gs.tolist():
                    gt_to_arcs[gi].append(ai)
    else:
        for ai in range(n_arcs):
            gi = int(np.argmax(purity[ai]))
            if purity[ai, gi] >= purity_thr:
                used_arc_ids.add(ai)
                gt_to_arcs[gi].append(ai)

    scored_tracks: list[tuple[float, float, list]] = []
    reach = TAU + 1e-9

    for gi in range(n_gt):
        A_g = gt_to_arcs[gi]
        gt_tr = gt_trees[gi]
        if not A_g or gt_tr is None:
            continue
        A_g_set = set(A_g)
        by_zone_in: dict[int, list[int]] = {}
        by_zone_out: dict[int, list[int]] = {}
        for ai in A_g:
            oz, iz = arcs[ai]["out_z"], arcs[ai]["in_z"]
            if oz >= 0:
                by_zone_in.setdefault(oz, []).append(ai)
            if iz >= 0:
                by_zone_out.setdefault(iz, []).append(ai)

        next_g: dict[int, int] = {}
        prev_g: dict[int, int] = {}
        bridges: dict[tuple[int, int], np.ndarray | None] = {}

        for zid in sorted(set(by_zone_in.keys()) & set(by_zone_out.keys())):
            in_l = by_zone_in[zid]
            out_l = by_zone_out[zid]
            ni, no = len(in_l), len(out_l)
            C = np.full((ni, no), INF, dtype=np.float64)
            loc_bp: dict[tuple[int, int], np.ndarray | None] = {}
            for ii, a in enumerate(in_l):
                pa = arcs[a]["pts"][-1]
                for jj, b in enumerate(out_l):
                    if a == b:
                        continue
                    pb = arcs[b]["pts"][0]
                    dy_raw = float(pb[1] - pa[1])
                    if dy_raw < -2.0 or dy_raw > max_zone_dy:
                        continue
                    bp = _zone_bridge_pts_from_state(zone_row_runs, run_x0, run_x1, zid, pa, pb)
                    if bp is not None and len(bp) >= 1:
                        seg_chk = np.vstack([pa[None, :], bp, pb[None, :]])
                        chk_pts, _ = _sample_curve([seg_chk])
                        bp_pur = float(np.isfinite(gt_tr.query(chk_pts, distance_upper_bound=reach)[0]).mean())
                    else:
                        if math.hypot(float(pb[0] - pa[0]), float(pb[1] - pa[1])) > 120.0:
                            continue
                        seg_chk = np.vstack([pa[None, :], pb[None, :]])
                        chk_pts, _ = _sample_curve([seg_chk]) if math.hypot(float(pb[0] - pa[0]), float(pb[1] - pa[1])) > 0.2 else (seg_chk, None)
                        bp_pur = float(np.isfinite(gt_tr.query(chk_pts, distance_upper_bound=reach)[0]).mean())
                    if bp_pur < purity_thr:
                        continue
                    loc_bp[(a, b)] = bp
                    C[ii, jj] = max(0.0, dy_raw) + 0.1 * abs(float(pb[0] - pa[0]))
            slack = np.full((ni, ni), INF, dtype=np.float64)
            np.fill_diagonal(slack, 500.0)
            ri, ci = linear_sum_assignment(np.hstack([C, slack]))
            for r_i, c_i in zip(ri.tolist(), ci.tolist()):
                if c_i < no and C[r_i, c_i] < 500.0:
                    a, b = in_l[r_i], out_l[c_i]
                    next_g[a] = b
                    prev_g[b] = a
                    bridges[(a, b)] = loc_bp[(a, b)]

        visited_g: set[int] = set()
        seqs_g: list[list[int]] = []
        for pass_u in (True, False):
            for a_i in sorted(A_g_set):
                if a_i not in visited_g and ((a_i not in prev_g) if pass_u else True):
                    seq, cur = [], a_i
                    while cur is not None and cur not in visited_g:
                        visited_g.add(cur)
                        seq.append(cur)
                        cur = next_g.get(cur)
                    if seq:
                        seqs_g.append(seq)

        poly: list = []
        total_arc = 0.0
        conf_sum = 0.0
        n_px = 0
        for b_idx, seq in enumerate(seqs_g):
            pts_blocks: list[np.ndarray] = []
            for s_idx, a_id in enumerate(seq):
                if s_idx > 0:
                    bp = bridges.get((seq[s_idx - 1], a_id))
                    if bp is not None and len(bp) >= 1:
                        pts_blocks.append(bp)
                pts_blocks.append(arcs[a_id]["pts"])
                conf_sum += arcs[a_id]["conf_sum"]
                n_px += arcs[a_id]["n_px"]
            block_pts = np.concatenate(pts_blocks, axis=0) if len(pts_blocks) > 1 else pts_blocks[0]
            block_simp = np.round(_simplify_poly(block_pts, 0.5), 1)
            total_arc += _arc_length(block_pts)
            if len(block_simp) >= 2:
                if poly:
                    poly.append(None)
                poly.extend(block_simp.tolist())
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
            scored_tracks.append((conf_sum / max(1, n_px), total_arc, poly))

    return scored_tracks, used_arc_ids, n_mult2_arcs


def build_non_destructive_gt_oracles(
    gt_curves: list,
    zone_arr: np.ndarray,
    img: np.ndarray,
    prob2x: np.ndarray,
    fg_2x_042: np.ndarray,
) -> dict:
    """Construct clean, non-hallucinating `1to1` and `mult` (`I4`) linker + both oracles on `prob2x`."""
    state_042 = build_reeb_arcs_state_prob(fg_2x_042, image=img, prob_u8=prob2x, absorb_h=8, stub_h=3, max_stem_h=0)
    fg_2x_025 = hysteresis_mask(prob2x, hi_thr=0.55, lo_thr=0.25)
    state_025 = build_reeb_arcs_state_prob(fg_2x_025, image=img, prob_u8=prob2x, absorb_h=8, stub_h=3, max_stem_h=0)
    del fg_2x_025

    n_arcs_042 = len(state_042["arcs"]) if not state_042.get("empty", True) else 0
    purity_042, gt_trees = _compute_arc_purity_matrix(state_042.get("arcs", []), gt_curves, tau=TAU)
    purity_025, _ = _compute_arc_purity_matrix(state_025.get("arcs", []), gt_curves, tau=TAU)

    gt_tracks_1to1, used_1to1, n_mult2_042 = _stitch_gt_oracle_tracks(state_042, purity_042, gt_trees, mult=False, purity_thr=0.70)
    gt_tracks_mult, used_mult, _ = _stitch_gt_oracle_tracks(state_042, purity_042, gt_trees, mult=True, purity_thr=0.70)
    gt_tracks_mult_025, _, n_mult2_025 = _stitch_gt_oracle_tracks(state_025, purity_025, gt_trees, mult=True, purity_thr=0.70)

    all_042_ids = set(range(n_arcs_042))
    resid_1to1 = link_subset_arcs_reeb_v7(state_042, all_042_ids - used_1to1, image=img, min_track_len=120.0, dp_tol=1.0)
    resid_mult = link_subset_arcs_reeb_v7(state_042, all_042_ids - used_mult, image=img, min_track_len=120.0, dp_tol=1.0)

    comb_1to1 = [t for t in gt_tracks_1to1 if t[1] >= 120.0] + resid_1to1
    comb_mult = [t for t in gt_tracks_mult if t[1] >= 120.0] + resid_mult

    o_linker_1to1_by_cf = {cf: format_curves_at_conf(comb_1to1, cf, linear_rank=True) for cf in CAND_CONFS}
    o_linker_mult_by_cf = {cf: format_curves_at_conf(comb_mult, cf, linear_rank=True) for cf in CAND_CONFS}

    o_both_1to1 = apply_oracle_r_win([t[2] for t in gt_tracks_1to1], gt_curves, zone_arr, round_decimals=1)
    o_both_mult = apply_oracle_r_win([t[2] for t in gt_tracks_mult], gt_curves, zone_arr, round_decimals=1)
    o_both_mult_025 = apply_oracle_r_win([t[2] for t in gt_tracks_mult_025], gt_curves, zone_arr, round_decimals=1)

    return {
        "n_arcs_042": n_arcs_042,
        "n_mult2_042": n_mult2_042,
        "n_arcs_025": len(state_025["arcs"]) if not state_025.get("empty", True) else 0,
        "n_mult2_025": n_mult2_025,
        "O_both_1to1_042": o_both_1to1,
        "O_both_mult_042": o_both_mult,
        "O_both_mult_025": o_both_mult_025,
        "O_linker_1to1_042": o_linker_1to1_by_cf,
        "O_linker_mult_042": o_linker_mult_by_cf,
    }


# --- Exact `y=0`-Aligned Forensics & GT Hole Census ---

def analyze_prob2x_windows_exact(
    gt_curves: list,
    b0_curves: list,
    raw_scored_all: list[tuple[float, float, list]],
    prob2x: np.ndarray,
    fg_p20: np.ndarray,
    fg_hyst042: np.ndarray,
    zone_arr: np.ndarray,
    img: np.ndarray,
) -> tuple[dict, list]:
    """Exact `y=0`-aligned `1600px` window forensics, matched-pair F stats, hole census & global-raw winner IDs."""
    H, W = prob2x.shape
    prob2x_dil3 = cv2.dilate(prob2x, np.ones((3, 3), dtype=np.uint8))
    dark_mask = img.min(axis=2) < 210
    lo_u8_042 = int(round(0.42 * 255))  # 107
    lo_u8_025 = int(round(0.25 * 255))  # 64

    raw_entries = [
        (float(mc), float(arc), cap_part_length(poly))
        for mc, arc, poly in raw_scored_all
        if sum(1 for pt in poly if pt is not None) >= 2
    ]
    raw_curves_all = [t[2] for t in raw_entries]

    G_all = _PartsIndexed(gt_curves)
    P_b0 = _PartsIndexed(b0_curves)
    P_raw = _PartsIndexed(raw_curves_all)

    missed_cnt = {k: 0 for k in MISSED_BUCKETS}
    spur_cnt = {k: 0 for k in SPUR_BUCKETS}
    hole_ctx = {k: 0 for k in HOLE_CTX_KEYS}
    hole_len = {k: 0 for k in HOLE_LEN_KEYS}
    gt_hole_hist = {0: 0, 1: 0, 2: 0, 3: 0}

    n_windows = 0
    n_gt_win = 0
    n_pred_win = 0
    n_matched_win = 0
    n_single_gt_win = 0
    single_gt_pq_sum = 0.0
    single_gt_spur_sum = 0
    n_multi_gt_win = 0
    multi_gt_pq_sum = 0.0
    multi_gt_spur_sum = 0

    info_short_gt_lt120 = 0
    info_6a_multi_gt = 0
    info_6b_non_gt_contam = 0
    info_7a_linkable_B0 = 0
    info_7b_other_frag = 0

    matched_f: list[float] = []
    matched_p: list[float] = []
    matched_r: list[float] = []
    win_scores: list[float] = []
    win_scores_if_f1: list[float] = []
    winning_raw_cids: set[int] = set()

    tot_gt_pts = 0
    raw_lt042_pts = 0
    dil3_lt042_pts = 0
    dil3_lt025_pts = 0
    total_holes_042 = 0
    total_holes_025 = 0
    holes_matched_gt = 0
    matched_gt_for_holes = 0
    holes_missed_gt = 0
    missed_gt_for_holes = 0

    for ya in np.arange(math.floor(zone_arr[:, 1].min() / WINDOW) * WINDOW, zone_arr[:, 3].max(), WINDOW):
        zc = zone_arr.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        Gw = G_all.window(zc)
        if not Gw:
            continue

        Pw = P_b0.window(zc)
        Pw_raw = P_raw.window(zc)
        g_pts_list = [g[1] for g in Gw]
        p_pts_list = [p[1] for p in Pw]

        prec, rec, F = _compute_prf_matrices(g_pts_list, p_pts_list, tau=TAU)
        w_val, p_to_g, g_to_p, pairs, _, _ = _assign_from_f(F)
        denom = pairs + 0.5 * (len(Gw) - pairs) + 0.5 * (len(Pw) - pairs)
        w_val_f1 = float(pairs) / float(denom) if denom > 0.0 else 0.0

        win_scores.append(w_val)
        win_scores_if_f1.append(w_val_f1)
        n_windows += 1
        n_gt_win += len(Gw)
        n_pred_win += len(Pw)
        n_matched_win += pairs
        spur_w = len(Pw) - pairs
        if len(Gw) == 1:
            n_single_gt_win += 1
            single_gt_pq_sum += w_val
            single_gt_spur_sum += spur_w
        else:
            n_multi_gt_win += 1
            multi_gt_pq_sum += w_val
            multi_gt_spur_sum += spur_w

        for pi, gi in p_to_g.items():
            matched_f.append(float(F[pi, gi]))
            matched_p.append(float(prec[pi, gi]))
            matched_r.append(float(rec[pi, gi]))

        if Pw_raw:
            _, _, F_raw = _compute_prf_matrices(g_pts_list, [p[1] for p in Pw_raw], tau=TAU)
            _, p_to_g_raw, _, _, _, _ = _assign_from_f(F_raw)
            for pi_r in p_to_g_raw.keys():
                winning_raw_cids.add(Pw_raw[pi_r][0])
            raw_win_tree = cKDTree(np.vstack([p[1] for p in Pw_raw]))
        else:
            F_raw = np.zeros((0, len(Gw)), dtype=np.float64)
            raw_win_tree = None

        gt_trees = [cKDTree(g) for g in g_pts_list]
        all_gt_tree = cKDTree(np.vstack(g_pts_list))
        gt_bboxes = [(float(g[:, 0].min()), float(g[:, 1].min()), float(g[:, 0].max()), float(g[:, 1].max())) for g in g_pts_list]

        p_prec_union: list[float] = []
        if len(Pw) > 0:
            for p_pts in p_pts_list:
                p_prec_union.append(float(np.isfinite(all_gt_tree.query(p_pts, distance_upper_bound=TAU + 1e-9)[0]).mean()))

        # Disjoint 7-bucket missed waterfall
        for gi, gt_pts in enumerate(g_pts_list):
            if gi in g_to_p:
                continue
            if len(gt_pts) < 120:
                info_short_gt_lt120 += 1

            r_p20 = float(_mask_covered_bool(gt_pts, fg_p20, tau=TAU).mean())
            if r_p20 < (1.0 / 3.0):
                missed_cnt["1_neural_fn"] += 1
                continue

            r_hyst042 = float(_mask_covered_bool(gt_pts, fg_hyst042, tau=TAU).mean())
            if r_hyst042 < (1.0 / 3.0):
                missed_cnt["2_hyst_thresh_fn"] += 1
                continue

            r_raw_union = float(np.isfinite(raw_win_tree.query(gt_pts, distance_upper_bound=TAU + 1e-9)[0]).mean()) if raw_win_tree is not None else 0.0
            if r_raw_union < (1.0 / 3.0):
                missed_cnt["3_reeb_or_minlen_fn"] += 1
                continue

            max_f_raw = float(F_raw[:, gi].max()) if len(Pw_raw) > 0 else 0.0
            max_f_b0 = float(F[:, gi].max()) if len(Pw) > 0 else 0.0
            if max_f_raw >= PAIR_F_MIN and max_f_b0 < PAIR_F_MIN:
                missed_cnt["4_ranker_filtered"] += 1
                continue

            if len(Pw) > 0 and max_f_b0 >= PAIR_F_MIN:
                missed_cnt["5_shared_stem_stolen"] += 1
                continue

            contam = [pi for pi in range(len(Pw)) if rec[pi, gi] >= (1.0 / 3.0) and prec[pi, gi] < 0.60] if len(Pw) > 0 else []
            if contam:
                missed_cnt["6_chimera_or_merged"] += 1
                if any(p_prec_union[pi] >= 0.60 for pi in contam):
                    info_6a_multi_gt += 1
                else:
                    info_6b_non_gt_contam += 1
                continue

            missed_cnt["7_over_fragmented"] += 1
            clean_ps = [pi for pi in range(len(Pw)) if prec[pi, gi] >= 0.60 and rec[pi, gi] >= 0.05] if len(Pw) > 0 else []
            linkable = False
            if len(clean_ps) >= 2:
                u_pts = np.vstack([p_pts_list[pi] for pi in clean_ps])
                pr_u = float(np.isfinite(gt_trees[gi].query(u_pts, distance_upper_bound=TAU + 1e-9)[0]).mean())
                rc_u = float(np.isfinite(cKDTree(u_pts).query(gt_pts, distance_upper_bound=TAU + 1e-9)[0]).mean())
                f_u = (2.0 * pr_u * rc_u / (pr_u + rc_u)) if (pr_u + rc_u) > 0.0 else 0.0
                if f_u >= PAIR_F_MIN:
                    linkable = True
            if linkable:
                info_7a_linkable_B0 += 1
            else:
                info_7b_other_frag += 1

        # Disjoint 6-bucket spurious breakdown
        for pi, p_pts in enumerate(p_pts_list):
            if pi in p_to_g:
                continue
            best_g = int(np.argmax(prec[pi]))
            best_p = float(prec[pi, best_g])
            if best_p >= 0.60:
                if best_g in g_to_p:
                    spur_cnt["1_dup_of_matched_gt"] += 1
                else:
                    spur_cnt["2_frag_of_unmatched_gt"] += 1
            elif p_prec_union[pi] >= 0.60:
                spur_cnt["3_mixed_multi_gt_chimera"] += 1
            else:
                x_span = float(p_pts[:, 0].max() - p_pts[:, 0].min())
                y_span = float(p_pts[:, 1].max() - p_pts[:, 1].min())
                if x_span <= 10.0 or y_span <= 10.0:
                    spur_cnt["4_grid_line"] += 1
                else:
                    ys_i = np.clip(np.rint(p_pts[:, 1]).astype(np.int32), 0, H - 1)
                    xs_i = np.clip(np.rint(p_pts[:, 0]).astype(np.int32), 0, W - 1)
                    dark_ink = float(dark_mask[ys_i, xs_i].mean())
                    if dark_ink >= 0.35:
                        spur_cnt["5_unannotated_ink"] += 1
                    else:
                        spur_cnt["6_bg_noise"] += 1

        # GT Centerline Hole Census inside window `zc`
        for gi, gt_pts in enumerate(g_pts_list):
            if len(gt_pts) < 2:
                continue
            diffs = np.hypot(np.diff(gt_pts[:, 0]), np.diff(gt_pts[:, 1]))
            breaks = np.flatnonzero(diffs > 2.5) + 1
            segs = np.split(gt_pts, breaks) if len(breaks) > 0 else [gt_pts]
            holes_in_this_gt = 0
            for seg in segs:
                if len(seg) < 2:
                    continue
                xs = np.clip(np.rint(seg[:, 0]).astype(np.int32), 0, W - 1)
                ys = np.clip(np.rint(seg[:, 1]).astype(np.int32), 0, H - 1)
                p_raw = prob2x[ys, xs]
                p_dil = prob2x_dil3[ys, xs]
                tot_gt_pts += len(seg)
                raw_lt042_pts += int((p_raw < lo_u8_042).sum())
                c_dil042 = p_dil < lo_u8_042
                c_dil025 = p_dil < lo_u8_025
                dil3_lt042_pts += int(c_dil042.sum())
                dil3_lt025_pts += int(c_dil025.sum())

                if len(seg) >= 3 and c_dil025.any():
                    p25 = np.concatenate([[False], c_dil025, [False]])
                    st25 = np.flatnonzero(p25[1:] & ~p25[:-1])
                    en25 = np.flatnonzero(~p25[1:] & p25[:-1])
                    total_holes_025 += int(((en25 - st25) >= 3).sum())

                if len(seg) >= 3 and c_dil042.any():
                    p42 = np.concatenate([[False], c_dil042, [False]])
                    st42 = np.flatnonzero(p42[1:] & ~p42[:-1])
                    en42 = np.flatnonzero(~p42[1:] & p42[:-1])
                    for s0, s1 in zip(st42.tolist(), en42.tolist()):
                        L_h = s1 - s0
                        if L_h < 3:
                            continue
                        holes_in_this_gt += 1
                        total_holes_042 += 1
                        if L_h <= 10:
                            hole_len["3..10"] += 1
                        elif L_h <= 40:
                            hole_len["11..40"] += 1
                        elif L_h <= 150:
                            hole_len["41..150"] += 1
                        else:
                            hole_len[">150"] += 1

                        mid = seg[(s0 + s1) // 2]
                        near_other = False
                        mx, my = float(mid[0]), float(mid[1])
                        for gj, (gx0, gy0, gx1, gy1) in enumerate(gt_bboxes):
                            if gj == gi:
                                continue
                            if mx < gx0 - 6.0 or mx > gx1 + 6.0 or my < gy0 - 6.0 or my > gy1 + 6.0:
                                continue
                            if gt_trees[gj].query(mid, distance_upper_bound=6.0 + 1e-9)[0] <= 6.0 + 1e-9:
                                near_other = True
                                break
                        if near_other:
                            hole_ctx["1_at_gt_crossing_or_close"] += 1
                        else:
                            ia = max(0, s0 - 3)
                            ib = min(len(seg) - 1, s1 + 2)
                            dx_h = abs(float(seg[ib, 0] - seg[ia, 0]))
                            dy_h = abs(float(seg[ib, 1] - seg[ia, 1]))
                            if dx_h > 2.0 * max(1.0, dy_h):
                                hole_ctx["2_at_horiz_or_wrap"] += 1
                            else:
                                dark_h = float(dark_mask[ys[s0:s1], xs[s0:s1]].mean())
                                if dark_h < 0.25:
                                    hole_ctx["3_dashed_white_gap"] += 1
                                else:
                                    hole_ctx["4_faint_or_grid_ink"] += 1

            gt_hole_hist[min(3, holes_in_this_gt)] += 1
            if gi in g_to_p:
                matched_gt_for_holes += 1
                holes_matched_gt += holes_in_this_gt
            else:
                missed_gt_for_holes += 1
                holes_missed_gt += holes_in_this_gt

    o_ranker_global = format_curves_at_conf([raw_entries[cid] for cid in sorted(winning_raw_cids)], 0.0, linear_rank=True)
    well_pq = float(np.mean(win_scores)) if win_scores else None
    well_pq_if_f1 = float(np.mean(win_scores_if_f1)) if win_scores_if_f1 else None
    stats = {
        "well_pq": well_pq,
        "well_pq_if_f1": well_pq_if_f1,
        "n_windows": n_windows,
        "n_gt_win": n_gt_win,
        "n_pred_win": n_pred_win,
        "n_matched_win": n_matched_win,
        "n_single_gt_win": n_single_gt_win,
        "single_gt_pq_sum": single_gt_pq_sum,
        "single_gt_spur_sum": single_gt_spur_sum,
        "n_multi_gt_win": n_multi_gt_win,
        "multi_gt_pq_sum": multi_gt_pq_sum,
        "multi_gt_spur_sum": multi_gt_spur_sum,
        "info_short_gt_lt120": info_short_gt_lt120,
        "info_6a_multi_gt": info_6a_multi_gt,
        "info_6b_non_gt_contam": info_6b_non_gt_contam,
        "info_7a_linkable_B0": info_7a_linkable_B0,
        "info_7b_other_frag": info_7b_other_frag,
        "missed_cnt": missed_cnt,
        "spur_cnt": spur_cnt,
        "hole_ctx": hole_ctx,
        "hole_len": hole_len,
        "gt_hole_hist": gt_hole_hist,
        "tot_gt_pts": tot_gt_pts,
        "raw_lt042_pts": raw_lt042_pts,
        "dil3_lt042_pts": dil3_lt042_pts,
        "dil3_lt025_pts": dil3_lt025_pts,
        "total_holes_042": total_holes_042,
        "total_holes_025": total_holes_025,
        "holes_matched_gt": holes_matched_gt,
        "matched_gt_for_holes": matched_gt_for_holes,
        "holes_missed_gt": holes_missed_gt,
        "missed_gt_for_holes": missed_gt_for_holes,
        "matched_f": matched_f,
        "matched_p": matched_p,
        "matched_r": matched_r,
    }
    return stats, o_ranker_global


# --- Parallel Inference & Worker Pipeline ---

_WORKER_METRIC = None


def _init_eval_worker(metric_dir: str):
    global _WORKER_METRIC
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric as m_mod
    _WORKER_METRIC = m_mod


def _score_one(sol_1: pd.DataFrame, wid: str, curves_list: list) -> tuple[float, float, float, float] | None:
    capped = [cap_part_length(c) for c in curves_list][:MAX_CURVES]
    js = json.dumps(capped, separators=(",", ":"))
    _WORKER_METRIC._parse_curves(js, _WORKER_METRIC.ParticipantVisibleError, f"well {wid}")
    sub_1 = pd.DataFrame({"id": [wid], "curves": [js]})
    det = _WORKER_METRIC.score_per_well(sol_1, sub_1, "id", details=True, n_jobs=1).get(wid)
    return tuple(float(v) for v in det) if det is not None else None


def _predict_well_dual(img_p: str, model_eval, dev: str, tile_batch: int) -> tuple[np.ndarray, np.ndarray]:
    import torch

    with Image.open(img_p) as im:
        img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    H, W, _ = img.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)
    ys = list(range(0, H, CORE_H))
    xs = list(range(0, W, CORE_W))
    acc = BlendStripAccumulatorDual(H, W, ov=OVERLAP, th=CORE_H, ramp_px=RAMP_PX)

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
                    l1 = l1_np[j, :hh, :ww]
                    lv = lv_np[j, :hh, :ww][::-1, :]
                    l2 = 0.5 * (l1 + lv)
                    acc.add_tile(
                        y0, x0, l1, l2,
                        top_ramp=(yi > 0), bot_ramp=(yi + 1 < len(ys)),
                        left_ramp=(xi > 0), right_ramp=(xi + 1 < len(xs)),
                    )
            acc.flush_up_to(y + CORE_H - OVERLAP if yi + 1 < len(ys) else H)

    prob1x, prob2x = acc.finish()
    del img
    return prob1x, prob2x


def _eval_phase3a_worker(item: tuple) -> dict:
    wid, img_p, gt_curves_str, gt_zone_str, prob1_p, prob2_p = item
    try:
        with Image.open(img_p) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        H, W = img.shape[:2]
        gt_curves = json.loads(gt_curves_str)
        z_ok = isinstance(gt_zone_str, str) and bool(gt_zone_str.strip())
        z_arr = np.asarray(json.loads(gt_zone_str), dtype=np.float64) if z_ok else np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
        if z_arr.ndim != 2 or len(z_arr) == 0:
            z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
        sol_1 = pd.DataFrame({
            "id": [wid],
            "curves": [gt_curves_str],
            "zone": [gt_zone_str if z_ok else json.dumps(z_arr.tolist())],
            "Usage": ["Public"],
        })

        prob1x = np.load(prob1_p)
        prob2x = np.load(prob2_p)

        # 1. B0_v7_1x vs B0_v7_2x
        fg_1x_042 = hysteresis_mask(prob1x, hi_thr=SEL_HI, lo_thr=SEL_LO)
        scored_1x = extract_reeb_v7_from_fg(fg_1x_042, image=img, prob_u8=prob1x)
        del fg_1x_042, prob1x
        b0_1x = format_curves_at_conf(scored_1x, SEL_CONF, linear_rank=True)
        del scored_1x

        fg_2x_042 = hysteresis_mask(prob2x, hi_thr=SEL_HI, lo_thr=SEL_LO)
        raw_scored_2x = extract_reeb_v7_from_fg(fg_2x_042, image=img, prob_u8=prob2x)
        b0_2x = format_curves_at_conf(raw_scored_2x, SEL_CONF, linear_rank=True)

        # 2. Forensics & Hole Census + O_ranker_global_all
        fg_p20 = prob2x >= int(round(0.20 * 255))
        fg_p30 = prob2x >= int(round(0.30 * 255))
        forensics, o_ranker_global = analyze_prob2x_windows_exact(
            gt_curves, b0_2x, raw_scored_2x, prob2x, fg_p20, fg_2x_042, z_arr, img
        )

        # 3. Mask Upper Bounds
        o_mask_p20 = build_o_mask_curves(gt_curves, fg_p20, tau=TAU)
        o_mask_p30 = build_o_mask_curves(gt_curves, fg_p30, tau=TAU)
        o_mask_hyst042 = build_o_mask_curves(gt_curves, fg_2x_042, tau=TAU)
        del fg_p20, fg_p30

        # 4. Window Ranker Oracles on Reeb v7
        o_r_win_b0 = apply_oracle_r_win(b0_2x, gt_curves, z_arr, round_decimals=1)
        raw_curves_all = [cap_part_length(t[2]) for t in raw_scored_2x if sum(1 for pt in t[2] if pt is not None) >= 2]
        o_ranker_win_all = apply_oracle_r_win(raw_curves_all, gt_curves, z_arr, round_decimals=1)
        del raw_scored_2x, raw_curves_all

        # 5. Clean Non-Destructive GT Linker & Both Oracles (`1to1` vs `mult` `I4`)
        nd = build_non_destructive_gt_oracles(gt_curves, z_arr, img, prob2x, fg_2x_042)
        del fg_2x_042, prob2x, img

        scores = {
            "B0_1x": _score_one(sol_1, wid, b0_1x),
            "B0_2x": _score_one(sol_1, wid, b0_2x),
            "O_r_win_B0": _score_one(sol_1, wid, o_r_win_b0),
            "O_ranker_global_all": _score_one(sol_1, wid, o_ranker_global),
            "O_ranker_win_all": _score_one(sol_1, wid, o_ranker_win_all),
            "O_both_1to1_042": _score_one(sol_1, wid, nd["O_both_1to1_042"]),
            "O_both_mult_042": _score_one(sol_1, wid, nd["O_both_mult_042"]),
            "O_both_mult_025": _score_one(sol_1, wid, nd["O_both_mult_025"]),
            "O_mask_hyst042": _score_one(sol_1, wid, o_mask_hyst042),
            "O_mask_p30": _score_one(sol_1, wid, o_mask_p30),
            "O_mask_p20": _score_one(sol_1, wid, o_mask_p20),
        }
        linker_1to1_scores = {cf: _score_one(sol_1, wid, nd["O_linker_1to1_042"][cf]) for cf in CAND_CONFS}
        linker_mult_scores = {cf: _score_one(sol_1, wid, nd["O_linker_mult_042"][cf]) for cf in CAND_CONFS}

        return {
            "wid": wid,
            "scores": scores,
            "linker_1to1_scores": linker_1to1_scores,
            "linker_mult_scores": linker_mult_scores,
            "forensics": forensics,
            "n_arcs_042": nd["n_arcs_042"],
            "n_mult2_042": nd["n_mult2_042"],
            "n_arcs_025": nd["n_arcs_025"],
            "n_mult2_025": nd["n_mult2_025"],
        }
    finally:
        for p in (prob1_p, prob2_p):
            if p and os.path.exists(p):
                os.remove(p)
        gc.collect()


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
    seen80, fresh200, dev280, holdout135 = split_b12_cohorts(sol_full, seed=SEED)
    assert set(dev280["id"].astype(str)).isdisjoint(set(holdout135["id"].astype(str))), "dev280/holdout135 overlap!"

    ckpt = torch.load(w_path, map_location="cpu", weights_only=False)
    assert isinstance(ckpt, dict) and ckpt.get("is_ema", True) is True, "Expected EMA weights!"
    state = ckpt["model"]

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    eval_devs = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    if n_gpus > 0:
        torch.backends.cudnn.benchmark = True
    base_net = build_resnet34d_unet(pretrained=False)
    base_net.load_state_dict(state)
    base_net.eval()
    nets = [copy.deepcopy(base_net).to(d).eval() for d in eval_devs]
    del base_net, ckpt, state
    gc.collect()
    print(f"Loaded EMA {w_path.name} (sha256={w_sha[:12]}) across {eval_devs} | dev280={len(dev280)} (holdout135 locked={len(holdout135)})", flush=True)

    Path(TMP_PROB_DIR).mkdir(parents=True, exist_ok=True)
    raw_rows = [
        (str(r.id), os.path.join(b12_img, f"{r.id}.tif"), r.curves, getattr(r, "zone", ""))
        for r in dev280.itertuples(index=False)
    ]
    lpt_rows = sort_rows_lpt(raw_rows)
    work_q: queue.Queue = queue.Queue()
    for row in lpt_rows:
        work_q.put(row)

    cpu_pool = mp.get_context("spawn").Pool(processes=3, maxtasksperchild=6, initializer=_init_eval_worker, initargs=(metric_dir,))
    sem = threading.Semaphore(5)
    lock = threading.Lock()
    worker_results: list[dict] = []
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
                p1, p2 = _predict_well_dual(img_p, nets[gi], eval_devs[gi], TILE_BATCH)
                p1_p = f"{TMP_PROB_DIR}/{wid}_1x.npy"
                p2_p = f"{TMP_PROB_DIR}/{wid}_2x.npy"
                np.save(p1_p, p1)
                np.save(p2_p, p2)
                del p1, p2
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
                if c_done == 1 or c_done % 25 == 0 or c_done == len(lpt_rows):
                    print(f"  Phase 3a diag {c_done}/{len(lpt_rows)} wells ({(time.time() - t0) / 60:.1f} min)", flush=True)

            def _on_err(exc):
                with lock:
                    errors.append(exc)
                sem.release()

            cpu_pool.apply_async(_eval_phase3a_worker, ((wid, img_p, gt_c, gt_z, p1_p, p2_p),), callback=_on_done, error_callback=_on_err)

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

    # Verify exact local vs official metric parity
    max_parity_diff = max(
        abs(float(by_wid[w]["forensics"]["well_pq"]) - float(by_wid[w]["scores"]["B0_2x"][0]))
        for w in ordered_wids
        if by_wid[w]["forensics"]["well_pq"] is not None and by_wid[w]["scores"]["B0_2x"] is not None
    )
    assert max_parity_diff < 1e-5, f"Local vs official metric parity failed: {max_parity_diff}"

    # Nested [140->140] selection for O_linker_1to1_042 and O_linker_mult_042
    nested_linker_maps: dict[str, dict[str, float | None]] = {}
    nested_linker_det: dict[str, tuple] = {}
    for l_key, l_field in (("O_linker_1to1_042", "linker_1to1_scores"), ("O_linker_mult_042", "linker_mult_scores")):
        grid_m = {cf: {w: (by_wid[w][l_field][cf][0] if by_wid[w][l_field][cf] is not None else None) for w in ordered_wids} for cf in CAND_CONFS}
        best_b = max(CAND_CONFS, key=lambda c: np.mean([grid_m[c][w] for w in half_a if grid_m[c][w] is not None]))
        best_a = max(CAND_CONFS, key=lambda c: np.mean([grid_m[c][w] for w in half_b if grid_m[c][w] is not None]))
        best_f = max(CAND_CONFS, key=lambda c: np.mean([grid_m[c][w] for w in ordered_wids if grid_m[c][w] is not None]))
        nmap = {w: (grid_m[best_a][w] if w in half_a else grid_m[best_b][w]) for w in ordered_wids}
        ndet = np.array([by_wid[w][l_field][best_a if w in half_a else best_b] for w in ordered_wids if nmap[w] is not None], dtype=np.float64)
        nested_linker_maps[l_key] = nmap
        nested_linker_det[l_key] = (best_a, best_b, best_f, ndet)

    lines: list[str] = [
        f"=== PHASE 3A PROB2X DIAGNOSTIC & CLEAN ORACLES (n={len(ordered_wids)} dev280, holdout135 locked, resnet34d_b01_b10_ema sha={w_sha[:12]}, {(time.time()-t0)/60:.1f} min) ===",
        f"Metric parity check max |local_pq - official_metric_pq| = {max_parity_diff:.6f}",
    ]

    # Section 1: 1x vs 2x & Complete Oracle Ladder
    lines.append("\n=== 1. GAP DECOMPOSITION & ORACLE LADDER (`b12-dev280`, `train_curves_b12.csv` / `curve_pq`) ===")
    lines.append("stage                   | tag                   | curve_pq | boot_se | 95%_CI           | pairs/w | missed/w | spur/w")
    lines.append("-" * 116)

    pw_maps: dict[str, dict[str, float | None]] = {}
    stage_rows = [
        ("B0_1x", "[b12-dev280-oof]"),
        ("B0_2x", "[b12-dev280-nested]"),
        ("O_r_win_B0", "[b12-dev280-oracle]"),
        ("O_ranker_global_all", "[b12-dev280-oracle]"),
        ("O_ranker_win_all", "[b12-dev280-oracle]"),
        ("O_linker_1to1_042", "[b12-dev280-nested]"),
        ("O_linker_mult_042", "[b12-dev280-nested]"),
        ("O_both_1to1_042", "[b12-dev280-oracle]"),
        ("O_both_mult_042", "[b12-dev280-oracle]"),
        ("O_both_mult_025", "[b12-dev280-oracle]"),
        ("O_mask_hyst042", "[b12-dev280-oracle]"),
        ("O_mask_p30", "[b12-dev280-oracle]"),
        ("O_mask_p20", "[b12-dev280-oracle]"),
    ]
    for s_key, s_tag in stage_rows:
        if s_key in nested_linker_maps:
            pw_maps[s_key] = nested_linker_maps[s_key]
            arr = nested_linker_det[s_key][3]
            best_a, best_b, best_f, _ = nested_linker_det[s_key]
            extra = f" (for_A={best_a:.2f}, for_B={best_b:.2f}, full={best_f:.2f})"
        else:
            pw_maps[s_key] = {w: (by_wid[w]["scores"][s_key][0] if by_wid[w]["scores"][s_key] is not None else None) for w in ordered_wids}
            arr = np.array([by_wid[w]["scores"][s_key] for w in ordered_wids if by_wid[w]["scores"][s_key] is not None], dtype=np.float64)
            extra = ""
        m, se, lo, hi = _boot(arr[:, 0])
        lines.append(
            f"{s_key:23s} | {s_tag:21s} | {m:8.4f} | {se:7.4f} | [{lo:.4f}, {hi:.4f}] | "
            f"{arr[:,1].mean():7.2f} | {arr[:,2].mean():8.2f} | {arr[:,3].mean():6.2f}{extra}"
        )

    lines.append("\n=== 1B. 10,000x PAIRED BOOTSTRAP STEP GAINS (`b12-dev280`, `seed=2026`) ===")
    pairs_to_check = [
        ("B0_2x vs B0_1x (V-flip TTA)", "B0_1x", "B0_2x"),
        ("O_r_win_B0 vs B0_2x", "B0_2x", "O_r_win_B0"),
        ("O_ranker_win_all vs O_ranker_global", "O_ranker_global_all", "O_ranker_win_all"),
        ("O_ranker_win_all vs B0_2x", "B0_2x", "O_ranker_win_all"),
        ("O_linker_1to1_042 vs B0_2x", "B0_2x", "O_linker_1to1_042"),
        ("O_linker_mult_042 vs B0_2x", "B0_2x", "O_linker_mult_042"),
        ("O_linker_mult vs O_linker_1to1", "O_linker_1to1_042", "O_linker_mult_042"),
        ("O_both_1to1_042 vs O_ranker_win_all", "O_ranker_win_all", "O_both_1to1_042"),
        ("O_both_mult vs O_both_1to1 (I4)", "O_both_1to1_042", "O_both_mult_042"),
        ("O_both_mult_025 vs O_both_mult_042", "O_both_mult_042", "O_both_mult_025"),
        ("O_mask_hyst042 vs O_both_mult_042", "O_both_mult_042", "O_mask_hyst042"),
        ("O_mask_p30 vs O_mask_hyst042", "O_mask_hyst042", "O_mask_p30"),
        ("O_mask_p20 vs O_mask_p30", "O_mask_p30", "O_mask_p20"),
    ]
    for lbl, rk, ck in pairs_to_check:
        np_c, rm, cm, d, se, lo, hi, pval = _paired(pw_maps[rk], pw_maps[ck])
        lines.append(f"  {lbl:37s} (n={np_c}): {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")

    # Section 2: Shared-stem arc stats & exact y=0 forensics
    f_all = [by_wid[w]["forensics"] for w in ordered_wids]
    tot_w = sum(f["n_windows"] for f in f_all)
    tot_gt = sum(f["n_gt_win"] for f in f_all)
    tot_pr = sum(f["n_pred_win"] for f in f_all)
    tot_ma = sum(f["n_matched_win"] for f in f_all)
    tot_mi = tot_gt - tot_ma
    tot_sp = tot_pr - tot_ma
    tot_arcs_042 = sum(by_wid[w]["n_arcs_042"] for w in ordered_wids)
    tot_mult2_042 = sum(by_wid[w]["n_mult2_042"] for w in ordered_wids)
    tot_arcs_025 = sum(by_wid[w]["n_arcs_025"] for w in ordered_wids)
    tot_mult2_025 = sum(by_wid[w]["n_mult2_025"] for w in ordered_wids)

    n_w1 = sum(f["n_single_gt_win"] for f in f_all)
    n_wm = sum(f["n_multi_gt_win"] for f in f_all)
    pq_w1 = sum(f["single_gt_pq_sum"] for f in f_all) / max(1, n_w1)
    sp_w1 = sum(f["single_gt_spur_sum"] for f in f_all) / max(1, n_w1)
    pq_wm = sum(f["multi_gt_pq_sum"] for f in f_all) / max(1, n_wm)
    sp_wm = sum(f["multi_gt_spur_sum"] for f in f_all) / max(1, n_wm)

    lines.append(f"\n=== 2. EXACT `y=0` WINDOW FORENSICS ON `B0_v7_2x` `(0.65,0.42)@0.74` (`n={len(ordered_wids)}`) ===")
    lines.append(f"  windows={tot_w} | pooled_gt={tot_gt} ({tot_gt/tot_w:.2f}/w, per_well={np.mean([f['n_gt_win']/max(1,f['n_windows']) for f in f_all]):.2f}/w) | pred={tot_pr} ({tot_pr/tot_w:.2f}/w) | matched={tot_ma} ({tot_ma/tot_w:.2f}/w) | missed={tot_mi} | spurious={tot_sp}")
    lines.append(f"  single_GT_windows (`n_g=1`): {n_w1} ({100*n_w1/tot_w:.1f}%) | mean_PQ={pq_w1:.4f} | mean_spurious={sp_w1:.2f}/win")
    lines.append(f"  multi_GT_windows  (`n_g>=2`): {n_wm} ({100*n_wm/tot_w:.1f}%) | mean_PQ={pq_wm:.4f} | mean_spurious={sp_wm:.2f}/win")
    lines.append(f"  shared_stems (>=2 GTs @ purity>=0.70): at lo=0.42 -> {tot_mult2_042}/{tot_arcs_042} ({100*tot_mult2_042/max(1,tot_arcs_042):.2f}%), at lo=0.25 -> {tot_mult2_025}/{tot_arcs_025} ({100*tot_mult2_025/max(1,tot_arcs_025):.2f}%)")

    mf = np.concatenate([np.asarray(f["matched_f"], dtype=np.float64) for f in f_all if f["matched_f"]])
    mp_arr = np.concatenate([np.asarray(f["matched_p"], dtype=np.float64) for f in f_all if f["matched_p"]])
    mr_arr = np.concatenate([np.asarray(f["matched_r"], dtype=np.float64) for f in f_all if f["matched_r"]])
    fq = np.percentile(mf, [10, 25, 50, 75, 90])
    pq_arr = np.percentile(mp_arr, [10, 25, 50, 75, 90])
    rq_arr = np.percentile(mr_arr, [10, 25, 50, 75, 90])
    m_cur = float(np.mean([f["well_pq"] for f in f_all if f["well_pq"] is not None]))
    m_f1 = float(np.mean([f["well_pq_if_f1"] for f in f_all if f["well_pq_if_f1"] is not None]))
    lines.append(f"  matched_pair F1 (n={len(mf)}): mean={mf.mean():.4f} | p10={fq[0]:.4f}, p25={fq[1]:.4f}, p50={fq[2]:.4f}, p75={fq[3]:.4f}, p90={fq[4]:.4f}")
    lines.append(f"  matched_pair Prec          : mean={mp_arr.mean():.4f} | p10={pq_arr[0]:.4f}, p25={pq_arr[1]:.4f}, p50={pq_arr[2]:.4f}, p75={pq_arr[3]:.4f}, p90={pq_arr[4]:.4f}")
    lines.append(f"  matched_pair Rec           : mean={mr_arr.mean():.4f} | p10={rq_arr[0]:.4f}, p25={rq_arr[1]:.4f}, p50={rq_arr[2]:.4f}, p75={rq_arr[3]:.4f}, p90={rq_arr[4]:.4f}")
    lines.append(f"  PQ numerator gap (`if matched F=1.0`): {m_cur:.4f} -> {m_f1:.4f} (numerator quality deficit = +{m_f1 - m_cur:.4f})")

    lines.append(f"\n  Disjoint 7-bucket `missed` waterfall (total={tot_mi}, info_short_gt<120px={sum(f['info_short_gt_lt120'] for f in f_all)}):")
    chk_mi = 0
    for bk in MISSED_BUCKETS:
        cnt = sum(f["missed_cnt"][bk] for f in f_all)
        chk_mi += cnt
        pw_frac = float(np.mean([f["missed_cnt"][bk] / max(1, f["n_windows"]) for f in f_all]))
        extra = ""
        if bk == "6_chimera_or_merged":
            c6a = sum(f["info_6a_multi_gt"] for f in f_all)
            c6b = sum(f["info_6b_non_gt_contam"] for f in f_all)
            extra = f" [6a_multi_gt={c6a}, 6b_non_gt={c6b}]"
        elif bk == "7_over_fragmented":
            c7a = sum(f["info_7a_linkable_B0"] for f in f_all)
            c7b = sum(f["info_7b_other_frag"] for f in f_all)
            extra = f" [7a_linkable_B0={c7a}, 7b_other_frag={c7b}]"
        lines.append(f"    {bk:24s}: {cnt:6d} ({100*cnt/max(1,tot_mi):5.1f}%) | per_well={pw_frac:.3f}/w | denom_cost={0.5*cnt:.0f}{extra}")
    assert chk_mi == tot_mi, f"Missed sum mismatch {chk_mi} != {tot_mi}"

    lines.append(f"\n  Disjoint 6-bucket `spurious` breakdown (total={tot_sp}):")
    chk_sp = 0
    for bk in SPUR_BUCKETS:
        cnt = sum(f["spur_cnt"][bk] for f in f_all)
        chk_sp += cnt
        pw_frac = float(np.mean([f["spur_cnt"][bk] / max(1, f["n_windows"]) for f in f_all]))
        lines.append(f"    {bk:24s}: {cnt:6d} ({100*cnt/max(1,tot_sp):5.1f}%) | per_well={pw_frac:.3f}/w | denom_cost={0.5*cnt:.0f}")
    assert chk_sp == tot_sp, f"Spurious sum mismatch {chk_sp} != {tot_sp}"

    # Section 3: GT Centerline Hole Census
    tot_gt_pts = max(1, sum(f["tot_gt_pts"] for f in f_all))
    raw_042_f = 100.0 * sum(f["raw_lt042_pts"] for f in f_all) / tot_gt_pts
    dil_042_f = 100.0 * sum(f["dil3_lt042_pts"] for f in f_all) / tot_gt_pts
    dil_025_f = 100.0 * sum(f["dil3_lt025_pts"] for f in f_all) / tot_gt_pts
    tot_h042 = sum(f["total_holes_042"] for f in f_all)
    tot_h025 = sum(f["total_holes_025"] for f in f_all)
    hm_tot = sum(f["holes_matched_gt"] for f in f_all)
    hm_cnt = max(1, sum(f["matched_gt_for_holes"] for f in f_all))
    hu_tot = sum(f["holes_missed_gt"] for f in f_all)
    hu_cnt = max(1, sum(f["missed_gt_for_holes"] for f in f_all))
    hist = {k: sum(f["gt_hole_hist"][k] for f in f_all) for k in (0, 1, 2, 3)}
    tot_gt_hist = max(1, sum(hist.values()))

    lines.append(f"\n=== 3. GT CENTERLINE PROBABILITY HOLE CENSUS (`prob2x`, `lo=0.42`, `n={tot_gt_pts:,}` GT pts across `{tot_gt}` (GT,win)) ===")
    lines.append(f"  pixel frac: raw_p<0.42={raw_042_f:.2f}% | 3x3_max_p<0.42={dil_042_f:.2f}% | 3x3_max_p<0.25={dil_025_f:.2f}%")
    lines.append(f"  holes (>=3px run of 3x3-max < thr): total_holes(p<0.42)={tot_h042} ({tot_h042/tot_gt:.3f}/GT-win), total_holes(p<0.25)={tot_h025} ({tot_h025/tot_gt:.3f}/GT-win)")
    lines.append(f"  holes/GT-win by outcome: matched_GT={hm_tot/hm_cnt:.3f}/GT-win (n={hm_cnt}), missed_GT={hu_tot/hu_cnt:.3f}/GT-win (n={hu_cnt})")
    lines.append(f"  per-(GT,win) hole count hist: 0={hist[0]} ({100*hist[0]/tot_gt_hist:.1f}%), 1={hist[1]} ({100*hist[1]/tot_gt_hist:.1f}%), 2={hist[2]} ({100*hist[2]/tot_gt_hist:.1f}%), >=3={hist[3]} ({100*hist[3]/tot_gt_hist:.1f}%)")
    lines.append("  hole length distribution (px): " + ", ".join(f"{lk}={sum(f['hole_len'][lk] for f in f_all)} ({100*sum(f['hole_len'][lk] for f in f_all)/max(1,tot_h042):.1f}%)" for lk in HOLE_LEN_KEYS))
    lines.append("  disjoint hole contexts (`3x3_max_p<0.42, len>=3`):")
    for ck in HOLE_CTX_KEYS:
        cnt = sum(f["hole_ctx"][ck] for f in f_all)
        lines.append(f"    {ck:28s}: {cnt:6d} ({100*cnt/max(1,tot_h042):5.1f}%)")

    out_path = Path("/kaggle/working/phase3a_prob2x_oracles_report.txt")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln, flush=True)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
