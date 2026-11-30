# Self-contained Kaggle CPU (`0 GPU quota`) Phase 2c Audit:
# 1. Exact official `metric.py` verification on all 415 `b12` GT wells:
#    - Slot Recycling via `y = 1600*k` horizontal slicing + `None` packing
#    - Douglas-Peucker simplification neutrality (`eps = 0.3, 0.5, 1.0 px`)
# 2. Clean PNG Mask Testbed (`dev60` [b12-oracle] & `unseen150` [b12-oracle-unseen]):
#    - Exact `y=0`-aligned `1600px` disjoint `missed` & `spurious` forensics + endpoint orientation audit
#    - Pure-algorithmic ablation: gentle stub/absorb (`P1`), `None`-only Stage-2 (`P2`),
#      Window-level Dedup (`P3a/P3b`), Intra-window Continuation Merger (`P4`)
#    - PNG Reeb Oracle Ceilings: `OL1` (zone crossings), `OL12` (full window linker + stem dup),
#      `R_win` (window selection), `OL12+R_win` + shared-stem pixel-merge rate.
from __future__ import annotations

from collections import deque
import gc
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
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

TAU = 4.0
STEP = 1.0
MIN_LEN = 50
PAIR_F_MIN = 0.5
WINDOW = 1600
MAX_CURVES = 300
MAX_POINTS = 4_800_000
MAX_CURVE_LENGTH = 1_500_000.0
INF = 1e6
SEED = 2026

V7_PARAMS = dict(
    absorb_h=8,
    stub_h=3,
    max_stem_h=1200,
    max_super_zone_h=1500,
    max_hops=8,
    max_super_deg=28,
    enable_residual_caps=True,
    vel_win=8,
    max_zone_cost=12.0,
    min_track_len=120.0,
    gap_max=2500.0,
    gap_dx_base=20.0,
    gap_dx_slope=0.08,
    col_max=110.0,
    dp_tol=1.0,
)


def find(name: str, root: str = "/kaggle/input") -> str:
    for dp, dns, fns in os.walk(root):
        if name in dns or name in fns:
            return os.path.join(dp, name)
    raise FileNotFoundError(f"{name} not found under {root}")


def _prepare_metric_dir() -> str:
    src_metric = Path(find("metric.py"))
    dst_dir = Path("/tmp/rogii_metric_p2c")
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


def simplify_curves(curves: list, dp_tol: float, round_decimals: int | None = 2) -> list:
    out = []
    for c in curves:
        parts, cur = [], []
        for pt in list(c) + [None]:
            if pt is None:
                if len(cur) >= 2:
                    s = _simplify_poly(np.asarray(cur, dtype=np.float64), dp_tol)
                    if round_decimals is None:
                        parts.append(s.tolist())
                    elif round_decimals == 0:
                        parts.append(np.rint(s).astype(int).tolist())
                    else:
                        parts.append(np.round(s, round_decimals).tolist())
                cur = []
            else:
                cur.append(pt)
        if not parts:
            continue
        poly = []
        for p in parts:
            if poly:
                poly.append(None)
            poly.extend(p)
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
            out.append(poly)
    return out


# --- Part 1 Helper: Exact `y = 1600*k` Window Slicing & Slot Recycling ---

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
    round_decimals: int | None = 2,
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


def slice_and_pack_window_slots(
    curves: list,
    window_h: float = float(WINDOW),
    perm_seed: int | None = None,
    round_decimals: int | None = 2,
) -> tuple[list, int]:
    win_pieces = slice_curves_by_window(curves, window_h=window_h)
    return pack_window_pieces_to_slots(win_pieces, perm_seed=perm_seed, round_decimals=round_decimals)


# --- Mirror `metric.py` Resampling & Clipping for Zero-Mismatch Diagnostics ---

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
    """Exact precision[p, g], recall[p, g], and F[p, g] matrices matching metric.py (`_match`)."""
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


MISSED_BUCKETS = (
    "1_stolen_in_assign",
    "2_frag_linkable",
    "3_frag_short",
    "4a_merged_matched_gt",
    "4b_merged_unmatched",
    "5_lost_in_extractor",
    "6_offset_or_other",
)
SPUR_BUCKETS = ("dup_of_matched_gt", "frag_of_unmatched_gt", "mixed_multi_gt", "other_spurious")


def analyze_well_windows_exact(
    gt_curves: list,
    pred_curves: list,
    zone_arr: np.ndarray,
    fg_mask: np.ndarray | None = None,
) -> dict:
    """Exact `y = 0`-aligned `1600px` window forensics matching `metric.py` (`G_all.window(zc)` / `_assign`)."""
    G_all = _PartsIndexed(gt_curves)
    P_all = _PartsIndexed(pred_curves)
    missed_cnt = {k: 0 for k in MISSED_BUCKETS}
    spur_cnt = {k: 0 for k in SPUR_BUCKETS}
    n_windows = 0
    n_gt_win = 0
    n_pred_win = 0
    n_matched_win = 0
    info_small_gt_lt150 = 0
    frag_ep_horiz = 0
    frag_ep_vert = 0
    win_scores = []

    if fg_mask is not None:
        fg_x_min = max(0, int(zone_arr[:, 0].min()) - 6)
        fg_x_max = min(fg_mask.shape[1], int(zone_arr[:, 2].max()) + 6)
    else:
        fg_x_min, fg_x_max = 0, 0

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
        g_pts_list = [g[1] for g in Gw]
        p_pts_list = [p[1] for p in Pw]
        prec, rec, F = _compute_prf_matrices(g_pts_list, p_pts_list, tau=TAU)
        w_val, p_to_g, g_to_p, pairs, _, _ = _assign_from_f(F)
        win_scores.append(w_val)
        n_windows += 1
        n_gt_win += len(Gw)
        n_pred_win += len(Pw)
        n_matched_win += pairs

        # Mask tree inside current window band for lost-in-extractor check
        fg_tree = None
        if fg_mask is not None:
            y0_m = max(0, int(math.floor(zc[:, 1].min())) - 6)
            y1_m = min(fg_mask.shape[0], int(math.ceil(zc[:, 3].max())) + 6)
            sub_fg = fg_mask[y0_m:y1_m, fg_x_min:fg_x_max]
            ys_f, xs_f = np.nonzero(sub_fg)
            if len(ys_f) > 0:
                fg_pts = np.column_stack([(xs_f + fg_x_min).astype(np.float64), (ys_f + y0_m).astype(np.float64)])
                fg_tree = cKDTree(fg_pts)

        # Classify unmatched GTs
        for gi, gt_pts in enumerate(g_pts_list):
            if gi in g_to_p:
                continue
            if len(gt_pts) < 150:
                info_small_gt_lt150 += 1
            if len(Pw) > 0 and float(F[:, gi].max()) >= PAIR_F_MIN:
                missed_cnt["1_stolen_in_assign"] += 1
                continue
            clean_ps = [pi for pi in range(len(Pw)) if prec[pi, gi] >= 0.60 and rec[pi, gi] >= 0.05] if len(Pw) > 0 else []
            if len(clean_ps) >= 2:
                u_pts = np.vstack([p_pts_list[pi] for pi in clean_ps])
                gt_tree = cKDTree(gt_pts)
                u_tree = cKDTree(u_pts)
                pr_u = float((gt_tree.query(u_pts, distance_upper_bound=TAU + 1e-9)[0] <= TAU + 1e-9).mean())
                rc_u = float((u_tree.query(gt_pts, distance_upper_bound=TAU + 1e-9)[0] <= TAU + 1e-9).mean())
                f_u = (2.0 * pr_u * rc_u / (pr_u + rc_u)) if (pr_u + rc_u) > 0.0 else 0.0
                if f_u >= PAIR_F_MIN:
                    missed_cnt["2_frag_linkable"] += 1
                    continue
                if rc_u >= 0.30:
                    missed_cnt["3_frag_short"] += 1
                    continue
            if len(Pw) > 0:
                contam = [pi for pi in range(len(Pw)) if rec[pi, gi] >= 0.33 and prec[pi, gi] < 0.60]
                if contam:
                    if any(pi in p_to_g for pi in contam):
                        missed_cnt["4a_merged_matched_gt"] += 1
                    else:
                        missed_cnt["4b_merged_unmatched"] += 1
                    continue
            if fg_tree is not None:
                mask_cov = float(np.isfinite(fg_tree.query(gt_pts, distance_upper_bound=TAU + 1e-9)[0]).mean())
                if mask_cov >= 0.33:
                    missed_cnt["5_lost_in_extractor"] += 1
                    continue
            missed_cnt["6_offset_or_other"] += 1

        # Classify unmatched preds & endpoint orientation audit
        if len(Pw) > 0:
            all_gt_tree = cKDTree(np.vstack(g_pts_list))
            gt_trees = [cKDTree(g) for g in g_pts_list]
            for pi, p_pts in enumerate(p_pts_list):
                if pi in p_to_g:
                    continue
                best_g = int(np.argmax(prec[pi]))
                if prec[pi, best_g] >= 0.60:
                    if best_g in g_to_p:
                        spur_cnt["dup_of_matched_gt"] += 1
                    else:
                        spur_cnt["frag_of_unmatched_gt"] += 1
                    g_ref = g_pts_list[best_g]
                    gt_tr = gt_trees[best_g]
                    for ep in (p_pts[0], p_pts[-1]):
                        d_ep, idx_ep = gt_tr.query(ep)
                        if d_ep <= TAU + 2.0 and len(g_ref) >= 5:
                            i0 = max(0, int(idx_ep) - 4)
                            i1 = min(len(g_ref) - 1, int(idx_ep) + 4)
                            if i1 > i0:
                                dx_t = abs(float(g_ref[i1, 0] - g_ref[i0, 0]))
                                dy_t = abs(float(g_ref[i1, 1] - g_ref[i0, 1]))
                                if dx_t > dy_t:
                                    frag_ep_horiz += 1
                                else:
                                    frag_ep_vert += 1
                else:
                    prec_union = float(np.isfinite(all_gt_tree.query(p_pts, distance_upper_bound=TAU + 1e-9)[0]).mean())
                    if prec_union >= 0.60:
                        spur_cnt["mixed_multi_gt"] += 1
                    else:
                        spur_cnt["other_spurious"] += 1

    well_pq = float(np.mean(win_scores)) if win_scores else None
    return {
        "well_pq": well_pq,
        "n_windows": n_windows,
        "n_gt_win": n_gt_win,
        "n_pred_win": n_pred_win,
        "n_matched_win": n_matched_win,
        "info_small_gt_lt150": info_small_gt_lt150,
        "missed_cnt": missed_cnt,
        "spur_cnt": spur_cnt,
        "frag_ep_horiz": frag_ep_horiz,
        "frag_ep_vert": frag_ep_vert,
    }


def apply_oracle_r_win(curves: list, gt_curves: list, zone_arr: np.ndarray) -> list:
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
    packed, _ = pack_window_pieces_to_slots(kept_win_pieces, round_decimals=1)
    return packed


# --- Reeb Extractor Core (with debug & OL1 / OL12 hooks) ---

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


def build_reeb_arcs_state(
    fg: np.ndarray,
    image: np.ndarray | None = None,
    absorb_h: int = 8,
    stub_h: int = 3,
    max_stem_h: int = 1200,
    max_super_zone_h: int = 1500,
    max_hops: int = 8,
    max_super_deg: int = 28,
    vel_win: int = 8,
) -> dict:
    """Build atomic Reeb arcs & crossing zones once so multiple linkers/oracles reuse them directly."""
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
        a_id = len(arcs)
        arcs.append({
            "pts": pts, "arc": _arc_length(pts), "vx_top": vx_t, "vx_bot": vx_b,
            "ang_top": float(np.arctan(vx_t)), "ang_bot": float(np.arctan(vx_b)),
            "col_top": col_t, "col_bot": col_b, "col_all": col_a,
            "in_z": in_z, "out_z": out_z,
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


def _sc_endpoint_colors_and_vel(active_sc: list[dict], image: np.ndarray | None):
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
            k_t, k_b = pts[:min(25, len(pts))], pts[-min(25, len(pts)):]
            yt = np.clip(np.rint(k_t[:, 1]).astype(np.int32), 0, H - 1)
            xt = np.clip(np.rint(k_t[:, 0]).astype(np.int32), 0, W - 1)
            yb = np.clip(np.rint(k_b[:, 1]).astype(np.int32), 0, H - 1)
            xb = np.clip(np.rint(k_b[:, 0]).astype(np.int32), 0, W - 1)
            col_top[i] = np.median(image[yt, xt].astype(np.float64), axis=0)
            col_bot[i] = np.median(image[yb, xb].astype(np.float64), axis=0)
    return vx_top, vx_bot, col_top, col_bot


def _sample_ink_bridge(x0: float, y0: float, x1: float, y1: float, image: np.ndarray | None) -> float:
    if image is None:
        return 0.0
    d = float(np.hypot(x1 - x0, y1 - y0))
    K = min(48, max(5, int(d / 4.0)))
    t = np.linspace(0.1, 0.9, K)
    H, W = image.shape[:2]
    xs = np.clip(np.rint(x0 + t * (x1 - x0)).astype(np.int32), 0, W - 1)
    ys = np.clip(np.rint(y0 + t * (y1 - y0)).astype(np.int32), 0, H - 1)
    dy_off = np.array([-1, 0, 1], dtype=np.int32)
    yy = np.clip(ys[:, None] + dy_off[None, :], 0, H - 1)
    return float((image[yy, xs[:, None]].min(axis=(1, 2)) < 205).mean())


def link_reeb_state_to_curves(
    state: dict,
    image: np.ndarray | None = None,
    linker_mode: str = "v7",
    oracle_arc_labels: list[set[int]] | None = None,
    enable_residual_caps: bool = True,
    max_zone_cost: float = 12.0,
    min_track_len: float = 120.0,
    gap_max: float = 2500.0,
    gap_dx_base: float = 20.0,
    gap_dx_slope: float = 0.08,
    col_max: float = 110.0,
    dp_tol: float = 1.0,
) -> list:
    """Solve zone matching + Stage-2 linking on cached atomic Reeb state -> formatted polylines."""
    if state.get("empty", True):
        return []
    arcs = state["arcs"]
    n_zones = state["n_zones"]
    zone_in, zone_out = state["zone_in"], state["zone_out"]
    zone_row_runs = state["zone_row_runs"]
    run_x0, run_x1 = state["run_x0"], state["run_x1"]

    next_arc, prev_arc, same_side_caps = {}, {}, []
    for zid in range(n_zones):
        in_list, out_list = zone_in.get(zid, []), zone_out.get(zid, [])
        if len(in_list) == 2 and len(out_list) == 0 and oracle_arc_labels is None:
            a0, a1 = in_list[0], in_list[1]
            if abs(float(arcs[a0]["pts"][-1, 0] - arcs[a1]["pts"][-1, 0])) <= 80.0 and (image is None or float(np.linalg.norm(arcs[a0]["col_bot"] - arcs[a1]["col_bot"])) <= 95.0):
                same_side_caps.append((zid, 0, a0, a1))
            continue
        if len(in_list) == 0 and len(out_list) == 2 and oracle_arc_labels is None:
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
                if a == b:
                    continue
                pb = arcs[b]["pts"][0]
                dy_raw = float(pb[1] - pa[1])
                if dy_raw < -2.0:
                    continue
                if oracle_arc_labels is not None:
                    shared = oracle_arc_labels[a] & oracle_arc_labels[b]
                    if shared:
                        C[ii, jj] = float(dy_raw * 1e-4)  # prefer clean shortest valid GT transition
                    continue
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
        slack = np.full((ni, ni), INF, dtype=np.float64)
        np.fill_diagonal(slack, max_zone_cost)
        ri, ci = linear_sum_assignment(np.hstack([C, slack]))
        for r_i, c_i in zip(ri.tolist(), ci.tolist()):
            if c_i < no and C[r_i, c_i] < max_zone_cost:
                next_arc[in_list[r_i]] = out_list[c_i]
                prev_arc[out_list[c_i]] = in_list[r_i]
        if enable_residual_caps and oracle_arc_labels is None:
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
            pts_blocks.append(arcs[a_id]["pts"]); col_blocks.append(arcs[a_id]["col_all"])
        cat_pts = np.concatenate(pts_blocks, axis=0) if len(pts_blocks) > 1 else pts_blocks[0]
        sc_idx = len(super_curves)
        super_curves.append({
            "pts": cat_pts, "arc": _arc_length(cat_pts), "col": np.mean(col_blocks, axis=0),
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
        comb = np.concatenate([pts0, pts1], axis=0)
        c0["pts"] = comb; c0["arc"] = _arc_length(comb); c0["col"] = 0.5 * (c0["col"] + c1["col"])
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
    def find_root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    next_sc, prev_sc = {}, {}
    if n_sc > 1 and gap_max > 0:
        ty = np.array([sc["pts"][0, 1] for sc in active_sc])
        tx = np.array([sc["pts"][0, 0] for sc in active_sc])
        by = np.array([sc["pts"][-1, 1] for sc in active_sc])
        bx = np.array([sc["pts"][-1, 0] for sc in active_sc])
        by_top = np.argsort(ty)
        tys = ty[by_top]

        if linker_mode == "v8_null":
            vx_top, vx_bot, col_top, col_bot = _sc_endpoint_colors_and_vel(active_sc, image)
            cand_v8 = []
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
                        cand_v8.append((dx + 0.05 * gap + 0.3 * cd, i, j_val))
                    elif 0.0 <= raw_dy <= 220.0 and dx <= min(260.0, max(45.0, 12.0 * max(2.0, gap))) and (image is None or cd <= col_max):
                        pred_f = float(bx[i]) + float(vx_bot[i]) * gap
                        pred_b = float(tx[j_val]) - float(vx_top[j_val]) * gap
                        err_tan = 0.5 * (abs(float(tx[j_val]) - pred_f) + abs(float(bx[i]) - pred_b))
                        if err_tan <= 18.0 + 0.16 * gap:
                            cand_v8.append((err_tan + 0.15 * gap + 0.35 * cd, i, j_val))
                    elif 150.0 <= dx <= 3200.0 and -4.0 <= raw_dy <= 35.0 and active_sc[i]["arc"] >= 45.0 and active_sc[j_val]["arc"] >= 45.0 and (image is None or cd <= 70.0):
                        if image is None or _sample_ink_bridge(bx[i], by[i], tx[j_val], ty[j_val], image) >= 0.35:
                            cand_v8.append((15.0 + 0.02 * dx + 1.2 * max(0.0, raw_dy) + 0.5 * cd, i, j_val))
            cand_v8.sort()
            for _, i, j in cand_v8:
                if i in next_sc or j in prev_sc: continue
                ri, rj = find_root(i), find_root(j)
                if ri == rj: continue
                parent[rj] = ri; next_sc[i] = j; prev_sc[j] = i
        else:
            cols = np.array([sc["col"] for sc in active_sc], dtype=np.float64)
            cand = []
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
        if total_arc < min_track_len:
            continue
        poly = []
        for idx_s, k in enumerate(seq):
            if idx_s > 0:
                poly.append(None)
            poly.extend(np.rint(_simplify_poly(active_sc[k]["pts"], dp_tol)).astype(int).tolist())
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
            scored_tracks.append((total_arc, poly))
    scored_tracks.sort(key=lambda t: -t[0])
    out, total_pts = [], 0
    for _, poly in scored_tracks[:MAX_CURVES]:
        n_pts = sum(1 for pt in poly if pt is not None)
        if total_pts + n_pts > MAX_POINTS:
            break
        out.append(poly)
        total_pts += n_pts
    return out


# --- Pure-Algorithmic Window-Level Deduplication & Continuation Merger (No ML) ---

def _interior_pts(parts: list[np.ndarray], trim_pts: int = 3) -> np.ndarray:
    chunks = []
    for arr in parts:
        s_pts, _ = _sample_curve([arr])
        if len(s_pts) > 2 * trim_pts + 2:
            chunks.append(s_pts[trim_pts:-trim_pts])
        else:
            chunks.append(s_pts)
    return np.vstack(chunks) if chunks else np.zeros((0, 2), dtype=np.float64)


def _parts_median_rgb(parts: list[np.ndarray], image: np.ndarray | None, end: str = "all") -> np.ndarray | None:
    if image is None or not parts:
        return None
    H, W = image.shape[:2]
    all_pts = np.vstack(parts)
    if end == "top":
        sel = all_pts[:min(20, len(all_pts))]
    elif end == "bot":
        sel = all_pts[-min(20, len(all_pts)):]
    else:
        sel = all_pts[::max(1, len(all_pts) // 24)]
    ys = np.clip(np.rint(sel[:, 1]).astype(np.int32), 0, H - 1)
    xs = np.clip(np.rint(sel[:, 0]).astype(np.int32), 0, W - 1)
    return np.median(image[ys, xs].astype(np.float64), axis=0)


def _parts_endpoint_vel(parts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float, float]:
    pts = np.vstack([a for a in parts if len(a) >= 2])
    if pts[0, 1] > pts[-1, 1] or (pts[0, 1] == pts[-1, 1] and pts[0, 0] > pts[-1, 0]):
        pts = pts[::-1]
    p_top, p_bot = pts[0], pts[-1]
    t_sub = pts[pts[:, 1] <= p_top[1] + 20.0]
    vx_top = float(np.clip((t_sub[-1, 0] - t_sub[0, 0]) / max(1.0, t_sub[-1, 1] - t_sub[0, 1]), -25.0, 25.0)) if len(t_sub) >= 2 else 0.0
    b_sub = pts[pts[:, 1] >= p_bot[1] - 20.0]
    vx_bot = float(np.clip((b_sub[-1, 0] - b_sub[0, 0]) / max(1.0, b_sub[-1, 1] - b_sub[0, 1]), -25.0, 25.0)) if len(b_sub) >= 2 else 0.0
    return p_top, p_bot, vx_top, vx_bot


def window_dedup_and_cont(
    curves: list,
    image: np.ndarray | None = None,
    enable_dedup: bool = True,
    merge_same_color_dup: bool = False,
    enable_cont: bool = False,
    dup_dist_px: float = 2.8,
    dup_frac: float = 0.65,
    cont_max_dy: float = 240.0,
    col_diff_max: float = 48.0,
    round_decimals: int | None = 0,
) -> list:
    """Slice curves at `y = 1600*k`, remove/merge window duplicates & continuations, pack recycled slots."""
    win_pieces = slice_curves_by_window(curves, window_h=float(WINDOW))
    out_win: dict[int, list[list[np.ndarray]]] = {}
    for k, pcs in win_pieces.items():
        # Step A: Window Deduplication (drop or merge shorter piece >=65% overlapping longer piece)
        if enable_dedup and len(pcs) > 1:
            items = []
            for p_parts in pcs:
                arc_len = sum(_arc_length(a) for a in p_parts)
                s_full = np.vstack([_sample_curve([a])[0] for a in p_parts])
                s_int = _interior_pts(p_parts, trim_pts=4)
                rgb = _parts_median_rgb(p_parts, image, "all")
                items.append([arc_len, list(p_parts), s_full, s_int, rgb])
            items.sort(key=lambda t: -t[0])
            kept: list = []
            kept_trees: list[cKDTree] = []
            for item in items:
                arc_len, p_parts, s_full, s_int, rgb = item
                merged_or_dropped = False
                if len(s_int) >= 10:
                    for k_idx, k_item in enumerate(kept):
                        # Quick bbox check before KDTree
                        if (
                            s_int[:, 0].min() > k_item[2][:, 0].max() + dup_dist_px
                            or s_int[:, 0].max() < k_item[2][:, 0].min() - dup_dist_px
                            or s_int[:, 1].min() > k_item[2][:, 1].max() + dup_dist_px
                            or s_int[:, 1].max() < k_item[2][:, 1].min() - dup_dist_px
                        ):
                            continue
                        ov = float((kept_trees[k_idx].query(s_int, distance_upper_bound=dup_dist_px)[0] <= dup_dist_px).mean())
                        if ov >= dup_frac:
                            if merge_same_color_dup:
                                cd = float(np.linalg.norm(rgb - k_item[4])) if (rgb is not None and k_item[4] is not None) else 0.0
                                if image is None or cd <= col_diff_max:
                                    k_item[1].extend(p_parts)
                                    k_item[0] += arc_len
                            merged_or_dropped = True
                            break
                if not merged_or_dropped:
                    kept.append(item)
                    kept_trees.append(cKDTree(s_full))
            pcs = [it[1] for it in kept]

        # Step B: Intra-Window Continuation Merging via 1-to-1 Hungarian
        if enable_cont and len(pcs) > 1:
            meta = []
            for idx, p_parts in enumerate(pcs):
                p_top, p_bot, vx_top, vx_bot = _parts_endpoint_vel(p_parts)
                col_t = _parts_median_rgb(p_parts, image, "top")
                col_b = _parts_median_rgb(p_parts, image, "bot")
                meta.append((p_top, p_bot, vx_top, vx_bot, col_t, col_b, p_parts))
            m_n = len(meta)
            max_cost = 18.0
            C = np.full((m_n, m_n), INF, dtype=np.float64)
            for i in range(m_n):
                _, p_bot_i, _, vx_b_i, _, col_b_i, _ = meta[i]
                for j in range(m_n):
                    if i == j:
                        continue
                    p_top_j, _, vx_t_j, _, col_t_j, _, _ = meta[j]
                    raw_dy = float(p_top_j[1] - p_bot_i[1])
                    if raw_dy < -8.0 or raw_dy > cont_max_dy:
                        continue
                    gap = max(0.0, raw_dy)
                    dx = abs(float(p_top_j[0] - p_bot_i[0]))
                    if dx > max(28.0, 12.0 * max(1.0, gap), min(200.0, abs(vx_b_i) * gap + 20.0)):
                        continue
                    pred_f = float(p_bot_i[0]) + vx_b_i * gap
                    pred_b = float(p_top_j[0]) - vx_t_j * gap
                    err_tan = 0.5 * (abs(float(p_top_j[0]) - pred_f) + abs(float(p_bot_i[0]) - pred_b))
                    if err_tan > 10.0 + 0.15 * gap:
                        continue
                    cd = float(np.linalg.norm(col_b_i - col_t_j)) if (col_b_i is not None and col_t_j is not None) else 0.0
                    if image is not None and cd > col_diff_max:
                        continue
                    C[i, j] = err_tan + 0.05 * gap + (0.20 * cd if image is not None else 0.0)
            slack = np.full((m_n, m_n), INF, dtype=np.float64)
            np.fill_diagonal(slack, max_cost)
            ri, ci = linear_sum_assignment(np.hstack([C, slack]))
            nxt, prv = {}, {}
            for r_i, c_i in zip(ri.tolist(), ci.tolist()):
                if c_i < m_n and C[r_i, c_i] < max_cost:
                    # Guard against cycles in tight negative-overlap pairs
                    cur = c_i
                    cyc = False
                    seen_c = {r_i}
                    while cur in nxt:
                        if cur in seen_c:
                            cyc = True; break
                        seen_c.add(cur); cur = nxt[cur]
                    if not cyc and cur != r_i:
                        nxt[r_i] = c_i; prv[c_i] = r_i
            merged_pcs = []
            vis = set()
            for pass_u in (True, False):
                for i in range(m_n):
                    if i not in vis and ((i not in prv) if pass_u else True):
                        comb, cur = [], i
                        while cur is not None and cur not in vis:
                            vis.add(cur); comb.extend(pcs[cur]); cur = nxt.get(cur)
                        merged_pcs.append(comb)
            pcs = merged_pcs

        out_win[k] = pcs

    packed, _ = pack_window_pieces_to_slots(out_win, round_decimals=round_decimals)
    return packed


# --- Oracle Arc Labeling (OL1 & OL12 Window Linker + Shared-Stem Audit) ---

def label_reeb_arcs_to_gt(arcs: list[dict], gt_curves: list) -> tuple[list[set[int]], int, int]:
    """Assign each atomic Reeb arc to GTs covering >=50% points within 4px, and count >=30% merged stems."""
    gt_trees = []
    for gc_poly in gt_curves:
        pts_l = [_sample_curve([a])[0] for a in _split_parts_np(gc_poly)]
        if pts_l:
            gt_trees.append(cKDTree(np.vstack(pts_l)))
        else:
            gt_trees.append(None)

    arc_labels: list[set[int]] = []
    n_shared_stems = 0
    for arc in arcs:
        pts = arc["pts"]
        sub = pts[::max(1, len(pts) // 250)] if len(pts) > 250 else pts
        lbls, stem_hits = set(), 0
        for g_idx, gt_tr in enumerate(gt_trees):
            if gt_tr is None:
                continue
            cov = float(np.isfinite(gt_tr.query(sub, distance_upper_bound=TAU + 1e-9)[0]).mean())
            if cov >= 0.50:
                lbls.add(g_idx)
            if cov >= 0.30:
                stem_hits += 1
        if stem_hits >= 2:
            n_shared_stems += 1
        arc_labels.append(lbls)
    return arc_labels, n_shared_stems, len(arcs)


def oracle_ol12_window_linker(arcs: list[dict], gt_curves: list) -> list:
    """OL12: slice atomic Reeb arcs at `y=1600*k`, assign clean pieces to GTs (>=0.35 cov), dup stems >=0.30, merge per (win, GT)."""
    gt_trees = []
    for gc_poly in gt_curves:
        pts_l = [_sample_curve([a])[0] for a in _split_parts_np(gc_poly)]
        gt_trees.append(cKDTree(np.vstack(pts_l)) if pts_l else None)

    raw_arcs = [arc["pts"].tolist() for arc in arcs]
    win_arcs = slice_curves_by_window(raw_arcs, window_h=float(WINDOW))
    out_win: dict[int, list[list[np.ndarray]]] = {}
    for k, pcs in win_arcs.items():
        gt_groups: dict[int, list[np.ndarray]] = {}
        standalone: list[list[np.ndarray]] = []
        for p_parts in pcs:
            arr = p_parts[0]
            sub = arr[::max(1, len(arr) // 200)] if len(arr) > 200 else arr
            matched_gs = []
            for g_idx, gt_tr in enumerate(gt_trees):
                if gt_tr is None:
                    continue
                cov = float(np.isfinite(gt_tr.query(sub, distance_upper_bound=TAU + 1e-9)[0]).mean())
                if cov >= 0.30:
                    matched_gs.append((cov, g_idx))
            if matched_gs:
                for _, g_idx in matched_gs:
                    gt_groups.setdefault(g_idx, []).extend(p_parts)
            elif sum(_arc_length(a) for a in p_parts) >= 120.0:
                standalone.append(p_parts)
        res_pcs = list(gt_groups.values()) + standalone
        out_win[k] = res_pcs
    packed, _ = pack_window_pieces_to_slots(out_win, round_decimals=1)
    return packed


# --- Worker & Main Execution ---

def _process_png_well_worker(item: tuple) -> dict:
    wid, img_p, mask_p, gt_c_str, gt_z_str = item
    gt_curves = json.loads(gt_c_str)
    m_png = np.asarray(Image.open(mask_p), dtype=np.uint8)
    img_rgb = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    H, W = m_png.shape
    fg = m_png > 0
    del m_png

    z_ok = isinstance(gt_z_str, str) and bool(gt_z_str.strip())
    z_arr = np.asarray(json.loads(gt_z_str), dtype=np.float64) if z_ok else np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)
    if z_arr.ndim != 2 or len(z_arr) == 0:
        z_arr = np.array([[0.0, 0.0, float(W), float(H)]], dtype=np.float64)

    # Cached DAG state for P0 (default absorb_h=8, stub_h=3) and P1 (gentle absorb_h=4, stub_h=1)
    state_v7 = build_reeb_arcs_state(fg, image=img_rgb, absorb_h=8, stub_h=3)
    state_p1 = build_reeb_arcs_state(fg, image=img_rgb, absorb_h=4, stub_h=1)

    p0 = link_reeb_state_to_curves(state_v7, image=img_rgb, linker_mode="v7", min_track_len=120.0)
    p1 = link_reeb_state_to_curves(state_p1, image=img_rgb, linker_mode="v7", min_track_len=65.0)
    p2 = link_reeb_state_to_curves(state_v7, image=img_rgb, linker_mode="v8_null", min_track_len=120.0)

    p3a = window_dedup_and_cont(p2, image=img_rgb, enable_dedup=True, merge_same_color_dup=False, enable_cont=False)
    p3b = window_dedup_and_cont(p2, image=img_rgb, enable_dedup=True, merge_same_color_dup=True, enable_cont=False)
    p4 = window_dedup_and_cont(p2, image=img_rgb, enable_dedup=True, merge_same_color_dup=True, enable_cont=True)

    # Exact y=0 window forensics on capped P0_reeb_v7
    p0_capped = [cap_part_length(c) for c in p0][:MAX_CURVES]
    forensics = analyze_well_windows_exact(gt_curves, p0_capped, z_arr, fg_mask=fg)

    # Oracle ceilings OL1, OL12, R_win, OL12+R_win
    if not state_v7.get("empty", True):
        arc_labels, n_shared_stems, n_arcs = label_reeb_arcs_to_gt(state_v7["arcs"], gt_curves)
        p_ol1 = link_reeb_state_to_curves(state_v7, image=img_rgb, linker_mode="v7", oracle_arc_labels=arc_labels, min_track_len=120.0)
        p_ol12 = oracle_ol12_window_linker(state_v7["arcs"], gt_curves)
    else:
        n_shared_stems, n_arcs = 0, 0
        p_ol1, p_ol12 = [], []
    p_r_win = apply_oracle_r_win(p0, gt_curves, z_arr)
    p_ol12_r_win = apply_oracle_r_win(p_ol12, gt_curves, z_arr)

    del fg, img_rgb, state_v7, state_p1
    gc.collect()

    preds = {
        "P0_reeb_v7": p0,
        "P1_gentle_absorb": p1,
        "P2_stage2_v8_null": p2,
        "P3a_win_dedup_drop": p3a,
        "P3b_win_dedup_merge": p3b,
        "P4_win_dedup_cont": p4,
        "OL1_zone_oracle": p_ol1,
        "OL12_win_link_oracle": p_ol12,
        "R_win_oracle": p_r_win,
        "OL12_plus_R_win": p_ol12_r_win,
    }
    pred_json = {k: json.dumps([cap_part_length(c) for c in v][:MAX_CURVES], separators=(",", ":")) for k, v in preds.items()}
    return {
        "wid": wid,
        "forensics": forensics,
        "n_shared_stems": n_shared_stems,
        "n_arcs": n_arcs,
        "pred_json": pred_json,
    }


def main():
    t0 = time.time()
    metric_dir = _prepare_metric_dir()
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric  # unmodified official metric.py

    b12_csv = find("train_curves_b12.csv")
    b12_masks = find("train_masks_b12")
    b12_imgs = find("train_images_b12")
    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    sol_full["Usage"] = "Public"

    lines: list[str] = []
    def emit(s: str = ""):
        print(s, flush=True)
        lines.append(s)

    # =========================================================================
    # PART 1: METRIC VERIFICATION ON ALL 415 REAL B12 GT WELLS
    # =========================================================================
    emit(f"=== PART 1: OFFICIAL `metric.py` VERIFICATION ON ALL {len(sol_full)} `b12` GT WELLS (`train_curves_b12.csv` / `curve_pq`) ===")
    gt_variants = {
        "0_gt_identity": [],
        "1_gt_slot_recycled_perm": [],
        "2_gt_dp_0.3px": [],
        "3_gt_dp_0.5px": [],
        "4_gt_dp_1.0px": [],
    }
    pts_tot = {k: 0 for k in gt_variants}
    slot_counts = []
    for r in sol_full.itertuples(index=False):
        wid = str(r.id)
        gt_c = json.loads(r.curves)
        c_id = [cap_part_length(c) for c in gt_c if sum(1 for p in c if p is not None) >= 2]
        c_slot, n_sl = slice_and_pack_window_slots(c_id, perm_seed=SEED, round_decimals=2)
        c_dp03 = simplify_curves(c_id, 0.3, round_decimals=2)
        c_dp05 = simplify_curves(c_id, 0.5, round_decimals=2)
        c_dp10 = simplify_curves(c_id, 1.0, round_decimals=2)
        slot_counts.append(n_sl)
        row_map = {
            "0_gt_identity": c_id,
            "1_gt_slot_recycled_perm": c_slot,
            "2_gt_dp_0.3px": c_dp03,
            "3_gt_dp_0.5px": c_dp05,
            "4_gt_dp_1.0px": c_dp10,
        }
        for k, v in row_map.items():
            pts_tot[k] += sum(sum(1 for pt in c if pt is not None) for c in v)
            js = json.dumps(v, separators=(",", ":"))
            metric._parse_curves(js, metric.ParticipantVisibleError, f"{k}:{wid}")
            gt_variants[k].append({"id": wid, "curves": js})

    sc_arr_sl = np.asarray(slot_counts, dtype=np.int64)
    emit(f"Recycled GT slots per well across {len(sol_full)} wells: min={int(sc_arr_sl.min())}, median={float(np.median(sc_arr_sl)):.1f}, p95={float(np.percentile(sc_arr_sl, 95)):.1f}, max={int(sc_arr_sl.max())} (vs MAX_CURVES=300)")
    for k, rows_k in gt_variants.items():
        sub_k = pd.DataFrame(rows_k)
        s_pq = float(metric.score(sol_full, sub_k, "id", n_jobs=2))
        pt_red = 100.0 * (1.0 - pts_tot[k] / max(1, pts_tot["0_gt_identity"]))
        emit(f"  {k:25s} [b12-oracle-415]: curve_pq={s_pq:.6f} | total_pts={pts_tot[k]:,} (delta_pts={-pt_red:+.1f}%)")

    # =========================================================================
    # PART 2: PNG MASK TESTBED (`dev60` + `unseen150` = 210 wells)
    # =========================================================================
    dev60 = sol_full.sample(min(60, len(sol_full)), random_state=0).reset_index(drop=True)
    dev60_ids = set(dev60["id"].astype(str))
    unseen355 = sol_full[~sol_full["id"].astype(str).isin(dev60_ids)].reset_index(drop=True)
    unseen150 = unseen355.sample(min(150, len(unseen355)), random_state=SEED).reset_index(drop=True)
    cohorts = [("dev60", "[b12-oracle]", dev60), ("unseen150", "[b12-oracle-unseen150]", unseen150)]
    eval_df = pd.concat([dev60, unseen150], ignore_index=True)

    tasks = [
        (str(r.id), os.path.join(b12_imgs, f"{r.id}.tif"), os.path.join(b12_masks, f"{r.id}.png"), r.curves, getattr(r, "zone", ""))
        for r in eval_df.itertuples(index=False)
    ]
    n_workers = min(4, max(2, os.cpu_count() or 2))
    results = []
    with mp.get_context("spawn").Pool(processes=n_workers, maxtasksperchild=6) as pool:
        for idx, res in enumerate(pool.imap(_process_png_well_worker, tasks), 1):
            results.append(res)
            if idx == 1 or idx % 30 == 0 or idx == len(tasks):
                emit(f"  Processed PNG testbed {idx}/{len(tasks)} wells ({(time.time()-t0)/60:.1f} min)")

    by_wid = {r["wid"]: r for r in results}
    rng = np.random.default_rng(SEED)

    def _boot(vals):
        arr = np.asarray(vals, dtype=np.float64)
        bm = arr[rng.integers(0, len(arr), size=(10_000, len(arr)))].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return float(arr.mean()), float(bm.std(ddof=1)), float(lo), float(hi)

    def _paired(ref_map, cand_map, wids):
        keys = [w for w in wids if ref_map.get(w) is not None and cand_map.get(w) is not None]
        diffs = np.array([cand_map[w] - ref_map[w] for w in keys], dtype=np.float64)
        bd = diffs[rng.integers(0, len(keys), size=(10_000, len(keys)))].mean(axis=1)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        return len(keys), float(np.mean([ref_map[w] for w in keys])), float(np.mean([cand_map[w] for w in keys])), float(diffs.mean()), float(bd.std(ddof=1)), float(lo), float(hi), float((bd > 0).mean())

    # Report exact `y=0`-aligned missed/spurious breakdown on both cohorts + pooled all 210
    all_wids = [str(w) for w in eval_df["id"] if str(w) in by_wid]
    f_all = [by_wid[w]["forensics"] for w in all_wids]
    tot_w = sum(f["n_windows"] for f in f_all)
    tot_gt = sum(f["n_gt_win"] for f in f_all)
    tot_pr = sum(f["n_pred_win"] for f in f_all)
    tot_ma = sum(f["n_matched_win"] for f in f_all)
    tot_mi = tot_gt - tot_ma
    tot_sp = tot_pr - tot_ma
    tot_sh = sum(by_wid[w]["n_shared_stems"] for w in all_wids)
    tot_ar = sum(by_wid[w]["n_arcs"] for w in all_wids)

    emit(f"\n=== PART 2A: EXACT `y=0` WINDOW FORENSICS ON `P0_reeb_v7` PNG (`n={len(all_wids)}`, [b12-oracle-210], `train_curves_b12.csv`) ===")
    emit(f"  windows={tot_w} | pooled_gt={tot_gt} ({tot_gt/tot_w:.2f}/win) | pred={tot_pr} ({tot_pr/tot_w:.2f}/win) | matched={tot_ma} ({tot_ma/tot_w:.2f}/win) | missed={tot_mi} | spurious={tot_sp}")
    emit(f"  per_well_mean_gt/win={np.mean([f['n_gt_win']/max(1,f['n_windows']) for f in f_all]):.2f} | per_well_mean_matched/win={np.mean([f['n_matched_win']/max(1,f['n_windows']) for f in f_all]):.2f}")
    emit(f"  atomic_arcs={tot_ar} | shared_stems (>=2 GTs @ >=30% cov)={tot_sh} ({100*tot_sh/max(1,tot_ar):.2f}%)")
    ep_tot = max(1, sum(f["frag_ep_horiz"] + f["frag_ep_vert"] for f in f_all))
    emit(f"  fragment_endpoint_GT_slope: horiz_or_osc(|dx/dy|>1)={sum(f['frag_ep_horiz'] for f in f_all)} ({100*sum(f['frag_ep_horiz'] for f in f_all)/ep_tot:.1f}%) | vert={sum(f['frag_ep_vert'] for f in f_all)} ({100*sum(f['frag_ep_vert'] for f in f_all)/ep_tot:.1f}%)")
    emit(f"  missed breakdown (total={tot_mi}, info_small_gt<150px={sum(f['info_small_gt_lt150'] for f in f_all)}):")
    for bk in MISSED_BUCKETS:
        cnt = sum(f["missed_cnt"][bk] for f in f_all)
        pw_frac = float(np.mean([f["missed_cnt"][bk] / max(1, f["n_windows"]) for f in f_all]))
        emit(f"    {bk:24s}: {cnt:6d} ({100*cnt/max(1,tot_mi):5.1f}%) | per_well={pw_frac:.3f}/win | denom_cost={0.5*cnt:.0f}")
    emit(f"  spurious breakdown (total={tot_sp}):")
    for bk in SPUR_BUCKETS:
        cnt = sum(f["spur_cnt"][bk] for f in f_all)
        pw_frac = float(np.mean([f["spur_cnt"][bk] / max(1, f["n_windows"]) for f in f_all]))
        emit(f"    {bk:24s}: {cnt:6d} ({100*cnt/max(1,tot_sp):5.1f}%) | per_well={pw_frac:.3f}/win | denom_cost={0.5*cnt:.0f}")

    # Evaluate every stage on official `metric.py` across dev60 and unseen150
    stage_order = [
        "P0_reeb_v7", "P1_gentle_absorb", "P2_stage2_v8_null",
        "P3a_win_dedup_drop", "P3b_win_dedup_merge", "P4_win_dedup_cont",
        "OL1_zone_oracle", "OL12_win_link_oracle", "R_win_oracle", "OL12_plus_R_win",
    ]
    for coh_name, coh_tag, coh_df in cohorts:
        wids_c = [str(w) for w in coh_df["id"]]
        emit(f"\n=== PART 2B: PNG RESULTS ON `{coh_name}` ({coh_tag}, `train_curves_b12.csv` / `curve_pq`, n={len(wids_c)}) ===")
        emit("stage                 | tag                    | curve_pq | boot_se | 95%_CI           | pairs/w | missed/w | spur/w")
        emit("-" * 116)
        pw_scores = {}
        for sk in stage_order:
            sub = pd.DataFrame({"id": wids_c, "curves": [by_wid[w]["pred_json"][sk] for w in wids_c]})
            det = metric.score_per_well(coh_df, sub, "id", details=True, n_jobs=2)
            pw = {w: (det[w][0] if det.get(w) is not None else None) for w in wids_c}
            pw_scores[sk] = pw
            arr = np.array([det[w] for w in wids_c if det.get(w) is not None], dtype=np.float64)
            m, se, lo, hi = _boot(arr[:, 0])
            emit(f"{sk:21s} | {coh_tag:22s} | {m:8.4f} | {se:7.4f} | [{lo:.4f}, {hi:.4f}] | {arr[:,1].mean():7.2f} | {arr[:,2].mean():8.2f} | {arr[:,3].mean():6.2f}")

            if sk == "P0_reeb_v7":
                max_diff = max(abs(float(det[w][0]) - float(by_wid[w]["forensics"]["well_pq"])) for w in wids_c if det.get(w) is not None)
                emit(f"    [Metric Parity Assert max |local_pq - official_metric_pq| = {max_diff:.6f}]")

        emit(f"  Paired bootstrap deltas on `{coh_name}` vs `P0_reeb_v7`:")
        for sk in stage_order[1:]:
            np_c, rm, cm, d, se, lo, hi, pval = _paired(pw_scores["P0_reeb_v7"], pw_scores[sk], wids_c)
            emit(f"    {sk:21s} vs P0: {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")

    out_p = Path("/kaggle/working/phase2c_png_oracle_report.txt")
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nDONE in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
