"""Self-contained Kaggle GPU (`2x T4`) Phase 4b-1: `v2` 10-Ch + `v1` `prob2x` `b11` OOF -> `b12-dev280` `[nested]`.

Strictly honors data splits (`holdout135` 100% locked/untouched):
  1. Runs `v1 resnet34d` EMA + 10-ch `v2 convnext_tiny` EMA (`batch=6` cross-row, CUDA OOM auto-halve) on untouched `b11`.
  2. Extracts atomic Reeb graphs + `C4b_v2_c10` + `C4b_ens_mix` candidates with window-local neural features.
  3. Fits 5-fold well-grouped OOF `EdgeLinkerGBDT` + `HiGHS/OR-Tools MCF (k=2)` + 3 `WindowRanker2Round` ensembles (`b11` OOF).
  4. Saves `/kaggle/working/phase4b_trained_models.pkl` and evaluates all 6 stages strictly `[nested]` on `b12-dev280`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import contextlib
import copy
import ctypes
import gc
import hashlib
import heapq
import importlib.util
import json
import math
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", message="X does not have valid feature names.*")


def _bootstrap_offline_wheels() -> None:
    req = (
        ("cv2", "opencv-python-headless"),
        ("yaml", "pyyaml"),
        ("safetensors", "safetensors"),
        ("huggingface_hub", "huggingface_hub"),
        ("timm", "timm"),
        ("lightgbm", "lightgbm"),
    )
    missing = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
    if not missing or not os.path.isdir("/kaggle/input"):
        return
    wdir = None
    for dp, _, fns in os.walk("/kaggle/input"):
        if any(fn.endswith(".whl") for fn in fns):
            wdir = dp
            break
    if wdir is None:
        return
    if "timm" in missing:
        for dep in ("typing_extensions", "packaging", "filelock", "fsspec", "tqdm"):
            if importlib.util.find_spec(dep) is None and dep not in missing:
                missing.append(dep)
    print(f"Installing offline wheels from {wdir}: {missing}", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--find-links", wdir, *missing],
        check=False,
    )


_bootstrap_offline_wheels()

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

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
TILE_BATCH = 3
N_B11_TRAIN = 180
SEEN80_LIMIT = 80
FRESH200_LIMIT = 200
SEED = 2026
MAX_B11_S = 3.0 * 3600
MAX_TOTAL_S = 11.4 * 3600
TMP_PROB_DIR = "/kaggle/working/_p4b_prob"
MAP_NAMES = ("v2_c10", "ens_mix", "valley_u8", "mult2_u8", "in_zone_u8")

STAGE_ORDER = [
    "P4B_0_d2_c10_ref",
    "P4B_1_d4_ens_ref",
    "P4B_2_mcf_k2",
    "P4B_3_c10_rank2r",
    "P4B_4_c4b_dual_rank2r",
    "P4B_5_full_union_rank2r",
]
CAND_SIMPLICITY_ORDER = (
    "P4B_2_mcf_k2",
    "P4B_3_c10_rank2r",
    "P4B_4_c4b_dual_rank2r",
    "P4B_5_full_union_rank2r",
)

# --- Embedded Curve-PQ Utilities (`src/curve_pq.py`) ---

"""Curve-PQ local evaluation module mirroring official metric.py + native Rust kernel.

If an unmodified official `metric.py` is placed in the repository root or `data/metric.py`,
`crosscheck.py` verifies exact numerical agreement against this module.
"""



TAU = 4.0            # pixels; 95th percentile of annotation error measured on train
STEP = 1.0           # resampling step along a polyline, pixels
MIN_LEN = 50         # minimal length of a clipped curve, pixels
PAIR_F_MIN = 0.5     # minimal F for a pair to count
WINDOW = 1600        # rows; default scoring window

MAX_CURVES = 300
MAX_POINTS = 5_000_000
MAX_COORD = 1_000_000.0
MAX_CURVE_LENGTH = 2_000_000.0
MAX_NEIGHBOUR_PAIRS = 5_000_000


class ParticipantVisibleError(Exception):
    """Errors with a message that is safe to show to participants."""


def _load_native():
    here = Path(__file__).resolve().parent
    ext = "dylib" if sys.platform == "darwin" else "so"
    cand = here / f"libmetric_native.{ext}"
    if not cand.exists():
        return None
    try:
        lib = ctypes.CDLL(str(cand))
        lib.wm_windows.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.c_double, ctypes.POINTER(ctypes.c_int64),
        ]
        lib.wm_windows.restype = ctypes.POINTER(ctypes.c_double)
        lib.wm_well.argtypes = [
            ctypes.c_char_p, ctypes.c_int64,
            ctypes.c_char_p, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.c_double, ctypes.POINTER(ctypes.c_int64),
        ]
        lib.wm_well.restype = ctypes.POINTER(ctypes.c_double)
        lib.wm_free.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
        lib.wm_free.restype = None
        return lib
    except OSError:
        return None


_NATIVE = _load_native()


class _Curve:
    __slots__ = ("pts", "_tree", "bbox")

    def __init__(self, pts):
        self.pts = pts
        self._tree = None
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        self.bbox = (lo[0], lo[1], hi[0], hi[1])

    @property
    def tree(self):
        if self._tree is None:
            self._tree = cKDTree(self.pts, balanced_tree=False, compact_nodes=False)
        return self._tree


def _empty(cell):
    return cell is None or (isinstance(cell, float) and math.isnan(cell)) or (isinstance(cell, str) and not cell.strip())


def _parse_curves(cell, err, what):
    if _empty(cell):
        return []
    try:
        data = json.loads(cell) if isinstance(cell, str) else cell
    except ValueError:
        raise err(f"{what}: not valid JSON")
    if not isinstance(data, list):
        raise err(f"{what}: expected a list of curves")
    if len(data) > MAX_CURVES:
        raise err(f"{what}: more than {MAX_CURVES} curves")
    out, total = [], 0
    for k, c in enumerate(data):
        if not isinstance(c, list):
            raise err(f"{what}: curve {k} is not a list of [x, y] points")
        gaps = [i for i, p in enumerate(c) if p is None]
        if gaps:
            cuts = [-1] + gaps + [len(c)]
            lens = [e - s - 1 for s, e in zip(cuts[:-1], cuts[1:])]
            lens = [n for n in lens if n > 0]
            points = [p for p in c if p is not None]
        else:
            lens = [len(c)] if c else []
            points = c
        if not points:
            raise err(f"{what}: curve {k} needs at least two points")
        try:
            a = np.asarray(points, dtype=float)
        except (ValueError, TypeError):
            raise err(f"{what}: curve {k} is not a list of [x, y] numbers")
        if a.ndim != 2 or a.shape[1] != 2:
            raise err(f"{what}: curve {k} must have shape (n, 2)")
        if not np.isfinite(a).all() or np.abs(a).max() > MAX_COORD:
            raise err(f"{what}: curve {k} has non-finite or out-of-range coordinates")
        total += a.shape[0]
        if total > MAX_POINTS:
            raise err(f"{what}: more than {MAX_POINTS} points")
        edges = np.concatenate([[0], np.cumsum(lens)])
        if err is ParticipantVisibleError:
            seg = np.hypot(np.diff(a[:, 0]), np.diff(a[:, 1]))
            seg[edges[1:-1] - 1] = 0.0
            cs = np.concatenate([[0.0], np.cumsum(seg)])
            if (cs[edges[1:] - 1] - cs[edges[:-1]] > MAX_CURVE_LENGTH).any():
                raise err(f"{what}: curve {k} is too long")
        arrays = [a[s:e] for s, e, n in zip(edges[:-1], edges[1:], lens) if n >= 2]
        if not arrays:
            raise err(f"{what}: curve {k} needs at least two points")
        out.append(arrays)
    return out


def _parse_zone(cell):
    zone = _parse_curves_like(cell)
    if zone.size == 0:
        raise ValueError("empty zone in solution")
    return zone


def _parse_curves_like(cell):
    data = json.loads(cell) if isinstance(cell, str) else cell
    a = np.asarray(data, dtype=float)
    if a.ndim != 2 or a.shape[1] != 4:
        raise ValueError("zone must be a list of [x0, y0, x1, y1]")
    return a


def _sample(poly):
    seg = np.hypot(*np.diff(poly, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    length = s[-1]
    if length == 0:
        return poly[:1]
    t = np.append(np.arange(0.0, length, STEP), length)
    return np.column_stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])])


def _clip(pts, zone):
    inside = np.zeros(len(pts), bool)
    for x0, y0, x1, y1 in zone:
        inside |= (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    if not inside.any():
        return pts[:0]
    e = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(np.int8), [0]])))
    need = MIN_LEN / STEP
    keep = [pts[a:b] for a, b in zip(e[::2], e[1::2]) if b - a >= need]
    return np.concatenate(keep) if keep else pts[:0]


def _prepare(parts, zone):
    chunks = [c for c in (_clip(_sample(a), zone) for a in parts) if len(c)]
    if not chunks:
        return None
    pts = np.concatenate(chunks)
    return None if len(pts) < MIN_LEN / STEP else _Curve(pts)


def _pair_f(p, g):
    m = TAU + 1e-6
    bx0, by0, bx1, by1 = g.bbox
    px, py = p.pts[:, 0], p.pts[:, 1]
    pu = float(((px >= bx0 - m) & (px <= bx1 + m) & (py >= by0 - m) & (py <= by1 + m)).mean())
    bx0, by0, bx1, by1 = p.bbox
    gx, gy = g.pts[:, 0], g.pts[:, 1]
    ru = float(((gx >= bx0 - m) & (gx <= bx1 + m) & (gy >= by0 - m) & (gy <= by1 + m)).mean())
    if pu + ru == 0 or 2 * pu * ru / (pu + ru) < PAIR_F_MIN:
        return 0.0
    dp, _ = g.tree.query(p.pts, distance_upper_bound=TAU + 1e-9)
    precision = float(np.isfinite(dp).mean())
    if 2 * precision / (precision + 1.0) < PAIR_F_MIN:
        return 0.0
    dg, _ = p.tree.query(g.pts, distance_upper_bound=TAU + 1e-9)
    recall = float(np.isfinite(dg).mean())
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _sample_curve(arrays):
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


def _clip_window(sp, zone):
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


class _Parts:
    def __init__(self, curves):
        self.curves = [_Sampled(*_sample_curve(arrays)) for arrays in curves]
        self.ymin = np.array([sp.ys[0] for sp in self.curves]) if self.curves else np.zeros(0)
        self.ymax = np.array([sp.ys[-1] for sp in self.curves]) if self.curves else np.zeros(0)

    def window(self, zone):
        cand = np.flatnonzero((self.ymax >= zone[:, 1].min()) & (self.ymin <= zone[:, 3].max()))
        out = []
        for i in cand:
            c = _prepare_sampled([self.curves[i]], zone)
            if c is not None:
                out.append(c)
        return out


def _prepare_sampled(parts, zone):
    chunks = [c for c in (_clip_window(sp, zone) for sp in parts) if len(c)]
    if not chunks:
        return None
    pts = np.concatenate(chunks)
    return None if len(pts) < MIN_LEN / STEP else _Curve(pts)


def _unpack_native_buffer(ptr, out_len):
    arr = np.ctypeslib.as_array(ptr, shape=(out_len,)).copy()
    _NATIVE.wm_free(ptr, out_len)
    results, weights = [], []
    pos = 0
    while pos < out_len:
        ng = int(arr[pos])
        np_ = int(arr[pos + 1])
        wlen = float(arr[pos + 2])
        pos += 3
        if np_ == 0:
            results.append((0.0, 0, ng, 0))
        else:
            F = arr[pos:pos + np_ * ng].reshape(np_, ng)
            pos += np_ * ng
            results.append(_assign(F, ng, np_))
        weights.append(wlen)
    return results, weights


def _flatten_parts(curves):
    if not curves:
        return np.zeros((0, 2), np.float64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    pts_list, lens, curve_of = [], [], []
    for ci, arrays in enumerate(curves):
        for a in arrays:
            pts_list.append(np.ascontiguousarray(a, dtype=np.float64))
            lens.append(len(a))
            curve_of.append(ci)
    if not pts_list:
        return np.zeros((0, 2), np.float64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    return (
        np.ascontiguousarray(np.concatenate(pts_list, axis=0), dtype=np.float64),
        np.ascontiguousarray(lens, dtype=np.int64),
        np.ascontiguousarray(curve_of, dtype=np.int64),
    )


def _native_windows(gt_curves, pred_curves, zone, chunk):
    if _NATIVE is None:
        return None
    g_pts, g_lens, g_curve = _flatten_parts(gt_curves)
    p_pts, p_lens, p_curve = _flatten_parts(pred_curves)
    z = np.ascontiguousarray(zone, dtype=np.float64)
    out_len = ctypes.c_int64(0)
    gp = g_pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if len(g_pts) else ctypes.POINTER(ctypes.c_double)()
    gl = g_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if len(g_lens) else ctypes.POINTER(ctypes.c_int64)()
    gc = g_curve.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if len(g_curve) else ctypes.POINTER(ctypes.c_int64)()
    pp = p_pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if len(p_pts) else ctypes.POINTER(ctypes.c_double)()
    pl = p_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if len(p_lens) else ctypes.POINTER(ctypes.c_int64)()
    pc = p_curve.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if len(p_curve) else ctypes.POINTER(ctypes.c_int64)()
    zp = z.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    ptr = _NATIVE.wm_windows(
        gp, len(g_lens), gl, gc, len(gt_curves),
        pp, len(p_lens), pl, pc, len(pred_curves),
        zp, len(z), float(chunk), ctypes.byref(out_len),
    )
    if not ptr:
        return None
    return _unpack_native_buffer(ptr, out_len.value)


def _native_well_json(g_str, p_str, zone, chunk):
    if _NATIVE is None or not isinstance(g_str, str) or not isinstance(p_str, str):
        return None
    gb = g_str.encode("utf-8")
    pb = p_str.encode("utf-8") if p_str.strip() else b"[]"
    z = np.ascontiguousarray(zone, dtype=np.float64)
    out_len = ctypes.c_int64(0)
    ptr = _NATIVE.wm_well(
        gb, len(gb), pb, len(pb),
        z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(z),
        float(chunk), ctypes.byref(out_len),
    )
    if not ptr:
        return None
    return _unpack_native_buffer(ptr, out_len.value)


def score_well(gt_curves, pred_curves, zone, details=False, chunk=None, weighted=False, use_native=True):
    """Score of one well; None if no annotated curve is left in the zone."""
    if chunk:
        zone = np.asarray(zone, float)
        native = _native_windows(gt_curves, pred_curves, zone, chunk) if (use_native and _NATIVE is not None) else None
        if native is not None:
            results, weights = native
        else:
            G_all, P_all = _Parts(gt_curves), _Parts(pred_curves)
            results, weights = [], []
            for ya in np.arange(math.floor(zone[:, 1].min() / chunk) * chunk, zone[:, 3].max(), chunk):
                zc = zone.copy()
                zc[:, 1] = np.maximum(zc[:, 1], ya)
                zc[:, 3] = np.minimum(zc[:, 3], ya + chunk)
                zc = zc[zc[:, 3] > zc[:, 1]]
                if len(zc) == 0:
                    continue
                G = G_all.window(zc)
                if not G:
                    continue
                P = P_all.window(zc)
                results.append(_match(G, P))
                weights.append(sum(len(c.pts) for c in G))
        return _summarize(results, weights, details, weighted)
    G = [c for c in (_prepare(a, zone) for a in gt_curves) if c is not None]
    if not G:
        return None
    P = [c for c in (_prepare(a, zone) for a in pred_curves) if c is not None]
    r = _match(G, P)
    return r if details else r[0]


def _summarize(results, weights, details, weighted):
    if not results:
        return None
    r = np.average(np.array(results, float), axis=0, weights=weights if weighted else None)
    return tuple(r) if details else float(r[0])


def _assign(F, n_g, n_p):
    r, c = linear_sum_assignment(-F)
    ok = F[r, c] >= PAIR_F_MIN
    pairs = int(ok.sum())
    missed = n_g - pairs
    spurious = n_p - pairs
    value = float(F[r, c][ok].sum() / (pairs + 0.5 * missed + 0.5 * spurious))
    return (value, pairs, missed, spurious)


def _match(G, P):
    if not P:
        return (0.0, 0, len(G), 0)
    n_g, n_p = len(G), len(P)
    gl = np.array([len(c.pts) for c in G])
    pl = np.array([len(c.pts) for c in P])
    tg = cKDTree(np.concatenate([c.pts for c in G]), balanced_tree=False, compact_nodes=False)
    tp = cKDTree(np.concatenate([c.pts for c in P]), balanced_tree=False, compact_nodes=False)
    reach = TAU + 1e-9
    if tp.count_neighbors(tg, reach) > MAX_NEIGHBOUR_PAIRS:
        return _match_pairwise(G, P)
    g_of = np.repeat(np.arange(n_g), gl)
    p_of = np.repeat(np.arange(n_p), pl)
    m = tp.sparse_distance_matrix(tg, reach, output_type="ndarray")
    i, j = m["i"], m["j"]
    u = np.unique(i * n_g + g_of[j])
    prec = np.bincount(p_of[u // n_g] * n_g + u % n_g, minlength=n_p * n_g).reshape(n_p, n_g) / pl[:, None]
    u = np.unique(j * n_p + p_of[i])
    rec = np.bincount(g_of[u // n_p] * n_p + u % n_p, minlength=n_p * n_g).reshape(n_g, n_p).T / gl[None, :]
    tot = prec + rec
    F = np.where(tot > 0, 2 * prec * rec / np.where(tot > 0, tot, 1.0), 0.0)
    F[F < PAIR_F_MIN] = 0.0
    return _assign(F, n_g, n_p)


def _match_pairwise(G, P):
    pb = np.array([c.bbox for c in P])
    gb = np.array([c.bbox for c in G])
    near = ((pb[:, None, 0] <= gb[None, :, 2] + TAU) & (pb[:, None, 2] >= gb[None, :, 0] - TAU)
            & (pb[:, None, 1] <= gb[None, :, 3] + TAU) & (pb[:, None, 3] >= gb[None, :, 1] - TAU))
    F = np.zeros((len(P), len(G)))
    for i, j in zip(*np.nonzero(near)):
        f = _pair_f(P[i], G[j])
        F[i, j] = f if f >= PAIR_F_MIN else 0.0
    return _assign(F, len(G), len(P))


def _score_one_row(args):
    wid, g_cell, z_cell, p_cell, details, chunk, weighted, use_native = args
    zone = _parse_zone(z_cell)
    if chunk and use_native and _NATIVE is not None and isinstance(g_cell, str) and isinstance(p_cell, str):
        native = _native_well_json(g_cell, p_cell, zone, chunk)
        if native is not None:
            results, weights = native
            return wid, _summarize(results, weights, details, weighted)
    gt = _parse_curves(g_cell, ValueError, f"solution {wid}")
    pr = _parse_curves(p_cell, ParticipantVisibleError, f"submission {wid}")
    return wid, score_well(gt, pr, zone, details=details, chunk=chunk, weighted=weighted, use_native=use_native)


def score_per_well(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str = "id",
    details: bool = False,
    chunk: int | None = WINDOW,
    weighted: bool = False,
    n_jobs: int = 1,
    use_native: bool = True,
) -> dict:
    if row_id_column_name not in submission.columns or "curves" not in submission.columns:
        raise ParticipantVisibleError(f"submission must have columns '{row_id_column_name}' and 'curves'")
    sol_ids = solution[row_id_column_name].astype(str)
    sub_ids = submission[row_id_column_name].astype(str)
    if sub_ids.duplicated().any():
        raise ParticipantVisibleError("submission has duplicate well ids")
    unknown = set(sub_ids) - set(sol_ids)
    if unknown:
        raise ParticipantVisibleError(f"submission has unknown well ids, e.g. {sorted(unknown)[0]}")
    sub_map = dict(zip(sub_ids, submission["curves"]))
    tasks = [
        (wid, g_cell, z_cell, sub_map.get(wid, "[]"), details, chunk, weighted, use_native)
        for wid, g_cell, z_cell in zip(sol_ids, solution["curves"], solution["zone"])
    ]
    if n_jobs == 0:
        n_jobs = os.cpu_count() or 1
    if n_jobs > 1 and len(tasks) > 4:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            items = list(ex.map(_score_one_row, tasks, chunksize=4))
    else:
        items = [_score_one_row(t) for t in tasks]
    return dict(items)


def score(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str = "id",
    chunk: int | None = WINDOW,
    weighted: bool = False,
    n_jobs: int = 0,
    use_native: bool = True,
) -> float:
    pw = score_per_well(
        solution, submission, row_id_column_name,
        details=False, chunk=chunk, weighted=weighted, n_jobs=n_jobs, use_native=use_native,
    )
    vals = [v for v in pw.values() if v is not None]
    return float(np.mean(vals)) if vals else 0.0


def score_summary(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str = "id",
    chunk: int | None = WINDOW,
    n_jobs: int = 1,
    use_native: bool = True,
) -> dict:
    """Detailed summary across scored wells: curve_pq, mean_pairs, mean_missed, mean_spurious."""
    pw = score_per_well(
        solution, submission, row_id_column_name,
        details=True, chunk=chunk, weighted=False, n_jobs=n_jobs, use_native=use_native,
    )
    rows = [v for v in pw.values() if v is not None]
    if not rows:
        return {"curve_pq": 0.0, "scored_wells": 0, "pairs_per_win": 0.0, "missed_per_win": 0.0, "spurious_per_win": 0.0}
    arr = np.array(rows, dtype=float)
    return {
        "curve_pq": float(arr[:, 0].mean()),
        "scored_wells": len(rows),
        "pairs_per_win": float(arr[:, 1].mean()),
        "missed_per_win": float(arr[:, 2].mean()),
        "spurious_per_win": float(arr[:, 3].mean()),
    }

# --- Embedded Fast Vectorized `Reeb v9 / C4b` (`src/reeb_v9_fast.py`) ---

"""Production-fast vectorized `Reeb v9` (`C4b_full_mod`) extractor with `v2` multi-channel hooks.

Implements the Phase 3c winner (`C4b_full_mod`: `1D` bimodal valley splitter + Valley-Crossing DAG Guard
+ prefix-sum `O(1)` subpixel probability centroids + `C1b` `prob`-chord + `S2` host-stem bridge
+ `S3` window-bounded graft with intrinsic `orig_mean_conf` guard + `S5` integer slot recycling),
plus optional `v2 convnext_tiny` multi-task fusion hooks (`valley_sep`, `in_zone_prob`, `mult2_prob`).
"""




WINDOW = 1600
MAX_CURVES = 300
MAX_POINTS = 4_800_000
MAX_CURVE_LENGTH = 1_500_000.0
INF = 1e6

SEL_HI = 0.65
SEL_LO = 0.42
REF_CONF = 0.74


def carve_valley_prob_u8(
    prob_u8: np.ndarray,
    valley_u8: np.ndarray | None,
    alpha: float = 0.65,
) -> np.ndarray:
    """Attenuate center probability along `v2` `valley_sep` saddles before hysteresis & valley splitting."""
    if valley_u8 is None or alpha <= 0.0:
        return prob_u8
    eff = prob_u8.astype(np.float32) * (1.0 - float(alpha) * (valley_u8.astype(np.float32) / 255.0))
    return np.clip(np.rint(eff), 0.0, 255.0).astype(np.uint8)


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


# --- Fast Prefix-Sum Centroids, Sparse Bimodal Splitter & Guarded Overlap DAG ---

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
    """Sparse-loop 1D bimodal valley splitter (only visits `7 <= w <= 26` runs) + vectorized rebuild."""
    n_runs = len(run_y)
    widths = run_x1 - run_x0 + 1
    cand_idx = np.flatnonzero((widths >= 7) & (widths <= 26))
    if len(cand_idx) == 0:
        return run_y, run_x0, run_x1, row_ptr, None, None

    splits: list[tuple[int, int, int, int]] = []  # (orig_idx, x0, x1, x_v)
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
                if m_r - m_l < 3:
                    continue
                if min(ps[m_l], ps[m_r]) < min_peak_p:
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
        nx0[p0] = x0
        nx1[p0] = x_v - 1
        nside[p0] = -1
        nvx[p0] = float(x_v)

        nx0[p0 + 1] = x_v + 1
        nx1[p0 + 1] = x1
        nside[p0 + 1] = 1
        nvx[p0 + 1] = float(x_v)

    counts = np.bincount(ny - y_min, minlength=H_sub)
    new_row_ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    return ny, nx0, nx1, new_row_ptr, nside, nvx


def _compute_all_run_centroids(
    run_y: np.ndarray,
    run_x0: np.ndarray,
    run_x1: np.ndarray,
    prob_u8: np.ndarray | None,
    use_prob_centroid: bool = True,
    chunk_rows: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized O(1) prefix-sum weighted centroids for ALL runs in chunked pure NumPy."""
    n_runs = len(run_y)
    if n_runs == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32)
    if (not use_prob_centroid) or prob_u8 is None:
        rxm = 0.5 * (run_x0.astype(np.float64) + run_x1.astype(np.float64))
        sample_x = (run_x0 + run_x1) >> 1
        return rxm, sample_x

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
    """Fast vectorized Reeb chain extractor with sparse bimodal run splitting & DAG guard."""
    run_y, run_x0, run_x1, row_ptr, y_min, H_sub = _extract_runs(fg)
    if len(run_y) < 10:
        return {"empty": True}

    split_side, valley_x = None, None
    p_split_src = split_prob_u8 if split_prob_u8 is not None else prob_u8
    if split_valleys and p_split_src is not None:
        run_y, run_x0, run_x1, row_ptr, split_side, valley_x = split_bimodal_runs_fast(
            run_y,
            run_x0,
            run_x1,
            row_ptr,
            y_min,
            H_sub,
            p_split_src,
            min_prom=min_prom,
            min_peak_p=min_peak_p,
            max_valley_p=max_valley_p,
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
            if y_val < z_ymin[z]:
                z_ymin[z] = y_val
            if y_val > z_ymax[z]:
                z_ymax[z] = y_val
        mult = [1] * len(chains_runs)
        f_in, f_out = [len(z_in[z]) for z in range(n_zones)], [len(z_out[z]) for z in range(n_zones)]
        for z_src in sorted(range(n_zones), key=lambda z: int(z_ymin[z])):
            while f_in[z_src] > f_out[z_src]:
                q, best_path, visited_z = deque([(z_src, 0, [])]), None, {z_src}
                while q:
                    z_cur, hops, path = q.popleft()
                    if hops >= 8:
                        continue
                    for cid in z_out[z_cur]:
                        if mult[cid] >= 4 or len(chains_runs[cid]) > 1200:
                            continue
                        z_nxt = c_out_z[cid]
                        if z_nxt < 0 or z_nxt in visited_z or int(z_ymax[z_nxt]) - int(z_ymin[z_src]) > 1500:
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
                if (
                    sum(1 for z in involved_zs for c in z_in[z] if c not in path_cids) > 28
                    or sum(1 for z in involved_zs for c in z_out[z] if c not in path_cids) > 28
                ):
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

    has_img = image is not None
    vert_w_max = 8.0 if (use_prob_centroid and prob_u8 is not None) else 6.0
    arcs, zone_in, zone_out = [], {}, {}
    for cid, runs in enumerate(chains_runs):
        in_z, out_z = c_in_z[cid], c_out_z[cid]
        pts, vx_t, vx_b, col_t, col_b, col_a, conf_sum, iz_sum, m2_sum = _runs_to_polyline_and_meta_fast(
            runs,
            run_y,
            run_x0,
            run_x1,
            run_xc,
            run_conf,
            run_iz,
            run_m2,
            has_top_zone=(in_z >= 0),
            has_bot_zone=(out_z >= 0),
            vel_win=8,
            image=image,
            vert_w_max=vert_w_max,
        )
        a_id = len(arcs)
        n_r = len(runs)
        arcs.append({
            "pts": pts,
            "arc": _arc_length(pts),
            "vx_top": vx_t,
            "vx_bot": vx_b,
            "ang_top": float(np.arctan(vx_t)),
            "ang_bot": float(np.arctan(vx_b)),
            "col_top": col_t,
            "col_bot": col_b,
            "col_all": col_a,
            "conf_sum": conf_sum,
            "iz_sum": iz_sum,
            "m2_sum": m2_sum,
            "mean_mult2": m2_sum / max(1, n_r),
            "n_px": n_r,
            "in_z": in_z,
            "out_z": out_z,
        })
        if out_z >= 0:
            zone_in.setdefault(out_z, []).append(a_id)
        if in_z >= 0:
            zone_out.setdefault(in_z, []).append(a_id)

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
                if a == b:
                    continue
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
                        if dx_c > 90.0:
                            continue
                        cd_c = float(np.linalg.norm(arcs[u0][col_key] - arcs[u1][col_key])) if has_img else 0.0
                        if has_img and cd_c > 95.0:
                            continue
                        cands.append((dx_c + 0.5 * cd_c, u0, u1))
                cands.sort()
                used_res = set()
                for _, u0, u1 in cands:
                    if u0 not in used_res and u1 not in used_res:
                        used_res.add(u0)
                        used_res.add(u1)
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
                    visited_s.add(cur)
                    seq.append(cur)
                    cur = next_arc.get(cur)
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
            "pts": cat_pts,
            "arc": _arc_length(cat_pts),
            "col": np.mean(col_blocks, axis=0),
            "conf_sum": sum(arcs[a_id]["conf_sum"] for a_id in seq),
            "iz_sum": sum(arcs[a_id]["iz_sum"] for a_id in seq),
            "m2_sum": sum(arcs[a_id]["m2_sum"] for a_id in seq),
            "n_px": sum(arcs[a_id]["n_px"] for a_id in seq),
            "head_arc": seq[0],
            "tail_arc": seq[-1],
            "arc_ids": list(seq),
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
        if a0_h:
            pts0, new_head, a0_ids = c0["pts"][::-1], c0["tail_arc"], list(reversed(c0["arc_ids"]))
        else:
            pts0, new_head, a0_ids = c0["pts"], c0["head_arc"], list(c0["arc_ids"])
        if a1_t:
            pts1, new_tail, a1_ids = c1["pts"][::-1], c1["head_arc"], list(reversed(c1["arc_ids"]))
        else:
            pts1, new_tail, a1_ids = c1["pts"], c1["tail_arc"], list(c1["arc_ids"])

        row_dict = zone_row_runs[zid] if 0 <= zid < len(zone_row_runs) else {}
        cap_pts = []
        if row_dict:
            y_cap = min(row_dict.keys()) if is_top_cap == 1 else max(row_dict.keys())
            x_mid = 0.5 * (float(pts0[-1, 0]) + float(pts1[0, 0]))
            r_cap = min(row_dict[y_cap], key=lambda r: abs(0.5 * (run_x0[r] + run_x1[r]) - x_mid))
            cap_pts.append([min(max(x_mid, float(run_x0[r_cap])), float(run_x1[r_cap])), float(y_cap)])
        comb = np.concatenate([pts0] + ([np.asarray(cap_pts, dtype=np.float64)] if cap_pts else []) + [pts1], axis=0)
        c0["pts"] = comb
        c0["arc"] = _arc_length(comb)
        c0["col"] = 0.5 * (c0["col"] + c1["col"])
        c0["conf_sum"] += c1["conf_sum"]
        c0["iz_sum"] += c1["iz_sum"]
        c0["m2_sum"] += c1["m2_sum"]
        c0["n_px"] += c1["n_px"]
        c0["head_arc"] = new_head
        c0["tail_arc"] = new_tail
        c0["arc_ids"] = a0_ids + a1_ids
        arc_to_sc[new_head] = s0
        arc_to_sc[new_tail] = s0
        merged_alive[s1] = False
        cap_used_arcs.add(a0)
        cap_used_arcs.add(a1)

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
            parent[x] = parent[parent[x]]
            x = parent[x]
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
            if len(js) == 0:
                continue
            gap = np.maximum(ty[js] - by[i], 0.0)
            dx = np.abs(tx[js] - bx[i])
            cd = np.linalg.norm(cols[js] - cols[i], axis=1)
            ok = (dx <= 20.0 + 0.08 * gap) & ((not has_img) or (cd <= 110.0))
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
                    visited_t.add(cur)
                    seq.append(cur)
                    cur = next_sc.get(cur)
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
            "arc": total_arc,
            "conf_sum": conf_sum,
            "iz_sum": iz_sum,
            "m2_sum": m2_sum,
            "n_px": n_px,
            "orig_mean_conf": conf_sum / max(1, n_px),
            "mean_in_zone": (iz_sum / max(1, n_px)) if has_inzone else 0.0,
            "mean_mult2": m2_sum / max(1, n_px),
            "head_arc": active_sc[seq[0]]["head_arc"],
            "tail_arc": active_sc[seq[-1]]["tail_arc"],
            "arc_ids": [aid for k in seq for aid in active_sc[k]["arc_ids"]],
        })

    return {
        "empty": len(chains) == 0,
        "has_inzone": has_inzone,
        "arcs": arcs,
        "zone_in": zone_in,
        "zone_out": zone_out,
        "next_arc": next_arc,
        "prev_arc": prev_arc,
        "cap_used_arcs": cap_used_arcs,
        "chains": chains,
    }


def _ols_end_slope_pts(pts: np.ndarray, from_top: bool, max_pts: int = 36) -> float:
    if len(pts) < 2:
        return 0.0
    pts_c = pts[2:-2] if len(pts) >= 12 else pts
    if from_top:
        sub = pts_c[pts_c[:, 1] <= pts_c[0, 1] + 40.0]
        if len(sub) < 2:
            sub = pts_c[:min(max_pts, len(pts_c))]
        elif len(sub) > max_pts:
            sub = sub[:max_pts]
    else:
        sub = pts_c[pts_c[:, 1] >= pts_c[-1, 1] - 40.0]
        if len(sub) < 2:
            sub = pts_c[-min(max_pts, len(pts_c)):]
        elif len(sub) > max_pts:
            sub = sub[-max_pts:]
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
    if from_top is True:
        sel = pts_c[:min(25, len(pts_c))]
    elif from_top is False:
        sel = pts_c[-min(25, len(pts_c)):]
    else:
        sel = pts_c[::max(1, len(pts_c) // 32)]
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
        if ci["arc"] < 80.0:
            continue
        for j in range(n_ch):
            if i == j:
                continue
            cj = meta[j]
            if cj["arc"] < 80.0:
                continue
            dy = cj["ty"] - ci["by"]
            dx_signed = cj["tx"] - ci["bx"]
            abs_dx = abs(dx_signed)
            cd = float(np.linalg.norm(ci["cb"] - cj["ct"])) if has_img else 0.0
            best_ij = INF

            if (
                -3.0 <= dy <= 26.0
                and 180.0 <= abs_dx <= 2200.0
                and abs(ci["vxb"]) >= 0.16
                and abs(cj["vxt"]) >= 0.16
                and ci["vxb"] * cj["vxt"] > 0.0
                and dx_signed * ci["vxb"] < 0.0
                and ((not has_img) or cd <= 48.0)
            ):
                cost_a = abs(dy) + 8.0 * abs(math.atan(ci["vxb"]) - math.atan(cj["vxt"])) + (0.15 * cd if has_img else 0.0)
                if cost_a < MAX_W_COST:
                    best_ij = cost_a

            if (
                has_p3
                and -2.0 <= dy <= 20.0
                and 80.0 <= abs_dx <= 2200.0
                and abs_dx >= 4.0 * max(1.0, abs(dy))
                and ((not has_img) or cd <= 42.0)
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
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    nxt, prv = {}, {}
    for _, u, v in edges:
        ru, rv = find_r(u), find_r(v)
        if ru != rv and u not in nxt and v not in prv:
            parent[rv] = ru
            nxt[u] = v
            prv[v] = u

    out_chains = []
    vis = set()
    for pass_u in (True, False):
        for i in range(n_ch):
            if i not in vis and ((i not in prv) if pass_u else True):
                seq, cur = [], i
                while cur is not None and cur not in vis:
                    vis.add(cur)
                    seq.append(cur)
                    cur = nxt.get(cur)
                if len(seq) == 1:
                    c = chains_in[seq[0]]
                    out_chains.append({
                        "parts": [p.copy() for p in c["parts"]],
                        "part_arcs": list(c["part_arcs"]),
                        "arc": c["arc"],
                        "conf_sum": c["conf_sum"],
                        "iz_sum": c["iz_sum"],
                        "m2_sum": c["m2_sum"],
                        "n_px": c["n_px"],
                        "orig_mean_conf": c["orig_mean_conf"],
                        "mean_in_zone": c["mean_in_zone"],
                        "mean_mult2": c["mean_mult2"],
                        "head_arc": c["head_arc"],
                        "tail_arc": c["tail_arc"],
                        "arc_ids": list(c["arc_ids"]),
                    })
                else:
                    merged_parts: list[np.ndarray] = []
                    merged_pas: list[tuple[int, int]] = []
                    merged_aids: list[int] = []
                    tot_arc, tot_conf, tot_iz, tot_m2, tot_npx = 0.0, 0.0, 0.0, 0.0, 0
                    for idx_s, c_idx in enumerate(seq):
                        ch_s = chains_in[c_idx]
                        merged_aids.extend(ch_s["arc_ids"])
                        tot_arc += ch_s["arc"]
                        tot_conf += ch_s["conf_sum"]
                        tot_iz += ch_s["iz_sum"]
                        tot_m2 += ch_s["m2_sum"]
                        tot_npx += ch_s["n_px"]
                        if idx_s == 0:
                            merged_parts.extend([p.copy() for p in ch_s["parts"]])
                            merged_pas.extend(list(ch_s["part_arcs"]))
                        else:
                            p_end = merged_parts[-1][-1]
                            p_beg = ch_s["parts"][0][0]
                            tot_arc += float(np.hypot(p_beg[0] - p_end[0], p_beg[1] - p_end[1]))
                            merged_parts[-1] = np.vstack([merged_parts[-1], ch_s["parts"][0]])
                            merged_pas[-1] = (merged_pas[-1][0], ch_s["part_arcs"][0][1])
                            merged_parts.extend([p.copy() for p in ch_s["parts"][1:]])
                            merged_pas.extend(list(ch_s["part_arcs"][1:]))
                    out_chains.append({
                        "parts": merged_parts,
                        "part_arcs": merged_pas,
                        "arc": tot_arc,
                        "conf_sum": tot_conf,
                        "iz_sum": tot_iz,
                        "m2_sum": tot_m2,
                        "n_px": tot_npx,
                        "orig_mean_conf": tot_conf / max(1, tot_npx),
                        "mean_in_zone": (tot_iz / max(1, tot_npx)) if has_inzone else 0.0,
                        "mean_mult2": tot_m2 / max(1, tot_npx),
                        "head_arc": chains_in[seq[0]]["head_arc"],
                        "tail_arc": chains_in[seq[-1]]["tail_arc"],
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
    arcs = state["arcs"]
    zone_in = state["zone_in"]
    zone_out = state["zone_out"]
    next_arc = state["next_arc"]
    prev_arc = state["prev_arc"]
    cap_used = state["cap_used_arcs"]
    has_img = image is not None
    arc_to_chain = _build_arc_to_chain(chains)

    orphan_tails: dict[int, tuple[int, float, float, float, int]] = {}
    orphan_heads: dict[int, tuple[int, float, float, float, int]] = {}

    for c_idx, ch in enumerate(chains):
        if ch["arc"] < 80.0:
            continue
        y_bot = float(ch["parts"][-1][-1, 1])
        x_bot = float(ch["parts"][-1][-1, 0])
        th = _best_tail_host(ch["tail_arc"], y_bot, c_idx, arcs, zone_out, next_arc, cap_used, arc_to_chain, chains, has_img)
        if th is not None:
            orphan_tails[c_idx] = (th[0], th[1], y_bot, x_bot, th[2])

        y_top = float(ch["parts"][0][0, 1])
        x_top = float(ch["parts"][0][0, 0])
        hh = _best_head_host(ch["head_arc"], y_top, c_idx, arcs, zone_in, prev_arc, cap_used, arc_to_chain, chains, has_img)
        if hh is not None:
            orphan_heads[c_idx] = (hh[0], hh[1], y_top, x_top, hh[2])

    return orphan_tails, orphan_heads


def _apply_s2_host_bridge(state: dict, chains_in: list[dict], image: np.ndarray | None) -> list[dict]:
    has_img = image is not None
    has_inzone = bool(state.get("has_inzone", False))
    arcs = state["arcs"]
    zone_in = state["zone_in"]
    zone_out = state["zone_out"]
    next_arc = state["next_arc"]
    prev_arc = state["prev_arc"]
    cap_used = state["cap_used_arcs"]
    arc_to_chain = _build_arc_to_chain(chains_in)

    chains_work = copy.deepcopy(chains_in)
    for c_idx, ch in enumerate(chains_work):
        if len(ch["parts"]) < 2 or ch["arc"] < 80.0:
            continue
        new_parts: list[np.ndarray] = [ch["parts"][0]]
        new_pas: list[tuple[int, int]] = [ch["part_arcs"][0]]
        for p_k in range(len(ch["parts"]) - 1):
            p_left = new_parts[-1]
            p_right = ch["parts"][p_k + 1]
            pa_left = new_pas[-1]
            pa_right = ch["part_arcs"][p_k + 1]
            y_bi = float(p_left[-1, 1])
            y_tj = float(p_right[0, 1])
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
        ch["parts"] = new_parts
        ch["part_arcs"] = new_pas

    orphan_tails, orphan_heads = _find_orphan_host_attachments(state, chains_work, image)
    tail_ids = sorted(orphan_tails.keys())
    head_ids = sorted(orphan_heads.keys())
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
            if i == j:
                continue
            h_j, c_j, y_tj, _, _ = orphan_heads[j]
            if h_i != h_j:
                continue
            span_y = y_tj - y_bi
            if span_y < 10.0 or span_y > 4800.0:
                continue
            cd = float(np.linalg.norm(tail_cols[i] - head_cols[j])) if has_img else 0.0
            if has_img and cd > 55.0:
                continue
            bp = _slice_parts_y(chains_work[h_i]["parts"], y_bi, y_tj)
            bp_arc = sum(_arc_length(p) for p in bp)
            if bp_arc < 0.75 * span_y or not bp:
                continue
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
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    nxt, prv = {}, {}
    for _, u, v in edges:
        ru, rv = find_r(u), find_r(v)
        if ru != rv and u not in nxt and v not in prv:
            parent[rv] = ru
            nxt[u] = v
            prv[v] = u

    if not nxt:
        return chains_work

    out_chains = []
    vis = set()
    for pass_u in (True, False):
        for i in range(n_ch):
            if i not in vis and ((i not in prv) if pass_u else True):
                seq, cur = [], i
                while cur is not None and cur not in vis:
                    vis.add(cur)
                    seq.append(cur)
                    cur = nxt.get(cur)
                if len(seq) == 1:
                    c = chains_work[seq[0]]
                    out_chains.append({
                        "parts": [p.copy() for p in c["parts"]],
                        "part_arcs": list(c["part_arcs"]),
                        "arc": c["arc"],
                        "conf_sum": c["conf_sum"],
                        "iz_sum": c["iz_sum"],
                        "m2_sum": c["m2_sum"],
                        "n_px": c["n_px"],
                        "orig_mean_conf": c["orig_mean_conf"],
                        "mean_in_zone": c["mean_in_zone"],
                        "mean_mult2": c["mean_mult2"],
                        "head_arc": c["head_arc"],
                        "tail_arc": c["tail_arc"],
                        "arc_ids": list(c["arc_ids"]),
                    })
                else:
                    merged_parts = [p.copy() for p in chains_work[seq[0]]["parts"]]
                    merged_pas = list(chains_work[seq[0]]["part_arcs"])
                    merged_aids = list(chains_work[seq[0]]["arc_ids"])
                    tot_arc = chains_work[seq[0]]["arc"]
                    tot_conf = chains_work[seq[0]]["conf_sum"]
                    tot_iz = chains_work[seq[0]]["iz_sum"]
                    tot_m2 = chains_work[seq[0]]["m2_sum"]
                    tot_npx = chains_work[seq[0]]["n_px"]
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
                        tot_conf += chains_work[v_id]["conf_sum"]
                        tot_iz += chains_work[v_id]["iz_sum"]
                        tot_m2 += chains_work[v_id]["m2_sum"]
                        tot_npx += chains_work[v_id]["n_px"]
                    out_chains.append({
                        "parts": merged_parts,
                        "part_arcs": merged_pas,
                        "arc": tot_arc,
                        "conf_sum": tot_conf,
                        "iz_sum": tot_iz,
                        "m2_sum": tot_m2,
                        "n_px": tot_npx,
                        "orig_mean_conf": tot_conf / max(1, tot_npx),
                        "mean_in_zone": (tot_iz / max(1, tot_npx)) if has_inzone else 0.0,
                        "mean_mult2": tot_m2 / max(1, tot_npx),
                        "head_arc": chains_work[seq[0]]["head_arc"],
                        "tail_arc": chains_work[seq[-1]]["tail_arc"],
                        "arc_ids": merged_aids,
                    })
    return out_chains


def _apply_s3_win_graft(state: dict, chains_in: list[dict], image: np.ndarray | None) -> list[dict]:
    host_ref = copy.deepcopy(chains_in)
    orphan_tails, orphan_heads = _find_orphan_host_attachments(state, host_ref, image)
    out = copy.deepcopy(chains_in)

    best_by_h_oz: dict[tuple[int, int], tuple[float, int, float]] = {}
    for c_i, (h, cost_i, y_z, _, oz) in orphan_tails.items():
        if cost_i >= 2.6:
            continue
        k_hz = (h, oz)
        if k_hz not in best_by_h_oz or cost_i < best_by_h_oz[k_hz][0]:
            best_by_h_oz[k_hz] = (cost_i, c_i, y_z)

    for (h, _), (_, c_i, y_z) in best_by_h_oz.items():
        k_w = int(math.floor(y_z / float(WINDOW)))
        yw_lo = k_w * float(WINDOW) + 1.0
        yw_hi = (k_w + 1) * float(WINDOW) - 1.0
        if _arc_in_y_band(host_ref[c_i]["parts"], yw_lo, yw_hi) < 80.0 or (yw_hi - y_z) < 45.0:
            continue
        graft = _slice_parts_y(host_ref[h]["parts"], y_z + 1.0, yw_hi)
        g_arc = sum(_arc_length(p) for p in graft)
        if g_arc >= 40.0:
            out[c_i]["parts"] = _join_parts_list(out[c_i]["parts"], graft, dy_join=25.0, dx_join=60.0)
            out[c_i]["arc"] += g_arc

    best_by_h_iz: dict[tuple[int, int], tuple[float, int, float]] = {}
    for c_j, (h, cost_j, y_z, _, iz) in orphan_heads.items():
        if cost_j >= 2.6:
            continue
        k_hz = (h, iz)
        if k_hz not in best_by_h_iz or cost_j < best_by_h_iz[k_hz][0]:
            best_by_h_iz[k_hz] = (cost_j, c_j, y_z)

    for (h, _), (_, c_j, y_z) in best_by_h_iz.items():
        k_w = int(math.floor(y_z / float(WINDOW)))
        yw_lo = k_w * float(WINDOW) + 1.0
        yw_hi = (k_w + 1) * float(WINDOW) - 1.0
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
    """Run vectorized `C4b` (`v2` valley carve + sparse bimodal split + DAG guard + C1b + S2 + S3)."""
    t0 = time.perf_counter()
    prob_eff = carve_valley_prob_u8(prob_u8, valley_u8, alpha=valley_alpha)
    fg = hysteresis_mask(prob_eff, hi_thr=hi_thr, lo_thr=lo_thr)
    st = extract_fast_chain_state(
        fg,
        image=image,
        prob_u8=prob_u8,
        split_prob_u8=prob_eff,
        in_zone_u8=in_zone_u8,
        mult2_u8=mult2_u8,
        split_valleys=True,
        min_prom=min_prom,
        min_peak_p=min_peak_p,
        max_valley_p=max_valley_p,
        use_prob_centroid=True,
        min_chain_arc=80.0,
    )
    if st.get("empty", True):
        return [], {"elapsed_ms": (time.perf_counter() - t0) * 1000.0, "chains": []}

    prob_max3 = cv2.dilate(prob_eff, np.ones((3, 3), dtype=np.uint8))
    c_1b = _apply_wrap_or_prob_chord(st["chains"], image=image, prob_max3_u8=prob_max3, has_inzone=st["has_inzone"])
    c_s2 = _apply_s2_host_bridge(st, c_1b, image=image)
    c_s3 = _apply_s3_win_graft(st, c_s2, image=image)
    scored = chains_to_scored_tracks(c_s3, min_in_zone=min_in_zone, has_inzone=st["has_inzone"])
    return scored, {"elapsed_ms": (time.perf_counter() - t0) * 1000.0, "chains": c_s3}


def extract_c4b_curves(
    prob_u8: np.ndarray,
    image: np.ndarray | None = None,
    valley_u8: np.ndarray | None = None,
    in_zone_u8: np.ndarray | None = None,
    mult2_u8: np.ndarray | None = None,
    min_conf: float = REF_CONF,
    hi_thr: float = SEL_HI,
    lo_thr: float = SEL_LO,
    valley_alpha: float = 0.65,
    min_prom: float = 0.08,
    min_peak_p: float = 0.48,
    min_in_zone: float = 0.0,
    enable_slot_pack: bool = True,
) -> tuple[list, dict]:
    """Filter `extract_c4b_scored` at `min_conf` and optionally apply `S5` integer slot recycling."""
    scored, meta = extract_c4b_scored(
        prob_u8,
        image=image,
        valley_u8=valley_u8,
        in_zone_u8=in_zone_u8,
        mult2_u8=mult2_u8,
        hi_thr=hi_thr,
        lo_thr=lo_thr,
        valley_alpha=valley_alpha,
        min_prom=min_prom,
        min_peak_p=min_peak_p,
        min_in_zone=min_in_zone,
    )
    curves = format_curves_at_conf(scored, min_conf=min_conf, linear_rank=True)
    if enable_slot_pack and curves:
        curves, _ = slice_and_pack_window_slots(curves, eps_y=0.6, round_decimals=0)
    return curves, meta

# --- Embedded Phase 4 Linker + MCF + 2-Round Ranker (`src/phase4_linker_ranker.py`) ---

"""Phase 4: Non-Destructive Reeb Graph -> 5-Fold OOF GBDT Linker -> `SimpleMinCostFlow` (`k=2`) -> 2-Round Window Ranker."""





EDGE_FEATURE_NAMES: tuple[str, ...] = (
    "edge_type_zone",
    "edge_type_gap",
    "edge_type_wrap",
    "dy",
    "dx_signed",
    "abs_dx",
    "chord_dist",
    "arc_i",
    "arc_j",
    "arc_min",
    "stem_mult_i",
    "stem_mult_j",
    "mean_conf_i",
    "mean_conf_j",
    "err_clamp_6",
    "err_full_6",
    "err_full_20",
    "err_full_40",
    "d_ang_6",
    "d_ang_20",
    "d_ang_40",
    "rgb_dist",
    "lab_de",
    "d_width",
    "wrap_slope_prod",
    "wrap_sign_inv",
    "bridge_prob_mean",
    "bridge_prob_min",
    "bridge_valley_max",
    "bridge_dark_ink_frac",
    "u_chord_cos",
    "rank_out_i",
    "margin_out_i",
    "rank_in_j",
    "margin_in_j",
    "v7_cost",
    "mean_ens_i",
    "mean_ens_j",
    "abs_d_conf",
)

R1_FEATURE_NAMES: tuple[str, ...] = (
    "win_arc",
    "curve_total_arc",
    "arc_ratio_win",
    "mean_conf",
    "mean_in_zone",
    "has_in_zone",
    "mean_mult2",
    "stem_mult_max",
    "stem_mult_mean",
    "cloned_arc_frac",
    "n_parts_in_win",
    "y_span",
    "x_span",
    "tortuosity",
    "frac_wrapped",
    "x_center_norm",
    "edge_prob_mean",
    "edge_prob_min",
    "body_dark_frac",
    "source_is_s5",
    "win_mean_conf",
    "win_mean_ens",
    "win_p90_ens",
    "win_mean_iz",
    "win_mean_m2",
    "source_is_ens",
)

R2_FEATURE_NAMES: tuple[str, ...] = R1_FEATURE_NAMES + (
    "r1_score",
    "rank_in_win",
    "n_cands_in_win",
    "r1_gap_to_top",
    "r1_gap_to_prev",
    "frac_within_2px_prev",
    "frac_within_4px_prev",
    "frac_cov_ge2_prev",
    "novel_arc_4px",
    "overlap_m2_mean",
    "cap_avail_frac",
    "cap_novel_arc",
    "is_mcf_k2_sibling",
    "in_zone_diff_from_top",
)


def _try_make_lgbm_classifier(seed: int, n_samples: int = 1000):
    min_child = min(20, max(2, int(n_samples) // 12))
    n_jobs = min(4, max(1, os.cpu_count() or 1))
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=260,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=min_child,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
    except Exception:
        return HistGradientBoostingClassifier(
            max_iter=240,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=min_child,
            random_state=seed,
        )


def _try_make_lgbm_regressor(seed: int, n_samples: int = 1000):
    min_child = min(20, max(2, int(n_samples) // 12))
    n_jobs = min(4, max(1, os.cpu_count() or 1))
    try:
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=260,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=min_child,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
    except Exception:
        return HistGradientBoostingRegressor(
            max_iter=240,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=min_child,
            random_state=seed,
        )


def _ols_end_slope(pts: np.ndarray, from_top: bool, win_y: float, max_pts: int = 64) -> float:
    if len(pts) < 2:
        return 0.0
    pts_c = pts[2:-2] if len(pts) >= 12 else pts
    if from_top:
        sub = pts_c[pts_c[:, 1] <= pts_c[0, 1] + win_y]
        if len(sub) < 2:
            sub = pts_c[:min(max_pts, len(pts_c))]
        elif len(sub) > max_pts:
            sub = sub[:max_pts]
    else:
        sub = pts_c[pts_c[:, 1] >= pts_c[-1, 1] - win_y]
        if len(sub) < 2:
            sub = pts_c[-min(max_pts, len(pts_c)):]
        elif len(sub) > max_pts:
            sub = sub[-max_pts:]
    yr, xr = sub[:, 1].astype(np.float64), sub[:, 0].astype(np.float64)
    if float(yr.max() - yr.min()) < 1.5 or len(sub) < 3:
        return float(np.clip((xr[-1] - xr[0]) / max(0.5, float(yr[-1] - yr[0])), -40.0, 40.0))
    ym, xm = float(yr.mean()), float(xr.mean())
    vy = yr - ym
    return float(np.clip(np.dot(vy, xr - xm) / max(1e-6, float(np.dot(vy, vy))), -40.0, 40.0))


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    arr = np.clip(np.rint(rgb), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2Lab).reshape(3).astype(np.float64)


def _sample_v2_chord(pts: np.ndarray, u_dn: np.ndarray | None, from_bot: bool) -> np.ndarray:
    if u_dn is None or len(pts) == 0:
        return np.zeros(2, dtype=np.float64)
    H, W = u_dn.shape[:2]
    sel = pts[-min(5, len(pts)):] if from_bot else pts[:min(5, len(pts))]
    ys = np.clip(np.rint(sel[:, 1]).astype(np.int32), 0, H - 1)
    xs = np.clip(np.rint(sel[:, 0]).astype(np.int32), 0, W - 1)
    v = np.mean(u_dn[ys, xs].astype(np.float64), axis=0)
    norm = float(np.hypot(v[0], v[1]))
    return (v / norm) if norm > 1e-6 else np.zeros(2, dtype=np.float64)


def _sample_neural_vals_u8(
    pts: np.ndarray,
    prob_u8: np.ndarray | None,
    ens_prob_u8: np.ndarray | None,
    in_zone_u8: np.ndarray | None,
    mult2_u8: np.ndarray | None,
    hw: tuple[int, int],
) -> np.ndarray:
    """Sample `(N, 4)` uint8 `[c10, ens, iz, m2]` neural values along polyline points."""
    n = len(pts)
    if n == 0:
        return np.zeros((0, 4), dtype=np.uint8)
    H, W = int(hw[0]), int(hw[1])
    ys = np.clip(np.rint(pts[:, 1]).astype(np.int32), 0, max(0, H - 1))
    xs = np.clip(np.rint(pts[:, 0]).astype(np.int32), 0, max(0, W - 1))
    out = np.empty((n, 4), dtype=np.uint8)
    c0 = prob_u8[ys, xs] if prob_u8 is not None else np.full(n, 255, dtype=np.uint8)
    out[:, 0] = c0
    out[:, 1] = ens_prob_u8[ys, xs] if ens_prob_u8 is not None else c0
    out[:, 2] = in_zone_u8[ys, xs] if in_zone_u8 is not None else 255
    out[:, 3] = mult2_u8[ys, xs] if mult2_u8 is not None else 0
    return out


def extract_atomic_reeb_graph(
    fg: np.ndarray,
    image: np.ndarray | None = None,
    prob_u8: np.ndarray | None = None,
    split_prob_u8: np.ndarray | None = None,
    valley_u8: np.ndarray | None = None,
    in_zone_u8: np.ndarray | None = None,
    mult2_u8: np.ndarray | None = None,
    u_left_dn: np.ndarray | None = None,
    u_right_dn: np.ndarray | None = None,
    ens_prob_u8: np.ndarray | None = None,
    min_prom: float = 0.08,
    min_peak_p: float = 0.48,
    max_valley_p: float = 0.86,
    min_arc_len: float = 12.0,
) -> dict[str, Any]:
    """Extract non-destructive atomic Reeb arcs with shared-stem multiplicity & rich geometry."""
    run_y, run_x0, run_x1, row_ptr, y_min, H_sub = _extract_runs(fg)
    if len(run_y) < 4:
        return {"empty": True, "arcs": [], "image_hw": fg.shape[:2]}

    split_side, valley_x = None, None
    p_split_src = split_prob_u8 if split_prob_u8 is not None else prob_u8
    if p_split_src is not None:
        run_y, run_x0, run_x1, row_ptr, split_side, valley_x = split_bimodal_runs_fast(
            run_y,
            run_x0,
            run_x1,
            row_ptr,
            y_min,
            H_sub,
            p_split_src,
            min_prom=min_prom,
            min_peak_p=min_peak_p,
            max_valley_p=max_valley_p,
        )

    n_runs = len(run_y)
    if n_runs < 4:
        return {"empty": True, "arcs": [], "image_hw": fg.shape[:2]}

    run_xc, sample_x = _compute_all_run_centroids(run_y, run_x0, run_x1, prob_u8, use_prob_centroid=True)
    run_conf = prob_u8[run_y, sample_x].astype(np.float64) / 255.0 if prob_u8 is not None else np.ones(n_runs, dtype=np.float64)
    run_ens = ens_prob_u8[run_y, sample_x].astype(np.float64) / 255.0 if ens_prob_u8 is not None else run_conf
    run_iz = in_zone_u8[run_y, sample_x].astype(np.float64) / 255.0 if in_zone_u8 is not None else None
    run_m2 = mult2_u8[run_y, sample_x].astype(np.float64) / 255.0 if mult2_u8 is not None else None
    run_val = valley_u8[run_y, sample_x].astype(np.float64) / 255.0 if valley_u8 is not None else None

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

    # IMPORTANT: Compute topological multiplicity WITHOUT dissolving shared stems into `is_junc`.
    topo_mult = [1] * len(chains_runs)
    if n_zones > 1:
        z_ymin = np.full(n_zones, 1 << 30, dtype=np.int32)
        z_ymax = np.full(n_zones, -1, dtype=np.int32)
        for r_id in j_nodes.tolist():
            z, y_val = int(zone_of[r_id]), int(run_y[r_id])
            if y_val < z_ymin[z]:
                z_ymin[z] = y_val
            if y_val > z_ymax[z]:
                z_ymax[z] = y_val
        f_in = [len(z_in[z]) for z in range(n_zones)]
        f_out = [len(z_out[z]) for z in range(n_zones)]
        for z_src in sorted(range(n_zones), key=lambda z: int(z_ymin[z])):
            while f_in[z_src] > f_out[z_src]:
                q, best_path, visited_z = deque([(z_src, 0, [])]), None, {z_src}
                while q:
                    z_cur, hops, path = q.popleft()
                    if hops >= 8:
                        continue
                    for cid in z_out[z_cur]:
                        if topo_mult[cid] >= 4 or len(chains_runs[cid]) > 1400:
                            continue
                        z_nxt = c_out_z[cid]
                        if z_nxt < 0 or z_nxt in visited_z or int(z_ymax[z_nxt]) - int(z_ymin[z_src]) > 1800:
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
                for cid in path_cids:
                    topo_mult[cid] += 1
                f_out[z_src] += 1
                f_in[z_dst] += 1

    zone_row_runs: list[dict[int, list[int]]] = [{} for _ in range(n_zones)]
    for r_id in j_nodes.tolist():
        zone_row_runs[int(zone_of[r_id])].setdefault(int(run_y[r_id]), []).append(r_id)

    has_img = image is not None
    has_iz = in_zone_u8 is not None
    vert_w_max = 8.0 if prob_u8 is not None else 6.0
    arcs: list[dict[str, Any]] = []
    cid_to_aid: dict[int, int] = {}
    zone_in: dict[int, list[int]] = {}
    zone_out: dict[int, list[int]] = {}

    for cid, runs in enumerate(chains_runs):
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

        if len(pts) < 2:
            continue
        in_z, out_z = c_in_z[cid], c_out_z[cid]
        arc_len = _arc_length(pts)
        # Preserve ALL junction-attached bridge chains (`in_z >= 0` or `out_z >= 0`) regardless of length
        if arc_len < min_arc_len and in_z < 0 and out_z < 0:
            continue

        has_top_zone = in_z >= 0
        has_bot_zone = out_z >= 0
        if has_img:
            med_w_r = float(np.median(rw))
            skip_t = 2 if (has_top_zone and L > 6) else 0
            if has_top_zone and L > 12:
                lim_t = min(50, L - 6)
                while skip_t < lim_t and rw[skip_t] > med_w_r + 1.5:
                    skip_t += 1
            skip_b = 2 if (has_bot_zone and L > 6) else 0
            if has_bot_zone and L > 12:
                lim_b = min(50, L - skip_t - 6)
                while skip_b < lim_b and rw[L - 1 - skip_b] > med_w_r + 1.5:
                    skip_b += 1
            clean_runs = runs[skip_t:L - skip_b if skip_b > 0 else L] or runs

            def _median_rgb_runs(sel_runs: list[int]) -> np.ndarray:
                pix = [
                    image[int(run_y[r]), int(run_x0[r]) + 1:int(run_x1[r])]
                    if int(run_x1[r]) - int(run_x0[r]) >= 2
                    else image[int(run_y[r]), int(run_x0[r]):int(run_x1[r]) + 1]
                    for r in sel_runs
                ]
                return np.median(np.concatenate(pix, axis=0).astype(np.float64), axis=0)

            col_top = _median_rgb_runs(clean_runs[:20])
            col_bot = _median_rgb_runs(clean_runs[-20:])
            col_all = _median_rgb_runs(clean_runs[::max(1, len(clean_runs) // 32)])
            lab_top = _rgb_to_lab(col_top)
            lab_bot = _rgb_to_lab(col_bot)
            H_i, W_i = image.shape[:2]
            sel_s = pts[::max(1, len(pts) // 24)]
            ys_s = np.clip(np.rint(sel_s[:, 1]).astype(np.int32), 0, H_i - 1)
            xs_s = np.clip(np.rint(sel_s[:, 0]).astype(np.int32), 0, W_i - 1)
            dark_frac = float((image[ys_s, xs_s].min(axis=1) < 200).mean())
        else:
            col_top = np.zeros(3, dtype=np.float64)
            col_bot = col_top.copy()
            col_all = col_top.copy()
            lab_top = col_top.copy()
            lab_bot = col_top.copy()
            dark_frac = 1.0

        y_top_r, y_bot_r = ry[0], ry[-1]
        ins_t = 1.0 if (has_top_zone and L > 3) else 0.0
        ins_b = 1.0 if (has_bot_zone and L > 3) else 0.0
        pt_t = pts[(pts[:, 1] >= y_top_r + ins_t) & (pts[:, 1] <= y_top_r + ins_t + 8.0)]
        if len(pt_t) >= 2 and (pt_t[-1, 1] - pt_t[0, 1]) >= 1.0:
            vx_top_8 = float(np.clip((pt_t[-1, 0] - pt_t[0, 0]) / (pt_t[-1, 1] - pt_t[0, 1]), -40.0, 40.0))
        else:
            vx_top_8 = float(np.clip((pts[-1, 0] - pts[0, 0]) / max(0.5, float(pts[-1, 1] - pts[0, 1])), -40.0, 40.0))
        pt_b = pts[(pts[:, 1] <= y_bot_r - ins_b) & (pts[:, 1] >= y_bot_r - ins_b - 8.0)]
        if len(pt_b) >= 2 and (pt_b[-1, 1] - pt_b[0, 1]) >= 1.0:
            vx_bot_8 = float(np.clip((pt_b[-1, 0] - pt_b[0, 0]) / (pt_b[-1, 1] - pt_b[0, 1]), -40.0, 40.0))
        else:
            vx_bot_8 = float(np.clip((pts[-1, 0] - pts[0, 0]) / max(0.5, float(pts[-1, 1] - pts[0, 1])), -40.0, 40.0))

        conf_sum = float(run_conf[runs].sum())
        ens_mean = float(run_ens[runs].mean())
        iz_sum = float(run_iz[runs].sum()) if run_iz is not None else float(L)
        m2_sum = float(run_m2[runs].sum()) if run_m2 is not None else 0.0
        val_sum = float(run_val[runs].sum()) if run_val is not None else 0.0
        mean_m2 = m2_sum / max(1, L)
        t_mult = int(topo_mult[cid])
        s_mult = max(t_mult, 2 if mean_m2 >= 0.30 else 1)
        pts_neural_u8 = _sample_neural_vals_u8(pts, prob_u8, ens_prob_u8, in_zone_u8, mult2_u8, fg.shape[:2])

        a_id = len(arcs)
        cid_to_aid[cid] = a_id
        arcs.append({
            "arc_id": a_id,
            "pts": pts,
            "pts_neural_u8": pts_neural_u8,
            "arc": arc_len,
            "y_top": float(pts[0, 1]),
            "y_bot": float(pts[-1, 1]),
            "y_mid": 0.5 * float(pts[0, 1] + pts[-1, 1]),
            "x_top": float(pts[0, 0]),
            "x_bot": float(pts[-1, 0]),
            "x_mid": float(np.median(pts[:, 0])),
            "vx_top_6": _ols_end_slope(pts, from_top=True, win_y=6.0),
            "vx_top_8": vx_top_8,
            "vx_top_20": _ols_end_slope(pts, from_top=True, win_y=20.0),
            "vx_top_40": _ols_end_slope(pts, from_top=True, win_y=40.0),
            "vx_bot_6": _ols_end_slope(pts, from_top=False, win_y=6.0),
            "vx_bot_8": vx_bot_8,
            "vx_bot_20": _ols_end_slope(pts, from_top=False, win_y=20.0),
            "vx_bot_40": _ols_end_slope(pts, from_top=False, win_y=40.0),
            "ang_top_8": math.atan(vx_top_8),
            "ang_bot_8": math.atan(vx_bot_8),
            "col_top": col_top,
            "col_bot": col_bot,
            "col_all": col_all,
            "lab_top": lab_top,
            "lab_bot": lab_bot,
            "med_w": float(np.median(rw) + 1.0),
            "conf_sum": conf_sum,
            "iz_sum": iz_sum,
            "m2_sum": m2_sum,
            "n_px": L,
            "mean_conf": conf_sum / max(1, L),
            "mean_ens": ens_mean,
            "mean_in_zone": (iz_sum / max(1, L)) if has_iz else 1.0,
            "has_in_zone": has_iz,
            "mean_mult2": mean_m2,
            "mean_valley": val_sum / max(1, L),
            "dark_frac": dark_frac,
            "topo_mult": t_mult,
            "stem_mult": s_mult,
            "in_z": in_z,
            "out_z": out_z,
            "u_top": _sample_v2_chord(pts, u_left_dn, from_bot=False),
            "u_bot": _sample_v2_chord(pts, u_right_dn, from_bot=True),
        })
        if out_z >= 0:
            zone_in.setdefault(out_z, []).append(a_id)
        if in_z >= 0:
            zone_out.setdefault(in_z, []).append(a_id)

    if not arcs:
        return {"empty": True, "arcs": [], "image_hw": fg.shape[:2]}

    same_side_caps: list[tuple[int, int, int, int]] = []
    for zid in range(n_zones):
        in_list, out_list = zone_in.get(zid, []), zone_out.get(zid, [])
        if len(in_list) == 2 and len(out_list) == 0:
            a0, a1 = in_list[0], in_list[1]
            if abs(arcs[a0]["x_bot"] - arcs[a1]["x_bot"]) <= 80.0 and (
                not has_img or float(np.linalg.norm(arcs[a0]["col_bot"] - arcs[a1]["col_bot"])) <= 95.0
            ):
                same_side_caps.append((zid, 0, a0, a1))
        elif len(in_list) == 0 and len(out_list) == 2:
            b0, b1 = out_list[0], out_list[1]
            if abs(arcs[b0]["x_top"] - arcs[b1]["x_top"]) <= 80.0 and (
                not has_img or float(np.linalg.norm(arcs[b0]["col_top"] - arcs[b1]["col_top"])) <= 95.0
            ):
                same_side_caps.append((zid, 1, b0, b1))

    topo_order = sorted(
        range(len(arcs)),
        key=lambda i: (arcs[i]["y_top"] + arcs[i]["y_bot"], arcs[i]["y_bot"], arcs[i]["y_top"], arcs[i]["x_mid"], i),
    )
    topo_rank = [0] * len(arcs)
    for r, aid in enumerate(topo_order):
        topo_rank[aid] = r

    return {
        "empty": False,
        "arcs": arcs,
        "topo_order": topo_order,
        "topo_rank": topo_rank,
        "n_zones": n_zones,
        "zone_row_runs": zone_row_runs,
        "same_side_caps": same_side_caps,
        "run_x0": run_x0,
        "run_x1": run_x1,
        "has_inzone": has_iz,
        "has_img": has_img,
        "image_hw": fg.shape[:2],
    }


def _v7_zone_cost_arcs(ai: dict, aj: dict, has_img: bool) -> float:
    dy_raw = aj["y_top"] - ai["y_bot"]
    if dy_raw < -2.0:
        return INF
    dy = max(1.0, dy_raw)
    dx_raw = abs(aj["x_top"] - ai["x_bot"])
    cd = float(np.linalg.norm(ai["col_bot"] - aj["col_top"])) if has_img else 0.0
    dy_ext = min(dy, 6.0)
    err_f = min(abs(aj["x_top"] - (ai["x_bot"] + ai["vx_bot_8"] * dy_ext)), dx_raw)
    err_b = min(abs(ai["x_bot"] - (aj["x_top"] - aj["vx_top_8"] * dy_ext)), dx_raw)
    pos_err = 0.5 * (err_f + err_b) / max(8.0, dy)
    ang_w = 1.4 * float(np.exp(-max(0.0, dy - 6.0) / 14.0))
    cost = ang_w * abs(ai["ang_bot_8"] - aj["ang_top_8"]) + 0.55 * min(pos_err, 6.0)
    if has_img:
        cost += 5.0 * cd / 255.0
    return float(min(cost, 50.0))


def _pair_heuristic_cost(ai: dict, aj: dict, etype: int, has_img: bool) -> float:
    dy = aj["y_top"] - ai["y_bot"]
    dx_signed = aj["x_top"] - ai["x_bot"]
    abs_dx = abs(dx_signed)
    cd = float(np.linalg.norm(ai["col_bot"] - aj["col_top"])) if has_img else 0.0
    if etype == 0:
        return _v7_zone_cost_arcs(ai, aj, has_img)
    if etype == 2:
        d_ang = abs(math.atan(ai["vx_bot_20"]) - math.atan(aj["vx_top_20"]))
        sign_pen = 6.0 if (ai["vx_bot_20"] * aj["vx_top_20"] <= 0.0 or dx_signed * ai["vx_bot_20"] >= 0.0) else 0.0
        return float(min(50.0, 0.4 * abs(dy) + 5.0 * d_ang + sign_pen + (0.08 * cd if has_img else 0.0)))
    dy_e = max(1.0, dy)
    err_f = min(abs(aj["x_top"] - (ai["x_bot"] + ai["vx_bot_20"] * dy_e)), abs_dx)
    err_b = min(abs(ai["x_bot"] - (aj["x_top"] - aj["vx_top_20"] * dy_e)), abs_dx)
    pos_e = 0.5 * (err_f + err_b) / max(12.0, dy_e)
    d_ang = abs(math.atan(ai["vx_bot_20"]) - math.atan(aj["vx_top_20"]))
    return float(min(50.0, 0.015 * dy_e + 0.05 * abs_dx + 1.5 * d_ang + 0.8 * min(pos_e, 8.0) + (0.08 * cd if has_img else 0.0)))


def enumerate_candidate_edges(
    graph: dict[str, Any],
    image: np.ndarray | None = None,
    prob_u8: np.ndarray | None = None,
    valley_u8: np.ndarray | None = None,
    max_gap_cands: int = 6,
    max_wrap_cands: int = 4,
) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    """Generate strict-DAG candidate edges `(i, j, edge_type)` and `(E, F)` float32 features."""
    arcs = graph.get("arcs", [])
    n_arcs = len(arcs)
    if graph.get("empty", True) or n_arcs < 2:
        return [], np.zeros((0, len(EDGE_FEATURE_NAMES)), dtype=np.float32)

    topo_rank = graph["topo_rank"]
    has_img = image is not None
    y_tops = np.array([a["y_top"] for a in arcs], dtype=np.float64)
    x_tops = np.array([a["x_top"] for a in arcs], dtype=np.float64)

    cand_edges: list[tuple[int, int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    base_costs: list[float] = []

    zone_in_map: dict[int, list[int]] = {}
    for j, aj in enumerate(arcs):
        if aj["in_z"] >= 0:
            zone_in_map.setdefault(aj["in_z"], []).append(j)

    for i, ai in enumerate(arcs):
        oz = ai["out_z"]
        if oz >= 0:
            for j in zone_in_map.get(oz, ()):
                if i == j or topo_rank[i] >= topo_rank[j]:
                    continue
                aj = arcs[j]
                dy = aj["y_top"] - ai["y_bot"]
                if dy < -2.0:
                    continue
                abs_dx = abs(aj["x_top"] - ai["x_bot"])
                cd = float(np.linalg.norm(ai["col_bot"] - aj["col_top"])) if has_img else 0.0
                if not (
                    abs_dx <= max(220.0, 38.0 * max(1.0, dy))
                    or (abs_dx <= 1600.0 and dy <= 35.0 and (not has_img or cd <= 80.0))
                ):
                    continue
                seen_pairs.add((i, j))
                cand_edges.append((i, j, 0))
                base_costs.append(_v7_zone_cost_arcs(ai, aj, has_img))

        by_i, bx_i = ai["y_bot"], ai["x_bot"]
        gap_cands = []
        wrap_cands = []
        dy_all = y_tops - by_i
        dx_all = np.abs(x_tops - bx_i)

        gap_mask = (dy_all >= 0.0) & (dy_all <= 1600.0) & (dx_all <= 28.0 + 0.12 * dy_all)
        for j in np.flatnonzero(gap_mask).tolist():
            if i == j or topo_rank[i] >= topo_rank[j] or (i, j) in seen_pairs:
                continue
            c = _pair_heuristic_cost(ai, arcs[j], 1, has_img)
            if c < 40.0:
                gap_cands.append((c, j))
        gap_cands.sort()
        for c, j in gap_cands[:max_gap_cands]:
            seen_pairs.add((i, j))
            cand_edges.append((i, j, 1))
            base_costs.append(c)

        wrap_mask = (dy_all >= -4.0) & (dy_all <= 30.0) & (dx_all >= 140.0) & (dx_all <= 2400.0)
        for j in np.flatnonzero(wrap_mask).tolist():
            if i == j or topo_rank[i] >= topo_rank[j] or (i, j) in seen_pairs:
                continue
            c = _pair_heuristic_cost(ai, arcs[j], 2, has_img)
            if c < 45.0:
                wrap_cands.append((c, j))
        wrap_cands.sort()
        for c, j in wrap_cands[:max_wrap_cands]:
            seen_pairs.add((i, j))
            cand_edges.append((i, j, 2))
            base_costs.append(c)

    n_e = len(cand_edges)
    if n_e == 0:
        return [], np.zeros((0, len(EDGE_FEATURE_NAMES)), dtype=np.float32)

    out_lists: list[list[int]] = [[] for _ in range(n_arcs)]
    in_lists: list[list[int]] = [[] for _ in range(n_arcs)]
    for e_idx, (u, v, _) in enumerate(cand_edges):
        out_lists[u].append(e_idx)
        in_lists[v].append(e_idx)

    rank_out = np.zeros(n_e, dtype=np.float32)
    margin_out = np.zeros(n_e, dtype=np.float32)
    rank_in = np.zeros(n_e, dtype=np.float32)
    margin_in = np.zeros(n_e, dtype=np.float32)

    for grp, r_arr, m_arr in ((out_lists, rank_out, margin_out), (in_lists, rank_in, margin_in)):
        for lst in grp:
            if not lst:
                continue
            lst_s = sorted(lst, key=lambda idx: base_costs[idx])
            best_c = base_costs[lst_s[0]]
            sec_c = base_costs[lst_s[1]] if len(lst_s) > 1 else best_c + 20.0
            for rk, idx in enumerate(lst_s):
                r_arr[idx] = float(rk)
                m_arr[idx] = float((sec_c - base_costs[idx]) if rk == 0 else (best_c - base_costs[idx]))

    t_samp = np.linspace(0.06, 0.94, 16)
    H_i, W_i = graph["image_hw"]
    X = np.zeros((n_e, len(EDGE_FEATURE_NAMES)), dtype=np.float32)

    for e_idx, (i, j, etype) in enumerate(cand_edges):
        ai, aj = arcs[i], arcs[j]
        dy = aj["y_top"] - ai["y_bot"]
        dy_e = max(1.0, dy)
        dx_signed = aj["x_top"] - ai["x_bot"]
        abs_dx = abs(dx_signed)
        chord_dist = math.hypot(dx_signed, dy)

        dy_c6 = min(dy_e, 6.0)
        ef_c6 = min(abs(aj["x_top"] - (ai["x_bot"] + ai["vx_bot_6"] * dy_c6)), abs_dx)
        eb_c6 = min(abs(ai["x_bot"] - (aj["x_top"] - aj["vx_top_6"] * dy_c6)), abs_dx)
        err_c6 = 0.5 * (ef_c6 + eb_c6) / max(8.0, dy_e)

        ef_6 = min(abs(aj["x_top"] - (ai["x_bot"] + ai["vx_bot_6"] * dy_e)), max(100.0, 2.0 * abs_dx))
        eb_6 = min(abs(ai["x_bot"] - (aj["x_top"] - aj["vx_top_6"] * dy_e)), max(100.0, 2.0 * abs_dx))
        ef_20 = min(abs(aj["x_top"] - (ai["x_bot"] + ai["vx_bot_20"] * dy_e)), max(100.0, 2.0 * abs_dx))
        eb_20 = min(abs(ai["x_bot"] - (aj["x_top"] - aj["vx_top_20"] * dy_e)), max(100.0, 2.0 * abs_dx))
        ef_40 = min(abs(aj["x_top"] - (ai["x_bot"] + ai["vx_bot_40"] * dy_e)), max(100.0, 2.0 * abs_dx))
        eb_40 = min(abs(ai["x_bot"] - (aj["x_top"] - aj["vx_top_40"] * dy_e)), max(100.0, 2.0 * abs_dx))

        rgb_dist = float(np.linalg.norm(ai["col_bot"] - aj["col_top"])) if has_img else 0.0
        lab_de = float(np.linalg.norm(ai["lab_bot"] - aj["lab_top"])) if has_img else 0.0

        xs = np.clip(np.rint(ai["x_bot"] + t_samp * dx_signed).astype(np.int32), 0, max(0, W_i - 1))
        ys = np.clip(np.rint(ai["y_bot"] + t_samp * dy).astype(np.int32), 0, max(0, H_i - 1))
        if prob_u8 is not None:
            p_b = prob_u8[ys, xs].astype(np.float32) / 255.0
            b_pmean, b_pmin = float(p_b.mean()), float(p_b.min())
        else:
            b_pmean, b_pmin = 0.0, 0.0
        b_vmax = float(valley_u8[ys, xs].max()) / 255.0 if valley_u8 is not None else 0.0
        b_ink = float((image[ys, xs].min(axis=1) < 190).mean()) if has_img else 0.0

        u_cos = 0.0
        if chord_dist > 1e-3:
            ux, uy = dx_signed / chord_dist, dy / chord_dist
            if np.any(ai["u_bot"] != 0.0):
                u_cos += float(ai["u_bot"][0] * ux + ai["u_bot"][1] * uy)
            if np.any(aj["u_top"] != 0.0):
                u_cos += float(-(aj["u_top"][0] * ux + aj["u_top"][1] * uy))

        X[e_idx] = (
            1.0 if etype == 0 else 0.0,
            1.0 if etype == 1 else 0.0,
            1.0 if etype == 2 else 0.0,
            float(dy),
            float(dx_signed),
            float(abs_dx),
            float(chord_dist),
            float(ai["arc"]),
            float(aj["arc"]),
            float(min(ai["arc"], aj["arc"])),
            float(ai["stem_mult"]),
            float(aj["stem_mult"]),
            float(ai["mean_conf"]),
            float(aj["mean_conf"]),
            float(err_c6),
            float(0.5 * (ef_6 + eb_6) / max(8.0, dy_e)),
            float(0.5 * (ef_20 + eb_20) / max(8.0, dy_e)),
            float(0.5 * (ef_40 + eb_40) / max(8.0, dy_e)),
            float(abs(math.atan(ai["vx_bot_6"]) - math.atan(aj["vx_top_6"]))),
            float(abs(math.atan(ai["vx_bot_20"]) - math.atan(aj["vx_top_20"]))),
            float(abs(math.atan(ai["vx_bot_40"]) - math.atan(aj["vx_top_40"]))),
            float(rgb_dist),
            float(lab_de),
            float(abs(ai["med_w"] - aj["med_w"])),
            float(ai["vx_bot_20"] * aj["vx_top_20"]),
            float(-dx_signed * ai["vx_bot_20"]),
            b_pmean,
            b_pmin,
            b_vmax,
            b_ink,
            u_cos,
            float(rank_out[e_idx]),
            float(margin_out[e_idx]),
            float(rank_in[e_idx]),
            float(margin_in[e_idx]),
            float(base_costs[e_idx]),
            float(ai.get("mean_ens", ai["mean_conf"])),
            float(aj.get("mean_ens", aj["mean_conf"])),
            float(abs(ai["mean_conf"] - aj["mean_conf"])),
        )

    return cand_edges, X


def _normalize_parsed_gt(gt_curves_raw: Any) -> list[list[np.ndarray]]:
    if not gt_curves_raw:
        return []
    if isinstance(gt_curves_raw, str):
        return _parse_curves(gt_curves_raw, ValueError, "gt")
    first = gt_curves_raw[0]
    if isinstance(first, np.ndarray):
        return [[np.asarray(c, dtype=np.float64)] for c in gt_curves_raw if len(c) >= 2]
    if isinstance(first, list) and first and isinstance(first[0], np.ndarray):
        return gt_curves_raw
    return _parse_curves(gt_curves_raw, ValueError, "gt")


def label_candidate_edges_gt(
    graph: dict[str, Any],
    cand_edges: list[tuple[int, int, int]],
    gt_curves_raw: Any,
    cov_thr: float = 0.65,
    interm_min_arc: float = 25.0,
) -> np.ndarray:
    """Label edge `(i -> j)` = 1 iff same GT covers both >=65% with 0 intermediate GT arcs in DAG order."""
    n_e = len(cand_edges)
    gt_parsed = _normalize_parsed_gt(gt_curves_raw)
    if n_e == 0 or not gt_parsed:
        return np.zeros(n_e, dtype=np.int32)

    arcs = graph["arcs"]
    n_arcs = len(arcs)
    topo_rank = graph["topo_rank"]

    gt_trees = []
    for arrays in gt_parsed:
        pts_g, _ = _sample_curve(arrays)
        if len(pts_g) >= 2:
            gt_trees.append(cKDTree(pts_g, balanced_tree=False, compact_nodes=False))
    n_gt = len(gt_trees)
    if n_gt == 0:
        return np.zeros(n_e, dtype=np.int32)

    arc_sampled = [_sample_curve([a["pts"]])[0] for a in arcs]
    cov_mat = np.zeros((n_arcs, n_gt), dtype=np.float32)
    for g_idx, gt_tree in enumerate(gt_trees):
        for a_idx, pts_a in enumerate(arc_sampled):
            dists, _ = gt_tree.query(pts_a, distance_upper_bound=TAU + 1e-6)
            cov_mat[a_idx, g_idx] = float(np.isfinite(dists).mean())

    covered = cov_mat >= float(cov_thr)
    gt_ranks: list[list[int]] = []
    for g_idx in range(n_gt):
        ranks = sorted(
            topo_rank[a_idx]
            for a_idx in np.flatnonzero(covered[:, g_idx]).tolist()
            if arcs[a_idx]["arc"] >= interm_min_arc
        )
        gt_ranks.append(ranks)

    y = np.zeros(n_e, dtype=np.int32)
    for e_idx, (i, j, _) in enumerate(cand_edges):
        ri, rj = topo_rank[i], topo_rank[j]
        both = np.flatnonzero(covered[i] & covered[j])
        if len(both) == 0:
            continue
        is_pos = False
        for g_idx in both.tolist():
            r_list = gt_ranks[g_idx]
            lo = int(np.searchsorted(r_list, ri, side="right"))
            has_mid = lo < len(r_list) and r_list[lo] < rj
            if not has_mid:
                is_pos = True
                break
        if is_pos:
            y[e_idx] = 1
    return y


class EdgeLinkerGBDT:
    """5-fold well-grouped LightGBM / HistGBDT candidate edge classifier."""

    def __init__(self, seed: int = 2026):
        self.seed = int(seed)
        self.models: list[Any] = []

    @staticmethod
    def _predict_pos_proba(model: Any, X: np.ndarray) -> np.ndarray:
        if model is None:
            return np.full(len(X), 0.5, dtype=np.float32)
        if isinstance(model, tuple) and model[0] == "const":
            return np.full(len(X), float(model[1]), dtype=np.float32)
        probs = model.predict_proba(X)
        if probs.shape[1] == 1:
            cls0 = int(model.classes_[0])
            return np.full(len(X), float(cls0), dtype=np.float32)
        pos_col = int(np.argmax(model.classes_))
        return probs[:, pos_col].astype(np.float32)

    def fit_oof(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> np.ndarray:
        n = len(y)
        self.models = []
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        uniq = np.unique(groups)
        k = min(int(n_splits), len(uniq))
        if k < 2 or len(np.unique(y)) < 2:
            if len(np.unique(y)) < 2:
                const_m = ("const", float(y[0]))
                self.models.append(const_m)
                return np.full(n, float(y[0]), dtype=np.float32)
            m = _try_make_lgbm_classifier(self.seed, n_samples=len(y))
            m.fit(X, y)
            self.models.append(m)
            return self._predict_pos_proba(m, X)

        oof = np.zeros(n, dtype=np.float32)
        gkf = GroupKFold(n_splits=k)
        for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
            y_tr = y[tr_idx]
            if len(np.unique(y_tr)) < 2:
                m: Any = ("const", float(y_tr[0]))
            else:
                m = _try_make_lgbm_classifier(self.seed + fold, n_samples=len(y_tr))
                m.fit(X[tr_idx], y_tr)
            self.models.append(m)
            oof[va_idx] = self._predict_pos_proba(m, X[va_idx])
        return oof

    def set_single_thread_inference(self) -> None:
        for m in self.models:
            if hasattr(m, "n_jobs"):
                m.n_jobs = 1

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=np.float32)
        if not self.models:
            return np.zeros(len(X), dtype=np.float32)
        preds = np.mean([self._predict_pos_proba(m, X) for m in self.models], axis=0)
        return np.clip(preds, 0.0, 1.0).astype(np.float32)


def _solve_mcf_ortools(n_nodes: int, edges: list[tuple[int, int, int, int]], supplies: list[int]) -> list[int]:
    from ortools.graph.python import min_cost_flow

    smcf = min_cost_flow.SimpleMinCostFlow()
    starts = np.array([e[0] for e in edges], dtype=np.int32)
    ends = np.array([e[1] for e in edges], dtype=np.int32)
    caps = np.array([e[2] for e in edges], dtype=np.int64)
    costs = np.array([e[3] for e in edges], dtype=np.int64)
    arcs = smcf.add_arcs_with_capacity_and_unit_cost(starts, ends, caps, costs)
    smcf.set_nodes_supplies(np.arange(n_nodes, dtype=np.int32), np.asarray(supplies, dtype=np.int64))
    status = smcf.solve()
    if status != smcf.OPTIMAL:
        raise RuntimeError(f"OR-Tools SimpleMinCostFlow failed with status={status}")
    return [int(smcf.flow(int(a))) for a in arcs]


def _solve_mcf_highs(n_nodes: int, edges: list[tuple[int, int, int, int]], supplies: list[int]) -> list[int]:
    """Exact C++ HiGHS dual-simplex min-cost flow solver on TU node-arc incidence matrix."""
    m = len(edges)
    if m == 0:
        return []
    us = np.array([e[0] for e in edges], dtype=np.int32)
    vs = np.array([e[1] for e in edges], dtype=np.int32)
    caps = np.array([e[2] for e in edges], dtype=np.float64)
    costs = np.array([e[3] for e in edges], dtype=np.float64)
    rows = np.concatenate([us, vs])
    cols = np.concatenate([np.arange(m, dtype=np.int32), np.arange(m, dtype=np.int32)])
    vals = np.concatenate([np.ones(m, dtype=np.float64), -np.ones(m, dtype=np.float64)])
    A_eq = csc_matrix((vals, (rows, cols)), shape=(n_nodes, m))[:-1, :]
    b_eq = np.asarray(supplies[:-1], dtype=np.float64)
    bounds = np.column_stack([np.zeros(m, dtype=np.float64), caps])
    res = linprog(costs, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
    if not res.success:
        raise RuntimeError(f"HiGHS MCF failed: {res.message}")
    return [int(round(float(x))) for x in res.x]


def _zone_bridge_from_graph(graph: dict[str, Any], zid: int, p_start: np.ndarray, p_end: np.ndarray) -> np.ndarray | None:
    zone_row_runs = graph.get("zone_row_runs", [])
    if zid < 0 or zid >= len(zone_row_runs):
        return None
    y_a, y_b = int(np.rint(p_start[1])), int(np.rint(p_end[1]))
    if y_b <= y_a + 1:
        return None
    row_dict = zone_row_runs[zid]
    run_x0, run_x1 = graph["run_x0"], graph["run_x1"]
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


def _logit(x: float) -> float:
    xc = min(max(float(x), 1e-4), 1.0 - 1e-4)
    return math.log(xc / (1.0 - xc))


def _rev_parts(parts: list[np.ndarray]) -> list[np.ndarray]:
    return [p[::-1].copy() for p in reversed(parts)]


def _apply_same_side_caps_to_track_items(raw_tracks: list[dict[str, Any]], graph: dict[str, Any]) -> list[dict[str, Any]]:
    caps = graph.get("same_side_caps", [])
    if not raw_tracks or not caps:
        return raw_tracks
    zone_row_runs = graph.get("zone_row_runs", [])
    run_x0 = graph.get("run_x0")
    run_x1 = graph.get("run_x1")
    alive = [True] * len(raw_tracks)
    used_cap_arcs: set[int] = set()

    def _find_live_by_end(aid: int, need_head: bool) -> int | None:
        key = "head_arc" if need_head else "tail_arc"
        matches = [idx for idx, tr in enumerate(raw_tracks) if alive[idx] and tr[key] == aid]
        return matches[0] if len(matches) == 1 else None

    for zid, is_top_cap, a0, a1 in caps:
        if a0 == a1 or a0 in used_cap_arcs or a1 in used_cap_arcs:
            continue
        need_head = (is_top_cap == 1)
        s0 = _find_live_by_end(a0, need_head=need_head)
        s1 = _find_live_by_end(a1, need_head=need_head)
        if s0 is None or s1 is None or s0 == s1:
            continue
        t0, t1 = raw_tracks[s0], raw_tracks[s1]
        if is_top_cap == 1:
            p0_parts = _rev_parts(t0["parts"])
            p1_parts = [p.copy() for p in t1["parts"]]
            new_head, new_tail = t0["tail_arc"], t1["tail_arc"]
        else:
            p0_parts = [p.copy() for p in t0["parts"]]
            p1_parts = _rev_parts(t1["parts"])
            new_head, new_tail = t0["head_arc"], t1["head_arc"]

        p_end0, p_start1 = p0_parts[-1][-1], p1_parts[0][0]
        cap_pts = []
        if 0 <= zid < len(zone_row_runs) and zone_row_runs[zid] and run_x0 is not None and run_x1 is not None:
            row_dict = zone_row_runs[zid]
            y_cap = min(row_dict.keys()) if is_top_cap == 1 else max(row_dict.keys())
            x_mid = 0.5 * (float(p_end0[0]) + float(p_start1[0]))
            r_cap = min(row_dict[y_cap], key=lambda r: abs(0.5 * (float(run_x0[r]) + float(run_x1[r])) - x_mid))
            cap_pts.append([min(max(x_mid, float(run_x0[r_cap])), float(run_x1[r_cap])), float(y_cap)])
        joined_mid = np.concatenate(
            [p0_parts[-1]] + ([np.asarray(cap_pts, dtype=np.float64)] if cap_pts else []) + [p1_parts[0]],
            axis=0,
        )
        t0["parts"] = p0_parts[:-1] + [joined_mid] + p1_parts[1:]
        t0["tot_arc"] += t1["tot_arc"] + math.hypot(float(p_start1[0] - p_end0[0]), float(p_start1[1] - p_end0[1]))
        t0["conf_sum"] += t1["conf_sum"]
        t0["iz_sum"] += t1["iz_sum"]
        t0["m2_sum"] += t1["m2_sum"]
        t0["n_px"] += t1["n_px"]
        t0["dark_w"] += t1["dark_w"]
        t0["wrapped_frac_num"] += t1["wrapped_frac_num"]
        t0["edge_ps"].extend(t1["edge_ps"])
        t0["stem_mults"].extend(t1["stem_mults"])
        t0["aids"].extend(t1["aids"])
        if "neural_y_parts" in t0 and "neural_y_parts" in t1:
            t0["neural_y_parts"].extend(t1["neural_y_parts"])
            t0["neural_v_parts"].extend(t1["neural_v_parts"])
        t0["head_arc"] = new_head
        t0["tail_arc"] = new_tail
        alive[s1] = False
        used_cap_arcs.add(a0)
        used_cap_arcs.add(a1)

    return [tr for idx, tr in enumerate(raw_tracks) if alive[idx]]


def solve_dag_mcf_tracks(
    graph: dict[str, Any],
    cand_edges: list[tuple[int, int, int]],
    edge_probs: np.ndarray,
    tau_edge: float = 0.50,
    beta_birth: float = 2.0,
    enable_k2: bool = True,
    backend: str = "auto",
    min_track_len: float = 80.0,
    dp_tol: float = 1.0,
) -> list[dict[str, Any]]:
    """Solve global DAG min-cost flow (`SimpleMinCostFlow` + `k=2` clone) and trace stitched curves."""
    arcs = graph.get("arcs", [])
    n_arcs = len(arcs)
    if graph.get("empty", True) or n_arcs == 0:
        return []

    src = 2 * n_arcs
    snk = 2 * n_arcs + 1
    n_nodes = 2 * n_arcs + 2
    total_supply = 2 * n_arcs
    birth_cost_m = int(round(float(beta_birth) * 1000.0))
    clone_cost_m = -int(round((1.0 - 0.22) * float(beta_birth) * 1000.0))

    mcf_edges: list[tuple[int, int, int, int]] = []
    # Index ranges to read back flows cleanly
    bypass_idx = len(mcf_edges)
    mcf_edges.append((src, snk, total_supply, 0))

    birth_idxs: list[int] = []
    death_idxs: list[int] = []
    prim_idxs: list[int] = []
    clone_idxs: list[int | None] = []

    for i, a in enumerate(arcs):
        u_in, u_out = 2 * i, 2 * i + 1
        allow_k2 = bool(enable_k2 and int(a["stem_mult"]) >= 2)
        cap_end = 2 if allow_k2 else 1

        birth_idxs.append(len(mcf_edges))
        mcf_edges.append((src, u_in, cap_end, birth_cost_m))

        death_idxs.append(len(mcf_edges))
        mcf_edges.append((u_out, snk, cap_end, 0))

        rew = float(beta_birth) + 0.002 * float(beta_birth) * min(500.0, a["arc"]) * (0.35 + 0.65 * a["mean_conf"])
        prim_idxs.append(len(mcf_edges))
        mcf_edges.append((u_in, u_out, 1, -int(round(rew * 1000.0))))

        if allow_k2:
            clone_idxs.append(len(mcf_edges))
            mcf_edges.append((u_in, u_out, 1, clone_cost_m))
        else:
            clone_idxs.append(None)

    gamma = 0.45 * float(beta_birth)
    logit_tau = _logit(tau_edge)
    trans_items: list[tuple[int, int, int, int, float]] = []
    for e_idx, (i, j, etype) in enumerate(cand_edges):
        p = float(edge_probs[e_idx]) if e_idx < len(edge_probs) else 0.0
        if p < 0.35 * float(tau_edge):
            continue
        c_f = float(beta_birth) - gamma * (_logit(p) - logit_tau)
        c_f = max(-1.5 * float(beta_birth), c_f)
        mcf_idx = len(mcf_edges)
        mcf_edges.append((2 * i + 1, 2 * j, 1, int(round(c_f * 1000.0))))
        trans_items.append((mcf_idx, i, j, etype, p))

    supplies = [0] * n_nodes
    supplies[src] = total_supply
    supplies[snk] = -total_supply

    use_ortools = False
    if backend == "ortools":
        use_ortools = True
    elif backend == "auto":
        try:
            from ortools.graph.python import min_cost_flow as _  # noqa: F401

            use_ortools = True
        except Exception:
            use_ortools = False

    if backend not in ("auto", "ortools", "highs", "ssp"):
        raise ValueError(f"Unsupported MCF backend={backend!r}")

    if use_ortools:
        flows = _solve_mcf_ortools(n_nodes, mcf_edges, supplies)
    else:
        flows = _solve_mcf_highs(n_nodes, mcf_edges, supplies)

    # Extract active transitions
    in_links: list[list[tuple[int, int, float]]] = [[] for _ in range(n_arcs)]
    out_links: list[list[tuple[int, int, float]]] = [[] for _ in range(n_arcs)]
    active_edge_map: dict[tuple[int, int], tuple[int, float]] = {}
    for mcf_idx, i, j, etype, p in trans_items:
        fl = flows[mcf_idx]
        if fl > 0:
            out_links[i].append((j, etype, p))
            in_links[j].append((i, etype, p))
            active_edge_map[(i, j)] = (etype, p)

    arc_rem_flow = []
    for i in range(n_arcs):
        f_tot = flows[prim_idxs[i]] + (flows[clone_idxs[i]] if clone_idxs[i] is not None else 0)
        arc_rem_flow.append(f_tot)
    arc_flow_tot = list(arc_rem_flow)

    # Pair (in_arc -> stem_i -> out_arc) when stem_i has multiplicity 2 via minimal continuity cost.
    paired_next: dict[tuple[int, int], tuple[int, int, float]] = {}  # (prev_or_-1, i) -> (j, etype, p)
    has_paired_in: set[tuple[int, int]] = set()
    topo_order = graph["topo_order"]

    for i in topo_order:
        ins = list(in_links[i])
        outs = list(out_links[i])
        if not outs:
            continue
        if len(ins) == 0:
            for rk, (j, etype, p) in enumerate(outs):
                paired_next[(-1 - rk, i)] = (j, etype, p)
            continue
        if len(ins) == 1 and len(outs) == 1:
            u, _, _ = ins[0]
            j, etype, p = outs[0]
            paired_next[(u, i)] = (j, etype, p)
            has_paired_in.add((u, i))
            continue

        # Multi-in / multi-out pairing using geometry+color between in-branch and out-branch
        C = np.zeros((len(ins), len(outs)), dtype=np.float64)
        for ii, (u, _, _) in enumerate(ins):
            for jj, (v, _, _) in enumerate(outs):
                d_ang = abs(math.atan(arcs[u]["vx_bot_20"]) - math.atan(arcs[v]["vx_top_20"]))
                cd = float(np.linalg.norm(arcs[u]["col_bot"] - arcs[v]["col_top"])) if graph["has_img"] else 0.0
                dx_span = abs(arcs[v]["x_top"] - arcs[u]["x_bot"]) / max(10.0, abs(arcs[v]["y_top"] - arcs[u]["y_bot"]))
                C[ii, jj] = d_ang + 0.02 * cd + 0.25 * min(dx_span, 5.0)
        ri, ci_idx = linear_sum_assignment(C)
        used_ins, used_outs = set(), set()
        for r_i, c_i in zip(ri.tolist(), ci_idx.tolist()):
            u = ins[r_i][0]
            j, etype, p = outs[c_i]
            paired_next[(u, i)] = (j, etype, p)
            has_paired_in.add((u, i))
            used_ins.add(r_i)
            used_outs.add(c_i)
        extra_rk = 0
        for c_i in range(len(outs)):
            if c_i not in used_outs:
                j, etype, p = outs[c_i]
                paired_next[(-1 - extra_rk, i)] = (j, etype, p)
                extra_rk += 1

    # Decompose flow into ordered sequences of `(arc_id, edge_to_next_or_None)`
    # Track exact remaining traversals on each arc & edge.
    tracks_seq: list[list[tuple[int, int, float]]] = []  # list of [(aid, etype_next, p_next)]
    rem_arc = list(arc_rem_flow)
    used_edge_count: dict[tuple[int, int], int] = {k: 1 for k in active_edge_map}

    # Build start handles (arcs with unused births / unpaired starts)
    for start_pass in (0, 1):
        for i in topo_order:
            while rem_arc[i] > 0:
                if start_pass == 0 and flows[birth_idxs[i]] <= 0 and len(in_links[i]) > 0:
                    break
                seq: list[tuple[int, int, float]] = []
                cur = i
                prev = -1
                visited_in_path: set[int] = set()
                while cur is not None and rem_arc[cur] > 0 and cur not in visited_in_path:
                    visited_in_path.add(cur)
                    rem_arc[cur] -= 1
                    nxt_info = None
                    # Try paired transition matching `(prev, cur)` first, else any available out_link
                    if prev >= 0 and (prev, cur) in paired_next:
                        cand = paired_next[(prev, cur)]
                        if used_edge_count.get((cur, cand[0]), 0) > 0 and rem_arc[cand[0]] > 0:
                            nxt_info = cand
                    if nxt_info is None:
                        for cand_k in sorted(paired_next.keys()):
                            if cand_k[1] == cur and cand_k[0] < 0:
                                cand = paired_next[cand_k]
                                if used_edge_count.get((cur, cand[0]), 0) > 0 and rem_arc[cand[0]] > 0:
                                    nxt_info = cand
                                    break
                    if nxt_info is None:
                        for j, etype, p in out_links[cur]:
                            if used_edge_count.get((cur, j), 0) > 0 and rem_arc[j] > 0:
                                nxt_info = (j, etype, p)
                                break
                    if nxt_info is not None:
                        j, etype, p = nxt_info
                        used_edge_count[(cur, j)] -= 1
                        seq.append((cur, etype, p))
                        prev, cur = cur, j
                    else:
                        seq.append((cur, -1, 1.0))
                        break
                if seq:
                    tracks_seq.append(seq)
                if start_pass == 0 and flows[birth_idxs[i]] > 0:
                    flows[birth_idxs[i]] -= 1

    # Convert sequences into rich candidate track dicts + stitch U-turn same-side caps before filtering length
    raw_tracks: list[dict[str, Any]] = []
    for seq in tracks_seq:
        arc0 = arcs[seq[0][0]]
        parts: list[np.ndarray] = [arc0["pts"].copy()]
        wrapped_frac_num = 0.0
        edge_ps: list[float] = []
        tot_arc = arc0["arc"]
        conf_sum = arc0["conf_sum"]
        iz_sum = arc0["iz_sum"]
        m2_sum = arc0["m2_sum"]
        n_px = arc0["n_px"]
        dark_w = arc0["dark_frac"] * arc0["arc"]
        stem_mults = [arc0["stem_mult"]]
        aids = [seq[0][0]]
        ny_parts: list[np.ndarray] = [arc0["pts"][::2, 1].astype(np.float32)]
        nv_parts: list[np.ndarray] = [arc0["pts_neural_u8"][::2]] if "pts_neural_u8" in arc0 else []

        for k_s in range(len(seq) - 1):
            u, etype, p = seq[k_s]
            v = seq[k_s + 1][0]
            edge_ps.append(p)
            au, av = arcs[u], arcs[v]
            tot_arc += av["arc"]
            conf_sum += av["conf_sum"]
            iz_sum += av["iz_sum"]
            m2_sum += av["m2_sum"]
            n_px += av["n_px"]
            dark_w += av["dark_frac"] * av["arc"]
            stem_mults.append(av["stem_mult"])
            aids.append(v)
            if "pts_neural_u8" in av:
                ny_parts.append(av["pts"][::2, 1].astype(np.float32))
                nv_parts.append(av["pts_neural_u8"][::2])

            if etype == 0:
                bp = _zone_bridge_from_graph(graph, au["out_z"], parts[-1][-1], av["pts"][0])
                blocks = [parts[-1]] + ([bp] if bp is not None else []) + [av["pts"]]
                parts[-1] = np.concatenate(blocks, axis=0)
            elif etype == 2:
                wrapped_frac_num += abs(float(av["pts"][0, 0] - parts[-1][-1, 0]))
                tot_arc += math.hypot(av["pts"][0, 0] - parts[-1][-1, 0], av["pts"][0, 1] - parts[-1][-1, 1])
                parts[-1] = np.vstack([parts[-1], av["pts"]])
            else:
                dy = float(av["pts"][0, 1] - parts[-1][-1, 1])
                dx = abs(float(av["pts"][0, 0] - parts[-1][-1, 0]))
                if -2.0 <= dy <= 25.0 and dx <= 35.0:
                    tot_arc += math.hypot(dx, dy)
                    parts[-1] = np.vstack([parts[-1], av["pts"]])
                else:
                    parts.append(av["pts"].copy())

        raw_tracks.append({
            "parts": parts,
            "tot_arc": float(tot_arc),
            "conf_sum": conf_sum,
            "iz_sum": iz_sum,
            "m2_sum": m2_sum,
            "n_px": n_px,
            "dark_w": dark_w,
            "wrapped_frac_num": wrapped_frac_num,
            "edge_ps": edge_ps,
            "stem_mults": stem_mults,
            "aids": aids,
            "head_arc": seq[0][0],
            "tail_arc": seq[-1][0],
            "neural_y_parts": ny_parts,
            "neural_v_parts": nv_parts,
        })

    raw_tracks = _apply_same_side_caps_to_track_items(raw_tracks, graph)

    tracks_out: list[dict[str, Any]] = []
    for raw_t in raw_tracks:
        tot_arc = raw_t["tot_arc"]
        if tot_arc < min_track_len:
            continue
        simp_parts = [_simplify_poly(p, dp_tol) for p in raw_t["parts"] if len(p) >= 2]
        if not simp_parts:
            continue
        poly: list = []
        for idx_p, arr in enumerate(simp_parts):
            if idx_p > 0:
                poly.append(None)
            poly.extend(arr.tolist())
        n_px = max(1, int(raw_t["n_px"]))
        edge_ps = raw_t["edge_ps"]
        mean_conf_t = raw_t["conf_sum"] / n_px
        nv_list = raw_t.get("neural_v_parts", [])
        if nv_list:
            ny_arr = np.concatenate(raw_t["neural_y_parts"]).astype(np.float32)
            nv_arr = np.concatenate(nv_list, axis=0)
            mean_ens_t = float(nv_arr[:, 1].mean()) / 255.0 if len(nv_arr) > 0 else float(mean_conf_t)
        else:
            ny_arr = None
            nv_arr = None
            mean_ens_t = float(mean_conf_t)
        flow2_aids = frozenset(int(u) for u in raw_t["aids"] if arc_flow_tot[u] >= 2)
        all_aids_set = frozenset(int(u) for u in raw_t["aids"])
        cloned_arc_frac = min(
            1.0,
            sum(float(arcs[u]["arc"]) for u in raw_t["aids"] if arc_flow_tot[u] >= 2) / max(1.0, float(tot_arc)),
        )
        tracks_out.append({
            "parts": simp_parts,
            "poly": poly,
            "arc": float(tot_arc),
            "mean_conf": mean_conf_t,
            "mean_ens": mean_ens_t,
            "mean_in_zone": (raw_t["iz_sum"] / n_px) if graph["has_inzone"] else 1.0,
            "has_in_zone": bool(graph["has_inzone"]),
            "mean_mult2": raw_t["m2_sum"] / n_px,
            "stem_mult_max": int(max(raw_t["stem_mults"])),
            "stem_mult_mean": float(np.mean(raw_t["stem_mults"])),
            "cloned_arc_frac": cloned_arc_frac,
            "flow2_arc_ids": flow2_aids,
            "all_arc_ids": all_aids_set,
            "frac_wrapped": min(1.0, raw_t["wrapped_frac_num"] / max(1.0, tot_arc)),
            "edge_prob_mean": float(np.mean(edge_ps)) if edge_ps else 1.0,
            "edge_prob_min": float(np.min(edge_ps)) if edge_ps else 1.0,
            "body_dark_frac": raw_t["dark_w"] / max(1.0, tot_arc),
            "arc_ids": raw_t["aids"],
            "neural_y": ny_arr,
            "neural_vals_u8": nv_arr,
            "source_is_s5": 0.0,
            "source_is_ens": 0.0,
        })
    return tracks_out


def s5_chains_to_candidate_tracks(
    chains: list[dict],
    image: np.ndarray | None = None,
    prob_u8: np.ndarray | None = None,
    ens_prob_u8: np.ndarray | None = None,
    in_zone_u8: np.ndarray | None = None,
    mult2_u8: np.ndarray | None = None,
    has_inzone: bool = False,
    min_track_len: float = 80.0,
    dp_tol: float = 1.0,
    source_tag: str = "s5",
) -> list[dict[str, Any]]:
    """Convert Reeb v9 `S5` / `C4b` chain dicts into `WindowRanker2Round` candidate tracks."""
    tracks_out: list[dict[str, Any]] = []
    has_img = image is not None
    ref_map = next((m for m in (prob_u8, ens_prob_u8, in_zone_u8, mult2_u8, image) if m is not None), None)
    hw = ref_map.shape[:2] if ref_map is not None else (1, 1)
    has_neural = any(m is not None for m in (prob_u8, ens_prob_u8, in_zone_u8, mult2_u8))
    if has_img:
        H_i, W_i = image.shape[:2]
    src_s5 = 1.0 if source_tag in ("s5", "c4b_c10") else 0.0
    src_ens = 1.0 if source_tag == "c4b_ens" else 0.0

    for ch in chains:
        raw_parts = [np.asarray(p, dtype=np.float64) for p in ch.get("parts", []) if len(p) >= 2]
        if not raw_parts:
            continue
        tot_arc = float(ch.get("arc", sum(_arc_length(p) for p in raw_parts)))
        if tot_arc < min_track_len:
            continue
        simp_parts = [_simplify_poly(p, dp_tol) for p in raw_parts if len(p) >= 2]
        if not simp_parts:
            continue

        wrap_len = 0.0
        for p in simp_parts:
            if len(p) >= 2:
                diffs = np.abs(np.diff(p, axis=0))
                wrap_mask = (diffs[:, 0] >= 140.0) & (diffs[:, 1] <= 35.0)
                if np.any(wrap_mask):
                    wrap_len += float(diffs[wrap_mask, 0].sum())

        if has_img:
            all_pts = np.concatenate(simp_parts, axis=0)
            sel = all_pts[::max(1, len(all_pts) // 24)]
            ys = np.clip(np.rint(sel[:, 1]).astype(np.int32), 0, H_i - 1)
            xs = np.clip(np.rint(sel[:, 0]).astype(np.int32), 0, W_i - 1)
            dark_frac = float((image[ys, xs].min(axis=1) < 200).mean())
        else:
            dark_frac = 1.0

        poly: list = []
        for idx_p, arr in enumerate(simp_parts):
            if idx_p > 0:
                poly.append(None)
            poly.extend(arr.tolist())

        mean_conf_c = float(ch.get("orig_mean_conf", 1.0))
        if has_neural:
            sub_pts = np.concatenate([p[::2] for p in raw_parts], axis=0)
            nv_arr = _sample_neural_vals_u8(sub_pts, prob_u8, ens_prob_u8, in_zone_u8, mult2_u8, hw)
            ny_arr = sub_pts[:, 1].astype(np.float32)
            mean_ens_c = float(nv_arr[:, 1].mean()) / 255.0 if len(nv_arr) > 0 else mean_conf_c
        else:
            ny_arr = None
            nv_arr = None
            mean_ens_c = mean_conf_c

        tracks_out.append({
            "parts": simp_parts,
            "poly": poly,
            "arc": float(tot_arc),
            "mean_conf": mean_conf_c,
            "mean_ens": mean_ens_c,
            "mean_in_zone": float(ch.get("mean_in_zone", 1.0)) if has_inzone else 1.0,
            "has_in_zone": bool(has_inzone),
            "mean_mult2": float(ch.get("mean_mult2", 0.0)),
            "stem_mult_max": 1,
            "stem_mult_mean": 1.0,
            "cloned_arc_frac": 0.0,
            "flow2_arc_ids": frozenset(),
            "all_arc_ids": frozenset(int(u) for u in ch.get("arc_ids", [])),
            "frac_wrapped": min(1.0, wrap_len / max(1.0, tot_arc)),
            "edge_prob_mean": 0.85,
            "edge_prob_min": 0.70,
            "body_dark_frac": dark_frac,
            "arc_ids": list(ch.get("arc_ids", [])),
            "neural_y": ny_arr,
            "neural_vals_u8": nv_arr,
            "source_is_s5": src_s5,
            "source_is_ens": src_ens,
        })
    return tracks_out


def _window_piece_base_features(
    pcs: list[np.ndarray],
    tr: dict[str, Any],
    img_w: int,
    k_win: int | None = None,
) -> np.ndarray:
    win_arc = sum(_arc_length(p) for p in pcs)
    all_pts = np.concatenate(pcs, axis=0)
    y_span = max(1.0, float(all_pts[:, 1].max() - all_pts[:, 1].min()))
    x_span = float(all_pts[:, 0].max() - all_pts[:, 0].min())
    chord = math.hypot(x_span, y_span)
    tort = float(win_arc / max(1.0, chord))
    xc_norm = float(np.median(all_pts[:, 0]) / max(1, img_w))

    win_c10 = float(tr["mean_conf"])
    win_ens = float(tr.get("mean_ens", tr["mean_conf"]))
    win_p90_ens = win_ens
    win_iz = float(tr["mean_in_zone"])
    win_m2 = float(tr["mean_mult2"])
    ny = tr.get("neural_y")
    nv = tr.get("neural_vals_u8")
    if k_win is not None and ny is not None and nv is not None and len(ny) > 0:
        ya = float(k_win) * float(WINDOW) - 1.0
        yb = float(k_win + 1) * float(WINDOW) + 1.0
        mask = (ny >= ya) & (ny <= yb)
        if mask.any():
            sub = nv[mask].astype(np.float32) / 255.0
            win_c10 = float(sub[:, 0].mean())
            win_ens = float(sub[:, 1].mean())
            win_p90_ens = float(np.percentile(sub[:, 1], 90))
            win_iz = float(sub[:, 2].mean()) if tr["has_in_zone"] else float(tr["mean_in_zone"])
            win_m2 = float(sub[:, 3].mean())

    return np.array([
        float(win_arc),
        float(tr["arc"]),
        float(win_arc / max(1.0, tr["arc"])),
        float(tr["mean_conf"]),
        float(tr["mean_in_zone"]),
        1.0 if tr["has_in_zone"] else 0.0,
        float(tr["mean_mult2"]),
        float(tr["stem_mult_max"]),
        float(tr["stem_mult_mean"]),
        float(tr.get("cloned_arc_frac", 0.0)),
        float(len(pcs)),
        float(y_span),
        float(x_span),
        min(tort, 20.0),
        float(tr["frac_wrapped"]),
        xc_norm,
        float(tr["edge_prob_mean"]),
        float(tr["edge_prob_min"]),
        float(tr["body_dark_frac"]),
        float(tr.get("source_is_s5", 0.0)),
        win_c10,
        win_ens,
        win_p90_ens,
        win_iz,
        win_m2,
        float(tr.get("source_is_ens", 0.0)),
    ], dtype=np.float32)


def _greedy_best_match_score(F_sub: np.ndarray) -> float:
    if F_sub.size == 0:
        return 0.0
    r, c = linear_sum_assignment(-F_sub.astype(np.float64))
    vals = F_sub[r, c]
    return float(vals[vals >= PAIR_F_MIN].sum())


def extract_window_candidates(
    tracks: list[dict[str, Any]],
    img_w: int,
    min_win_arc: float = 50.0,
) -> dict[int, list[dict[str, Any]]]:
    """Slice MCF/C4b tracks by `y=1600*k` and return window-level candidate dicts with R1 features."""
    win_cands: dict[int, list[dict[str, Any]]] = {}
    for tr_idx, tr in enumerate(tracks):
        sliced = slice_curves_by_window([tr["poly"]], window_h=float(WINDOW), eps_y=0.6)
        for k, piece_list in sliced.items():
            for pcs in piece_list:
                w_arc = sum(_arc_length(p) for p in pcs)
                if w_arc < min_win_arc:
                    continue
                pts_w, _ = _sample_curve(pcs)
                if len(pts_w) < 2:
                    continue
                feat_r1 = _window_piece_base_features(pcs, tr, img_w, k_win=k)
                ny = tr.get("neural_y")
                nv = tr.get("neural_vals_u8")
                pts_m2 = None
                if ny is not None and nv is not None and len(ny) > 0:
                    ya = float(k) * float(WINDOW) - 4.0
                    yb = float(k + 1) * float(WINDOW) + 4.0
                    mask = (ny >= ya) & (ny <= yb)
                    if mask.any():
                        ny_sub = ny[mask]
                        m2_sub = nv[mask, 3].astype(np.float32) / 255.0
                        if len(ny_sub) > 1 and np.any(ny_sub[1:] < ny_sub[:-1]):
                            order_y = np.argsort(ny_sub, kind="mergesort")
                            ny_sub = ny_sub[order_y]
                            m2_sub = m2_sub[order_y]
                        pts_m2 = np.interp(pts_w[:, 1], ny_sub, m2_sub).astype(np.float32)
                if pts_m2 is None:
                    pts_m2 = np.full(len(pts_w), float(feat_r1[-2]), dtype=np.float32)
                win_cands.setdefault(k, []).append({
                    "track_idx": tr_idx,
                    "parts": pcs,
                    "pts_sampled": pts_w,
                    "pts_m2": pts_m2,
                    "win_arc": float(w_arc),
                    "tree": cKDTree(pts_w, balanced_tree=False, compact_nodes=False),
                    "mean_mult2": float(tr["mean_mult2"]),
                    "mean_in_zone": float(tr["mean_in_zone"]),
                    "win_mean_iz": float(feat_r1[-3]),
                    "win_mean_m2": float(feat_r1[-2]),
                    "cloned_arc_frac": float(tr.get("cloned_arc_frac", 0.0)),
                    "flow2_arc_ids": tr.get("flow2_arc_ids", frozenset()),
                    "all_arc_ids": tr.get("all_arc_ids", frozenset()),
                    "feat_r1": feat_r1,
                })
    return win_cands


def build_window_training_data_for_well(
    tracks: list[dict[str, Any]],
    img_w: int,
    gt_curves_raw: list,
    zone_raw: Any,
    well_id: str,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Compute Round-1 features & exact zone-clipped GT targets inside GT-active windows."""
    win_cands = extract_window_candidates(tracks, img_w=img_w)
    if not win_cands:
        return np.zeros((0, len(R1_FEATURE_NAMES)), dtype=np.float32), np.zeros(0, dtype=np.float32), []

    gt_parsed = _parse_curves(gt_curves_raw, ValueError, "gt") if gt_curves_raw else []
    gt_parts = _Parts(gt_parsed)
    zone_arr = _parse_zone(zone_raw)

    X_rows: list[np.ndarray] = []
    y_r1: list[float] = []
    win_records: list[dict[str, Any]] = []

    for k in sorted(win_cands.keys()):
        ya, yb = k * WINDOW, (k + 1) * WINDOW
        zc = zone_arr[(zone_arr[:, 3] >= ya) & (zone_arr[:, 1] <= yb)].copy()
        if len(zc) == 0:
            continue
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], yb)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        gt_win = gt_parts.window(zc)
        if not gt_win:
            continue

        cands_k = win_cands[k]
        valid_cands = []
        F_rows = []
        for cand in cands_k:
            sp = _Sampled(cand["pts_sampled"])
            clipped = _prepare_sampled([sp], zc)
            if clipped is None:
                continue
            f_vec = np.array([_pair_f(clipped, g) for g in gt_win], dtype=np.float64)
            best_f = float(f_vec.max()) if len(f_vec) else 0.0
            cand_copy = dict(cand)
            cand_copy["f_vec"] = f_vec
            cand_copy["y_r1"] = best_f if best_f >= PAIR_F_MIN else 0.0
            valid_cands.append(cand_copy)
            F_rows.append(f_vec)
            X_rows.append(cand["feat_r1"])
            y_r1.append(cand_copy["y_r1"])

        if valid_cands:
            win_records.append({
                "well_id": well_id,
                "k": k,
                "n_gt": len(gt_win),
                "cands": valid_cands,
            })

    if not X_rows:
        return np.zeros((0, len(R1_FEATURE_NAMES)), dtype=np.float32), np.zeros(0, dtype=np.float32), []
    return np.vstack(X_rows).astype(np.float32), np.asarray(y_r1, dtype=np.float32), win_records


def _compute_r2_row_against_kept(
    cand: dict[str, Any],
    rank: int,
    m: int,
    scores_ord: np.ndarray,
    top_iz: float,
    kept_cands: list[dict[str, Any]],
) -> np.ndarray:
    """Compute Round-2 competition features for `cand` against sequentially accepted `kept_cands`."""
    n_r1 = len(R1_FEATURE_NAMES)
    row = np.zeros(len(R2_FEATURE_NAMES), dtype=np.float32)
    row[:n_r1] = cand["feat_r1"]

    top_r1 = float(scores_ord[0])
    s_r1 = float(scores_ord[rank])
    gap_prev = 0.0 if rank == 0 else float(scores_ord[rank - 1] - s_r1)
    win_arc = float(cand.get("win_arc", cand["feat_r1"][0]))
    cand_iz = float(cand.get("win_mean_iz", cand["mean_in_zone"]))
    pts = cand["pts_sampled"]
    pts_m2 = cand.get("pts_m2")
    if pts_m2 is None:
        pts_m2 = np.full(len(pts), float(cand.get("win_mean_m2", cand["mean_mult2"])), dtype=np.float32)

    if not kept_cands:
        f2 = 0.0
        f4 = 0.0
        f4_ge2 = 0.0
        novel_arc = win_arc
        ov_m2 = 0.0
        cap_avail = 1.0
        cap_novel = win_arc
        is_k2_sib = 0.0
    else:
        cov_cnt = np.zeros(len(pts), dtype=np.int32)
        min_d = np.full(len(pts), np.inf, dtype=np.float64)
        cand_f2 = cand.get("flow2_arc_ids", frozenset())
        cand_all = cand.get("all_arc_ids", frozenset())
        is_k2_sib_flag = False
        exact_arc_dup = False
        for kc in kept_cands:
            dists, _ = kc["tree"].query(pts, distance_upper_bound=TAU + 1e-6)
            hit = np.isfinite(dists)
            cov_cnt += hit.astype(np.int32)
            min_d = np.minimum(min_d, dists)
            kc_all = kc.get("all_arc_ids", frozenset())
            if cand_all and cand_all == kc_all:
                exact_arc_dup = True
            elif cand_f2 and (cand_f2 & kc.get("flow2_arc_ids", frozenset())):
                is_k2_sib_flag = True

        f2 = float((min_d <= 2.0).mean())
        f4 = float((cov_cnt >= 1).mean())
        f4_ge2 = float((cov_cnt >= 2).mean())
        novel_arc = win_arc * (1.0 - f4)
        is_k2_sib = 1.0 if is_k2_sib_flag else 0.0
        cov1_mask = cov_cnt == 1
        ov_m2 = float(pts_m2[cov1_mask].mean()) if np.any(cov1_mask) else 0.0
        cap_p = np.where(((pts_m2 >= 0.35) | (is_k2_sib > 0.5)) & (not exact_arc_dup), 2, 1)
        cap_avail = float((cov_cnt < cap_p).mean())
        cap_novel = win_arc * cap_avail

    row[n_r1:] = np.array([
        s_r1,
        float(rank),
        float(m),
        top_r1 - s_r1,
        gap_prev,
        f2,
        f4,
        f4_ge2,
        novel_arc,
        ov_m2,
        cap_avail,
        cap_novel,
        is_k2_sib,
        top_iz - cand_iz,
    ], dtype=np.float32)
    return row


def _build_r2_features_and_prior_kept(
    cands_ordered: list[dict[str, Any]],
    r1_scores: np.ndarray,
) -> tuple[np.ndarray, list[list[int]]]:
    """Build strictly label-free Round-2 features from R1 ordering/scores + geometry alone."""
    m = len(cands_ordered)
    X_r2 = np.zeros((m, len(R2_FEATURE_NAMES)), dtype=np.float32)
    prior_kept_per_rank: list[list[int]] = []
    if m == 0:
        return X_r2, prior_kept_per_rank
    cap_idx = R2_FEATURE_NAMES.index("cap_avail_frac")
    top_iz = float(cands_ordered[0].get("win_mean_iz", cands_ordered[0]["mean_in_zone"]))
    kept_cands: list[dict[str, Any]] = []
    kept_indices: list[int] = []
    for rank, cand in enumerate(cands_ordered):
        prior_kept_per_rank.append(list(kept_indices))
        X_r2[rank] = _compute_r2_row_against_kept(cand, rank, m, r1_scores, top_iz, kept_cands)
        s_r1 = float(r1_scores[rank])
        cap_avail = float(X_r2[rank, cap_idx])
        if (rank == 0 and s_r1 >= 0.14) or (s_r1 >= 0.24 and cap_avail >= 0.22):
            kept_cands.append(cand)
            kept_indices.append(rank)
    return X_r2, prior_kept_per_rank


def _build_r2_features_for_window(cands_ordered: list[dict[str, Any]], r1_scores: np.ndarray) -> np.ndarray:
    """Compute Round-2 competition features for descending R1-sorted candidates in one window."""
    return _build_r2_features_and_prior_kept(cands_ordered, r1_scores)[0]


class WindowRanker2Round:
    """2-Round `(curve, window k)` LightGBM/HistGBDT ranker predicting marginal Hungarian gain."""

    def __init__(self, seed: int = 2026, accept_train_delta: float = 0.38):
        self.seed = int(seed)
        self.accept_train_delta = float(accept_train_delta)
        self.r1_models: list[Any] = []
        self.r2_models: list[Any] = []

    @staticmethod
    def _predict_reg(model: Any, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=np.float32)
        if isinstance(model, tuple) and model[0] == "const":
            return np.full(len(X), float(model[1]), dtype=np.float32)
        if hasattr(model, "booster_"):
            raw = model.booster_.predict(X)
        else:
            raw = model.predict(X)
        return np.clip(raw, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def build_r2_features_from_r1_oof(well_win_records: list[dict[str, Any]], oof_r1: np.ndarray) -> np.ndarray:
        """Assemble stacked Round-2 feature matrix from R1 OOF scores strictly without reading GT."""
        offset = 0
        blocks: list[np.ndarray] = []
        for wr in well_win_records:
            m = len(wr["cands"])
            scores_w = oof_r1[offset:offset + m]
            offset += m
            order = sorted(range(m), key=lambda idx: (-float(scores_w[idx]), idx))
            cands_ord = [wr["cands"][idx] for idx in order]
            scores_ord = scores_w[order]
            blocks.append(_build_r2_features_for_window(cands_ord, scores_ord))
        return np.vstack(blocks).astype(np.float32) if blocks else np.zeros((0, len(R2_FEATURE_NAMES)), dtype=np.float32)

    def fit_oof(self, well_win_records: list[dict[str, Any]], n_splits: int = 5) -> np.ndarray:
        """Fit 5-fold OOF Round-1 & Round-2 regressors and return OOF Round-2 scores aligned to records."""
        if not well_win_records:
            return np.zeros(0, dtype=np.float32)

        X1_list = [cand["feat_r1"] for wr in well_win_records for cand in wr["cands"]]
        y1_list = [cand["y_r1"] for wr in well_win_records for cand in wr["cands"]]
        g1_list = [wr["well_id"] for wr in well_win_records for _ in wr["cands"]]
        if not X1_list:
            return np.zeros(0, dtype=np.float32)

        X1 = np.vstack(X1_list).astype(np.float32)
        y1 = np.asarray(y1_list, dtype=np.float32)
        g1 = np.asarray(g1_list)

        uniq_w = np.unique(g1)
        k = min(int(n_splits), len(uniq_w))
        self.r1_models = []
        oof_r1 = np.zeros(len(X1), dtype=np.float32)

        if k < 2:
            if float(np.std(y1)) < 1e-8:
                m1: Any = ("const", float(y1.mean()))
                self.r1_models.append(m1)
                oof_r1[:] = float(y1.mean())
            else:
                m1 = _try_make_lgbm_regressor(self.seed, n_samples=len(y1))
                m1.fit(X1, y1)
                self.r1_models.append(m1)
                oof_r1 = self._predict_reg(m1, X1)
        else:
            gkf = GroupKFold(n_splits=k)
            for fold, (tr_idx, va_idx) in enumerate(gkf.split(X1, y1, g1)):
                if float(np.std(y1[tr_idx])) < 1e-8:
                    m1 = ("const", float(y1[tr_idx].mean()))
                else:
                    m1 = _try_make_lgbm_regressor(self.seed + fold, n_samples=len(tr_idx))
                    m1.fit(X1[tr_idx], y1[tr_idx])
                self.r1_models.append(m1)
                oof_r1[va_idx] = self._predict_reg(m1, X1[va_idx])

        # Assemble Round-2 dataset using label-free R1 ordering/prior-kept set & GT marginal Hungarian ΔM
        offset = 0
        X2_blocks: list[np.ndarray] = []
        y2_list: list[float] = []
        g2_list: list[str] = []

        for wr in well_win_records:
            m = len(wr["cands"])
            scores_w = oof_r1[offset:offset + m]
            offset += m
            order = sorted(range(m), key=lambda idx: (-float(scores_w[idx]), idx))
            cands_ord = [wr["cands"][idx] for idx in order]
            scores_ord = scores_w[order]
            for idx_ord, cand_ord in enumerate(cands_ord):
                cand_ord["oof_r1"] = float(scores_ord[idx_ord])
            wr["_ord_cands"] = cands_ord

            X2_w, prior_kept_per_rank = _build_r2_features_and_prior_kept(cands_ord, scores_ord)
            X2_blocks.append(X2_w)
            for rank, cand in enumerate(cands_ord):
                prior_f = [cands_ord[p]["f_vec"] for p in prior_kept_per_rank[rank]]
                base_m = _greedy_best_match_score(np.vstack(prior_f)) if prior_f else 0.0
                new_m = _greedy_best_match_score(np.vstack(prior_f + [cand["f_vec"]]))
                dm = max(0.0, new_m - base_m)
                y2_list.append(dm)
                g2_list.append(wr["well_id"])
                cand["y_r2"] = dm

        X2 = np.vstack(X2_blocks).astype(np.float32)
        y2 = np.asarray(y2_list, dtype=np.float32)
        g2 = np.asarray(g2_list)

        self.r2_models = []
        oof_r2 = np.zeros(len(X2), dtype=np.float32)
        if k < 2:
            if float(np.std(y2)) < 1e-8:
                m2: Any = ("const", float(y2.mean()))
                self.r2_models.append(m2)
                oof_r2[:] = float(y2.mean())
            else:
                m2 = _try_make_lgbm_regressor(self.seed + 100, n_samples=len(y2))
                m2.fit(X2, y2)
                self.r2_models.append(m2)
                oof_r2 = self._predict_reg(m2, X2)
        else:
            gkf2 = GroupKFold(n_splits=k)
            for fold, (tr_idx, va_idx) in enumerate(gkf2.split(X2, y2, g2)):
                if float(np.std(y2[tr_idx])) < 1e-8:
                    m2 = ("const", float(y2[tr_idx].mean()))
                else:
                    m2 = _try_make_lgbm_regressor(self.seed + 100 + fold, n_samples=len(tr_idx))
                    m2.fit(X2[tr_idx], y2[tr_idx])
                self.r2_models.append(m2)
                oof_r2[va_idx] = self._predict_reg(m2, X2[va_idx])
        return oof_r2

    def set_single_thread_inference(self) -> None:
        for m in self.r1_models + self.r2_models:
            if hasattr(m, "n_jobs"):
                m.n_jobs = 1

    def predict_and_pack_curves(
        self,
        tracks: list[dict[str, Any]],
        img_w: int,
        tau_win: float = 0.36,
        tau_first: float | None = None,
        alpha_pq: float = 0.0,
        round_decimals: int | None = 0,
    ) -> list:
        win_cands = extract_window_candidates(tracks, img_w=img_w)
        if not win_cands:
            return []

        kept_by_win: dict[int, list[list[np.ndarray]]] = {}
        first_thr = float(tau_win if tau_first is None else tau_first)
        for k in sorted(win_cands.keys()):
            cands = win_cands[k]
            X1 = np.vstack([c["feat_r1"] for c in cands]).astype(np.float32)
            r1_scores = (
                np.mean([self._predict_reg(m, X1) for m in self.r1_models], axis=0)
                if self.r1_models
                else np.ones(len(cands), dtype=np.float32)
            )
            order = sorted(range(len(cands)), key=lambda idx: (-float(r1_scores[idx]), idx))
            cands_ord = [cands[idx] for idx in order]
            scores_ord = r1_scores[order]
            X2 = _build_r2_features_for_window(cands_ord, scores_ord)
            r2_scores = (
                np.mean([self._predict_reg(m, X2) for m in self.r2_models], axis=0)
                if self.r2_models
                else np.ones(len(cands_ord), dtype=np.float32)
            )
            sel_pcs: list[list[np.ndarray]] = []
            sum_sel_r2 = 0.0
            est_gt = max(1.0, float(sum(1 for s in scores_ord if float(s) >= 0.45)))
            for i_c, cand in enumerate(cands_ord):
                sc2 = float(r2_scores[i_c])
                n_sel = len(sel_pcs)
                if n_sel == 0:
                    ok = sc2 >= first_thr
                else:
                    hurdle = max(float(tau_win), float(alpha_pq) * (sum_sel_r2 / (est_gt + float(n_sel))))
                    ok = sc2 >= hurdle
                if ok:
                    sel_pcs.append(cand["parts"])
                    sum_sel_r2 += sc2
            if sel_pcs:
                kept_by_win[k] = sel_pcs

        if not kept_by_win:
            return []
        curves, _ = pack_window_pieces_to_slots(kept_by_win, round_decimals=round_decimals)
        return curves


# Chunked low-RAM override for large wellbore canvases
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


# --- Neural Models, Stripped Tile Blender & Dual-GPU `5-Map` Extractor ---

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


def sort_rows_lpt(rows: list[tuple[str, str, str, str]]) -> list[tuple[str, str, str, str]]:
    sized: list[tuple[int, tuple[str, str, str, str]]] = []
    for row in rows:
        with Image.open(row[1]) as im:
            w, h = im.size
        sized.append((int(h) * int(w), row))
    sized.sort(key=lambda t: (-t[0], t[1][0]))
    return [row for _, row in sized]


def build_resnet34d_unet(pretrained: bool = False):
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
            h = F.silu(self.bn1(self.conv1(x)), inplace=False)
            return F.silu(self.bn2(self.conv2(h)) + self.skip(x), inplace=False)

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
            h = F.silu(self.bn1(self.conv1(x)), inplace=False)
            return F.silu(self.bn2(self.conv2(h)) + self.skip(x), inplace=False)

    class FullResConvNeXtV2UNet(nn.Module):
        def __init__(self, backbone: str = V2_BACKBONE, is_pretrained: bool = False):
            super().__init__()
            self.encoder = timm.create_model(backbone, pretrained=is_pretrained, features_only=True, in_chans=3)
            enc_ch = self.encoder.feature_info.channels()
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
    hh: int, ww: int, top_ramp: bool, bot_ramp: bool, left_ramp: bool, right_ramp: bool, ramp_px: int = RAMP_PX, min_w: float = 0.05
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
    """Simultaneous bounded-RAM float32 strip accumulator for the 5 fused uint8 neural maps."""

    def __init__(
        self,
        H: int,
        W: int,
        n_maps: int = 5,
        ov: int = OVERLAP,
        th: int = CORE_H,
        ramp_px: int = RAMP_PX,
        max_batch_tiles: int = 1,
    ):
        self.H, self.W, self.n_maps = int(H), int(W), int(n_maps)
        if int(max_batch_tiles) > 1:
            self.band_h = min(self.H, (int(max_batch_tiles) + 1) * int(th) + 4 * int(ov))
        else:
            self.band_h = min(self.H, int(th) + 4 * int(ov))
        self.ramp_px = int(ramp_px)
        self.strip_y0 = 0
        self.acc = np.zeros((self.n_maps, self.band_h, self.W), dtype=np.float32)
        self.w_acc = np.zeros((self.band_h, self.W), dtype=np.float32)
        self.probs = np.zeros((self.n_maps, self.H, self.W), dtype=np.uint8)
        self._weight_cache: dict[tuple[int, int, bool, bool, bool, bool], np.ndarray] = {}

    def add_tile(self, y0: int, x0: int, logits_mhw: np.ndarray, top_ramp: bool, bot_ramp: bool, left_ramp: bool, right_ramp: bool) -> None:
        _, hh, ww = logits_mhw.shape
        ry0 = y0 - self.strip_y0
        ry1 = ry0 + hh
        if ry0 < 0 or ry1 > self.band_h:
            raise ValueError(f"Tile [{y0}:{y0 + hh}] exceeds strip [{self.strip_y0}:{self.strip_y0 + self.band_h}]")
        key = (int(hh), int(ww), bool(top_ramp), bool(bot_ramp), bool(left_ramp), bool(right_ramp))
        w = self._weight_cache.get(key)
        if w is None:
            w = make_tile_blend_weights(hh, ww, top_ramp, bot_ramp, left_ramp, right_ramp, ramp_px=self.ramp_px).astype(np.float32)
            self._weight_cache[key] = w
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


def fuse_p4b_tile_maps_torch(o1_1, o1_vf, o2_1, o2_vf, meta: list[tuple[int, int, int, int, int, int]]) -> list[np.ndarray]:
    """Fuse `[v2_c10, ens_mix, valley_u8, mult2_u8, in_zone_u8]` V-flip TTA logits on GPU before D2H transfer."""
    import torch

    def _fuse_slice(o1_s, o1_vfs, o2_s, o2_vfs):
        l1 = 0.5 * (o1_s.float() + o1_vfs.float().flip(-2))
        l2_c10 = 0.5 * (o2_s[..., 0, :, :].float() + o2_vfs[..., 0, :, :].float().flip(-2))
        l2_c15 = 0.5 * (o2_s[..., 1, :, :].float() + o2_vfs[..., 1, :, :].float().flip(-2))
        ens_mix = 0.45 * l1 + 0.30 * l2_c15 + 0.25 * l2_c10
        val = 0.5 * (o2_s[..., 2, :, :].float() + o2_vfs[..., 2, :, :].float().flip(-2))
        m2 = 0.5 * (o2_s[..., 3, :, :].float() + o2_vfs[..., 3, :, :].float().flip(-2))
        iz = 0.5 * (o2_s[..., 4, :, :].float() + o2_vfs[..., 4, :, :].float().flip(-2))
        return torch.stack([l2_c10, ens_mix, val, m2, iz], dim=-3)

    if meta and all(hh == CROP_H and ww == CROP_W for (_, _, _, _, hh, ww) in meta):
        fused_np = _fuse_slice(o1_1, o1_vf, o2_1, o2_vf).cpu().numpy()
        return [fused_np[j] for j in range(len(meta))]

    out: list[np.ndarray] = []
    for j, (_, _, _, _, hh, ww) in enumerate(meta):
        fused_j = _fuse_slice(
            o1_1[j, :hh, :ww],
            o1_vf[j, :hh, :ww],
            o2_1[j, :, :hh, :ww],
            o2_vf[j, :, :hh, :ww],
        )
        out.append(fused_j.cpu().numpy())
    return out


def predict_well_5maps(
    img_p: str, m1, m2, device: Any, batch_sz: int, tmp_dir: str, xm_mod: Any = None
) -> dict[str, str]:
    import torch

    wid = Path(img_p).stem
    with Image.open(img_p) as im:
        img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    H, W, _ = img.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)
    ys, xs = list(range(0, H, CORE_H)), list(range(0, W, CORE_W))
    all_tiles = [(yi, y, xi, x) for yi, y in enumerate(ys) for xi, x in enumerate(xs)]
    dev_s = str(device)

    def _run_pass(cur_bs: int) -> np.ndarray:
        acc = MultiMapStripAccumulator(H, W, n_maps=len(MAP_NAMES), ov=OVERLAP, th=CORE_H, ramp_px=RAMP_PX, max_batch_tiles=cur_bs)
        batch_np = np.empty((2 * cur_bs, CROP_H, CROP_W, 4), dtype=np.uint8)
        with torch.inference_mode():
            for b0 in range(0, len(all_tiles), cur_bs):
                sel = all_tiles[b0:b0 + cur_bs]
                n_sel = len(sel)
                batch_np.fill(255)
                meta = []
                for j, (yi, y, xi, x) in enumerate(sel):
                    y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP)
                    y1, x1 = min(H, y + CORE_H + OVERLAP), min(W, x + CORE_W + OVERLAP)
                    crop = img[y0:y1, x0:x1]
                    hh, ww = crop.shape[:2]
                    gx_slice = gx_lut[x0:x0 + ww][None, :]
                    batch_np[j, :hh, :ww, :3] = crop
                    batch_np[j, :, :ww, 3] = gx_slice
                    batch_np[cur_bs + j, :hh, :ww, :3] = crop[::-1]
                    batch_np[cur_bs + j, :, :ww, 3] = gx_slice
                    meta.append((yi, xi, y0, x0, hh, ww))

                t_both = torch.from_numpy(batch_np).to(device).permute(0, 3, 1, 2).float() * (1.0 / 255.0)
                if dev_s.startswith("cuda"):
                    ctx_cm = torch.autocast("cuda", dtype=torch.float16)
                elif xm_mod is None and dev_s == "cpu" and hasattr(torch, "bfloat16"):
                    try:
                        ctx_cm = torch.autocast("cpu", dtype=torch.bfloat16)
                    except Exception:
                        ctx_cm = contextlib.nullcontext()
                else:
                    ctx_cm = contextlib.nullcontext()

                with ctx_cm:
                    o1_all = m1(t_both)[:, 0]
                    o2_all = m2(t_both)[:, :5]
                if xm_mod is not None:
                    xm_mod.mark_step()

                o1_np = o1_all.float().cpu().numpy()
                o2_np = o2_all.float().cpu().numpy()
                for j, (yi, xi, y0, x0, hh, ww) in enumerate(meta):
                    l1 = 0.5 * (o1_np[j, :hh, :ww] + o1_np[cur_bs + j, :hh, :ww][::-1, :])
                    l2_c10 = 0.5 * (o2_np[j, 0, :hh, :ww] + o2_np[cur_bs + j, 0, :hh, :ww][::-1, :])
                    l2_c15 = 0.5 * (o2_np[j, 1, :hh, :ww] + o2_np[cur_bs + j, 1, :hh, :ww][::-1, :])
                    ens_mix = 0.45 * l1 + 0.30 * l2_c15 + 0.25 * l2_c10
                    val = 0.5 * (o2_np[j, 2, :hh, :ww] + o2_np[cur_bs + j, 2, :hh, :ww][::-1, :])
                    m2_p = 0.5 * (o2_np[j, 3, :hh, :ww] + o2_np[cur_bs + j, 3, :hh, :ww][::-1, :])
                    iz = 0.5 * (o2_np[j, 4, :hh, :ww] + o2_np[cur_bs + j, 4, :hh, :ww][::-1, :])
                    fused_j = np.stack([l2_c10, ens_mix, val, m2_p, iz], axis=0)
                    acc.add_tile(
                        y0, x0, fused_j,
                        top_ramp=(yi > 0), bot_ramp=(yi + 1 < len(ys)),
                        left_ramp=(xi > 0), right_ramp=(xi + 1 < len(xs)),
                    )
                next_idx = b0 + n_sel
                if next_idx < len(all_tiles):
                    acc.flush_up_to(max(0, all_tiles[next_idx][1] - OVERLAP))
                else:
                    acc.flush_up_to(H)
        return acc.finish()

    probs = None
    bs_cands = [1] if dev_s == "cpu" else sorted({max(1, int(batch_sz)), max(1, int(batch_sz) // 2), 1}, reverse=True)
    for cur_bs in bs_cands:
        try:
            probs = _run_pass(cur_bs)
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 1 and dev_s.startswith("cuda"):
                print(f"  [CUDA OOM retry] wid={wid} batch {cur_bs} -> {max(1, cur_bs // 2)}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                continue
            raise

    assert probs is not None
    del img
    os.makedirs(tmp_dir, exist_ok=True)
    p_paths: dict[str, str] = {}
    for idx, nm in enumerate(MAP_NAMES):
        p_m = f"{tmp_dir}/{wid}_{nm}.npy"
        np.save(p_m, probs[idx])
        p_paths[nm] = p_m
    del probs
    gc.collect()
    return p_paths


def _has_tpu_env() -> bool:
    if importlib.util.find_spec("torch_xla") is None:
        return False
    return (
        any(os.environ.get(k) for k in ("TPU_NAME", "PJRT_DEVICE", "TPU_WORKER_ID", "CLOUD_TPU_TASK_ID"))
        or Path("/dev/accel0").exists()
        or Path("/dev/vfio").is_dir()
    )


def _tpu_chunk_worker(rank: int, chunk_rows: list, v1_p: str, v2_p: str, tmp_prob_dir: str, batch_sz: int, label: str) -> None:
    import torch
    torch.set_num_threads(4)
    import torch_xla.core.xla_model as xm

    try:
        import torch_xla.runtime as xr
        world = int(xr.world_size())
    except Exception:
        world = int(xm.xrt_world_size())

    dev = xm.xla_device()
    ck1 = torch.load(v1_p, map_location="cpu", weights_only=False)
    m1 = build_resnet34d_unet(pretrained=False)
    m1.load_state_dict(ck1["model"] if (isinstance(ck1, dict) and "model" in ck1) else ck1)
    m1 = m1.to(dev).eval()
    del ck1

    ck2 = torch.load(v2_p, map_location="cpu", weights_only=False)
    m2 = build_convnext_v2_unet(pretrained=False)
    m2.load_state_dict(ck2["model"] if (isinstance(ck2, dict) and "model" in ck2) else ck2)
    m2 = m2.to(dev).eval()
    del ck2
    gc.collect()

    my_rows = chunk_rows[rank::world]
    t0 = time.time()
    for i, (wid, img_p, _, _) in enumerate(my_rows, 1):
        predict_well_5maps(img_p, m1, m2, dev, batch_sz, tmp_prob_dir, xm_mod=xm)
        if rank == 0 and (i == 1 or i % 4 == 0 or i == len(my_rows)):
            print(f"  [{label}-TPU r0] {i}/{len(my_rows)} chunk_wells ({(time.time() - t0) / 60:.1f} min)", flush=True)
    try:
        xm.rendezvous(f"done_{label}")
    except Exception:
        pass


_CPU_INF_CTX: dict[str, Any] = {}


def _cpu_infer_init(v1_p: str, v2_p: str, tmp_prob_dir: str, batch_sz: int, n_threads: int) -> None:
    import torch
    torch.set_num_threads(max(1, int(n_threads)))
    ck1 = torch.load(v1_p, map_location="cpu", weights_only=False)
    m1 = build_resnet34d_unet(pretrained=False)
    m1.load_state_dict(ck1["model"] if (isinstance(ck1, dict) and "model" in ck1) else ck1)
    m1.eval()
    ck2 = torch.load(v2_p, map_location="cpu", weights_only=False)
    m2 = build_convnext_v2_unet(pretrained=False)
    m2.load_state_dict(ck2["model"] if (isinstance(ck2, dict) and "model" in ck2) else ck2)
    m2.eval()
    _CPU_INF_CTX.clear()
    _CPU_INF_CTX.update({"m1": m1, "m2": m2, "tmp_prob_dir": tmp_prob_dir, "batch_sz": int(batch_sz)})


def _cpu_infer_one(row: tuple) -> str:
    wid, img_p, _, _ = row
    ctx = _CPU_INF_CTX
    predict_well_5maps(img_p, ctx["m1"], ctx["m2"], "cpu", ctx["batch_sz"], ctx["tmp_prob_dir"], xm_mod=None)
    return wid


def _run_chunked_tpu_or_multicpu_pipeline(
    rows: list[tuple[str, str, str, str]],
    v1_p: str,
    v2_p: str,
    tmp_prob_dir: str,
    worker_fn,
    worker_extra_args: tuple = (),
    worker_init=None,
    worker_initargs: tuple = (),
    max_wall_s: float | None = None,
    min_done_before_guard: int = 100,
    log_every: int = 25,
    label: str = "Phase4b",
    chunk_size: int = 96,
) -> list[Any]:
    t_start = time.time()
    os.makedirs(tmp_prob_dir, exist_ok=True)
    use_tpu = _has_tpu_env()
    if use_tpu:
        os.environ.setdefault("PJRT_DEVICE", "TPU")
        os.environ.setdefault("XLA_PERSISTENT_CACHE_PATH", "/tmp/_p4b_xla_cache")

    n_cpus = os.cpu_count() or 4
    n_cpu_extract = min(24, max(2, n_cpus - 4))
    n_inf = max(1, min(12, n_cpus // 8))
    n_threads = max(2, n_cpus // n_inf)
    results: list[Any] = []

    try:
        for ch_idx, off in enumerate(range(0, len(rows), chunk_size)):
            if max_wall_s is not None and (time.time() - t_start) > max_wall_s and len(results) >= min_done_before_guard:
                print(f"  [{label}] runtime guard reached at {len(results)}/{len(rows)}; stopping.", flush=True)
                break
            chunk = rows[off:off + chunk_size]

            if use_tpu:
                try:
                    import torch_xla
                    print(f"  [{label}] Chunk {ch_idx + 1} ({len(chunk)} wells): launching TPU XLA...", flush=True)
                    if hasattr(torch_xla, "launch"):
                        torch_xla.launch(_tpu_chunk_worker, args=(chunk, v1_p, v2_p, tmp_prob_dir, 2, label))
                    else:
                        import torch_xla.distributed.xla_multiprocessing as xmp
                        xmp.spawn(_tpu_chunk_worker, args=(chunk, v1_p, v2_p, tmp_prob_dir, 2, label), nprocs=None, start_method="spawn")
                except BaseException as exc:
                    print(f"  [WARN {label}] TPU XLA chunk {ch_idx + 1} failed ({type(exc).__name__}: {exc}); falling back to {n_inf}-way CPU.", flush=True)
                    use_tpu = False
                    for wid, _, _, _ in chunk:
                        if not all(os.path.exists(f"{tmp_prob_dir}/{wid}_{nm}.npy") for nm in MAP_NAMES):
                            for nm in MAP_NAMES:
                                p_m = f"{tmp_prob_dir}/{wid}_{nm}.npy"
                                if os.path.exists(p_m):
                                    os.remove(p_m)

            if not use_tpu:
                rem = [r for r in chunk if not all(os.path.exists(f"{tmp_prob_dir}/{r[0]}_{nm}.npy") for nm in MAP_NAMES)]
                if rem:
                    print(f"  [{label}] Chunk {ch_idx + 1} ({len(rem)} wells): {n_inf}-proc x {n_threads}-thread BF16 CPU inference...", flush=True)
                    with mp.get_context("spawn").Pool(
                        processes=n_inf,
                        maxtasksperchild=8,
                        initializer=_cpu_infer_init,
                        initargs=(v1_p, v2_p, tmp_prob_dir, 2, n_threads),
                    ) as inf_pool:
                        for _ in inf_pool.imap_unordered(_cpu_infer_one, rem):
                            pass

            tasks = [
                (wid, img_p, gt_c, gt_z, {nm: f"{tmp_prob_dir}/{wid}_{nm}.npy" for nm in MAP_NAMES}, *worker_extra_args)
                for wid, img_p, gt_c, gt_z in chunk
            ]
            pool_kwargs: dict[str, Any] = {"processes": n_cpu_extract, "maxtasksperchild": 8}
            if worker_init is not None:
                pool_kwargs["initializer"] = worker_init
                pool_kwargs["initargs"] = worker_initargs
            with mp.get_context("spawn").Pool(**pool_kwargs) as ext_pool:
                for res in ext_pool.imap_unordered(worker_fn, tasks):
                    results.append(res)
                    c_done = len(results)
                    if c_done <= 3 or c_done % log_every == 0 or c_done == len(rows):
                        print(f"  [{label}] {c_done}/{len(rows)} wells ({(time.time() - t_start) / 60:.1f} min)", flush=True)
    finally:
        shutil.rmtree(tmp_prob_dir, ignore_errors=True)
    return results


def _run_dual_gpu_pipeline(
    rows: list[tuple[str, str, str, str]],
    devices: list[str],
    v1_nets: list[Any],
    v2_nets: list[Any],
    tmp_prob_dir: str,
    n_cpu: int,
    inflight_lim: int,
    batch_sz: int,
    worker_fn,
    worker_extra_args: tuple = (),
    worker_init=None,
    worker_initargs: tuple = (),
    max_wall_s: float | None = None,
    min_done_before_guard: int = 100,
    log_every: int = 25,
    label: str = "Phase4b",
) -> list[Any]:
    t_start = time.time()
    os.makedirs(tmp_prob_dir, exist_ok=True)
    work_q: queue.Queue = queue.Queue()
    for row in rows:
        work_q.put(row)

    pool_kwargs: dict[str, Any] = {"processes": max(1, int(n_cpu)), "maxtasksperchild": 6}
    if worker_init is not None:
        pool_kwargs["initializer"] = worker_init
        pool_kwargs["initargs"] = worker_initargs
    cpu_pool = mp.get_context("spawn").Pool(**pool_kwargs)
    sem = threading.Semaphore(max(1, int(inflight_lim)))
    lock = threading.Lock()
    results: list[Any] = []
    errors: list[BaseException] = []
    done_cnt = [0]

    def _gpu_driver(gi: int) -> None:
        while not errors:
            if max_wall_s is not None and (time.time() - t_start) > max_wall_s:
                with lock:
                    if done_cnt[0] >= min_done_before_guard:
                        print(f"  [{label}] runtime guard reached at {done_cnt[0]}/{len(rows)}; stopping GPU feed.", flush=True)
                        break
            try:
                wid, img_p, gt_c, gt_z = work_q.get_nowait()
            except queue.Empty:
                break
            sem.acquire()
            try:
                p_paths = predict_well_5maps(img_p, v1_nets[gi], v2_nets[gi], devices[gi], batch_sz, tmp_prob_dir)
            except BaseException as exc:
                sem.release()
                with lock:
                    errors.append(exc)
                break

            def _on_done(res):
                with lock:
                    results.append(res)
                    done_cnt[0] += 1
                    c_done = done_cnt[0]
                sem.release()
                if c_done <= 3 or c_done % log_every == 0 or c_done == len(rows):
                    print(f"  [{label}] {c_done}/{len(rows)} wells ({(time.time() - t_start) / 60:.1f} min)", flush=True)

            def _on_err(exc):
                with lock:
                    errors.append(exc)
                sem.release()

            cpu_pool.apply_async(
                worker_fn,
                ((wid, img_p, gt_c, gt_z, p_paths, *worker_extra_args),),
                callback=_on_done,
                error_callback=_on_err,
            )

    try:
        threads = [threading.Thread(target=_gpu_driver, args=(gi,), daemon=True) for gi in range(len(devices))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        cpu_pool.close()
        cpu_pool.join()
        if errors:
            raise errors[0]
    finally:
        shutil.rmtree(tmp_prob_dir, ignore_errors=True)
    return results


# --- Shared 5-Map Graph + C4b Extraction & Phase 4 OOF / Eval Helpers ---

def _prepare_metric_dir(data_root: str) -> str:
    src_metric = Path(find("metric.py", data_root))
    dst_dir = Path(tempfile.gettempdir()) / "rogii_metric_p4b"
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_metric, dst_dir / "metric.py")
    src_rs = src_metric.parent / "metric_native.rs"
    if not src_rs.is_file():
        try:
            src_rs = Path(find("metric_native.rs", data_root))
        except FileNotFoundError:
            src_rs = None
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo" / "bin" / "rustc")
    if src_rs is not None and src_rs.is_file() and rustc and Path(rustc).is_file():
        ext = "dylib" if sys.platform == "darwin" else "so"
        so_path = dst_dir / f"libmetric_native.{ext}"
        res = subprocess.run([rustc, "--crate-type", "cdylib", "-C", "opt-level=3", str(src_rs), "-o", str(so_path)], check=False)
        if res.returncode == 0 and so_path.is_file():
            print(f"Compiled native Rust metric -> {so_path}", flush=True)
    return str(dst_dir)


def _format_curves_json(curves: list) -> str:
    capped = [cap_part_length(c) for c in curves][:MAX_CURVES]
    return json.dumps(capped, separators=(",", ":"))


def _score_one(sol_1: pd.DataFrame, wid: str, curves: list, metric_mod) -> tuple[float, float, float, float] | None:
    sub_1 = pd.DataFrame({"id": [wid], "curves": [_format_curves_json(curves)]})
    det = metric_mod.score_per_well(sol_1, sub_1, "id", details=True, n_jobs=1)
    return det.get(wid)


def _load_and_unlink_5maps(p_paths: dict[str, str]) -> dict[str, np.ndarray]:
    maps: dict[str, np.ndarray] = {}
    try:
        for nm in MAP_NAMES:
            p_m = p_paths.get(nm, "")
            if p_m and os.path.exists(p_m):
                maps[nm] = np.load(p_m)
    finally:
        for p_m in p_paths.values():
            if p_m and os.path.exists(p_m):
                try:
                    os.remove(p_m)
                except OSError:
                    pass
    return maps


def _extract_graph_and_c4b_tracks(img: np.ndarray, maps: dict[str, np.ndarray]) -> dict[str, Any]:
    v2_c10 = maps["v2_c10"]
    ens_mix = maps["ens_mix"]
    valley_u8 = maps["valley_u8"]
    mult2_u8 = maps["mult2_u8"]
    in_zone_u8 = maps["in_zone_u8"]

    prob_eff = carve_valley_prob_u8(v2_c10, valley_u8, alpha=0.35)
    fg = hysteresis_mask(prob_eff, hi_thr=0.60, lo_thr=0.36)
    graph = extract_atomic_reeb_graph(
        fg,
        image=img,
        prob_u8=v2_c10,
        split_prob_u8=prob_eff,
        ens_prob_u8=ens_mix,
        valley_u8=valley_u8,
        in_zone_u8=in_zone_u8,
        mult2_u8=mult2_u8,
        min_arc_len=12.0,
    )
    del fg, prob_eff
    cand_edges, X_edge = enumerate_candidate_edges(graph, image=img, prob_u8=ens_mix, valley_u8=valley_u8)

    sc_c10, meta_c10 = extract_c4b_scored(
        v2_c10, image=img, valley_u8=None, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8,
        hi_thr=0.60, lo_thr=0.36, valley_alpha=0.0, min_in_zone=0.0,
    )
    c10_tracks = s5_chains_to_candidate_tracks(
        meta_c10["chains"], image=img, prob_u8=v2_c10, ens_prob_u8=ens_mix,
        in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, has_inzone=True, min_track_len=80.0, source_tag="c4b_c10",
    )

    sc_ens, meta_ens = extract_c4b_scored(
        ens_mix, image=img, valley_u8=None, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8,
        hi_thr=0.63, lo_thr=0.40, valley_alpha=0.0, min_in_zone=0.0,
    )
    ens_tracks = s5_chains_to_candidate_tracks(
        meta_ens["chains"], image=img, prob_u8=v2_c10, ens_prob_u8=ens_mix,
        in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, has_inzone=True, min_track_len=80.0, source_tag="c4b_ens",
    )
    return {
        "graph": graph,
        "cand_edges": cand_edges,
        "X_edge": X_edge,
        "sc_c10": sc_c10,
        "c10_tracks": c10_tracks,
        "sc_ens": sc_ens,
        "ens_tracks": ens_tracks,
    }


def _b11_p4b_extract_worker(item: tuple) -> dict[str, Any]:
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    wid, img_p, gt_c, gt_z, p_paths, b11_cache_dir = item
    img = None
    maps: dict[str, np.ndarray] = {}
    try:
        maps = _load_and_unlink_5maps(p_paths)
        with Image.open(img_p) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        W = int(img.shape[1])
        ext = _extract_graph_and_c4b_tracks(img, maps)
        y_edge = label_candidate_edges_gt(ext["graph"], ext["cand_edges"], gt_c)
        os.makedirs(b11_cache_dir, exist_ok=True)
        cache_p = os.path.join(b11_cache_dir, f"{wid}.pkl")
        with open(cache_p, "wb") as f:
            pickle.dump(
                {
                    "wid": wid,
                    "img_w": W,
                    "graph": ext["graph"],
                    "cand_edges": ext["cand_edges"],
                    "c10_tracks": ext["c10_tracks"],
                    "ens_tracks": ext["ens_tracks"],
                    "gt_json": gt_c,
                    "zone_json": gt_z,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        return {"wid": wid, "X_edge": ext["X_edge"], "y_edge": y_edge}
    finally:
        maps.clear()
        if img is not None:
            del img
        gc.collect()


def _mcf_p4b_track_worker(item: tuple) -> dict[str, Any]:
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    wid, cache_p, ep, tau_edge = item
    with open(cache_p, "rb") as f:
        rec = pickle.load(f)
    img_w = int(rec["img_w"])
    gt_json, zone_json = rec["gt_json"], rec["zone_json"]
    c10_tracks = rec["c10_tracks"]
    ens_tracks = rec["ens_tracks"]
    tr_k2 = solve_dag_mcf_tracks(
        rec["graph"], rec["cand_edges"], ep, tau_edge=tau_edge, enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0
    )
    c_k2, _ = slice_and_pack_window_slots([t["poly"] for t in tr_k2], eps_y=0.6, round_decimals=0) if tr_k2 else ([], 0)
    mcf_k2_json = _format_curves_json(c_k2)
    _, _, wr_c10 = build_window_training_data_for_well(c10_tracks, img_w, gt_json, zone_json, wid)
    _, _, wr_dual = build_window_training_data_for_well(c10_tracks + ens_tracks, img_w, gt_json, zone_json, wid)
    _, _, wr_union = build_window_training_data_for_well(tr_k2 + c10_tracks + ens_tracks, img_w, gt_json, zone_json, wid)
    return {"wid": wid, "mcf_k2_json": mcf_k2_json, "wr_c10": wr_c10, "wr_dual": wr_dual, "wr_union": wr_union}


def _select_two_thresh_indices(r1_scores, r2_scores, tau_first: float, tau_win: float, alpha_pq: float) -> list[int]:
    sel_idxs: list[int] = []
    sum_sel_r2 = 0.0
    est_gt = max(1.0, float(sum(1 for s in r1_scores if float(s) >= 0.45)))
    for idx in range(len(r2_scores)):
        sc2 = float(r2_scores[idx])
        n_sel = len(sel_idxs)
        if n_sel == 0:
            ok = sc2 >= float(tau_first)
        else:
            hurdle = max(float(tau_win), float(alpha_pq) * (sum_sel_r2 / (est_gt + float(n_sel))))
            ok = sc2 >= hurdle
        if ok:
            sel_idxs.append(idx)
            sum_sel_r2 += sc2
    return sel_idxs


def _pack_oof_rank2_predictions(well_win_recs: list[dict[str, Any]], tau_first: float, tau_win: float, alpha_pq: float, target_wids: list[str]) -> dict[str, str]:
    by_wid_win: dict[str, dict[int, list[list[np.ndarray]]]] = {w: {} for w in target_wids}
    for wr in well_win_recs:
        wid = wr["well_id"]
        k = int(wr["k"])
        cands = wr.get("_ord_cands", [])
        if not cands:
            continue
        r1s = [float(c.get("oof_r1", 1.0)) for c in cands]
        r2s = [float(c.get("oof_r2", 0.0)) for c in cands]
        idxs = _select_two_thresh_indices(r1s, r2s, tau_first=tau_first, tau_win=tau_win, alpha_pq=alpha_pq)
        if idxs:
            by_wid_win.setdefault(wid, {})[k] = [cands[i]["parts"] for i in idxs]
    out = {}
    for w in target_wids:
        pcs = by_wid_win.get(w, {})
        if not pcs:
            out[w] = "[]"
        else:
            curves, _ = pack_window_pieces_to_slots(pcs, round_decimals=0)
            out[w] = _format_curves_json(curves)
    return out


def _tune_ranker_oof(label: str, win_recs: list[dict[str, Any]], b11_used_df: pd.DataFrame, b11_wids: list[str], metric_mod: Any) -> tuple[WindowRanker2Round, tuple[float, float, float], float, dict[str, float]]:
    ranker = WindowRanker2Round(seed=SEED, accept_train_delta=0.38)
    oof_r2 = ranker.fit_oof(win_recs, n_splits=5)
    ranker.set_single_thread_inference()
    off_r2 = 0
    for wr in win_recs:
        for c in wr.get("_ord_cands", []):
            c["oof_r2"] = float(oof_r2[off_r2])
            off_r2 += 1

    grid = [(tf, tw, apq) for tf in (0.16, 0.24) for tw in (0.28, 0.35, 0.42) for apq in (0.0, 0.35)]
    t_sw = time.perf_counter()
    proxy_ranked: list[tuple[float, float, float, float]] = []
    for tf, tw, apq in grid:
        by_well: dict[str, list[float]] = {w: [] for w in b11_wids}
        for wr in win_recs:
            cands = wr.get("_ord_cands", [])
            r1s = [float(c.get("oof_r1", 1.0)) for c in cands]
            r2s = [float(c.get("oof_r2", 0.0)) for c in cands]
            idxs = _select_two_thresh_indices(r1s, r2s, tau_first=tf, tau_win=tw, alpha_pq=apq)
            if idxs:
                F_sel = np.vstack([cands[i]["f_vec"] for i in idxs])
                wpq = _greedy_best_match_score(F_sel) / (0.5 * (float(wr["n_gt"]) + float(len(idxs))))
            else:
                wpq = 0.0
            by_well.setdefault(wr["well_id"], []).append(wpq)
        proxy_ranked.append((float(np.mean([float(np.mean(v)) if v else 0.0 for v in by_well.values()])), tf, tw, apq))

    proxy_ranked.sort(key=lambda x: -x[0])
    print(f"  [{label}] 12-grid OOF proxy ({time.perf_counter() - t_sw:.2f}s); verifying top-3 via official metric:", flush=True)
    best_cfg = (float(proxy_ranked[0][1]), float(proxy_ranked[0][2]), float(proxy_ranked[0][3]))
    best_pq = -1.0
    best_pw_map: dict[str, float] = {}
    for prox_pq, tf, tw, apq in proxy_ranked[:3]:
        pred_map = _pack_oof_rank2_predictions(win_recs, tau_first=tf, tau_win=tw, alpha_pq=apq, target_wids=b11_wids)
        sub_w = pd.DataFrame({"id": b11_wids, "curves": [pred_map[w] for w in b11_wids]})
        det_w = metric_mod.score_per_well(b11_used_df, sub_w, "id", details=True, n_jobs=min(16, os.cpu_count() or 1))
        pq_w = float(np.mean([v[0] for v in det_w.values() if v is not None]))
        print(f"    (tf={tf:.2f}, tw={tw:.2f}, apq={apq:.2f}) -> proxy={prox_pq:.4f} | metric PQ={pq_w:.4f}", flush=True)
        if pq_w > best_pq:
            best_pq, best_cfg = pq_w, (float(tf), float(tw), float(apq))
            best_pw_map = {w: float(det_w[w][0]) for w in b11_wids if det_w.get(w) is not None}
    print(f"  [{label}] Selected {best_cfg} on b11 OOF (PQ={best_pq:.4f})", flush=True)
    return ranker, best_cfg, best_pq, best_pw_map


_P4B_EVAL_CTX: dict[str, Any] = {}


def _collect_repro_metadata() -> dict[str, Any]:
    git_commit = "unknown"
    repo_root = Path(__file__).resolve().parents[1]
    info_p = repo_root / "REPO_INFO.json"
    if info_p.is_file():
        try:
            git_commit = str(json.loads(info_p.read_text(encoding="utf-8")).get("git_commit", "unknown"))
        except Exception:
            pass
    if git_commit == "unknown":
        try:
            r = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
            if r.returncode == 0 and r.stdout.strip():
                git_commit = r.stdout.strip()
        except Exception:
            pass
    pkgs: dict[str, str] = {}
    for mod_name in ("numpy", "scipy", "sklearn", "torch", "timm", "lightgbm", "cv2", "ortools", "pandas"):
        try:
            mod = __import__(mod_name)
            pkgs[mod_name] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            pkgs[mod_name] = "missing"
    return {
        "seed": int(SEED),
        "git_commit": git_commit,
        "python": sys.version.split()[0],
        "packages": pkgs,
    }


def _clip_curve_has_jump(parts: list[np.ndarray], ya: float, yb: float) -> bool:
    for arr in parts:
        if len(arr) < 2:
            continue
        p0, p1 = arr[:-1], arr[1:]
        in_y = (np.maximum(p0[:, 1], p1[:, 1]) >= ya) & (np.minimum(p0[:, 1], p1[:, 1]) <= yb)
        if not np.any(in_y):
            continue
        dx = np.abs(p1[in_y, 0] - p0[in_y, 0])
        dy = np.abs(p1[in_y, 1] - p0[in_y, 1])
        if np.any((dx >= 150.0) & (dy <= 35.0)):
            return True
    return False


def _audit_jump_windows_for_well(
    gt_curves_raw: Any,
    zone_raw: Any,
    pred_curves_map: dict[str, list],
) -> dict[str, Any]:
    """Measure per-window Curve-PQ & missed jump-GTs on windows containing wrap-around jumps (|dx|>=150, |dy|<=35)."""
    gt_raw = json.loads(gt_curves_raw) if isinstance(gt_curves_raw, str) else gt_curves_raw
    z_raw = json.loads(zone_raw) if isinstance(zone_raw, str) else zone_raw
    gt_parsed = _parse_curves(gt_raw, ValueError, "gt") if gt_raw else []
    gt_parts = _Parts(gt_parsed)
    zone_arr = _parse_zone(z_raw)
    if len(zone_arr) == 0 or not gt_parsed:
        return {}

    pred_parts_map = {
        sk: _Parts(_parse_curves(pred_curves_map[sk], ValueError, sk)) if pred_curves_map.get(sk) else _Parts([])
        for sk in pred_curves_map
    }
    k_min = int(math.floor(float(zone_arr[:, 1].min()) / float(WINDOW)))
    k_max = int(math.floor(max(0.0, float(zone_arr[:, 3].max()) - 1e-6) / float(WINDOW)))

    stats: dict[str, dict[str, list[float]]] = {
        sk: {"jump_pqs": [], "no_jump_pqs": [], "jump_gt": 0.0, "jump_gt_matched": 0.0}
        for sk in pred_curves_map
    }
    for k in range(k_min, k_max + 1):
        ya, yb = k * WINDOW, (k + 1) * WINDOW
        zc = zone_arr[(zone_arr[:, 3] >= ya) & (zone_arr[:, 1] <= yb)].copy()
        if len(zc) == 0:
            continue
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], yb)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        gt_win = gt_parts.window(zc)
        if not gt_win:
            continue
        # Match exact order of gt_parts.window(zc): check which parsed GT curves survived clipping
        cand_g = np.flatnonzero((gt_parts.ymax >= zc[:, 1].min()) & (gt_parts.ymin <= zc[:, 3].max()))
        gt_is_jump: list[bool] = []
        for idx_g in cand_g.tolist():
            if _prepare_sampled([gt_parts.curves[idx_g]], zc) is not None:
                gt_is_jump.append(_clip_curve_has_jump(gt_parsed[idx_g], float(ya) - 2.0, float(yb) + 2.0))
        if len(gt_is_jump) != len(gt_win):
            gt_is_jump = [False] * len(gt_win)
        win_has_jump = any(gt_is_jump)
        n_j_gt = int(sum(gt_is_jump))

        for sk, p_parts in pred_parts_map.items():
            p_win = p_parts.window(zc)
            n_g = len(gt_win)
            n_p = len(p_win)
            n_pairs = 0
            j_matched = 0
            if n_p > 0:
                F = np.zeros((n_g, n_p), dtype=np.float64)
                for ig, gw in enumerate(gt_win):
                    for ip, pw in enumerate(p_win):
                        F[ig, ip] = _pair_f(gw, pw)
                r_i, c_i = linear_sum_assignment(-F)
                for rr, cc in zip(r_i.tolist(), c_i.tolist()):
                    if F[rr, cc] >= PAIR_F_MIN:
                        n_pairs += 1
                        if gt_is_jump[rr]:
                            j_matched += 1
            wpq = float(n_pairs) / (0.5 * float(n_g + n_p)) if (n_g + n_p) > 0 else 1.0
            if win_has_jump:
                stats[sk]["jump_pqs"].append(wpq)
                stats[sk]["jump_gt"] += float(n_j_gt)
                stats[sk]["jump_gt_matched"] += float(j_matched)
            else:
                stats[sk]["no_jump_pqs"].append(wpq)
    return stats


def _init_p4b_eval_worker(models_pkl_path: str, metric_dir: str) -> None:
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import importlib
    metric_mod = importlib.import_module("metric")
    _P4B_EVAL_CTX.clear()
    with open(models_pkl_path, "rb") as f:
        _P4B_EVAL_CTX.update(pickle.load(f))
    _P4B_EVAL_CTX["metric_mod"] = metric_mod


def _eval_b12_p4b_worker(item: tuple) -> dict[str, Any]:
    wid, img_p, gt_c, gt_z, p_paths = item
    img = None
    maps: dict[str, np.ndarray] = {}
    try:
        maps = _load_and_unlink_5maps(p_paths)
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

        ctx = _P4B_EVAL_CTX
        metric_mod = ctx["metric_mod"]
        linker = ctx["linker"]
        tau_edge = float(ctx["tau_edge"])

        ext = _extract_graph_and_c4b_tracks(img, maps)
        graph = ext["graph"]
        cand_edges = ext["cand_edges"]
        c10_tracks = ext["c10_tracks"]
        ens_tracks = ext["ens_tracks"]

        stages_curves: dict[str, list] = {}
        timings_ms: dict[str, float] = {}

        t0 = time.perf_counter()
        c_d2 = format_curves_at_conf(ext["sc_c10"], 0.68, linear_rank=True)
        c_d2, _ = slice_and_pack_window_slots(c_d2, eps_y=0.6, round_decimals=0) if c_d2 else ([], 0)
        stages_curves["P4B_0_d2_c10_ref"] = c_d2
        timings_ms["P4B_0_d2_c10_ref"] = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        c_d4 = format_curves_at_conf(ext["sc_ens"], 0.74, linear_rank=True)
        c_d4, _ = slice_and_pack_window_slots(c_d4, eps_y=0.6, round_decimals=0) if c_d4 else ([], 0)
        stages_curves["P4B_1_d4_ens_ref"] = c_d4
        timings_ms["P4B_1_d4_ens_ref"] = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        ep = linker.predict_proba(ext["X_edge"])
        tr_k2 = solve_dag_mcf_tracks(graph, cand_edges, ep, tau_edge=tau_edge, enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0)
        c_k2, _ = slice_and_pack_window_slots([t["poly"] for t in tr_k2], eps_y=0.6, round_decimals=0) if tr_k2 else ([], 0)
        stages_curves["P4B_2_mcf_k2"] = c_k2
        timings_ms["P4B_2_mcf_k2"] = (time.perf_counter() - t2) * 1000.0

        tf3, tw3, apq3 = ctx["c10_cfg"]
        t3 = time.perf_counter()
        c_c10r = ctx["ranker_c10"].predict_and_pack_curves(c10_tracks, img_w=W, tau_win=tw3, tau_first=tf3, alpha_pq=apq3, round_decimals=0)
        stages_curves["P4B_3_c10_rank2r"] = c_c10r
        timings_ms["P4B_3_c10_rank2r"] = (time.perf_counter() - t3) * 1000.0

        tf4, tw4, apq4 = ctx["dual_cfg"]
        t4 = time.perf_counter()
        c_dual = ctx["ranker_dual"].predict_and_pack_curves(c10_tracks + ens_tracks, img_w=W, tau_win=tw4, tau_first=tf4, alpha_pq=apq4, round_decimals=0)
        stages_curves["P4B_4_c4b_dual_rank2r"] = c_dual
        timings_ms["P4B_4_c4b_dual_rank2r"] = (time.perf_counter() - t4) * 1000.0

        tf5, tw5, apq5 = ctx["union_cfg"]
        t5 = time.perf_counter()
        c_un = ctx["ranker_union"].predict_and_pack_curves(tr_k2 + c10_tracks + ens_tracks, img_w=W, tau_win=tw5, tau_first=tf5, alpha_pq=apq5, round_decimals=0)
        stages_curves["P4B_5_full_union_rank2r"] = c_un
        timings_ms["P4B_5_full_union_rank2r"] = (time.perf_counter() - t5) * 1000.0

        scores = {sk: _score_one(sol_1, wid, stages_curves[sk], metric_mod) for sk in STAGE_ORDER}
        n_curves = {sk: len(stages_curves[sk]) for sk in STAGE_ORDER}
        jump_audit = _audit_jump_windows_for_well(
            gt_c, gt_z if z_ok else sol_1["zone"].iloc[0],
            {sk: stages_curves[sk] for sk in ("P4B_1_d4_ens_ref", "P4B_5_full_union_rank2r")},
        )
        return {"wid": wid, "scores": scores, "timings_ms": timings_ms, "n_curves": n_curves, "jump_audit": jump_audit}
    finally:
        maps.clear()
        if img is not None:
            del img
        gc.collect()


def _pick_fast_scratch_dir(sub_name: str, fallback_dir: str) -> str:
    if Path("/dev/shm").is_dir():
        try:
            if shutil.disk_usage("/dev/shm").free >= 20 * (1024 ** 3):
                return f"/dev/shm/{sub_name}"
        except OSError:
            pass
    return fallback_dir


def run_phase4b(
    out_dir: str | Path = "/kaggle/working",
    data_root: str | Path = "/kaggle/input",
    v1_weights: str | Path | None = None,
    v2_weights: str | Path | None = None,
    tmp_prob_dir: str | Path = TMP_PROB_DIR,
    cpu_workers: int = 2,
    max_inflight: int = 3,
    tile_batch: int = TILE_BATCH,
    n_b11_limit: int = N_B11_TRAIN,
    b12_limit: int = 0,
    skip_sha_check: bool = False,
) -> dict[str, Any]:
    import torch

    t_global = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    data_root_str = str(data_root)
    if str(tmp_prob_dir) == TMP_PROB_DIR:
        tmp_prob_str = _pick_fast_scratch_dir("_p4b_prob", "/tmp/_p4b_prob")
    else:
        tmp_prob_str = str(tmp_prob_dir)
    b11_cache_dir = _pick_fast_scratch_dir(
        "_p4b_b11_cache",
        "/tmp/_p4b_b11_cache" if str(out_p) == "/kaggle/working" else str(out_p / "_b11_cache"),
    )
    shutil.rmtree(b11_cache_dir, ignore_errors=True)
    shutil.rmtree(tmp_prob_str, ignore_errors=True)

    try:
        import lightgbm  # noqa: F401
        lgb_backend = "lightgbm"
    except Exception:
        lgb_backend = "sklearn.HistGradientBoosting"
    try:
        from ortools.graph.python import min_cost_flow as _  # noqa: F401
        mcf_backend = "ortools.SimpleMinCostFlow"
    except Exception:
        mcf_backend = "scipy.HiGHS"
    print(f"Backends: GBDT={lgb_backend} | MCF={mcf_backend} | scratch={tmp_prob_str}", flush=True)

    metric_dir = _prepare_metric_dir(data_root_str)
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric

    has_cuda = bool(torch.cuda.is_available())
    has_tpu = (not has_cuda) and _has_tpu_env()
    high_cpu = (not has_cuda) and (not has_tpu) and ((os.cpu_count() or 1) >= 16)
    use_chunked_tpu_or_cpu = has_tpu or high_cpu

    v1_path = Path(v1_weights) if v1_weights else Path(find("resnet34d_b01_b10_ema.pt", data_root_str))
    v1_sha = sha256_file(v1_path)
    if not skip_sha_check:
        assert v1_sha.startswith(EXPECTED_V1_SHA_PREFIX), f"v1 SHA mismatch: {v1_sha}"

    v2_path = Path(v2_weights) if v2_weights else Path(find("convnext_tiny_v2_b01_b10_ema.pt", data_root_str))
    v2_sha = sha256_file(v2_path)
    if not skip_sha_check:
        assert v2_sha.startswith(EXPECTED_V2_SHA_PREFIX), f"v2 SHA mismatch: {v2_sha}"

    devices: list[str] = []
    v1_nets: list[Any] = []
    v2_nets: list[Any] = []
    if not use_chunked_tpu_or_cpu:
        if has_cuda:
            torch.backends.cudnn.benchmark = True
            devices = [f"cuda:{i}" for i in range(max(1, torch.cuda.device_count()))]
        else:
            devices = ["cpu"]
        ck1 = torch.load(v1_path, map_location="cpu", weights_only=False)
        base_v1 = build_resnet34d_unet(pretrained=False)
        base_v1.load_state_dict(ck1["model"] if (isinstance(ck1, dict) and "model" in ck1) else ck1)
        base_v1.eval()
        v1_nets = [copy.deepcopy(base_v1).to(d).eval() for d in devices]
        del base_v1, ck1

        ck2 = torch.load(v2_path, map_location="cpu", weights_only=False)
        base_v2 = build_convnext_v2_unet(pretrained=False)
        base_v2.load_state_dict(ck2["model"] if (isinstance(ck2, dict) and "model" in ck2) else ck2)
        base_v2.eval()
        v2_nets = [copy.deepcopy(base_v2).to(d).eval() for d in devices]
        del base_v2, ck2
        gc.collect()
    else:
        devices = ["tpu_xla" if has_tpu else f"cpu_pool({os.cpu_count()})"]

    b11_csv = find("train_curves_b11.csv", data_root_str)
    b11_imgs = find("train_images_b11", data_root_str)
    b12_csv = find("train_curves_b12.csv", data_root_str)
    b12_imgs = find("train_images_b12", data_root_str)

    b11_full = pd.read_csv(b11_csv, dtype={"id": str})
    b11_full["Usage"] = "Public"
    b11_sub = b11_full.sample(min(int(n_b11_limit), len(b11_full)), random_state=SEED).reset_index(drop=True)

    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    sol_full["Usage"] = "Public"
    assert set(b11_full["id"].astype(str)).isdisjoint(set(sol_full["id"].astype(str))), "b11/b12 overlap!"
    seen80, fresh200, dev280, holdout135 = split_b12_cohorts(sol_full, seed=SEED)
    if int(b12_limit) == 0:
        assert len(holdout135) == 135, f"Expected holdout135=135 locked, got {len(holdout135)}"
    else:
        dev280 = dev280.head(int(b12_limit)).reset_index(drop=True)

    b11_rows = sort_rows_lpt([(str(r.id), os.path.join(b11_imgs, f"{r.id}.tif"), r.curves, r.zone) for r in b11_sub.itertuples(index=False)])
    print(
        f"Phase 4b-1 Step 1/4: v1={v1_sha[:12]} v2={v2_sha[:12]} across {devices} | "
        f"b11={len(b11_rows)} wells | batch={tile_batch}, cpu={cpu_workers}, inflight={max_inflight}",
        flush=True,
    )

    if use_chunked_tpu_or_cpu:
        b11_items = _run_chunked_tpu_or_multicpu_pipeline(
            b11_rows, str(v1_path), str(v2_path), tmp_prob_str,
            worker_fn=_b11_p4b_extract_worker, worker_extra_args=(b11_cache_dir,),
            max_wall_s=MAX_B11_S, min_done_before_guard=min(100, len(b11_rows)), log_every=25, label="b11_5maps",
        )
    else:
        b11_items = _run_dual_gpu_pipeline(
            b11_rows, devices, v1_nets, v2_nets, tmp_prob_str,
            n_cpu=cpu_workers, inflight_lim=max_inflight, batch_sz=tile_batch,
            worker_fn=_b11_p4b_extract_worker, worker_extra_args=(b11_cache_dir,),
            max_wall_s=MAX_B11_S, min_done_before_guard=min(100, len(b11_rows)), log_every=25, label="b11_5maps",
        )

    used_wids = {it["wid"] for it in b11_items}
    b11_used_df = b11_sub[b11_sub["id"].astype(str).isin(used_wids)].reset_index(drop=True)
    X_blocks = [it["X_edge"] for it in b11_items if len(it["X_edge"]) > 0]
    y_blocks = [it["y_edge"] for it in b11_items if len(it["y_edge"]) > 0]
    g_blocks = [np.full(len(it["y_edge"]), it["wid"]) for it in b11_items if len(it["y_edge"]) > 0]
    X_all = np.vstack(X_blocks).astype(np.float32) if X_blocks else np.zeros((0, len(EDGE_FEATURE_NAMES)), dtype=np.float32)
    y_all = np.concatenate(y_blocks) if y_blocks else np.zeros(0, dtype=np.int32)
    g_all = np.concatenate(g_blocks) if g_blocks else np.zeros(0, dtype=object)

    print(f"Step 2/4: Training 5-fold GroupKFold EdgeLinkerGBDT on b11 (wells={len(b11_used_df)}, edges={len(y_all)}, pos={int(y_all.sum())})...", flush=True)
    linker = EdgeLinkerGBDT(seed=SEED)
    oof_edge_p = linker.fit_oof(X_all, y_all, g_all, n_splits=5)
    linker.set_single_thread_inference()
    oof_auc = float(roc_auc_score(y_all, oof_edge_p)) if len(np.unique(y_all)) > 1 else 0.5
    print(f"  EdgeLinker b11 OOF ROC-AUC = {oof_auc:.4f}", flush=True)

    ep_by_wid: dict[str, np.ndarray] = {}
    off = 0
    for it in b11_items:
        m = len(it["X_edge"])
        ep_by_wid[it["wid"]] = oof_edge_p[off:off + m]
        off += m

    sweep_df = b11_used_df.head(min(48, len(b11_used_df))).copy()
    best_tau_edge, best_te_pq = 0.45, -1.0
    print(f"  Sweeping tau_edge strictly on b11 OOF ({len(sweep_df)} wells)...", flush=True)
    for tau_e in (0.35, 0.45, 0.55):
        preds_sw = []
        for w in sweep_df["id"].astype(str):
            with open(os.path.join(b11_cache_dir, f"{w}.pkl"), "rb") as f:
                rec = pickle.load(f)
            trs = solve_dag_mcf_tracks(rec["graph"], rec["cand_edges"], ep_by_wid[w], tau_edge=tau_e, enable_k2=True, backend="auto", min_track_len=80.0)
            cs, _ = slice_and_pack_window_slots([t["poly"] for t in trs], eps_y=0.6, round_decimals=0) if trs else ([], 0)
            preds_sw.append(_format_curves_json(cs))
        sub_sw = pd.DataFrame({"id": sweep_df["id"], "curves": preds_sw})
        det_sw = metric.score_per_well(sweep_df, sub_sw, "id", details=True, n_jobs=min(16, os.cpu_count() or 1))
        pq_sw = float(np.mean([v[0] for v in det_sw.values() if v is not None]))
        print(f"    tau_edge={tau_e:.2f} -> b11_oof_{len(sweep_df)} PQ = {pq_sw:.4f}", flush=True)
        if pq_sw > best_te_pq:
            best_te_pq, best_tau_edge = pq_sw, float(tau_e)
    print(f"  Selected tau_edge = {best_tau_edge:.2f} (on b11 OOF)", flush=True)

    print(f"Step 3/4: Solving b11 OOF MCF (k=2) & fitting 3 2-Round Rankers ({len(b11_items)} wells)...", flush=True)
    mcf_tasks = [(it["wid"], os.path.join(b11_cache_dir, f"{it['wid']}.pkl"), ep_by_wid[it["wid"]], best_tau_edge) for it in b11_items]
    mcf_k2_preds: dict[str, str] = {}
    wr_c10, wr_dual, wr_union = [], [], []
    n_step3 = min(16, max(1, (os.cpu_count() or 2) // 4)) if use_chunked_tpu_or_cpu else min(3, max(1, cpu_workers))
    with mp.get_context("spawn").Pool(processes=n_step3, maxtasksperchild=12) as pool:
        for res in pool.imap(_mcf_p4b_track_worker, mcf_tasks):
            mcf_k2_preds[res["wid"]] = res["mcf_k2_json"]
            wr_c10.extend(res["wr_c10"])
            wr_dual.extend(res["wr_dual"])
            wr_union.extend(res["wr_union"])

    shutil.rmtree(b11_cache_dir, ignore_errors=True)
    del b11_items, X_all, y_all, g_all, ep_by_wid, mcf_tasks, X_blocks, y_blocks, g_blocks, sweep_df
    gc.collect()

    b11_wids = [str(w) for w in b11_used_df["id"]]
    sub_mcf_oof = pd.DataFrame({"id": b11_wids, "curves": [mcf_k2_preds.get(w, "[]") for w in b11_wids]})
    det_mcf_oof = metric.score_per_well(b11_used_df, sub_mcf_oof, "id", details=True, n_jobs=min(16, os.cpu_count() or 1))
    pq_mcf_k2_oof = float(np.mean([v[0] for v in det_mcf_oof.values() if v is not None])) if det_mcf_oof else 0.0
    pw_mcf_oof = {w: float(det_mcf_oof[w][0]) for w in b11_wids if det_mcf_oof.get(w) is not None}
    print(f"  [MCF_k2] Full b11 OOF (n={len(b11_wids)}): metric PQ={pq_mcf_k2_oof:.4f}", flush=True)
    del mcf_k2_preds, sub_mcf_oof, det_mcf_oof

    ranker_c10, c10_cfg, pq_c10_oof, pw_c10_oof = _tune_ranker_oof("C10_Rank2R", wr_c10, b11_used_df, b11_wids, metric)
    del wr_c10
    gc.collect()

    ranker_dual, dual_cfg, pq_dual_oof, pw_dual_oof = _tune_ranker_oof("Dual_Rank2R", wr_dual, b11_used_df, b11_wids, metric)
    del wr_dual
    gc.collect()

    ranker_union, union_cfg, pq_union_oof, pw_union_oof = _tune_ranker_oof("Union_Rank2R", wr_union, b11_used_df, b11_wids, metric)
    del wr_union
    gc.collect()

    oof_pw_by_stage = {
        "P4B_2_mcf_k2": pw_mcf_oof,
        "P4B_3_c10_rank2r": pw_c10_oof,
        "P4B_4_c4b_dual_rank2r": pw_dual_oof,
        "P4B_5_full_union_rank2r": pw_union_oof,
    }
    oof_pqs_map = {
        "P4B_2_mcf_k2": pq_mcf_k2_oof,
        "P4B_3_c10_rank2r": pq_c10_oof,
        "P4B_4_c4b_dual_rank2r": pq_dual_oof,
        "P4B_5_full_union_rank2r": pq_union_oof,
        "mcf_k2": pq_mcf_k2_oof,
        "c10_rank2r": pq_c10_oof,
        "dual_rank2r": pq_dual_oof,
        "union_rank2r": pq_union_oof,
    }
    best_raw_oof_stage = max(
        CAND_SIMPLICITY_ORDER,
        key=lambda sk: (round(float(oof_pqs_map[sk]), 6), -CAND_SIMPLICITY_ORDER.index(sk)),
    )
    rng_oof = np.random.default_rng(SEED)
    best_pw = oof_pw_by_stage[best_raw_oof_stage]

    def _b11_marg_se(pw_map: dict[str, float]) -> float:
        vals = np.array([pw_map[w] for w in b11_wids if w in pw_map], dtype=np.float64)
        if len(vals) < 2:
            return 0.0
        bm = vals[rng_oof.integers(0, len(vals), size=(10_000, len(vals)))].mean(axis=1)
        return float(bm.std(ddof=1))

    best_marg_se = _b11_marg_se(best_pw)
    b11_oof_stats: dict[str, dict[str, Any]] = {}
    for comp_rank, sk in enumerate(CAND_SIMPLICITY_ORDER, start=1):
        pw_sk = oof_pw_by_stage[sk]
        m_se = _b11_marg_se(pw_sk)
        keys = [w for w in b11_wids if w in best_pw and w in pw_sk]
        if len(keys) >= 2:
            diffs = np.array([best_pw[w] - pw_sk[w] for w in keys], dtype=np.float64)
            diff_best = float(diffs.mean())
            bd = diffs[rng_oof.integers(0, len(keys), size=(10_000, len(keys)))].mean(axis=1)
            p_se = float(bd.std(ddof=1))
        else:
            diff_best, p_se = 0.0, 0.0
        within_paired = True if sk == best_raw_oof_stage else bool(diff_best <= max(1e-9, p_se))
        within_marg = True if sk == best_raw_oof_stage else bool(diff_best <= max(1e-9, best_marg_se))
        b11_oof_stats[sk] = {
            "complexity_rank": comp_rank,
            "pq": float(oof_pqs_map[sk]),
            "marginal_se": m_se,
            "diff_to_best": diff_best,
            "paired_se_vs_best": p_se,
            "within_1se_paired": within_paired,
            "within_1se_marginal": within_marg,
        }
    selected_1se_stage = next((sk for sk in CAND_SIMPLICITY_ORDER if b11_oof_stats[sk]["within_1se_paired"]), best_raw_oof_stage)
    best_b11_oof_stage = selected_1se_stage
    repro_meta = _collect_repro_metadata()

    models_pkl_path = out_p / "phase4b_trained_models.pkl"
    models_payload = {
        "linker": linker,
        "tau_edge": best_tau_edge,
        "ranker_c10": ranker_c10,
        "c10_cfg": c10_cfg,
        "ranker_dual": ranker_dual,
        "dual_cfg": dual_cfg,
        "ranker_union": ranker_union,
        "union_cfg": union_cfg,
        "v1_sha": v1_sha,
        "v2_sha": v2_sha,
        "edge_feature_names": EDGE_FEATURE_NAMES,
        "r1_feature_names": R1_FEATURE_NAMES,
        "r2_feature_names": R2_FEATURE_NAMES,
        "edge_oof_auc": oof_auc,
        "oof_pqs": oof_pqs_map,
        "b11_oof_stats": b11_oof_stats,
        "best_raw_oof_stage": best_raw_oof_stage,
        "selected_1se_stage": selected_1se_stage,
        "best_b11_oof_stage": best_b11_oof_stage,
        "repro": repro_meta,
        "n_b11_train": len(b11_used_df),
    }
    with open(models_pkl_path, "wb") as f:
        pickle.dump(models_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    del linker, ranker_c10, ranker_dual, ranker_union, models_payload
    gc.collect()
    print(f"Saved trained Phase 4b models -> {models_pkl_path}", flush=True)

    b12_rows = sort_rows_lpt([(str(r.id), os.path.join(b12_imgs, f"{r.id}.tif"), r.curves, r.zone) for r in dev280.itertuples(index=False)])
    print(f"Step 4/4: Evaluating 6 stages strictly [nested] on b12-dev280 ({len(b12_rows)} wells, holdout135 locked)...", flush=True)
    if use_chunked_tpu_or_cpu:
        b12_results = _run_chunked_tpu_or_multicpu_pipeline(
            b12_rows, str(v1_path), str(v2_path), tmp_prob_str,
            worker_fn=_eval_b12_p4b_worker,
            worker_init=_init_p4b_eval_worker,
            worker_initargs=(str(models_pkl_path), metric_dir),
            max_wall_s=MAX_TOTAL_S - (time.time() - t_global) + 1e9 if int(b12_limit) > 0 else MAX_TOTAL_S - 600,
            min_done_before_guard=len(b12_rows),
            log_every=25,
            label="b12_dev280",
        )
    else:
        b12_results = _run_dual_gpu_pipeline(
            b12_rows, devices, v1_nets, v2_nets, tmp_prob_str,
            n_cpu=cpu_workers, inflight_lim=max_inflight, batch_sz=tile_batch,
            worker_fn=_eval_b12_p4b_worker,
            worker_init=_init_p4b_eval_worker,
            worker_initargs=(str(models_pkl_path), metric_dir),
            max_wall_s=MAX_TOTAL_S - (time.time() - t_global) + 1e9 if int(b12_limit) > 0 else MAX_TOTAL_S - 600,
            min_done_before_guard=len(b12_rows),
            log_every=25,
            label="b12_dev280",
        )

    by_wid = {r["wid"]: r for r in b12_results}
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

    cohorts = [
        ("dev280", "[b12-dev280-nested]", [str(w) for w in dev280["id"] if str(w) in by_wid]),
        ("seen80", "[b12-seen80-nested]", [str(w) for w in seen80["id"] if str(w) in by_wid]),
        ("fresh200", "[b12-fresh200-nested]", [str(w) for w in fresh200["id"] if str(w) in by_wid]),
    ]
    lines: list[str] = []
    summary: dict[str, Any] = {
        "gbdt_backend": lgb_backend,
        "mcf_backend": mcf_backend,
        "n_b11_train": len(b11_used_df),
        "edge_oof_auc": oof_auc,
        "tau_edge_oof": best_tau_edge,
        "oof_pqs": oof_pqs_map,
        "b11_oof_stats": b11_oof_stats,
        "best_raw_oof_stage": best_raw_oof_stage,
        "selected_1se_stage": selected_1se_stage,
        "best_b11_oof_stage": best_b11_oof_stage,
        "repro": repro_meta,
        "cfgs": {"c10": c10_cfg, "dual": dual_cfg, "union": union_cfg},
        "cohorts": {},
    }

    def emit(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    emit("=== PRE-REGISTERED SELECTION & DECISION RULES (2026-12-05, see DECISION_RULES.md) ===")
    emit("  - Selection: simplest stage in CAND_SIMPLICITY_ORDER within 1 paired SE of best on b11 OOF.")
    emit("  - Gate vs D4 (P4B_1_d4_ens_ref) on b12-dev280: >= +0.010 & P>0.95 -> 4b backbone (no new backbone);")
    emit("    +0.003..+0.010 & P>0.95 -> 4b + isolated v1 count head; < +0.003 or P<=0.95 -> keep D4 (+ 4b diversity);")
    emit("    Override: if jump_win_mean_pq < no_jump_win_mean_pq - 0.05 -> CPU jump-crossing fix first.")
    emit(
        f"\n=== PHASE 4B-1 (`b11` n={len(b11_used_df)} OOF GBDT={lgb_backend} + MCF={mcf_backend}) | "
        f"git={repro_meta['git_commit'][:12]} | v1={v1_sha[:8]} v2={v2_sha[:8]} | edge_auc={oof_auc:.4f} | "
        f"tau_edge={best_tau_edge:.2f} | best_raw_b11={best_raw_oof_stage} | 1SE_selected={selected_1se_stage} ==="
    )
    emit("b11_oof_stage            | rank | b11_oof_pq | marg_se | diff_to_best | paired_se_best | within_1se_paired | selected")
    emit("-" * 114)
    for sk in CAND_SIMPLICITY_ORDER:
        st_b = b11_oof_stats[sk]
        mark = "YES" if sk == selected_1se_stage else ""
        emit(
            f"{sk:24s} | {st_b['complexity_rank']:4d} | {st_b['pq']:10.4f} | {st_b['marginal_se']:7.4f} | "
            f"{st_b['diff_to_best']:12.4f} | {st_b['paired_se_vs_best']:14.4f} | "
            f"{str(st_b['within_1se_paired']):17s} | {mark}"
        )
    for coh_name, coh_tag, wids_c in cohorts:
        if not wids_c:
            continue
        emit(f"\n=== `Phase 4b-1` ON `{coh_name}` ({coh_tag}, `train_curves_b12.csv` / `curve_pq`, n={len(wids_c)}) ===")
        emit("stage                    | tag                   | curve_pq | boot_se | 95%_CI           | pairs/w | missed/w | spur/w | med_ms | med_nc")
        emit("-" * 136)
        pw_scores = {}
        coh_sum = {}
        for sk in STAGE_ORDER:
            pw = {w: (by_wid[w]["scores"][sk][0] if by_wid[w]["scores"].get(sk) is not None else None) for w in wids_c}
            pw_scores[sk] = pw
            arr = np.array([by_wid[w]["scores"][sk] for w in wids_c if by_wid[w]["scores"].get(sk) is not None], dtype=np.float64)
            m, se, lo, hi = _boot(arr[:, 0])
            ts = np.array([by_wid[w]["timings_ms"][sk] for w in wids_c], dtype=np.float64)
            ncs = np.array([by_wid[w]["n_curves"][sk] for w in wids_c], dtype=np.float64)
            coh_sum[sk] = {
                "pq": m, "se": se, "ci": [lo, hi],
                "pairs": float(arr[:, 1].mean()), "missed": float(arr[:, 2].mean()), "spur": float(arr[:, 3].mean()),
                "med_ms": float(np.median(ts)), "med_nc": float(np.median(ncs)),
            }
            emit(
                f"{sk:24s} | {coh_tag:21s} | {m:8.4f} | {se:7.4f} | [{lo:.4f}, {hi:.4f}] | "
                f"{arr[:,1].mean():7.2f} | {arr[:,2].mean():8.2f} | {arr[:,3].mean():6.2f} | {float(np.median(ts)):6.1f} | {float(np.median(ncs)):6.1f}"
            )
        emit(f"  Paired bootstrap deltas on `{coh_name}` vs `P4B_1_d4_ens_ref` (D4 reference):")
        for sk in STAGE_ORDER:
            if sk == "P4B_1_d4_ens_ref":
                continue
            _, rm, cm, d, se, lo, hi, pval = _paired(pw_scores["P4B_1_d4_ens_ref"], pw_scores[sk], wids_c)
            coh_sum[sk]["delta_vs_d4"] = {"delta": d, "se": se, "ci": [lo, hi], "p": pval}
            emit(f"    {sk:24s} vs D4: {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")
        emit(f"  Paired bootstrap deltas on `{coh_name}` vs `P4B_0_d2_c10_ref`:")
        for sk in STAGE_ORDER[1:]:
            _, rm, cm, d, se, lo, hi, pval = _paired(pw_scores["P4B_0_d2_c10_ref"], pw_scores[sk], wids_c)
            coh_sum[sk]["delta_vs_d2"] = {"delta": d, "se": se, "ci": [lo, hi], "p": pval}
            emit(f"    {sk:24s} vs D2: {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")
        _, rm, cm, d, se, lo, hi, pval = _paired(pw_scores["P4B_4_c4b_dual_rank2r"], pw_scores["P4B_5_full_union_rank2r"], wids_c)
        coh_sum["P4B_5_full_union_rank2r"]["delta_vs_dual"] = {"delta": d, "se": se, "ci": [lo, hi], "p": pval}
        emit(f"    P4B_5_full_union         vs Dual: {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")
        summary["cohorts"][coh_name] = coh_sum

    jump_sum: dict[str, Any] = {}
    for sk in ("P4B_1_d4_ens_ref", "P4B_5_full_union_rank2r"):
        j_pqs, nj_pqs, j_gt, j_mt = [], [], 0.0, 0.0
        for r in b12_results:
            st = (r.get("jump_audit") or {}).get(sk)
            if not st:
                continue
            j_pqs.extend(st.get("jump_pqs", []))
            nj_pqs.extend(st.get("no_jump_pqs", []))
            j_gt += float(st.get("jump_gt", 0.0))
            j_mt += float(st.get("jump_gt_matched", 0.0))
        jump_sum[sk] = {
            "n_jump_windows": len(j_pqs),
            "n_no_jump_windows": len(nj_pqs),
            "jump_win_mean_pq": float(np.mean(j_pqs)) if j_pqs else 0.0,
            "no_jump_win_mean_pq": float(np.mean(nj_pqs)) if nj_pqs else 0.0,
            "jump_gt_total": int(j_gt),
            "jump_gt_matched": int(j_mt),
            "jump_gt_recall": float(j_mt / max(1.0, j_gt)),
        }
    summary["jump_window_diagnostics"] = jump_sum
    emit("\n=== Jumping-Lines Window Diagnostic on dev280 (|dx|>=150, |dy|<=35) ===")
    for sk, jd in jump_sum.items():
        emit(
            f"  {sk:24s} | jump_wins={jd['n_jump_windows']} mean_pq={jd['jump_win_mean_pq']:.4f} | "
            f"no_jump_wins={jd['n_no_jump_windows']} mean_pq={jd['no_jump_win_mean_pq']:.4f} | "
            f"jump_GT_matched={jd['jump_gt_matched']}/{jd['jump_gt_total']} ({100.0 * jd['jump_gt_recall']:.1f}%)"
        )

    out_rep = out_p / "phase4b_dev280_report.txt"
    out_sum = out_p / "phase4b_dev280_summary.json"
    out_rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_sum.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {(time.time() - t_global) / 60:.1f} min -> {out_rep}", flush=True)
    return summary


def run_smoke_synthetic() -> None:
    """Offline end-to-end synthetic smoke test exercising all 4 steps on CPU."""
    try:
        import torch  # noqa: F401
        import timm  # noqa: F401
    except ImportError:
        import contextlib
        import types

        class _T:
            def __init__(self, arr: np.ndarray):
                self.arr = np.asarray(arr)

            @property
            def shape(self):
                return self.arr.shape

            @property
            def dtype(self):
                return self.arr.dtype

            def numpy(self):
                return self.arr

            def to(self, *args, **kwargs):
                return self

            def permute(self, *dims):
                return _T(np.transpose(self.arr, dims))

            def float(self):
                return _T(self.arr.astype(np.float32))

            def flip(self, dims):
                return _T(np.flip(self.arr, axis=dims))

            def cpu(self):
                return self

            def clone(self):
                return _T(self.arr.copy())

            def __truediv__(self, val):
                return _T(self.arr / (val.arr if isinstance(val, _T) else val))

            def __add__(self, other):
                return _T(self.arr + (other.arr if isinstance(other, _T) else other))

            def __mul__(self, other):
                return _T(self.arr * (other.arr if isinstance(other, _T) else other))

            def __rmul__(self, other):
                return _T((other.arr if isinstance(other, _T) else other) * self.arr)

            def __getitem__(self, item):
                return _T(self.arr[item])

            def __setitem__(self, key, val):
                self.arr[key] = val.arr if isinstance(val, _T) else val

        class _FakeNet:
            def __init__(self, out_ch: int):
                self.out_ch = out_ch

            def load_state_dict(self, sd):
                return None

            def eval(self):
                return self

            def to(self, dev):
                return self

            def state_dict(self):
                return {"out_ch": self.out_ch}

            def __call__(self, t: _T) -> _T:
                x = t.arr  # (B, 4, H, W)
                ink = 1.0 - x[:, :3].mean(axis=1)  # high on dark strokes
                c_logit = np.where(ink > 0.25, 3.5, -4.0).astype(np.float32)
                B, _, H, W = x.shape
                out = np.full((B, self.out_ch, H, W), -4.0, dtype=np.float32)
                out[:, 0] = c_logit
                if self.out_ch > 1:
                    out[:, 1] = c_logit
                if self.out_ch >= 5:
                    out[:, 4] = 3.0  # in_zone high
                return _T(out)

        fake_torch = types.ModuleType("torch")
        fake_torch.uint8 = np.uint8
        fake_torch.float16 = np.float16
        fake_torch.float32 = np.float32
        fake_torch.bfloat16 = np.float32
        fake_torch.from_numpy = lambda arr: _T(arr)
        fake_torch.empty = lambda shape, dtype=np.uint8, pin_memory=False: _T(np.empty(shape, dtype=dtype))
        fake_torch.stack = lambda seq, dim=0: _T(np.stack([s.arr for s in seq], axis=dim))
        fake_torch.autocast = lambda *a, **kw: contextlib.nullcontext()
        fake_torch.inference_mode = lambda: contextlib.nullcontext()
        fake_torch.save = lambda obj, p: open(p, "wb").write(pickle.dumps(obj))
        fake_torch.load = lambda p, **kw: pickle.load(open(p, "rb"))
        fake_cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0, empty_cache=lambda: None)
        fake_torch.cuda = fake_cuda
        fake_torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(benchmark=False))

        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Module = object
        fake_F = types.ModuleType("torch.nn.functional")
        fake_timm = types.ModuleType("timm")
        fake_timm.create_model = lambda backbone, **kw: types.SimpleNamespace(feature_info=types.SimpleNamespace(channels=lambda: [32, 64, 128, 256]))

        sys.modules["torch"] = fake_torch
        sys.modules["torch.nn"] = fake_nn
        sys.modules["torch.nn.functional"] = fake_F
        sys.modules["timm"] = fake_timm

        global build_resnet34d_unet, build_convnext_v2_unet
        build_resnet34d_unet = lambda pretrained=False: _FakeNet(4)
        build_convnext_v2_unet = lambda pretrained=False: _FakeNet(V2_OUT_CHANNELS)

    import torch

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        data_p = td_p / "data"
        out_p = td_p / "out"
        for sub in ("train_images_b11", "train_images_b12"):
            (data_p / sub).mkdir(parents=True, exist_ok=True)

        curve_pq_src = Path("/Users/adampipal/rogii/src/curve_pq.py")
        if curve_pq_src.is_file():
            shutil.copy2(curve_pq_src, data_p / "metric.py")
        else:
            raise FileNotFoundError("src/curve_pq.py required for local synthetic smoke test")

        w1_p = td_p / "v1_smoke.pt"
        w2_p = td_p / "v2_smoke.pt"
        torch.save({"model": build_resnet34d_unet(pretrained=False).state_dict(), "is_ema": True}, w1_p)
        torch.save({"model": build_convnext_v2_unet(pretrained=False).state_dict(), "is_ema": True}, w2_p)

        def _make_well(split_dir: Path, wid: str):
            H, W = 384, 320
            img = np.full((H, W, 3), 250, dtype=np.uint8)
            ys = np.linspace(30.0, 340.0, 220)
            c1 = np.column_stack([110.0 + 40.0 * np.sin((ys - 30.0) / 80.0), ys])
            c2 = np.column_stack([210.0 - 40.0 * np.sin((ys - 30.0) / 80.0), ys])
            for arr, col in ((c1, (20, 20, 220)), (c2, (220, 20, 20))):
                pts_i = np.rint(arr).astype(np.int32)
                for p0, p1 in zip(pts_i[:-1], pts_i[1:]):
                    cv2.line(img, tuple(p0), tuple(p1), col, 2)
            Image.fromarray(img).save(split_dir / f"{wid}.tif")
            return wid, json.dumps([np.rint(c1).astype(int).tolist(), np.rint(c2).astype(int).tolist()]), json.dumps([[0, 0, W, H]])

        b11_rows = [_make_well(data_p / "train_images_b11", f"sb11_{i}") for i in range(3)]
        b12_rows = [_make_well(data_p / "train_images_b12", f"sb12_{i}") for i in range(2)]
        pd.DataFrame(b11_rows, columns=["id", "curves", "zone"]).to_csv(data_p / "train_curves_b11.csv", index=False)
        pd.DataFrame(b12_rows, columns=["id", "curves", "zone"]).to_csv(data_p / "train_curves_b12.csv", index=False)

        summary = run_phase4b(
            out_dir=out_p,
            data_root=data_p,
            v1_weights=w1_p,
            v2_weights=w2_p,
            tmp_prob_dir=td_p / "tmp_prob",
            cpu_workers=1,
            max_inflight=1,
            tile_batch=2,
            n_b11_limit=3,
            b12_limit=2,
            skip_sha_check=True,
        )
        assert (out_p / "phase4b_trained_models.pkl").is_file()
        assert (out_p / "phase4b_dev280_report.txt").is_file()
        assert (out_p / "phase4b_dev280_summary.json").is_file()
        assert set(summary["cohorts"]["dev280"].keys()) == set(STAGE_ORDER)
        assert summary["cohorts"]["dev280"]["P4B_5_full_union_rank2r"]["pq"] > 0.70, summary["cohorts"]["dev280"]
        print("PHASE4B_SMOKE_SYNTHETIC_OK!", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Kaggle 2x T4 Phase 4b-1 pipeline")
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--out-dir", default="/kaggle/working")
    ap.add_argument("--v1-weights", default=None)
    ap.add_argument("--v2-weights", default=None)
    ap.add_argument("--tmp-dir", default=TMP_PROB_DIR)
    ap.add_argument("--cpu-workers", type=int, default=2)
    ap.add_argument("--max-inflight", type=int, default=3)
    ap.add_argument("--tile-batch", type=int, default=TILE_BATCH)
    ap.add_argument("--n-b11", type=int, default=N_B11_TRAIN)
    ap.add_argument("--b12-limit", type=int, default=0)
    ap.add_argument("--smoke-synthetic", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.smoke_synthetic:
        run_smoke_synthetic()
        return
    run_phase4b(
        out_dir=args.out_dir,
        data_root=args.data_root,
        v1_weights=args.v1_weights,
        v2_weights=args.v2_weights,
        tmp_prob_dir=args.tmp_dir,
        cpu_workers=args.cpu_workers,
        max_inflight=args.max_inflight,
        tile_batch=args.tile_batch,
        n_b11_limit=args.n_b11,
        b12_limit=args.b12_limit,
        skip_sha_check=False,
    )


if __name__ == "__main__":
    main()
