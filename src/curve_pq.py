"""Curve-PQ local evaluation module mirroring official metric.py + native Rust kernel.

If an unmodified official `metric.py` is placed in the repository root or `data/metric.py`,
`crosscheck.py` verifies exact numerical agreement against this module.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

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
