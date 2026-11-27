# Strictly Frozen Reeb v7 (`stem1200 + widegap`) Verification on All 355 Unseen `b12` Wells vs Official Baseline
# Holds out the exact 60 dev wells (`sample(60, random_state=0)`) and evaluates on the remaining 355 `b12` wells (`[b12-oracle-unseen355]`).
from __future__ import annotations

from collections import deque
import gc
import json
import multiprocessing as mp
import os
import sys
import time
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

MIN_LINK = 20
MIN_TRACK = 100
GAP_MAX = 1500
COL_MAX = 110
MAX_CURVES = 300
MAX_POINTS = 4_800_000
INF = 1e6

V7_REEB_KW = dict(
    max_stem_h=1200,
    max_super_zone_h=1500,
    max_hops=8,
    max_super_deg=28,
    enable_residual_caps=True,
    min_track_len=120.0,
    gap_max=2500.0,
    gap_dx_base=20.0,
    gap_dx_slope=0.08,
)


def find(name, root="/kaggle/input"):
    for dp, dns, fns in os.walk(root):
        if name in dns or name in fns:
            return os.path.join(dp, name)
    raise FileNotFoundError(name)


def bootstrap_mean(per_well, n_boot=10_000, seed=2026):
    vals = np.array([v for _, v in sorted(per_well.items()) if v is not None], dtype=np.float64)
    n = len(vals)
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": n, "mean": float(vals.mean()), "se": float(means.std(ddof=1)), "lo": float(lo), "hi": float(hi)}


def paired_bootstrap(ref_pw, cand_pw, n_boot=10_000, seed=2026):
    keys = sorted(k for k, v in ref_pw.items() if v is not None and cand_pw.get(k) is not None)
    ref = np.array([ref_pw[k] for k in keys], dtype=np.float64)
    cand = np.array([cand_pw[k] for k in keys], dtype=np.float64)
    diffs = cand - ref
    rng = np.random.default_rng(seed)
    bd = diffs[rng.integers(0, len(keys), size=(n_boot, len(keys)))].mean(axis=1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    return {
        "n": len(keys),
        "ref": float(ref.mean()),
        "cand": float(cand.mean()),
        "delta": float(diffs.mean()),
        "se": float(bd.std(ddof=1)),
        "lo": float(lo),
        "hi": float(hi),
        "p": float((bd > 0.0).mean()),
        "wins": int((diffs > 1e-9).sum()),
        "ties": int((np.abs(diffs) <= 1e-9).sum()),
        "losses": int((diffs < -1e-9).sum()),
    }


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


def safe_curves_json(curves):
    capped = [c for c in (cap_part_length(poly) for poly in curves) if len(c) >= 2]
    return json.dumps(capped[:MAX_CURVES], separators=(",", ":"))


# --- Official Competition Baseline Reference (`baseline_from_mask`) ---

def baseline_from_mask(mask: np.ndarray, image: np.ndarray | None = None) -> list:
    H, W = mask.shape
    fg = mask > 0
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


# --- Embedded Strictly Frozen Reeb v7 (`src/tracker_reeb.py`, `stub_h=3`, NO `skeletonize`) ---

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


def curves_from_mask_reeb(
    mask: np.ndarray,
    image: np.ndarray | None = None,
    absorb_h: int = 8,
    stub_h: int = 3,
    max_stem_h: int = 1200,
    max_super_zone_h: int = 1500,
    max_hops: int = 8,
    max_super_deg: int = 28,
    enable_residual_caps: bool = True,
    vel_win: int = 8,
    max_zone_cost: float = 12.0,
    min_track_len: float = 120.0,
    gap_max: float = 2500.0,
    gap_dx_base: float = 20.0,
    gap_dx_slope: float = 0.08,
    col_max: float = 110.0,
    dp_tol: float = 1.0,
    return_stats: dict | None = None,
) -> list:
    fg = mask > 0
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
        a_id = len(arcs)
        arcs.append({
            "pts": pts, "arc": _arc_length(pts),
            "vx_top": vx_t, "vx_bot": vx_b,
            "ang_top": float(np.arctan(vx_t)), "ang_bot": float(np.arctan(vx_b)),
            "col_top": col_t, "col_bot": col_b, "col_all": col_a,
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
            "head_arc": seq[0], "tail_arc": seq[-1],
        })
        arc_to_sc[seq[0]] = sc_idx; arc_to_sc[seq[-1]] = sc_idx

    merged_alive = [True] * len(super_curves)
    caps_merged = 0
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
        c0["head_arc"] = new_head; c0["tail_arc"] = new_tail
        arc_to_sc[new_head] = s0; arc_to_sc[new_tail] = s0
        merged_alive[s1] = False
        caps_merged += 1

    active_sc = [sc for idx, sc in enumerate(super_curves) if merged_alive[idx]]
    n_sc = len(active_sc)
    if return_stats is not None:
        return_stats.update({
            "n_zones": int(n_zones),
            "n_arcs": int(len(arcs)),
            "n_matched": int(len(next_arc)),
            "n_unmatched_in": int(sum(1 for z in range(n_zones) for a in zone_in.get(z, []) if a not in next_arc)),
            "n_unmatched_out": int(sum(1 for z in range(n_zones) for b in zone_out.get(z, []) if b not in prev_arc)),
            "n_caps_cand": int(len(same_side_caps)),
            "n_caps_merged": int(caps_merged),
            "n_cycles": int(sum(1 for seq in stitched_seqs if next_arc.get(seq[-1]) == seq[0])),
            "n_sc_after_stitch": int(n_sc),
        })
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
        poly = []
        for idx_s, k in enumerate(seq):
            if idx_s > 0:
                poly.append(None)
            simp = _simplify_poly(active_sc[k]["pts"], dp_tol)
            poly.extend(np.rint(simp).astype(int).tolist())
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


def process_one_well(args):
    wid, curves_str, b12_masks, b12_imgs = args
    gt = json.loads(curves_str)
    m_png = np.asarray(Image.open(f"{b12_masks}/{wid}.png"), dtype=np.uint8)
    img_rgb = np.asarray(Image.open(f"{b12_imgs}/{wid}.tif").convert("RGB"), dtype=np.uint8)
    H, W = m_png.shape
    fg_png = m_png > 0
    del m_png

    t0 = time.time()
    p0_base = baseline_from_mask(fg_png, image=img_rgb)
    t_base = time.time() - t0

    st_v7 = {}
    t0 = time.time()
    p1_reeb = curves_from_mask_reeb(fg_png, image=img_rgb, stub_h=3, return_stats=st_v7, **V7_REEB_KW)
    t_reeb = time.time() - t0

    del fg_png, img_rgb
    gc.collect()

    preds = {
        "0_png_baseline_rgb": safe_curves_json(p0_base),
        "1_png_reeb_v7_frozen": safe_curves_json(p1_reeb),
    }
    n_pred = {k: len(json.loads(v)) for k, v in preds.items()}
    return {
        "wid": wid, "H": H, "W": W, "n_gt": len(gt), "n_pred": n_pred,
        "t_base": float(t_base), "t_reeb": float(t_reeb), "st_v7": st_v7, "preds": preds,
    }


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(find("metric.py")))
    import metric  # unmodified official competition metric

    t0 = time.time()
    b12_csv = find("train_curves_b12.csv")
    b12_masks = find("train_masks_b12")
    b12_imgs = find("train_images_b12")

    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    seen60 = set(sol_full.sample(min(60, len(sol_full)), random_state=0)["id"].tolist())
    sol = sol_full[~sol_full["id"].isin(seen60)].reset_index(drop=True)
    sol["Usage"] = "Public"
    assert len(seen60) == 60 and len(sol) == len(sol_full) - 60, f"Unexpected split sizes: {len(seen60)}, {len(sol)}"

    tasks = [(str(r.id), r.curves, b12_masks, b12_imgs) for r in sol.itertuples(index=False)]
    rows = []
    with mp.Pool(processes=2, maxtasksperchild=6) as pool:
        for idx, res in enumerate(pool.imap(process_one_well, tasks), 1):
            rows.append(res)
            if idx == 1 or idx % 25 == 0 or idx == len(tasks):
                print(
                    f"[{idx}/{len(tasks)}] unseen wells ({time.time()-t0:.1f}s) last={res['wid']} "
                    f"t_base={res['t_base']:.2f}s t_reeb={res['t_reeb']:.2f}s cyc={res['st_v7'].get('n_cycles', 0)}",
                    flush=True,
                )

    lines = []

    def emit(s=""):
        print(s, flush=True)
        lines.append(s)

    emit(
        f"\n=== STRICTLY FROZEN REEB v7 (`stem1200 + widegap`) ON {len(sol)} UNSEEN `b12` WELLS ({time.time()-t0:.1f}s) ==="
    )
    tot_cycles = sum(r["st_v7"].get("n_cycles", 0) for r in rows)
    emit(f"Total backward cycles across all {len(sol)} unseen wells: {tot_cycles}")
    stage_keys = ["0_png_baseline_rgb", "1_png_reeb_v7_frozen"]
    pw_map, det_map = {}, {}
    emit("\nstage                 | tag                   | curve_pq | boot_se | 95%_CI           | pairs/win | missed/win | spurious/win")
    emit("-" * 124)
    for sk in stage_keys:
        sub = pd.DataFrame({"id": [r["wid"] for r in rows], "curves": [r["preds"][sk] for r in rows]})
        pw_det = metric.score_per_well(sol, sub, "id", details=True, n_jobs=1)
        det_map[sk] = pw_det
        pw = {k: (v[0] if v is not None else None) for k, v in pw_det.items()}
        pw_map[sk] = pw
        bm = bootstrap_mean(pw)
        arr = np.array([v for v in pw_det.values() if v is not None], dtype=np.float64)
        emit(
            f"{sk:21s} | [b12-oracle-unseen355]| {bm['mean']:8.4f} | {bm['se']:7.4f} | [{bm['lo']:.4f}, {bm['hi']:.4f}] | "
            f"{arr[:,1].mean():9.2f} | {arr[:,2].mean():10.2f} | {arr[:,3].mean():12.2f}"
        )

    pb = paired_bootstrap(pw_map["0_png_baseline_rgb"], pw_map["1_png_reeb_v7_frozen"])
    emit("\n=== 10,000x PAIRED WELL-LEVEL BOOTSTRAP ([b12-oracle-unseen355]) ===")
    emit(
        f"  Reeb v7 frozen vs Baseline: {pb['ref']:.4f} -> {pb['cand']:.4f} | delta={pb['delta']:+.4f} "
        f"(SE={pb['se']:.4f}, CI=[{pb['lo']:+.4f}, {pb['hi']:+.4f}], P={pb['p']:.4f}) | "
        f"wins/ties/losses={pb['wins']}/{pb['ties']}/{pb['losses']}"
    )

    emit("\n=== PER-WELL RUNTIME BENCHMARK (seconds) ===")
    for k, lbl in [("t_base", "0_png_baseline_rgb"), ("t_reeb", "1_png_reeb_v7_frozen")]:
        arr = np.array([r[k] for r in rows], dtype=np.float64)
        emit(f"  {lbl:22s}: mean={arr.mean():.2f}s | median={np.median(arr):.2f}s | max={arr.max():.2f}s")

    emit("\n=== WORST 10 UNSEEN WELLS BY REEB v7 FROZEN (`curve_pq`) ===")
    emit("wid      | HxW          | n_gt | n_pred | base_pq | reeb_pq |  delta  | pairs | missed | spurious")
    emit("-" * 96)
    scored_rows = []
    for r in rows:
        wid = r["wid"]
        d_b = det_map["0_png_baseline_rgb"].get(wid)
        d_r = det_map["1_png_reeb_v7_frozen"].get(wid)
        if d_r is None:
            continue
        bpq = float(d_b[0]) if d_b is not None else float("nan")
        rpq = float(d_r[0])
        scored_rows.append((rpq, bpq, r, d_r))
    scored_rows.sort(key=lambda t: t[0])
    for rpq, bpq, r, d_r in scored_rows[:10]:
        wid = r["wid"]
        dims = f"{r['H']}x{r['W']}"
        emit(
            f"{wid:8s} | {dims:12s} | {r['n_gt']:4d} | {r['n_pred']['1_png_reeb_v7_frozen']:6d} | "
            f"{bpq:7.4f} | {rpq:7.4f} | {rpq - bpq:+7.4f} | {d_r[1]:5.1f} | {d_r[2]:6.1f} | {d_r[3]:8.1f}"
        )

    with open("/kaggle/working/b12_reeb_v7_unseen355_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
