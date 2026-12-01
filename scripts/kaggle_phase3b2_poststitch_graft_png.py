"""Self-contained Kaggle CPU (`0 GPU quota`) Phase 3b2: Post-Stitch Host-Stem Bridge & Window-Bounded Graft.

Builds strictly on unmodified `P0_v7_ref` (zero `V9a` regression) and performs `I4` shared-stem recovery
post-stitch across multi-crossing full-chain hosts:
  - S0_v7_ref        : Unmodified P0_v7_ref baseline (`0.8489` dev60 / `0.8630` unseen150)
  - S1_v7_wrap_chord : + `#760111` 1-to-1 Hungarian wrap-around straight-chord linker
  - S2_host_bridge   : + Two-ended post-stitch host-stem bridge (`2 -> 1 -> 2` across multi-crossing stems)
  - S3_win_graft     : + Zero-new-candidate window-bounded orphan Y-stem graft
  - S4_rail_graft    : + Multi-window (+1 window) high-confidence rail graft variant
  - S5_slot_pack     : + Integer `eps_y=0.6` window slot recycling on S3 (`S5_slot_pack_s4` on S4)
"""
from __future__ import annotations

from collections import deque
import copy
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

Image.MAX_IMAGE_PIXELS = None

WINDOW = 1600
MAX_CURVES = 300
MAX_POINTS = 4_800_000
MAX_CURVE_LENGTH = 1_500_000.0
INF = 1e6
SEED = 2026


def find(name: str, root: str = "/kaggle/input") -> str:
    for dp, dns, fns in os.walk(root):
        if name in dns or name in fns:
            return os.path.join(dp, name)
    raise FileNotFoundError(f"{name} not found under {root}")


def _prepare_metric_dir() -> str:
    src_metric = Path(find("metric.py"))
    dst_dir = Path("/tmp/rogii_metric_p3b2")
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


# --- Exact Segment Clipping in Y Band `[y_lo, y_hi]` ---

def _slice_parts_y(parts: list[np.ndarray], y_lo: float, y_hi: float) -> list[np.ndarray]:
    """Clip polyline parts strictly to `[y_lo, y_hi]` via exact segment interpolation."""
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


# --- Unmodified `P0_v7_ref` Reeb Core Returning Full Chain & Zone Metadata ---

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


def _runs_to_polyline_and_meta_v7(runs, run_y, run_x0, run_x1, has_top_zone, has_bot_zone, vel_win, image):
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
    return pts, vx_top, vx_bot, col_top, col_bot, col_all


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


def extract_v7_chain_state(fg: np.ndarray, image: np.ndarray | None = None) -> dict:
    """Run unmodified `P0_v7_ref` DAG + zone matching + Stage-2 Union-Find and expose full metadata."""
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
    arcs, zone_in, zone_out = [], {}, {}
    for cid, runs in enumerate(chains_runs):
        in_z, out_z = c_in_z[cid], c_out_z[cid]
        pts, vx_t, vx_b, col_t, col_b, col_a = _runs_to_polyline_and_meta_v7(
            runs, run_y, run_x0, run_x1, has_top_zone=(in_z >= 0), has_bot_zone=(out_z >= 0), vel_win=8, image=image
        )
        a_id = len(arcs)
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
        comb = np.concatenate([pts0, pts1], axis=0)
        c0["pts"] = comb
        c0["arc"] = _arc_length(comb)
        c0["col"] = 0.5 * (c0["col"] + c1["col"])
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

    chains = []
    for seq in tracks:
        total_arc = sum(active_sc[k]["arc"] for k in seq)
        if total_arc < 60.0:
            continue
        parts = [active_sc[k]["pts"] for k in seq]
        part_arcs = [(active_sc[k]["head_arc"], active_sc[k]["tail_arc"]) for k in seq]
        arc_ids = [aid for k in seq for aid in active_sc[k]["arc_ids"]]
        chains.append({
            "parts": parts,
            "part_arcs": part_arcs,
            "arc": total_arc,
            "head_arc": active_sc[seq[0]]["head_arc"],
            "tail_arc": active_sc[seq[-1]]["tail_arc"],
            "arc_ids": arc_ids,
        })

    return {
        "empty": len(chains) == 0,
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


def _apply_wrap_chord(chains_in: list[dict], image: np.ndarray | None) -> list[dict]:
    """Apply `#760111` 1-to-1 Hungarian wrap-around straight-chord linker on post-stitch chains."""
    n_ch = len(chains_in)
    if n_ch < 2:
        return copy.deepcopy(chains_in)
    has_img = image is not None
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
        if ci["arc"] < 80.0 or abs(ci["vxb"]) < 0.18:
            continue
        for j in range(n_ch):
            if i == j:
                continue
            cj = meta[j]
            if cj["arc"] < 80.0 or abs(cj["vxt"]) < 0.18:
                continue
            dy = cj["ty"] - ci["by"]
            if dy < -2.0 or dy > 24.0:
                continue
            dx_signed = cj["tx"] - ci["bx"]
            abs_dx = abs(dx_signed)
            if abs_dx < 180.0 or abs_dx > 2200.0:
                continue
            if ci["vxb"] * cj["vxt"] <= 0.0 or dx_signed * ci["vxb"] >= 0.0:
                continue
            cd = float(np.linalg.norm(ci["cb"] - cj["ct"])) if has_img else 0.0
            if has_img and cd > 48.0:
                continue
            cost = abs(dy) + 8.0 * abs(math.atan(ci["vxb"]) - math.atan(cj["vxt"])) + (0.15 * cd if has_img else 0.0)
            if cost < MAX_W_COST:
                C[i, j] = cost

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
                        "head_arc": c["head_arc"],
                        "tail_arc": c["tail_arc"],
                        "arc_ids": list(c["arc_ids"]),
                    })
                else:
                    merged_parts: list[np.ndarray] = []
                    merged_pas: list[tuple[int, int]] = []
                    merged_aids: list[int] = []
                    tot_arc = 0.0
                    for idx_s, c_idx in enumerate(seq):
                        ch_s = chains_in[c_idx]
                        merged_aids.extend(ch_s["arc_ids"])
                        tot_arc += ch_s["arc"]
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

    orphan_tails: dict[int, tuple[int, float, float, float, int]] = {}  # i -> (host_h, cost, y_bot, x_bot, oz)
    orphan_heads: dict[int, tuple[int, float, float, float, int]] = {}  # j -> (host_h, cost, y_top, x_top, iz)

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


def _apply_s2_host_bridge(state: dict, chains_in: list[dict], image: np.ndarray | None):
    """Fill internal Stage-2 stem gaps + solve open-ended 1-to-1 host-stem bridges."""
    has_img = image is not None
    arcs = state["arcs"]
    zone_in = state["zone_in"]
    zone_out = state["zone_out"]
    next_arc = state["next_arc"]
    prev_arc = state["prev_arc"]
    cap_used = state["cap_used_arcs"]
    arc_to_chain = _build_arc_to_chain(chains_in)

    # Stage S2a: Fill internal Stage-2 `None` gaps across shared stems inside multi-part chains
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

    # Stage S2b: Open-ended 1-to-1 Hungarian host-stem bridge across separate chains
    orphan_tails, orphan_heads = _find_orphan_host_attachments(state, chains_work, image)
    tail_ids = sorted(orphan_tails.keys())
    head_ids = sorted(orphan_heads.keys())
    if not tail_ids or not head_ids:
        return chains_work, set(), set()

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
        return chains_work, set(), set()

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
    bridged_tails: set[int] = set()
    bridged_heads: set[int] = set()
    for _, u, v in edges:
        ru, rv = find_r(u), find_r(v)
        if ru != rv and u not in nxt and v not in prv:
            parent[rv] = ru
            nxt[u] = v
            prv[v] = u
            bridged_tails.add(u)
            bridged_heads.add(v)

    if not nxt:
        return chains_work, set(), set()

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
                        "head_arc": c["head_arc"],
                        "tail_arc": c["tail_arc"],
                        "arc_ids": list(c["arc_ids"]),
                    })
                else:
                    merged_parts = [p.copy() for p in chains_work[seq[0]]["parts"]]
                    merged_pas = list(chains_work[seq[0]]["part_arcs"])
                    merged_aids = list(chains_work[seq[0]]["arc_ids"])
                    tot_arc = chains_work[seq[0]]["arc"]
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
                    out_chains.append({
                        "parts": merged_parts,
                        "part_arcs": merged_pas,
                        "arc": tot_arc,
                        "head_arc": chains_work[seq[0]]["head_arc"],
                        "tail_arc": chains_work[seq[-1]]["tail_arc"],
                        "arc_ids": merged_aids,
                    })
    return out_chains, bridged_tails, bridged_heads


def _apply_graft(
    state: dict,
    chains_in: list[dict],
    image: np.ndarray | None,
    allow_extra_rail_win: bool = False,
) -> list[dict]:
    """Zero-new-candidate window-bounded orphan stem graft (`S3`) or +1 window rail (`S4`)."""
    has_img = image is not None
    host_ref = copy.deepcopy(chains_in)
    orphan_tails, orphan_heads = _find_orphan_host_attachments(state, host_ref, image)
    out = copy.deepcopy(chains_in)

    # At most 1 lowest-cost orphan tail per (host_h, oz)
    best_by_h_oz: dict[tuple[int, int], tuple[float, int, float]] = {}
    for c_i, (h, cost_i, y_z, _, oz) in orphan_tails.items():
        if cost_i >= 2.6:
            continue
        k_hz = (h, oz)
        if k_hz not in best_by_h_oz or cost_i < best_by_h_oz[k_hz][0]:
            best_by_h_oz[k_hz] = (cost_i, c_i, y_z)

    for (h, _), (cost_i, c_i, y_z) in best_by_h_oz.items():
        k_w = int(math.floor(y_z / float(WINDOW)))
        yw_lo = k_w * float(WINDOW) + 1.0
        yw_hi = (k_w + 1) * float(WINDOW) - 1.0
        if _arc_in_y_band(host_ref[c_i]["parts"], yw_lo, yw_hi) < 80.0 or (yw_hi - y_z) < 45.0:
            continue
        graft_hi = yw_hi
        if allow_extra_rail_win and host_ref[c_i]["arc"] >= 250.0 and cost_i < 1.8:
            col_i = _parts_median_rgb(host_ref[c_i]["parts"][-1], image, from_top=False)
            col_h = _parts_median_rgb(np.vstack(host_ref[h]["parts"]), image, from_top=None)
            if (not has_img) or float(np.linalg.norm(col_i - col_h)) <= 35.0:
                graft_hi = (k_w + 2) * float(WINDOW) - 1.0
        graft = _slice_parts_y(host_ref[h]["parts"], y_z + 1.0, graft_hi)
        g_arc = sum(_arc_length(p) for p in graft)
        if g_arc >= 40.0:
            out[c_i]["parts"] = _join_parts_list(out[c_i]["parts"], graft, dy_join=25.0, dx_join=60.0)
            out[c_i]["arc"] += g_arc

    # At most 1 lowest-cost orphan head per (host_h, iz)
    best_by_h_iz: dict[tuple[int, int], tuple[float, int, float]] = {}
    for c_j, (h, cost_j, y_z, _, iz) in orphan_heads.items():
        if cost_j >= 2.6:
            continue
        k_hz = (h, iz)
        if k_hz not in best_by_h_iz or cost_j < best_by_h_iz[k_hz][0]:
            best_by_h_iz[k_hz] = (cost_j, c_j, y_z)

    for (h, _), (cost_j, c_j, y_z) in best_by_h_iz.items():
        k_w = int(math.floor(y_z / float(WINDOW)))
        yw_lo = k_w * float(WINDOW) + 1.0
        yw_hi = (k_w + 1) * float(WINDOW) - 1.0
        if _arc_in_y_band(host_ref[c_j]["parts"], yw_lo, yw_hi) < 80.0 or (y_z - yw_lo) < 45.0:
            continue
        graft_lo = yw_lo
        if allow_extra_rail_win and host_ref[c_j]["arc"] >= 250.0 and cost_j < 1.8:
            col_j = _parts_median_rgb(host_ref[c_j]["parts"][0], image, from_top=True)
            col_h = _parts_median_rgb(np.vstack(host_ref[h]["parts"]), image, from_top=None)
            if (not has_img) or float(np.linalg.norm(col_j - col_h)) <= 35.0:
                graft_lo = max(1.0, (k_w - 1) * float(WINDOW) + 1.0)
        graft = _slice_parts_y(host_ref[h]["parts"], graft_lo, y_z - 1.0)
        g_arc = sum(_arc_length(p) for p in graft)
        if g_arc >= 40.0:
            out[c_j]["parts"] = _join_parts_list(graft, out[c_j]["parts"], dy_join=25.0, dx_join=60.0)
            out[c_j]["arc"] += g_arc

    return out


def chains_to_final_curves(chains: list[dict], dp_tol: float = 1.0, min_track_len: float = 120.0) -> list:
    scored = []
    for ch in chains:
        if ch["arc"] < min_track_len:
            continue
        poly = []
        for idx_p, arr in enumerate(ch["parts"]):
            if idx_p > 0:
                poly.append(None)
            poly.extend(np.rint(_simplify_poly(arr, dp_tol)).astype(int).tolist())
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
            scored.append((ch["arc"], poly))
    scored.sort(key=lambda t: -t[0])
    out, total_pts = [], 0
    for _, poly in scored[:MAX_CURVES]:
        n_pts = sum(1 for pt in poly if pt is not None)
        if total_pts + n_pts > MAX_POINTS:
            break
        out.append(poly)
        total_pts += n_pts
    return out


def extract_all_stages_p3b2(fg: np.ndarray, image: np.ndarray | None = None) -> tuple[dict[str, list], dict[str, float]]:
    """Run S0..S5 incrementally sharing exact unmodified `P0_v7_ref` state."""
    t0 = time.perf_counter()
    state = extract_v7_chain_state(fg, image=image)
    t_base = time.perf_counter() - t0
    if state.get("empty", True):
        empty = {k: [] for k in ("S0_v7_ref", "S1_v7_wrap_chord", "S2_host_bridge", "S3_win_graft", "S4_rail_graft", "S5_slot_pack", "S5_slot_pack_s4")}
        return empty, {k: t_base * 1000.0 for k in empty}

    timings: dict[str, float] = {}
    out: dict[str, list] = {}

    t_s = time.perf_counter()
    out["S0_v7_ref"] = chains_to_final_curves(state["chains"])
    timings["S0_v7_ref"] = (t_base + (time.perf_counter() - t_s)) * 1000.0

    t_s = time.perf_counter()
    c_s1 = _apply_wrap_chord(state["chains"], image=image)
    out["S1_v7_wrap_chord"] = chains_to_final_curves(c_s1)
    t_s1 = time.perf_counter() - t_s
    timings["S1_v7_wrap_chord"] = (t_base + t_s1) * 1000.0

    t_s = time.perf_counter()
    c_s2, _, _ = _apply_s2_host_bridge(state, c_s1, image=image)
    out["S2_host_bridge"] = chains_to_final_curves(c_s2)
    t_s2 = time.perf_counter() - t_s
    timings["S2_host_bridge"] = (t_base + t_s1 + t_s2) * 1000.0

    t_s = time.perf_counter()
    c_s3 = _apply_graft(state, c_s2, image=image, allow_extra_rail_win=False)
    out["S3_win_graft"] = chains_to_final_curves(c_s3)
    t_s3 = time.perf_counter() - t_s
    timings["S3_win_graft"] = (t_base + t_s1 + t_s2 + t_s3) * 1000.0

    t_s = time.perf_counter()
    c_s4 = _apply_graft(state, c_s2, image=image, allow_extra_rail_win=True)
    out["S4_rail_graft"] = chains_to_final_curves(c_s4)
    t_s4 = time.perf_counter() - t_s
    timings["S4_rail_graft"] = (t_base + t_s1 + t_s2 + t_s4) * 1000.0

    t_s = time.perf_counter()
    out["S5_slot_pack"], _ = slice_and_pack_window_slots(out["S3_win_graft"], eps_y=0.6, round_decimals=0)
    timings["S5_slot_pack"] = (t_base + t_s1 + t_s2 + t_s3 + (time.perf_counter() - t_s)) * 1000.0

    t_s = time.perf_counter()
    out["S5_slot_pack_s4"], _ = slice_and_pack_window_slots(out["S4_rail_graft"], eps_y=0.6, round_decimals=0)
    timings["S5_slot_pack_s4"] = (t_base + t_s1 + t_s2 + t_s4 + (time.perf_counter() - t_s)) * 1000.0

    return out, timings


STAGE_ORDER = [
    "S0_v7_ref",
    "S1_v7_wrap_chord",
    "S2_host_bridge",
    "S3_win_graft",
    "S4_rail_graft",
    "S5_slot_pack",
    "S5_slot_pack_s4",
]


def _process_well_worker(item: tuple) -> dict:
    wid, img_p, mask_p = item
    m_png = np.asarray(Image.open(mask_p), dtype=np.uint8)
    img_rgb = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    fg = m_png > 0
    del m_png

    stages, timings_ms = extract_all_stages_p3b2(fg, image=img_rgb)
    del fg, img_rgb
    gc.collect()

    pred_json = {k: json.dumps([cap_part_length(c) for c in v][:MAX_CURVES], separators=(",", ":")) for k, v in stages.items()}
    n_curves = {k: len(v) for k, v in stages.items()}
    return {"wid": wid, "pred_json": pred_json, "timings_ms": timings_ms, "n_curves": n_curves}


def main():
    t0 = time.time()
    metric_dir = _prepare_metric_dir()
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric

    b12_csv = find("train_curves_b12.csv")
    b12_masks = find("train_masks_b12")
    b12_imgs = find("train_images_b12")
    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    sol_full["Usage"] = "Public"

    dev60 = sol_full.sample(min(60, len(sol_full)), random_state=0).reset_index(drop=True)
    dev60_ids = set(dev60["id"].astype(str))
    unseen355 = sol_full[~sol_full["id"].astype(str).isin(dev60_ids)].reset_index(drop=True)
    unseen150 = unseen355.sample(min(150, len(unseen355)), random_state=SEED).reset_index(drop=True)
    cohorts = [("dev60", "[b12-oracle]", dev60), ("unseen150", "[b12-oracle-unseen150]", unseen150)]
    eval_df = pd.concat([dev60, unseen150], ignore_index=True)

    tasks = [(str(r.id), os.path.join(b12_imgs, f"{r.id}.tif"), os.path.join(b12_masks, f"{r.id}.png")) for r in eval_df.itertuples(index=False)]
    n_workers = min(4, max(2, os.cpu_count() or 2))
    results = []
    with mp.get_context("spawn").Pool(processes=n_workers, maxtasksperchild=6) as pool:
        for idx, res in enumerate(pool.imap(_process_well_worker, tasks), 1):
            results.append(res)
            if idx == 1 or idx % 30 == 0 or idx == len(tasks):
                print(f"  Processed PNG P3b2 {idx}/{len(tasks)} wells ({(time.time()-t0)/60:.1f} min)", flush=True)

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

    lines: list[str] = []
    def emit(s: str = ""):
        print(s, flush=True)
        lines.append(s)

    for coh_name, coh_tag, coh_df in cohorts:
        wids_c = [str(w) for w in coh_df["id"]]
        emit(f"\n=== PNG `Phase 3b2` POST-STITCH GRAFT ON `{coh_name}` ({coh_tag}, `train_curves_b12.csv` / `curve_pq`, n={len(wids_c)}) ===")
        emit("stage               | tag                    | curve_pq | boot_se | 95%_CI           | pairs/w | missed/w | spur/w | med_ms | p95_ms | med_nc")
        emit("-" * 136)
        pw_scores = {}
        for sk in STAGE_ORDER:
            sub = pd.DataFrame({"id": wids_c, "curves": [by_wid[w]["pred_json"][sk] for w in wids_c]})
            det = metric.score_per_well(coh_df, sub, "id", details=True, n_jobs=2)
            pw = {w: (det[w][0] if det.get(w) is not None else None) for w in wids_c}
            pw_scores[sk] = pw
            arr = np.array([det[w] for w in wids_c if det.get(w) is not None], dtype=np.float64)
            m, se, lo, hi = _boot(arr[:, 0])
            ts = np.array([by_wid[w]["timings_ms"][sk] for w in wids_c], dtype=np.float64)
            ncs = np.array([by_wid[w]["n_curves"][sk] for w in wids_c], dtype=np.float64)
            emit(
                f"{sk:19s} | {coh_tag:22s} | {m:8.4f} | {se:7.4f} | [{lo:.4f}, {hi:.4f}] | "
                f"{arr[:,1].mean():7.2f} | {arr[:,2].mean():8.2f} | {arr[:,3].mean():6.2f} | "
                f"{float(np.median(ts)):6.1f} | {float(np.percentile(ts, 95)):6.1f} | {float(np.median(ncs)):6.1f}"
            )
        emit(f"  Paired bootstrap deltas on `{coh_name}` vs `S0_v7_ref`:")
        for sk in STAGE_ORDER[1:]:
            _, rm, cm, d, se, lo, hi, pval = _paired(pw_scores["S0_v7_ref"], pw_scores[sk], wids_c)
            emit(f"    {sk:19s} vs S0: {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")
        emit(f"  Sequential step deltas on `{coh_name}`:")
        for a_k, b_k in (
            ("S0_v7_ref", "S1_v7_wrap_chord"),
            ("S1_v7_wrap_chord", "S2_host_bridge"),
            ("S2_host_bridge", "S3_win_graft"),
            ("S2_host_bridge", "S4_rail_graft"),
            ("S3_win_graft", "S5_slot_pack"),
            ("S4_rail_graft", "S5_slot_pack_s4"),
        ):
            _, rm, cm, d, se, lo, hi, pval = _paired(pw_scores[a_k], pw_scores[b_k], wids_c)
            emit(f"    {b_k:19s} vs {a_k:17s}: {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")

    out_p = Path("/kaggle/working/phase3b2_graft_png_report.txt")
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nDONE in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
