"""Self-contained Kaggle CPU (`0 GPU quota`) Phase 3b: Incremental `Reeb v9` Ablation on PNG Masks & GT Slot Audit.

Evaluates strictly on the exact Phase 2c splits (`dev60` [b12-oracle] & `unseen150` [b12-oracle-unseen150]) using
unmodified official `metric.py` (`curve_pq`, 10,000x paired bootstrap) and enforces `<= 3.0 s/well` median CPU runtime.

Incremental isolated stages:
  - P0_v7_ref       : Exact Reeb v7 baseline (must match Phase 2c 0.8489 / 0.8630 within <= 0.0005)
  - V9a_midpoint_ols: Isolate Bug A fix (36-row wedge-skipped OLS + Hermite midpoint + 80px angle decay)
  - V9b1_stem_bal   : + Bug B fix (non-destructive 2->1->2 stem cloning + top-to-bottom upstream color propagation)
  - V9b2_stem_full_I4: + Bug C fix (guarded unbalanced 2->1 Y-merge & 1->2 Y-split stem duplication)
  - V9c1_wrap_null  : + Bug D fix (#760111 track wrap-around linker with `None` separator)
  - V9c2_wrap_chord : + Bug D fix (#760111 track wrap-around linker with continuous straight chord, no `None`)
  - V9c2_on_b1      : Safety factorial (V9b1_stem_bal + wrap_chord without Y-merge/split)
  - V9d_slot_pack   : + Integer `eps_y=0.6` window slot recycling + interior-preferring `cap_part_length`
"""
from __future__ import annotations

from collections import deque
import gc
import heapq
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


def find(name: str, root: str = "/kaggle/input") -> str:
    for dp, dns, fns in os.walk(root):
        if name in dns or name in fns:
            return os.path.join(dp, name)
    raise FileNotFoundError(f"{name} not found under {root}")


def _prepare_metric_dir() -> str:
    src_metric = Path(find("metric.py"))
    dst_dir = Path("/tmp/rogii_metric_p3b")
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
    """Break continuous parts before `max_len`, preferring `y % 1600 in [600, 1000]` after 1.2M px."""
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


def slice_curves_by_window(
    curves: list,
    window_h: float = float(WINDOW),
    eps_y: float = 0.6,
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
                    if ya >= yb:
                        continue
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
    round_decimals: int | None = 0,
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
    total_pts = 0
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
    perm_seed: int | None = None,
    round_decimals: int | None = 0,
) -> tuple[list, int]:
    win_pieces = slice_curves_by_window(curves, window_h=window_h, eps_y=eps_y)
    return pack_window_pieces_to_slots(win_pieces, perm_seed=perm_seed, round_decimals=round_decimals)


# --- Vectorized Run-Overlap DAG & Chain Metadata ---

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


def _fit_end_ols(
    ry_s: np.ndarray,
    rxm_s: np.ndarray,
    rw_s: np.ndarray,
    med_w: float,
    y_eval: float,
    x_raw: float,
    pts_fallback: np.ndarray,
) -> tuple[float, float, float]:
    """Fit wedge-clean ordinary least squares x(y) on an arc end; returns (vx, rms_x, x_anc)."""
    clean = rw_s <= max(18.0, med_w + 4.0)
    if clean.sum() >= 3:
        yc, xc, wc = ry_s[clean], rxm_s[clean], rw_s[clean]
        if float(yc.max() - yc.min()) >= 2.0 and float(np.median(wc)) <= 18.0:
            ym = float(yc.mean())
            xm = float(xc.mean())
            vy = yc - ym
            denom = float(np.dot(vy, vy))
            vx = float(np.clip(np.dot(vy, xc - xm) / max(1e-6, denom), -40.0, 40.0))
            rms = float(np.sqrt(np.mean((xc - (xm + vx * vy)) ** 2)))
            x_anc = float(np.clip(xm + vx * (y_eval - ym), x_raw - 6.0, x_raw + 6.0))
            return vx, rms, x_anc
    dy_fb = max(0.5, float(pts_fallback[-1, 1] - pts_fallback[0, 1]))
    vx_fb = float(np.clip((pts_fallback[-1, 0] - pts_fallback[0, 0]) / dy_fb, -40.0, 40.0))
    return vx_fb, 4.0, float(x_raw)


def _runs_to_polyline_and_meta(
    runs: list[int],
    run_y: np.ndarray,
    run_x0: np.ndarray,
    run_x1: np.ndarray,
    has_top_zone: bool,
    has_bot_zone: bool,
    vel_win: int,
    image: np.ndarray | None,
    use_ols: bool,
) -> dict:
    L = len(runs)
    ry = run_y[runs].astype(np.float64)
    rx0 = run_x0[runs].astype(np.float64)
    rx1 = run_x1[runs].astype(np.float64)
    rxm = 0.5 * (rx0 + rx1)
    rw = rx1 - rx0
    med_w = float(np.median(rw))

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
    if use_ols:
        skip_v_t = 2 if (has_top_zone and L > 6) else 0
        if has_top_zone and L > 10:
            lim_t = min(25, L - 4)
            while skip_v_t < lim_t and rw[skip_v_t] > med_w + 1.2:
                skip_v_t += 1
        skip_v_b = 2 if (has_bot_zone and L > 6) else 0
        if has_bot_zone and L > 10:
            lim_b = min(25, L - 4)
            while skip_v_b < lim_b and rw[L - 1 - skip_v_b] > med_w + 1.2:
                skip_v_b += 1

        end_t = min(L, skip_v_t + vel_win)
        pt_t_fb = pts[(pts[:, 1] >= y_top + (1.0 if (has_top_zone and L > 3) else 0.0)) & (pts[:, 1] <= y_top + vel_win)]
        if len(pt_t_fb) < 2:
            pt_t_fb = pts
        vx_top, rms_top, x_anc_top = _fit_end_ols(
            ry[skip_v_t:end_t], rxm[skip_v_t:end_t], rw[skip_v_t:end_t],
            med_w, float(pts[0, 1]), float(pts[0, 0]), pt_t_fb,
        )

        st_b = max(0, L - skip_v_b - vel_win)
        sp_b = L - skip_v_b if skip_v_b > 0 else L
        pt_b_fb = pts[(pts[:, 1] <= y_bot - (1.0 if (has_bot_zone and L > 3) else 0.0)) & (pts[:, 1] >= y_bot - vel_win)]
        if len(pt_b_fb) < 2:
            pt_b_fb = pts
        vx_bot, rms_bot, x_anc_bot = _fit_end_ols(
            ry[st_b:sp_b], rxm[st_b:sp_b], rw[st_b:sp_b],
            med_w, float(pts[-1, 1]), float(pts[-1, 0]), pt_b_fb,
        )
    else:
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
        rms_top, rms_bot = 0.0, 0.0
        x_anc_top, x_anc_bot = float(pts[0, 0]), float(pts[-1, 0])

    if image is not None:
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

    return {
        "pts": pts,
        "arc": _arc_length(pts),
        "vx_top": vx_top,
        "vx_bot": vx_bot,
        "rms_top": rms_top,
        "rms_bot": rms_bot,
        "x_anc_top": x_anc_top,
        "x_anc_bot": x_anc_bot,
        "ang_top": float(np.arctan(vx_top)),
        "ang_bot": float(np.arctan(vx_bot)),
        "col_top": col_top,
        "col_bot": col_bot,
        "col_all": col_all,
        "stem_len": L,
    }


def _zone_transition_cost(
    a_meta: dict,
    b_meta: dict,
    use_midpoint: bool,
    has_image: bool,
    cola_override: np.ndarray | None = None,
) -> float:
    pa = a_meta["pts"][-1]
    pb = b_meta["pts"][0]
    dy_raw = float(pb[1] - pa[1])
    if dy_raw < -2.0:
        return INF
    dy = max(1.0, dy_raw)
    dx_raw = abs(float(pb[0] - pa[0]))
    cola = a_meta["col_bot"] if cola_override is None else cola_override
    cd = float(np.linalg.norm(cola - b_meta["col_top"])) if has_image else 0.0
    if not (dx_raw <= max(200.0, 35.0 * dy) or (dx_raw <= 1600.0 and dy <= 35.0 and (not has_image or cd <= 75.0))):
        return INF

    if not use_midpoint:
        vxa, vxb = a_meta["vx_bot"], b_meta["vx_top"]
        anga, angb = a_meta["ang_bot"], b_meta["ang_top"]
        dy_ext = min(dy, 6.0)
        err_f = min(abs(float(pb[0]) - (float(pa[0]) + vxa * dy_ext)), dx_raw)
        err_b = min(abs(float(pa[0]) - (float(pb[0]) - vxb * dy_ext)), dx_raw)
        pos_err = 0.5 * (err_f + err_b) / max(8.0, dy)
        ang_w = 1.4 * float(np.exp(-max(0.0, dy - 6.0) / 14.0))
        return ang_w * abs(anga - angb) + 0.55 * min(pos_err, 6.0) + (5.0 * cd / 255.0 if has_image else 0.0)

    vxa = a_meta["vx_bot"] / (1.0 + (a_meta["rms_bot"] / 4.0) ** 2)
    vxb = b_meta["vx_top"] / (1.0 + (b_meta["rms_top"] / 4.0) ** 2)
    xa = a_meta["x_anc_bot"] if dy >= 6.0 else float(pa[0])
    xb = b_meta["x_anc_top"] if dy >= 6.0 else float(pb[0])
    mid_err = abs((xa + 0.5 * dy * vxa) - (xb - 0.5 * dy * vxb)) / max(8.0, dy)
    full_err = 0.5 * (abs(xb - (xa + dy * vxa)) + abs(xa - (xb - dy * vxb))) / max(8.0, dy)
    pos_cost = 0.85 * min(mid_err, 6.0) + 0.35 * min(full_err, 6.0)
    ang_w = 1.6 * float(np.exp(-max(0.0, dy - 16.0) / 80.0))
    ang_err = abs(float(np.arctan(vxa)) - float(np.arctan(vxb)))
    cost = ang_w * ang_err + pos_cost + (5.0 * cd / 255.0 if has_image else 0.0)
    if a_meta.get("is_stem_clone") and a_meta.get("stem_len", 9999) <= 90 and "vx_parent" in a_meta:
        cost += 0.08 * abs(float(np.arctan(a_meta["vx_parent"])) - float(np.arctan(vxb)))
    return cost


def _topo_sort_zones(n_zones: int, c_in_z: list[int], c_out_z: list[int], z_ymin: np.ndarray) -> list[int]:
    if n_zones <= 1:
        return list(range(n_zones))
    adj: list[list[int]] = [[] for _ in range(n_zones)]
    indeg = [0] * n_zones
    for iz, oz in zip(c_in_z, c_out_z):
        if iz >= 0 and oz >= 0 and iz != oz:
            adj[iz].append(oz)
            indeg[oz] += 1
    heap: list[tuple[int, int]] = [(int(z_ymin[z]), z) for z in range(n_zones) if indeg[z] == 0]
    heapq.heapify(heap)
    order: list[int] = []
    seen = [False] * n_zones
    while heap:
        _, z = heapq.heappop(heap)
        if seen[z]:
            continue
        seen[z] = True
        order.append(z)
        for zn in adj[z]:
            indeg[zn] -= 1
            if indeg[zn] == 0 and not seen[zn]:
                heapq.heappush(heap, (int(z_ymin[zn]), zn))
    if len(order) < n_zones:
        rem = sorted((z for z in range(n_zones) if not seen[z]), key=lambda z: (int(z_ymin[z]), z))
        order.extend(rem)
    return order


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
    yr = sub[:, 1].astype(np.float64)
    xr = sub[:, 0].astype(np.float64)
    if float(yr.max() - yr.min()) < 1.5 or len(sub) < 3:
        return float(np.clip((xr[-1] - xr[0]) / max(0.5, float(yr[-1] - yr[0])), -40.0, 40.0))
    ym, xm = float(yr.mean()), float(xr.mean())
    vy = yr - ym
    return float(np.clip(np.dot(vy, xr - xm) / max(1e-6, float(np.dot(vy, vy))), -40.0, 40.0))


def _parts_median_rgb(pts: np.ndarray, image: np.ndarray | None, from_top: bool) -> np.ndarray:
    if image is None or len(pts) == 0:
        return np.zeros(3, dtype=np.float64)
    H, W = image.shape[:2]
    pts_c = pts[2:-2] if len(pts) >= 12 else pts
    sel = pts_c[:min(25, len(pts_c))] if from_top else pts_c[-min(25, len(pts_c)):]
    ys = np.clip(np.rint(sel[:, 1]).astype(np.int32), 0, H - 1)
    xs = np.clip(np.rint(sel[:, 0]).astype(np.int32), 0, W - 1)
    return np.median(image[ys, xs].astype(np.float64), axis=0)


def _link_wrap_chains(
    tracks: list[list[int]],
    active_sc: list[dict],
    image: np.ndarray | None,
    dp_tol: float,
    min_track_len: float,
    wrap_mode: str,
) -> list[list]:
    """Optional Stage-2 wrap-around jump linker (`none`, `null`, or `chord`) returning final polylines."""
    if wrap_mode == "none":
        scored = []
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
                scored.append((total_arc, poly))
        scored.sort(key=lambda t: -t[0])
        out, total_pts = [], 0
        for _, poly in scored[:MAX_CURVES]:
            n_pts = sum(1 for pt in poly if pt is not None)
            if total_pts + n_pts > MAX_POINTS:
                break
            out.append(poly)
            total_pts += n_pts
        return out

    # Build oriented part-chains (keeping chains >= 60 px so two >=80px wrap halves combine cleanly)
    chains = []
    for seq in tracks:
        total_arc = sum(active_sc[k]["arc"] for k in seq)
        if total_arc < 60.0:
            continue
        raw_parts = []
        parts = []
        for k in seq:
            raw_p = active_sc[k]["pts"]
            if len(raw_p) < 2:
                continue
            if raw_p[0, 1] > raw_p[-1, 1] or (raw_p[0, 1] == raw_p[-1, 1] and raw_p[0, 0] > raw_p[-1, 0]):
                raw_p = raw_p[::-1]
            simp = _simplify_poly(raw_p, dp_tol)
            if len(simp) >= 2:
                if simp[0, 1] > simp[-1, 1] or (simp[0, 1] == simp[-1, 1] and simp[0, 0] > simp[-1, 0]):
                    simp = simp[::-1]
                raw_parts.append(raw_p)
                parts.append(simp)
        if not parts:
            continue
        order_p = sorted(range(len(parts)), key=lambda i_p: (float(raw_parts[i_p][0, 1]), float(raw_parts[i_p][0, 0])))
        raw_parts = [raw_parts[i_p] for i_p in order_p]
        parts = [parts[i_p] for i_p in order_p]
        r_first, r_last = raw_parts[0], raw_parts[-1]
        p_first, p_last = parts[0], parts[-1]
        tx, ty = float(p_first[0, 0]), float(p_first[0, 1])
        bx, by = float(p_last[-1, 0]), float(p_last[-1, 1])
        vxt = _ols_end_slope_pts(r_first, from_top=True)
        vxb = _ols_end_slope_pts(r_last, from_top=False)
        ct = _parts_median_rgb(r_first, image, from_top=True)
        cb = _parts_median_rgb(r_last, image, from_top=False)
        chains.append({
            "parts": parts,
            "arc": total_arc,
            "tx": tx, "ty": ty, "bx": bx, "by": by,
            "vxt": vxt, "vxb": vxb, "ct": ct, "cb": cb,
        })

    n_ch = len(chains)
    nxt, prv = {}, {}
    if n_ch >= 2:
        MAX_W_COST = 32.0
        C = np.full((n_ch, n_ch), INF, dtype=np.float64)
        for i in range(n_ch):
            ci = chains[i]
            if ci["arc"] < 80.0 or abs(ci["vxb"]) < 0.18:
                continue
            for j in range(n_ch):
                if i == j:
                    continue
                cj = chains[j]
                if cj["arc"] < 80.0 or abs(cj["vxt"]) < 0.18:
                    continue
                dy = cj["ty"] - ci["by"]
                if dy < -2.0 or dy > 24.0:
                    continue
                dx_signed = cj["tx"] - ci["bx"]
                abs_dx = abs(dx_signed)
                if abs_dx < 180.0 or abs_dx > 2200.0:
                    continue
                if ci["vxb"] * cj["vxt"] <= 0.0:
                    continue
                if dx_signed * ci["vxb"] >= 0.0:
                    continue
                cd = float(np.linalg.norm(ci["cb"] - cj["ct"])) if image is not None else 0.0
                if image is not None and cd > 48.0:
                    continue
                cost = abs(dy) + 8.0 * abs(math.atan(ci["vxb"]) - math.atan(cj["vxt"])) + (0.15 * cd if image is not None else 0.0)
                if cost < MAX_W_COST:
                    C[i, j] = cost

        slack = np.full((n_ch, n_ch), INF, dtype=np.float64)
        np.fill_diagonal(slack, MAX_W_COST)
        ri, ci_idx = linear_sum_assignment(np.hstack([C, slack]))
        edges = []
        for r_i, c_i in zip(ri.tolist(), ci_idx.tolist()):
            if c_i < n_ch and C[r_i, c_i] < MAX_W_COST:
                edges.append((float(C[r_i, c_i]), r_i, c_i))
        edges.sort()
        parent = list(range(n_ch))
        def find_r(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for _, u, v in edges:
            ru, rv = find_r(u), find_r(v)
            if ru != rv and u not in nxt and v not in prv:
                parent[rv] = ru
                nxt[u] = v
                prv[v] = u

    merged_chains = []
    vis = set()
    for pass_u in (True, False):
        for i in range(n_ch):
            if i not in vis and ((i not in prv) if pass_u else True):
                seq, cur = [], i
                while cur is not None and cur not in vis:
                    vis.add(cur)
                    seq.append(cur)
                    cur = nxt.get(cur)
                merged_chains.append(seq)

    scored = []
    for seq in merged_chains:
        total_arc = 0.0
        merged_parts: list[np.ndarray] = []
        for idx_s, c_idx in enumerate(seq):
            ch_parts = chains[c_idx]["parts"]
            total_arc += chains[c_idx]["arc"]
            if idx_s == 0:
                merged_parts.extend([p.copy() for p in ch_parts])
            elif wrap_mode == "chord":
                prev_end = merged_parts[-1][-1]
                next_beg = ch_parts[0][0]
                total_arc += float(np.hypot(next_beg[0] - prev_end[0], next_beg[1] - prev_end[1]))
                merged_parts[-1] = np.vstack([merged_parts[-1], ch_parts[0]])
                merged_parts.extend([p.copy() for p in ch_parts[1:]])
            else:
                merged_parts.extend([p.copy() for p in ch_parts])
        if total_arc < min_track_len:
            continue
        poly = []
        for idx_p, arr in enumerate(merged_parts):
            if idx_p > 0:
                poly.append(None)
            poly.extend(np.rint(arr).astype(int).tolist())
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
            scored.append((total_arc, poly))

    scored.sort(key=lambda t: -t[0])
    out, total_pts = [], 0
    for _, poly in scored[:MAX_CURVES]:
        n_pts = sum(1 for pt in poly if pt is not None)
        if total_pts + n_pts > MAX_POINTS:
            break
        out.append(poly)
        total_pts += n_pts
    return out


# Default & Preset Configurations for `extract_reeb_v9`
REEB_PRESETS = {
    "P0_v7_ref": dict(
        use_midpoint_ols=False,
        vel_win=8,
        non_destructive_stems=False,
        enable_y_stem_I4=False,
        max_stem_h=1200,
        max_super_zone_h=1500,
        max_hops=8,
        max_super_deg=28,
        wrap_mode="none",
        slot_pack=False,
    ),
    "V9a_midpoint_ols": dict(
        use_midpoint_ols=True,
        vel_win=36,
        non_destructive_stems=False,
        enable_y_stem_I4=False,
        max_stem_h=1200,
        max_super_zone_h=1500,
        max_hops=8,
        max_super_deg=28,
        wrap_mode="none",
        slot_pack=False,
    ),
    "V9b1_stem_bal": dict(
        use_midpoint_ols=True,
        vel_win=36,
        non_destructive_stems=True,
        enable_y_stem_I4=False,
        max_stem_h=2400,
        max_super_zone_h=3000,
        max_hops=10,
        max_super_deg=28,
        wrap_mode="none",
        slot_pack=False,
    ),
    "V9b2_stem_full_I4": dict(
        use_midpoint_ols=True,
        vel_win=36,
        non_destructive_stems=True,
        enable_y_stem_I4=True,
        max_stem_h=2400,
        max_super_zone_h=3000,
        max_hops=10,
        max_super_deg=28,
        wrap_mode="none",
        slot_pack=False,
    ),
    "V9c1_wrap_null": dict(
        use_midpoint_ols=True,
        vel_win=36,
        non_destructive_stems=True,
        enable_y_stem_I4=True,
        max_stem_h=2400,
        max_super_zone_h=3000,
        max_hops=10,
        max_super_deg=28,
        wrap_mode="null",
        slot_pack=False,
    ),
    "V9c2_wrap_chord": dict(
        use_midpoint_ols=True,
        vel_win=36,
        non_destructive_stems=True,
        enable_y_stem_I4=True,
        max_stem_h=2400,
        max_super_zone_h=3000,
        max_hops=10,
        max_super_deg=28,
        wrap_mode="chord",
        slot_pack=False,
    ),
    "V9c2_on_b1": dict(
        use_midpoint_ols=True,
        vel_win=36,
        non_destructive_stems=True,
        enable_y_stem_I4=False,
        max_stem_h=2400,
        max_super_zone_h=3000,
        max_hops=10,
        max_super_deg=28,
        wrap_mode="chord",
        slot_pack=False,
    ),
    "V9d_slot_pack": dict(
        use_midpoint_ols=True,
        vel_win=36,
        non_destructive_stems=True,
        enable_y_stem_I4=True,
        max_stem_h=2400,
        max_super_zone_h=3000,
        max_hops=10,
        max_super_deg=28,
        wrap_mode="chord",
        slot_pack=True,
    ),
    "V9d_slot_pack_b1": dict(
        use_midpoint_ols=True,
        vel_win=36,
        non_destructive_stems=True,
        enable_y_stem_I4=False,
        max_stem_h=2400,
        max_super_zone_h=3000,
        max_hops=10,
        max_super_deg=28,
        wrap_mode="chord",
        slot_pack=True,
    ),
}


def prepare_reeb_dag_cache(
    fg: np.ndarray,
    absorb_h: int = 8,
    stub_h: int = 3,
) -> dict:
    """Compute Pass-1 run DAG once per well so multiple Reeb v9 presets reuse it safely."""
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
        if top_junc and bot_junc and len(chain) <= absorb_h:
            is_junc[chain] = True
        elif (top_junc or bot_junc) and (in_deg[chain[0]] == 0 or out_deg[chain[-1]] == 0) and len(chain) <= stub_h:
            is_junc[chain] = True

    base_graph = _build_zones_and_chains(
        is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr
    )
    return {
        "empty": False,
        "run_y": run_y,
        "run_x0": run_x0,
        "run_x1": run_x1,
        "n_runs": n_runs,
        "in_edges": in_edges,
        "out_edges": out_edges,
        "in_deg": in_deg,
        "out_deg": out_deg,
        "eu_arr": eu_arr,
        "ev_arr": ev_arr,
        "base_is_junc": is_junc,
        "base_graph": base_graph,
    }


def extract_reeb_v9(
    fg: np.ndarray,
    image: np.ndarray | None = None,
    preset: str = "V9c2_wrap_chord",
    dag_cache: dict | None = None,
    **overrides,
) -> list:
    """Run any Reeb v9 preset (or override) on foreground mask `fg` and optional RGB `image`."""
    cfg = dict(REEB_PRESETS[preset])
    cfg.update(overrides)

    cache = dag_cache if dag_cache is not None else prepare_reeb_dag_cache(fg)
    if cache.get("empty", True):
        return []

    run_y = cache["run_y"]
    run_x0 = cache["run_x0"]
    run_x1 = cache["run_x1"]
    n_runs = cache["n_runs"]
    in_edges = cache["in_edges"]
    out_edges = cache["out_edges"]
    in_deg = cache["in_deg"]
    out_deg = cache["out_deg"]
    eu_arr = cache["eu_arr"]
    ev_arr = cache["ev_arr"]

    j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out = cache["base_graph"]
    use_midpoint = bool(cfg["use_midpoint_ols"])
    vel_win = int(cfg["vel_win"])
    non_destr = bool(cfg["non_destructive_stems"])
    enable_y_i4 = bool(cfg["enable_y_stem_I4"])
    max_stem_h = int(cfg["max_stem_h"])
    max_super_zone_h = int(cfg["max_super_zone_h"])
    max_hops = int(cfg["max_hops"])
    max_super_deg = int(cfg["max_super_deg"])
    max_zone_cost = float(cfg.get("max_zone_cost", 12.0))
    min_track_len = float(cfg.get("min_track_len", 120.0))
    gap_max = float(cfg.get("gap_max", 2500.0))
    gap_dx_base = float(cfg.get("gap_dx_base", 20.0))
    gap_dx_slope = float(cfg.get("gap_dx_slope", 0.08))
    col_max = float(cfg.get("col_max", 110.0))
    dp_tol = float(cfg.get("dp_tol", 1.0))
    wrap_mode = str(cfg.get("wrap_mode", "none"))
    do_slot_pack = bool(cfg.get("slot_pack", False))
    has_img = image is not None

    # Compute zone y-bounds on base graph
    z_ymin = np.full(n_zones, 1 << 30, dtype=np.int32)
    z_ymax = np.full(n_zones, -1, dtype=np.int32)
    for r_id in j_nodes.tolist():
        z = int(zone_of[r_id])
        y_val = int(run_y[r_id])
        if y_val < z_ymin[z]:
            z_ymin[z] = y_val
        if y_val > z_ymax[z]:
            z_ymax[z] = y_val

    # Pass 2: Shared-Stem Multiplicity BFS
    mult = [1] * len(chains_runs)
    if n_zones > 1 and max_stem_h > 8:
        max_m_cap = 3 if non_destr else 4
        f_in = [len(z_in[z]) for z in range(n_zones)]
        f_out = [len(z_out[z]) for z in range(n_zones)]
        for z_src in sorted(range(n_zones), key=lambda z: int(z_ymin[z])):
            while f_in[z_src] > f_out[z_src]:
                q, best_path, visited_z = deque([(z_src, 0, [])]), None, {z_src}
                while q:
                    z_cur, hops, path = q.popleft()
                    if hops >= max_hops:
                        continue
                    for cid in z_out[z_cur]:
                        if mult[cid] >= max_m_cap or len(chains_runs[cid]) > max_stem_h:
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
                if (
                    sum(1 for z in involved_zs for c in z_in[z] if c not in path_cids) > max_super_deg
                    or sum(1 for z in involved_zs for c in z_out[z] if c not in path_cids) > max_super_deg
                ):
                    break
                for cid in path_cids:
                    mult[cid] += 1
                f_out[z_src] += 1
                f_in[z_dst] += 1

        if (not non_destr) and any(m >= 2 for m in mult):
            is_junc = cache["base_is_junc"].copy()
            for cid, m in enumerate(mult):
                if m >= 2:
                    is_junc[chains_runs[cid]] = True
            j_nodes, zone_of, n_zones, chains_runs, c_in_z, c_out_z, z_in, z_out = _build_zones_and_chains(
                is_junc, n_runs, in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr
            )
            mult = [1] * len(chains_runs)
            z_ymin = np.full(n_zones, 1 << 30, dtype=np.int32)
            z_ymax = np.full(n_zones, -1, dtype=np.int32)
            for r_id in j_nodes.tolist():
                z, y_val = int(zone_of[r_id]), int(run_y[r_id])
                if y_val < z_ymin[z]:
                    z_ymin[z] = y_val
                if y_val > z_ymax[z]:
                    z_ymax[z] = y_val

    # Extract chain metadata once per cid
    base_meta = [
        _runs_to_polyline_and_meta(
            runs,
            run_y,
            run_x0,
            run_x1,
            has_top_zone=(c_in_z[cid] >= 0),
            has_bot_zone=(c_out_z[cid] >= 0),
            vel_win=vel_win,
            image=image,
            use_ols=use_midpoint,
        )
        for cid, runs in enumerate(chains_runs)
    ]

    # Guarded unbalanced Y-merge & Y-split I4 stem duplication (`non_destr` only)
    if non_destr and enable_y_i4 and n_zones >= 1:
        rem_in = [sum(mult[c] for c in z_in[z]) for z in range(n_zones)]
        rem_out = [sum(mult[c] for c in z_out[z]) for z in range(n_zones)]
        for z in range(n_zones):
            # Unbalanced Y-merge: >=2 substantial aligned branches merging into 1 stem
            if rem_in[z] > rem_out[z] and len(z_out[z]) == 1:
                c_stem = z_out[z][0]
                if mult[c_stem] == 1 and 60 <= len(chains_runs[c_stem]) <= max_stem_h:
                    aligned = 0
                    for c_i in z_in[z]:
                        if len(chains_runs[c_i]) >= 50 and base_meta[c_i]["arc"] >= 80.0:
                            if _zone_transition_cost(base_meta[c_i], base_meta[c_stem], use_midpoint, has_img) < 6.0:
                                aligned += 1
                    if aligned >= 2:
                        mult[c_stem] = 2
                        tot_h = len(chains_runs[c_stem])
                        cur_c = c_stem
                        vis_w = {cur_c}
                        while True:
                            z_nxt = c_out_z[cur_c]
                            if z_nxt < 0 or len(z_in[z_nxt]) != 1 or len(z_out[z_nxt]) != 1:
                                break
                            nxt_c = z_out[z_nxt][0]
                            if nxt_c in vis_w or mult[nxt_c] != 1 or tot_h + len(chains_runs[nxt_c]) > max_stem_h:
                                break
                            vis_w.add(nxt_c)
                            mult[nxt_c] = 2
                            tot_h += len(chains_runs[nxt_c])
                            cur_c = nxt_c
            # Unbalanced Y-split: 1 stem splitting into >=2 substantial aligned branches
            elif rem_out[z] > rem_in[z] and len(z_in[z]) == 1:
                c_stem = z_in[z][0]
                if mult[c_stem] == 1 and 60 <= len(chains_runs[c_stem]) <= max_stem_h:
                    aligned = 0
                    for c_o in z_out[z]:
                        if len(chains_runs[c_o]) >= 50 and base_meta[c_o]["arc"] >= 80.0:
                            if _zone_transition_cost(base_meta[c_stem], base_meta[c_o], use_midpoint, has_img) < 6.0:
                                aligned += 1
                    if aligned >= 2:
                        mult[c_stem] = 2
                        tot_h = len(chains_runs[c_stem])
                        cur_c = c_stem
                        vis_w = {cur_c}
                        while True:
                            z_prv = c_in_z[cur_c]
                            if z_prv < 0 or len(z_in[z_prv]) != 1 or len(z_out[z_prv]) != 1:
                                break
                            prv_c = z_in[z_prv][0]
                            if prv_c in vis_w or mult[prv_c] != 1 or tot_h + len(chains_runs[prv_c]) > max_stem_h:
                                break
                            vis_w.add(prv_c)
                            mult[prv_c] = 2
                            tot_h += len(chains_runs[prv_c])
                            cur_c = prv_c

    zone_row_runs: list[dict[int, list[int]]] = [{} for _ in range(n_zones)]
    for r_id in j_nodes.tolist():
        zone_row_runs[int(zone_of[r_id])].setdefault(int(run_y[r_id]), []).append(r_id)

    # Instantiate `mult[cid]` arc copies (1 copy in P0/V9a, m copies in V9b1/V9b2)
    arcs: list[dict] = []
    zone_in: dict[int, list[int]] = {}
    zone_out: dict[int, list[int]] = {}
    for cid, m_copies in enumerate(mult):
        in_z, out_z = c_in_z[cid], c_out_z[cid]
        bm = base_meta[cid]
        for _ in range(m_copies if non_destr else 1):
            a_id = len(arcs)
            arcs.append({
                "pts": bm["pts"],
                "arc": bm["arc"],
                "vx_top": bm["vx_top"],
                "vx_bot": bm["vx_bot"],
                "rms_top": bm["rms_top"],
                "rms_bot": bm["rms_bot"],
                "x_anc_top": bm["x_anc_top"],
                "x_anc_bot": bm["x_anc_bot"],
                "ang_top": bm["ang_top"],
                "ang_bot": bm["ang_bot"],
                "col_top": bm["col_top"],
                "col_bot": bm["col_bot"],
                "col_bot_eff": bm["col_bot"].copy(),
                "vx_parent": bm["vx_bot"],
                "col_all": bm["col_all"],
                "in_z": in_z,
                "out_z": out_z,
                "orig_cid": cid,
                "is_stem_clone": (non_destr and m_copies >= 2),
                "stem_len": bm["stem_len"],
            })
            if out_z >= 0:
                zone_in.setdefault(out_z, []).append(a_id)
            if in_z >= 0:
                zone_out.setdefault(in_z, []).append(a_id)

    if not arcs:
        return []

    z_order = _topo_sort_zones(n_zones, c_in_z, c_out_z, z_ymin) if non_destr else list(range(n_zones))

    next_arc, prev_arc, same_side_caps = {}, {}, []
    for zid in z_order:
        in_list = zone_in.get(zid, [])
        out_list = zone_out.get(zid, [])
        if non_destr:
            for a in in_list:
                if arcs[a]["is_stem_clone"] and a in prev_arc:
                    par = prev_arc[a]
                    arcs[a]["col_bot_eff"] = 0.80 * arcs[par]["col_bot_eff"] + 0.20 * arcs[a]["col_bot"]
                    arcs[a]["vx_parent"] = arcs[par]["vx_bot"]

        if len(in_list) == 2 and len(out_list) == 0:
            a0, a1 = in_list[0], in_list[1]
            if (not non_destr or arcs[a0]["orig_cid"] != arcs[a1]["orig_cid"]) and (
                abs(float(arcs[a0]["pts"][-1, 0] - arcs[a1]["pts"][-1, 0])) <= 80.0
                and (not has_img or float(np.linalg.norm(arcs[a0]["col_bot"] - arcs[a1]["col_bot"])) <= 95.0)
            ):
                same_side_caps.append((zid, 0, a0, a1))
            continue
        if len(in_list) == 0 and len(out_list) == 2:
            b0, b1 = out_list[0], out_list[1]
            if (not non_destr or arcs[b0]["orig_cid"] != arcs[b1]["orig_cid"]) and (
                abs(float(arcs[b0]["pts"][0, 0] - arcs[b1]["pts"][0, 0])) <= 80.0
                and (not has_img or float(np.linalg.norm(arcs[b0]["col_top"] - arcs[b1]["col_top"])) <= 95.0)
            ):
                same_side_caps.append((zid, 1, b0, b1))
            continue
        if not in_list or not out_list:
            continue

        ni, no = len(in_list), len(out_list)
        C = np.full((ni, no), INF, dtype=np.float64)
        for ii, a in enumerate(in_list):
            a_m = arcs[a]
            cola_eff = a_m["col_bot_eff"] if non_destr else None
            for jj, b in enumerate(out_list):
                if a == b:
                    continue
                C[ii, jj] = _zone_transition_cost(a_m, arcs[b], use_midpoint=use_midpoint, has_image=has_img, cola_override=cola_eff)

        slack = np.full((ni, ni), INF, dtype=np.float64)
        np.fill_diagonal(slack, max_zone_cost)
        ri, ci = linear_sum_assignment(np.hstack([C, slack]))
        for r_i, c_i in zip(ri.tolist(), ci.tolist()):
            if c_i < no and C[r_i, c_i] < max_zone_cost:
                a_id, b_id = in_list[r_i], out_list[c_i]
                next_arc[a_id] = b_id
                prev_arc[b_id] = a_id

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
                        if non_destr and arcs[u0]["orig_cid"] == arcs[u1]["orig_cid"]:
                            continue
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
        })
        arc_to_sc[seq[0]] = sc_idx
        arc_to_sc[seq[-1]] = sc_idx

    merged_alive = [True] * len(super_curves)
    for zid, is_top_cap, a0, a1 in same_side_caps:
        s0, s1 = arc_to_sc.get(a0, -1), arc_to_sc.get(a1, -1)
        if s0 < 0 or s1 < 0 or s0 == s1 or not (merged_alive[s0] and merged_alive[s1]):
            continue
        c0, c1 = super_curves[s0], super_curves[s1]
        if a0 not in (c0["head_arc"], c0["tail_arc"]) or a1 not in (c1["head_arc"], c1["tail_arc"]):
            continue
        a0_h = (c0["head_arc"] != c0["tail_arc"] and a0 == c0["head_arc"]) or (c0["head_arc"] == c0["tail_arc"] and is_top_cap == 1)
        a1_t = (c1["head_arc"] != c1["tail_arc"] and a1 == c1["tail_arc"]) or (c1["head_arc"] == c1["tail_arc"] and is_top_cap == 0)
        pts0, new_head = (c0["pts"][::-1], c0["tail_arc"]) if a0_h else (c0["pts"], c0["head_arc"])
        pts1, new_tail = (c1["pts"][::-1], c1["head_arc"]) if a1_t else (c1["pts"], c1["tail_arc"])
        comb = np.concatenate([pts0, pts1], axis=0)
        c0["pts"] = comb
        c0["arc"] = _arc_length(comb)
        c0["col"] = 0.5 * (c0["col"] + c1["col"])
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
            js = by_top[np.searchsorted(tys, by[i] - 15.0, "left"):np.searchsorted(tys, by[i] + gap_max, "right")]
            js = js[js != i]
            if len(js) == 0:
                continue
            gap = np.maximum(ty[js] - by[i], 0.0)
            dx = np.abs(tx[js] - bx[i])
            cd = np.linalg.norm(cols[js] - cols[i], axis=1)
            ok = (dx <= gap_dx_base + gap_dx_slope * gap) & ((not has_img) or (cd <= col_max))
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

    out = _link_wrap_chains(
        tracks=tracks,
        active_sc=active_sc,
        image=image,
        dp_tol=dp_tol,
        min_track_len=min_track_len,
        wrap_mode=wrap_mode,
    )
    if do_slot_pack:
        out, _ = slice_and_pack_window_slots(out, window_h=float(WINDOW), eps_y=0.6, round_decimals=0)
    return out


# --- Worker & Main Execution ---

STAGE_ORDER = [
    "P0_v7_ref",
    "V9a_midpoint_ols",
    "V9b1_stem_bal",
    "V9b2_stem_full_I4",
    "V9c1_wrap_null",
    "V9c2_wrap_chord",
    "V9c2_on_b1",
    "V9d_slot_pack",
    "V9d_slot_pack_b1",
]


def _process_png_well_worker(item: tuple) -> dict:
    wid, img_p, mask_p = item
    m_png = np.asarray(Image.open(mask_p), dtype=np.uint8)
    img_rgb = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    fg = m_png > 0
    del m_png

    dag_cache = prepare_reeb_dag_cache(fg, absorb_h=8, stub_h=3)
    pred_json: dict[str, str] = {}
    timings_ms: dict[str, float] = {}
    n_curves: dict[str, int] = {}

    for sk in STAGE_ORDER:
        t_s = time.perf_counter()
        if sk == "V9d_slot_pack":
            c_raw = prev_c2
            curves, _ = slice_and_pack_window_slots(c_raw, window_h=float(WINDOW), eps_y=0.6, round_decimals=0)
        elif sk == "V9d_slot_pack_b1":
            c_raw = prev_c2_b1
            curves, _ = slice_and_pack_window_slots(c_raw, window_h=float(WINDOW), eps_y=0.6, round_decimals=0)
        else:
            curves = extract_reeb_v9(fg, image=img_rgb, preset=sk, dag_cache=dag_cache)
            if sk == "V9c2_wrap_chord":
                prev_c2 = curves
            elif sk == "V9c2_on_b1":
                prev_c2_b1 = curves
        timings_ms[sk] = (time.perf_counter() - t_s) * 1000.0
        capped = [cap_part_length(c) for c in curves][:MAX_CURVES]
        n_curves[sk] = len(capped)
        pred_json[sk] = json.dumps(capped, separators=(",", ":"))

    del fg, img_rgb, dag_cache
    gc.collect()
    return {
        "wid": wid,
        "pred_json": pred_json,
        "timings_ms": timings_ms,
        "n_curves": n_curves,
    }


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

    lines: list[str] = []
    def emit(s: str = ""):
        print(s, flush=True)
        lines.append(s)

    # =========================================================================
    # PART 1: EXACT INTEGER SLOT RECYCLING GT PARITY CHECK ON ALL 415 B12 WELLS
    # =========================================================================
    emit(f"=== PART 1: INTEGER SLOT RECYCLING (`eps_y=0.6, round_decimals=0`) ON ALL {len(sol_full)} B12 GT WELLS ===")
    rows_gt_id, rows_gt_int_slot = [], []
    slot_cnts = []
    for r in sol_full.itertuples(index=False):
        wid = str(r.id)
        gt_c = json.loads(r.curves)
        c_id = [cap_part_length(c) for c in gt_c if sum(1 for p in c if p is not None) >= 2]
        c_slot, n_sl = slice_and_pack_window_slots(c_id, eps_y=0.6, perm_seed=SEED, round_decimals=0)
        slot_cnts.append(n_sl)
        js_id = json.dumps(c_id, separators=(",", ":"))
        js_sl = json.dumps(c_slot, separators=(",", ":"))
        metric._parse_curves(js_sl, metric.ParticipantVisibleError, f"int_slot:{wid}")
        rows_gt_id.append({"id": wid, "curves": js_id})
        rows_gt_int_slot.append({"id": wid, "curves": js_sl})

    pq_id = float(metric.score(sol_full, pd.DataFrame(rows_gt_id), "id", n_jobs=2))
    pq_sl = float(metric.score(sol_full, pd.DataFrame(rows_gt_int_slot), "id", n_jobs=2))
    emit(
        f"  gt_identity [b12-oracle-415]: {pq_id:.6f} | gt_int_slot_eps0.6: {pq_sl:.6f} "
        f"| slots med/p95/max={float(np.median(slot_cnts)):.1f}/{float(np.percentile(slot_cnts,95)):.1f}/{int(max(slot_cnts))}"
    )

    # =========================================================================
    # PART 2: INCREMENTAL `Reeb v9` PNG ABLATION ON `dev60` + `unseen150`
    # =========================================================================
    dev60 = sol_full.sample(min(60, len(sol_full)), random_state=0).reset_index(drop=True)
    dev60_ids = set(dev60["id"].astype(str))
    unseen355 = sol_full[~sol_full["id"].astype(str).isin(dev60_ids)].reset_index(drop=True)
    unseen150 = unseen355.sample(min(150, len(unseen355)), random_state=SEED).reset_index(drop=True)
    cohorts = [("dev60", "[b12-oracle]", dev60), ("unseen150", "[b12-oracle-unseen150]", unseen150)]
    eval_df = pd.concat([dev60, unseen150], ignore_index=True)

    tasks = [
        (str(r.id), os.path.join(b12_imgs, f"{r.id}.tif"), os.path.join(b12_masks, f"{r.id}.png"))
        for r in eval_df.itertuples(index=False)
    ]
    n_workers = min(4, max(2, os.cpu_count() or 2))
    results = []
    with mp.get_context("spawn").Pool(processes=n_workers, maxtasksperchild=6) as pool:
        for idx, res in enumerate(pool.imap(_process_png_well_worker, tasks), 1):
            results.append(res)
            if idx == 1 or idx % 30 == 0 or idx == len(tasks):
                emit(f"  Processed PNG Reeb v9 {idx}/{len(tasks)} wells ({(time.time()-t0)/60:.1f} min)")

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
        return (
            len(keys),
            float(np.mean([ref_map[w] for w in keys])),
            float(np.mean([cand_map[w] for w in keys])),
            float(diffs.mean()),
            float(bd.std(ddof=1)),
            float(lo),
            float(hi),
            float((bd > 0).mean()),
        )

    for coh_name, coh_tag, coh_df in cohorts:
        wids_c = [str(w) for w in coh_df["id"]]
        emit(f"\n=== PNG `Reeb v9` ON `{coh_name}` ({coh_tag}, `train_curves_b12.csv` / `curve_pq`, n={len(wids_c)}) ===")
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

        emit(f"  Paired bootstrap deltas on `{coh_name}` vs `P0_v7_ref`:")
        for sk in STAGE_ORDER[1:]:
            _, rm, cm, d, se, lo, hi, pval = _paired(pw_scores["P0_v7_ref"], pw_scores[sk], wids_c)
            emit(f"    {sk:19s} vs P0: {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")
        emit(f"  Sequential step deltas on `{coh_name}`:")
        for a_k, b_k in (
            ("P0_v7_ref", "V9a_midpoint_ols"),
            ("V9a_midpoint_ols", "V9b1_stem_bal"),
            ("V9b1_stem_bal", "V9b2_stem_full_I4"),
            ("V9b2_stem_full_I4", "V9c1_wrap_null"),
            ("V9b2_stem_full_I4", "V9c2_wrap_chord"),
            ("V9b1_stem_bal", "V9c2_on_b1"),
            ("V9c2_wrap_chord", "V9d_slot_pack"),
            ("V9c2_on_b1", "V9d_slot_pack_b1"),
        ):
            _, rm, cm, d, se, lo, hi, pval = _paired(pw_scores[a_k], pw_scores[b_k], wids_c)
            emit(f"    {b_k:19s} vs {a_k:17s}: {rm:.4f} -> {cm:.4f} | delta={d:+.4f} (SE={se:.4f}, CI=[{lo:+.4f}, {hi:+.4f}], P={pval:.4f})")

    out_p = Path("/kaggle/working/phase3b_reeb_v9_png_report.txt")
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nDONE in {(time.time()-t0)/60:.1f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
