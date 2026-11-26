"""Directed Depth-Sweep Horizontal-Run Reeb Graph Tracker (`curves_from_mask_reeb`).

Replaces fragile skeleton junction combinatorics on oscillating/crossing well logs:
1. Extracts horizontal foreground runs per row in vectorized NumPy (`O(H + R)`).
2. Builds the exact row-to-row 8-connected interval overlap DAG (`r_up -> r_dn`).
3. Separates clean 1-to-1 curve arcs (`in_deg <= 1, out_deg <= 1`) from multi-run
   Crossing/Overlap Zones `Z`, absorbing short inter-junction ripples (`<= absorb_h`).
4. Solves exact `M_in x M_out` Hungarian assignment across each Crossing Zone `Z`
   using extrapolated endpoint velocity `dx/dy`, slope angle, and foreground RGB color
   sampled strictly away from crossings. Stitches multiple crossing curves smoothly
   through shared zone pixels (ZERO exclusive edge locking!).
5. Handles local turn-around caps (`U`/`^` peaks) and links remaining vertical/dashed
   breaks with baseline-proven greedy Union-Find + `cap_part_length` (`1.5M px`).
"""
from __future__ import annotations

from collections import deque
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.morphology import skeletonize

MAX_CURVES = 300
MAX_POINTS = 4_800_000


def cap_part_length(poly: list, max_len: float = 1_500_000.0) -> list:
    """Insert `None` breaks inside any continuous part exceeding `max_len` px (keeps < MAX_CURVE_LENGTH=2M)."""
    out: list = []
    cur: list = []
    cur_len = 0.0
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
    if len(pts) < 2:
        return 0.0
    return float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())


def _simplify_poly(pts: np.ndarray, dp_tol: float) -> np.ndarray:
    """Fast Douglas-Peucker simplification via OpenCV (`cv2.approxPolyDP`)."""
    if len(pts) <= 2 or dp_tol <= 0.0:
        return pts
    simp = cv2.approxPolyDP(
        pts.astype(np.float32).reshape(-1, 1, 2),
        epsilon=float(dp_tol),
        closed=False,
    ).reshape(-1, 2).astype(np.float64)
    return simp if len(simp) >= 2 else pts[[0, -1]]


def _extract_runs(fg: np.ndarray, chunk_rows: int = 16384):
    """Chunked vectorized extraction of sorted horizontal foreground runs `[x0, x1]` (inclusive) per row."""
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
    """Build exact 8-connected row-to-row interval overlap graph in `O(R)` via two-pointer sweeps."""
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


def _runs_to_polyline_and_meta(
    runs: list[int],
    run_y: np.ndarray,
    run_x0: np.ndarray,
    run_x1: np.ndarray,
    has_top_zone: bool,
    has_bot_zone: bool,
    vel_win: int,
    image: np.ndarray | None,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Convert vertical run sequence into polyline (preserving wide horizontal runs) + velocities + RGB."""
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

    # Compute local horizontal velocities `vx_top` and `vx_bot` away from touching zones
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

    # Sample foreground RGB strictly from clean interior runs away from junction zones & thick overlap wedges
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


def _build_zones_and_chains(
    is_junc: np.ndarray,
    n_runs: int,
    in_edges: list[list[int]],
    out_edges: list[list[int]],
    in_deg: np.ndarray,
    out_deg: np.ndarray,
    eu_arr: np.ndarray,
    ev_arr: np.ndarray,
):
    """Group connected junction runs into Crossing Zones and extract maximal clean run chains between them."""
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
    """Filter scored polylines by minimum centerline confidence and enforce competition limits."""
    out = []
    total_pts = 0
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
    max_stem_h: int = 800,
    max_super_zone_h: int = 1000,
    max_hops: int = 6,
    max_super_deg: int = 24,
    enable_residual_caps: bool = True,
    vel_win: int = 8,
    max_zone_cost: float = 12.0,
    min_track_len: float = 120.0,
    gap_max: float = 1500.0,
    gap_dx_base: float = 14.0,
    gap_dx_slope: float = 0.06,
    col_max: float = 110.0,
    dp_tol: float = 1.0,
    return_stats: dict | None = None,
) -> list[tuple[float, float, list]]:
    """Shared Reeb Graph core returning `[(mean_conf, total_arc, poly), ...]`."""
    run_y, run_x0, run_x1, row_ptr, y_min, H_sub = _extract_runs(fg)
    n_runs = len(run_y)
    if n_runs < 10:
        return []

    in_edges, out_edges, in_deg, out_deg, eu_arr, ev_arr = _build_overlap_dag(
        run_x0, run_x1, row_ptr, H_sub
    )

    is_junc = (in_deg > 1) | (out_deg > 1)

    # Pass 1: absorb short inter-junction ripples (<= absorb_h) and dead-end stubs (<= stub_h)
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

    # Pass 2: Bounded Flow-Multiplicity Shared-Stem Contraction (merge -> shared stem -> split)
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

    # Extract Clean Arcs `A_0 .. A_{M-1}`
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

    # Solve exact M_in x M_out Hungarian matching across every Crossing Zone Z
    next_arc: dict[int, int] = {}
    prev_arc: dict[int, int] = {}
    same_side_caps: list[tuple[int, int, int, int]] = []  # (zid, is_top_cap, a0, a1)

    for zid in range(n_zones):
        in_list = zone_in.get(zid, [])
        out_list = zone_out.get(zid, [])
        if len(in_list) == 2 and len(out_list) == 0:
            # Pure bottom `U` cap connecting two incoming downward branches
            a0, a1 = in_list[0], in_list[1]
            dx_cap = abs(float(arcs[a0]["pts"][-1, 0] - arcs[a1]["pts"][-1, 0]))
            cd_cap = float(np.linalg.norm(arcs[a0]["col_bot"] - arcs[a1]["col_bot"]))
            if dx_cap <= 80.0 and (image is None or cd_cap <= 95.0):
                same_side_caps.append((zid, 0, a0, a1))
            continue
        if len(in_list) == 0 and len(out_list) == 2:
            # Pure top `^` cap connecting two outgoing branches
            b0, b1 = out_list[0], out_list[1]
            dx_cap = abs(float(arcs[b0]["pts"][0, 0] - arcs[b1]["pts"][0, 0]))
            cd_cap = float(np.linalg.norm(arcs[b0]["col_top"] - arcs[b1]["col_top"]))
            if dx_cap <= 80.0 and (image is None or cd_cap <= 95.0):
                same_side_caps.append((zid, 1, b0, b1))
            continue
        if not in_list or not out_list:
            continue

        ni, no = len(in_list), len(out_list)
        INF = 1e6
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
                    # Clamp linearly extrapolated position into nearest foreground run of zone Z on row yr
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

    # Stitch continuous chains across Crossing Zones first (keeping `None` gaps only for post-pass)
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

    # Assemble stitched polyline points across crossings
    super_curves = []
    arc_to_sc: dict[int, int] = {}
    for seq in stitched_seqs:
        pts_blocks = []
        col_blocks = []
        arc_sum = 0.0
        for idx_s, a_id in enumerate(seq):
            if idx_s > 0:
                prev_id = seq[idx_s - 1]
                zid = arcs[prev_id]["out_z"]
                bp = _zone_bridge_pts(zid, arcs[prev_id]["pts"][-1], arcs[a_id]["pts"][0])
                if bp is not None:
                    pts_blocks.append(bp)
                    arc_sum += _arc_length(bp)
            pts_blocks.append(arcs[a_id]["pts"])
            col_blocks.append(arcs[a_id]["col_all"])
            arc_sum += arcs[a_id]["arc"]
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

    # Generalized U / ^ cap merging across pure cap zones and residual unmatched turnaround pairs
    merged_alive = [True] * len(super_curves)
    caps_merged = 0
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
        caps_merged += 1

    active_sc = [sc for idx, sc in enumerate(super_curves) if merged_alive[idx]]

    # Post-pass: baseline-compatible vertical/dashed gap linking + DP simplification + 1.5M length guard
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


def curves_from_mask_reeb(
    mask: np.ndarray,
    image: np.ndarray | None = None,
    absorb_h: int = 8,
    stub_h: int = 3,
    max_stem_h: int = 800,
    max_super_zone_h: int = 1000,
    max_hops: int = 6,
    max_super_deg: int = 24,
    enable_residual_caps: bool = True,
    vel_win: int = 8,
    max_zone_cost: float = 12.0,
    min_track_len: float = 120.0,
    gap_max: float = 1500.0,
    gap_dx_base: float = 14.0,
    gap_dx_slope: float = 0.06,
    col_max: float = 110.0,
    dp_tol: float = 1.0,
    pre_thin: bool = False,
    return_stats: dict | None = None,
) -> list:
    """Extract continuous curves from binary `mask` via Directed Depth-Sweep Reeb Graph decomposition."""
    fg = mask > 0
    if pre_thin:
        fg = skeletonize_cropped(fg)
    scored_tracks = _extract_reeb_core(
        fg,
        image=image,
        prob_u8=None,
        absorb_h=absorb_h,
        stub_h=stub_h,
        max_stem_h=max_stem_h,
        max_super_zone_h=max_super_zone_h,
        max_hops=max_hops,
        max_super_deg=max_super_deg,
        enable_residual_caps=enable_residual_caps,
        vel_win=vel_win,
        max_zone_cost=max_zone_cost,
        min_track_len=min_track_len,
        gap_max=gap_max,
        gap_dx_base=gap_dx_base,
        gap_dx_slope=gap_dx_slope,
        col_max=col_max,
        dp_tol=dp_tol,
        return_stats=return_stats,
    )
    out = []
    total_pts = 0
    for _, _, poly in scored_tracks[:MAX_CURVES]:
        n_pts = sum(1 for pt in poly if pt is not None)
        if total_pts + n_pts > MAX_POINTS:
            break
        out.append(poly)
        total_pts += n_pts
    return out


def extract_scored_curves_reeb(
    prob_u8: np.ndarray,
    image: np.ndarray | None = None,
    pixel_thresh: float = 0.32,
    lo_thresh: float | None = 0.20,
    pre_thin: bool = False,
    **reeb_kwargs,
) -> list[tuple[float, float, list]]:
    """Extract confidence-scored curves `[(mean_conf, total_arc, poly), ...]` from uint8 probability map."""
    fg = hysteresis_mask(prob_u8, hi_thr=pixel_thresh, lo_thr=lo_thresh)
    if pre_thin:
        fg = skeletonize_cropped(fg)
    return _extract_reeb_core(fg, image=image, prob_u8=prob_u8, **reeb_kwargs)
