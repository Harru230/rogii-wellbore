"""Phase 4: Non-Destructive Reeb Graph -> 5-Fold OOF GBDT Linker -> `SimpleMinCostFlow` (`k=2`) -> 2-Round Window Ranker."""
from __future__ import annotations

from collections import deque
import heapq
import math
import os
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import csc_matrix
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from src.curve_pq import (
    MIN_LEN,
    PAIR_F_MIN,
    STEP,
    TAU,
    WINDOW,
    _Parts,
    _Sampled,
    _assign,
    _pair_f,
    _parse_curves,
    _parse_zone,
    _prepare_sampled,
    _sample_curve,
)
from src.reeb_v9_fast import (
    INF,
    REF_CONF,
    SEL_HI,
    SEL_LO,
    _arc_length,
    _build_overlap_dag_guarded,
    _build_zones_and_chains,
    _compute_all_run_centroids,
    _extract_runs,
    _parts_median_rgb,
    _simplify_poly,
    _slice_parts_y,
    carve_valley_prob_u8,
    hysteresis_mask,
    pack_window_pieces_to_slots,
    slice_curves_by_window,
    split_bimodal_runs_fast,
)

cv2.setNumThreads(1)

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

EDGE_FEATURE_NAMES_V2_EXTRA: tuple[str, ...] = (
    "bridge_jump_mean",
    "bridge_jump_max",
    "v2_tan_align_out_i",
    "v2_tan_align_in_j",
    "v2_tan_align_ij",
    "v2_tan_dual_spread_mid",
)
EDGE_FEATURE_NAMES_PLUS: tuple[str, ...] = EDGE_FEATURE_NAMES + EDGE_FEATURE_NAMES_V2_EXTRA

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

R2_CLUSTER_FEATURE_NAMES: tuple[str, ...] = (
    "dup_cluster_size",
    "dup_cluster_n_sources",
    "dup_cluster_r1_rank",
    "dup_cluster_r1_diff_best",
    "dup_cluster_shared_ge2",
    "cand_source_code",
)
R2_FEATURE_NAMES_PLUS: tuple[str, ...] = R2_FEATURE_NAMES + R2_CLUSTER_FEATURE_NAMES

SOURCE_TAG_TO_CODE: dict[str, float] = {
    "mcf_k2": 0.0,
    "c4b_c10": 1.0,
    "c4b_ens": 2.0,
    "v3_emb": 3.0,
}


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
    emb_i8: np.ndarray | None = None,
    gt_curves_oracle: Any = None,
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
    if gt_curves_oracle is not None:
        from src.claude_diagnostics import split_runs_by_gt_oracle

        run_y, run_x0, run_x1, row_ptr, split_side, valley_x = split_runs_by_gt_oracle(
            run_y,
            run_x0,
            run_x1,
            row_ptr,
            y_min,
            H_sub,
            gt_curves_oracle,
            split_side=split_side,
            valley_x=valley_x,
            tau=4.0,
        )
    if emb_i8 is not None:
        from src.v3b_embedding import split_runs_by_embedding

        run_y, run_x0, run_x1, row_ptr, split_side, valley_x = split_runs_by_embedding(
            run_y,
            run_x0,
            run_x1,
            row_ptr,
            y_min,
            H_sub,
            emb_i8,
            split_side=split_side,
            valley_x=valley_x,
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


def _euclid3(a: np.ndarray, b: np.ndarray) -> float:
    d0 = float(a[0]) - float(b[0])
    d1 = float(a[1]) - float(b[1])
    d2 = float(a[2]) - float(b[2])
    return math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)


def _v7_zone_cost_arcs(ai: dict, aj: dict, has_img: bool) -> float:
    dy_raw = aj["y_top"] - ai["y_bot"]
    if dy_raw < -2.0:
        return INF
    dy = max(1.0, dy_raw)
    dx_raw = abs(aj["x_top"] - ai["x_bot"])
    cd = _euclid3(ai["col_bot"], aj["col_top"]) if has_img else 0.0
    dy_ext = min(dy, 6.0)
    err_f = min(abs(aj["x_top"] - (ai["x_bot"] + ai["vx_bot_8"] * dy_ext)), dx_raw)
    err_b = min(abs(ai["x_bot"] - (aj["x_top"] - aj["vx_top_8"] * dy_ext)), dx_raw)
    pos_err = 0.5 * (err_f + err_b) / max(8.0, dy)
    ang_w = 1.4 * math.exp(-max(0.0, dy - 6.0) / 14.0)
    cost = ang_w * abs(ai["ang_bot_8"] - aj["ang_top_8"]) + 0.55 * min(pos_err, 6.0)
    if has_img:
        cost += 5.0 * cd / 255.0
    return float(min(cost, 50.0))


def _pair_heuristic_cost(ai: dict, aj: dict, etype: int, has_img: bool) -> float:
    dy = aj["y_top"] - ai["y_bot"]
    dx_signed = aj["x_top"] - ai["x_bot"]
    abs_dx = abs(dx_signed)
    cd = _euclid3(ai["col_bot"], aj["col_top"]) if has_img else 0.0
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


def _sample_v2_dual_tangents(
    tan_arr: np.ndarray | None,
    x: float,
    y: float,
    H_i: int,
    W_i: int,
    tan_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample normalized `(u_left, u_right)` 2D tangent vectors at `(x, y)` from `tan_i8` `(4, H, W)`."""
    z = np.zeros(2, dtype=np.float64)
    if tan_arr is None or H_i <= 0 or W_i <= 0:
        return z, z
    xi = int(np.clip(round(float(x)), 0, W_i - 1))
    yi = int(np.clip(round(float(y)), 0, H_i - 1))
    v = tan_arr[:, yi, xi].astype(np.float64) * tan_scale
    ul = v[0:2]
    ur = v[2:4]
    nl = float(np.hypot(ul[0], ul[1]))
    nr = float(np.hypot(ur[0], ur[1]))
    ul_n = ul / nl if nl > 1e-3 else z
    ur_n = ur / nr if nr > 1e-3 else z
    return ul_n, ur_n


def enumerate_candidate_edges(
    graph: dict[str, Any],
    image: np.ndarray | None = None,
    prob_u8: np.ndarray | None = None,
    valley_u8: np.ndarray | None = None,
    max_gap_cands: int = 6,
    max_wrap_cands: int = 4,
    jump_u8: np.ndarray | None = None,
    tan_i8: np.ndarray | None = None,
    use_v2_extra: bool = False,
) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    """Generate strict-DAG candidate edges `(i, j, edge_type)` and `(E, F)` float32 features."""
    n_feat = len(EDGE_FEATURE_NAMES_PLUS) if use_v2_extra else len(EDGE_FEATURE_NAMES)
    arcs = graph.get("arcs", [])
    n_arcs = len(arcs)
    if graph.get("empty", True) or n_arcs < 2:
        return [], np.zeros((0, n_feat), dtype=np.float32)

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
                cd = _euclid3(ai["col_bot"], aj["col_top"]) if has_img else 0.0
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
        return [], np.zeros((0, n_feat), dtype=np.float32)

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

    t_samp = np.linspace(0.06, 0.94, 16, dtype=np.float64)[None, :]
    H_i, W_i = graph["image_hw"]
    X = np.zeros((n_e, n_feat), dtype=np.float32)
    n_base = len(EDGE_FEATURE_NAMES)
    tan_scale = (1.0 / 127.0) if (tan_i8 is not None and np.issubdtype(tan_i8.dtype, np.integer)) else 1.0

    # Pre-extract per-arc arrays once so edge features are computed in vectorized chunks
    a_y_bot = np.array([a["y_bot"] for a in arcs], dtype=np.float64)
    a_x_bot = np.array([a["x_bot"] for a in arcs], dtype=np.float64)
    a_arc = np.array([a["arc"] for a in arcs], dtype=np.float64)
    a_smult = np.array([a["stem_mult"] for a in arcs], dtype=np.float64)
    a_mconf = np.array([a["mean_conf"] for a in arcs], dtype=np.float64)
    a_mens = np.array([a.get("mean_ens", a["mean_conf"]) for a in arcs], dtype=np.float64)
    a_medw = np.array([a["med_w"] for a in arcs], dtype=np.float64)
    a_vxt6 = np.array([a["vx_top_6"] for a in arcs], dtype=np.float64)
    a_vxt20 = np.array([a["vx_top_20"] for a in arcs], dtype=np.float64)
    a_vxt40 = np.array([a["vx_top_40"] for a in arcs], dtype=np.float64)
    a_vxb6 = np.array([a["vx_bot_6"] for a in arcs], dtype=np.float64)
    a_vxb20 = np.array([a["vx_bot_20"] for a in arcs], dtype=np.float64)
    a_vxb40 = np.array([a["vx_bot_40"] for a in arcs], dtype=np.float64)
    a_angt6 = np.arctan(a_vxt6)
    a_angt20 = np.arctan(a_vxt20)
    a_angt40 = np.arctan(a_vxt40)
    a_angb6 = np.arctan(a_vxb6)
    a_angb20 = np.arctan(a_vxb20)
    a_angb40 = np.arctan(a_vxb40)
    a_col_top = np.array([a["col_top"] for a in arcs], dtype=np.float64)
    a_col_bot = np.array([a["col_bot"] for a in arcs], dtype=np.float64)
    a_lab_top = np.array([a["lab_top"] for a in arcs], dtype=np.float64)
    a_lab_bot = np.array([a["lab_bot"] for a in arcs], dtype=np.float64)
    a_utop = np.array([a["u_top"] for a in arcs], dtype=np.float64)
    a_ubot = np.array([a["u_bot"] for a in arcs], dtype=np.float64)

    ce_arr = np.asarray(cand_edges, dtype=np.int32)
    bc_arr = np.asarray(base_costs, dtype=np.float32)
    max_x = max(0, W_i - 1)
    max_y = max(0, H_i - 1)
    chunk_sz = 4096

    for s0 in range(0, n_e, chunk_sz):
        s1 = min(n_e, s0 + chunk_sz)
        ii = ce_arr[s0:s1, 0]
        jj = ce_arr[s0:s1, 1]
        et = ce_arr[s0:s1, 2]

        yi_b, xi_b = a_y_bot[ii], a_x_bot[ii]
        yj_t, xj_t = y_tops[jj], x_tops[jj]
        dy = yj_t - yi_b
        dy_e = np.maximum(1.0, dy)
        dx_signed = xj_t - xi_b
        abs_dx = np.abs(dx_signed)
        chord_dist = np.hypot(dx_signed, dy)

        dy_c6 = np.minimum(dy_e, 6.0)
        vxb6_i, vxt6_j = a_vxb6[ii], a_vxt6[jj]
        vxb20_i, vxt20_j = a_vxb20[ii], a_vxt20[jj]
        vxb40_i, vxt40_j = a_vxb40[ii], a_vxt40[jj]

        ef_c6 = np.minimum(np.abs(xj_t - (xi_b + vxb6_i * dy_c6)), abs_dx)
        eb_c6 = np.minimum(np.abs(xi_b - (xj_t - vxt6_j * dy_c6)), abs_dx)
        err_c6 = 0.5 * (ef_c6 + eb_c6) / np.maximum(8.0, dy_e)

        cap_e = np.maximum(100.0, 2.0 * abs_dx)
        ef_6 = np.minimum(np.abs(xj_t - (xi_b + vxb6_i * dy_e)), cap_e)
        eb_6 = np.minimum(np.abs(xi_b - (xj_t - vxt6_j * dy_e)), cap_e)
        ef_20 = np.minimum(np.abs(xj_t - (xi_b + vxb20_i * dy_e)), cap_e)
        eb_20 = np.minimum(np.abs(xi_b - (xj_t - vxt20_j * dy_e)), cap_e)
        ef_40 = np.minimum(np.abs(xj_t - (xi_b + vxb40_i * dy_e)), cap_e)
        eb_40 = np.minimum(np.abs(xi_b - (xj_t - vxt40_j * dy_e)), cap_e)

        if has_img:
            rgb_dist = np.linalg.norm(a_col_bot[ii] - a_col_top[jj], axis=1)
            lab_de = np.linalg.norm(a_lab_bot[ii] - a_lab_top[jj], axis=1)
        else:
            rgb_dist = np.zeros(s1 - s0, dtype=np.float64)
            lab_de = np.zeros(s1 - s0, dtype=np.float64)

        xs = np.clip(np.rint(xi_b[:, None] + dx_signed[:, None] * t_samp).astype(np.int32), 0, max_x)
        ys = np.clip(np.rint(yi_b[:, None] + dy[:, None] * t_samp).astype(np.int32), 0, max_y)
        if prob_u8 is not None:
            p_b = prob_u8[ys, xs].astype(np.float32) * np.float32(1.0 / 255.0)
            b_pmean = p_b.mean(axis=1)
            b_pmin = p_b.min(axis=1)
        else:
            b_pmean = np.zeros(s1 - s0, dtype=np.float32)
            b_pmin = np.zeros(s1 - s0, dtype=np.float32)
        b_vmax = (valley_u8[ys, xs].max(axis=1).astype(np.float32) / 255.0) if valley_u8 is not None else np.zeros(s1 - s0, dtype=np.float32)
        b_ink = (image[ys, xs].min(axis=2) < 190).mean(axis=1).astype(np.float32) if has_img else np.zeros(s1 - s0, dtype=np.float32)

        valid_cd = chord_dist > 1e-3
        ux = np.where(valid_cd, dx_signed / np.where(valid_cd, chord_dist, 1.0), 0.0)
        uy = np.where(valid_cd, dy / np.where(valid_cd, chord_dist, 1.0), 0.0)
        ub_i = a_ubot[ii]
        ut_j = a_utop[jj]
        has_ub = (ub_i[:, 0] != 0.0) | (ub_i[:, 1] != 0.0)
        has_ut = (ut_j[:, 0] != 0.0) | (ut_j[:, 1] != 0.0)
        u_cos = np.where(valid_cd & has_ub, ub_i[:, 0] * ux + ub_i[:, 1] * uy, 0.0) + np.where(
            valid_cd & has_ut, -(ut_j[:, 0] * ux + ut_j[:, 1] * uy), 0.0
        )

        mconf_i, mconf_j = a_mconf[ii], a_mconf[jj]
        den_e = np.maximum(8.0, dy_e)
        Xb = X[s0:s1, :n_base]
        Xb[:, 0] = (et == 0).astype(np.float32)
        Xb[:, 1] = (et == 1).astype(np.float32)
        Xb[:, 2] = (et == 2).astype(np.float32)
        Xb[:, 3] = dy.astype(np.float32)
        Xb[:, 4] = dx_signed.astype(np.float32)
        Xb[:, 5] = abs_dx.astype(np.float32)
        Xb[:, 6] = chord_dist.astype(np.float32)
        Xb[:, 7] = a_arc[ii].astype(np.float32)
        Xb[:, 8] = a_arc[jj].astype(np.float32)
        Xb[:, 9] = np.minimum(a_arc[ii], a_arc[jj]).astype(np.float32)
        Xb[:, 10] = a_smult[ii].astype(np.float32)
        Xb[:, 11] = a_smult[jj].astype(np.float32)
        Xb[:, 12] = mconf_i.astype(np.float32)
        Xb[:, 13] = mconf_j.astype(np.float32)
        Xb[:, 14] = err_c6.astype(np.float32)
        Xb[:, 15] = (0.5 * (ef_6 + eb_6) / den_e).astype(np.float32)
        Xb[:, 16] = (0.5 * (ef_20 + eb_20) / den_e).astype(np.float32)
        Xb[:, 17] = (0.5 * (ef_40 + eb_40) / den_e).astype(np.float32)
        Xb[:, 18] = np.abs(a_angb6[ii] - a_angt6[jj]).astype(np.float32)
        Xb[:, 19] = np.abs(a_angb20[ii] - a_angt20[jj]).astype(np.float32)
        Xb[:, 20] = np.abs(a_angb40[ii] - a_angt40[jj]).astype(np.float32)
        Xb[:, 21] = rgb_dist.astype(np.float32)
        Xb[:, 22] = lab_de.astype(np.float32)
        Xb[:, 23] = np.abs(a_medw[ii] - a_medw[jj]).astype(np.float32)
        Xb[:, 24] = (vxb20_i * vxt20_j).astype(np.float32)
        Xb[:, 25] = (-dx_signed * vxb20_i).astype(np.float32)
        Xb[:, 26] = b_pmean
        Xb[:, 27] = b_pmin
        Xb[:, 28] = b_vmax
        Xb[:, 29] = b_ink
        Xb[:, 30] = u_cos.astype(np.float32)
        Xb[:, 31] = rank_out[s0:s1]
        Xb[:, 32] = margin_out[s0:s1]
        Xb[:, 33] = rank_in[s0:s1]
        Xb[:, 34] = margin_in[s0:s1]
        Xb[:, 35] = bc_arr[s0:s1]
        Xb[:, 36] = a_mens[ii].astype(np.float32)
        Xb[:, 37] = a_mens[jj].astype(np.float32)
        Xb[:, 38] = np.abs(mconf_i - mconf_j).astype(np.float32)

        if use_v2_extra:
            if jump_u8 is not None:
                j_b = jump_u8[ys, xs].astype(np.float32) * np.float32(1.0 / 255.0)
                j_mean = j_b.mean(axis=1)
                j_max = j_b.max(axis=1)
            else:
                j_mean = np.zeros(s1 - s0, dtype=np.float32)
                j_max = np.zeros(s1 - s0, dtype=np.float32)
            if tan_i8 is not None and H_i > 0 and W_i > 0:
                def _batch_tan(px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    xi_t = np.clip(np.rint(px).astype(np.int32), 0, max_x)
                    yi_t = np.clip(np.rint(py).astype(np.int32), 0, max_y)
                    v = tan_i8[:, yi_t, xi_t].astype(np.float64) * tan_scale  # (4, chunk)
                    ul, ur = v[0:2], v[2:4]
                    nl = np.hypot(ul[0], ul[1])
                    nr = np.hypot(ur[0], ur[1])
                    ul_n = np.where(nl[None, :] > 1e-3, ul / np.where(nl[None, :] > 1e-3, nl[None, :], 1.0), 0.0)
                    ur_n = np.where(nr[None, :] > 1e-3, ur / np.where(nr[None, :] > 1e-3, nr[None, :], 1.0), 0.0)
                    return ul_n.T, ur_n.T  # (chunk, 2)

                uli, uri = _batch_tan(xi_b, yi_b)
                ulj, urj = _batch_tan(xj_t, yj_t)
                ulm, urm = _batch_tan(0.5 * (xi_b + xj_t), 0.5 * (yi_b + yj_t))
                al_out = np.where(
                    valid_cd,
                    np.maximum(uli[:, 0] * ux + uli[:, 1] * uy, uri[:, 0] * ux + uri[:, 1] * uy),
                    0.0,
                )
                al_in = np.where(
                    valid_cd,
                    np.maximum(ulj[:, 0] * ux + ulj[:, 1] * uy, urj[:, 0] * ux + urj[:, 1] * uy),
                    0.0,
                )
                al_ij = np.where(
                    valid_cd,
                    np.maximum(
                        np.maximum(uli[:, 0] * ulj[:, 0] + uli[:, 1] * ulj[:, 1], uli[:, 0] * urj[:, 0] + uli[:, 1] * urj[:, 1]),
                        np.maximum(uri[:, 0] * ulj[:, 0] + uri[:, 1] * ulj[:, 1], uri[:, 0] * urj[:, 0] + uri[:, 1] * urj[:, 1]),
                    ),
                    0.0,
                )
                has_mid = valid_cd & (np.hypot(ulm[:, 0], ulm[:, 1]) > 1e-3) & (np.hypot(urm[:, 0], urm[:, 1]) > 1e-3)
                spread_mid = np.where(has_mid, 1.0 - (ulm[:, 0] * urm[:, 0] + ulm[:, 1] * urm[:, 1]), 0.0)
            else:
                al_out = np.zeros(s1 - s0, dtype=np.float64)
                al_in = np.zeros(s1 - s0, dtype=np.float64)
                al_ij = np.zeros(s1 - s0, dtype=np.float64)
                spread_mid = np.zeros(s1 - s0, dtype=np.float64)

            Xp = X[s0:s1, n_base:]
            Xp[:, 0] = j_mean
            Xp[:, 1] = j_max
            Xp[:, 2] = np.clip(al_out, -1.0, 1.0).astype(np.float32)
            Xp[:, 3] = np.clip(al_in, -1.0, 1.0).astype(np.float32)
            Xp[:, 4] = np.clip(al_ij, -1.0, 1.0).astype(np.float32)
            Xp[:, 5] = spread_mid.astype(np.float32)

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

    gt_info: list[tuple[float, float, float, float, cKDTree]] = []
    q_bound = float(TAU) + 1e-6
    for arrays in gt_parsed:
        pts_g, _ = _sample_curve(arrays)
        if len(pts_g) >= 2:
            gx0 = float(pts_g[:, 0].min()) - q_bound
            gx1 = float(pts_g[:, 0].max()) + q_bound
            gy0 = float(pts_g[:, 1].min()) - q_bound
            gy1 = float(pts_g[:, 1].max()) + q_bound
            gt_info.append((gx0, gx1, gy0, gy1, cKDTree(pts_g, balanced_tree=False, compact_nodes=False)))
    n_gt = len(gt_info)
    if n_gt == 0:
        return np.zeros(n_e, dtype=np.int32)

    arc_sampled = [_sample_curve([a["pts"]])[0] for a in arcs]
    arc_lens = np.array([len(p) for p in arc_sampled], dtype=np.int64)
    ax0 = np.array([float(p[:, 0].min()) if len(p) else 0.0 for p in arc_sampled], dtype=np.float64)
    ax1 = np.array([float(p[:, 0].max()) if len(p) else -1.0 for p in arc_sampled], dtype=np.float64)
    ay0 = np.array([float(p[:, 1].min()) if len(p) else 0.0 for p in arc_sampled], dtype=np.float64)
    ay1 = np.array([float(p[:, 1].max()) if len(p) else -1.0 for p in arc_sampled], dtype=np.float64)

    cov_mat = np.zeros((n_arcs, n_gt), dtype=np.float32)
    for g_idx, (gx0, gx1, gy0, gy1, gt_tree) in enumerate(gt_info):
        cand_arcs = np.flatnonzero((arc_lens > 0) & (ax1 >= gx0) & (ax0 <= gx1) & (ay1 >= gy0) & (ay0 <= gy1))
        if len(cand_arcs) == 0:
            continue
        sub_pts = np.vstack([arc_sampled[idx] for idx in cand_arcs])
        sub_lens = arc_lens[cand_arcs]
        sub_offs = np.empty(len(sub_lens), dtype=np.int64)
        sub_offs[0] = 0
        if len(sub_lens) > 1:
            np.cumsum(sub_lens[:-1], out=sub_offs[1:])
        dists, _ = gt_tree.query(sub_pts, distance_upper_bound=q_bound)
        hits = np.isfinite(dists).astype(np.int32)
        hit_counts = np.add.reduceat(hits, sub_offs)
        cov_mat[cand_arcs, g_idx] = hit_counts.astype(np.float32) / sub_lens.astype(np.float32)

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
    out_flow_info: dict[str, Any] | None = None,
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
    if out_flow_info is not None:
        out_flow_info["arc_flow_tot"] = list(arc_flow_tot)
        out_flow_info["arc_allow_k2"] = [bool(enable_k2 and int(a["stem_mult"]) >= 2) for a in arcs]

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
                src_tag = str(tr.get("source_tag") or "").strip()
                if not src_tag:
                    if float(tr.get("source_is_ens", 0.0)) > 0.5:
                        src_tag = "c4b_ens"
                    elif float(tr.get("source_is_s5", 0.0)) > 0.5:
                        src_tag = "c4b_c10"
                    else:
                        src_tag = "mcf_k2"
                win_cands.setdefault(k, []).append({
                    "track_idx": tr_idx,
                    "source_tag": src_tag,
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
            kc_tree = kc.get("tree")
            if kc_tree is None:
                kc_tree = cKDTree(kc["pts_sampled"], balanced_tree=False, compact_nodes=False)
                kc["tree"] = kc_tree
            dists, _ = kc_tree.query(pts, distance_upper_bound=TAU + 1e-6)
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


def _cand_source_tag(cand: dict[str, Any]) -> str:
    tag = str(cand.get("source_tag") or "").strip()
    if tag:
        return tag
    feat = cand.get("feat_r1")
    if feat is not None and len(feat) > 25:
        if float(feat[25]) > 0.5:
            return "c4b_ens"
        if float(feat[19]) > 0.5:
            return "c4b_c10"
    return "mcf_k2"


def _compute_window_dup_cluster_features(
    cands_ordered: list[dict[str, Any]],
    r1_scores: np.ndarray,
    tau: float = TAU,
    bidir_ov_thr: float = 0.60,
) -> np.ndarray:
    """Cluster overlapping candidates (`>= bidir_ov_thr` both ways at `<= tau`) and emit fusion features."""
    m = len(cands_ordered)
    out = np.zeros((m, len(R2_CLUSTER_FEATURE_NAMES)), dtype=np.float32)
    if m == 0:
        return out

    tags = [_cand_source_tag(c) for c in cands_ordered]
    adj: list[list[int]] = [[] for _ in range(m)]
    reach = float(tau) + 1e-6
    pts_sub = [np.asarray(c["pts_sampled"], dtype=np.float64)[::4] for c in cands_ordered]
    trees: list[cKDTree | None] = []
    bboxes: list[tuple[float, float, float, float] | None] = []
    for p in pts_sub:
        if len(p) == 0:
            trees.append(None)
            bboxes.append(None)
        else:
            trees.append(cKDTree(p, balanced_tree=False, compact_nodes=False))
            lo = p.min(axis=0)
            hi = p.max(axis=0)
            bboxes.append((float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])))

    for i in range(m):
        bi, ti = bboxes[i], trees[i]
        if bi is None or ti is None:
            continue
        pts_i = pts_sub[i]
        for j in range(i + 1, m):
            bj, tj = bboxes[j], trees[j]
            if bj is None or tj is None:
                continue
            if (
                bi[0] > bj[2] + reach
                or bi[2] < bj[0] - reach
                or bi[1] > bj[3] + reach
                or bi[3] < bj[1] - reach
            ):
                continue
            d_ij, _ = tj.query(pts_i, distance_upper_bound=reach)
            cov_ij = float(np.isfinite(d_ij).mean())
            if cov_ij < bidir_ov_thr:
                continue
            d_ji, _ = ti.query(pts_sub[j], distance_upper_bound=reach)
            cov_ji = float(np.isfinite(d_ji).mean())
            if cov_ji >= bidir_ov_thr:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * m
    for start in range(m):
        if visited[start]:
            continue
        comp: list[int] = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)

        comp_sorted = sorted(comp, key=lambda idx: (-float(r1_scores[idx]), idx))
        c_size = float(len(comp_sorted))
        n_src = float(len({tags[idx] for idx in comp_sorted}))
        best_r1 = float(r1_scores[comp_sorted[0]])

        for cl_rk, idx in enumerate(comp_sorted):
            ci = cands_ordered[idx]
            f2_i = ci.get("flow2_arc_ids", frozenset())
            m2_i = float(ci.get("win_mean_m2", ci.get("mean_mult2", 0.0)))
            shared_ge2 = False
            if len(comp_sorted) >= 2:
                if m2_i >= 0.35:
                    shared_ge2 = True
                elif f2_i:
                    for oth in comp_sorted:
                        if oth != idx and (f2_i & cands_ordered[oth].get("flow2_arc_ids", frozenset())):
                            shared_ge2 = True
                            break
            out[idx] = (
                c_size,
                n_src,
                float(cl_rk),
                float(r1_scores[idx]) - best_r1,
                1.0 if shared_ge2 else 0.0,
                SOURCE_TAG_TO_CODE.get(tags[idx], 4.0),
            )
    return out


def _build_r2_features_and_prior_kept(
    cands_ordered: list[dict[str, Any]],
    r1_scores: np.ndarray,
    use_dup_clusters: bool = False,
    extra_feature_names: tuple[str, ...] = (),
) -> tuple[np.ndarray, list[list[int]]]:
    """Build strictly label-free Round-2 features from R1 ordering/scores + geometry alone."""
    m = len(cands_ordered)
    n_base = len(R2_FEATURE_NAMES)
    n_dup = len(R2_CLUSTER_FEATURE_NAMES) if use_dup_clusters else 0
    n_extra = len(extra_feature_names)
    n_tot = n_base + n_dup + n_extra
    X_r2 = np.zeros((m, n_tot), dtype=np.float32)
    prior_kept_per_rank: list[list[int]] = []
    if m == 0:
        return X_r2, prior_kept_per_rank
    cap_idx = R2_FEATURE_NAMES.index("cap_avail_frac")
    top_iz = float(cands_ordered[0].get("win_mean_iz", cands_ordered[0]["mean_in_zone"]))
    kept_cands: list[dict[str, Any]] = []
    kept_indices: list[int] = []
    missing_tree = [c for c in cands_ordered if c.get("tree") is None]
    try:
        for rank, cand in enumerate(cands_ordered):
            prior_kept_per_rank.append(list(kept_indices))
            X_r2[rank, :n_base] = _compute_r2_row_against_kept(cand, rank, m, r1_scores, top_iz, kept_cands)
            if n_extra:
                vals = cand.get("fusion_features")
                if vals is not None:
                    a = np.asarray(vals, dtype=np.float32).reshape(-1)
                    X_r2[rank, n_base + n_dup :] = a[:n_extra]
            s_r1 = float(r1_scores[rank])
            cap_avail = float(X_r2[rank, cap_idx])
            if (rank == 0 and s_r1 >= 0.14) or (s_r1 >= 0.24 and cap_avail >= 0.22):
                kept_cands.append(cand)
                kept_indices.append(rank)
        if use_dup_clusters:
            X_r2[:, n_base : n_base + n_dup] = _compute_window_dup_cluster_features(cands_ordered, r1_scores)
    finally:
        for c in missing_tree:
            c.pop("tree", None)
    return X_r2, prior_kept_per_rank


def _build_r2_features_for_window(
    cands_ordered: list[dict[str, Any]],
    r1_scores: np.ndarray,
    use_dup_clusters: bool = False,
    extra_feature_names: tuple[str, ...] = (),
) -> np.ndarray:
    """Compute Round-2 competition features for descending R1-sorted candidates in one window."""
    return _build_r2_features_and_prior_kept(
        cands_ordered,
        r1_scores,
        use_dup_clusters=use_dup_clusters,
        extra_feature_names=extra_feature_names,
    )[0]


class WindowRanker2Round:
    """2-Round `(curve, window k)` LightGBM/HistGBDT ranker predicting marginal Hungarian gain."""

    def __init__(
        self,
        seed: int = 2026,
        accept_train_delta: float = 0.38,
        use_dup_clusters: bool = False,
        extra_feature_names: tuple[str, ...] = (),
    ):
        self.seed = int(seed)
        self.accept_train_delta = float(accept_train_delta)
        self.use_dup_clusters = bool(use_dup_clusters)
        # Phase 5 fusion extras are appended after the frozen 40(+6) columns;
        # an empty tuple keeps every Phase 4b caller byte-identical.
        self.extra_feature_names = tuple(str(n) for n in extra_feature_names)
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
    def build_r2_features_from_r1_oof(
        well_win_records: list[dict[str, Any]],
        oof_r1: np.ndarray,
        use_dup_clusters: bool = False,
        extra_feature_names: tuple[str, ...] = (),
    ) -> np.ndarray:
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
            blocks.append(
                _build_r2_features_for_window(
                    cands_ord,
                    scores_ord,
                    use_dup_clusters=use_dup_clusters,
                    extra_feature_names=extra_feature_names,
                )
            )
        n_feat = (len(R2_FEATURE_NAMES_PLUS) if use_dup_clusters else len(R2_FEATURE_NAMES)) + len(extra_feature_names)
        return np.vstack(blocks).astype(np.float32) if blocks else np.zeros((0, n_feat), dtype=np.float32)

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

            X2_w, prior_kept_per_rank = _build_r2_features_and_prior_kept(
                cands_ord,
                scores_ord,
                use_dup_clusters=getattr(self, "use_dup_clusters", False),
                extra_feature_names=getattr(self, "extra_feature_names", ()),
            )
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
            X2 = _build_r2_features_for_window(
                cands_ord,
                scores_ord,
                use_dup_clusters=getattr(self, "use_dup_clusters", False),
                extra_feature_names=getattr(self, "extra_feature_names", ()),
            )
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
