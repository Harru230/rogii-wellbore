"""Claude-requested diagnostic suite for Phase 4b / Phase 4b+ and v3-B gating.

Implements:
1. `split_runs_by_gt_oracle` (`O1`/`O2` Chimera Oracle): GT-guided horizontal run splitter
   before Reeb DAG construction, preserving exact coinciding shared stems (`d2 - d1 < same_pixel_tol`).
2. `compute_window_chimera_split_oracle` (`O3` Chimera Oracle): direct window-level oracle
   splitting multi-GT chimera predictions (`3_mixed_multi_gt_chimera` / `6a_multi_gt`) by GT identity.
3. `analyze_claude_well_diagnostics` & `aggregate_claude_diagnostics`:
   - Exact `matched_F` histogram (`[0.5, 0.6)..[0.9, 1.0]`) + tail (`F < 0.90`) root-cause breakdown
     (`1_crossing_identity_swap`, `2_partial_coverage_truncation`, `3_small_offset_drift`, `4_other_extra_tail_or_non_gt`).
   - Exact 7-bucket `MISSED` & 6-bucket `SPURIOUS` counts matching `audit_phase4b_parity_and_errors.py`.
   - Exact 4-way `5_shared_stem_stolen` breakdown (`1_stem_not_detected_low_m2`, `2_detected_mcf_no_clone`,
     `3_cloned_in_mcf_but_mislinked`, `4_second_copy_existed_ranker_dropped`) with mean `mult2_u8`.
   - Exact `4_ranker_filtered` positive-LOO marginal window PQ gain analysis.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from src.curve_pq import (
    MIN_LEN,
    PAIR_F_MIN,
    STEP,
    TAU,
    WINDOW,
    _assign,
    _Curve,
    _pair_f,
    _parse_curves,
    _parse_zone,
    _Parts,
    _sample_curve,
)
from src.reeb_v9_fast import cap_part_length, hysteresis_mask

MISSED_BUCKETS: tuple[str, ...] = (
    "1_neural_fn",
    "2_hyst_thresh_fn",
    "3_reeb_or_minlen_fn",
    "4_ranker_filtered",
    "5_shared_stem_stolen",
    "6_chimera_or_merged",
    "7_over_fragmented",
)

SPUR_BUCKETS: tuple[str, ...] = (
    "1_dup_of_matched_gt",
    "2_frag_of_unmatched_gt",
    "3_mixed_multi_gt_chimera",
    "4_grid_line",
    "5_unannotated_ink",
    "6_bg_noise",
)

SHARED_STEM_SUB_BUCKETS: tuple[str, ...] = (
    "1_stem_not_detected_low_m2",
    "2_detected_mcf_no_clone",
    "3_cloned_in_mcf_but_mislinked",
    "4_second_copy_existed_ranker_dropped",
)

MATCHED_F_BINS: tuple[tuple[str, float, float], ...] = (
    ("0.5_0.6", 0.5, 0.6),
    ("0.6_0.7", 0.6, 0.7),
    ("0.7_0.8", 0.7, 0.8),
    ("0.8_0.9", 0.8, 0.9),
    ("0.9_1.0", 0.9, 1.000001),
)

TAIL_CAUSE_BUCKETS: tuple[str, ...] = (
    "1_crossing_identity_swap",
    "2_partial_coverage_truncation",
    "3_small_offset_drift",
    "4_other_extra_tail_or_non_gt",
)


def _flatten_gt_points_sorted(gt_curves_raw: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Parse GT curves, resample at `STEP=1.0`, and return `(ys, xs, gid)` sorted by `ys`."""
    parsed = _parse_curves(gt_curves_raw, ValueError, "gt")
    if not parsed:
        empty_f = np.zeros(0, dtype=np.float64)
        empty_i = np.zeros(0, dtype=np.int32)
        return empty_f, empty_f, empty_i, 0
    ys_l, xs_l, gid_l = [], [], []
    for gid, arrays in enumerate(parsed):
        pts, _ = _sample_curve(arrays)
        if len(pts) == 0:
            continue
        xs_l.append(pts[:, 0])
        ys_l.append(pts[:, 1])
        gid_l.append(np.full(len(pts), gid, dtype=np.int32))
    if not ys_l:
        empty_f = np.zeros(0, dtype=np.float64)
        empty_i = np.zeros(0, dtype=np.int32)
        return empty_f, empty_f, empty_i, 0
    ys = np.concatenate(ys_l)
    xs = np.concatenate(xs_l)
    gids = np.concatenate(gid_l)
    order = np.argsort(ys, kind="stable")
    return ys[order], xs[order], gids[order], len(parsed)


def split_runs_by_gt_oracle(
    run_y: np.ndarray,
    run_x0: np.ndarray,
    run_x1: np.ndarray,
    row_ptr: np.ndarray,
    y_min: int,
    H_sub: int,
    gt_curves_raw: Any,
    split_side: np.ndarray | None = None,
    valley_x: np.ndarray | None = None,
    tau: float = TAU,
    same_pixel_tol: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Split horizontal foreground runs where >=2 separated GT curves lie within `tau` (`O1`/`O2`).

    Exact coinciding shared stems (`d2 - d1 < same_pixel_tol`) are marked ambiguous and NOT forced
    apart; isolated single-curve runs are untouched.
    """
    n_runs = len(run_y)
    if n_runs == 0 or H_sub <= 0:
        return run_y, run_x0, run_x1, row_ptr, split_side, valley_x

    parsed = _parse_curves(gt_curves_raw, ValueError, "gt")
    if len(parsed) < 2:
        return run_y, run_x0, run_x1, row_ptr, split_side, valley_x

    curves_info: list[tuple[int, float, float, float, float, cKDTree]] = []
    for gid, arrays in enumerate(parsed):
        pts, _ = _sample_curve(arrays)
        if len(pts) == 0:
            continue
        xmin = float(pts[:, 0].min())
        xmax = float(pts[:, 0].max())
        ymin = float(pts[:, 1].min())
        ymax = float(pts[:, 1].max())
        curves_info.append((gid, xmin, xmax, ymin, ymax, cKDTree(pts, balanced_tree=False, compact_nodes=False)))
    if len(curves_info) < 2:
        return run_y, run_x0, run_x1, row_ptr, split_side, valley_x

    widths = run_x1 - run_x0 + 1
    cand_indices = np.flatnonzero(widths >= 3)
    if len(cand_indices) == 0:
        return run_y, run_x0, run_x1, row_ptr, split_side, valley_x

    tau_f = float(tau)
    cy = run_y[cand_indices].astype(np.float64)
    cx0 = run_x0[cand_indices].astype(np.float64)
    cx1 = run_x1[cand_indices].astype(np.float64)
    cw = cx1 - cx0
    cxm = 0.5 * (cx0 + cx1)
    max_rad = 0.5 * cw + tau_f + 1e-6
    mids = np.column_stack([cxm, cy])

    hit_cnt = np.zeros(len(cand_indices), dtype=np.int32)
    hits_per_curve: list[tuple[int, np.ndarray]] = []

    for c_idx, (_, xmin, xmax, ymin, ymax, tree_g) in enumerate(curves_info):
        in_bb = (cy >= ymin - tau_f) & (cy <= ymax + tau_f) & (cx1 >= xmin - tau_f) & (cx0 <= xmax + tau_f)
        sub_pos = np.flatnonzero(in_bb)
        if len(sub_pos) == 0:
            continue
        is_narrow = cw[sub_pos] <= 32.0
        matched_parts: list[np.ndarray] = []
        if np.any(is_narrow):
            narrow_pos = sub_pos[is_narrow]
            d_n, _ = tree_g.query(mids[narrow_pos], distance_upper_bound=16.0 + tau_f + 1e-6)
            hit_n = narrow_pos[d_n <= max_rad[narrow_pos]]
            if len(hit_n) > 0:
                matched_parts.append(hit_n)
        if np.any(~is_narrow):
            wide_pos = sub_pos[~is_narrow]
            ub_w = float(max_rad[wide_pos].max())
            d_w, _ = tree_g.query(mids[wide_pos], distance_upper_bound=ub_w)
            hit_w = wide_pos[d_w <= max_rad[wide_pos]]
            if len(hit_w) > 0:
                matched_parts.append(hit_w)
        if matched_parts:
            hit_pos = np.concatenate(matched_parts) if len(matched_parts) > 1 else matched_parts[0]
            hit_cnt[hit_pos] += 1
            hits_per_curve.append((c_idx, hit_pos))

    multi_pos = np.flatnonzero(hit_cnt >= 2)
    if len(multi_pos) == 0:
        return run_y, run_x0, run_x1, row_ptr, split_side, valley_x

    multi_curves: list[tuple[int, np.ndarray]] = []
    for c_idx, hit_pos in hits_per_curve:
        loc = np.searchsorted(multi_pos, hit_pos)
        valid = (loc < len(multi_pos)) & (multi_pos[np.minimum(loc, len(multi_pos) - 1)] == hit_pos)
        if np.any(valid):
            multi_curves.append((c_idx, loc[valid]))

    if not multi_curves:
        return run_y, run_x0, run_x1, row_ptr, split_side, valley_x

    M = len(multi_pos)
    m_idx = cand_indices[multi_pos]
    m_y = run_y[m_idx]
    m_x0 = run_x0[m_idx]
    m_x1 = run_x1[m_idx]
    m_w = (m_x1 - m_x0 + 1).astype(np.int64)
    offsets = np.cumsum(m_w) - m_w
    total_pix = int(m_w.sum())

    pix_run = np.repeat(np.arange(M, dtype=np.int32), m_w)
    pix_x = (np.arange(total_pix, dtype=np.int64) - offsets[pix_run] + m_x0[pix_run]).astype(np.float64)
    pix_y = m_y[pix_run].astype(np.float64)
    all_px = np.column_stack([pix_x, pix_y])

    best_d1 = np.full(total_pix, np.inf, dtype=np.float64)
    best_d2 = np.full(total_pix, np.inf, dtype=np.float64)
    best_g1 = np.full(total_pix, -1, dtype=np.int32)
    q_bound = tau_f + 1e-9

    for c_idx, row_is in multi_curves:
        gid, _, _, _, _, tree_g = curves_info[c_idx]
        row_mask = np.zeros(M, dtype=bool)
        row_mask[row_is] = True
        pix_mask = row_mask[pix_run]
        d_c, _ = tree_g.query(all_px[pix_mask], distance_upper_bound=q_bound)

        cur_d1 = best_d1[pix_mask]
        cur_d2 = best_d2[pix_mask]
        cur_g1 = best_g1[pix_mask]

        lt1 = d_c < cur_d1
        lt2 = (~lt1) & (d_c < cur_d2)
        new_d2 = np.where(lt1, cur_d1, np.where(lt2, d_c, cur_d2))
        new_d1 = np.where(lt1, d_c, cur_d1)
        new_g1 = np.where(lt1, gid, cur_g1)

        best_d1[pix_mask] = new_d1
        best_d2[pix_mask] = new_d2
        best_g1[pix_mask] = new_g1

    within = best_d1 <= tau_f
    both_fin = within & (best_d2 <= tau_f)
    ambig = np.zeros(total_pix, dtype=bool)
    if np.any(both_fin):
        ambig[both_fin] = (best_d2[both_fin] - best_d1[both_fin]) < float(same_pixel_tol)
    clean = within & ~ambig
    all_labels = np.full(total_pix, -1, dtype=np.int32)
    all_labels[ambig] = -2
    all_labels[clean] = best_g1[clean]

    replacements: dict[int, list[tuple[int, int, int, float]]] = {}
    same_tol_f = float(same_pixel_tol)

    for row_i in range(M):
        s_off = int(offsets[row_i])
        w = int(m_w[row_i])
        labels = all_labels[s_off:s_off + w]
        clean_pos = np.flatnonzero(labels >= 0)
        if len(clean_pos) < 2:
            continue
        clean_vals = labels[clean_pos]
        if np.all(clean_vals == clean_vals[0]):
            continue
        clean_gids = np.unique(clean_vals)

        # Require actual spatial separation between clean GT curves along the run
        mean_xs = [float(clean_pos[clean_vals == g].mean()) for g in clean_gids]
        if max(mean_xs) - min(mean_xs) < same_tol_f:
            continue

        # Fill gaps (-1/-2) with nearest clean label to produce contiguous sub-runs
        nearest_idx = np.abs(np.arange(w)[:, None] - clean_pos[None, :]).argmin(axis=1)
        filled = clean_vals[nearest_idx]

        cuts = np.flatnonzero(filled[1:] != filled[:-1]) + 1
        if len(cuts) == 0:
            continue
        starts = np.concatenate([[0], cuts])
        ends = np.concatenate([cuts - 1, [w - 1]])

        x0 = int(m_x0[row_i])
        idx = int(m_idx[row_i])
        segs: list[tuple[int, int, int, float]] = []
        n_segs = len(starts)
        for si, (p_a, p_b) in enumerate(zip(starts.tolist(), ends.tolist())):
            sx0 = x0 + p_a
            sx1 = x0 + p_b
            if si < n_segs - 1:
                side = -1
                vx = float(sx1) + 0.5
            else:
                side = 1
                vx = float(sx0) - 0.5
            segs.append((sx0, sx1, side, vx))
        replacements[idx] = segs

    if not replacements:
        return run_y, run_x0, run_x1, row_ptr, split_side, valley_x

    has_existing = split_side is not None and valley_x is not None
    y_chunks: list[np.ndarray] = []
    x0_chunks: list[np.ndarray] = []
    x1_chunks: list[np.ndarray] = []
    side_chunks: list[np.ndarray] = []
    vx_chunks: list[np.ndarray] = []

    prev = 0
    for idx in sorted(replacements.keys()):
        if idx > prev:
            y_chunks.append(run_y[prev:idx])
            x0_chunks.append(run_x0[prev:idx])
            x1_chunks.append(run_x1[prev:idx])
            if has_existing:
                side_chunks.append(split_side[prev:idx])
                vx_chunks.append(valley_x[prev:idx])
            else:
                k_unchanged = idx - prev
                side_chunks.append(np.zeros(k_unchanged, dtype=np.int8))
                vx_chunks.append(np.full(k_unchanged, -1.0, dtype=np.float64))
        segs = replacements[idx]
        y_val = int(run_y[idx])
        n_s = len(segs)
        y_chunks.append(np.full(n_s, y_val, dtype=np.int32))
        x0_chunks.append(np.asarray([s[0] for s in segs], dtype=np.int32))
        x1_chunks.append(np.asarray([s[1] for s in segs], dtype=np.int32))
        side_chunks.append(np.asarray([s[2] for s in segs], dtype=np.int8))
        vx_chunks.append(np.asarray([s[3] for s in segs], dtype=np.float64))
        prev = idx + 1

    if prev < n_runs:
        y_chunks.append(run_y[prev:n_runs])
        x0_chunks.append(run_x0[prev:n_runs])
        x1_chunks.append(run_x1[prev:n_runs])
        if has_existing:
            side_chunks.append(split_side[prev:n_runs])
            vx_chunks.append(valley_x[prev:n_runs])
        else:
            k_unchanged = n_runs - prev
            side_chunks.append(np.zeros(k_unchanged, dtype=np.int8))
            vx_chunks.append(np.full(k_unchanged, -1.0, dtype=np.float64))

    ny = np.concatenate(y_chunks).astype(np.int32, copy=False)
    nx0 = np.concatenate(x0_chunks).astype(np.int32, copy=False)
    nx1 = np.concatenate(x1_chunks).astype(np.int32, copy=False)
    nside = np.concatenate(side_chunks).astype(np.int8, copy=False)
    nvx = np.concatenate(vx_chunks).astype(np.float64, copy=False)
    counts = np.bincount(ny - y_min, minlength=H_sub)
    new_row_ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    return ny, nx0, nx1, new_row_ptr, nside, nvx


def _compute_prf_matrices(g_pts_list: list[np.ndarray], p_pts_list: list[np.ndarray], tau: float = TAU):
    ng, np_ = len(g_pts_list), len(p_pts_list)
    prec = np.zeros((np_, ng), dtype=np.float64)
    rec = np.zeros((np_, ng), dtype=np.float64)
    F = np.zeros((np_, ng), dtype=np.float64)
    if ng == 0 or np_ == 0:
        return prec, rec, F
    g_trees = [cKDTree(g) for g in g_pts_list]
    p_trees = [cKDTree(p) for p in p_pts_list]
    for pi, p_pts in enumerate(p_pts_list):
        for gi, g_pts in enumerate(g_pts_list):
            dp, _ = g_trees[gi].query(p_pts, distance_upper_bound=tau + 1e-9)
            dg, _ = p_trees[pi].query(g_pts, distance_upper_bound=tau + 1e-9)
            pr = float(np.isfinite(dp).mean())
            rc = float(np.isfinite(dg).mean())
            prec[pi, gi] = pr
            rec[pi, gi] = rc
            F[pi, gi] = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0.0 else 0.0
    return prec, rec, F


def _window_pq_from_F(F: np.ndarray, ng: int, np_: int) -> tuple[float, dict[int, int], dict[int, int], int, float]:
    if ng == 0:
        return 0.0, {}, {}, 0, 0.0
    if np_ == 0:
        return 0.0, {}, {}, 0, 0.5 * float(ng)
    pq, pairs, _, _ = _assign(F, ng, np_)
    # Recover exact matched mapping using linear_sum_assignment matching metric.py
    from scipy.optimize import linear_sum_assignment

    ri, ci = linear_sum_assignment(np.where(F >= PAIR_F_MIN, -F, 1.0))
    p_to_g: dict[int, int] = {}
    g_to_p: dict[int, int] = {}
    for r, c in zip(ri.tolist(), ci.tolist()):
        if F[r, c] >= PAIR_F_MIN:
            p_to_g[r] = c
            g_to_p[c] = r
    denom = float(pairs) + 0.5 * float(ng - pairs) + 0.5 * float(np_ - pairs)
    return float(pq), p_to_g, g_to_p, int(pairs), denom


def _window_slices(zone_arr: np.ndarray, G_all: _Parts, P_all: _Parts):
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
        yield zc, Gw, Pw


def _split_chimera_pts_by_gt(p_pts: np.ndarray, g_pts_list: list[np.ndarray], tau: float = TAU) -> list[np.ndarray]:
    """Split a chimera prediction's points into contiguous clean per-GT pieces (`len >= MIN_LEN`)."""
    if len(p_pts) < MIN_LEN or len(g_pts_list) < 2:
        return []
    n_p = len(p_pts)
    n_g = len(g_pts_list)
    dists = np.empty((n_p, n_g), dtype=np.float64)
    for gi, g_pts in enumerate(g_pts_list):
        d, _ = cKDTree(g_pts).query(p_pts, distance_upper_bound=tau + 1e-9)
        dists[:, gi] = d
    best_g = np.argmin(dists, axis=1)
    best_d = dists[np.arange(n_p), best_g]
    labels = np.where(np.isfinite(best_d), best_g, -1)

    pieces: list[np.ndarray] = []
    cur_g = -1
    cur_pts: list[int] = []
    for idx, lb in enumerate(labels.tolist()):
        if lb >= 0 and lb == cur_g:
            cur_pts.append(idx)
        else:
            if cur_g >= 0 and len(cur_pts) >= MIN_LEN:
                pieces.append(p_pts[cur_pts])
            cur_g = lb
            cur_pts = [idx] if lb >= 0 else []
    if cur_g >= 0 and len(cur_pts) >= MIN_LEN:
        pieces.append(p_pts[cur_pts])
    return pieces


def compute_window_chimera_split_oracle(
    gt_curves_raw: Any,
    pred_curves_raw: Any,
    zone_raw: Any,
) -> dict[str, Any]:
    """`O3` Chimera Oracle: split multi-GT chimera predictions by GT identity per window."""
    gt_parsed = _parse_curves(gt_curves_raw, ValueError, "gt")
    pred_parsed = _parse_curves(pred_curves_raw, ValueError, "pred")
    zone_arr = _parse_zone(zone_raw)
    G_all = _Parts(gt_parsed)
    P_all = _Parts(pred_parsed)

    pq_base_list: list[float] = []
    pq_ora_list: list[float] = []
    n_chimeras_split = 0

    for _, Gw, Pw in _window_slices(zone_arr, G_all, P_all):
        g_pts_list = [g.pts for g in Gw]
        p_pts_list = [p.pts for p in Pw]
        prec, rec, F = _compute_prf_matrices(g_pts_list, p_pts_list, tau=TAU)
        pq_base, p_to_g, _, _, _ = _window_pq_from_F(F, len(Gw), len(Pw))
        pq_base_list.append(pq_base)

        if not Pw or len(Gw) < 2:
            pq_ora_list.append(pq_base)
            continue

        all_gt_tree = cKDTree(np.vstack(g_pts_list))
        chimera_pis: set[int] = set()
        for pi, p_pts in enumerate(p_pts_list):
            if pi not in p_to_g:
                best_p = float(prec[pi].max())
                union_p = float(np.isfinite(all_gt_tree.query(p_pts, distance_upper_bound=TAU + 1e-9)[0]).mean())
                if best_p < 0.60 and union_p >= 0.60:
                    chimera_pis.add(pi)
            # Also catch predictions whose contamination causes 6a_multi_gt missed GT
            multi_hits = int(((rec[pi] >= (1.0 / 3.0)) & (prec[pi] < 0.60)).sum())
            if multi_hits >= 1:
                union_p = float(np.isfinite(all_gt_tree.query(p_pts, distance_upper_bound=TAU + 1e-9)[0]).mean())
                if union_p >= 0.60:
                    chimera_pis.add(pi)

        if not chimera_pis:
            pq_ora_list.append(pq_base)
            continue

        new_p_pts: list[np.ndarray] = []
        changed = False
        for pi, p_pts in enumerate(p_pts_list):
            if pi in chimera_pis:
                pieces = _split_chimera_pts_by_gt(p_pts, g_pts_list, tau=TAU)
                if len(pieces) >= 2:
                    new_p_pts.extend(pieces)
                    n_chimeras_split += 1
                    changed = True
                else:
                    new_p_pts.append(p_pts)
            else:
                new_p_pts.append(p_pts)

        if not changed:
            pq_ora_list.append(pq_base)
        else:
            _, _, F_ora = _compute_prf_matrices(g_pts_list, new_p_pts, tau=TAU)
            pq_ora, _, _, _, _ = _window_pq_from_F(F_ora, len(Gw), len(new_p_pts))
            pq_ora_list.append(pq_ora)

    return {
        "n_windows": len(pq_base_list),
        "well_pq_base": float(np.mean(pq_base_list)) if pq_base_list else None,
        "well_pq_oracle": float(np.mean(pq_ora_list)) if pq_ora_list else None,
        "n_chimeras_split": int(n_chimeras_split),
    }


def _empty_well_diag() -> dict[str, Any]:
    return {
        "n_windows": 0,
        "n_gt_win": 0,
        "n_pred_win": 0,
        "n_matched_win": 0,
        "well_pq": None,
        "well_pq_if_f1": None,
        "n_single_gt_win": 0,
        "single_gt_pq_sum": 0.0,
        "n_multi_gt_win": 0,
        "multi_gt_pq_sum": 0.0,
        "missed": {k: 0 for k in MISSED_BUCKETS},
        "spur": {k: 0 for k in SPUR_BUCKETS},
        "info_6a_multi_gt": 0,
        "info_6b_non_gt_contam": 0,
        "matched_f_hist": {name: {"count": 0, "sum_f": 0.0, "sum_prec": 0.0, "sum_rec": 0.0} for name, _, _ in MATCHED_F_BINS},
        "tail_causes": {k: {"count": 0, "sum_f": 0.0, "sum_prec": 0.0, "sum_rec": 0.0, "sum_pq_loss": 0.0} for k in TAIL_CAUSE_BUCKETS},
        "shared_stem": {
            "total": 0,
            "buckets": {k: {"count": 0, "sum_m2": 0.0} for k in SHARED_STEM_SUB_BUCKETS},
            "mcf_had_2nd_copy_in_dropped": 0,
        },
        "ranker_filtered": {
            "total": 0,
            "pos_loo_gt0": 0,
            "pos_loo_ge005": 0,
            "sum_pos_delta_pq": 0.0,
            "sum_all_delta_pq": 0.0,
            "joint_ge005_n_cands": 0,
            "joint_ge005_sum_delta_pq": 0.0,
        },
    }


def _arcs_overlapping_points(
    shared_pts: np.ndarray,
    arcs: list[dict[str, Any]],
    tau_arc: float = TAU + 2.0,
) -> list[int]:
    if len(shared_pts) == 0 or not arcs:
        return []
    y_lo = float(shared_pts[:, 1].min()) - tau_arc
    y_hi = float(shared_pts[:, 1].max()) + tau_arc
    x_lo = float(shared_pts[:, 0].min()) - tau_arc
    x_hi = float(shared_pts[:, 0].max()) + tau_arc
    tree = cKDTree(shared_pts)
    hits: list[int] = []
    for aid, a in enumerate(arcs):
        if float(a["y_bot"]) < y_lo or float(a["y_top"]) > y_hi:
            continue
        pts = a["pts"]
        if float(pts[:, 0].max()) < x_lo or float(pts[:, 0].min()) > x_hi:
            continue
        d, _ = tree.query(pts, distance_upper_bound=tau_arc)
        if np.isfinite(d).any():
            hits.append(aid)
    return hits


def analyze_claude_well_diagnostics(
    gt_curves_raw: Any,
    zone_raw: Any,
    img: np.ndarray,
    maps: dict[str, np.ndarray],
    graph: dict[str, Any],
    tr_k2: list[dict[str, Any]],
    mcf_flow_info: dict[str, Any],
    raw_pool_tracks: list[dict[str, Any]],
    pred_curves_raw: list[Any],
) -> dict[str, Any]:
    """Compute exact per-well Claude diagnostics on `WINDOW=1600` scoring windows."""
    diag = _empty_well_diag()
    gt_parsed = _parse_curves(gt_curves_raw, ValueError, "gt")
    pred_parsed = _parse_curves(pred_curves_raw, ValueError, "pred")
    raw_parsed = _parse_curves([cap_part_length(t["poly"]) for t in raw_pool_tracks if t.get("poly")], ValueError, "raw")
    mcf_parsed = _parse_curves([cap_part_length(t["poly"]) for t in tr_k2 if t.get("poly")], ValueError, "mcf")
    zone_arr = _parse_zone(zone_raw)

    G_all = _Parts(gt_parsed)
    P_all = _Parts(pred_parsed)
    R_all = _Parts(raw_parsed)
    M_all = _Parts(mcf_parsed)

    H, W = img.shape[:2]
    v2_c10 = maps["v2_c10"]
    ens_mix = maps["ens_mix"]
    mult2_u8 = maps.get("mult2_u8")
    prob_u8 = np.maximum(v2_c10, ens_mix)
    fg_p20 = prob_u8 >= int(round(0.20 * 255))
    fg_hyst = hysteresis_mask(v2_c10, 0.60, 0.36) | hysteresis_mask(ens_mix, 0.63, 0.40)
    dark_mask = img.min(axis=2) < 210

    arcs = graph.get("arcs", [])
    arc_flow_tot = mcf_flow_info.get("arc_flow_tot", [])

    win_pqs: list[float] = []
    win_pq_f1s: list[float] = []

    for zc, Gw, Pw in _window_slices(zone_arr, G_all, P_all):
        g_pts_list = [g.pts for g in Gw]
        p_pts_list = [p.pts for p in Pw]
        prec, rec, F = _compute_prf_matrices(g_pts_list, p_pts_list, tau=TAU)
        w_pq, p_to_g, g_to_p, pairs, denom = _window_pq_from_F(F, len(Gw), len(Pw))
        w_pq_f1 = float(pairs) / denom if denom > 0.0 else 0.0

        win_pqs.append(w_pq)
        win_pq_f1s.append(w_pq_f1)
        diag["n_windows"] += 1
        diag["n_gt_win"] += len(Gw)
        diag["n_pred_win"] += len(Pw)
        diag["n_matched_win"] += pairs
        if len(Gw) == 1:
            diag["n_single_gt_win"] += 1
            diag["single_gt_pq_sum"] += w_pq
        else:
            diag["n_multi_gt_win"] += 1
            diag["multi_gt_pq_sum"] += w_pq

        gt_trees = [cKDTree(g) for g in g_pts_list]
        p_trees = [cKDTree(p) for p in p_pts_list]
        all_gt_tree = cKDTree(np.vstack(g_pts_list))

        # 1. Matched F histogram + tail causes (F < 0.90)
        for pi, gi in p_to_g.items():
            f_val = float(F[pi, gi])
            pr_val = float(prec[pi, gi])
            rc_val = float(rec[pi, gi])
            for bname, blo, bhi in MATCHED_F_BINS:
                if blo <= f_val < bhi:
                    hb = diag["matched_f_hist"][bname]
                    hb["count"] += 1
                    hb["sum_f"] += f_val
                    hb["sum_prec"] += pr_val
                    hb["sum_rec"] += rc_val
                    break

            if f_val < 0.90:
                p_pts = p_pts_list[pi]
                g_pts = g_pts_list[gi]
                dp_gi, _ = gt_trees[gi].query(p_pts, distance_upper_bound=TAU + 1e-9)
                p_unm = p_pts[~np.isfinite(dp_gi)]
                dg_pi, _ = p_trees[pi].query(g_pts, distance_upper_bound=TAU + 1e-9)
                g_unm = g_pts[~np.isfinite(dg_pi)]

                cause = "4_other_extra_tail_or_non_gt"
                if len(p_unm) > 0 and len(g_pts_list) >= 2:
                    other_trees = [gt_trees[gj] for gj in range(len(g_pts_list)) if gj != gi]
                    on_other = np.zeros(len(p_unm), dtype=bool)
                    for ot in other_trees:
                        do, _ = ot.query(p_unm, distance_upper_bound=TAU + 1e-9)
                        on_other |= np.isfinite(do)
                    if float(on_other.mean()) >= 0.35:
                        cause = "1_crossing_identity_swap"
                if cause == "4_other_extra_tail_or_non_gt" and pr_val >= 0.88 and rc_val < 0.85:
                    cause = "2_partial_coverage_truncation"
                if cause == "4_other_extra_tail_or_non_gt":
                    near_tot, unm_tot = 0, len(p_unm) + len(g_unm)
                    if len(p_unm) > 0:
                        dp_far, _ = gt_trees[gi].query(p_unm, distance_upper_bound=2.5 * TAU + 1e-9)
                        near_tot += int(np.isfinite(dp_far).sum())
                    if len(g_unm) > 0:
                        dg_far, _ = p_trees[pi].query(g_unm, distance_upper_bound=2.5 * TAU + 1e-9)
                        near_tot += int(np.isfinite(dg_far).sum())
                    if unm_tot > 0 and (near_tot / unm_tot) >= 0.50:
                        cause = "3_small_offset_drift"

                tc = diag["tail_causes"][cause]
                tc["count"] += 1
                tc["sum_f"] += f_val
                tc["sum_prec"] += pr_val
                tc["sum_rec"] += rc_val
                tc["sum_pq_loss"] += ((1.0 - f_val) / denom) if denom > 0.0 else 0.0

        Rw = R_all.window(zc)
        Mw = M_all.window(zc)
        if Rw:
            _, _, F_raw = _compute_prf_matrices(g_pts_list, [r.pts for r in Rw], tau=TAU)
            raw_win_tree = cKDTree(np.vstack([r.pts for r in Rw]))
        else:
            F_raw = np.zeros((0, len(Gw)), dtype=np.float64)
            raw_win_tree = None
        if Mw:
            _, _, F_mcf = _compute_prf_matrices(g_pts_list, [m.pts for m in Mw], tau=TAU)
        else:
            F_mcf = np.zeros((0, len(Gw)), dtype=np.float64)

        p_prec_union: list[float] = [
            float(np.isfinite(all_gt_tree.query(p_pts, distance_upper_bound=TAU + 1e-9)[0]).mean())
            for p_pts in p_pts_list
        ]

        # 2. Disjoint 7-bucket missed waterfall + sub-diagnostics
        rf_ge005_raw_idxs: list[int] = []
        for gi, gt_pts in enumerate(g_pts_list):
            if gi in g_to_p:
                continue

            if _mask_coverage(gt_pts, fg_p20, TAU) < (1.0 / 3.0):
                diag["missed"]["1_neural_fn"] += 1
                continue
            if _mask_coverage(gt_pts, fg_hyst, TAU) < (1.0 / 3.0):
                diag["missed"]["2_hyst_thresh_fn"] += 1
                continue
            r_raw_u = (
                float(np.isfinite(raw_win_tree.query(gt_pts, distance_upper_bound=TAU + 1e-9)[0]).mean())
                if raw_win_tree is not None
                else 0.0
            )
            if r_raw_u < (1.0 / 3.0):
                diag["missed"]["3_reeb_or_minlen_fn"] += 1
                continue

            max_f_raw = float(F_raw[:, gi].max()) if len(Rw) > 0 else 0.0
            max_f_pred = float(F[:, gi].max()) if len(Pw) > 0 else 0.0

            if max_f_raw >= PAIR_F_MIN and max_f_pred < PAIR_F_MIN:
                diag["missed"]["4_ranker_filtered"] += 1
                # Positive LOO marginal gain analysis for rejected best candidate
                best_r = int(np.argmax(F_raw[:, gi]))
                F_plus = np.vstack([F, F_raw[best_r:best_r + 1]]) if len(Pw) > 0 else F_raw[best_r:best_r + 1]
                pq_plus, _, _, _, _ = _window_pq_from_F(F_plus, len(Gw), len(Pw) + 1)
                d_pq = pq_plus - w_pq
                rf = diag["ranker_filtered"]
                rf["total"] += 1
                rf["sum_all_delta_pq"] += d_pq
                if d_pq > 1e-9:
                    rf["pos_loo_gt0"] += 1
                    rf["sum_pos_delta_pq"] += d_pq
                if d_pq >= 0.05:
                    rf["pos_loo_ge005"] += 1
                    if best_r not in rf_ge005_raw_idxs:
                        rf_ge005_raw_idxs.append(best_r)
                continue

            if len(Pw) > 0 and max_f_pred >= PAIR_F_MIN:
                diag["missed"]["5_shared_stem_stolen"] += 1
                pi_star = int(np.argmax(F[:, gi]))
                gj = p_to_g.get(pi_star)

                # Shared region = GT points within TAU of stealing pred `pi_star`
                d_shared, _ = p_trees[pi_star].query(gt_pts, distance_upper_bound=TAU + 1e-9)
                sh_mask = np.isfinite(d_shared)
                shared_pts = gt_pts[sh_mask] if sh_mask.any() else gt_pts

                if mult2_u8 is not None and len(shared_pts) > 0:
                    ys_s = np.clip(np.rint(shared_pts[:, 1]).astype(np.int32), 0, H - 1)
                    xs_s = np.clip(np.rint(shared_pts[:, 0]).astype(np.int32), 0, W - 1)
                    m2_mean = float(mult2_u8[ys_s, xs_s].mean()) / 255.0
                else:
                    m2_mean = 0.0

                ov_arcs = _arcs_overlapping_points(shared_pts, arcs)
                has_stem_mult_ge2 = any(int(arcs[aid]["stem_mult"]) >= 2 for aid in ov_arcs)
                mcf_cloned_arc = any(aid < len(arc_flow_tot) and int(arc_flow_tot[aid]) >= 2 for aid in ov_arcs)

                raw_has_2nd = False
                mcf_has_2nd = False
                if gj is not None:
                    if len(Rw) >= 2:
                        _, p2_r, _, _ = _assign(F_raw[:, [gi, gj]], 2, len(Rw))
                        raw_has_2nd = p2_r == 2
                    if len(Mw) >= 2:
                        _, p2_m, _, _ = _assign(F_mcf[:, [gi, gj]], 2, len(Mw))
                        mcf_has_2nd = p2_m == 2

                if raw_has_2nd:
                    sub_b = "4_second_copy_existed_ranker_dropped"
                    if mcf_has_2nd:
                        diag["shared_stem"]["mcf_had_2nd_copy_in_dropped"] += 1
                elif m2_mean < 0.30 and not has_stem_mult_ge2:
                    sub_b = "1_stem_not_detected_low_m2"
                elif not mcf_cloned_arc:
                    sub_b = "2_detected_mcf_no_clone"
                else:
                    sub_b = "3_cloned_in_mcf_but_mislinked"

                diag["shared_stem"]["total"] += 1
                sb = diag["shared_stem"]["buckets"][sub_b]
                sb["count"] += 1
                sb["sum_m2"] += m2_mean
                continue

            contam = [pi for pi in range(len(Pw)) if rec[pi, gi] >= (1.0 / 3.0) and prec[pi, gi] < 0.60] if len(Pw) > 0 else []
            if contam:
                diag["missed"]["6_chimera_or_merged"] += 1
                if any(p_prec_union[pi] >= 0.60 for pi in contam):
                    diag["info_6a_multi_gt"] += 1
                else:
                    diag["info_6b_non_gt_contam"] += 1
                continue

            diag["missed"]["7_over_fragmented"] += 1

        if rf_ge005_raw_idxs:
            F_joint = np.vstack([F, F_raw[rf_ge005_raw_idxs]]) if len(Pw) > 0 else F_raw[rf_ge005_raw_idxs]
            pq_joint, _, _, _, _ = _window_pq_from_F(F_joint, len(Gw), len(Pw) + len(rf_ge005_raw_idxs))
            diag["ranker_filtered"]["joint_ge005_n_cands"] += len(rf_ge005_raw_idxs)
            diag["ranker_filtered"]["joint_ge005_sum_delta_pq"] += (pq_joint - w_pq)

        # 3. Disjoint 6-bucket spurious breakdown
        for pi, p_pts in enumerate(p_pts_list):
            if pi in p_to_g:
                continue
            best_g = int(np.argmax(prec[pi]))
            best_p = float(prec[pi, best_g])
            if best_p >= 0.60:
                if best_g in g_to_p:
                    diag["spur"]["1_dup_of_matched_gt"] += 1
                else:
                    diag["spur"]["2_frag_of_unmatched_gt"] += 1
            elif p_prec_union[pi] >= 0.60:
                diag["spur"]["3_mixed_multi_gt_chimera"] += 1
            else:
                x_span = float(p_pts[:, 0].max() - p_pts[:, 0].min())
                y_span = float(p_pts[:, 1].max() - p_pts[:, 1].min())
                if x_span <= 10.0 or y_span <= 10.0:
                    diag["spur"]["4_grid_line"] += 1
                else:
                    ys_i = np.clip(np.rint(p_pts[:, 1]).astype(np.int32), 0, H - 1)
                    xs_i = np.clip(np.rint(p_pts[:, 0]).astype(np.int32), 0, W - 1)
                    if float(dark_mask[ys_i, xs_i].mean()) >= 0.35:
                        diag["spur"]["5_unannotated_ink"] += 1
                    else:
                        diag["spur"]["6_bg_noise"] += 1

    diag["well_pq"] = float(np.mean(win_pqs)) if win_pqs else None
    diag["well_pq_if_f1"] = float(np.mean(win_pq_f1s)) if win_pq_f1s else None
    return diag


def _mask_coverage(pts: np.ndarray, mask: np.ndarray, tau: float) -> float:
    H, W = mask.shape
    ys = np.clip(np.rint(pts[:, 1]).astype(np.int32), 0, H - 1)
    xs = np.clip(np.rint(pts[:, 0]).astype(np.int32), 0, W - 1)
    r = int(math.floor(tau))
    cov = np.zeros(len(pts), dtype=bool)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= tau * tau + 1e-9:
                ny = np.clip(ys + dy, 0, H - 1)
                nx = np.clip(xs + dx, 0, W - 1)
                cov |= mask[ny, nx]
    return float(cov.mean()) if len(cov) else 0.0


def aggregate_claude_diagnostics(well_diags: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-well `analyze_claude_well_diagnostics` records across a cohort."""
    n_wells = len(well_diags)
    n_win = sum(int(d["n_windows"]) for d in well_diags)
    nw_safe = max(1, n_win)
    well_pqs = [float(d["well_pq"]) for d in well_diags if d.get("well_pq") is not None]
    well_pq_f1s = [float(d["well_pq_if_f1"]) for d in well_diags if d.get("well_pq_if_f1") is not None]

    missed_tot = {k: sum(int(d["missed"][k]) for d in well_diags) for k in MISSED_BUCKETS}
    spur_tot = {k: sum(int(d["spur"][k]) for d in well_diags) for k in SPUR_BUCKETS}
    m_sum = max(1, sum(missed_tot.values()))
    s_sum = max(1, sum(spur_tot.values()))

    # Matched F histogram + tail causes
    hist_agg: dict[str, dict[str, Any]] = {}
    tot_matched = 0
    sum_f_all = 0.0
    for bname, _, _ in MATCHED_F_BINS:
        c = sum(int(d["matched_f_hist"][bname]["count"]) for d in well_diags)
        sf = sum(float(d["matched_f_hist"][bname]["sum_f"]) for d in well_diags)
        sp = sum(float(d["matched_f_hist"][bname]["sum_prec"]) for d in well_diags)
        sr = sum(float(d["matched_f_hist"][bname]["sum_rec"]) for d in well_diags)
        tot_matched += c
        sum_f_all += sf
        hist_agg[bname] = {
            "count": c,
            "mean_f": (sf / c) if c else None,
            "mean_prec": (sp / c) if c else None,
            "mean_rec": (sr / c) if c else None,
        }
    for bname in hist_agg:
        hist_agg[bname]["share"] = hist_agg[bname]["count"] / max(1, tot_matched)

    tail_agg: dict[str, dict[str, Any]] = {}
    tot_tail = 0
    for cname in TAIL_CAUSE_BUCKETS:
        c = sum(int(d["tail_causes"][cname]["count"]) for d in well_diags)
        sf = sum(float(d["tail_causes"][cname]["sum_f"]) for d in well_diags)
        sp = sum(float(d["tail_causes"][cname]["sum_prec"]) for d in well_diags)
        sr = sum(float(d["tail_causes"][cname]["sum_rec"]) for d in well_diags)
        sl = sum(float(d["tail_causes"][cname]["sum_pq_loss"]) for d in well_diags)
        tot_tail += c
        tail_agg[cname] = {
            "count": c,
            "mean_f": (sf / c) if c else None,
            "mean_prec": (sp / c) if c else None,
            "mean_rec": (sr / c) if c else None,
            "pq_loss_mean_per_win": sl / nw_safe,
        }
    for cname in tail_agg:
        tail_agg[cname]["share_of_tail"] = tail_agg[cname]["count"] / max(1, tot_tail)

    # Shared stem stolen 4-way
    sh_tot = sum(int(d["shared_stem"]["total"]) for d in well_diags)
    sh_buckets: dict[str, dict[str, Any]] = {}
    for sb in SHARED_STEM_SUB_BUCKETS:
        c = sum(int(d["shared_stem"]["buckets"][sb]["count"]) for d in well_diags)
        sm2 = sum(float(d["shared_stem"]["buckets"][sb]["sum_m2"]) for d in well_diags)
        sh_buckets[sb] = {
            "count": c,
            "share": c / max(1, sh_tot),
            "per_win": c / nw_safe,
            "mean_mult2_u8": (sm2 / c) if c else None,
        }
    mcf_dropped = sum(int(d["shared_stem"]["mcf_had_2nd_copy_in_dropped"]) for d in well_diags)

    # Ranker filtered positive LOO
    rf_tot = sum(int(d["ranker_filtered"]["total"]) for d in well_diags)
    rf_gt0 = sum(int(d["ranker_filtered"]["pos_loo_gt0"]) for d in well_diags)
    rf_ge005 = sum(int(d["ranker_filtered"]["pos_loo_ge005"]) for d in well_diags)
    rf_sum_pos = sum(float(d["ranker_filtered"]["sum_pos_delta_pq"]) for d in well_diags)
    rf_sum_all = sum(float(d["ranker_filtered"]["sum_all_delta_pq"]) for d in well_diags)
    rf_joint_n = sum(int(d["ranker_filtered"].get("joint_ge005_n_cands", 0)) for d in well_diags)
    rf_joint_sum = sum(float(d["ranker_filtered"].get("joint_ge005_sum_delta_pq", 0.0)) for d in well_diags)
    rf_joint_well_means = [
        float(d["ranker_filtered"].get("joint_ge005_sum_delta_pq", 0.0)) / float(d["n_windows"])
        for d in well_diags
        if int(d["n_windows"]) > 0
    ]

    n_s = sum(int(d["n_single_gt_win"]) for d in well_diags)
    n_m = sum(int(d["n_multi_gt_win"]) for d in well_diags)

    return {
        "n_wells": n_wells,
        "n_windows": n_win,
        "gt_per_win": sum(int(d["n_gt_win"]) for d in well_diags) / nw_safe,
        "pred_per_win": sum(int(d["n_pred_win"]) for d in well_diags) / nw_safe,
        "matched_per_win": sum(int(d["n_matched_win"]) for d in well_diags) / nw_safe,
        "well_pq_mean": float(np.mean(well_pqs)) if well_pqs else None,
        "well_pq_if_f1_mean": float(np.mean(well_pq_f1s)) if well_pq_f1s else None,
        "single_gt_win_pq": sum(float(d["single_gt_pq_sum"]) for d in well_diags) / max(1, n_s),
        "multi_gt_win_pq": sum(float(d["multi_gt_pq_sum"]) for d in well_diags) / max(1, n_m),
        "missed_total": sum(missed_tot.values()),
        "missed_buckets": {
            k: {"count": v, "share": v / m_sum, "per_win": v / nw_safe} for k, v in missed_tot.items()
        },
        "info_6a_multi_gt": sum(int(d["info_6a_multi_gt"]) for d in well_diags),
        "info_6b_non_gt_contam": sum(int(d["info_6b_non_gt_contam"]) for d in well_diags),
        "spur_total": sum(spur_tot.values()),
        "spur_buckets": {
            k: {"count": v, "share": v / s_sum, "per_win": v / nw_safe} for k, v in spur_tot.items()
        },
        "matched_f": {
            "total_matched": tot_matched,
            "mean_f": (sum_f_all / tot_matched) if tot_matched else None,
            "histogram": hist_agg,
            "tail_lt_090_total": tot_tail,
            "tail_causes": tail_agg,
        },
        "shared_stem_stolen": {
            "total": sh_tot,
            "buckets": sh_buckets,
            "mcf_had_2nd_copy_in_dropped": mcf_dropped,
        },
        "ranker_filtered": {
            "total": rf_tot,
            "pos_loo_gt0": rf_gt0,
            "pos_loo_gt0_frac": rf_gt0 / max(1, rf_tot),
            "pos_loo_ge005": rf_ge005,
            "pos_loo_ge005_frac": rf_ge005 / max(1, rf_tot),
            "mean_pos_delta_pq_per_win": rf_sum_pos / nw_safe,
            "mean_all_delta_pq_per_win": rf_sum_all / nw_safe,
            "joint_ge005_n_cands": rf_joint_n,
            "joint_ge005_mean_delta_pq_per_win": rf_joint_sum / nw_safe,
            "joint_ge005_mean_delta_pq_per_well": float(np.mean(rf_joint_well_means)) if rf_joint_well_means else 0.0,
        },
    }


def format_claude_diagnostics_report(
    b11_oracle_summary: dict[str, Any],
    dev280_diags: dict[str, dict[str, Any]],
) -> str:
    """Format a concise plain-text report covering all 4 Claude diagnostics."""
    L: list[str] = ["=== CLAUDE DIAGNOSTICS REPORT ==="]
    L.append("\n--- 1. Chimera Oracle Upper Bound (`b11` OOF) ---")
    gate = b11_oracle_summary.get("v3b_oracle_gate", {})
    for key in ("ARM_0_base_union", "O1_gt_run_split", "O2_gt_run_split_gt_edges", "O3_window_chimera_split"):
        if key not in b11_oracle_summary:
            continue
        rec = b11_oracle_summary[key]
        if "delta" in rec:
            ci = rec.get("ci", [0.0, 0.0])
            se = rec.get("se", 0.0)
            tag = rec.get("tag", "[oracle]")
            L.append(
                f"  {tag} {key:26s} | pq={rec['pq']:.4f} | "
                f"delta={rec['delta']:+.4f} (SE={se:.4f}, 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}], P={rec.get('p', 0.0):.4f})"
            )
        else:
            L.append(f"  [ref]    {key:26s} | pq={rec['pq']:.4f}")
    L.append(
        f"  v3-B Oracle Gate (O1 ONLY, >= +{gate.get('threshold', 0.015):.3f}): "
        f"O1_pass={gate.get('o1_pass')} -> v3b_pilot_recommended={gate.get('v3b_pilot_recommended')} "
        f"(O2/O3 are upper-bound diagnostics only)"
    )

    for stage_name, agg in dev280_diags.items():
        L.append(
            f"\n--- {stage_name} (`dev280` n={agg['n_wells']}, windows={agg['n_windows']}, "
            f"GT/w={agg['gt_per_win']:.2f}, pred/w={agg['pred_per_win']:.2f}) ---"
        )
        L.append(
            f"  PQ={agg['well_pq_mean'] or 0.0:.4f} | PQ_if_F1=1.0={agg['well_pq_if_f1_mean'] or 0.0:.4f} | "
            f"single_GT={agg['single_gt_win_pq']:.4f} | multi_GT={agg['multi_gt_win_pq']:.4f}"
        )
        mf = agg["matched_f"]
        L.append(f"  Matched F Histogram (n={mf['total_matched']}, mean={mf['mean_f'] or 0.0:.4f}):")
        for bname, _, _ in MATCHED_F_BINS:
            hb = mf["histogram"][bname]
            L.append(
                f"    [{bname}] {hb['count']:6d} ({100.0 * hb['share']:5.1f}%) | "
                f"P={hb['mean_prec'] or 0.0:.3f} R={hb['mean_rec'] or 0.0:.3f}"
            )
        L.append(f"  Matched F < 0.90 Tail Causes (n={mf['tail_lt_090_total']}):")
        for cname in TAIL_CAUSE_BUCKETS:
            tc = mf["tail_causes"][cname]
            L.append(
                f"    {cname:30s} {tc['count']:6d} ({100.0 * tc['share_of_tail']:5.1f}%) | "
                f"F={tc['mean_f'] or 0.0:.3f} P={tc['mean_prec'] or 0.0:.3f} R={tc['mean_rec'] or 0.0:.3f} | "
                f"pq_loss/w={tc['pq_loss_mean_per_win']:.4f}"
            )
        sh = agg["shared_stem_stolen"]
        L.append(f"  Shared Stem Stolen Breakdown (total={sh['total']}, mcf_had_2nd_copy_in_dropped={sh['mcf_had_2nd_copy_in_dropped']}):")
        for sb in SHARED_STEM_SUB_BUCKETS:
            b = sh["buckets"][sb]
            L.append(
                f"    {sb:38s} {b['count']:6d} ({100.0 * b['share']:5.1f}%) | "
                f"per_w={b['per_win']:.3f} | mean_mult2={b['mean_mult2_u8'] or 0.0:.3f}"
            )
        rf = agg["ranker_filtered"]
        L.append(
            f"  Ranker Filtered LOO (total={rf['total']}): "
            f"pos_LOO>0={rf['pos_loo_gt0']} ({100.0 * rf['pos_loo_gt0_frac']:5.1f}%), "
            f"pos_LOO>=0.05={rf['pos_loo_ge005']} ({100.0 * rf['pos_loo_ge005_frac']:5.1f}%), "
            f"naive_additive_pos/w={rf['mean_pos_delta_pq_per_win']:+.4f} | "
            f"joint_add_all_ge005 (n={rf.get('joint_ge005_n_cands', 0)}): "
            f"delta_pq/w={rf.get('joint_ge005_mean_delta_pq_per_win', 0.0):+.4f} "
            f"(well={rf.get('joint_ge005_mean_delta_pq_per_well', 0.0):+.4f})"
        )
        L.append(f"  MISSED={agg['missed_total']} | SPURIOUS={agg['spur_total']}")
    return "\n".join(L) + "\n"
