"""Hybrid C1 U Seed2Curve 1D Inference, 2-Pass Seeding, Medoid Consensus & DAgger Expected-PQ Ranker.

All caches are compact 1D representations (~2-4 KB/curve) stored on `/mnt/e/`.
No 2D masks or float32 caches are written.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.curve_pq import MIN_LEN, PAIR_F_MIN, TAU, _pair_f, _prepare

# ---------------------------------------------------------------------------
# 1. Batched 1D Soft-Argmax Decoding & Compact Serialization
# ---------------------------------------------------------------------------

def decode_1d_local_softargmax(
    row_x_logit: np.ndarray,      # (h2, w2) float32
    row_present_logit: np.ndarray,  # (h2,) float32
    *,
    stride: float = 2.0,
    pres_thr: float = 0.35,
    jump_break_px: float = 40.0,
    min_run_rows: int = 8,
) -> tuple[np.ndarray, np.ndarray, list[list[list[float]]]]:
    """Decode `(h2, w2)` logits using argmax + 3-bin local soft-argmax.

    Never interpolates across large horizontal wrap-around jumps (`|dx| > jump_break_px`).
    Returns `(x_px [h2], pres_prob [h2], metric_parts)`.
    """
    h2, w2 = row_x_logit.shape
    pres_prob = 1.0 / (1.0 + np.exp(-np.clip(row_present_logit.astype(np.float32), -30.0, 30.0)))
    arg = np.argmax(row_x_logit, axis=1)  # (h2,)

    # 3-bin local soft-argmax around argmax
    x_sub = np.empty(h2, dtype=np.float32)
    for r in range(h2):
        c = int(arg[r])
        c0 = max(0, c - 1)
        c1 = min(w2, c + 2)
        loc = row_x_logit[r, c0:c1].astype(np.float64)
        loc = loc - loc.max()
        w = np.exp(loc)
        w /= w.sum() + 1e-12
        bins = np.arange(c0, c1, dtype=np.float64)
        x_sub[r] = float((bins * w).sum() * stride)

    # Split into contiguous polyline parts where pres_prob >= pres_thr and |dx| <= jump_break_px
    parts: list[list[list[float]]] = []
    cur: list[list[float]] = []
    prev_x: float | None = None
    for r in range(h2):
        if pres_prob[r] < pres_thr:
            if len(cur) >= min_run_rows:
                parts.append(cur)
            cur = []
            prev_x = None
            continue
        x = float(x_sub[r])
        y = float(r * stride)
        if prev_x is not None and abs(x - prev_x) > jump_break_px:
            if len(cur) >= min_run_rows:
                parts.append(cur)
            cur = [[x, y]]
        else:
            cur.append([x, y])
        prev_x = x
    if len(cur) >= min_run_rows:
        parts.append(cur)

    return x_sub, pres_prob, parts


def pack_compact_1d_curve(
    x_px: np.ndarray,
    pres_prob: np.ndarray,
    *,
    ann: float,
    f1: float,
    seed_xy: tuple[float, float],
    seed_priority: float,
    pass_id: int,
    stride: float = 2.0,
) -> dict[str, Any]:
    """Pack a 1D curve into ~2.4 KB compact dict (`uint16` x*8, `uint8` pres*255)."""
    xq = np.clip(np.round(x_px * 8.0), 0, 65535).astype(np.uint16)
    pq = np.clip(np.round(pres_prob * 255.0), 0, 255).astype(np.uint8)
    return {
        "x_u16": xq,
        "p_u8": pq,
        "stride": float(stride),
        "ann": float(ann),
        "f1": float(f1),
        "seed_xy": (float(seed_xy[0]), float(seed_xy[1])),
        "seed_priority": float(seed_priority),
        "pass_id": int(pass_id),
    }


def unpack_compact_1d_curve(rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Unpack compact 1D curve back to float32 `(x_px, pres_prob)`."""
    return rec["x_u16"].astype(np.float32) / 8.0, rec["p_u8"].astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# 2. 2-Pass Smart Seeding
# ---------------------------------------------------------------------------

def select_pass1_isolated_seeds(
    c1_candidates: Sequence[dict[str, Any]],
    *,
    win_h: int,
    win_w: int,
    y_ctx0: int,
    seeds_per_curve: int = 3,
    max_seeds: int = 96,
    dedup_px: float = 10.0,
) -> list[tuple[float, float, float]]:
    """Select 2-4 seeds per C1 candidate on rows with maximum horizontal isolation + extrema."""
    # Sample each candidate's (y -> mean x) in window-local coords
    cand_rows: list[dict[int, float]] = []
    for c in c1_candidates:
        rmap: dict[int, float] = {}
        for p in c.get("parts", []):
            a = np.asarray(p, dtype=np.float64)
            if a.ndim != 2 or len(a) < 2:
                continue
            for pt in a:
                ry = int(round((pt[1] - y_ctx0) / 4.0)) * 4
                if 8 <= ry <= win_h - 9:
                    rmap[ry] = float(pt[0])
        cand_rows.append(rmap)

    raw: list[tuple[float, float, float]] = []
    for idx, c in enumerate(c1_candidates):
        rmap = cand_rows[idx]
        if len(rmap) < 3:
            continue
        ys = sorted(rmap.keys())
        xs = np.array([rmap[y] for y in ys], dtype=np.float64)
        # Compute min horizontal distance to any OTHER candidate at each row
        isos = np.full(len(ys), float(win_w), dtype=np.float64)
        for j, other in enumerate(cand_rows):
            if j == idx or not other:
                continue
            for k, y in enumerate(ys):
                ox = other.get(y)
                if ox is not None:
                    d = abs(xs[k] - ox)
                    if d < isos[k]:
                        isos[k] = d

        # Always include 1 extremum (max deviation from curve median x)
        med_x = float(np.median(xs))
        ext_i = int(np.argmax(np.abs(xs - med_x)))
        chosen_idx = [ext_i]

        # Add remaining seeds with highest horizontal isolation, spaced in y
        order = np.argsort(-isos)
        for oi in order:
            if len(chosen_idx) >= seeds_per_curve:
                break
            if all(abs(ys[int(oi)] - ys[ci]) >= 48 for ci in chosen_idx):
                chosen_idx.append(int(oi))

        prio_base = float(c.get("score", c.get("mean_conf", 0.5)))
        for ci in chosen_idx:
            sx = float(np.clip(xs[ci], 2.0, float(win_w - 3)))
            sy = float(np.clip(ys[ci], 8.0, float(win_h - 9)))
            raw.append((prio_base + 0.001 * float(isos[ci]), sx, sy))

    raw.sort(key=lambda t: -t[0])
    kept: list[tuple[float, float, float]] = []
    for prio, sx, sy in raw:
        if all(math.hypot(sx - kx, sy - ky) >= dedup_px for _p, kx, ky in kept):
            kept.append((prio, sx, sy))
            if len(kept) >= max_seeds:
                break
    return kept


def select_pass2_residual_seeds(
    ink_map: np.ndarray,                 # (H, W) float32 in [0, 1]
    pass1_recs: Sequence[dict[str, Any]],
    *,
    mode: str = "RGB",
    dilate_px: int = 5,
    min_comp_rows: int = 36,
    max_seeds: int = 16,
) -> list[tuple[float, float, float]]:
    """Subtract dilated Pass-1 predictions (ann>0.3, f1>0.3) from ink_map and seed residual components."""
    h, w = ink_map.shape
    ink_thr = 0.18 if mode == "P" else 0.28
    rem = (ink_map > ink_thr).astype(np.uint8)

    cov = np.zeros((h, w), dtype=np.uint8)
    for rec in pass1_recs:
        if rec.get("ann", 0.0) <= 0.3 or rec.get("f1", 0.0) <= 0.3:
            continue
        xp, pp = unpack_compact_1d_curve(rec)
        st = float(rec.get("stride", 2.0))
        for r in range(len(xp)):
            if pp[r] >= 0.35:
                yy = int(np.clip(round(r * st), 0, h - 1))
                xx = int(np.clip(round(xp[r]), 0, w - 1))
                x0, x1 = max(0, xx - dilate_px), min(w, xx + dilate_px + 1)
                y0, y1 = max(0, yy - 1), min(h, yy + 2)
                cov[y0:y1, x0:x1] = 1

    rem[cov > 0] = 0
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(rem, connectivity=8)
    seeds: list[tuple[float, float, float]] = []
    comps = []
    for lbl in range(1, num_lbl):
        comp_h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if comp_h >= min_comp_rows and area >= min_comp_rows:
            comps.append((comp_h, lbl))
    comps.sort(reverse=True)

    for comp_h, lbl in comps:
        if len(seeds) >= max_seeds:
            break
        ys, xs = np.where(labels == lbl)
        order = np.argsort(ys)
        ys, xs = ys[order], xs[order]
        for q in (0.33, 0.67) if comp_h >= 120 else (0.5,):
            if len(seeds) >= max_seeds:
                break
            idx = int(np.clip(round(q * (len(ys) - 1)), 0, len(ys) - 1))
            seeds.append((0.5 + 0.001 * float(comp_h), float(xs[idx]), float(ys[idx])))
    return seeds


# ---------------------------------------------------------------------------
# 3. Greedy Medoid Clustering + Weighted-Median Consensus
# ---------------------------------------------------------------------------

def _curve_pair_metrics(
    x1: np.ndarray, p1: np.ndarray,
    x2: np.ndarray, p2: np.ndarray,
    *,
    stride: float = 2.0,
    pres_thr: float = 0.35,
) -> tuple[float, float, float]:
    """Compute `(F1_4px, max_contig_div_6px, max_contig_xor_px)` between two 1D curves."""
    a1 = p1 >= pres_thr
    a2 = p2 >= pres_thr
    n1 = int(a1.sum())
    n2 = int(a2.sum())
    if n1 == 0 or n2 == 0:
        return 0.0, float(max(n1, n2) * stride), float(max(n1, n2) * stride)

    both = a1 & a2
    dx = np.abs(x1 - x2)
    tp = int((both & (dx <= TAU)).sum())
    f1_4 = (2.0 * tp) / float(n1 + n2)

    # Max contiguous divergence > 6 px (where both present) or XOR (one present, one absent)
    div6 = both & (dx > 6.0)
    xor = a1 ^ a2

    def _max_run(mask: np.ndarray) -> float:
        best, cur = 0, 0
        for v in mask:
            if v:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return float(best * stride)

    return float(f1_4), _max_run(div6), _max_run(xor)


def _weighted_median_inliers(vals: np.ndarray, weights: np.ndarray, tol_px: float = 3.0) -> float:
    order = np.argsort(vals)
    v = vals[order]
    w = weights[order]
    cw = np.cumsum(w)
    med = float(v[np.searchsorted(cw, 0.5 * cw[-1])])
    inl = np.abs(v - med) <= tol_px
    if inl.any() and w[inl].sum() > 0:
        return float((v[inl] * w[inl]).sum() / w[inl].sum())
    return med


def greedy_medoid_cluster(
    recs: Sequence[dict[str, Any]],
    *,
    f1_min: float = 0.92,
    max_div6_px: float = 30.0,
    max_xor_px: float = 80.0,
) -> list[dict[str, Any]]:
    """Cluster true duplicate predictions via Greedy Medoid Clustering (NO single-linkage!).

    Preserves 80-95% shared-stem twins as separate clusters.
    Computes weighted-median consensus `x(y)`, `cycle_consistency`, `cluster_size`, `seed_y_span`.
    """
    if not recs:
        return []
    items = []
    for r in recs:
        xp, pp = unpack_compact_1d_curve(r)
        q = float(r.get("ann", 0.5)) * float(r.get("f1", 0.5))
        items.append((q, r, xp, pp))
    items.sort(key=lambda t: -t[0])

    clusters: list[list[tuple[float, dict[str, Any], np.ndarray, np.ndarray]]] = []
    for item in items:
        _q, _r, xp, pp = item
        placed = False
        for cl in clusters:
            # Compare ONLY against cluster medoid (cl[0]) -> NO single-linkage chaining!
            _mq, _mr, mxp, mpp = cl[0]
            f1_4, div6, xor_px = _curve_pair_metrics(xp, pp, mxp, mpp, stride=float(_mr.get("stride", 2.0)))
            if f1_4 >= f1_min and div6 < max_div6_px and xor_px < max_xor_px:
                cl.append(item)
                placed = True
                break
        if not placed:
            clusters.append([item])

    out: list[dict[str, Any]] = []
    for cl in clusters:
        _mq, mr, mxp, mpp = cl[0]
        h2 = len(mxp)
        stride = float(mr.get("stride", 2.0))
        if len(cl) == 1:
            cons_x, cons_p = mxp.copy(), mpp.copy()
            cc = 1.0
        else:
            xs_mat = np.stack([it[2] for it in cl], axis=0)  # (M, h2)
            ps_mat = np.stack([it[3] for it in cl], axis=0)
            ws = np.array([max(1e-4, it[0]) ** 2 for it in cl], dtype=np.float64)
            ws /= ws.sum()
            cons_p = np.tensordot(ws, ps_mat, axes=(0, 0)).astype(np.float32)
            cons_x = np.empty(h2, dtype=np.float32)
            for row in range(h2):
                act = ps_mat[:, row] >= 0.35
                if act.any():
                    cons_x[row] = _weighted_median_inliers(xs_mat[act, row], ws[act], tol_px=3.0)
                else:
                    cons_x[row] = float((xs_mat[:, row] * ws).sum())
            f1s = [_curve_pair_metrics(it[2], it[3], cons_x, cons_p, stride=stride)[0] for it in cl]
            cc = float(np.mean(f1s))

        seed_ys = [float(it[1]["seed_xy"][1]) for it in cl]
        _, _, parts = decode_1d_local_softargmax(
            np.zeros((1, 1), dtype=np.float32), np.zeros(1, dtype=np.float32)
        ) if False else (None, None, None)
        # Reconstruct metric parts from consensus (x, p)
        parts_out: list[list[list[float]]] = []
        cur: list[list[float]] = []
        prev_x: float | None = None
        for r_i in range(h2):
            if cons_p[r_i] < 0.35:
                if len(cur) >= 8:
                    parts_out.append(cur)
                cur = []
                prev_x = None
                continue
            xv = float(cons_x[r_i])
            yv = float(r_i * stride)
            if prev_x is not None and abs(xv - prev_x) > 40.0:
                if len(cur) >= 8:
                    parts_out.append(cur)
                cur = [[xv, yv]]
            else:
                cur.append([xv, yv])
            prev_x = xv
        if len(cur) >= 8:
            parts_out.append(cur)

        out.append({
            "x_px": cons_x,
            "pres_prob": cons_p,
            "stride": stride,
            "parts": parts_out,
            "ann": float(max(it[1].get("ann", 0.0) for it in cl)),
            "f1": float(max(it[1].get("f1", 0.0) for it in cl)),
            "cycle_consistency": float(cc),
            "cluster_size": int(len(cl)),
            "seed_y_span": float(max(seed_ys) - min(seed_ys)) if len(seed_ys) > 1 else 0.0,
            "pass_id": int(min(it[1].get("pass_id", 1) for it in cl)),
            "is_c1": 0,
            "best_c1_f1": float(mr.get("best_c1_f1", 0.0)),
        })
    return out


# ---------------------------------------------------------------------------
# 4. Sequential Greedy Expected-PQ (DAgger) + Backward Pruning
# ---------------------------------------------------------------------------

DYNAMIC_FEATURE_NAMES: list[str] = [
    "max_f1_to_S",
    "union_cov_frac_4",
    "union_cov_frac_6",
    "excl_len_6",
    "max_contig_excl_6",
    "excl_ink_mean",
    "excl_ink_sum",
    "excl_seed_count",
    "excl_seed_max_ann",
    "excl_seed_max_f1",
    "excl_std_x",
    "ann",
    "f1",
    "cycle_consistency",
    "is_c1",
    "best_c1_f1",
    "pass_id",
    "cluster_size",
    "seed_y_span",
    "cont_top",
    "cont_bot",
]


def _rasterize_1d_pts(cand: dict[str, Any], h2: int = 864, stride: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Return `(x_px [h2], active [h2] bool)` for fast set-coverage calculations."""
    if "x_px" in cand and "pres_prob" in cand and len(cand["x_px"]) == h2:
        return cand["x_px"], cand["pres_prob"] >= 0.35
    x_arr = np.zeros(h2, dtype=np.float32)
    act = np.zeros(h2, dtype=bool)
    for p in cand.get("parts", []):
        a = np.asarray(p, dtype=np.float64)
        for pt in a:
            ry = int(round(pt[1] / stride))
            if 0 <= ry < h2:
                x_arr[ry] = float(pt[0])
                act[ry] = True
    return x_arr, act


def compute_dynamic_features(
    cand: dict[str, Any],
    selected: Sequence[dict[str, Any]],
    *,
    ink_map: np.ndarray | None = None,
    all_seeds: Sequence[dict[str, Any]] = (),
    h2: int = 864,
    stride: float = 2.0,
) -> np.ndarray:
    """Compute 21 dynamic + static features of `cand` conditioned on selected set `S`."""
    cx, cact = _rasterize_1d_pts(cand, h2=h2, stride=stride)
    n_act = int(cact.sum())
    if n_act == 0:
        return np.zeros(len(DYNAMIC_FEATURE_NAMES), dtype=np.float32)

    cov4 = np.zeros(h2, dtype=bool)
    cov6 = np.zeros(h2, dtype=bool)
    max_f1 = 0.0
    for s in selected:
        sx, sact = _rasterize_1d_pts(s, h2=h2, stride=stride)
        both = cact & sact
        if both.any():
            dx = np.abs(cx - sx)
            m4 = both & (dx <= 4.0)
            m6 = both & (dx <= 6.0)
            cov4 |= m4
            cov6 |= m6
            ns = int(sact.sum())
            f1 = (2.0 * int(m4.sum())) / float(n_act + ns)
            if f1 > max_f1:
                max_f1 = f1

    u_cov4 = float(cov4.sum()) / float(n_act)
    u_cov6 = float(cov6.sum()) / float(n_act)
    excl = cact & (~cov6)
    excl_len = float(excl.sum() * stride)

    best_run, cur_run = 0, 0
    for v in excl:
        if v:
            cur_run += 1
            if cur_run > best_run:
                best_run = cur_run
        else:
            cur_run = 0
    max_contig_excl = float(best_run * stride)

    excl_xs = cx[excl]
    excl_std_x = float(np.std(excl_xs)) if len(excl_xs) > 1 else 0.0

    # Exclusive ink
    excl_ink_mean, excl_ink_sum = 0.0, 0.0
    if cand.get("ink_row") is not None and excl.any():
        # precomputed ink sampled along the candidate (one value per stride row)
        vals = np.asarray(cand["ink_row"], dtype=np.float32)[:h2][excl[: len(cand["ink_row"])]] if len(cand["ink_row"]) >= h2 else np.zeros(1, dtype=np.float32)
        excl_ink_mean = float(vals.mean()) if len(vals) else 0.0
        excl_ink_sum = float(vals.sum())
    elif ink_map is not None and excl.any():
        ih, iw = ink_map.shape
        rys = np.where(excl)[0]
        ys = np.clip(np.round(rys * stride).astype(int), 0, ih - 1)
        xs = np.clip(np.round(cx[rys]).astype(int), 0, iw - 1)
        vals = ink_map[ys, xs]
        excl_ink_mean = float(vals.mean())
        excl_ink_sum = float(vals.sum())

    # Exclusive seed support
    excl_seed_cnt = 0
    excl_seed_ann = 0.0
    excl_seed_f1 = 0.0
    for sd in all_seeds:
        sx, sy = float(sd["seed_xy"][0]), float(sd["seed_xy"][1])
        ry = int(np.clip(round(sy / stride), 0, h2 - 1))
        if excl[ry] and abs(cx[ry] - sx) <= 6.0:
            excl_seed_cnt += 1
            excl_seed_ann = max(excl_seed_ann, float(sd.get("ann", 0.0)))
            excl_seed_f1 = max(excl_seed_f1, float(sd.get("f1", 0.0)))

    return np.array([
        max_f1,
        u_cov4,
        u_cov6,
        excl_len,
        max_contig_excl,
        excl_ink_mean,
        excl_ink_sum,
        float(excl_seed_cnt),
        excl_seed_ann,
        excl_seed_f1,
        excl_std_x,
        float(cand.get("ann", 0.0)),
        float(cand.get("f1", 0.0)),
        float(cand.get("cycle_consistency", 1.0)),
        float(cand.get("is_c1", 0)),
        float(cand.get("best_c1_f1", 0.0)),
        float(cand.get("pass_id", 1)),
        float(cand.get("cluster_size", 1)),
        float(cand.get("seed_y_span", 0.0)),
        float(cand.get("cont_top", 0.0)),
        float(cand.get("cont_bot", 0.0)),
    ], dtype=np.float32)


def exact_marginal_gain(
    cand: dict[str, Any],
    selected: Sequence[dict[str, Any]],
    gt_objs: Sequence[Any],
    z_loc: np.ndarray,
) -> float:
    """Exact Hungarian marginal Curve-PQ gain `PQ(S U {cand}) - PQ(S)` (with F_min=0.5)."""
    def _pq(pset: Sequence[dict[str, Any]]) -> float:
        n_g = len(gt_objs)
        n_p = len(pset)
        if n_g == 0 and n_p == 0:
            return 1.0
        if n_g == 0 or n_p == 0:
            return 0.0
        pr_s = [c for c in (_prepare(p["parts"], z_loc) for p in pset) if c is not None]
        if not pr_s:
            return 0.0
        F = np.zeros((len(pr_s), n_g), dtype=np.float64)
        for i, ps in enumerate(pr_s):
            for g, gs in enumerate(gt_objs):
                fv = float(_pair_f(ps, gs))
                if fv >= PAIR_F_MIN:
                    F[i, g] = fv
        ri, ci = linear_sum_assignment(-F)
        m_sum = sum(float(F[r, c]) for r, c in zip(ri.tolist(), ci.tolist()) if F[r, c] >= PAIR_F_MIN)
        return float(m_sum) / (0.5 * (float(n_g) + float(len(pr_s))))

    return _pq(list(selected) + [cand]) - _pq(selected)


def greedy_select_with_backward_pruning(
    pool: Sequence[dict[str, Any]],
    scorer_fn: Any,  # callable(X_feat [N, D]) -> scores [N]
    *,
    tau_stop: float = 0.01,
    tau_prune: float = 0.0,
    ink_map: np.ndarray | None = None,
    all_seeds: Sequence[dict[str, Any]] = (),
    h2: int = 864,
    stride: float = 2.0,
) -> list[dict[str, Any]]:
    """Sequential Greedy Expected-PQ selection + Backward Pruning (removes initial chimeras)."""
    remaining = list(range(len(pool)))
    selected_idx: list[int] = []

    while remaining:
        selected_objs = [pool[i] for i in selected_idx]
        feats = np.stack([
            compute_dynamic_features(
                pool[i], selected_objs, ink_map=ink_map, all_seeds=all_seeds, h2=h2, stride=stride
            )
            for i in remaining
        ], axis=0)
        preds = np.asarray(scorer_fn(feats), dtype=np.float64)
        best_pos = int(np.argmax(preds))
        if preds[best_pos] <= tau_stop:
            break
        selected_idx.append(remaining.pop(best_pos))

    # Backward pruning: remove any element whose marginal contribution given S \ {s} < tau_prune
    changed = True
    while changed and len(selected_idx) > 1:
        changed = False
        feats = []
        for k, idx in enumerate(selected_idx):
            others = [pool[j] for m, j in enumerate(selected_idx) if m != k]
            feats.append(
                compute_dynamic_features(
                    pool[idx], others, ink_map=ink_map, all_seeds=all_seeds, h2=h2, stride=stride
                )
            )
        preds = np.asarray(scorer_fn(np.stack(feats, axis=0)), dtype=np.float64)
        worst_k = int(np.argmin(preds))
        if preds[worst_k] < tau_prune:
            selected_idx.pop(worst_k)
            changed = True

    return [pool[i] for i in selected_idx]
