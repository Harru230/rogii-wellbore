"""Junction-resolving, tangent- and color-aware curve tracker (`curves_from_mask_v2`).

Fixes the core flaws of the baseline post-processor:
1. Never merges crossing curves into one connected component: excises junction neighborhoods
   (`deg >= 3` or model-predicted `junction_prob`), orders pixel chains along arc length, and
   solves global 1-to-1 Hungarian matching across crossings using tangent continuity + color.
2. Handles shallow-angle crossings that skeletonize into two T-junctions sharing a short neck
   by allowing short double-touched junction necks to be traversed by multiple crossing paths.
3. Links dashed/gapped curves via tangent-clamped projection + color consistency, and optionally
   links wrap-around "jumping lines" across tracks.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

MAX_CURVES = 300
MAX_POINTS = 4_800_000


def _order_chain_pixels(adj: csr_matrix, nodes: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Order node indices of a degree<=2 chain from one end to the other, oriented top-to-bottom."""
    if len(nodes) <= 2:
        if len(nodes) == 2 and (ys[nodes[0]] > ys[nodes[1]] or (ys[nodes[0]] == ys[nodes[1]] and xs[nodes[0]] > xs[nodes[1]])):
            return nodes[::-1]
        return nodes
    sub = adj[nodes][:, nodes]
    degs = np.asarray(sub.sum(axis=1)).ravel()
    endpoints = np.flatnonzero(degs == 1)
    start = int(endpoints[0]) if len(endpoints) > 0 else 0
    visited = np.zeros(len(nodes), dtype=bool)
    order = np.empty(len(nodes), dtype=np.int64)
    cur = start
    for k in range(len(nodes)):
        visited[cur] = True
        order[k] = nodes[cur]
        nbrs = sub.indices[sub.indptr[cur]:sub.indptr[cur + 1]]
        nxt = -1
        for nb in nbrs:
            if not visited[nb]:
                nxt = int(nb)
                break
        if nxt < 0:
            order = order[:k + 1]
            break
        cur = nxt
    if ys[order[0]] > ys[order[-1]] or (ys[order[0]] == ys[order[-1]] and xs[order[0]] > xs[order[-1]]):
        order = order[::-1]
    return order


def _fit_outward_tangent(pts: np.ndarray, at_end: bool, window: int = 24, inset: int = 6) -> np.ndarray:
    """Unit tangent vector pointing outward from the chain endpoint, inset slightly to avoid Y-junction hooks."""
    n = len(pts)
    ins = min(inset, max(0, (n - 3) // 3))
    if at_end:
        hi = n - ins
        lo = max(0, hi - window)
        sub = pts[lo:hi]
    else:
        lo = ins
        hi = min(n, lo + window)
        sub = pts[lo:hi][::-1]
    if len(sub) < 2:
        sub = pts[-2:] if at_end else pts[:2][::-1]
    if len(sub) < 2:
        return np.array([0.0, 1.0 if at_end else -1.0])
    vec = sub[-1] - sub[0]
    norm = float(np.hypot(vec[0], vec[1]))
    if norm < 1e-6:
        return np.array([0.0, 1.0 if at_end else -1.0])
    return vec / norm


def _arc_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())


def curves_from_mask_v2(
    mask: np.ndarray,
    image: np.ndarray | None = None,
    junction_mask: np.ndarray | None = None,
    min_chain_px: int = 4,
    min_track_len: float = 55.0,
    junc_radius: int = 3,
    max_neck_px: int = 65,
    max_crossing_dist: float = 85.0,
    gap_max: float = 1500.0,
    col_max: float = 95.0,
    enable_jump_links: bool = True,
    jump_dx_range: tuple[float, float] = (180.0, 650.0),
    jump_dy_max: float = 55.0,
    dp_tol: float = 0.8,
) -> list:
    """Extract continuous polylines from a binary mask while resolving crossings and gaps."""
    H, W = mask.shape
    skel = skeletonize(mask > 0)
    ys, xs = np.nonzero(skel)
    n = len(ys)
    if n < 10:
        return []

    key = ys.astype(np.int64) * W + xs
    edges = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H)
        nk = key[ok] + dy * W + dx
        pos = np.searchsorted(key, nk)
        pos[pos >= n] = n - 1
        hit = key[pos] == nk
        u = np.flatnonzero(ok)[hit]
        v = pos[hit]
        if len(u):
            edges.append((u, v))
    if not edges:
        return []

    a = np.concatenate([e[0] for e in edges])
    b = np.concatenate([e[1] for e in edges])
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)

    is_junc = deg >= 3
    if junction_mask is not None:
        is_junc = is_junc | (junction_mask[ys, xs] > 0)

    # Dilate junction mask along skeleton graph by `junc_radius` hops so 2x2/staircase junction clusters are cleanly excised
    full_adj = coo_matrix(
        (np.ones(2 * len(a), np.int8), (np.concatenate([a, b]), np.concatenate([b, a]))),
        shape=(n, n),
    ).tocsr()
    junc_zone = is_junc.copy()
    for _ in range(junc_radius):
        if not junc_zone.any():
            break
        junc_zone = junc_zone | (full_adj.dot(junc_zone.astype(np.int32)) > 0)

    # Keep only edges strictly outside junction zones
    keep_edge = (~junc_zone[a]) & (~junc_zone[b])
    ak, bk = a[keep_edge], b[keep_edge]
    chain_adj = coo_matrix(
        (np.ones(2 * len(ak), np.int8), (np.concatenate([ak, bk]), np.concatenate([bk, ak]))),
        shape=(n, n),
    ).tocsr()
    n_chains, chain_id = connected_components(chain_adj, directed=False)

    order = np.argsort(chain_id, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(chain_id[order])) + 1)

    # Check which skeleton nodes touch a junction zone (used to detect short shared necks at shallow X-crossings)
    touches_junc = full_adj.dot(junc_zone.astype(np.int32)) > 0

    chains = []
    for g in groups:
        if len(g) == 1 and junc_zone[g[0]]:
            continue
        if len(g) < min_chain_px:
            continue
        ordered = _order_chain_pixels(chain_adj, g, xs, ys)
        if len(ordered) < min_chain_px:
            continue
        # Excise short shared medial-axis necks (`>---<`) between two Y-junctions of thick shallow crossings:
        # inside such a neck the skeleton follows the symmetric bisector and loses incoming curve slopes.
        # Removing the neck lets incoming & outgoing branches match directly across the crossing by true ray projection!
        both_junc = bool(touches_junc[ordered[0]] and touches_junc[ordered[-1]])
        if both_junc and len(ordered) <= max_neck_px:
            continue
        # Trim 2-3 px of Y-junction hook at ends that touched a junction so ray origin sits on the clean branch
        trim_s = min(3, len(ordered) // 5) if touches_junc[ordered[0]] else 0
        trim_e = min(3, len(ordered) // 5) if touches_junc[ordered[-1]] else 0
        if len(ordered) - trim_s - trim_e >= min_chain_px:
            ordered = ordered[trim_s:len(ordered) - trim_e if trim_e > 0 else len(ordered)]

        raw_pts = np.column_stack([xs[ordered], ys[ordered]]).astype(np.float64)
        if image is not None:
            interior = ordered[2:-2] if len(ordered) > 6 else ordered
            col = np.median(image[ys[interior], xs[interior]].astype(np.float64), axis=0)
        else:
            col = np.zeros(3, dtype=np.float64)

        t_start = _fit_outward_tangent(raw_pts, at_end=False)
        t_end = _fit_outward_tangent(raw_pts, at_end=True)
        simp = approximate_polygon(raw_pts, dp_tol)
        if len(simp) < 2:
            simp = raw_pts[[0, -1]]
        arc = _arc_length(simp)

        chains.append({
            "pts": simp,
            "raw_start": raw_pts[0],
            "raw_end": raw_pts[-1],
            "t_start": t_start,
            "t_end": t_end,
            "col": col,
            "arc": arc,
            "is_neck_dup": False,
        })

    if not chains:
        return []

    # ------------------------------------------------------------------
    # Stage 1: Global 1-to-1 Crossing Resolution across excised junctions
    # ------------------------------------------------------------------
    # Each chain `i` has two free ends: `(i, 0)` = start (top), `(i, 1)` = end (bottom).
    # Primarily match end `(i, 1)` -> start `(j, 0)` within `max_crossing_dist`,
    # but also allow general endpoint-to-endpoint for steep/horizontal segments.
    m_ch = len(chains)
    p_end = np.array([c["raw_end"] for c in chains])      # (M, 2)
    p_start = np.array([c["raw_start"] for c in chains])  # (M, 2)
    t_end = np.array([c["t_end"] for c in chains])        # (M, 2) outward from end
    t_start = np.array([c["t_start"] for c in chains])    # (M, 2) outward from start
    cols = np.array([c["col"] for c in chains])           # (M, 3)

    INF = 1e6
    cost_mat = np.full((m_ch, m_ch), INF, dtype=np.float64)
    diff = p_start[None, :, :] - p_end[:, None, :]        # vector from end_i to start_j: (M, M, 2)
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    cand_i, cand_j = np.nonzero((dist > 0.0) & (dist <= max_crossing_dist))

    for i, j in zip(cand_i.tolist(), cand_j.tolist()):
        if i == j:
            continue
        # Prevent linking a neck duplicate directly to its own twin
        if np.allclose(p_start[i], p_start[j]) and np.allclose(p_end[i], p_end[j]):
            continue
        v = diff[i, j]
        d = dist[i, j]
        u = v / max(d, 1e-6)
        # Tangent agreement: `t_end[i]` should point along `+u`, `t_start[j]` should point along `-u`
        cos_dir = float(-np.dot(t_end[i], t_start[j]))    # +1 when colinear & consistent!
        cos_i = float(np.dot(t_end[i], u))                # +1 when start_j lies straight ahead of end_i
        cos_j = float(np.dot(-t_start[j], u))             # +1 when end_i lies straight behind start_j
        if cos_dir < 0.15 or cos_i < 0.10 or cos_j < 0.10:
            continue
        # Perpendicular lateral offset from tangent rays
        perp_i = abs(v[0] * (-t_end[i, 1]) + v[1] * t_end[i, 0])
        perp_j = abs(v[0] * (-t_start[j, 1]) + v[1] * t_start[j, 0])
        perp_err = 0.5 * (perp_i + perp_j)
        if perp_err > 6.5 + 0.18 * d:
            continue
        col_diff = float(np.linalg.norm(cols[i] - cols[j]))
        if image is not None and col_diff > col_max:
            continue
        angle_pen = (1.0 - cos_dir) * 14.0 + (2.0 - cos_i - cos_j) * 8.0
        cost = 0.35 * d + 1.8 * perp_err + angle_pen + 0.18 * col_diff
        if chains[i]["is_neck_dup"] or chains[j]["is_neck_dup"]:
            cost += 1.5  # slight preference for primary copy unless needed by second crossing curve
        cost_mat[i, j] = cost

    next_of = {}
    prev_of = {}
    if np.any(cost_mat < INF):
        # Gate rows/cols that have at least one valid candidate so Hungarian doesn't force INF assignments
        active_r = np.flatnonzero((cost_mat < INF).any(axis=1))
        active_c = np.flatnonzero((cost_mat < INF).any(axis=0))
        sub_cost = cost_mat[np.ix_(active_r, active_c)]
        # Augment with dummy slack columns of cost `MAX_CROSS_COST = 28.0` so non-matching ends stay unlinked
        MAX_CROSS_COST = 28.0
        slack = np.full((len(active_r), len(active_r)), INF, dtype=np.float64)
        np.fill_diagonal(slack, MAX_CROSS_COST)
        aug = np.hstack([sub_cost, slack])
        ri, ci = linear_sum_assignment(aug)
        for r_idx, c_idx in zip(ri, ci):
            if c_idx < len(active_c) and aug[r_idx, c_idx] < MAX_CROSS_COST:
                u_ch = int(active_r[r_idx])
                v_ch = int(active_c[c_idx])
                next_of[u_ch] = v_ch
                prev_of[v_ch] = u_ch

    # Assemble Stage-1 super-chains (continuous across crossings: joined WITHOUT `None` gap)
    visited = set()
    super_chains = []

    def _emit_super(seq: list[int]):
        if len(seq) == 1 and chains[seq[0]]["is_neck_dup"]:
            return  # drop unused neck duplicates!
        pts_all = [chains[idx]["pts"] for idx in seq]
        merged_pts = np.concatenate(pts_all, axis=0)
        arc = sum(chains[idx]["arc"] for idx in seq)
        col_mean = np.mean([chains[idx]["col"] for idx in seq], axis=0)
        super_chains.append({
            "parts": [merged_pts],  # continuous!
            "start": chains[seq[0]]["raw_start"],
            "end": chains[seq[-1]]["raw_end"],
            "t_start": chains[seq[0]]["t_start"],
            "t_end": chains[seq[-1]]["t_end"],
            "col": col_mean,
            "arc": arc,
        })

    for i in range(m_ch):
        if i not in prev_of and i not in visited:
            seq = []
            cur = i
            while cur is not None and cur not in visited:
                visited.add(cur)
                seq.append(cur)
                cur = next_of.get(cur)
            _emit_super(seq)
    for i in range(m_ch):
        if i not in visited:
            seq = []
            cur = i
            while cur is not None and cur not in visited:
                visited.add(cur)
                seq.append(cur)
                cur = next_of.get(cur)
            _emit_super(seq)

    if not super_chains:
        return []

    # ------------------------------------------------------------------
    # Stage 2: Dashed / Gap Linking (inserts `None` gap) + Jumping Lines
    # ------------------------------------------------------------------
    ns = len(super_chains)
    if ns > 1 and gap_max > 0:
        starts = np.array([s["start"] for s in super_chains])
        ends = np.array([s["end"] for s in super_chains])
        t_ends = np.array([s["t_end"] for s in super_chains])
        t_starts = np.array([s["t_start"] for s in super_chains])
        scols = np.array([s["col"] for s in super_chains])

        by_top = np.argsort(starts[:, 1])
        tys = starts[by_top, 1]

        gap_cost = np.full((ns, ns), INF, dtype=np.float64)
        is_jump_link = np.zeros((ns, ns), dtype=bool)

        for i in range(ns):
            bx, by = ends[i]
            lo = np.searchsorted(tys, by - 12.0, side="left")
            hi = np.searchsorted(tys, by + gap_max, side="right")
            js = by_top[lo:hi]
            for j in js:
                j = int(j)
                if j == i:
                    continue
                tx, ty = starts[j]
                dy = ty - by
                dx = tx - bx
                adx = abs(dx)
                cd = float(np.linalg.norm(scols[i] - scols[j]))
                if image is not None and cd > col_max:
                    continue

                # Case A: Normal downward continuation across a gap (dashed line / text label occlusion)
                gap = max(dy, 0.0)
                # Blend clamped tangent projection with vertical continuity
                slope_i = np.clip(t_ends[i, 0] / max(t_ends[i, 1], 0.35), -0.6, 0.6) if t_ends[i, 1] > 0.2 else 0.0
                pred_x = bx + slope_i * min(gap, 120.0)
                proj_dx = min(adx, abs(tx - pred_x))
                if proj_dx <= 14.0 + 0.055 * gap:
                    c_val = proj_dx + 0.045 * gap + 0.22 * cd
                    if c_val < gap_cost[i, j]:
                        gap_cost[i, j] = c_val
                        is_jump_link[i, j] = False
                    continue

                # Case B: Wrap-around "jumping line" leaving one side of a track and re-entering the opposite side
                if enable_jump_links and (0.0 <= dy <= jump_dy_max) and (jump_dx_range[0] <= adx <= jump_dx_range[1]):
                    # End of `i` and start of `j` should move in the same horizontal direction (wrap-around!)
                    # e.g., moving right (`t_end_x > 0`), hitting right border, re-entering at left border (`dx < 0`) moving right (`-t_start_x > 0`)
                    dir_i_x = t_ends[i, 0]
                    dir_j_x = -t_starts[j, 0]
                    same_horiz_trend = (dir_i_x * dx < -0.15) and (dir_j_x * dx < -0.15)
                    if same_horiz_trend and (image is None or cd <= 45.0):
                        c_jump = 18.0 + 0.25 * dy + 0.02 * adx + 0.30 * cd
                        if c_jump < gap_cost[i, j]:
                            gap_cost[i, j] = c_jump
                            is_jump_link[i, j] = True

        if np.any(gap_cost < INF):
            act_r = np.flatnonzero((gap_cost < INF).any(axis=1))
            act_c = np.flatnonzero((gap_cost < INF).any(axis=0))
            sub_g = gap_cost[np.ix_(act_r, act_c)]
            MAX_GAP_COST = 65.0
            slack = np.full((len(act_r), len(act_r)), INF, dtype=np.float64)
            np.fill_diagonal(slack, MAX_GAP_COST)
            ri, ci = linear_sum_assignment(np.hstack([sub_g, slack]))
            g_next, g_prev = {}, {}
            for r_idx, c_idx in zip(ri, ci):
                if c_idx < len(act_c) and sub_g[r_idx, c_idx] < MAX_GAP_COST:
                    u_s, v_s = int(act_r[r_idx]), int(act_c[c_idx])
                    g_next[u_s] = v_s
                    g_prev[v_s] = u_s

            vis2 = set()
            merged_tracks = []
            for idx0 in list(range(ns)):
                if idx0 not in g_prev and idx0 not in vis2:
                    seq = []
                    cur = idx0
                    while cur is not None and cur not in vis2:
                        vis2.add(cur)
                        seq.append(cur)
                        cur = g_next.get(cur)
                    merged_tracks.append((seq, is_jump_link))
            for idx0 in range(ns):
                if idx0 not in vis2:
                    seq = []
                    cur = idx0
                    while cur is not None and cur not in vis2:
                        vis2.add(cur)
                        seq.append(cur)
                        cur = g_next.get(cur)
                    merged_tracks.append((seq, is_jump_link))
        else:
            merged_tracks = [([i], None) for i in range(ns)]
    else:
        merged_tracks = [([i], None) for i in range(ns)]

    # ------------------------------------------------------------------
    # Stage 3: Format as submission polylines (integer coords, `None` gaps)
    # ------------------------------------------------------------------
    scored_tracks = []
    for seq, jump_mat in merged_tracks:
        total_arc = sum(super_chains[k]["arc"] for k in seq)
        if total_arc < min_track_len:
            continue
        poly = []
        for idx_in_seq, k in enumerate(seq):
            parts = super_chains[k]["parts"]
            if idx_in_seq > 0:
                prev_k = seq[idx_in_seq - 1]
                # Per Host (#760111), jumping lines are joined across the track without a gap;
                # dashed/occluded vertical gaps use `None` so they are not bridged by a straight line.
                if jump_mat is not None and jump_mat[prev_k, k]:
                    pass  # direct join across track
                else:
                    poly.append(None)
            for p_idx, p_arr in enumerate(parts):
                if p_idx > 0:
                    poly.append(None)
                poly.extend(np.rint(p_arr).astype(int).tolist())
        if len([pt for pt in poly if pt is not None]) >= 2:
            scored_tracks.append((total_arc, poly))

    scored_tracks.sort(key=lambda t: -t[0])
    out = []
    total_pts = 0
    for _, poly in scored_tracks[:MAX_CURVES]:
        n_pts = sum(1 for pt in poly if pt is not None)
        if total_pts + n_pts > MAX_POINTS:
            break
        out.append(poly)
        total_pts += n_pts
    return out
