"""Junction-resolving, tangent- and color-aware curve tracker (`curves_from_mask_v2`).

Fixes the core flaws of the baseline post-processor:
1. Never merges crossing curves into one connected component: excises junction neighborhoods
   (`deg >= 3` or model-predicted `junction_prob`), orders pixel chains along arc length, and
   solves global 1-to-1 Hungarian matching across crossings using tangent continuity + color.
2. Excises short shared medial-axis necks (`>---<`) at thick shallow-angle crossings so incoming
   and outgoing branches match directly along their true ray tangents.
3. Uses `cKDTree` candidate generation + block-diagonal bipartite connected-component Hungarian
   (mathematically 100% identical to global Hungarian, while scaling `O(M)` in RAM and time on
   80,000-px tall wells with thousands of dashed segments).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

MAX_CURVES = 300
MAX_POINTS = 4_800_000
INF = 1e6


def _solve_sparse_bipartite_matching(
    n_rows: int,
    n_cols: int,
    triples: list[tuple[int, int, float]],
    max_cost: float,
) -> tuple[dict[int, int], dict[int, int]]:
    """Exact global min-cost 1-to-1 matching with slack penalty `max_cost` decomposed by connected components.

    Because any two components share neither rows nor columns, solving Hungarian per bipartite
    connected component yields the exact same global optimum in `O(sum |C_k|^3)` instead of `O(M^3)`.
    """
    if not triples:
        return {}, {}
    rows = np.array([t[0] for t in triples], dtype=np.int32)
    cols = np.array([t[1] for t in triples], dtype=np.int32)
    costs = np.array([t[2] for t in triples], dtype=np.float64)

    # Bipartite graph on `n_rows + n_cols` nodes
    u = rows
    v = n_rows + cols
    bi_adj = coo_matrix(
        (np.ones(2 * len(u), dtype=np.int8), (np.concatenate([u, v]), np.concatenate([v, u]))),
        shape=(n_rows + n_cols, n_rows + n_cols),
    )
    _, comp_id = connected_components(bi_adj, directed=False)

    # Group edges by component of their row endpoint
    edge_comp = comp_id[rows]
    order = np.argsort(edge_comp, kind="stable")
    splits = np.flatnonzero(np.diff(edge_comp[order])) + 1
    edge_groups = np.split(order, splits)

    next_of: dict[int, int] = {}
    prev_of: dict[int, int] = {}

    for eg in edge_groups:
        r_glob = rows[eg]
        c_glob = cols[eg]
        w_vals = costs[eg]
        uniq_r, r_loc = np.unique(r_glob, return_inverse=True)
        uniq_c, c_loc = np.unique(c_glob, return_inverse=True)
        nr, nc = len(uniq_r), len(uniq_c)
        sub = np.full((nr, nc), INF, dtype=np.float64)
        # Keep minimum cost if duplicate `(r, c)` exist
        for rl, cl, w in zip(r_loc.tolist(), c_loc.tolist(), w_vals.tolist()):
            if w < sub[rl, cl]:
                sub[rl, cl] = w
        slack = np.full((nr, nr), INF, dtype=np.float64)
        np.fill_diagonal(slack, max_cost)
        aug = np.hstack([sub, slack])
        ri, ci = linear_sum_assignment(aug)
        for r_i, c_i in zip(ri.tolist(), ci.tolist()):
            if c_i < nc and sub[r_i, c_i] < max_cost:
                ug = int(uniq_r[r_i])
                vg = int(uniq_c[c_i])
                next_of[ug] = vg
                prev_of[vg] = ug

    return next_of, prev_of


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

    full_adj = coo_matrix(
        (np.ones(2 * len(a), np.int8), (np.concatenate([a, b]), np.concatenate([b, a]))),
        shape=(n, n),
    ).tocsr()
    junc_zone = is_junc.copy()
    for _ in range(junc_radius):
        if not junc_zone.any():
            break
        junc_zone = junc_zone | (full_adj.dot(junc_zone.astype(np.int32)) > 0)

    keep_edge = (~junc_zone[a]) & (~junc_zone[b])
    ak, bk = a[keep_edge], b[keep_edge]
    chain_adj = coo_matrix(
        (np.ones(2 * len(ak), np.int8), (np.concatenate([ak, bk]), np.concatenate([bk, ak]))),
        shape=(n, n),
    ).tocsr()
    _, chain_id = connected_components(chain_adj, directed=False)

    order = np.argsort(chain_id, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(chain_id[order])) + 1)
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
        both_junc = bool(touches_junc[ordered[0]] and touches_junc[ordered[-1]])
        if both_junc and len(ordered) <= max_neck_px:
            continue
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
        })

    if not chains:
        return []

    # ------------------------------------------------------------------
    # Stage 1: Global 1-to-1 Crossing Resolution (`cKDTree` + sparse Hungarian)
    # ------------------------------------------------------------------
    m_ch = len(chains)
    p_end = np.array([c["raw_end"] for c in chains], dtype=np.float64)
    p_start = np.array([c["raw_start"] for c in chains], dtype=np.float64)
    t_end = np.array([c["t_end"] for c in chains], dtype=np.float64)
    t_start = np.array([c["t_start"] for c in chains], dtype=np.float64)
    cols = np.array([c["col"] for c in chains], dtype=np.float64)

    start_tree = cKDTree(p_start)
    nbr_lists = start_tree.query_ball_point(p_end, r=max_crossing_dist)

    cross_triples: list[tuple[int, int, float]] = []
    for i, js in enumerate(nbr_lists):
        for j in js:
            if i == j:
                continue
            v = p_start[j] - p_end[i]
            d = float(np.hypot(v[0], v[1]))
            if d <= 0.0 or d > max_crossing_dist:
                continue
            u = v / max(d, 1e-6)
            cos_dir = float(-np.dot(t_end[i], t_start[j]))
            cos_i = float(np.dot(t_end[i], u))
            cos_j = float(np.dot(-t_start[j], u))
            if cos_dir < 0.15 or cos_i < 0.10 or cos_j < 0.10:
                continue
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
            if cost < 28.0:
                cross_triples.append((i, int(j), cost))

    next_of, prev_of = _solve_sparse_bipartite_matching(m_ch, m_ch, cross_triples, max_cost=28.0)

    visited = set()
    super_chains = []

    def _emit_super(seq: list[int]):
        pts_all = [chains[idx]["pts"] for idx in seq]
        merged_pts = np.concatenate(pts_all, axis=0)
        arc = sum(chains[idx]["arc"] for idx in seq)
        col_mean = np.mean([chains[idx]["col"] for idx in seq], axis=0)
        super_chains.append({
            "parts": [merged_pts],
            "start": chains[seq[0]]["raw_start"],
            "end": chains[seq[-1]]["raw_end"],
            "t_start": chains[seq[0]]["t_start"],
            "t_end": chains[seq[-1]]["t_end"],
            "col": col_mean,
            "arc": arc,
        })

    for pass_unrooted in (True, False):
        for i in range(m_ch):
            if i not in visited and ((i not in prev_of) if pass_unrooted else True):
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
    # Stage 2: Dashed / Gap Linking (`None` gap) + Jumping Lines (sparse Hungarian)
    # ------------------------------------------------------------------
    ns = len(super_chains)
    jump_pairs: set[tuple[int, int]] = set()
    if ns > 1 and gap_max > 0:
        starts = np.array([s["start"] for s in super_chains], dtype=np.float64)
        ends = np.array([s["end"] for s in super_chains], dtype=np.float64)
        t_ends = np.array([s["t_end"] for s in super_chains], dtype=np.float64)
        t_starts = np.array([s["t_start"] for s in super_chains], dtype=np.float64)
        scols = np.array([s["col"] for s in super_chains], dtype=np.float64)

        by_top = np.argsort(starts[:, 1])
        tys = starts[by_top, 1]

        gap_triples: list[tuple[int, int, float]] = []
        cand_jump_flag: dict[tuple[int, int], bool] = {}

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

                gap = max(dy, 0.0)
                slope_i = np.clip(t_ends[i, 0] / max(t_ends[i, 1], 0.35), -0.6, 0.6) if t_ends[i, 1] > 0.2 else 0.0
                pred_x = bx + slope_i * min(gap, 120.0)
                proj_dx = min(adx, abs(tx - pred_x))
                if proj_dx <= 14.0 + 0.055 * gap:
                    c_val = proj_dx + 0.045 * gap + 0.22 * cd
                    if c_val < 65.0:
                        gap_triples.append((i, j, c_val))
                        cand_jump_flag[(i, j)] = False
                    continue

                if enable_jump_links and (0.0 <= dy <= jump_dy_max) and (jump_dx_range[0] <= adx <= jump_dx_range[1]):
                    dir_i_x = t_ends[i, 0]
                    dir_j_x = -t_starts[j, 0]
                    same_horiz_trend = (dir_i_x * dx < -0.15) and (dir_j_x * dx < -0.15)
                    if same_horiz_trend and (image is None or cd <= 45.0):
                        c_jump = 18.0 + 0.25 * dy + 0.02 * adx + 0.30 * cd
                        if c_jump < 65.0:
                            gap_triples.append((i, j, c_jump))
                            cand_jump_flag[(i, j)] = True

        g_next, g_prev = _solve_sparse_bipartite_matching(ns, ns, gap_triples, max_cost=65.0)
        for u_s, v_s in g_next.items():
            if cand_jump_flag.get((u_s, v_s), False):
                jump_pairs.add((u_s, v_s))

        vis2 = set()
        merged_tracks = []
        for pass_unrooted in (True, False):
            for idx0 in range(ns):
                if idx0 not in vis2 and ((idx0 not in g_prev) if pass_unrooted else True):
                    seq = []
                    cur = idx0
                    while cur is not None and cur not in vis2:
                        vis2.add(cur)
                        seq.append(cur)
                        cur = g_next.get(cur)
                    merged_tracks.append(seq)
    else:
        merged_tracks = [[i] for i in range(ns)]

    # ------------------------------------------------------------------
    # Stage 3: Format as submission polylines (integer coords, `None` gaps)
    # ------------------------------------------------------------------
    scored_tracks = []
    for seq in merged_tracks:
        total_arc = sum(super_chains[k]["arc"] for k in seq)
        if total_arc < min_track_len:
            continue
        poly = []
        for idx_in_seq, k in enumerate(seq):
            parts = super_chains[k]["parts"]
            if idx_in_seq > 0:
                prev_k = seq[idx_in_seq - 1]
                if (prev_k, k) not in jump_pairs:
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
        poly = cap_part_length(poly)
        n_pts = sum(1 for pt in poly if pt is not None)
        if n_pts < 2 or total_pts + n_pts > MAX_POINTS:
            if total_pts + n_pts > MAX_POINTS:
                break
            continue
        out.append(poly)
        total_pts += n_pts
    return out
