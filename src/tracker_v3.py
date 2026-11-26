"""Topological local junction-cluster curve extractor & resolver (`curves_from_mask_v3`).

Replaces `tracker_v2`'s destructive global neck deletion (`<= 65 px`) and downward-only
tangent gating with exact local graph topology around crossing clusters:
1. Removes redundant diagonal triangle chords on 4-connected L-corners so staircase strokes
   have clean `deg == 2`.
2. Prunes short dead-end skeleton spurs (`<= spur_max_px`) terminating at `deg >= 3` nodes.
3. Decomposes the graph into junction clusters `J` (`deg >= 3`) and degree-2 chains WITHOUT
   deleting inter-crossing segments (`contract_neck_px <= 10-16 px` merges adjacent crossing
   clusters of shallow `>---<` X-necks rather than dropping chains).
4. Solves exact small-k all-angle local pairing inside each junction cluster `C` using tight
   outward-from-cluster endpoint tangents (`dot(t_a, t_b) -> -1`), lateral alignment, and RGB color.
5. Links vertical/dashed gaps across `[-15, 1500]` rows with baseline-proven greedy Union-Find,
   and guards against `MAX_CURVE_LENGTH = 2,000,000` via `cap_part_length`.
"""
from __future__ import annotations

import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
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


def _build_skeleton_graph(ys: np.ndarray, xs: np.ndarray, H: int, W: int):
    """Build 8-connected pixel edges `(u, v)` with `u < v` and strip redundant L-corner diagonal chords."""
    n = len(ys)
    key = ys.astype(np.int64) * W + xs
    u_parts, v_parts, redundant_parts = [], [], []

    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H)
        if not ok.any():
            continue
        idx_ok = np.flatnonzero(ok)
        nk = key[idx_ok] + dy * W + dx
        pos = np.searchsorted(key, nk)
        pos[pos >= n] = n - 1
        hit = key[pos] == nk
        if not hit.any():
            continue
        u = idx_ok[hit]
        v = pos[hit]

        if dy == 1 and dx != 0:
            # Diagonal `(x, y) -> (x + dx, y + 1)`: check if `(x + dx, y)` or `(x, y + 1)` also exists
            k_h = key[u] + dx
            p_h = np.searchsorted(key, k_h)
            p_h[p_h >= n] = n - 1
            has_h = key[p_h] == k_h

            k_v = key[u] + W
            p_v = np.searchsorted(key, k_v)
            p_v[p_v >= n] = n - 1
            has_v = key[p_v] == k_v
            keep = ~(has_h | has_v)
            u, v = u[keep], v[keep]
        if len(u):
            u_parts.append(u)
            v_parts.append(v)

    if not u_parts:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    return np.concatenate(u_parts).astype(np.int32), np.concatenate(v_parts).astype(np.int32)


def _prune_spurs(u: np.ndarray, v: np.ndarray, n: int, spur_max_px: int = 8, passes: int = 2):
    """Remove dead-end skeleton twigs of length <= `spur_max_px` terminating at `deg >= 3` nodes."""
    if len(u) == 0 or spur_max_px <= 0:
        return u, v

    for _ in range(passes):
        deg = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
        leaves = np.flatnonzero(deg == 1)
        if len(leaves) == 0:
            break
        adj = coo_matrix(
            (np.ones(2 * len(u), dtype=np.int8), (np.concatenate([u, v]), np.concatenate([v, u]))),
            shape=(n, n),
        ).tocsr()
        indptr, indices = adj.indptr, adj.indices

        pruned = np.zeros(n, dtype=bool)
        for leaf in leaves.tolist():
            if pruned[leaf]:
                continue
            path = [leaf]
            prev = -1
            cur = leaf
            hit_junction = False
            for _step in range(spur_max_px + 2):
                nbrs = indices[indptr[cur]:indptr[cur + 1]]
                nxt = -1
                for nb in nbrs:
                    nb_i = int(nb)
                    if nb_i != prev and not pruned[nb_i]:
                        nxt = nb_i
                        break
                if nxt < 0:
                    break
                if deg[nxt] >= 3:
                    hit_junction = True
                    break
                if len(path) >= spur_max_px:
                    break
                path.append(nxt)
                prev, cur = cur, nxt
            if hit_junction and len(path) <= spur_max_px:
                for pnode in path:
                    pruned[pnode] = True

        if not pruned.any():
            break
        keep = (~pruned[u]) & (~pruned[v])
        u, v = u[keep], v[keep]
        if len(u) == 0:
            break
    return u, v


def _order_deg2_component(adj_indptr, adj_indices, nodes: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> tuple[np.ndarray, bool]:
    """Order pixels of a connected path or cycle in the non-junction subgraph.

    Returns `(ordered_nodes, is_cycle)`. Paths are initially oriented from endpoint 0 to endpoint 1.
    """
    m = len(nodes)
    if m == 1:
        return nodes, False
    if m == 2:
        return nodes, False

    degs = adj_indptr[nodes + 1] - adj_indptr[nodes]
    endpoints = np.flatnonzero(degs == 1)
    is_cycle = len(endpoints) == 0
    start = int(nodes[endpoints[0]]) if not is_cycle else int(nodes[0])

    # Trace sequence deterministically
    order = np.empty(m, dtype=np.int32)
    order[0] = start
    prev = -1
    cur = start
    used = {start}
    actual_len = 1
    for k in range(1, m):
        nbrs = adj_indices[adj_indptr[cur]:adj_indptr[cur + 1]]
        nxt = -1
        for nb in nbrs:
            nb_i = int(nb)
            if nb_i != prev and nb_i not in used:
                nxt = nb_i
                break
        if nxt < 0:
            break
        order[k] = nxt
        used.add(nxt)
        prev, cur = cur, nxt
        actual_len += 1
    return order[:actual_len], is_cycle


def _outward_tangent_and_color(
    chain_pts: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    ordered_idx: np.ndarray,
    at_end: bool,
    tan_win: int,
    image: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit tangent pointing OUTWARD from cluster boundary + clean local RGB median."""
    L = len(chain_pts)
    skip = min(2, max(0, (L - 3) // 3))
    if not at_end:
        i0 = skip
        i1 = min(L - 1, skip + tan_win)
        vec = chain_pts[i1] - chain_pts[i0]
        col_slice = ordered_idx[skip:min(L, skip + 24)]
    else:
        i0 = L - 1 - skip
        i1 = max(0, i0 - tan_win)
        vec = chain_pts[i1] - chain_pts[i0]
        col_slice = ordered_idx[max(0, L - skip - 24):max(1, L - skip)]

    if len(col_slice) == 0:
        col_slice = ordered_idx

    norm = float(np.hypot(vec[0], vec[1]))
    if norm < 1e-6:
        # Fallback using overall end-to-end direction
        vec = (chain_pts[-1] - chain_pts[0]) if not at_end else (chain_pts[0] - chain_pts[-1])
        norm = float(np.hypot(vec[0], vec[1]))
    t = vec / norm if norm >= 1e-6 else np.array([0.0, 1.0 if not at_end else -1.0])

    if image is not None:
        col = np.median(image[ys[col_slice], xs[col_slice]].astype(np.float64), axis=0)
    else:
        col = np.zeros(3, dtype=np.float64)
    return t, col


def _exact_small_k_matching(
    k: int,
    cand_pairs: list[tuple[int, int, float]],
    base_bonus: float = 1.4,
) -> list[tuple[int, int]]:
    """Find exact max-gain subset of disjoint pairs `sum(base_bonus - cost)` among `k` half-edges."""
    if not cand_pairs:
        return []
    if k > 10:
        # Greedy exact-cost sort for rare giant degree>10 blobs
        used = set()
        out = []
        for u, v, c in sorted(cand_pairs, key=lambda t: t[2]):
            if u not in used and v not in used:
                used.add(u); used.add(v)
                out.append((u, v))
        return out

    gains: dict[tuple[int, int], float] = {}
    adj: list[list[tuple[int, float]]] = [[] for _ in range(k)]
    for u, v, c in cand_pairs:
        g = base_bonus - c
        if g <= 0.0:
            continue
        pair = (u, v) if u < v else (v, u)
        if g > gains.get(pair, -1.0):
            gains[pair] = g
    for (u, v), g in gains.items():
        adj[u].append((v, g))
        adj[v].append((u, g))

    best_score = -1e18
    best_pairs: list[tuple[int, int]] = []

    def dfs(used_mask: int, idx: int, cur_score: float, cur_pairs: list[tuple[int, int]]):
        nonlocal best_score, best_pairs
        while idx < k and (used_mask & (1 << idx)):
            idx += 1
        if idx == k:
            if cur_score > best_score:
                best_score = cur_score
                best_pairs = list(cur_pairs)
            return
        # Option 1: match `idx` with an available higher-index neighbor `nb`
        for nb, g in adj[idx]:
            if nb > idx and not (used_mask & (1 << nb)):
                cur_pairs.append((idx, nb))
                dfs(used_mask | (1 << idx) | (1 << nb), idx + 1, cur_score + g, cur_pairs)
                cur_pairs.pop()
        # Option 2: leave `idx` unmatched (handles T/Y-junctions cleanly)
        dfs(used_mask | (1 << idx), idx + 1, cur_score, cur_pairs)

    dfs(0, 0, 0.0, [])
    return best_pairs


def _link_vertical_gaps_and_format(
    super_curves: list[dict],
    min_track_len: float,
    gap_max: float,
    col_max: float,
    dp_tol: float,
) -> list:
    """Link vertical/dashed breaks across super-curves identically to baseline, filter & cap length."""
    n_sc = len(super_curves)
    if n_sc == 0:
        return []

    # Canonicalize top-to-bottom per super-curve for downward gap linking
    for sc in super_curves:
        pts = sc["pts"]
        if pts[0, 1] > pts[-1, 1] or (pts[0, 1] == pts[-1, 1] and pts[0, 0] > pts[-1, 0]):
            sc["pts"] = pts[::-1]

    parent = list(range(n_sc))
    def find_root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    next_sc = {}
    prev_sc = {}
    if n_sc > 1 and gap_max > 0:
        ty = np.array([sc["pts"][0, 1] for sc in super_curves], dtype=np.float64)
        tx = np.array([sc["pts"][0, 0] for sc in super_curves], dtype=np.float64)
        by = np.array([sc["pts"][-1, 1] for sc in super_curves], dtype=np.float64)
        bx = np.array([sc["pts"][-1, 0] for sc in super_curves], dtype=np.float64)
        cols = np.array([sc["col"] for sc in super_curves], dtype=np.float64)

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
            ok = (dx <= 14.0 + 0.06 * gap) & (cd <= col_max)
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
    visited = set()
    for pass_unrooted in (True, False):
        for i in range(n_sc):
            if i not in visited and ((i not in prev_sc) if pass_unrooted else True):
                seq = []
                cur = i
                while cur is not None and cur not in visited:
                    visited.add(cur)
                    seq.append(cur)
                    cur = next_sc.get(cur)
                tracks.append(seq)

    scored_tracks = []
    for seq in tracks:
        total_arc = sum(super_curves[k]["arc"] for k in seq)
        if total_arc < min_track_len:
            continue
        poly = []
        for idx_s, k in enumerate(seq):
            if idx_s > 0:
                poly.append(None)
            simp = approximate_polygon(super_curves[k]["pts"], dp_tol)
            if len(simp) < 2:
                simp = super_curves[k]["pts"][[0, -1]]
            poly.extend(np.rint(simp).astype(int).tolist())
        poly = cap_part_length(poly)
        if sum(1 for pt in poly if pt is not None) >= 2:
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


def tracker_v3_from_skel(
    ys: np.ndarray,
    xs: np.ndarray,
    H: int,
    W: int,
    image: np.ndarray | None = None,
    spur_max_px: int = 8,
    contract_neck_px: int = 6,
    y_bridge_max_px: float = 65.0,
    tan_win: int = 10,
    col_weight: float = 1.2,
    max_pair_cost: float = 1.25,
    min_track_len: float = 80.0,
    gap_max: float = 1500.0,
    col_max: float = 110.0,
    dp_tol: float = 1.0,
    resolve_crossings: bool = True,
) -> list:
    """Topological all-angle local junction resolver operating directly on skeleton coords `(ys, xs)`."""
    n = len(ys)
    if n < 15:
        return []

    u, v = _build_skeleton_graph(ys, xs, H, W)
    if len(u) == 0:
        return []
    u, v = _prune_spurs(u, v, n, spur_max_px=spur_max_px, passes=2)
    if len(u) == 0:
        return []

    deg = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)

    # Sanity ablation mode: chord removal + spur prune WITHOUT junction splitting
    if not resolve_crossings:
        comp_adj = coo_matrix(
            (np.ones(2 * len(u), dtype=np.int8), (np.concatenate([u, v]), np.concatenate([v, u]))),
            shape=(n, n),
        )
        ncomp, comp = connected_components(comp_adj, directed=False)
        nj = (deg[u] < 3) & (deg[v] < 3)
        chain_adj = coo_matrix(
            (np.ones(2 * int(nj.sum()), dtype=np.int8), (np.concatenate([u[nj], v[nj]]), np.concatenate([v[nj], u[nj]]))),
            shape=(n, n),
        ).tocsr()
        order = np.argsort(comp, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(comp[order])) + 1)
        super_curves = []
        for g in groups:
            if len(g) < 20:
                continue
            sub_mask = (deg[g] < 3)
            g_nj = g[sub_mask] if sub_mask.any() else g
            # Emit each contiguous chain inside the component in a single super_curve separated by None via parts
            _, ch_id = connected_components(chain_adj, directed=False)
            sub_ch = ch_id[g_nj]
            o2 = np.argsort(sub_ch, kind="stable")
            c_groups = np.split(o2, np.flatnonzero(np.diff(sub_ch[o2])) + 1)
            pts_list = []
            arc = 0.0
            for cg in c_groups:
                nodes = g_nj[cg]
                if len(nodes) < 3:
                    continue
                ord_n, _ = _order_deg2_component(chain_adj.indptr, chain_adj.indices, nodes, ys, xs)
                if len(ord_n) >= 2:
                    p_arr = np.column_stack([xs[ord_n], ys[ord_n]]).astype(np.float64)
                    pts_list.append(p_arr)
                    arc += _arc_length(p_arr)
            if not pts_list or arc < min_track_len:
                continue
            col = np.median(image[ys[g], xs[g]].astype(np.float64), axis=0) if image is not None else np.zeros(3)
            for p_arr in pts_list:
                super_curves.append({"pts": p_arr, "arc": _arc_length(p_arr), "col": col})
        return _link_vertical_gaps_and_format(super_curves, min_track_len, gap_max, col_max, dp_tol)

    # Full Junction-Cluster Topological Resolution
    is_j = deg >= 3
    if not is_j.any():
        # Fast path: no junctions anywhere in image
        c_adj = coo_matrix(
            (np.ones(2 * len(u), dtype=np.int8), (np.concatenate([u, v]), np.concatenate([v, u]))),
            shape=(n, n),
        ).tocsr()
        _, comp = connected_components(c_adj, directed=False)
        order = np.argsort(comp, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(comp[order])) + 1)
        super_curves = []
        for g in groups:
            if len(g) < 3:
                continue
            ord_n, _ = _order_deg2_component(c_adj.indptr, c_adj.indices, g, ys, xs)
            if len(ord_n) < 2:
                continue
            pts = np.column_stack([xs[ord_n], ys[ord_n]]).astype(np.float64)
            col = np.median(image[ys[ord_n], xs[ord_n]].astype(np.float64), axis=0) if image is not None else np.zeros(3)
            super_curves.append({"pts": pts, "arc": _arc_length(pts), "col": col})
        return _link_vertical_gaps_and_format(super_curves, min_track_len, gap_max, col_max, dp_tol)

    # 1. Cluster adjacent `J` nodes connected via `J-J` edges
    j_mask_edge = is_j[u] & is_j[v]
    uj, vj = u[j_mask_edge], v[j_mask_edge]
    j_adj = coo_matrix(
        (np.ones(2 * len(uj), dtype=np.int8), (np.concatenate([uj, vj]), np.concatenate([vj, uj]))),
        shape=(n, n),
    )
    _, raw_jc = connected_components(j_adj, directed=False)
    # Assign compact cluster IDs only to `is_j` nodes (`-1` otherwise)
    j_nodes = np.flatnonzero(is_j)
    uniq_jc, j_compact = np.unique(raw_jc[j_nodes], return_inverse=True)
    node_cluster = np.full(n, -1, dtype=np.int32)
    node_cluster[j_nodes] = j_compact.astype(np.int32)
    n_clusters = len(uniq_jc)

    # Map every `non-J` node to touching J clusters via bridge edges (`J` <-> `non-J`)
    bridge_u = np.concatenate([u[is_j[u] & (~is_j[v])], v[is_j[v] & (~is_j[u])]])
    bridge_nonj = np.concatenate([v[is_j[u] & (~is_j[v])], u[is_j[v] & (~is_j[u])]])
    touch_clusters: dict[int, set[int]] = {}
    for jn, njn in zip(bridge_u.tolist(), bridge_nonj.tolist()):
        touch_clusters.setdefault(njn, set()).add(int(node_cluster[jn]))

    # 2. Decompose `non-J` subgraph into degree<=2 chains
    nj_edge = (~is_j[u]) & (~is_j[v])
    unj, vnj = u[nj_edge], v[nj_edge]
    nj_adj = coo_matrix(
        (np.ones(2 * len(unj), dtype=np.int8), (np.concatenate([unj, vnj]), np.concatenate([vnj, unj]))),
        shape=(n, n),
    ).tocsr()
    _, nj_comp = connected_components(nj_adj, directed=False)
    nj_nodes = np.flatnonzero(~is_j)
    nj_order = np.argsort(nj_comp[nj_nodes], kind="stable")
    nj_groups = np.split(nj_order, np.flatnonzero(np.diff(nj_comp[nj_nodes][nj_order])) + 1) if len(nj_nodes) else []

    # Union-Find over junction clusters for tiny micro-holes (`<= contract_neck_px`, e.g. `<O>` eyes)
    c_parent = list(range(n_clusters))
    def find_c(c: int) -> int:
        while c_parent[c] != c:
            c_parent[c] = c_parent[c_parent[c]]
            c = c_parent[c]
        return c

    # Pre-scan multi-edges `(cA, cB)` with >=2 tiny parallel arcs <= contract_neck_px (skeleton crossing `<O>` holes)
    prelim = []
    pair_short_counts: dict[tuple[int, int], int] = {}
    for grp in nj_groups:
        nodes = nj_nodes[grp]
        if deg[nodes[0]] == 0 and len(nodes) == 1:
            continue
        ord_n, is_cycle = _order_deg2_component(nj_adj.indptr, nj_adj.indices, nodes, ys, xs)
        c_set_0 = touch_clusters.get(int(ord_n[0]), set())
        c_set_1 = touch_clusters.get(int(ord_n[-1]), set())

        # Absorb 1-pixel bridges or internal self-loop bubbles inside the SAME cluster (`c0 == c1`, len <= 20)
        if len(c_set_0) > 0 and len(c_set_1) > 0 and (c_set_0 & c_set_1) and len(ord_n) <= 20:
            all_c = list(c_set_0 | c_set_1)
            r0 = find_c(all_c[0])
            for cx in all_c[1:]:
                rx = find_c(cx)
                if rx != r0:
                    c_parent[rx] = r0
            continue
        if len(ord_n) <= 2 and len(c_set_0) > 0 and len(c_set_1) > 0:
            all_c = list(c_set_0 | c_set_1)
            r0 = find_c(all_c[0])
            for cx in all_c[1:]:
                rx = find_c(cx)
                if rx != r0:
                    c_parent[rx] = r0
            continue

        if len(ord_n) < 2:
            continue
        c0 = next(iter(c_set_0)) if c_set_0 else -1
        c1 = next(iter(c_set_1)) if c_set_1 else -1
        if c0 >= 0 and c1 >= 0 and c0 != c1 and len(ord_n) <= contract_neck_px:
            key_p = (min(c0, c1), max(c0, c1))
            pair_short_counts[key_p] = pair_short_counts.get(key_p, 0) + 1
        prelim.append((ord_n, is_cycle, c0, c1))

    raw_chains = []
    for ord_n, is_cycle, c0, c1 in prelim:
        # Collapse true crossing holes `<O>`: two tiny parallel rims (<= contract_neck_px) bridging the same two clusters
        if c0 >= 0 and c1 >= 0 and c0 != c1 and len(ord_n) <= contract_neck_px:
            key_p = (min(c0, c1), max(c0, c1))
            if pair_short_counts.get(key_p, 0) >= 2:
                r0, r1 = find_c(c0), find_c(c1)
                if r0 != r1:
                    c_parent[r1] = r0
                continue
        raw_chains.append((ord_n, is_cycle, c0, c1))

    # Build cluster adjacency list of incident half-edges `(chain_idx, end_idx)` AFTER hole contraction
    cluster_inc: dict[int, list[tuple[int, int]]] = {}
    chains = []
    for ord_n, is_cycle, c0_raw, c1_raw in raw_chains:
        c_idx = len(chains)
        c0 = find_c(c0_raw) if c0_raw >= 0 else -1
        c1 = find_c(c1_raw) if c1_raw >= 0 else -1
        # Check again if hole contraction caused this chain to collapse into a self-loop inside one merged cluster
        if c0 >= 0 and c0 == c1 and len(ord_n) <= 20:
            continue
        pts = np.column_stack([xs[ord_n], ys[ord_n]]).astype(np.float64)
        t0, col0 = _outward_tangent_and_color(pts, xs, ys, ord_n, False, tan_win, image)
        t1, col1 = _outward_tangent_and_color(pts, xs, ys, ord_n, True, tan_win, image)
        col_all = np.median(image[ys[ord_n], xs[ord_n]].astype(np.float64), axis=0) if image is not None else np.zeros(3)
        c_idx = len(chains)
        chains.append({
            "pts": pts,
            "arc": _arc_length(pts),
            "col": col_all,
            "ends": [(t0, col0, pts[0]), (t1, col1, pts[-1])],
            "c": (c0, c1),
            "is_cycle": is_cycle,
        })
        if c0 >= 0:
            cluster_inc.setdefault(c0, []).append((c_idx, 0))
        if c1 >= 0:
            cluster_inc.setdefault(c1, []).append((c_idx, 1))

    # 3A. Handle isolated `(k=3) -- B -- (k=3)` shallow kissing necks as shared double-capacity bridges!
    # In shallow crossings, two curves kiss onto a single stem `B` (`len <= y_bridge_max_px`).
    # We match the 2 outer arms on side A to the 2 outer arms on side B and let BOTH curves traverse `B`.
    partner: dict[tuple[int, int], tuple[int, int]] = {}
    bridge_hop: dict[tuple[int, int], tuple[int, int, int, int, int]] = {}
    bridged_clusters: set[int] = set()
    bridged_chains: set[int] = set()

    for b_idx, ch_b in enumerate(chains):
        cA, cB = ch_b["c"]
        if cA < 0 or cB < 0 or cA == cB:
            continue
        if cA in bridged_clusters or cB in bridged_clusters:
            continue
        if ch_b["arc"] > y_bridge_max_px:
            continue
        incA = cluster_inc.get(cA, [])
        incB = cluster_inc.get(cB, [])
        if len(incA) != 3 or len(incB) != 3:
            continue
        armsA = [it for it in incA if it[0] != b_idx]
        armsB = [it for it in incB if it[0] != b_idx]
        if len(armsA) != 2 or len(armsB) != 2:
            continue
        # Ensure arms are distinct chains (not self-touching across B)
        if len({armsA[0][0], armsA[1][0], armsB[0][0], armsB[1][0]}) < 4:
            continue

        def _pair_cost(h1: tuple[int, int], h2: tuple[int, int]) -> float:
            t1_, c1_, p1_ = chains[h1[0]]["ends"][h1[1]]
            t2_, c2_, p2_ = chains[h2[0]]["ends"][h2[1]]
            ang = 1.0 + float(np.dot(t1_, t2_))
            col_c = col_weight * float(np.linalg.norm(c1_ - c2_)) / 255.0 if image is not None else 0.0
            # Small tiebreaker for lateral continuity wrt cross-cluster axis
            dv = p2_ - p1_
            perp = 0.015 * 0.5 * (abs(float(dv[0] * (-t1_[1]) + dv[1] * t1_[0])) + abs(float(dv[0] * (-t2_[1]) + dv[1] * t2_[0])))
            return ang + col_c + perp

        # Exactly 2 cross-bridge 1-to-1 assignments exist between `(A0, A1)` and `(B0, B1)`
        c_straight = _pair_cost(armsA[0], armsB[0]) + _pair_cost(armsA[1], armsB[1])
        c_crossed = _pair_cost(armsA[0], armsB[1]) + _pair_cost(armsA[1], armsB[0])
        chosen = ((armsA[0], armsB[0]), (armsA[1], armsB[1])) if c_straight <= c_crossed else ((armsA[0], armsB[1]), (armsA[1], armsB[0]))

        b_end_in_A = 0 if ch_b["c"][0] == cA else 1
        b_end_in_B = 1 - b_end_in_A
        for ha, hb in chosen:
            bridge_hop[ha] = (b_idx, b_end_in_A, b_end_in_B, hb[0], hb[1])
            bridge_hop[hb] = (b_idx, b_end_in_B, b_end_in_A, ha[0], ha[1])
        bridged_clusters.add(cA)
        bridged_clusters.add(cB)
        bridged_chains.add(b_idx)

    # 3B. Solve exact small-k all-angle local pairing inside remaining junction clusters
    for cid, inc in cluster_inc.items():
        if cid in bridged_clusters:
            continue
        k = len(inc)
        if k < 2:
            continue
        if k == 2:
            (e0, d0), (e1, d1) = inc[0], inc[1]
            if e0 != e1:
                partner[(e0, d0)] = (e1, d1)
                partner[(e1, d1)] = (e0, d0)
            continue

        cand_pairs = []
        for a in range(k):
            ea, da = inc[a]
            ta, ca, pa = chains[ea]["ends"][da]
            for b in range(a + 1, k):
                eb, db = inc[b]
                if ea == eb:
                    continue
                tb, cb, pb = chains[eb]["ends"][db]
                ang_cost = 1.0 + float(np.dot(ta, tb))
                if ang_cost > max_pair_cost:
                    continue
                d_vec = pb - pa
                perp_a = abs(float(d_vec[0] * (-ta[1]) + d_vec[1] * ta[0]))
                perp_b = abs(float(d_vec[0] * (-tb[1]) + d_vec[1] * tb[0]))
                lat_cost = 0.025 * 0.5 * (perp_a + perp_b)
                col_cost = col_weight * float(np.linalg.norm(ca - cb)) / 255.0 if image is not None else 0.0
                cand_pairs.append((a, b, ang_cost + lat_cost + col_cost))

        matched = _exact_small_k_matching(k, cand_pairs, base_bonus=max_pair_cost + 0.35)
        for a, b in matched:
            ea, da = inc[a]
            eb, db = inc[b]
            partner[(ea, da)] = (eb, db)
            partner[(eb, db)] = (ea, da)

    # 4. Walk paired half-edges (and shared bridges) into continuous stitched polylines across crossings
    used = [False] * len(chains)
    for b_idx in bridged_chains:
        used[b_idx] = True  # traversed solely via `bridge_hop` so BOTH curves pass cleanly through `b_idx`
    super_curves = []

    def _trace_from(start_e: int, entry_end: int):
        pts_seq = []
        col_seq = []
        arc_sum = 0.0
        cur_e, cur_in = start_e, entry_end
        while not used[cur_e]:
            used[cur_e] = True
            ch = chains[cur_e]
            pts_seq.append(ch["pts"] if cur_in == 0 else ch["pts"][::-1])
            col_seq.append(ch["col"])
            arc_sum += ch["arc"]
            exit_end = 1 - cur_in
            hop = bridge_hop.get((cur_e, exit_end))
            if hop is not None:
                b_idx, b_in, b_out, next_e, next_in = hop
                b_ch = chains[b_idx]
                pts_seq.append(b_ch["pts"] if b_in == 0 else b_ch["pts"][::-1])
                arc_sum += b_ch["arc"]
                cur_e, cur_in = next_e, next_in
                continue
            nxt = partner.get((cur_e, exit_end))
            if nxt is None:
                break
            cur_e, cur_in = nxt
        if pts_seq:
            super_curves.append({
                "pts": np.concatenate(pts_seq, axis=0) if len(pts_seq) > 1 else pts_seq[0],
                "arc": arc_sum,
                "col": np.mean(col_seq, axis=0),
            })

    for e_i in range(len(chains)):
        if used[e_i]:
            continue
        if (e_i, 0) not in partner and (e_i, 0) not in bridge_hop:
            _trace_from(e_i, 0)
        elif (e_i, 1) not in partner and (e_i, 1) not in bridge_hop:
            _trace_from(e_i, 1)
    for e_i in range(len(chains)):
        if not used[e_i]:
            _trace_from(e_i, 0)

    return _link_vertical_gaps_and_format(super_curves, min_track_len, gap_max, col_max, dp_tol)


def curves_from_mask_v3(
    mask: np.ndarray,
    image: np.ndarray | None = None,
    **kwargs,
) -> list:
    """Convenience wrapper extracting tight-bbox skeleton then calling `tracker_v3_from_skel`."""
    fg = mask > 0
    row_any = fg.any(axis=1)
    if not row_any.any():
        return []
    r_idx = np.flatnonzero(row_any)
    y0 = max(0, int(r_idx[0]) - 2)
    y1 = min(fg.shape[0], int(r_idx[-1]) + 3)
    c_idx = np.flatnonzero(fg[y0:y1].any(axis=0))
    x0 = max(0, int(c_idx[0]) - 2)
    x1 = min(fg.shape[1], int(c_idx[-1]) + 3)
    sk = skeletonize(fg[y0:y1, x0:x1])
    ys, xs = np.nonzero(sk)
    return tracker_v3_from_skel(
        (ys + y0).astype(np.int32),
        (xs + x0).astype(np.int32),
        fg.shape[0],
        fg.shape[1],
        image=image,
        **kwargs,
    )
