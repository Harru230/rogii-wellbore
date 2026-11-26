# Self-contained Kaggle CPU Day 1-2 Audit Script (`[b12-oracle]` + Path B `zone` predictability)
# Memory-hardened (< 3.5 GB peak RAM on 30 GB Kaggle CPU), fast 60-well benchmark + `cap_part_length` guard:
#   - Computes `skeletonize` ONCE per mask (`m_png`, `m_w1`, `m_w5`) inside tight nonzero bbox,
#     sharing `(ys, xs)` across baseline and tracker_v2 variants.
#   - Guards every emitted curve against `MAX_CURVE_LENGTH = 2,000,000` (`well fb39fad0` bug!).
#   - Checks jump midpoint ink in BOTH `train_masks_b12/*.png` AND raw `.tif` scan (`min(R,G,B) < 180`).
#   - Uses `multiprocessing.Pool(2, maxtasksperchild=4)` on 60 sampled wells (~25-35 min runtime).
import gc, json, multiprocessing as mp, os, sys, time
import cv2
cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

Image.MAX_IMAGE_PIXELS = None


def find(name, root="/kaggle/input"):
    for dp, dns, fns in os.walk(root):
        if name in dns or name in fns:
            return os.path.join(dp, name)
    raise FileNotFoundError(name)


sys.path.insert(0, os.path.dirname(find("metric.py")))
import metric  # unmodified official competition metric

MIN_LINK, MIN_TRACK, MAX_CURVES, MAX_POINTS = 20, 100, 300, 4_800_000
GAP_MAX, COL_MAX, INF = 1500, 110, 1e6


def bootstrap_mean(per_well, n_boot=10_000, seed=2026):
    vals = np.array([v for k, v in sorted(per_well.items()) if v is not None], dtype=np.float64)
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
        "n": len(keys), "ref": float(ref.mean()), "cand": float(cand.mean()),
        "delta": float(diffs.mean()), "se": float(bd.std(ddof=1)),
        "lo": float(lo), "hi": float(hi), "p": float((bd > 0.0).mean()),
    }


def skeleton_coords(mask):
    """Exact skeleton pixel coordinates `(ys, xs)` sorted row-major, computed inside tight nonzero bbox."""
    row_any = mask.any(axis=1)
    if not row_any.any():
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    r_idx = np.flatnonzero(row_any)
    y0 = max(0, int(r_idx[0]) - 2)
    y1 = min(mask.shape[0], int(r_idx[-1]) + 3)
    col_any = mask[y0:y1].any(axis=0)
    c_idx = np.flatnonzero(col_any)
    x0 = max(0, int(c_idx[0]) - 2)
    x1 = min(mask.shape[1], int(c_idx[-1]) + 3)
    sk = skeletonize(mask[y0:y1, x0:x1] > 0)
    ys, xs = np.nonzero(sk)
    return (ys + y0).astype(np.int32), (xs + x0).astype(np.int32)


def _solve_sparse_bipartite_matching(n_rows, n_cols, triples, max_cost):
    if not triples:
        return {}, {}
    rows = np.array([t[0] for t in triples], dtype=np.int32)
    cols = np.array([t[1] for t in triples], dtype=np.int32)
    costs = np.array([t[2] for t in triples], dtype=np.float64)
    u, v = rows, n_rows + cols
    bi_adj = coo_matrix(
        (np.ones(2 * len(u), np.int8), (np.concatenate([u, v]), np.concatenate([v, u]))),
        shape=(n_rows + n_cols, n_rows + n_cols),
    )
    _, comp_id = connected_components(bi_adj, directed=False)
    edge_comp = comp_id[rows]
    order = np.argsort(edge_comp, kind="stable")
    edge_groups = np.split(order, np.flatnonzero(np.diff(edge_comp[order])) + 1)
    next_of, prev_of = {}, {}
    for eg in edge_groups:
        uniq_r, r_loc = np.unique(rows[eg], return_inverse=True)
        uniq_c, c_loc = np.unique(cols[eg], return_inverse=True)
        nr, nc = len(uniq_r), len(uniq_c)
        sub = np.full((nr, nc), INF, dtype=np.float64)
        for rl, cl, w in zip(r_loc.tolist(), c_loc.tolist(), costs[eg].tolist()):
            if w < sub[rl, cl]:
                sub[rl, cl] = w
        slack = np.full((nr, nr), INF, dtype=np.float64)
        np.fill_diagonal(slack, max_cost)
        ri, ci = linear_sum_assignment(np.hstack([sub, slack]))
        for r_i, c_i in zip(ri.tolist(), ci.tolist()):
            if c_i < nc and sub[r_i, c_i] < max_cost:
                ug, vg = int(uniq_r[r_i]), int(uniq_c[c_i])
                next_of[ug] = vg
                prev_of[vg] = ug
    return next_of, prev_of


def baseline_from_skel(ys, xs, H, W, image=None):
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
    out = []
    for _, v in items[:MAX_CURVES]:
        cur, first_part = [], True
        for c in v:
            for p in parts[c]:
                if not first_part:
                    cur.append(None)
                first_part = False
                cur += np.rint(p).astype(int).tolist()
        out.append(cur)
    return out


def _order_chain_pixels(adj, nodes, xs, ys):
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


def _fit_outward_tangent(pts, at_end, window=24, inset=6):
    n = len(pts)
    ins = min(inset, max(0, (n - 3) // 3))
    sub = pts[max(0, n - ins - window):n - ins] if at_end else pts[ins:min(n, ins + window)][::-1]
    if len(sub) < 2:
        sub = pts[-2:] if at_end else pts[:2][::-1]
    if len(sub) < 2:
        return np.array([0.0, 1.0 if at_end else -1.0])
    vec = sub[-1] - sub[0]
    norm = float(np.hypot(vec[0], vec[1]))
    return np.array([0.0, 1.0 if at_end else -1.0]) if norm < 1e-6 else vec / norm


def _arc_len(pts):
    return 0.0 if len(pts) < 2 else float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())


def tracker_v2_from_skel(
    ys, xs, H, W, image=None, min_chain_px=4, min_track_len=55.0, junc_radius=3, max_neck_px=65,
    max_crossing_dist=85.0, gap_max=1500.0, col_max=95.0, enable_jump_links=True,
    jump_dx_range=(180.0, 650.0), jump_dy_max=55.0, dp_tol=0.8,
):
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
        u, v = np.flatnonzero(ok)[hit], pos[hit]
        if len(u):
            edges.append((u, v))
    if not edges:
        return []
    a = np.concatenate([e[0] for e in edges])
    b = np.concatenate([e[1] for e in edges])
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    full_adj = coo_matrix((np.ones(2 * len(a), np.int8), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n)).tocsr()
    junc_zone = (deg >= 3).copy()
    for _ in range(junc_radius):
        if not junc_zone.any():
            break
        junc_zone = junc_zone | (full_adj.dot(junc_zone.astype(np.int32)) > 0)
    keep_edge = (~junc_zone[a]) & (~junc_zone[b])
    ak, bk = a[keep_edge], b[keep_edge]
    chain_adj = coo_matrix((np.ones(2 * len(ak), np.int8), (np.concatenate([ak, bk]), np.concatenate([bk, ak]))), shape=(n, n)).tocsr()
    _, chain_id = connected_components(chain_adj, directed=False)
    order = np.argsort(chain_id, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(chain_id[order])) + 1)
    touches_junc = full_adj.dot(junc_zone.astype(np.int32)) > 0

    chains = []
    for g in groups:
        if (len(g) == 1 and junc_zone[g[0]]) or len(g) < min_chain_px:
            continue
        ordered = _order_chain_pixels(chain_adj, g, xs, ys)
        if len(ordered) < min_chain_px:
            continue
        if bool(touches_junc[ordered[0]] and touches_junc[ordered[-1]]) and len(ordered) <= max_neck_px:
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
        simp = approximate_polygon(raw_pts, dp_tol)
        if len(simp) < 2:
            simp = raw_pts[[0, -1]]
        chains.append({
            "pts": simp, "raw_start": raw_pts[0], "raw_end": raw_pts[-1],
            "t_start": _fit_outward_tangent(raw_pts, False), "t_end": _fit_outward_tangent(raw_pts, True),
            "col": col, "arc": _arc_len(simp),
        })
    if not chains:
        return []

    m_ch = len(chains)
    p_end = np.array([c["raw_end"] for c in chains], dtype=np.float64)
    p_start = np.array([c["raw_start"] for c in chains], dtype=np.float64)
    t_end = np.array([c["t_end"] for c in chains], dtype=np.float64)
    t_start = np.array([c["t_start"] for c in chains], dtype=np.float64)
    cols = np.array([c["col"] for c in chains], dtype=np.float64)

    nbr_lists = cKDTree(p_start).query_ball_point(p_end, r=max_crossing_dist)
    cross_triples = []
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
            perp_err = 0.5 * (abs(v[0] * (-t_end[i, 1]) + v[1] * t_end[i, 0]) + abs(v[0] * (-t_start[j, 1]) + v[1] * t_start[j, 0]))
            if perp_err > 6.5 + 0.18 * d:
                continue
            col_diff = float(np.linalg.norm(cols[i] - cols[j]))
            if image is not None and col_diff > col_max:
                continue
            cost = 0.35 * d + 1.8 * perp_err + (1.0 - cos_dir) * 14.0 + (2.0 - cos_i - cos_j) * 8.0 + 0.18 * col_diff
            if cost < 28.0:
                cross_triples.append((i, int(j), cost))

    next_of, prev_of = _solve_sparse_bipartite_matching(m_ch, m_ch, cross_triples, max_cost=28.0)
    visited, super_chains = set(), []
    def _emit_super(seq):
        super_chains.append({
            "parts": [np.concatenate([chains[idx]["pts"] for idx in seq], axis=0)],
            "start": chains[seq[0]]["raw_start"], "end": chains[seq[-1]]["raw_end"],
            "t_start": chains[seq[0]]["t_start"], "t_end": chains[seq[-1]]["t_end"],
            "col": np.mean([chains[idx]["col"] for idx in seq], axis=0),
            "arc": sum(chains[idx]["arc"] for idx in seq),
        })
    for pass_unrooted in (True, False):
        for i in range(m_ch):
            if i not in visited and ((i not in prev_of) if pass_unrooted else True):
                seq, cur = [], i
                while cur is not None and cur not in visited:
                    visited.add(cur); seq.append(cur); cur = next_of.get(cur)
                _emit_super(seq)

    ns = len(super_chains)
    jump_pairs = set()
    if ns > 1 and gap_max > 0:
        starts = np.array([s["start"] for s in super_chains], dtype=np.float64)
        ends = np.array([s["end"] for s in super_chains], dtype=np.float64)
        t_ends = np.array([s["t_end"] for s in super_chains], dtype=np.float64)
        t_starts = np.array([s["t_start"] for s in super_chains], dtype=np.float64)
        scols = np.array([s["col"] for s in super_chains], dtype=np.float64)
        by_top = np.argsort(starts[:, 1])
        tys = starts[by_top, 1]
        gap_triples, cand_jump = [], {}
        for i in range(ns):
            bx, by = ends[i]
            js = by_top[np.searchsorted(tys, by - 12.0, "left"):np.searchsorted(tys, by + gap_max, "right")]
            for j in js:
                j = int(j)
                if j == i:
                    continue
                tx, ty = starts[j]
                dy, dx = ty - by, tx - bx
                adx = abs(dx)
                cd = float(np.linalg.norm(scols[i] - scols[j]))
                if image is not None and cd > col_max:
                    continue
                gap = max(dy, 0.0)
                slope_i = np.clip(t_ends[i, 0] / max(t_ends[i, 1], 0.35), -0.6, 0.6) if t_ends[i, 1] > 0.2 else 0.0
                proj_dx = min(adx, abs(tx - (bx + slope_i * min(gap, 120.0))))
                if proj_dx <= 14.0 + 0.055 * gap:
                    c_val = proj_dx + 0.045 * gap + 0.22 * cd
                    if c_val < 65.0:
                        gap_triples.append((i, j, c_val)); cand_jump[(i, j)] = False
                    continue
                if enable_jump_links and (0.0 <= dy <= jump_dy_max) and (jump_dx_range[0] <= adx <= jump_dx_range[1]):
                    if (t_ends[i, 0] * dx < -0.15) and (-t_starts[j, 0] * dx < -0.15) and (image is None or cd <= 45.0):
                        c_jump = 18.0 + 0.25 * dy + 0.02 * adx + 0.30 * cd
                        if c_jump < 65.0:
                            gap_triples.append((i, j, c_jump)); cand_jump[(i, j)] = True
        g_next, g_prev = _solve_sparse_bipartite_matching(ns, ns, gap_triples, max_cost=65.0)
        for u_s, v_s in g_next.items():
            if cand_jump.get((u_s, v_s), False):
                jump_pairs.add((u_s, v_s))
        vis2, merged_tracks = set(), []
        for pass_unrooted in (True, False):
            for idx0 in range(ns):
                if idx0 not in vis2 and ((idx0 not in g_prev) if pass_unrooted else True):
                    seq, cur = [], idx0
                    while cur is not None and cur not in vis2:
                        vis2.add(cur); seq.append(cur); cur = g_next.get(cur)
                    merged_tracks.append(seq)
    else:
        merged_tracks = [[i] for i in range(ns)]

    scored_tracks = []
    for seq in merged_tracks:
        total_arc = sum(super_chains[k]["arc"] for k in seq)
        if total_arc < min_track_len:
            continue
        poly = []
        for idx_in_seq, k in enumerate(seq):
            if idx_in_seq > 0 and (seq[idx_in_seq - 1], k) not in jump_pairs:
                poly.append(None)
            for p_idx, p_arr in enumerate(super_chains[k]["parts"]):
                if p_idx > 0:
                    poly.append(None)
                poly.extend(np.rint(p_arr).astype(int).tolist())
        if len([pt for pt in poly if pt is not None]) >= 2:
            scored_tracks.append((total_arc, poly))
    scored_tracks.sort(key=lambda t: -t[0])
    out, total_pts = [], 0
    for _, poly in scored_tracks[:MAX_CURVES]:
        n_pts = sum(1 for pt in poly if pt is not None)
        if total_pts + n_pts > MAX_POINTS:
            break
        out.append(poly); total_pts += n_pts
    return out


def cap_part_length(poly, max_len=1_500_000.0):
    """Insert `None` breaks inside any continuous part exceeding `max_len` px (keeps < MAX_CURVE_LENGTH=2M)."""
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


def split_parts(c):
    parts, buf = [], []
    for pt in c:
        if pt is None:
            if len(buf) >= 2:
                parts.append(np.asarray(buf, dtype=float))
            buf = []
        else:
            buf.append(pt)
    if len(buf) >= 2:
        parts.append(np.asarray(buf, dtype=float))
    return parts


def break_null_sorted(curves):
    scored = [(_arc_len(p), np.rint(p).astype(int).tolist()) for c in curves for p in split_parts(c)]
    scored.sort(key=lambda t: -t[0])
    return [poly for _, poly in scored[:MAX_CURVES]]


def jumps_as_null(curves, jdx=150.0, jdy=30.0):
    out, j_no_null, j_null, jump_segs = [], 0, 0, []
    for c in curves:
        parts = split_parts(c)
        for k in range(len(parts) - 1):
            if abs(parts[k + 1][0, 0] - parts[k][-1, 0]) >= jdx and abs(parts[k + 1][0, 1] - parts[k][-1, 1]) <= jdy:
                j_null += 1
        new_parts = []
        for p in parts:
            s = 0
            for i in range(len(p) - 1):
                if abs(p[i + 1, 0] - p[i, 0]) >= jdx and abs(p[i + 1, 1] - p[i, 1]) <= jdy:
                    j_no_null += 1
                    jump_segs.append((p[i], p[i + 1]))
                    if i + 1 - s >= 2:
                        new_parts.append(p[s:i + 1])
                    s = i + 1
            if len(p) - s >= 2:
                new_parts.append(p[s:])
        poly = []
        for idx, np_p in enumerate(new_parts):
            if idx > 0:
                poly.append(None)
            poly.extend(np.rint(np_p).astype(int).tolist())
        if len([pt for pt in poly if pt is not None]) >= 2:
            out.append(poly)
    return out[:MAX_CURVES], j_no_null, j_null, jump_segs


def jumps_split_sorted(curves, jdx=150.0, jdy=30.0):
    scored = []
    for c in curves:
        cur_sub, cur_len = [], 0.0
        for p in split_parts(c):
            s = 0
            for i in range(len(p) - 1):
                if abs(p[i + 1, 0] - p[i, 0]) >= jdx and abs(p[i + 1, 1] - p[i, 1]) <= jdy:
                    ch = p[s:i + 1]
                    if len(ch) >= 2:
                        if cur_sub:
                            cur_sub.append(None)
                        cur_sub.extend(np.rint(ch).astype(int).tolist())
                        cur_len += _arc_len(ch)
                    if len([pt for pt in cur_sub if pt is not None]) >= 2:
                        scored.append((cur_len, cur_sub))
                    cur_sub, cur_len = [], 0.0
                    s = i + 1
            rem = p[s:]
            if len(rem) >= 2:
                if cur_sub:
                    cur_sub.append(None)
                cur_sub.extend(np.rint(rem).astype(int).tolist())
                cur_len += _arc_len(rem)
        if len([pt for pt in cur_sub if pt is not None]) >= 2:
            scored.append((cur_len, cur_sub))
    scored.sort(key=lambda t: -t[0])
    return [poly for _, poly in scored[:MAX_CURVES]]


def rasterize_into(buf, curves, lw):
    buf.fill(0)
    for c in curves:
        for p in split_parts(c):
            cv2.polylines(buf, [np.rint(p).astype(np.int32).reshape(-1, 1, 2)], False, 1, thickness=lw, lineType=cv2.LINE_8)


def process_one_well(args):
    wid, curves_str, zone_str, b12_masks, b12_imgs = args
    gt = json.loads(curves_str)
    zone = np.asarray(json.loads(zone_str), dtype=float)
    m_png = np.asarray(Image.open(f"{b12_masks}/{wid}.png"), dtype=np.uint8)
    img_rgb = np.asarray(Image.open(f"{b12_imgs}/{wid}.tif").convert("RGB"), dtype=np.uint8)
    H, W = m_png.shape

    j_null_poly, j_no_null, j_null, jump_segs = jumps_as_null(gt)
    mid_hits = 0
    tif_dark_hits = 0
    for p0, p1 in jump_segs:
        mx = int(np.clip(round(0.5 * (p0[0] + p1[0])), 0, W - 1))
        my = int(np.clip(round(0.5 * (p0[1] + p1[1])), 0, H - 1))
        ys_sl, xs_sl = slice(max(0, my - 2), min(H, my + 3)), slice(max(0, mx - 2), min(W, mx + 3))
        if (m_png[ys_sl, xs_sl] > 0).any():
            mid_hits += 1
        if int(img_rgb[ys_sl, xs_sl].min()) < 180:
            tif_dark_hits += 1

    # 1. Official PNG mask: compute skeleton ONCE, then free read-only Pillow view
    ys_p, xs_p = skeleton_coords(m_png > 0)
    del m_png
    p8 = safe_curves_json(baseline_from_skel(ys_p, xs_p, H, W, image=img_rgb))
    p9 = safe_curves_json(tracker_v2_from_skel(ys_p, xs_p, H, W, image=None))
    p10 = safe_curves_json(tracker_v2_from_skel(ys_p, xs_p, H, W, image=img_rgb))
    p11 = safe_curves_json(tracker_v2_from_skel(ys_p, xs_p, H, W, image=img_rgb, enable_jump_links=False))
    del ys_p, xs_p

    # Writable `(H, W)` buffer reused across `w=1` and `w=5`
    m_buf = np.zeros((H, W), dtype=np.uint8)
    rasterize_into(m_buf, gt, 1)
    ys_1, xs_1 = skeleton_coords(m_buf > 0)
    p4 = safe_curves_json(baseline_from_skel(ys_1, xs_1, H, W, image=None))
    p5 = safe_curves_json(tracker_v2_from_skel(ys_1, xs_1, H, W, image=img_rgb))
    del ys_1, xs_1

    rasterize_into(m_buf, gt, 5)
    ys_5, xs_5 = skeleton_coords(m_buf > 0)
    del m_buf
    p6 = safe_curves_json(baseline_from_skel(ys_5, xs_5, H, W, image=None))
    p7 = safe_curves_json(tracker_v2_from_skel(ys_5, xs_5, H, W, image=img_rgb))
    del ys_5, xs_5

    # Memory-light 4x-subsampled `int16` zone ink audit (< 5 MB even on 120k-px wells)
    zx0, zy0 = zone[:, 0].min(), zone[:, 1].min()
    zx1, zy1 = zone[:, 2].max(), zone[:, 3].max()
    x_cov = float(np.sum(np.maximum(0.0, zone[:, 2] - zone[:, 0]))) / max(1.0, float(W))
    y_cov = float(zy1 - zy0) / max(1.0, float(H))

    ya, yb = max(0, int(zy0)), min(H, int(zy1))
    sub_rgb = img_rgb[ya:yb:4, ::2].astype(np.int16)
    del img_rgb
    gray = (sub_rgb[:, :, 0] + sub_rgb[:, :, 1] + sub_rgb[:, :, 2]) // 3
    del sub_rgb
    h_grad = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    ink = (gray < 215) & (h_grad > 12)
    in_x = np.zeros(ink.shape[1], dtype=bool)
    for x0, _, x1, _ in zone:
        in_x[max(0, int(x0) // 2):min(ink.shape[1], (int(x1) + 1) // 2)] = True
    ink_in = float(ink[:, in_x].mean()) if in_x.any() else 0.0
    ink_out = float(ink[:, ~in_x].mean()) if (~in_x).any() else 0.0
    del gray, h_grad, ink
    gc.collect()

    return {
        "wid": wid, "H": H, "W": W, "n_zones": len(zone),
        "x_cov": x_cov, "y_cov": y_cov, "ink_in": ink_in, "ink_out": ink_out,
        "j_no_null": j_no_null, "j_null": j_null,
        "jump_mid_ink_hits": mid_hits, "jump_mid_tif_dark_hits": tif_dark_hits, "jump_total": len(jump_segs),
        "preds": {
            "0_gt_identity": safe_curves_json(gt),
            "1_break_null_gaps_sorted": safe_curves_json(break_null_sorted(gt)),
            "2a_jumps_replaced_by_null": safe_curves_json(j_null_poly),
            "2b_jumps_split_sorted": safe_curves_json(jumps_split_sorted(gt)),
            "4_comb_baseline_w1": p4,
            "5_comb_tracker_v2_rgb_w1": p5,
            "6_comb_baseline_w5": p6,
            "7_comb_tracker_v2_rgb_w5": p7,
            "8_official_png_baseline_rgb": p8,
            "9_official_png_tracker_v2_gray": p9,
            "10_official_png_tracker_v2_rgb": p10,
            "11_official_png_tracker_v2_rgb_nojump": p11,
        },
    }


if __name__ == "__main__":
    t0 = time.time()
    b12_csv = find("train_curves_b12.csv")
    b12_masks = find("train_masks_b12")
    b12_imgs = find("train_images_b12")
    LIMIT = 60
    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    sol = sol_full.sample(min(LIMIT, len(sol_full)), random_state=0).reset_index(drop=True)
    sol["Usage"] = "Public"

    tasks = [(str(r.id), r.curves, r.zone, b12_masks, b12_imgs) for r in sol.itertuples(index=False)]
    rows = []
    with mp.Pool(processes=2, maxtasksperchild=4) as pool:
        for idx, res in enumerate(pool.imap(process_one_well, tasks), 1):
            rows.append(res)
            if idx == 1 or idx % 10 == 0 or idx == len(tasks):
                print(f"[{idx}/{len(tasks)}] wells processed ({time.time()-t0:.1f}s), last={res['wid']} ({res['H']}x{res['W']})", flush=True)

    lines = []
    def emit(s=""):
        print(s, flush=True)
        lines.append(s)

    emit(f"\n=== REAL [b12-oracle] DAY 1-2 AUDIT (n={len(sol)} wells of {len(sol_full)}, file=train_curves_b12.csv, {time.time()-t0:.1f}s) ===")
    tot_j = sum(r["jump_total"] for r in rows)
    hit_j = sum(r["jump_mid_ink_hits"] for r in rows)
    hit_tif = sum(r["jump_mid_tif_dark_hits"] for r in rows)
    emit(f"Wrap-around steps (|dx|>=150, |dy|<=30): joined_no_null={sum(r['j_no_null'] for r in rows)} | across_null={sum(r['j_null'] for r in rows)}")
    emit(f"Official PNG mask has ink at jump midpoint: {hit_j}/{tot_j} ({100*hit_j/max(1,tot_j):.1f}%)")
    emit(f"Raw .tif scan has dark ink at jump midpoint: {hit_tif}/{tot_j} ({100*hit_tif/max(1,tot_j):.1f}%)")

    stage_keys = list(rows[0]["preds"].keys())
    pw_map = {}
    emit("\nstage                                  | tag          | source_file          | key      | curve_pq | boot_se | 95%_CI")
    emit("-" * 118)
    for sk in stage_keys:
        sub = pd.DataFrame({"id": [r["wid"] for r in rows], "curves": [r["preds"][sk] for r in rows]})
        pw = metric.score_per_well(sol, sub, "id", n_jobs=1)
        pw_map[sk] = pw
        bm = bootstrap_mean(pw)
        emit(f"{sk:38s} | [b12-oracle] | train_curves_b12.csv | curve_pq | {bm['mean']:8.4f} | {bm['se']:7.4f} | [{bm['lo']:.4f}, {bm['hi']:.4f}]")

    emit("\n=== 10,000x PAIRED WELL-LEVEL BOOTSTRAP COMPARISONS ([b12-oracle]) ===")
    for label, ref_k, cand_k in [
        ("PNG: tracker_v2_rgb vs baseline_rgb", "8_official_png_baseline_rgb", "10_official_png_tracker_v2_rgb"),
        ("PNG: tracker_v2_rgb vs tracker_v2_gray", "9_official_png_tracker_v2_gray", "10_official_png_tracker_v2_rgb"),
        ("PNG: jump_links ON vs OFF", "11_official_png_tracker_v2_rgb_nojump", "10_official_png_tracker_v2_rgb"),
        ("w=1: tracker_v2_rgb vs baseline", "4_comb_baseline_w1", "5_comb_tracker_v2_rgb_w1"),
        ("w=5: tracker_v2_rgb vs baseline", "6_comb_baseline_w5", "7_comb_tracker_v2_rgb_w5"),
    ]:
        pb = paired_bootstrap(pw_map[ref_k], pw_map[cand_k])
        emit(
            f"  {label:40s}: {pb['ref']:.4f} -> {pb['cand']:.4f} | delta={pb['delta']:+.4f} "
            f"(SE={pb['se']:.4f}, CI=[{pb['lo']:+.4f}, {pb['hi']:+.4f}], P={pb['p']:.4f})"
        )

    zdf = pd.DataFrame([{k: v for k, v in r.items() if k != "preds"} for r in rows])
    emit("\n=== PATH B `zone` PREDICTABILITY AUDIT ON `b12` (n=60 wells) ===")
    emit(f"Well canvas H: median={int(zdf['H'].median())}, max={int(zdf['H'].max())} | W: median={int(zdf['W'].median())}, max={int(zdf['W'].max())}")
    emit(f"n_zones per well value counts: {zdf['n_zones'].value_counts().to_dict()}")
    emit(f"zone width coverage  (sum_dx / W): median={zdf['x_cov'].median():.3f}, min={zdf['x_cov'].min():.3f}, max={zdf['x_cov'].max():.3f}, <0.70={(zdf['x_cov']<0.70).sum()}/{len(zdf)}")
    emit(f"zone height coverage (dy / H):     median={zdf['y_cov'].median():.3f}, min={zdf['y_cov'].min():.3f}, max={zdf['y_cov'].max():.3f}, <0.85={(zdf['y_cov']<0.85).sum()}/{len(zdf)}")
    ratio = zdf["ink_out"] / np.maximum(zdf["ink_in"], 1e-6)
    emit(f"Curve-like ink OUTSIDE zone vs INSIDE zone (same y-band): median_ratio={ratio.median():.3f}, wells_with_ratio>0.40={(ratio>0.40).sum()}/{len(zdf)}")

    with open("/kaggle/working/b12_audit_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
