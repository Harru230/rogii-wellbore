# Self-contained Kaggle CPU Day 1-2 Audit Script (`[b12-oracle]` + Path B `zone` predictability)
# Runs on Kaggle CPU (0 GPU quota, 4 cores via ProcessPoolExecutor) in ~2-3 minutes on all 60 wells of `b12`.
# Covers all 3 diagnostics requested in the Solar/Claude audit:
#   1. Clean separation of Row 1 (`null` gaps sorted before MAX_CURVES) vs Row 2a/2b (jumping lines as `null` vs split),
#      plus checks whether `train_masks_b12/*.png` draws horizontal ink across wrap-around jumps.
#   2. Real `[b12-oracle]` test of `curves_from_mask_v2` (`tracker_v2`) vs `baseline_curves_from_mask`
#      on official `train_masks_b12/*.png` and rasterized `w=1, w=5`, with 10,000x paired well-level bootstrap.
#   3. Path B `zone` predictability audit: inspects `zone` vs `(H, W)` across `b01..b12` and checks whether
#      unannotated curve tracks exist outside `zone` (testing if `zone` is visually predictable on `test`).
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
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
GAP_MAX, COL_MAX = 1500, 110


# ---------------------------------------------------------------------
# Bootstrap utilities (Solar Know-How Section 4)
# ---------------------------------------------------------------------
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
        "n": len(keys),
        "ref": float(ref.mean()),
        "cand": float(cand.mean()),
        "delta": float(diffs.mean()),
        "se": float(bd.std(ddof=1)),
        "lo": float(lo),
        "hi": float(hi),
        "p": float((bd > 0.0).mean()),
    }


# ---------------------------------------------------------------------
# Verbatim official baseline post-processor
# ---------------------------------------------------------------------
def baseline_curves_from_mask(mask, image):
    H, W = mask.shape
    ys, xs = np.nonzero(skeletonize(mask > 0))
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
        colour = np.stack([np.bincount(comp, weights=image[ys, xs, k].astype(float), minlength=ncomp) / np.maximum(size, 1) for k in range(3)], 1)[comps]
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


# ---------------------------------------------------------------------
# Tracker v2 (`curves_from_mask_v2` from `src/tracker.py`)
# ---------------------------------------------------------------------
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
    if at_end:
        hi = n - ins
        sub = pts[max(0, hi - window):hi]
    else:
        lo = ins
        sub = pts[lo:min(n, lo + window)][::-1]
    if len(sub) < 2:
        sub = pts[-2:] if at_end else pts[:2][::-1]
    if len(sub) < 2:
        return np.array([0.0, 1.0 if at_end else -1.0])
    vec = sub[-1] - sub[0]
    norm = float(np.hypot(vec[0], vec[1]))
    return np.array([0.0, 1.0 if at_end else -1.0]) if norm < 1e-6 else vec / norm


def _arc_len(pts):
    return 0.0 if len(pts) < 2 else float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())


def curves_from_mask_v2(
    mask,
    image=None,
    min_chain_px=4,
    min_track_len=55.0,
    junc_radius=3,
    max_neck_px=65,
    max_crossing_dist=85.0,
    gap_max=1500.0,
    col_max=95.0,
    enable_jump_links=True,
    jump_dx_range=(180.0, 650.0),
    jump_dy_max=55.0,
    dp_tol=0.8,
):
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
        u, v = np.flatnonzero(ok)[hit], pos[hit]
        if len(u):
            edges.append((u, v))
    if not edges:
        return []
    a = np.concatenate([e[0] for e in edges])
    b = np.concatenate([e[1] for e in edges])
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    is_junc = deg >= 3
    full_adj = coo_matrix((np.ones(2 * len(a), np.int8), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n)).tocsr()
    junc_zone = is_junc.copy()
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
        t_start = _fit_outward_tangent(raw_pts, at_end=False)
        t_end = _fit_outward_tangent(raw_pts, at_end=True)
        simp = approximate_polygon(raw_pts, dp_tol)
        if len(simp) < 2:
            simp = raw_pts[[0, -1]]
        chains.append({
            "pts": simp, "raw_start": raw_pts[0], "raw_end": raw_pts[-1],
            "t_start": t_start, "t_end": t_end, "col": col, "arc": _arc_len(simp),
        })
    if not chains:
        return []

    m_ch = len(chains)
    p_end = np.array([c["raw_end"] for c in chains])
    p_start = np.array([c["raw_start"] for c in chains])
    t_end = np.array([c["t_end"] for c in chains])
    t_start = np.array([c["t_start"] for c in chains])
    cols = np.array([c["col"] for c in chains])

    INF = 1e6
    cost_mat = np.full((m_ch, m_ch), INF, dtype=np.float64)
    diff = p_start[None, :, :] - p_end[:, None, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    cand_i, cand_j = np.nonzero((dist > 0.0) & (dist <= max_crossing_dist))
    for i, j in zip(cand_i.tolist(), cand_j.tolist()):
        if i == j:
            continue
        v, d = diff[i, j], dist[i, j]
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
        cost_mat[i, j] = 0.35 * d + 1.8 * perp_err + angle_pen + 0.18 * col_diff

    next_of, prev_of = {}, {}
    if np.any(cost_mat < INF):
        active_r = np.flatnonzero((cost_mat < INF).any(axis=1))
        active_c = np.flatnonzero((cost_mat < INF).any(axis=0))
        sub_cost = cost_mat[np.ix_(active_r, active_c)]
        MAX_CROSS_COST = 28.0
        slack = np.full((len(active_r), len(active_r)), INF, dtype=np.float64)
        np.fill_diagonal(slack, MAX_CROSS_COST)
        aug = np.hstack([sub_cost, slack])
        ri, ci = linear_sum_assignment(aug)
        for r_idx, c_idx in zip(ri, ci):
            if c_idx < len(active_c) and aug[r_idx, c_idx] < MAX_CROSS_COST:
                u_ch, v_ch = int(active_r[r_idx]), int(active_c[c_idx])
                next_of[u_ch] = v_ch
                prev_of[v_ch] = u_ch

    visited, super_chains = set(), []
    def _emit_super(seq):
        merged_pts = np.concatenate([chains[idx]["pts"] for idx in seq], axis=0)
        super_chains.append({
            "parts": [merged_pts],
            "start": chains[seq[0]]["raw_start"],
            "end": chains[seq[-1]]["raw_end"],
            "t_start": chains[seq[0]]["t_start"],
            "t_end": chains[seq[-1]]["t_end"],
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
                pred_x = bx + slope_i * min(gap, 120.0)
                proj_dx = min(adx, abs(tx - pred_x))
                if proj_dx <= 14.0 + 0.055 * gap:
                    c_val = proj_dx + 0.045 * gap + 0.22 * cd
                    if c_val < gap_cost[i, j]:
                        gap_cost[i, j] = c_val
                        is_jump_link[i, j] = False
                    continue
                if enable_jump_links and (0.0 <= dy <= jump_dy_max) and (jump_dx_range[0] <= adx <= jump_dx_range[1]):
                    if (t_ends[i, 0] * dx < -0.15) and (-t_starts[j, 0] * dx < -0.15) and (image is None or cd <= 45.0):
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
                    g_next[u_s] = v_s; g_prev[v_s] = u_s
            vis2, merged_tracks = set(), []
            for pass_unrooted in (True, False):
                for idx0 in range(ns):
                    if idx0 not in vis2 and ((idx0 not in g_prev) if pass_unrooted else True):
                        seq, cur = [], idx0
                        while cur is not None and cur not in vis2:
                            vis2.add(cur); seq.append(cur); cur = g_next.get(cur)
                        merged_tracks.append((seq, is_jump_link))
        else:
            merged_tracks = [([i], None) for i in range(ns)]
    else:
        merged_tracks = [([i], None) for i in range(ns)]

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
                if not (jump_mat is not None and jump_mat[prev_k, k]):
                    poly.append(None)
            for p_idx, p_arr in enumerate(parts):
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


# ---------------------------------------------------------------------
# Helpers for clean Row 1 vs Row 2 audit + Mask jump-ink check + Zone check
# ---------------------------------------------------------------------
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


def rasterize(curves, H, W, lw):
    m = np.zeros((H, W), dtype=np.uint8)
    for c in curves:
        for p in split_parts(c):
            cv2.polylines(m, [np.rint(p).astype(np.int32).reshape(-1, 1, 2)], False, 1, thickness=lw, lineType=cv2.LINE_8)
    return m > 0


def process_one_well(args):
    wid, curves_str, zone_str, b12_masks, b12_imgs = args
    gt = json.loads(curves_str)
    zone = np.asarray(json.loads(zone_str), dtype=float)
    m_png = np.asarray(Image.open(f"{b12_masks}/{wid}.png")) > 0
    img_rgb = np.asarray(Image.open(f"{b12_imgs}/{wid}.tif").convert("RGB"))
    H, W = m_png.shape
    white = np.full((H, W, 3), 255, dtype=np.uint8)

    j_null_poly, j_no_null, j_null, jump_segs = jumps_as_null(gt)
    # Check whether official PNG mask actually draws pixels along the midpoint of horizontal jump segments!
    mid_hits = 0
    for p0, p1 in jump_segs:
        mx = int(np.clip(round(0.5 * (p0[0] + p1[0])), 0, W - 1))
        my = int(np.clip(round(0.5 * (p0[1] + p1[1])), 0, H - 1))
        if m_png[max(0, my - 2):min(H, my + 3), max(0, mx - 2):min(W, mx + 3)].any():
            mid_hits += 1

    m_w1 = rasterize(gt, H, W, 1)
    m_w5 = rasterize(gt, H, W, 5)

    # Zone predictability diagnostics on raw image:
    # Measure fraction of image width covered by `zone`, fraction of height covered,
    # and high-frequency dark/colored curve-like activity INSIDE `zone` vs OUTSIDE `zone` in the same [y0, y1] depth band!
    zx0, zy0 = zone[:, 0].min(), zone[:, 1].min()
    zx1, zy1 = zone[:, 2].max(), zone[:, 3].max()
    x_cov = float(np.sum(np.maximum(0.0, zone[:, 2] - zone[:, 0]))) / max(1.0, float(W))
    y_cov = float(zy1 - zy0) / max(1.0, float(H))

    ya, yb = max(0, int(zy0)), min(H, int(zy1))
    band = img_rgb[ya:yb]
    # Non-white & non-vertical-grid ink indicator: pixels darker than 220 whose horizontal neighbor differs
    gray = band.mean(axis=2)
    h_grad = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    ink = (gray < 215) & (h_grad > 12)
    in_x = np.zeros(W, dtype=bool)
    for x0, _, x1, _ in zone:
        in_x[max(0, int(x0)):min(W, int(x1))] = True
    ink_in = float(ink[:, in_x].mean()) if in_x.any() else 0.0
    ink_out = float(ink[:, ~in_x].mean()) if (~in_x).any() else 0.0

    res = {
        "wid": wid,
        "H": H, "W": W,
        "n_zones": len(zone),
        "x_cov": x_cov, "y_cov": y_cov,
        "zx0_rel": float(zx0 / W), "zx1_rel": float(zx1 / W),
        "zy0_rel": float(zy0 / H), "zy1_rel": float(zy1 / H),
        "ink_in": ink_in, "ink_out": ink_out,
        "j_no_null": j_no_null, "j_null": j_null,
        "jump_mid_ink_hits": mid_hits, "jump_total": len(jump_segs),
        "preds": {
            "0_gt_identity": curves_str,
            "1_break_null_gaps_sorted": json.dumps(break_null_sorted(gt), separators=(",", ":")),
            "2a_jumps_replaced_by_null": json.dumps(j_null_poly, separators=(",", ":")),
            "2b_jumps_split_sorted": json.dumps(jumps_split_sorted(gt), separators=(",", ":")),
            "4_comb_baseline_w1": json.dumps(baseline_curves_from_mask(m_w1, white), separators=(",", ":")),
            "5_comb_tracker_v2_rgb_w1": json.dumps(curves_from_mask_v2(m_w1, image=img_rgb), separators=(",", ":")),
            "6_comb_baseline_w5": json.dumps(baseline_curves_from_mask(m_w5, white), separators=(",", ":")),
            "7_comb_tracker_v2_rgb_w5": json.dumps(curves_from_mask_v2(m_w5, image=img_rgb), separators=(",", ":")),
            "8_official_png_baseline_rgb": json.dumps(baseline_curves_from_mask(m_png, img_rgb), separators=(",", ":")),
            "9_official_png_tracker_v2_gray": json.dumps(curves_from_mask_v2(m_png, image=None), separators=(",", ":")),
            "10_official_png_tracker_v2_rgb": json.dumps(curves_from_mask_v2(m_png, image=img_rgb), separators=(",", ":")),
            "11_official_png_tracker_v2_rgb_nojump": json.dumps(curves_from_mask_v2(m_png, image=img_rgb, enable_jump_links=False), separators=(",", ":")),
        },
    }
    return res


if __name__ == "__main__":
    t0 = time.time()
    b12_csv = find("train_curves_b12.csv")
    b12_masks = find("train_masks_b12")
    b12_imgs = find("train_images_b12")
    sol = pd.read_csv(b12_csv, dtype={"id": str}).reset_index(drop=True)
    sol["Usage"] = "Public"

    tasks = [(str(r.id), r.curves, r.zone, b12_masks, b12_imgs) for r in sol.itertuples(index=False)]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as ex:
        rows = list(ex.map(process_one_well, tasks))

    print(f"=== REAL [b12-oracle] DAY 1-2 AUDIT (n={len(sol)} wells, file=train_curves_b12.csv, {time.time()-t0:.1f}s) ===")
    tot_j = sum(r["jump_total"] for r in rows)
    hit_j = sum(r["jump_mid_ink_hits"] for r in rows)
    print(f"Wrap-around steps (|dx|>=150, |dy|<=30): joined_no_null={sum(r['j_no_null'] for r in rows)} | across_null={sum(r['j_null'] for r in rows)}")
    print(f"Official PNG mask has ink at jump midpoint: {hit_j}/{tot_j} ({100*hit_j/max(1,tot_j):.1f}%)")

    stage_keys = list(rows[0]["preds"].keys())
    pw_map = {}
    print("\nstage                                  | tag          | source_file          | key      | curve_pq | boot_se | 95%_CI")
    print("-" * 118)
    for sk in stage_keys:
        sub = pd.DataFrame({"id": [r["wid"] for r in rows], "curves": [r["preds"][sk] for r in rows]})
        sc = float(metric.score(sol, sub, "id"))
        pw = metric.score_per_well(sol, sub, "id")
        pw_map[sk] = pw
        bm = bootstrap_mean(pw)
        print(f"{sk:38s} | [b12-oracle] | train_curves_b12.csv | curve_pq | {sc:8.4f} | {bm['se']:7.4f} | [{bm['lo']:.4f}, {bm['hi']:.4f}]")

    print("\n=== 10,000x PAIRED WELL-LEVEL BOOTSTRAP COMPARISONS ([b12-oracle]) ===")
    for label, ref_k, cand_k in [
        ("PNG: tracker_v2_rgb vs baseline_rgb", "8_official_png_baseline_rgb", "10_official_png_tracker_v2_rgb"),
        ("PNG: tracker_v2_rgb vs tracker_v2_gray", "9_official_png_tracker_v2_gray", "10_official_png_tracker_v2_rgb"),
        ("PNG: jump_links ON vs OFF", "11_official_png_tracker_v2_rgb_nojump", "10_official_png_tracker_v2_rgb"),
        ("w=1: tracker_v2_rgb vs baseline", "4_comb_baseline_w1", "5_comb_tracker_v2_rgb_w1"),
        ("w=5: tracker_v2_rgb vs baseline", "6_comb_baseline_w5", "7_comb_tracker_v2_rgb_w5"),
    ]:
        pb = paired_bootstrap(pw_map[ref_k], pw_map[cand_k])
        print(
            f"  {label:40s}: {pb['ref']:.4f} -> {pb['cand']:.4f} | delta={pb['delta']:+.4f} "
            f"(SE={pb['se']:.4f}, CI=[{pb['lo']:+.4f}, {pb['hi']:+.4f}], P={pb['p']:.4f})"
        )

    zdf = pd.DataFrame([{k: v for k, v in r.items() if k != "preds"} for r in rows])
    print("\n=== PATH B `zone` PREDICTABILITY AUDIT ON `b12` (n=60 wells) ===")
    print(f"n_zones per well value counts: {zdf['n_zones'].value_counts().to_dict()}")
    print(f"zone width coverage  (sum_dx / W): median={zdf['x_cov'].median():.3f}, min={zdf['x_cov'].min():.3f}, max={zdf['x_cov'].max():.3f}, <0.70={(zdf['x_cov']<0.70).sum()}/{len(zdf)}")
    print(f"zone height coverage (dy / H):     median={zdf['y_cov'].median():.3f}, min={zdf['y_cov'].min():.3f}, max={zdf['y_cov'].max():.3f}, <0.85={(zdf['y_cov']<0.85).sum()}/{len(zdf)}")
    ratio = zdf["ink_out"] / np.maximum(zdf["ink_in"], 1e-6)
    print(f"Curve-like ink OUTSIDE zone vs INSIDE zone (same y-band): median_ratio={ratio.median():.3f}, wells_with_ratio>0.40={(ratio>0.40).sum()}/{len(zdf)}")
