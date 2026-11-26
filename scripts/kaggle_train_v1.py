# Self-contained Kaggle GPU (16 GB P100 / 2x T4) Phase 1 Pipeline:
#   - Architecture: `resnet34d.ra2_in1k` (Apache-2.0) + Stride-1/2 Full-Res UNet + `x/W` CoordConv
#   - Targets: 1px CSV -> Gaussian centerline (sigma=1.5), Gaussian junction (sigma=2.5), (cos 2theta, sin 2theta)
#   - Training: All 11 batches `b01..b11` (5,498 wells) cycled 1,600 wells/epoch x 6 epochs (~9,600 steps,
#     native 1:1 scale `768 x 1792` strips covering modal `1700 px` well width), Zone-masked L2-Dice + BCE + orientation.
#   - Validation: Held-out `b12` (`80` of `415` wells) scored by unmodified official `metric.py` with:
#       1) Fixed a-priori threshold (`[b12-oof-apriori]`) + detailed pairs/missed/spurious breakdown
#       2) Nested 2-half threshold selection (`40 tune -> 40 eval` swapped, `[nested]`) + 10,000x well-level bootstrap
#   - Submission: Tiled multi-GPU inference across all 1,000 test wells -> validated `submission.csv.zip` with `cap_part_length`.
import copy, gc, json, os, sys, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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

MAX_CURVES, MAX_POINTS, INF = 300, 4_800_000, 1e6
CROP_H, CROP_W = 768, 1792
WELLS_PER_EPOCH = 1600
CROPS_PER_WELL, POS_CROPS = 4, 3
EPOCHS = 6
WELL_CHUNK = 24
VAL_LIMIT = 80
LR = 8e-4
SEED = 2026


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


def _safe_randint(rng, lo, hi):
    return int(lo) if hi <= lo else int(rng.integers(lo, hi))


def split_parts(c):
    parts, buf = [], []
    for pt in c:
        if pt is None:
            if len(buf) >= 2:
                parts.append(np.asarray(buf, dtype=np.float64))
            buf = []
        else:
            buf.append(pt)
    if len(buf) >= 2:
        parts.append(np.asarray(buf, dtype=np.float64))
    return parts


def build_crop_targets_f16(curves, z_arr, x0, y0, crop_w=CROP_W, crop_h=CROP_H, sigma_c=1.5, sigma_j=2.5):
    zone_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    for zx0, zy0, zx1, zy1 in z_arr:
        ix0, iy0 = max(0, int(np.floor(zx0 - x0))), max(0, int(np.floor(zy0 - y0)))
        ix1, iy1 = min(crop_w, int(np.ceil(zx1 - x0))), min(crop_h, int(np.ceil(zy1 - y0)))
        if ix1 > ix0 and iy1 > iy0:
            zone_mask[iy0:iy1, ix0:ix1] = 1

    raw_1px = np.zeros((crop_h, crop_w), dtype=np.uint8)
    junc_count = np.zeros((crop_h, crop_w), dtype=np.uint16)
    cos2_sum = np.zeros((crop_h, crop_w), dtype=np.float32)
    sin2_sum = np.zeros((crop_h, crop_w), dtype=np.float32)
    dir_hits = np.zeros((crop_h, crop_w), dtype=np.uint16)
    touched_j = np.zeros((crop_h, crop_w), dtype=np.uint8)
    seg_canvas = np.zeros((crop_h, crop_w), dtype=np.uint8)

    for c in curves:
        touched_j.fill(0)
        has_any = False
        for part in split_parts(c):
            if part[:, 0].max() < x0 - 16 or part[:, 0].min() > x0 + crop_w + 16 or part[:, 1].max() < y0 - 16 or part[:, 1].min() > y0 + crop_h + 16:
                continue
            local = part - np.array([[x0, y0]], dtype=np.float64)
            pts_i = np.rint(local).astype(np.int32)
            cv2.polylines(raw_1px, [pts_i.reshape(-1, 1, 2)], False, 1, thickness=1, lineType=cv2.LINE_8)
            cv2.polylines(touched_j, [pts_i.reshape(-1, 1, 2)], False, 1, thickness=5, lineType=cv2.LINE_8)
            has_any = True
            diffs = np.diff(local, axis=0)
            norms = np.hypot(diffs[:, 0], diffs[:, 1])
            for s_idx in range(len(diffs)):
                if norms[s_idx] < 1e-6:
                    continue
                pa, pb = pts_i[s_idx], pts_i[s_idx + 1]
                if max(pa[0], pb[0]) < -4 or min(pa[0], pb[0]) >= crop_w + 4 or max(pa[1], pb[1]) < -4 or min(pa[1], pb[1]) >= crop_h + 4:
                    continue
                ux, uy = diffs[s_idx, 0] / norms[s_idx], diffs[s_idx, 1] / norms[s_idx]
                seg_canvas.fill(0)
                cv2.line(seg_canvas, tuple(pa.tolist()), tuple(pb.tolist()), 1, thickness=4, lineType=cv2.LINE_8)
                sel = seg_canvas > 0
                cos2_sum[sel] += float(ux * ux - uy * uy)
                sin2_sum[sel] += float(2.0 * ux * uy)
                dir_hits[sel] += 1
        if has_any:
            junc_count += touched_j

    zf = zone_mask.astype(np.float32)
    if raw_1px.any():
        dc = cv2.distanceTransform(1 - raw_1px, cv2.DIST_L2, 5)
        cm = (np.exp(-0.5 * (dc / sigma_c) ** 2) * (dc <= 3.5 * sigma_c)).astype(np.float32) * zf
    else:
        cm = np.zeros((crop_h, crop_w), dtype=np.float32)

    js = (junc_count >= 2).astype(np.uint8)
    if js.any():
        dj = cv2.distanceTransform(1 - js, cv2.DIST_L2, 5)
        jm = (np.exp(-0.5 * (dj / sigma_j) ** 2) * (dj <= 3.0 * sigma_j)).astype(np.float32) * zf
    else:
        jm = np.zeros((crop_h, crop_w), dtype=np.float32)

    denom = np.maximum(np.hypot(cos2_sum, sin2_sum), 1e-6)
    vd = (dir_hits > 0) & (junc_count < 2) & (zone_mask > 0)
    c2 = np.where(vd, cos2_sum / denom, 0.0).astype(np.float32)
    s2 = np.where(vd, sin2_sum / denom, 0.0).astype(np.float32)
    return np.stack([cm, jm, c2, s2], axis=0).astype(np.float16), zone_mask[None, :, :]


def worker_sample_well(args):
    img_path, curves_str, zone_str, wid, ep_seed = args
    rng = np.random.default_rng((zlib.crc32(wid.encode("utf-8")) + ep_seed * 1_000_003) & 0xFFFFFFFF)
    img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    H, W = img.shape[:2]
    curves = json.loads(curves_str)
    z_arr = np.asarray(json.loads(zone_str), dtype=np.float64)
    all_pts = [p for c in curves for p in split_parts(c)]
    pts_cat = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 2))

    xs = np.full((CROPS_PER_WELL, CROP_H, CROP_W, 4), 255, dtype=np.uint8)
    tg = np.zeros((CROPS_PER_WELL, 4, CROP_H, CROP_W), dtype=np.float16)
    zm = np.zeros((CROPS_PER_WELL, 1, CROP_H, CROP_W), dtype=np.uint8)
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)

    for k in range(CROPS_PER_WELL):
        if k < POS_CROPS and len(pts_cat) > 0:
            pt = pts_cat[rng.integers(len(pts_cat))]
            off_x = _safe_randint(rng, 64, max(65, CROP_W - 64))
            off_y = _safe_randint(rng, 64, max(65, CROP_H - 64))
            x0 = int(pt[0]) - off_x if W > CROP_W else 0
            y0 = int(pt[1]) - off_y if H > CROP_H else 0
        else:
            zr = z_arr[rng.integers(len(z_arr))]
            if W > CROP_W:
                lo_x = max(0, min(int(zr[0]) - 32, W - CROP_W))
                hi_x = max(lo_x + 1, min(W - CROP_W + 1, max(1, int(zr[2]))))
                x0 = _safe_randint(rng, lo_x, hi_x)
            else:
                x0 = 0
            if H > CROP_H:
                lo_y = max(0, min(int(zr[1]), H - CROP_H))
                hi_y = max(lo_y + 1, min(H - CROP_H + 1, max(1, int(zr[3]))))
                y0 = _safe_randint(rng, lo_y, hi_y)
            else:
                y0 = 0
        x0 = max(0, min(x0, max(0, W - CROP_W)))
        y0 = max(0, min(y0, max(0, H - CROP_H)))
        hh, ww = min(CROP_H, H - y0), min(CROP_W, W - x0)
        xs[k, :hh, :ww, :3] = img[y0:y0 + hh, x0:x0 + ww]
        xs[k, :, :ww, 3] = gx_lut[x0:x0 + ww][None, :]
        tg[k], zm[k] = build_crop_targets_f16(curves, z_arr, x0, y0)
    del img
    return xs, tg, zm


# ---------------------------------------------------------------------
# O(M) Tracker v2 returning scored polylines `[(conf, poly), ...]`
# so per-curve confidence threshold can filter selective-annotation `spurious`!
# ---------------------------------------------------------------------
def _solve_sparse_bipartite_matching(n_rows, n_cols, triples, max_cost):
    if not triples:
        return {}, {}
    rows = np.array([t[0] for t in triples], dtype=np.int32)
    cols = np.array([t[1] for t in triples], dtype=np.int32)
    costs = np.array([t[2] for t in triples], dtype=np.float64)
    u, v = rows, n_rows + cols
    bi_adj = coo_matrix((np.ones(2 * len(u), np.int8), (np.concatenate([u, v]), np.concatenate([v, u]))), shape=(n_rows + n_cols, n_rows + n_cols))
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
                next_of[ug] = vg; prev_of[vg] = ug
    return next_of, prev_of


def _order_chain_pixels(adj, nodes, xs, ys):
    if len(nodes) <= 2:
        if len(nodes) == 2 and (ys[nodes[0]] > ys[nodes[1]] or (ys[nodes[0]] == ys[nodes[1]] and xs[nodes[0]] > xs[nodes[1]])):
            return nodes[::-1]
        return nodes
    sub = adj[nodes][:, nodes]
    degs = np.asarray(sub.sum(axis=1)).ravel()
    ep = np.flatnonzero(degs == 1)
    cur = int(ep[0]) if len(ep) > 0 else 0
    visited = np.zeros(len(nodes), dtype=bool)
    order = np.empty(len(nodes), dtype=np.int64)
    for k in range(len(nodes)):
        visited[cur] = True; order[k] = nodes[cur]
        nbrs = sub.indices[sub.indptr[cur]:sub.indptr[cur + 1]]
        nxt = -1
        for nb in nbrs:
            if not visited[nb]:
                nxt = int(nb); break
        if nxt < 0:
            order = order[:k + 1]; break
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


def extract_scored_curves_v2(prob_u8, junc_u8, image, pixel_thresh=0.28, junc_thresh=0.40):
    H, W = prob_u8.shape
    fg = prob_u8 >= int(round(pixel_thresh * 255))
    row_any = fg.any(axis=1)
    if not row_any.any():
        return []
    r_idx = np.flatnonzero(row_any)
    y0, y1 = max(0, int(r_idx[0]) - 2), min(H, int(r_idx[-1]) + 3)
    c_idx = np.flatnonzero(fg[y0:y1].any(axis=0))
    x0, x1 = max(0, int(c_idx[0]) - 2), min(W, int(c_idx[-1]) + 3)
    sk = skeletonize(fg[y0:y1, x0:x1])
    del fg
    ys, xs = np.nonzero(sk)
    del sk
    ys = (ys + y0).astype(np.int32)
    xs = (xs + x0).astype(np.int32)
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
    is_junc = (deg >= 3) | (junc_u8[ys, xs] >= int(round(junc_thresh * 255)))
    full_adj = coo_matrix((np.ones(2 * len(a), np.int8), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n)).tocsr()
    junc_zone = is_junc.copy()
    for _ in range(3):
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
        if (len(g) == 1 and junc_zone[g[0]]) or len(g) < 4:
            continue
        ordered = _order_chain_pixels(chain_adj, g, xs, ys)
        if len(ordered) < 4:
            continue
        if bool(touches_junc[ordered[0]] and touches_junc[ordered[-1]]) and len(ordered) <= 65:
            continue
        trim_s = min(3, len(ordered) // 5) if touches_junc[ordered[0]] else 0
        trim_e = min(3, len(ordered) // 5) if touches_junc[ordered[-1]] else 0
        if len(ordered) - trim_s - trim_e >= 4:
            ordered = ordered[trim_s:len(ordered) - trim_e if trim_e > 0 else len(ordered)]
        raw_pts = np.column_stack([xs[ordered], ys[ordered]]).astype(np.float64)
        interior = ordered[2:-2] if len(ordered) > 6 else ordered
        col = np.median(image[ys[interior], xs[interior]].astype(np.float64), axis=0)
        conf_sum = float(prob_u8[ys[ordered], xs[ordered]].astype(np.float64).sum()) / 255.0
        simp = approximate_polygon(raw_pts, 0.8)
        if len(simp) < 2:
            simp = raw_pts[[0, -1]]
        chains.append({
            "pts": simp, "raw_start": raw_pts[0], "raw_end": raw_pts[-1],
            "t_start": _fit_outward_tangent(raw_pts, False), "t_end": _fit_outward_tangent(raw_pts, True),
            "col": col, "arc": _arc_len(simp), "conf_sum": conf_sum, "n_px": len(ordered),
        })
    if not chains:
        return []

    m_ch = len(chains)
    p_end = np.array([c["raw_end"] for c in chains], dtype=np.float64)
    p_start = np.array([c["raw_start"] for c in chains], dtype=np.float64)
    t_end = np.array([c["t_end"] for c in chains], dtype=np.float64)
    t_start = np.array([c["t_start"] for c in chains], dtype=np.float64)
    cols = np.array([c["col"] for c in chains], dtype=np.float64)

    nbr_lists = cKDTree(p_start).query_ball_point(p_end, r=85.0)
    cross_triples = []
    for i, js in enumerate(nbr_lists):
        for j in js:
            if i == j:
                continue
            v = p_start[j] - p_end[i]
            d = float(np.hypot(v[0], v[1]))
            if d <= 0.0 or d > 85.0:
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
            if col_diff > 95.0:
                continue
            cost = 0.35 * d + 1.8 * perp_err + (1.0 - cos_dir) * 14.0 + (2.0 - cos_i - cos_j) * 8.0 + 0.18 * col_diff
            if cost < 28.0:
                cross_triples.append((i, int(j), cost))

    next_of, prev_of = _solve_sparse_bipartite_matching(m_ch, m_ch, cross_triples, max_cost=28.0)
    visited, super_chains = set(), []
    for pass_unrooted in (True, False):
        for i in range(m_ch):
            if i not in visited and ((i not in prev_of) if pass_unrooted else True):
                seq, cur = [], i
                while cur is not None and cur not in visited:
                    visited.add(cur); seq.append(cur); cur = next_of.get(cur)
                super_chains.append({
                    "parts": [np.concatenate([chains[idx]["pts"] for idx in seq], axis=0)],
                    "start": chains[seq[0]]["raw_start"], "end": chains[seq[-1]]["raw_end"],
                    "t_start": chains[seq[0]]["t_start"], "t_end": chains[seq[-1]]["t_end"],
                    "col": np.mean([chains[idx]["col"] for idx in seq], axis=0),
                    "arc": sum(chains[idx]["arc"] for idx in seq),
                    "conf_sum": sum(chains[idx]["conf_sum"] for idx in seq),
                    "n_px": sum(chains[idx]["n_px"] for idx in seq),
                })

    ns = len(super_chains)
    jump_pairs = set()
    if ns > 1:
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
            js = by_top[np.searchsorted(tys, by - 12.0, "left"):np.searchsorted(tys, by + 1500.0, "right")]
            for j in js:
                j = int(j)
                if j == i:
                    continue
                tx, ty = starts[j]
                dy, dx = ty - by, tx - bx
                adx = abs(dx)
                cd = float(np.linalg.norm(scols[i] - scols[j]))
                if cd > 95.0:
                    continue
                gap = max(dy, 0.0)
                slope_i = np.clip(t_ends[i, 0] / max(t_ends[i, 1], 0.35), -0.6, 0.6) if t_ends[i, 1] > 0.2 else 0.0
                proj_dx = min(adx, abs(tx - (bx + slope_i * min(gap, 120.0))))
                if proj_dx <= 14.0 + 0.055 * gap:
                    c_val = proj_dx + 0.045 * gap + 0.22 * cd
                    if c_val < 65.0:
                        gap_triples.append((i, j, c_val)); cand_jump[(i, j)] = False
                    continue
                if (0.0 <= dy <= 55.0) and (180.0 <= adx <= 650.0):
                    if (t_ends[i, 0] * dx < -0.15) and (-t_starts[j, 0] * dx < -0.15) and cd <= 45.0:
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

    scored_out = []
    for seq in merged_tracks:
        total_arc = sum(super_chains[k]["arc"] for k in seq)
        if total_arc < 55.0:
            continue
        mean_conf = sum(super_chains[k]["conf_sum"] for k in seq) / max(1, sum(super_chains[k]["n_px"] for k in seq))
        poly = []
        for idx_in_seq, k in enumerate(seq):
            if idx_in_seq > 0 and (seq[idx_in_seq - 1], k) not in jump_pairs:
                poly.append(None)
            for p_idx, p_arr in enumerate(super_chains[k]["parts"]):
                if p_idx > 0:
                    poly.append(None)
                poly.extend(np.rint(p_arr).astype(int).tolist())
        if len([pt for pt in poly if pt is not None]) >= 2:
            scored_out.append((mean_conf, total_arc, poly))
    scored_out.sort(key=lambda t: -(t[0] * np.log1p(t[1])))
    return scored_out


def format_curves_at_conf(scored_list, min_conf):
    out, total_pts = [], 0
    for conf, _, poly in scored_list:
        if conf < min_conf:
            continue
        poly = cap_part_length(poly)
        n_pts = sum(1 for pt in poly if pt is not None)
        if n_pts < 2 or len(out) >= MAX_CURVES:
            continue
        if total_pts + n_pts > MAX_POINTS:
            break
        out.append(poly); total_pts += n_pts
    return json.dumps(out, separators=(",", ":"))


def _cpu_trace_worker(args):
    img_path, npz_path = args
    try:
        image = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        data = np.load(npz_path)
        prob, junc = data["prob"], data["junc"]
        os.remove(npz_path)
        scored = extract_scored_curves_v2(prob, junc, image)
        del image, prob, junc
        gc.collect()
        return scored
    except Exception as exc:
        print(f"WARN trace failed {img_path}: {exc}", flush=True)
        return []


if __name__ == "__main__":
    t_global = time.time()
    # Use GIL-releasing ThreadPoolExecutor with 2 workers so peak CPU RAM stays < 8 GB on 100k-px TIFFs
    cpu_pool = ThreadPoolExecutor(max_workers=2)

    train_jobs = []
    for b_idx in range(1, 12):
        b_name = f"b{b_idx:02d}"
        csv_p = find(f"train_curves_{b_name}.csv")
        img_d = find(f"train_images_{b_name}")
        df_b = pd.read_csv(csv_p, dtype={"id": str})
        for r in df_b.itertuples(index=False):
            p = os.path.join(img_d, f"{r.id}.tif")
            if os.path.isfile(p):
                train_jobs.append((p, r.curves, r.zone, str(r.id)))
    print(f"Discovered {len(train_jobs)} training wells across b01..b11 (b12 strictly held out).", flush=True)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    class ResBlock(nn.Module):
        def __init__(self, in_ch, out_ch, stride=1):
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.skip = nn.Identity() if (in_ch == out_ch and stride == 1) else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
        def forward(self, x):
            h = F.silu(self.bn1(self.conv1(x)), inplace=True)
            return F.silu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)

    class FullResTimmUNet(nn.Module):
        def __init__(self, backbone="resnet34d", pretrained=True):
            super().__init__()
            self.encoder = timm.create_model(backbone, pretrained=pretrained, features_only=True, in_chans=3)
            enc_ch = self.encoder.feature_info.channels()
            self.stem_s1 = ResBlock(4, 32, stride=1)
            self.stem_s2 = ResBlock(32, 48, stride=2)
            dec_ch = (256, 128, 96, 64)
            blocks, cur = [], enc_ch[-1]
            for k in range(len(enc_ch) - 2, -1, -1):
                out_c = dec_ch[min(len(dec_ch) - 1, len(enc_ch) - 2 - k)]
                blocks.append(ResBlock(cur + enc_ch[k], out_c))
                cur = out_c
            self.dec = nn.ModuleList(blocks)
            self.fuse_s2 = ResBlock(cur + 48, 48)
            self.fuse_s1 = ResBlock(48 + 32, 32)
            self.head = nn.Conv2d(32, 4, kernel_size=1)

        def forward(self, x4):
            rgb = x4[:, :3]
            s1 = self.stem_s1((x4 - 0.5) / 0.5)
            s2 = self.stem_s2(s1)
            mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            feats = self.encoder((rgb - mean) / std)
            h = feats[-1]
            for idx, blk in enumerate(self.dec):
                sk = feats[len(feats) - 2 - idx]
                h = blk(torch.cat([F.interpolate(h, size=sk.shape[-2:], mode="bilinear", align_corners=False), sk], dim=1))
            if h.shape[-2:] != s2.shape[-2:]:
                h = F.interpolate(h, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            h = self.fuse_s2(torch.cat([h, s2], dim=1))
            h = self.fuse_s1(torch.cat([F.interpolate(h, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
            return self.head(h)

    def zone_loss(preds, targets, zm):
        preds = preds.float()
        targets = targets.float()
        z = zm[:, 0].float()
        z_sum = z.sum().clamp_min(1.0)
        c_logit, c_gt = preds[:, 0], targets[:, 0]
        bce_c = F.binary_cross_entropy_with_logits(c_logit, c_gt, reduction="none") * (1.0 + 4.0 * c_gt)
        c_prob = torch.sigmoid(c_logit) * z
        c_gt_z = c_gt * z
        dice_c = 1.0 - (2.0 * (c_prob * c_gt_z).sum(dim=(1, 2)) + 1.0) / (c_prob.square().sum(dim=(1, 2)) + c_gt_z.square().sum(dim=(1, 2)) + 1.0)
        j_logit, j_gt = preds[:, 1], targets[:, 1]
        bce_j = F.binary_cross_entropy_with_logits(j_logit, j_gt, reduction="none") * (1.0 + 11.0 * j_gt)
        dir_pred = F.normalize(preds[:, 2:4], dim=1, eps=1e-6)
        dir_gt = targets[:, 2:4]
        valid_d = ((dir_gt.square().sum(dim=1) > 0.25) & (z > 0.5)).float()
        loss_d = ((1.0 - (dir_pred * dir_gt).sum(dim=1)) * valid_d).sum() / valid_d.sum().clamp_min(1.0)
        return (bce_c * z).sum() / z_sum + dice_c.mean() + 0.5 * (bce_j * z).sum() / z_sum + 0.3 * loss_d

    dev0 = "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev0 != "cpu":
        torch.backends.cudnn.benchmark = True
    net = FullResTimmUNet("resnet34d", pretrained=True).to(dev0)
    n_gpus = torch.cuda.device_count()
    model = nn.DataParallel(net) if n_gpus > 1 else net
    MICRO_BATCH = 2 * max(1, n_gpus)
    GRAD_ACCUM = 2 if n_gpus <= 1 else 1
    EFF_BATCH = MICRO_BATCH * GRAD_ACCUM
    print(
        f"Initialized resnet34d FullResUNet on {n_gpus} GPU(s) "
        f"(micro_batch={MICRO_BATCH}, grad_accum={GRAD_ACCUM}, eff_batch={EFF_BATCH}).",
        flush=True,
    )

    ep_n = min(WELLS_PER_EPOCH, len(train_jobs))
    steps_per_ep = sum(
        (min(WELL_CHUNK, ep_n - c0) * CROPS_PER_WELL + EFF_BATCH - 1) // EFF_BATCH
        for c0 in range(0, ep_n, WELL_CHUNK)
    )
    total_steps = EPOCHS * max(1, steps_per_ep)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=max(1, total_steps), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev0 != "cpu"))
    sched_steps = 0
    order_all = rng.permutation(len(train_jobs))

    for ep in range(EPOCHS):
        model.train()
        ep_t0 = time.time()
        start_w = (ep * ep_n) % len(train_jobs)
        order_w = np.take(order_all, np.arange(start_w, start_w + ep_n), mode="wrap")
        ep_loss, ep_steps = 0.0, 0
        for c0 in range(0, len(order_w), WELL_CHUNK):
            sub_jobs = [(*train_jobs[i], ep * 100 + c0) for i in order_w[c0:c0 + WELL_CHUNK]]
            sampled = list(cpu_pool.map(worker_sample_well, sub_jobs))
            Xc = np.concatenate([s[0] for s in sampled], axis=0)
            Tc = np.concatenate([s[1] for s in sampled], axis=0)
            Zc = np.concatenate([s[2] for s in sampled], axis=0)
            del sampled
            perm = rng.permutation(len(Xc))
            opt.zero_grad(set_to_none=True)
            accum_cnt = 0
            for s_idx in range(0, len(perm), MICRO_BATCH):
                b_id = perm[s_idx:s_idx + MICRO_BATCH]
                if n_gpus > 1 and len(b_id) < n_gpus:
                    continue
                x = torch.from_numpy(Xc[b_id]).to(dev0, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                tg = torch.from_numpy(Tc[b_id]).to(dev0, non_blocking=True)
                zm = torch.from_numpy(Zc[b_id]).to(dev0, non_blocking=True)
                if rng.random() < 0.5:
                    x = x.flip(2); tg = tg.flip(2); tg[:, 3] = -tg[:, 3]; zm = zm.flip(2)
                x[:, :3] = (x[:, :3] * (0.85 + 0.30 * torch.rand(len(x), 1, 1, 1, device=dev0))).clamp_(0.0, 1.0)
                with torch.autocast("cuda", dtype=torch.float16, enabled=(dev0 != "cpu")):
                    out = model(x)
                    loss = zone_loss(out, tg, zm)
                ep_loss += float(loss.item()); ep_steps += 1
                scaler.scale(loss / GRAD_ACCUM).backward()
                accum_cnt += 1
                if accum_cnt == GRAD_ACCUM:
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    if sched_steps < total_steps:
                        sched.step()
                        sched_steps += 1
                    accum_cnt = 0
            if accum_cnt > 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if sched_steps < total_steps:
                    sched.step()
                    sched_steps += 1
            del Xc, Tc, Zc
            gc.collect()
        torch.save({"arch": "resnet34d", "epoch": ep, "model": net.state_dict()}, "/kaggle/working/resnet34d_v1.pt")
        print(f"Epoch {ep+1}/{EPOCHS} | loss={ep_loss/max(1,ep_steps):.4f} | {time.time()-ep_t0:.1f}s", flush=True)

    # -----------------------------------------------------------------
    # Inference & `[b12-oof]` Evaluation (strictly `eval()` mode!)
    # -----------------------------------------------------------------
    net.eval()
    assert not net.training
    devices = [f"cuda:{i}" for i in range(max(1, n_gpus))] if dev0 != "cpu" else ["cpu"]
    nets = [copy.deepcopy(net).to(d).eval() for d in devices]
    gpu_execs = [ThreadPoolExecutor(max_workers=1) for _ in devices]
    os.makedirs("/tmp/rogii_pred", exist_ok=True)

    @torch.no_grad()
    def predict_well_npz(img_path, gpu_i):
        d, m = devices[gpu_i], nets[gpu_i]
        assert not m.training
        img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        H, W, _ = img.shape
        prob_out = np.zeros((H, W), dtype=np.uint8)
        junc_out = np.zeros((H, W), dtype=np.uint8)
        gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)
        ov = 64
        th, tw = CROP_H - 2 * ov, CROP_W - 2 * ov
        tiles = [(y, x) for y in range(0, H, th) for x in range(0, W, tw)]
        for b0 in range(0, len(tiles), 2):
            sel = tiles[b0:b0 + 2]
            batch = np.full((len(sel), CROP_H, CROP_W, 4), 255, dtype=np.uint8)
            origins = []
            for j, (y, x) in enumerate(sel):
                y0, x0 = max(0, y - ov), max(0, x - ov)
                crop = img[y0:min(H, y + th + ov), x0:min(W, x + tw + ov)]
                hh, ww = crop.shape[:2]
                batch[j, :hh, :ww, :3] = crop
                batch[j, :, :ww, 3] = gx_lut[x0:x0 + ww][None, :]
                origins.append((y - y0, x - x0))
            t = torch.from_numpy(batch).to(d).permute(0, 3, 1, 2).float() / 255.0
            with torch.autocast("cuda", dtype=torch.float16, enabled=(d != "cpu")):
                lg = m(t).float()
                pc = (torch.sigmoid(lg[:, 0]) * 255.0).round().byte().cpu().numpy()
                pj = (torch.sigmoid(lg[:, 1]) * 255.0).round().byte().cpu().numpy()
            for j, (y, x) in enumerate(sel):
                hh, ww = min(th, H - y), min(tw, W - x)
                oy, ox = origins[j]
                prob_out[y:y + hh, x:x + ww] = pc[j, oy:oy + hh, ox:ox + ww]
                junc_out[y:y + hh, x:x + ww] = pj[j, oy:oy + hh, ox:ox + ww]
        del img
        npz_p = f"/tmp/rogii_pred/{Path(img_path).stem}.npz"
        np.savez(npz_p, prob=prob_out, junc=junc_out)
        return npz_p

    def run_well_list(paths, max_runtime_s=None):
        res_map, waiting = {}, []
        step = max(2, len(devices) * 2)
        stopped_early = False
        for c0 in range(0, len(paths), step):
            if max_runtime_s is not None and (time.time() - t_global) > max_runtime_s:
                print(f"Runtime guard triggered at {c0}/{len(paths)} wells ({(time.time()-t_global)/3600:.2f}h); flushing.", flush=True)
                stopped_early = True
                break
            ch = paths[c0:c0 + step]
            futs = [gpu_execs[i % len(devices)].submit(predict_well_npz, p, i % len(devices)) for i, p in enumerate(ch)]
            for pp, rp in waiting:
                res_map[pp] = rp.result()
            waiting = [(pc, cpu_pool.submit(_cpu_trace_worker, (pc, f.result()))) for pc, f in zip(ch, futs)]
            if c0 == 0 or (c0 + len(ch)) % 20 == 0 or (c0 + len(ch)) == len(paths):
                print(f"  inferred {c0 + len(ch)}/{len(paths)} ({time.time()-t_global:.1f}s)", flush=True)
        for pp, rp in waiting:
            res_map[pp] = rp.result()
        return [res_map.get(p, []) if stopped_early else res_map[p] for p in paths]

    # 1. Held-out `b12` validation + Selective Annotation Confidence Audit
    b12_csv = find("train_curves_b12.csv")
    b12_img = find("train_images_b12")
    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    sol = sol_full.sample(min(VAL_LIMIT, len(sol_full)), random_state=SEED).reset_index(drop=True) if VAL_LIMIT else sol_full.reset_index(drop=True)
    sol["Usage"] = "Public"
    val_scored = run_well_list([os.path.join(b12_img, f"{i}.tif") for i in sol["id"]])

    cand_confs = [0.28, 0.35, 0.42, 0.50, 0.58, 0.65]
    pw_by_conf = {}
    report_lines = [
        f"=== ROGII PHASE 1 TRAINING & [b12-oof] REPORT (arch=resnet34d, epochs={EPOCHS}, wells/ep={ep_n}/{len(train_jobs)}, crops={CROPS_PER_WELL}/well, size={CROP_H}x{CROP_W}) ===",
        f"Train wells: {ep_n}/epoch cycling all {len(train_jobs)} (b01..b11) | Val wells: {len(sol)} (of {len(sol_full)} in b12, strictly held out)",
        "\n=== [b12] SELECTIVE ANNOTATION CONFIDENCE SWEEP (file=train_curves_b12.csv, key=curve_pq) ===",
        "conf   | tag                    | curve_pq | pairs/win | missed/win | spurious/win | pred_curves/well",
        "-" * 96,
    ]
    for line in report_lines:
        print(line, flush=True)
    for cf in cand_confs:
        sub_cf = pd.DataFrame({"id": sol["id"], "curves": [format_curves_at_conf(sc_l, cf) for sc_l in val_scored]})
        pw_det = metric.score_per_well(sol, sub_cf, "id", details=True, n_jobs=1)
        pw = {k: (v[0] if v is not None else None) for k, v in pw_det.items()}
        pw_by_conf[cf] = pw
        arr = np.array([v for v in pw_det.values() if v is not None], dtype=np.float64)
        n_pred_mean = float(np.mean([len(json.loads(c)) for c in sub_cf["curves"]]))
        tag = "[b12-oof-apriori]" if abs(cf - 0.42) < 1e-6 else "[b12-in-sample-thresh]"
        row_line = (
            f">={cf:.2f} | {tag:22s} | {arr[:, 0].mean():8.4f} | {arr[:, 1].mean():9.2f} | "
            f"{arr[:, 2].mean():10.2f} | {arr[:, 3].mean():12.2f} | {n_pred_mean:16.1f}"
        )
        print(row_line, flush=True)
        report_lines.append(row_line)

    # Strictly nested 2-fold threshold selection on `b12` (`40 -> 40` swapped, Solar Know-How Section 2)
    ids_all = list(sol["id"])
    mid_idx = len(ids_all) // 2
    half_a, half_b = set(ids_all[:mid_idx]), set(ids_all[mid_idx:])
    best_for_b = max(cand_confs, key=lambda cf: np.mean([pw_by_conf[cf][k] for k in half_a if pw_by_conf[cf][k] is not None]))
    best_for_a = max(cand_confs, key=lambda cf: np.mean([pw_by_conf[cf][k] for k in half_b if pw_by_conf[cf][k] is not None]))
    nested_pw = {k: (pw_by_conf[best_for_a][k] if k in half_a else pw_by_conf[best_for_b][k]) for k in ids_all}
    nv = np.array([v for v in nested_pw.values() if v is not None], dtype=np.float64)
    boot_m = nv[rng.integers(0, len(nv), size=(10_000, len(nv)))].mean(axis=1)
    lo, hi = np.percentile(boot_m, [2.5, 97.5])
    nested_line = (
        f"\n=== STRICT [nested] [b12-oof] SCORE (file=train_curves_b12.csv, key=curve_pq) ===\n"
        f"  curve_pq = {nv.mean():.4f} (SE={boot_m.std(ddof=1):.4f}, 95% CI=[{lo:.4f}, {hi:.4f}], chosen_confs=({best_for_a:.2f}, {best_for_b:.2f}))"
    )
    print(nested_line, flush=True)
    report_lines.append(nested_line)

    # Choose final threshold on full `b12` for test submission and write report BEFORE long test loop
    best_conf = max(cand_confs, key=lambda cf: np.mean([v for v in pw_by_conf[cf].values() if v is not None]))
    sel_line = f"Selected test submission min_conf={best_conf:.2f}; elapsed={(time.time()-t_global)/60:.1f} min -> running 1,000 test wells..."
    print(sel_line, flush=True)
    report_lines.append(sel_line)
    with open("/kaggle/working/train_v1_report.txt", "w", encoding="utf-8") as rf:
        rf.write("\n".join(report_lines) + "\n")

    sample = pd.read_csv(find("sample_submission.csv"), dtype={"id": str})
    t_dirs = [find("test_images_01"), find("test_images_02")]
    t_paths = sorted(os.path.join(d, f) for d in t_dirs for f in os.listdir(d) if f.endswith(".tif"))
    test_scored = run_well_list(t_paths, max_runtime_s=10.5 * 3600)
    pred_map = {Path(p).stem: format_curves_at_conf(sc_l, best_conf) for p, sc_l in zip(t_paths, test_scored)}
    sub = pd.DataFrame({"id": sample["id"], "curves": [pred_map.get(i, "[]") for i in sample["id"]]})
    for r in sub.itertuples(index=False):
        metric._parse_curves(r.curves, metric.ParticipantVisibleError, f"well {r.id}")
    with zipfile.ZipFile("/kaggle/working/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("submission.csv", sub.to_csv(index=False))
    cpu_pool.shutdown(wait=True)
    print(f"DONE in {(time.time()-t_global)/60:.1f} min -> /kaggle/working/submission.csv.zip", flush=True)
