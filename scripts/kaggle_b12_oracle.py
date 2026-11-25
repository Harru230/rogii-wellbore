# Self-contained Kaggle CPU Notebook script: Real `[b12-oof]` GT-Mask Oracle & Error Decomposition
# Uses unmodified official `/kaggle/input/.../metric.py` and verbatim baseline `curves_from_mask`.
# Runs on CPU (0 GPU quota) in ~2-3 minutes on 60 wells of batch 12.
import json, os, sys, time
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import coo_matrix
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

MIN_LINK, MIN_TRACK, MAX_CURVES = 20, 100, 300
GAP_MAX, COL_MAX = 1500, 110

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

def rasterize(curves, H, W, lw):
    m = np.zeros((H, W), dtype=np.uint8)
    for c in curves:
        for p in split_parts(c):
            cv2.polylines(m, [np.rint(p).astype(np.int32).reshape(-1, 1, 2)], False, 1, thickness=lw, lineType=cv2.LINE_8)
    return m > 0

def break_null(curves):
    return [np.rint(p).astype(int).tolist() for c in curves for p in split_parts(c)][:MAX_CURVES]

def break_jumps(curves, jdx=150.0, jdy=80.0):
    out, j_no_null, j_null = [], 0, 0
    for c in curves:
        parts = split_parts(c)
        for k in range(len(parts) - 1):
            if abs(parts[k + 1][0, 0] - parts[k][-1, 0]) >= jdx and abs(parts[k + 1][0, 1] - parts[k][-1, 1]) <= jdy:
                j_null += 1
        cur = []
        for pi, p in enumerate(parts):
            if pi > 0 and cur:
                cur.append(None)
            s = 0
            for i in range(len(p) - 1):
                if abs(p[i + 1, 0] - p[i, 0]) >= jdx and abs(p[i + 1, 1] - p[i, 1]) <= jdy:
                    j_no_null += 1
                    ch = p[s:i + 1]
                    if len(ch) >= 2:
                        if cur and cur[-1] is not None:
                            out.append(cur); cur = []
                        out.append(np.rint(ch).astype(int).tolist())
                    s = i + 1
            rem = p[s:]
            if len(rem) >= 2:
                cur.extend(np.rint(rem).astype(int).tolist())
        if len([x for x in cur if x is not None]) >= 2:
            out.append(cur)
    return out[:MAX_CURVES], j_no_null, j_null

b12_csv = find("train_curves_b12.csv")
b12_masks = find("train_masks_b12")
b12_imgs = find("train_images_b12")
df = pd.read_csv(b12_csv, dtype={"id": str})
LIMIT = 30
sol = df.sample(min(LIMIT, len(df)), random_state=0).reset_index(drop=True)
sol["Usage"] = "Public"

preds = {k: [] for k in [
    "0_gt_identity",
    "1_break_null_gaps",
    "2_break_jumping_lines",
    "3_iso_baseline_w1",
    "4_comb_baseline_w1",
    "5_comb_baseline_w5",
    "6_official_png_baseline_white",
    "7_official_png_baseline_rgb",
]}
tot_c, tot_p, short_p, w_null, j_join, j_null, png_ratios = 0, 0, 0, 0, 0, 0, []
t0 = time.time()
for r in sol.itertuples(index=False):
    wid = str(r.id)
    gt = json.loads(r.curves)
    tot_c += len(gt)
    if any(any(x is None for x in c) for c in gt):
        w_null += 1
    for c in gt:
        for p in split_parts(c):
            tot_p += 1
            if np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])).sum() < 50.0:
                short_p += 1
    preds["0_gt_identity"].append(r.curves)
    preds["1_break_null_gaps"].append(json.dumps(break_null(gt), separators=(",", ":")))
    jb, jn, ju = break_jumps(gt)
    j_join += jn; j_null += ju
    preds["2_break_jumping_lines"].append(json.dumps(jb, separators=(",", ":")))

    m_png = np.asarray(Image.open(f"{b12_masks}/{wid}.png")) > 0
    img_rgb = np.asarray(Image.open(f"{b12_imgs}/{wid}.tif").convert("RGB"))
    H, W = m_png.shape
    white = np.full((H, W, 3), 255, dtype=np.uint8)
    m_w1 = rasterize(gt, H, W, 1)
    if m_w1.sum() > 0:
        png_ratios.append(float(m_png.sum()) / float(m_w1.sum()))

    iso = []
    for c in gt:
        iso.extend(baseline_curves_from_mask(rasterize([c], H, W, 1), white))
    preds["3_iso_baseline_w1"].append(json.dumps(iso[:MAX_CURVES], separators=(",", ":")))
    preds["4_comb_baseline_w1"].append(json.dumps(baseline_curves_from_mask(m_w1, white), separators=(",", ":")))
    preds["5_comb_baseline_w5"].append(json.dumps(baseline_curves_from_mask(rasterize(gt, H, W, 5), white), separators=(",", ":")))
    preds["6_official_png_baseline_white"].append(json.dumps(baseline_curves_from_mask(m_png, white), separators=(",", ":")))
    preds["7_official_png_baseline_rgb"].append(json.dumps(baseline_curves_from_mask(m_png, img_rgb), separators=(",", ":")))

print(f"=== REAL [b12-oof] DIAGNOSTICS (n={len(sol)} wells, file=train_curves_b12.csv, {time.time()-t0:.1f}s) ===")
print(f"Total GT curves: {tot_c} (mean {tot_c/len(sol):.2f}/well) | Wells with null: {w_null}/{len(sol)}")
print(f"Continuous parts < 50 px: {short_p}/{tot_p} ({100*short_p/max(1,tot_p):.1f}%)")
print(f"Jumping steps (joined, no null): {j_join} | (across null): {j_null}")
print(f"Official PNG mask pixel ratio vs w=1 (approx stroke width): median={np.median(png_ratios):.2f}x, mean={np.mean(png_ratios):.2f}x")
print("\nstage | tag | source_file | metric_key | curve_pq")
for k, v in preds.items():
    sub = pd.DataFrame({"id": sol["id"], "curves": v})
    sc = float(metric.score(sol, sub, "id"))
    print(f"{k:32s} | [b12-oof] | train_curves_b12.csv | curve_pq | {sc:.4f}")
