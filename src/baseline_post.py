"""Unmodified official baseline curve extractor + GT polyline rasterizer for Oracle tests."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

TILE, OVERLAP, THRESHOLD = 1024, 32, 0.15
MIN_LINK, MIN_TRACK, MAX_CURVES = 20, 100, 300
GAP_MAX, COL_MAX = 1500, 110


def curves_from_mask(mask: np.ndarray, image: np.ndarray) -> list:
    """Verbatim baseline post-processor from `rogii-baseline-unet-2gpu-local` (In [3])."""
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
        colour = np.stack(
            [np.bincount(comp, weights=image[ys, xs, k].astype(float), minlength=ncomp) / np.maximum(size, 1) for k in range(3)],
            1,
        )[comps]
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
    items = sorted(
        [(sum(int(size[c]) for c in v), v) for v in tracks.values() if sum(int(size[c]) for c in v) >= MIN_TRACK],
        key=lambda t: -t[0],
    )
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


def split_curve_parts(curve: list) -> list[np.ndarray]:
    """Split a JSON curve `[[x,y], ..., None, [x,y], ...]` into continuous (N, 2) float arrays."""
    parts = []
    buf = []
    for pt in curve:
        if pt is None:
            if len(buf) >= 2:
                parts.append(np.asarray(buf, dtype=np.float64))
            buf = []
        else:
            buf.append(pt)
    if len(buf) >= 2:
        parts.append(np.asarray(buf, dtype=np.float64))
    return parts


def infer_canvas_shape(curves: list, zone: list | np.ndarray, pad: int = 32) -> tuple[int, int]:
    """Infer minimal (H, W) canvas size covering all curves and zone rectangles."""
    xmax, ymax = 64.0, 64.0
    if zone is not None and len(zone):
        z = np.asarray(zone, dtype=float)
        xmax = max(xmax, float(z[:, 2].max()))
        ymax = max(ymax, float(z[:, 3].max()))
    for c in curves:
        for part in split_curve_parts(c):
            xmax = max(xmax, float(part[:, 0].max()))
            ymax = max(ymax, float(part[:, 1].max()))
    return int(np.ceil(ymax)) + pad, int(np.ceil(xmax)) + pad


def rasterize_curves(
    curves: list,
    height: int,
    width: int,
    line_width: int = 1,
    palette: list[tuple[int, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize polylines into a binary mask (H, W) bool and synthetic RGB image (H, W, 3) uint8.

    Respects `None` (null) gaps strictly without bridging them.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    default_palette = palette or [
        (20, 20, 20),
        (200, 30, 30),
        (20, 60, 200),
        (20, 150, 40),
        (160, 30, 180),
        (200, 110, 10),
    ]
    for idx, c in enumerate(curves):
        col = default_palette[idx % len(default_palette)]
        for part in split_curve_parts(c):
            pts = np.rint(part).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(mask, [pts], isClosed=False, color=1, thickness=line_width, lineType=cv2.LINE_8)
            cv2.polylines(img, [pts], isClosed=False, color=col, thickness=max(1, line_width), lineType=cv2.LINE_8)
    return mask > 0, img
