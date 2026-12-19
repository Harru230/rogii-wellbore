"""Hybrid pool builder: C1 pool (top-N by ranker r2) U Seed2Curve clusters -> per-well compact pool files.

Per metric window (k = y//1600, only windows with GT in the zone), stores
  cands: parts (global coords, float32, clipped to scoring window) + 864-row raster (uint16 x*8, 65535=inactive)
         + 864-row ink along the candidate (float16) + static features,
  F    : (n_cands, n_gt) pairwise F (zeroed < 0.5, float16) computed with the exact metric kernel of src/curve_pq.py,
  n_gt, est_ngt, seeds.
Metric code in src/curve_pq.py is only imported (never modified).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.run_bakeoff import _parse_zone as _bb_parse_zone  # noqa: E402
from src.curve_pq import (  # noqa: E402
    MAX_NEIGHBOUR_PAIRS, PAIR_F_MIN, TAU, WINDOW, _Parts, _pair_f, _parse_curves, _parse_zone, _prepare, _sample,
)
from src.window_query_segmenter import plan_scoring_windows  # noqa: E402

H2 = 864
STRIDE = 2.0
INACT = 65535
MAX_S2C = 40
from scripts.train_denseflux_fusion_ranker import SEED  # noqa: E402
DATA_ROOT = "/home/adamp/rogii_data"


# --------------------------------------------------------------------------- metric helpers
def f_matrix(G: list, P: list) -> np.ndarray:
    """(n_p, n_g) pair-F exactly as src.curve_pq._match (zeroed below PAIR_F_MIN)."""
    n_g, n_p = len(G), len(P)
    if n_g == 0 or n_p == 0:
        return np.zeros((n_p, n_g), dtype=np.float32)
    gl = np.array([len(c.pts) for c in G])
    pl = np.array([len(c.pts) for c in P])
    tg = cKDTree(np.concatenate([c.pts for c in G]), balanced_tree=False, compact_nodes=False)
    tp = cKDTree(np.concatenate([c.pts for c in P]), balanced_tree=False, compact_nodes=False)
    reach = TAU + 1e-9
    if tp.count_neighbors(tg, reach) > MAX_NEIGHBOUR_PAIRS:
        F = np.zeros((n_p, n_g))
        for i in range(n_p):
            for j in range(n_g):
                f = _pair_f(P[i], G[j])
                F[i, j] = f if f >= PAIR_F_MIN else 0.0
        return F.astype(np.float32)
    g_of = np.repeat(np.arange(n_g), gl)
    p_of = np.repeat(np.arange(n_p), pl)
    m = tp.sparse_distance_matrix(tg, reach, output_type="ndarray")
    i, j = m["i"], m["j"]
    u = np.unique(i * n_g + g_of[j])
    prec = np.bincount(p_of[u // n_g] * n_g + u % n_g, minlength=n_p * n_g).reshape(n_p, n_g) / pl[:, None]
    u = np.unique(j * n_p + p_of[i])
    rec = np.bincount(g_of[u // n_p] * n_p + u % n_p, minlength=n_p * n_g).reshape(n_g, n_p).T / gl[None, :]
    tot = prec + rec
    F = np.where(tot > 0, 2 * prec * rec / np.where(tot > 0, tot, 1.0), 0.0)
    F[F < PAIR_F_MIN] = 0.0
    return F.astype(np.float32)


def pq_from_F(F: np.ndarray, sel: list[int], n_g: int) -> float:
    """Window PQ of selected pool members (identical to curve_pq._assign value)."""
    if n_g == 0:
        return 0.0
    if not sel:
        return 0.0
    sub = F[sel].astype(np.float64)
    r, c = linear_sum_assignment(-sub)
    ok = sub[r, c] >= PAIR_F_MIN
    return float(sub[r, c][ok].sum() / (0.5 * (n_g + len(sel))))


def oracle_pq(F: np.ndarray, n_g: int, idx: list[int] | None = None) -> tuple[float, list[int]]:
    """Hungarian-optimal subset PQ: max-sum matching, then drop weakest pairs while PQ improves."""
    if n_g == 0:
        return 0.0, []
    ids = list(range(F.shape[0])) if idx is None else list(idx)
    if not ids:
        return 0.0, []
    sub = F[ids].astype(np.float64)
    r, c = linear_sum_assignment(-sub)
    ok = sub[r, c] >= PAIR_F_MIN
    pairs = sorted([(float(sub[a, b]), ids[a]) for a, b, o in zip(r, c, ok) if o])
    if not pairs:
        return 0.0, []
    tot = sum(f for f, _ in pairs)
    m = len(pairs)
    best = tot / (0.5 * (n_g + m))
    while m > 1:
        f0 = pairs[0][0]
        nv = (tot - f0) / (0.5 * (n_g + m - 1))
        if nv > best:
            best, tot, m = nv, tot - f0, m - 1
            pairs.pop(0)
        else:
            break
    return float(best), [i for _, i in pairs]


# --------------------------------------------------------------------------- raster helpers
def rasterize_parts(parts: list[np.ndarray], yctx0: int) -> np.ndarray:
    """-> uint16 (H2,) of x*8 per stride-2 row (65535 = inactive)."""
    acc = np.zeros(H2, dtype=np.float64)
    cnt = np.zeros(H2, dtype=np.int32)
    for p in parts:
        a = np.asarray(p, dtype=np.float64)
        if len(a) < 2:
            continue
        s = _sample(a)
        r = np.rint((s[:, 1] - yctx0) / STRIDE).astype(np.int64)
        v = (r >= 0) & (r < H2)
        np.add.at(acc, r[v], s[v, 0])
        np.add.at(cnt, r[v], 1)
    out = np.full(H2, INACT, dtype=np.uint16)
    m = cnt > 0
    out[m] = np.clip(np.rint(acc[m] / cnt[m] * 8.0), 0, INACT - 1).astype(np.uint16)
    return out


def s2c_parts(x_px: np.ndarray, pres: np.ndarray, yctx0: int, y0: float, y1: float, thr: float = 0.35,
              jump: float = 40.0, min_rows: int = 8) -> list[np.ndarray]:
    parts: list[list[list[float]]] = []
    cur: list[list[float]] = []
    prev = None
    for r in range(len(x_px)):
        y = r * STRIDE + yctx0
        if pres[r] < thr or y < y0 or y > y1:
            if len(cur) >= min_rows:
                parts.append(cur)
            cur, prev = [], None
            continue
        x = float(x_px[r])
        if prev is not None and abs(x - prev) > jump:
            if len(cur) >= min_rows:
                parts.append(cur)
            cur = [[x, y]]
        else:
            cur.append([x, y])
        prev = x
    if len(cur) >= min_rows:
        parts.append(cur)
    return [np.asarray(p, dtype=np.float32) for p in parts]


def clip_parts(parts: list[np.ndarray], y0: float, y1: float) -> list[np.ndarray]:
    out = []
    for p in parts:
        a = np.asarray(p, dtype=np.float32)
        if len(a) < 2:
            continue
        m = (a[:, 1] >= y0) & (a[:, 1] <= y1)
        if m.sum() >= 2:
            out.append(a[m])
    return out


def _agree_f1(xa: np.ndarray, aa: np.ndarray, xb: np.ndarray, ab: np.ndarray) -> float:
    na, nb = int(aa.sum()), int(ab.sum())
    if na == 0 or nb == 0:
        return 0.0
    both = aa & ab
    tp = int((both & (np.abs(xa - xb) <= 4.0)).sum())
    return 2.0 * tp / float(na + nb)


# --------------------------------------------------------------------------- per-well builder
def build_well(job: dict[str, Any]) -> tuple[str, int]:
    wid = job["wid"]
    dst = Path(job["out"])
    if dst.is_file():
        return wid, -1
    img_p = Path(job["img"])
    with Image.open(img_p) as im:
        w, h = im.size
        mode = str(im.mode)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    zone = _parse_zone(job["zone"])
    gt = _parse_curves(job["curves"], ValueError, f"gt_{wid}")
    G_all = _Parts(gt)
    z_arr = _bb_parse_zone(job["zone"], w, h)
    plan = plan_scoring_windows(h, z_arr, window_h=1600, context=64)
    k_of_wi: dict[int, Any] = {int(wi): win for wi, win in enumerate(plan)}

    c1 = pickle.loads(Path(job["c1"]).read_bytes()) if job.get("c1") else {"wins": {}}
    s2c_clusters: dict[int, list] = {}
    s2c_seeds: dict[int, list] = {}
    if job.get("s2c") and Path(job["s2c"]).is_file():
        so = pickle.loads(Path(job["s2c"]).read_bytes())
        if "clusters" in so:
            s2c_clusters, s2c_seeds = so["clusters"], so.get("seeds", {})
        else:
            s2c_clusters = so
    s2c_by_k = {int(win.y_score0 // WINDOW): (wi, win) for wi, win in k_of_wi.items()}

    ya_min = math.floor(float(zone[:, 1].min()) / WINDOW) * WINDOW
    yb_max = float(zone[:, 3].max())
    wins_out: dict[int, Any] = {}
    for ya in np.arange(ya_min, yb_max, WINDOW):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        Gw = G_all.window(zc)
        if not Gw:
            continue
        k = int(ya // WINDOW)
        y0, y1 = float(ya), float(ya + WINDOW)
        yctx0 = int(max(0, ya - 64))
        cands: list[dict[str, Any]] = []
        P_prep: list[Any] = []
        pw = c1["wins"].get(k)
        est_ngt = float(pw["est_ngt"]) if pw else 0.0
        # ---- C1
        if pw:
            for c in pw["cands"]:
                parts = clip_parts(c["parts"], y0, y1)
                if not parts:
                    continue
                pc = _prepare(parts, zc)
                if pc is None:
                    continue
                cands.append({"src": 1, "parts": parts, "ann": c["r2"], "f1": c["r1"], "cycle_consistency": 1.0,
                              "cluster_size": 1, "seed_y_span": 0.0, "pass_id": 0, "is_c1": 1, "best_c1_f1": 1.0,
                              "a1_sel": int(c["a1_sel"]), "c1_rank": int(c["rank_r2"])})
                P_prep.append(pc)
        n_c1 = len(cands)
        # ---- S2C
        if k in s2c_by_k:
            wi, win = s2c_by_k[k]
            cl = list(s2c_clusters.get(wi, []))
            cl.sort(key=lambda c: -float(c["ann"]) * float(c["f1"]))
            for c in cl[:MAX_S2C]:
                parts = s2c_parts(np.asarray(c["x_px"], dtype=np.float32), np.asarray(c["pres_prob"], dtype=np.float32),
                                  win.y_ctx0, y0, y1)
                if not parts:
                    continue
                pc = _prepare(parts, zc)
                if pc is None:
                    continue
                cands.append({"src": 0, "parts": parts, "ann": float(c["ann"]), "f1": float(c["f1"]),
                              "cycle_consistency": float(c["cycle_consistency"]), "cluster_size": int(c["cluster_size"]),
                              "seed_y_span": float(c["seed_y_span"]), "pass_id": int(c["pass_id"]), "is_c1": 0,
                              "best_c1_f1": 0.0, "a1_sel": 0, "c1_rank": -1})
                P_prep.append(pc)
        if cands:
            crop = rgb[yctx0 : min(h, int(y1) + 64)].mean(axis=2).astype(np.float32)
            ink = 1.0 - crop / 255.0
            for c in cands:
                xr = rasterize_parts(c["parts"], yctx0)
                act = xr != INACT
                xf = xr.astype(np.float32) / 8.0
                c["x_u16"] = xr
                ir = np.zeros(H2, dtype=np.float16)
                rows = np.nonzero(act)[0]
                if len(rows):
                    ys = np.clip(np.rint(rows * STRIDE).astype(int), 0, ink.shape[0] - 1)
                    xs = np.clip(np.rint(xf[rows]).astype(int), 0, ink.shape[1] - 1)
                    ir[rows] = ink[ys, xs]
                c["ink_row"] = ir
                r_top = int((y0 - yctx0) / STRIDE)
                r_bot = int((y1 - yctx0) / STRIDE)
                c["cont_top"] = float(act[max(0, r_top) : r_top + 6].any())
                c["cont_bot"] = float(act[max(0, r_bot - 6) : r_bot + 1].any())
            # best_c1_f1 for S2C cands
            c1_idx = [i for i, c in enumerate(cands) if c["is_c1"]]
            for c in cands:
                if c["is_c1"] or not c1_idx:
                    continue
                xa = c["x_u16"].astype(np.float32) / 8.0
                aa = c["x_u16"] != INACT
                c["best_c1_f1"] = max(
                    _agree_f1(xa, aa, cands[i]["x_u16"].astype(np.float32) / 8.0, cands[i]["x_u16"] != INACT) for i in c1_idx
                )
        F = f_matrix(Gw, P_prep) if cands else np.zeros((0, len(Gw)), dtype=np.float32)
        seeds = []
        if k in s2c_by_k:
            seeds = [(float(a), float(b), float(c_), float(d), int(e)) for a, b, c_, d, e in s2c_seeds.get(s2c_by_k[k][0], [])]
        wins_out[k] = {"y0": y0, "y1": y1, "yctx0": yctx0, "n_gt": len(Gw), "est_ngt": est_ngt, "n_c1": n_c1,
                       "cands": cands, "F": F.astype(np.float16), "seeds": seeds}
    obj = {"wid": wid, "mode": mode, "W": int(w), "H": int(h), "wins": wins_out, "c1_mode": c1.get("mode", mode)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    tmp.write_bytes(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(tmp, dst)
    del rgb
    gc.collect()
    return wid, len(wins_out)


def _wells(split: str, only_with_c1: Path | None) -> pd.DataFrame:
    if split == "dev280":
        b12 = pd.read_csv(Path(DATA_ROOT) / "train_curves_b12.csv", dtype={"id": str})
        _a, _b, dev, hold = p4b.split_b12_cohorts(b12, seed=SEED)
        assert set(dev["id"].astype(str)).isdisjoint(set(hold["id"].astype(str)))
        return dev
    b11 = pd.read_csv(Path(DATA_ROOT) / "train_curves_b11.csv", dtype={"id": str})
    ids = {p.stem for p in (only_with_c1).glob("*.pkl")} if only_with_c1 else set(b11["id"])
    return b11[b11["id"].isin(ids)].reset_index(drop=True)


def build_split(split: str, dagger: Path, s2c_dir: Path, out_dir: Path, workers: int, max_wells: int = 0) -> None:
    c1_dir = dagger / "c1_pool" / split
    df = _wells(split, c1_dir if split == "b11" else None)
    img_dir = Path(DATA_ROOT) / ("train_images_b12" if split == "dev280" else "train_images_b11")
    jobs = []
    for r in df.itertuples(index=False):
        wid = str(r.id)
        jobs.append({"wid": wid, "img": str(img_dir / f"{wid}.tif"), "zone": r.zone, "curves": r.curves,
                     "c1": str(c1_dir / f"{wid}.pkl") if (c1_dir / f"{wid}.pkl").is_file() else "",
                     "s2c": str(s2c_dir / split / f"{wid}.pkl"), "out": str(out_dir / split / f"{wid}.pkl")})
    if max_wells:
        jobs = jobs[:max_wells]
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=10) as pool:
        for i, (wid, n) in enumerate(pool.imap_unordered(build_well, jobs), 1):
            if i % 20 == 0 or i == len(jobs):
                print(f"  [{split}] pool {i}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--dagger", default="/mnt/e/rogii_cache/s2c_full_cache/dagger_v1")
    ap.add_argument("--s2c-dir", default="/mnt/e/rogii_cache/s2c_full_cache")
    ap.add_argument("--out-name", default="pool_old")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-wells", type=int, default=0)
    a = ap.parse_args()
    build_split(a.split, Path(a.dagger), Path(a.s2c_dir), Path(a.dagger) / a.out_name, a.workers, a.max_wells)


if __name__ == "__main__":
    main()
