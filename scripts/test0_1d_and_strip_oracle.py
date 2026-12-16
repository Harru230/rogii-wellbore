"""TEST 0 (Fast Parallel CPU): Exact 1D x(y) Ceiling & Vertical Strip Split Oracle Loss on `b12-dev280` (`gt >= 6`)."""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.train_denseflux_fusion_ranker import SEED, _load_fast_metric  # noqa: E402
from src.curve_pq import PAIR_F_MIN, WINDOW, _Parts, _match, _pair_f, _parse_curves, _parse_zone, _prepare  # noqa: E402


def _curve_parts_to_1d_xy_fast(parts: list[np.ndarray], *, stride_y: int = 1, keep_gaps: bool = True) -> list[Any]:
    """Fast vectorized conversion of one GT curve to at most 1 `x(y)` per row `y` (step `stride_y`)."""
    ys_list = []
    xs_list = []
    s = int(stride_y)
    for seg in parts:
        arr = np.asarray(seg, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 2:
            continue
        x0, y0 = arr[:-1, 0], arr[:-1, 1]
        x1, y1 = arr[1:, 0], arr[1:, 1]
        for i in range(len(x0)):
            ya, yb = float(y0[i]), float(y1[i])
            xa, xb = float(x0[i]), float(x1[i])
            lo_y = int(math.ceil(min(ya, yb) / s)) * s
            hi_y = int(math.floor(max(ya, yb) / s)) * s
            if hi_y >= lo_y and abs(yb - ya) > 1e-6:
                ry = np.arange(lo_y, hi_y + 1, s, dtype=np.int64)
                t = (ry.astype(np.float64) - ya) / (yb - ya)
                rx = xa + t * (xb - xa)
                ys_list.append(ry)
                xs_list.append(rx)
            else:
                ry = np.array([int(round(ya / s)) * s, int(round(yb / s)) * s], dtype=np.int64)
                rx = np.array([xa, xb], dtype=np.float64)
                ys_list.append(ry)
                xs_list.append(rx)
    if not ys_list:
        return []
    all_y = np.concatenate(ys_list)
    all_x = np.concatenate(xs_list)
    order = np.argsort(all_y, kind="mergesort")
    sy = all_y[order]
    sx = all_x[order]
    uniq_y, start_idx, counts = np.unique(sy, return_index=True, return_counts=True)
    if len(uniq_y) < 2:
        return []
    # Single x per row: median for multi-x rows (fast vectorized for count==1!)
    med_x = sx[start_idx].copy()
    multi = np.nonzero(counts > 1)[0]
    for mi in multi.tolist():
        a = int(start_idx[mi])
        b = a + int(counts[mi])
        med_x[mi] = float(np.median(sx[a:b]))

    # Keep only breakpoints / every stride row (connect consecutive points; split on gaps > 2*s if keep_gaps)
    if keep_gaps:
        gaps = np.where(np.diff(uniq_y) > (s * 2))[0] + 1
        runs_y = np.split(uniq_y, gaps)
        runs_x = np.split(med_x, gaps)
    else:
        runs_y = [uniq_y]
        runs_x = [med_x]

    out: list[Any] = []
    for ry_r, rx_r in zip(runs_y, runs_x):
        if len(ry_r) < 2:
            continue
        # Subsample collinear/smooth interior? No, keep every 2px step if s==1? Wait: exact 1px row connects every row cleanly!
        # Round to 1 decimal for compact JSON
        pts = np.column_stack([np.round(rx_r, 1), ry_r.astype(np.float64)]).tolist()
        if out:
            out.append(None)
        out.extend(pts)
    return out


def _curve_has_wrap(pts: np.ndarray, W: int) -> bool:
    if len(pts) < 2:
        return False
    dx = np.abs(np.diff(pts[:, 0]))
    dy = np.abs(np.diff(pts[:, 1]))
    return bool(np.any((dx >= max(150.0, 0.25 * W)) & (dy <= 40.0)))


def _part1_well_worker(job: tuple[str, str, str, int, int, bool]) -> tuple[str, str, dict[str, list[float]]]:
    wid, curves_json, zone_json, W, stride_y, keep_gaps = job
    gt_parsed = _parse_curves(curves_json, ValueError, f"gt_{wid}")
    pr_curves = []
    for parts in gt_parsed:
        c1d = _curve_parts_to_1d_xy_fast(parts, stride_y=stride_y, keep_gaps=keep_gaps)
        if c1d:
            pr_curves.append(c1d)
    pr_json = json.dumps(pr_curves, separators=(",", ":"))
    pr_parsed = _parse_curves(pr_json, ValueError, f"pr_{wid}")
    zone = _parse_zone(zone_json)
    G_all, P_all = _Parts(gt_parsed), _Parts(pr_parsed)
    ya_min = math.floor(float(zone[:, 1].min()) / float(WINDOW)) * WINDOW
    yb_max = float(zone[:, 3].max())
    bk: dict[str, list[float]] = {"g12": [], "g35": [], "g6p": [], "g6p_wrap": [], "g6p_nowrap": []}
    for ya in np.arange(ya_min, yb_max, WINDOW):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        P = P_all.window(zc)
        pq_w = float(_match(G, P)[0])
        ng = len(G)
        if ng <= 2:
            bk["g12"].append(pq_w)
        elif ng <= 5:
            bk["g35"].append(pq_w)
        else:
            bk["g6p"].append(pq_w)
            if any(_curve_has_wrap(np.asarray(g.pts, dtype=np.float64), W) for g in G):
                bk["g6p_wrap"].append(pq_w)
            else:
                bk["g6p_nowrap"].append(pq_w)
    return wid, pr_json, bk


def _clip_curve_to_x_strip(parts: list[np.ndarray], x0: float, x1: float) -> list[np.ndarray]:
    clipped: list[np.ndarray] = []
    for seg in parts:
        arr = np.asarray(seg, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 2:
            continue
        cur: list[list[float]] = []
        for i in range(len(arr) - 1):
            ax, ay = float(arr[i, 0]), float(arr[i, 1])
            bx, by = float(arr[i + 1, 0]), float(arr[i + 1, 1])
            dx = bx - ax
            t0, t1 = 0.0, 1.0
            ok = True
            if abs(dx) < 1e-9:
                if ax < x0 or ax > x1:
                    ok = False
            else:
                tx0 = (x0 - ax) / dx
                tx1 = (x1 - ax) / dx
                lo, hi = (tx0, tx1) if tx0 <= tx1 else (tx1, tx0)
                t0 = max(t0, lo)
                t1 = min(t1, hi)
                if t0 > t1:
                    ok = False
            if not ok:
                if len(cur) >= 2:
                    clipped.append(np.asarray(cur, dtype=np.float64))
                cur = []
                continue
            p0 = [ax + t0 * dx, ay + t0 * (by - ay)]
            p1 = [ax + t1 * dx, ay + t1 * (by - ay)]
            if not cur:
                cur.append(p0)
            elif abs(cur[-1][0] - p0[0]) > 1e-4 or abs(cur[-1][1] - p0[1]) > 1e-4:
                if len(cur) >= 2:
                    clipped.append(np.asarray(cur, dtype=np.float64))
                cur = [p0]
            if abs(cur[-1][0] - p1[0]) > 1e-4 or abs(cur[-1][1] - p1[1]) > 1e-4:
                cur.append(p1)
            if t1 < 1.0 - 1e-9:
                if len(cur) >= 2:
                    clipped.append(np.asarray(cur, dtype=np.float64))
                cur = []
        if len(cur) >= 2:
            clipped.append(np.asarray(cur, dtype=np.float64))
    return clipped


def _make_x_strips(W: int, strip_w: int, overlap: int) -> list[tuple[float, float]]:
    if W <= strip_w:
        return [(0.0, float(W))]
    step = max(1, int(strip_w) - int(overlap))
    strips: list[tuple[float, float]] = []
    x = 0
    while True:
        x1 = min(W, x + strip_w)
        x0 = max(0, x1 - strip_w)
        strips.append((float(x0), float(x1)))
        if x1 >= W:
            break
        x += step
    return strips


def _part2_well_worker(job: tuple[str, str, str, int, list[tuple[str, int, int]]]) -> dict[str, Any]:
    wid, curves_json, zone_json, W, strip_cfgs = job
    gt_p = _parse_curves(curves_json, ValueError, f"gt_{wid}")
    zone = _parse_zone(zone_json)
    G_all = _Parts(gt_p)
    ya_min = math.floor(float(zone[:, 1].min()) / float(WINDOW)) * WINDOW
    yb_max = float(zone[:, 3].max())

    # Collect gt>=6 windows in this wide well (subsample every 3rd window if well has >18 gt>=6 windows)
    win_list = []
    for ya in np.arange(ya_min, yb_max, WINDOW):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if len(G) >= 6:
            win_list.append((zc, G))
    if not win_list:
        return {"n_tot": 0, "n_eval": 0, "W": W, "per_cfg": {}}

    n_tot = len(win_list)
    if n_tot > 12:
        idx = np.linspace(0, n_tot - 1, 12, dtype=int)
        eval_wins = [win_list[int(i)] for i in idx]
    else:
        eval_wins = win_list

    per_cfg: dict[str, dict[str, Any]] = {}
    for cname, sw, ov in strip_cfgs:
        strips = _make_x_strips(W, sw, ov)
        pqs = []
        n_c = n_fit = n_lost = n_w = n_wl = 0
        for zc, G in eval_wins:
            n_gt = len(G)
            best_f = np.zeros(n_gt, dtype=np.float64)
            for gi, g_obj in enumerate(G):
                n_c += 1
                pts = np.asarray(g_obj.pts, dtype=np.float64)
                if len(pts) < 2:
                    continue
                d_step = np.hypot(*np.diff(pts, axis=0).T)
                breaks = np.where(d_step > 8.0)[0] + 1
                raw_parts = [p for p in np.split(pts, breaks) if len(p) >= 2]
                xmin, xmax = float(pts[:, 0].min()), float(pts[:, 0].max())
                is_wrap = any((xmax - xmin) >= max(200.0, 0.30 * W) and _curve_has_wrap(p, W) for p in raw_parts)
                if is_wrap:
                    n_w += 1
                if any((xmin >= x0 - 1e-3 and xmax <= x1 + 1e-3) for x0, x1 in strips):
                    n_fit += 1
                    best_f[gi] = 1.0
                    continue
                bf = 0.0
                for x0, x1 in strips:
                    cp = _clip_curve_to_x_strip(raw_parts, x0, x1)
                    if not cp:
                        continue
                    c_prep = _prepare(cp, zc)
                    if c_prep is None:
                        continue
                    fv = float(_pair_f(c_prep, g_obj))
                    if fv > bf:
                        bf = fv
                if bf >= PAIR_F_MIN:
                    best_f[gi] = bf
                else:
                    n_lost += 1
                    if is_wrap:
                        n_wl += 1
            m_f = best_f[best_f >= PAIR_F_MIN]
            pq = float(m_f.sum()) / (0.5 * (float(n_gt) + float(len(m_f)))) if len(m_f) > 0 else 0.0
            pqs.append(pq)
        per_cfg[cname] = {"pqs": pqs, "n_c": n_c, "n_fit": n_fit, "n_lost": n_lost, "n_w": n_w, "n_wl": n_wl}
    return {"n_tot": n_tot, "n_eval": len(eval_wins), "W": W, "per_cfg": per_cfg}


def main() -> None:
    t0 = time.time()
    data_root = "/home/adamp/rogii_data"
    out_dir = Path("/mnt/e/rogii_cache/test0_gate")
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_mod = _load_fast_metric(data_root)
    b12_csv = p4b.find("train_curves_b12.csv", data_root)
    b12_img = p4b.find("train_images_b12", data_root)

    df12_all = pd.read_csv(b12_csv, dtype={"id": str})
    df12_all["Usage"] = "Public"
    _s80, _f200, dev280, holdout135 = p4b.split_b12_cohorts(df12_all, seed=SEED)
    assert len(holdout135) == 135
    assert set(dev280["id"]).isdisjoint(set(holdout135["id"])), "holdout135 leak!"

    dev_wids = [str(w) for w in dev280["id"]]
    w_by_wid: dict[str, int] = {}
    for wid in dev_wids:
        with Image.open(os.path.join(b12_img, f"{wid}.tif")) as im:
            w_by_wid[wid] = int(im.size[0])

    print("=== TEST 0 Part 1: 1D x(y) Representation Ceiling on b12-dev280 (280 wells, 4 CPU workers) ===", flush=True)
    part1_results: dict[str, Any] = {}
    configs_1d = [
        ("1D_stride1_keepgaps", 1, True),
        ("1D_stride1_connected_all", 1, False),
        ("1D_stride2_keepgaps", 2, True),
        ("1D_stride2_connected_all", 2, False),
    ]
    rows_basic = [(str(r.id), r.curves, r.zone, w_by_wid[str(r.id)]) for r in dev280.itertuples(index=False)]

    with mp.get_context("spawn").Pool(processes=4) as pool:
        for name, sy, kg in configs_1d:
            ts = time.time()
            jobs = [(wid, cj, zj, W, sy, kg) for wid, cj, zj, W in rows_basic]
            pred_map: dict[str, str] = {}
            agg: dict[str, list[float]] = {"g12": [], "g35": [], "g6p": [], "g6p_wrap": [], "g6p_nowrap": []}
            for wid, pr_json, bk in pool.imap_unordered(_part1_well_worker, jobs, chunksize=4):
                pred_map[wid] = pr_json
                for k, v in bk.items():
                    agg[k].extend(v)
            sub = pd.DataFrame({"id": dev_wids, "curves": [pred_map[w] for w in dev_wids]})
            det = metric_mod.score_per_well(dev280, sub, "id", details=True, n_jobs=4)
            pw = {str(k): float(v[0]) for k, v in det.items() if v is not None}
            res = {
                "overall_well_pq": round(float(np.mean(list(pw.values()))), 4),
                "gt_1_2_pq": round(float(np.mean(agg["g12"])), 4) if agg["g12"] else None,
                "gt_3_5_pq": round(float(np.mean(agg["g35"])), 4) if agg["g35"] else None,
                "gt_6p_pq": round(float(np.mean(agg["g6p"])), 4) if agg["g6p"] else None,
                "gt_6p_n_win": len(agg["g6p"]),
                "gt_6p_wrap_n": len(agg["g6p_wrap"]),
                "gt_6p_wrap_pq": round(float(np.mean(agg["g6p_wrap"])), 4) if agg["g6p_wrap"] else None,
                "gt_6p_nowrap_n": len(agg["g6p_nowrap"]),
                "gt_6p_nowrap_pq": round(float(np.mean(agg["g6p_nowrap"])), 4) if agg["g6p_nowrap"] else None,
                "sec": round(time.time() - ts, 1),
            }
            part1_results[name] = res
            print(
                f"  {name:26s} | well_PQ={res['overall_well_pq']:.4f} | g12={res['gt_1_2_pq']:.4f} "
                f"| g35={res['gt_3_5_pq']:.4f} | gt>=6={res['gt_6p_pq']:.4f} "
                f"(wrap[{res['gt_6p_wrap_n']}]={res['gt_6p_wrap_pq']} | nowrap[{res['gt_6p_nowrap_n']}]={res['gt_6p_nowrap_pq']}) ({res['sec']}s)",
                flush=True,
            )

        print("\n=== TEST 0 Part 2: Vertical Strip Split Oracle Loss on Wide Logs (`W > 1280`, `gt >= 6`) ===", flush=True)
        strip_cfgs = [
            ("W768_ov64", 768, 64),
            ("W896_ov64", 896, 64),
            ("W1024_ov64", 1024, 64),
            ("W1024_ov128", 1024, 128),
        ]
        wide_jobs = [(wid, cj, zj, W, strip_cfgs) for wid, cj, zj, W in rows_basic if W > 1280]
        ts2 = time.time()
        tot_wide_wins = 0
        eval_wide_wins = 0
        acc_cfg: dict[str, dict[str, Any]] = {
            c[0]: {"all_pqs": [], "w1700_pqs": [], "n_c": 0, "n_fit": 0, "n_lost": 0, "n_w": 0, "n_wl": 0}
            for c in strip_cfgs
        }
        for out_w in pool.imap_unordered(_part2_well_worker, wide_jobs, chunksize=4):
            tot_wide_wins += out_w["n_tot"]
            eval_wide_wins += out_w["n_eval"]
            W_w = out_w["W"]
            for cname, d in out_w["per_cfg"].items():
                a = acc_cfg[cname]
                a["all_pqs"].extend(d["pqs"])
                if 1650 <= W_w <= 1750:
                    a["w1700_pqs"].extend(d["pqs"])
                a["n_c"] += d["n_c"]
                a["n_fit"] += d["n_fit"]
                a["n_lost"] += d["n_lost"]
                a["n_w"] += d["n_w"]
                a["n_wl"] += d["n_wl"]

    part2_results: dict[str, Any] = {
        "n_wide_wells": len(wide_jobs),
        "n_wide_gt6_total": tot_wide_wins,
        "n_eval_sampled": eval_wide_wins,
        "elapsed_s": round(time.time() - ts2, 1),
        "configs": {},
    }
    for cname, _sw, _ov in strip_cfgs:
        a = acc_cfg[cname]
        pq_all = float(np.mean(a["all_pqs"])) if a["all_pqs"] else 0.0
        pq_17 = float(np.mean(a["w1700_pqs"])) if a["w1700_pqs"] else 0.0
        res2 = {
            "oracle_pq_wide_gt6": round(pq_all, 4),
            "oracle_loss_wide_gt6": round(1.0 - pq_all, 4),
            "oracle_pq_W1700_gt6": round(pq_17, 4),
            "oracle_loss_W1700_gt6": round(1.0 - pq_17, 4),
            "n_W1700_wins": len(a["w1700_pqs"]),
            "frac_curves_fit_1_strip": round(a["n_fit"] / max(1, a["n_c"]), 4),
            "frac_curves_cross_boundary": round(1.0 - a["n_fit"] / max(1, a["n_c"]), 4),
            "frac_curves_lost_F_lt_05": round(a["n_lost"] / max(1, a["n_c"]), 4),
            "wrap_curves_lost_rate": round(a["n_wl"] / max(1, a["n_w"]), 4) if a["n_w"] else 0.0,
        }
        part2_results["configs"][cname] = res2
        print(
            f"  {cname:14s} | Wide gt>=6 Oracle={res2['oracle_pq_wide_gt6']:.4f} (loss={res2['oracle_loss_wide_gt6']:.4f}) "
            f"| W~1700[{res2['n_W1700_wins']}] Oracle={res2['oracle_pq_W1700_gt6']:.4f} (loss={res2['oracle_loss_W1700_gt6']:.4f}) "
            f"| cross_bnd={res2['frac_curves_cross_boundary']*100:.1f}% | lost(F<0.5)={res2['frac_curves_lost_F_lt_05']*100:.1f}%",
            flush=True,
        )

    out_p = out_dir / "test0_report.json"
    out_p.write_text(
        json.dumps({"part1_1d_xy_ceiling": part1_results, "part2_vertical_strip_oracle": part2_results, "elapsed_s": round(time.time() - t0, 1)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved TEST 0 report -> {out_p} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
