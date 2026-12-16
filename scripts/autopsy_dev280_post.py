"""Post-Autopsy Step 1: Test-mode-weighted dev280 PQ, Mode x Crowding well/window counts, & 10,000-draw bootstrap.

Runs strictly on CPU (~1-2 min) using cached `dev280_cache/*.pkl` + `denseflux_fusion_models.pkl`
and official native Rust `metric.py`.
"""
from __future__ import annotations

import gc
import glob
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import Counter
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
from scripts.train_denseflux_fusion_ranker import (  # noqa: E402
    _filter_records_for_stage,
    _load_fast_metric,
    _load_zpkl,
    _predict_pack_well_records,
)
from src.curve_pq import WINDOW, _Parts, _parse_curves, _parse_zone  # noqa: E402
from src.denseflux_fusion import DF_ALT_TAG, DF_MAIN_TAG, DF_TWIN_TAG  # noqa: E402
from src.phase4_linker_ranker import extract_window_candidates  # noqa: E402
from src.phase5_streams import union_tracks  # noqa: E402

STAGE_DEFS = [
    ("S1_P4B5_wise50", False, frozenset({"mcf_k2", "c4b_c10", "c4b_ens"})),
    ("S4_Fusion_DF_C4b", True, frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG, "c4b_c10", "c4b_ens"})),
    ("S5_Fusion_Full6", True, frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG, "mcf_k2", "c4b_c10", "c4b_ens"})),
]

_CTX: dict[str, Any] = {}


def _init_w(models_pkl_path: str) -> None:
    with open(models_pkl_path, "rb") as f:
        _CTX["bundle"] = pickle.load(f)


def _pred_one(job: tuple[str, str]) -> tuple[str, str, int, int, dict[str, str]]:
    wid, pkl_str = job
    bundle = _CTX["bundle"]
    rec = _load_zpkl(Path(pkl_str))
    mode = str(rec.get("mode", "RGB"))
    H, W = int(rec["img_h"]), int(rec["img_w"])
    ep = bundle["linker"].predict_proba(rec["X_edge"]) if len(rec["X_edge"]) > 0 else np.zeros(0, dtype=np.float32)
    tr_k2 = p4b.solve_dag_mcf_tracks(
        rec["graph"], rec["cand_edges"], ep,
        tau_edge=float(bundle["tau_edge"]), enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0,
    )
    all_trs = union_tracks(rec["df_tracks"], tr_k2, rec["c10_tracks"], rec["ens_tracks"])
    win_cands_full = extract_window_candidates(list(all_trs), img_w=W, min_win_arc=50.0)
    wr_full = [
        {"well_id": wid, "k": int(k), "n_gt": 0, "cands": cands}
        for k, cands in sorted(win_cands_full.items())
        if cands
    ]
    preds: dict[str, str] = {}
    for st_name, use_df, allowed_tags in STAGE_DEFS:
        recs_w = _filter_records_for_stage(wr_full, allowed_tags, all_trs, use_df_features=use_df)
        st = bundle["stages"][st_name]
        preds[st_name] = _predict_pack_well_records(st["ranker"], recs_w, tuple(st["cfg"]), wid)
    del rec, tr_k2, all_trs, win_cands_full, wr_full
    gc.collect()
    return wid, mode, H, W, preds


def _scan_test_modes(data_root: str) -> dict[str, Any]:
    cnt: Counter[str] = Counter()
    mpxs: list[float] = []
    max_h = (0, 0, "")
    for sub in ("test_images_01", "test_images_02"):
        d = os.path.join(data_root, sub)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if not fn.endswith(".tif"):
                continue
            p = os.path.join(d, fn)
            with Image.open(p) as im:
                m = str(im.mode)
                w, h = im.size
            cnt[m] += 1
            mpxs.append((w * h) / 1e6)
            if h > max_h[0]:
                max_h = (h, w, Path(fn).stem)
    total = sum(cnt.values())
    fracs = {k: v / max(1, total) for k, v in cnt.items()}
    return {
        "total": total,
        "counts": dict(cnt),
        "fracs": {k: round(v, 5) for k, v in fracs.items()},
        "non_rgb_pct": round(100.0 * sum(v for k, v in cnt.items() if k not in ("RGB", "RGBA")) / max(1, total), 2),
        "mean_mpx": round(float(np.mean(mpxs)), 2) if mpxs else 0.0,
        "p90_mpx": round(float(np.percentile(mpxs, 90)), 2) if mpxs else 0.0,
        "max_h_well": {"wid": max_h[2], "H": max_h[0], "W": max_h[1]},
    }


def _find_old_p4b5_per_well() -> tuple[str | None, dict[str, float] | None]:
    """Search known paths for saved per-well dev280 scores of original P4B_5 (0.7960)."""
    candidates = []
    for base in ("/home/adamp/rogii", "/home/adamp/rogii_runs", "/mnt/e/rogii_cache"):
        if not os.path.isdir(base):
            continue
        for p in Path(base).rglob("*.json"):
            nm = p.name.lower()
            if any(k in nm for k in ("phase4b", "p4b", "dev280")):
                if "autopsy" in nm or "denseflux" in nm:
                    continue
                candidates.append(str(p))
    for p in sorted(candidates):
        try:
            d = json.loads(Path(p).read_text())
        except Exception:
            continue
        # Look for per-well dict of ~280 wells for P4B_5_full_union_rank2r
        if isinstance(d, dict):
            for k in ("P4B_5_full_union_rank2r", "per_well", "pw_pq"):
                v = d.get(k)
                if isinstance(v, dict) and len(v) >= 200:
                    return p, {str(wk): float(wv[0] if isinstance(wv, (list, tuple)) else wv) for wk, wv in v.items()}
    return None, None


def main() -> None:
    t0 = time.time()
    data_root = "/home/adamp/rogii_data"
    fusion_dir = Path("/mnt/e/rogii_cache/df_fusion_v1")
    dev_cache = fusion_dir / "dev280_cache"
    models_pkl = fusion_dir / "denseflux_fusion_models.pkl"
    out_json = fusion_dir / "dev280_post_stats.json"

    test_info = _scan_test_modes(data_root)
    print("=== 1. EXACT TEST SET TIFF MODES & SIZE (test_images_01 + 02) ===")
    print(json.dumps(test_info, indent=2), flush=True)

    p4b5_path, p4b5_pw = _find_old_p4b5_per_well()
    print(f"Old P4B_5 per-well JSON search: found={p4b5_path}", flush=True)

    metric_mod = _load_fast_metric(data_root)
    b12_csv = p4b.find("train_curves_b12.csv", data_root)
    df12_all = pd.read_csv(b12_csv, dtype={"id": str})
    df12_all["Usage"] = "Public"
    _, _, dev280, holdout135 = p4b.split_b12_cohorts(df12_all, seed=2026)
    assert set(dev280["id"]).isdisjoint(set(holdout135["id"]))
    dev_wids = [str(w) for w in dev280["id"]]

    # Fast parallel prediction over cached dev280 (~45s with 6 workers)
    jobs = [(wid, str(dev_cache / f"{wid}.pkl")) for wid in dev_wids]
    modes: dict[str, str] = {}
    dims: dict[str, tuple[int, int]] = {}
    preds_by_stage: dict[str, dict[str, str]] = {nm: {} for nm, _, _ in STAGE_DEFS}
    n_workers = min(6, max(1, os.cpu_count() or 1))
    with mp.get_context("spawn").Pool(processes=n_workers, initializer=_init_w, initargs=(str(models_pkl),), maxtasksperchild=12) as pool:
        for wid, m, H, W, pr in pool.imap_unordered(_pred_one, jobs):
            modes[wid] = m
            dims[wid] = (H, W)
            for nm in preds_by_stage:
                preds_by_stage[nm][wid] = pr[nm]

    # Official native Rust per-well scoring (~2s total!)
    pw_pq: dict[str, dict[str, float]] = {}
    for nm, _, _ in STAGE_DEFS:
        sub_df = pd.DataFrame({"id": dev_wids, "curves": [preds_by_stage[nm][w] for w in dev_wids]})
        det = metric_mod.score_per_well(dev280, sub_df, "id", details=True, n_jobs=min(8, os.cpu_count() or 1))
        pw_pq[nm] = {w: float(det[w][0]) for w in dev_wids if det.get(w) is not None}

    # Exact dev280 mode & crowding-bucket WELL + WINDOW counts
    well_bucket_counts: dict[str, dict[str, dict[str, int]]] = {}
    for r in dev280.itertuples(index=False):
        wid = str(r.id)
        m = modes[wid]
        gt_parsed = _parse_curves(r.curves, ValueError, f"gt_{wid}")
        zone = _parse_zone(r.zone)
        G_all = _Parts(gt_parsed)
        ya_min = math.floor(float(zone[:, 1].min()) / float(WINDOW)) * WINDOW
        yb_max = float(zone[:, 3].max())
        seen_b: set[str] = set()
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
            ng = len(G)
            bkt = "gt_1_2" if ng <= 2 else ("gt_3_5" if ng <= 5 else "gt_6p")
            well_bucket_counts.setdefault(m, {}).setdefault(bkt, {"n_wells": 0, "n_windows": 0})
            well_bucket_counts[m][bkt]["n_windows"] += 1
            seen_b.add(bkt)
        for bkt in seen_b:
            well_bucket_counts[m][bkt]["n_wells"] += 1

    # Test-mode-weighted dev280 PQ (reweighted to 37.6% non-RGB test shift!)
    t_cnt = test_info["counts"]
    t_tot = float(test_info["total"])
    dev_mode_cnt = Counter(modes.values())
    if t_tot > 0:
        w_scenarios = {
            "exact_test_dir": {
                "RGBA": t_cnt.get("RGBA", 0) / t_tot,
                "RGB": t_cnt.get("RGB", 0) / t_tot,
                "P": t_cnt.get("P", 0) / t_tot,
                "1": (t_cnt.get("1", 0) + t_cnt.get("L", 0)) / t_tot,
            }
        }
    else:
        # test_images_01/02 are on Kaggle only; use known 37.6% non-RGB (1-bit + P) / 62.4% RGB+RGBA test shift
        # Split RGB/RGBA proportionally to dev280 (222:22 -> 56.78% RGB, 5.62% RGBA)
        rgb_frac_in_color = dev_mode_cnt["RGB"] / float(dev_mode_cnt["RGB"] + dev_mode_cnt["RGBA"])
        rgba_frac_in_color = 1.0 - rgb_frac_in_color
        w_scenarios = {
            "test_37.6pct_nonRGB_50_50_P_1": {
                "RGBA": 0.624 * rgba_frac_in_color,
                "RGB": 0.624 * rgb_frac_in_color,
                "P": 0.376 * 0.50,
                "1": 0.376 * 0.50,
            },
            "test_37.6pct_nonRGB_heavy_1bit_75_25": {
                "RGBA": 0.624 * rgba_frac_in_color,
                "RGB": 0.624 * rgb_frac_in_color,
                "P": 0.376 * 0.25,
                "1": 0.376 * 0.75,
            },
            "test_37.6pct_nonRGB_heavy_P_75_25": {
                "RGBA": 0.624 * rgba_frac_in_color,
                "RGB": 0.624 * rgb_frac_in_color,
                "P": 0.376 * 0.75,
                "1": 0.376 * 0.25,
            },
        }
    w_test = next(iter(w_scenarios.values()))
    w_vec = np.asarray([w_test[modes[w]] / float(dev_mode_cnt[modes[w]]) for w in dev_wids], dtype=np.float64)
    w_vec /= w_vec.sum()

    rng = np.random.default_rng(2026)
    n_boot = 10_000
    n_w = len(dev_wids)
    boot_idx = rng.integers(0, n_w, size=(n_boot, n_w))

    print("\n=== 2. TEST-MODE-WEIGHTED dev280 PQ (37.6% NON-RGB SHIFT SCENARIOS) ===")
    print(f"  dev280 mode counts: {dict(dev_mode_cnt)} (non-RGB = {100.0*(dev_mode_cnt['P']+dev_mode_cnt['1'])/len(dev_wids):.1f}%)")
    tmw_report: dict[str, Any] = {}
    for sc_name, sc_w in w_scenarios.items():
        print(f"\n  --- Scenario: {sc_name} weights={ {k: round(v, 4) for k, v in sc_w.items()} } ---")
        sc_vec = np.asarray([sc_w[modes[w]] / float(dev_mode_cnt[modes[w]]) for w in dev_wids], dtype=np.float64)
        sc_vec /= sc_vec.sum()
        sc_out: dict[str, Any] = {}
        for nm, _, _ in STAGE_DEFS:
            arr = np.asarray([pw_pq[nm][w] for w in dev_wids], dtype=np.float64)
            unw = float(arr.mean())
            tmw = float((arr * sc_vec).sum())
            b_tmw = np.zeros(n_boot, dtype=np.float64)
            for m, wm in sc_w.items():
                if wm <= 0:
                    continue
                m_vals = np.asarray([pw_pq[nm][w] for w in dev_wids if modes[w] == m], dtype=np.float64)
                m_idx = rng.integers(0, len(m_vals), size=(n_boot, len(m_vals)))
                b_tmw += wm * m_vals[m_idx].mean(axis=1)
            lo, hi = np.percentile(b_tmw, [2.5, 97.5])
            sc_out[nm] = {
                "dev280_unweighted": round(unw, 4),
                "dev280_test_mode_weighted": round(tmw, 4),
                "tmw_delta_vs_unweighted": round(tmw - unw, 4),
                "tmw_ci95": [round(float(lo), 4), round(float(hi), 4)],
            }
            print(f"    {nm:<20}: unweighted={unw:.4f} -> weighted={tmw:.4f} ({tmw-unw:+.4f}, CI95=[{lo:.4f}, {hi:.4f}])")
        # Paired bootstrap S4 vs S5 and S4 vs S1 on this scenario
        b_s4_s5 = np.zeros(n_boot, dtype=np.float64)
        b_s4_s1 = np.zeros(n_boot, dtype=np.float64)
        for m, wm in sc_w.items():
            if wm <= 0:
                continue
            v1 = np.asarray([pw_pq["S1_P4B5_wise50"][w] for w in dev_wids if modes[w] == m], dtype=np.float64)
            v4 = np.asarray([pw_pq["S4_Fusion_DF_C4b"][w] for w in dev_wids if modes[w] == m], dtype=np.float64)
            v5 = np.asarray([pw_pq["S5_Fusion_Full6"][w] for w in dev_wids if modes[w] == m], dtype=np.float64)
            m_idx = rng.integers(0, len(v4), size=(n_boot, len(v4)))
            b_s4_s5 += wm * (v4[m_idx] - v5[m_idx]).mean(axis=1)
            b_s4_s1 += wm * (v4[m_idx] - v1[m_idx]).mean(axis=1)
        sc_out["paired_S4_minus_S5"] = {
            "delta": round(float(b_s4_s5.mean()), 4),
            "ci95": [round(float(np.percentile(b_s4_s5, 2.5)), 4), round(float(np.percentile(b_s4_s5, 97.5)), 4)],
            "p_gt_0": round(float((b_s4_s5 > 0).mean()), 4),
        }
        sc_out["paired_S4_minus_S1"] = {
            "delta": round(float(b_s4_s1.mean()), 4),
            "ci95": [round(float(np.percentile(b_s4_s1, 2.5)), 4), round(float(np.percentile(b_s4_s1, 97.5)), 4)],
            "p_gt_0": round(float((b_s4_s1 > 0).mean()), 4),
        }
        print(
            f"    [S4 - S5]: {sc_out['paired_S4_minus_S5']['delta']:+.4f} CI95={sc_out['paired_S4_minus_S5']['ci95']} P={sc_out['paired_S4_minus_S5']['p_gt_0']:.4f} | "
            f"[S4 - S1]: {sc_out['paired_S4_minus_S1']['delta']:+.4f} CI95={sc_out['paired_S4_minus_S1']['ci95']} P={sc_out['paired_S4_minus_S1']['p_gt_0']:.4f}"
        )
        tmw_report[sc_name] = sc_out
    b_diff_s4_s5 = np.zeros(1)

    # 3) Bootstrap vs P4B_5 (0.7960) & paired vs S1_P4B5_wise50 (0.7915)
    print("\n=== 3. 10,000-DRAW BOOTSTRAP vs P4B_5 (0.7960) & PAIRED vs S1_P4B5_wise50 ===")
    boot_rep: dict[str, Any] = {}
    arr_s1 = np.asarray([pw_pq["S1_P4B5_wise50"][w] for w in dev_wids], dtype=np.float64)
    for nm, _, _ in STAGE_DEFS:
        arr = np.asarray([pw_pq[nm][w] for w in dev_wids], dtype=np.float64)
        # Against scalar constant 0.7960 (or paired if p4b5_pw was found)
        if p4b5_pw is not None and all(w in p4b5_pw for w in dev_wids):
            ref = np.asarray([p4b5_pw[w] for w in dev_wids], dtype=np.float64)
            d_boot = (arr - ref)[boot_idx].mean(axis=1)
            kind = "paired_per_well"
        else:
            d_boot = arr[boot_idx].mean(axis=1) - 0.7960
            kind = "one_sample_vs_0.7960_scalar (no saved P4B_5 per-well json on disk)"
        d_s1 = (arr - arr_s1)[boot_idx].mean(axis=1)
        boot_rep[nm] = {
            "vs_p4b5_kind": kind,
            "delta_vs_07960": round(float(arr.mean() - 0.7960), 4),
            "ci95_vs_07960": [round(float(np.percentile(d_boot, 2.5)), 4), round(float(np.percentile(d_boot, 97.5)), 4)],
            "p_gt_07960": round(float((d_boot > 0).mean()), 4),
            "paired_delta_vs_S1": round(float((arr - arr_s1).mean()), 4),
            "paired_ci95_vs_S1": [round(float(np.percentile(d_s1, 2.5)), 4), round(float(np.percentile(d_s1, 97.5)), 4)],
            "paired_p_gt_S1": round(float((d_s1 > 0).mean()), 4),
        }
        print(
            f"  {nm:<20}: vs 0.7960 delta={boot_rep[nm]['delta_vs_07960']:+.4f} CI95={boot_rep[nm]['ci95_vs_07960']} "
            f"P(>0.7960)={boot_rep[nm]['p_gt_07960']:.4f} [{kind}] | "
            f"paired vs S1={boot_rep[nm]['paired_delta_vs_S1']:+.4f} CI95={boot_rep[nm]['paired_ci95_vs_S1']} P={boot_rep[nm]['paired_p_gt_S1']:.4f}"
        )

    # 4) Mode x Crowding WELL & WINDOW counts
    print("\n=== 4. MODE x CROWDING WELL & WINDOW COUNTS (dev280) ===")
    for m in ("RGBA", "RGB", "P", "1"):
        print(f"  {m:<4} (total_wells={dev_mode_cnt.get(m, 0):3d}): {well_bucket_counts.get(m, {})}")

    # Find tallest & largest-pixel wells in dev280 for Step 2 timing smoke
    tallest = max(dims.items(), key=lambda kv: kv[1][0])
    largest = max(dims.items(), key=lambda kv: kv[1][0] * kv[1][1])
    print(
        f"\nTallest dev280 well: {tallest[0]} (H={tallest[1][0]}, W={tallest[1][1]}, mode={modes[tallest[0]]})\n"
        f"Largest-px dev280 well: {largest[0]} (H={largest[1][0]}, W={largest[1][1]}, mode={modes[largest[0]]})",
        flush=True,
    )

    payload = {
        "elapsed_s": round(time.time() - t0, 1),
        "test_modes": test_info,
        "test_mode_weights": w_test,
        "dev280_mode_counts": dict(dev_mode_cnt),
        "test_mode_weighted": tmw_report,
        "tmw_s4_minus_s5": {
            "delta": round(float(b_diff_s4_s5.mean()), 4),
            "ci95": [round(float(np.percentile(b_diff_s4_s5, 2.5)), 4), round(float(np.percentile(b_diff_s4_s5, 97.5)), 4)],
            "p_s4_gt_s5": round(float((b_diff_s4_s5 > 0).mean()), 4),
        },
        "bootstrap_vs_p4b5": boot_rep,
        "mode_crowding_counts": well_bucket_counts,
        "tallest_dev280": {"wid": tallest[0], "H": tallest[1][0], "W": tallest[1][1], "mode": modes[tallest[0]]},
        "largest_dev280": {"wid": largest[0], "H": largest[1][0], "W": largest[1][1], "mode": modes[largest[0]]},
        "per_well_pq": pw_pq,
        "modes": modes,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved -> {out_json} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
