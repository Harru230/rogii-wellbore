"""Deep b12-dev280 Error & Oracle Pool Ceiling Autopsy for DenseFlux + C4b/MCF Fusion.

Zero GPU required: reuses the already-cached 280 wells in `/mnt/e/rogii_cache/df_fusion_v1/dev280_cache/`
and `/mnt/e/rogii_cache/df_fusion_v1/denseflux_fusion_models.pkl`.

Answers:
  1. Exact Oracle Candidate Pool PQ ceiling vs achieved WindowRanker2Round PQ for S1, S3, S4, S5
     (overall, by TIFF mode RGBA/RGB/P/1, and by crowding bucket gt 1-2 / 3-5 / >=6).
  2. Decomposition of lost PQ: generator gap (1 - Oracle) vs ranker gap (Oracle - Actual),
     plus GT miss breakdown: shared_stem_collision vs near_miss_frag (0.25<=F<0.5) vs hard_miss (F<0.25),
     wrap-around GT misses, and spurious error breakdown.
  3. RGBA (0.9217) vs RGB (0.7904) -0.13 gap autopsy: well complexity stats + stratified RGBA vs RGB
     within identical crowding buckets (gt 1-2, gt 3-5, gt >= 6) for both Actual and Oracle PQ.
  4. Top-25 worst RGB wells and Top-25 worst gt>=6 wells detailed diagnostic table.
  5. S1_P4B5_wise50 (0.7915) vs original P4B_5 (0.7960) & frozen_v2 vs wise50 mode breakdown.
"""
from __future__ import annotations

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
from scipy.optimize import linear_sum_assignment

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
from src.curve_pq import PAIR_F_MIN, WINDOW, _Parts, _match, _parse_curves, _parse_zone  # noqa: E402
from src.denseflux_fusion import DF_ALT_TAG, DF_MAIN_TAG, DF_TWIN_TAG  # noqa: E402
from src.phase4_linker_ranker import build_window_training_data_for_well  # noqa: E402
from src.phase5_streams import union_tracks  # noqa: E402


STAGE_DEFS = [
    ("S1_P4B5_wise50", False, frozenset({"mcf_k2", "c4b_c10", "c4b_ens"})),
    ("S3_DF_pool_Rank2R", True, frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG})),
    ("S4_Fusion_DF_C4b", True, frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG, "c4b_c10", "c4b_ens"})),
    ("S5_Fusion_Full6", True, frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG, "mcf_k2", "c4b_c10", "c4b_ens"})),
]


def _exact_oracle_window_pq(F: np.ndarray, n_gt: int) -> tuple[float, int, float, np.ndarray, np.ndarray]:
    """Exact maximum achievable Window Curve-PQ from candidate pool matrix F (n_cand x n_gt).

    In Curve-PQ, adding an unmatched candidate strictly lowers PQ (increases denominator by 0.5,
    adds 0 to numerator). Adding a matched pair with score f_i changes sum(f) / (0.5*(n_gt + k)).
    Because Hungarian matching on valid pairs (F >= PAIR_F_MIN) gives the maximum weight matching
    of size m, the exact optimal subset of candidates for PQ is obtained by testing all matched
    cardinalities k = 1..m (actually taking the top-k matched pairs from max-weight matching,
    or solving min-cost assignment with dummy columns; we verify via exact Hungarian over F_valid
    and greedy drop of lowest matched f if f < 0.5*PQ).
    """
    if n_gt <= 0:
        return 0.0, 0, 0.0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if F.size == 0 or F.shape[0] == 0:
        return 0.0, 0, 0.0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    Fv = np.where(F >= float(PAIR_F_MIN), F, 0.0).astype(np.float64)
    r_ind, c_ind = linear_sum_assignment(-Fv)
    valid = Fv[r_ind, c_ind] >= float(PAIR_F_MIN)
    r_ind = r_ind[valid]
    c_ind = c_ind[valid]
    if len(r_ind) == 0:
        return 0.0, 0, 0.0, r_ind, c_ind

    scores = Fv[r_ind, c_ind]
    order = np.argsort(-scores)
    best_pq = 0.0
    best_k = 0
    best_sum = 0.0
    csum = 0.0
    for k in range(1, len(order) + 1):
        csum += float(scores[order[k - 1]])
        pq_k = csum / (0.5 * (float(n_gt) + float(k)))
        if pq_k > best_pq:
            best_pq = pq_k
            best_k = k
            best_sum = csum
    sel = order[:best_k]
    return float(best_pq), int(best_k), float(best_sum), r_ind[sel], c_ind[sel]


def _gt_window_diagnostics(gt_curves_str: str, zone_str: str, img_w: int) -> dict[int, dict[str, Any]]:
    """Per-window GT stats: n_gt, n_wrap_gt (max dx > 0.35 * W), gt_arc_lens."""
    gt_parsed = _parse_curves(gt_curves_str, ValueError, "gt")
    zone = _parse_zone(zone_str)
    G_all = _Parts(gt_parsed)
    ya_min = math.floor(float(zone[:, 1].min()) / float(WINDOW)) * WINDOW
    yb_max = float(zone[:, 3].max())
    out: dict[int, dict[str, Any]] = {}
    wrap_thr = 0.35 * float(img_w)
    for ya in np.arange(ya_min, yb_max, WINDOW):
        k = int(round(float(ya) / float(WINDOW)))
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        n_wrap = 0
        wrap_flags: list[bool] = []
        for c_obj in G:
            pts = c_obj.pts
            is_wrap = False
            if len(pts) >= 20 and float(c_obj.bbox[2] - c_obj.bbox[0]) >= wrap_thr:
                # Sampled at STEP=1px: a horizontal wrap jump has many consecutive points with tiny |dy| and large x span
                dy = np.abs(np.diff(pts[:, 1]))
                flat = dy <= 0.5
                if np.any(flat):
                    # Longest contiguous flat run length in px (~dx)
                    pad = np.concatenate(([0], flat.astype(np.int8), [0]))
                    d = np.diff(pad)
                    starts = np.where(d == 1)[0]
                    ends = np.where(d == -1)[0]
                    if len(starts) > 0 and int((ends - starts).max()) >= int(0.25 * float(img_w)):
                        is_wrap = True
            if is_wrap:
                n_wrap += 1
            wrap_flags.append(is_wrap)
        out[k] = {"n_gt": len(G), "n_wrap": n_wrap, "wrap_flags": wrap_flags}
    return out


_CTX: dict[str, Any] = {}


def _init_worker(models_pkl_path: str) -> None:
    with open(models_pkl_path, "rb") as f:
        _CTX["bundle"] = pickle.load(f)


def _exact_subset_window_match(F: np.ndarray, sel_idxs: list[int], n_gt: int) -> tuple[float, int, int, int]:
    """Exact Hungarian Curve-PQ match on selected candidate indices using precomputed `F` matrix (~500x faster than `_match`)."""
    n_pred = len(sel_idxs)
    if n_gt <= 0:
        return 0.0, 0, 0, n_pred
    if n_pred == 0 or F.size == 0:
        return 0.0, 0, n_gt, 0
    F_sub = F[np.asarray(sel_idxs, dtype=np.int64), :]
    Fv = np.where(F_sub >= float(PAIR_F_MIN), F_sub, 0.0).astype(np.float64)
    r_ind, c_ind = linear_sum_assignment(-Fv)
    valid = Fv[r_ind, c_ind] >= float(PAIR_F_MIN)
    m = int(valid.sum())
    sum_f = float(Fv[r_ind[valid], c_ind[valid]].sum()) if m > 0 else 0.0
    pq = sum_f / (0.5 * (float(n_gt) + float(n_pred)))
    return float(pq), m, int(n_gt - m), int(n_pred - m)


def _predict_stage_sel_by_k(
    ranker: Any,
    records: list[dict[str, Any]],
    cfg: tuple[float, float, float],
) -> dict[int, list[int]]:
    """Run exact WindowRanker2Round selection per window and return selected candidate indices per `k`."""
    from scipy.spatial import cKDTree as _cKDTree
    from src.phase4_linker_ranker import _build_r2_features_for_window

    out: dict[int, list[int]] = {}
    for wr in records:
        k = int(wr["k"])
        cands = list(wr.get("cands", []))
        if not cands:
            out[k] = []
            continue
        built_trees = []
        try:
            for c in cands:
                if c.get("tree") is None:
                    c["tree"] = _cKDTree(c["pts_sampled"], balanced_tree=False, compact_nodes=False)
                    built_trees.append(c)
            X1 = np.vstack([c["feat_r1"] for c in cands]).astype(np.float32)
            r1 = (
                np.mean([ranker._predict_reg(m, X1) for m in ranker.r1_models], axis=0)
                if ranker.r1_models
                else np.ones(len(cands), dtype=np.float32)
            )
            ord_idx = sorted(range(len(cands)), key=lambda i: (-float(r1[i]), i))
            ord_cands = [cands[i] for i in ord_idx]
            ord_r1 = np.asarray([r1[i] for i in ord_idx], dtype=np.float32)
            X2 = _build_r2_features_for_window(
                ord_cands,
                ord_r1,
                use_dup_clusters=bool(getattr(ranker, "use_dup_clusters", False)),
                extra_feature_names=getattr(ranker, "extra_feature_names", ()),
            )
            r2 = (
                np.mean([ranker._predict_reg(m, X2) for m in ranker.r2_models], axis=0)
                if ranker.r2_models
                else np.ones(len(ord_cands), dtype=np.float32)
            )
            sel_ord = p4b._select_two_thresh_indices(
                ord_r1.tolist(), r2.tolist(), tau_first=float(cfg[0]), tau_win=float(cfg[1]), alpha_pq=float(cfg[2])
            )
            out[k] = [int(ord_idx[i]) for i in sel_ord]
        finally:
            for c in built_trees:
                c.pop("tree", None)
    return out


def _autopsy_one_well(job: tuple[str, str, str, str]) -> dict[str, Any]:
    wid, pkl_str, gt_curves_str, gt_zone_str = job
    bundle = _CTX["bundle"]
    linker = bundle["linker"]
    tau_edge = float(bundle["tau_edge"])
    stages_map = bundle["stages"]

    rec = _load_zpkl(Path(pkl_str))
    img_h = int(rec["img_h"])
    img_w = int(rec["img_w"])
    mode = str(rec.get("mode", "RGB"))

    ep = linker.predict_proba(rec["X_edge"]) if len(rec["X_edge"]) > 0 else np.zeros(0, dtype=np.float32)
    tr_k2 = p4b.solve_dag_mcf_tracks(
        rec["graph"],
        rec["cand_edges"],
        ep,
        tau_edge=tau_edge,
        enable_k2=True,
        backend="auto",
        min_track_len=80.0,
        dp_tol=1.0,
    )
    all_trs = union_tracks(rec["df_tracks"], tr_k2, rec["c10_tracks"], rec["ens_tracks"])

    # Build GT-matched window records ONCE for the union pool (gives exact f_vec for EVERY candidate vs EVERY GT!)
    _, _, wr_full = build_window_training_data_for_well(all_trs, img_w, gt_curves_str, gt_zone_str, wid)
    for wr in wr_full:
        for c in wr.get("cands", []):
            c.pop("tree", None)
            t_idx = c.get("track_idx")
            if t_idx is not None and 0 <= int(t_idx) < len(all_trs):
                dm = all_trs[int(t_idx)].get("df_meta")
                if dm is not None:
                    c["df_meta"] = dm

    gt_diag = _gt_window_diagnostics(gt_curves_str, gt_zone_str, img_w)
    all_ks = sorted(gt_diag.keys())

    stage_well: dict[str, Any] = {}
    win_rows: list[dict[str, Any]] = []
    stage_win_actual: dict[str, dict[int, tuple[float, int, int, int]]] = {}
    stage_win_oracle: dict[str, dict[int, dict[str, Any]]] = {}

    for st_name, use_df, allowed_tags in STAGE_DEFS:
        recs_w = _filter_records_for_stage(wr_full, allowed_tags, all_trs, use_df_features=use_df)
        st = stages_map[st_name]
        sel_by_k = _predict_stage_sel_by_k(st["ranker"], recs_w, tuple(st["cfg"]))

        recs_by_k = {int(wr["k"]): wr for wr in recs_w}
        act_map: dict[int, tuple[float, int, int, int]] = {}
        orc_map: dict[int, dict[str, Any]] = {}
        for k in all_ks:
            n_gt = int(gt_diag[k]["n_gt"])
            wr = recs_by_k.get(k)
            cands = wr["cands"] if wr is not None else []
            n_cand = len(cands)
            if n_cand > 0:
                F = np.vstack([np.asarray(c["f_vec"], dtype=np.float32) for c in cands])
                n_gt_eff = int(F.shape[1]) if F.shape[1] != n_gt else n_gt
                act_map[k] = _exact_subset_window_match(F, sel_by_k.get(k, []), n_gt_eff)
                orc_pq, orc_m, _, r_ind, c_ind = _exact_oracle_window_pq(F, n_gt_eff)
                matched_gt_set = set(int(j) for j in c_ind)
                max_f_per_gt = F.max(axis=0) if F.shape[0] > 0 else np.zeros(n_gt_eff, dtype=np.float32)
                n_shared_coll = 0
                n_near_miss = 0
                n_hard_miss = 0
                n_wrap_miss_orc = 0
                wrap_flags = gt_diag[k]["wrap_flags"]
                for j in range(n_gt_eff):
                    if j in matched_gt_set:
                        continue
                    mf = float(max_f_per_gt[j])
                    if mf >= float(PAIR_F_MIN):
                        n_shared_coll += 1
                    elif mf >= 0.25:
                        n_near_miss += 1
                    else:
                        n_hard_miss += 1
                    if j < len(wrap_flags) and wrap_flags[j]:
                        n_wrap_miss_orc += 1

                # Source contribution in Oracle optimal set
                src_df = 0
                src_c4b = 0
                src_mcf = 0
                src_twin = 0
                for ci in r_ind:
                    tg = str(cands[int(ci)].get("source_tag") or "mcf_k2")
                    if tg == DF_TWIN_TAG:
                        src_twin += 1
                    elif tg in (DF_MAIN_TAG, DF_ALT_TAG):
                        src_df += 1
                    elif tg in ("c4b_c10", "c4b_ens"):
                        src_c4b += 1
                    else:
                        src_mcf += 1

                orc_map[k] = {
                    "orc_pq": orc_pq,
                    "orc_matched": orc_m,
                    "n_cand": n_cand,
                    "n_shared_coll": n_shared_coll,
                    "n_near_miss": n_near_miss,
                    "n_hard_miss": n_hard_miss,
                    "n_wrap_miss_orc": n_wrap_miss_orc,
                    "src_df": src_df,
                    "src_twin": src_twin,
                    "src_c4b": src_c4b,
                    "src_mcf": src_mcf,
                    "mean_max_f_missed": float(np.mean([max_f_per_gt[j] for j in range(n_gt_eff) if j not in matched_gt_set]))
                    if len(matched_gt_set) < n_gt_eff
                    else 1.0,
                }
            else:
                act_map[k] = (0.0, 0, n_gt, 0)
                orc_map[k] = {
                    "orc_pq": 0.0,
                    "orc_matched": 0,
                    "n_cand": 0,
                    "n_shared_coll": 0,
                    "n_near_miss": 0,
                    "n_hard_miss": n_gt,
                    "n_wrap_miss_orc": int(gt_diag[k]["n_wrap"]),
                    "src_df": 0,
                    "src_twin": 0,
                    "src_c4b": 0,
                    "src_mcf": 0,
                    "mean_max_f_missed": 0.0,
                }
        stage_win_actual[st_name] = act_map
        stage_win_oracle[st_name] = orc_map

        # Aggregate well-level means
        act_pqs = [act_map[k][0] for k in all_ks]
        orc_pqs = [orc_map[k]["orc_pq"] for k in all_ks]
        stage_well[st_name] = {
            "actual_pq": float(np.mean(act_pqs)) if act_pqs else 0.0,
            "oracle_pq": float(np.mean(orc_pqs)) if orc_pqs else 0.0,
            "actual_miss": float(np.mean([act_map[k][2] for k in all_ks])) if all_ks else 0.0,
            "actual_spur": float(np.mean([act_map[k][3] for k in all_ks])) if all_ks else 0.0,
            "n_cand_w": float(np.mean([orc_map[k]["n_cand"] for k in all_ks])) if all_ks else 0.0,
            "shared_coll_w": float(np.mean([orc_map[k]["n_shared_coll"] for k in all_ks])) if all_ks else 0.0,
            "near_miss_w": float(np.mean([orc_map[k]["n_near_miss"] for k in all_ks])) if all_ks else 0.0,
            "hard_miss_w": float(np.mean([orc_map[k]["n_hard_miss"] for k in all_ks])) if all_ks else 0.0,
            "wrap_miss_orc_w": float(np.mean([orc_map[k]["n_wrap_miss_orc"] for k in all_ks])) if all_ks else 0.0,
        }

    # Build compact per-window rows for stratified mode x crowding analysis
    for k in all_ks:
        n_gt = int(gt_diag[k]["n_gt"])
        row = {
            "wid": wid,
            "mode": mode,
            "k": k,
            "n_gt": n_gt,
            "n_wrap": int(gt_diag[k]["n_wrap"]),
            "W": img_w,
        }
        for st_name, _, _ in STAGE_DEFS:
            am = stage_win_actual[st_name][k]
            om = stage_win_oracle[st_name][k]
            row[f"{st_name}_act"] = float(am[0])
            row[f"{st_name}_miss"] = int(am[2])
            row[f"{st_name}_spur"] = int(am[3])
            row[f"{st_name}_orc"] = float(om["orc_pq"])
            row[f"{st_name}_ncand"] = int(om["n_cand"])
            row[f"{st_name}_scoll"] = int(om["n_shared_coll"])
            row[f"{st_name}_nmiss"] = int(om["n_near_miss"])
            row[f"{st_name}_hmiss"] = int(om["n_hard_miss"])
            row[f"{st_name}_wmiss"] = int(om["n_wrap_miss_orc"])
            row[f"{st_name}_sdf"] = int(om["src_df"])
            row[f"{st_name}_stwin"] = int(om["src_twin"])
            row[f"{st_name}_sc4b"] = int(om["src_c4b"])
            row[f"{st_name}_smcf"] = int(om["src_mcf"])
        win_rows.append(row)

    mean_gt = float(np.mean([gt_diag[k]["n_gt"] for k in all_ks])) if all_ks else 0.0
    frac_g6 = float(np.mean([1.0 if gt_diag[k]["n_gt"] >= 6 else 0.0 for k in all_ks])) if all_ks else 0.0
    frac_wrap = float(np.mean([1.0 if gt_diag[k]["n_wrap"] > 0 else 0.0 for k in all_ks])) if all_ks else 0.0
    n_df_tr = len(rec["df_tracks"])
    n_c10_tr = len(rec["c10_tracks"])
    n_ens_tr = len(rec["ens_tracks"])

    del rec, tr_k2, all_trs, wr_full
    gc.collect()
    return {
        "wid": wid,
        "mode": mode,
        "H": img_h,
        "W": img_w,
        "n_win": len(all_ks),
        "mean_gt": mean_gt,
        "frac_g6": frac_g6,
        "frac_wrap": frac_wrap,
        "n_df_tr": n_df_tr,
        "n_c10_tr": n_c10_tr,
        "n_ens_tr": n_ens_tr,
        "stages": stage_well,
        "windows": win_rows,
    }


def _bucket_name(n_gt: int) -> str:
    if n_gt <= 2:
        return "gt_1_2"
    if n_gt <= 5:
        return "gt_3_5"
    return "gt_6p"


def main() -> None:
    t0 = time.time()
    data_root = "/home/adamp/rogii_data"
    fusion_dir = Path("/mnt/e/rogii_cache/df_fusion_v1")
    dev_cache = fusion_dir / "dev280_cache"
    models_pkl = fusion_dir / "denseflux_fusion_models.pkl"
    out_json = fusion_dir / "dev280_autopsy_report.json"

    # Load dev280 strictly (NEVER touch holdout135!)
    b12_csv = p4b.find("train_curves_b12.csv", data_root)
    df12_all = pd.read_csv(b12_csv, dtype={"id": str})
    df12_all["Usage"] = "Public"
    _seen80, _fresh200, dev280, holdout135 = p4b.split_b12_cohorts(df12_all, seed=2026)
    assert len(holdout135) == 135, f"Expected 135 locked holdout wells, got {len(holdout135)}"
    assert set(dev280["id"].astype(str)).isdisjoint(set(holdout135["id"].astype(str))), "Leakage guard!"
    print(f"=== dev280 Autopsy Start: n={len(dev280)} wells (holdout135=135 locked) ===", flush=True)

    jobs = []
    for r in dev280.itertuples(index=False):
        wid = str(r.id)
        p = dev_cache / f"{wid}.pkl"
        assert p.is_file(), f"Missing cached dev280 well: {p}"
        jobs.append((wid, str(p), str(r.curves), str(r.zone)))

    well_results: list[dict[str, Any]] = []
    all_windows: list[dict[str, Any]] = []
    n_workers = min(6, max(1, os.cpu_count() or 1))
    with mp.get_context("spawn").Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(str(models_pkl),),
        maxtasksperchild=8,
    ) as pool:
        for idx, res in enumerate(pool.imap_unordered(_autopsy_one_well, jobs), 1):
            all_windows.extend(res.pop("windows"))
            well_results.append(res)
            if idx % 20 == 0 or idx == len(jobs):
                print(f"  autopsy progress: {idx}/{len(jobs)} wells ({time.time()-t0:.1f}s)", flush=True)

    df_w = pd.DataFrame(well_results)
    df_win = pd.DataFrame(all_windows)
    df_win["bucket"] = df_win["n_gt"].map(_bucket_name)

    # 1) Overall Well-Level Actual vs Oracle Ceiling
    print("\n================ 1. OVERALL dev280 ACTUAL vs ORACLE POOL CEILING ================")
    hdr = f"{'Stage':<20} {'Actual':>7} {'Oracle':>7} {'GenLoss':>8} {'RnkLoss':>8} {'Cand/w':>7} {'ShColl':>7} {'NearMs':>7} {'HardMs':>7} {'WrapMs':>7}"
    print(hdr)
    print("-" * len(hdr))
    summary_stages: dict[str, Any] = {}
    for st_name, _, _ in STAGE_DEFS:
        act = float(np.mean([r["stages"][st_name]["actual_pq"] for r in well_results]))
        orc = float(np.mean([r["stages"][st_name]["oracle_pq"] for r in well_results]))
        cand_w = float(np.mean([r["stages"][st_name]["n_cand_w"] for r in well_results]))
        scoll = float(np.mean([r["stages"][st_name]["shared_coll_w"] for r in well_results]))
        nmiss = float(np.mean([r["stages"][st_name]["near_miss_w"] for r in well_results]))
        hmiss = float(np.mean([r["stages"][st_name]["hard_miss_w"] for r in well_results]))
        wmiss = float(np.mean([r["stages"][st_name]["wrap_miss_orc_w"] for r in well_results]))
        summary_stages[st_name] = {
            "actual_pq": round(act, 4),
            "oracle_pq": round(orc, 4),
            "gen_loss": round(1.0 - orc, 4),
            "ranker_loss": round(orc - act, 4),
            "cand_w": round(cand_w, 2),
            "shared_coll_w": round(scoll, 3),
            "near_miss_w": round(nmiss, 3),
            "hard_miss_w": round(hmiss, 3),
            "wrap_miss_orc_w": round(wmiss, 3),
        }
        print(
            f"{st_name:<20} {act:7.4f} {orc:7.4f} {1.0-orc:8.4f} {orc-act:8.4f} "
            f"{cand_w:7.2f} {scoll:7.3f} {nmiss:7.3f} {hmiss:7.3f} {wmiss:7.3f}"
        )

    # 2) By TIFF Mode (well-level) + Complexity stats
    print("\n================ 2. BY TIFF MODE: COMPLEXITY + S4/S5 ACTUAL vs ORACLE ================")
    mode_report: dict[str, Any] = {}
    hdr2 = f"{'Mode':<6} {'N':>4} {'Win/w':>6} {'GT/w':>5} {'%g6p':>6} {'%wrap':>6} {'S1_act':>7} {'S4_act':>7} {'S4_orc':>7} {'S4_gap':>7} {'S5_act':>7} {'S5_orc':>7}"
    print(hdr2)
    print("-" * len(hdr2))
    for m in ("RGBA", "RGB", "P", "1"):
        sub = [r for r in well_results if r["mode"] == m]
        if not sub:
            continue
        rec_m = {
            "n": len(sub),
            "mean_win": round(float(np.mean([r["n_win"] for r in sub])), 1),
            "mean_gt": round(float(np.mean([r["mean_gt"] for r in sub])), 2),
            "pct_g6p": round(100.0 * float(np.mean([r["frac_g6"] for r in sub])), 1),
            "pct_wrap": round(100.0 * float(np.mean([r["frac_wrap"] for r in sub])), 1),
            "mean_W": round(float(np.mean([r["W"] for r in sub])), 0),
            "S1_act": round(float(np.mean([r["stages"]["S1_P4B5_wise50"]["actual_pq"] for r in sub])), 4),
            "S1_orc": round(float(np.mean([r["stages"]["S1_P4B5_wise50"]["oracle_pq"] for r in sub])), 4),
            "S3_act": round(float(np.mean([r["stages"]["S3_DF_pool_Rank2R"]["actual_pq"] for r in sub])), 4),
            "S3_orc": round(float(np.mean([r["stages"]["S3_DF_pool_Rank2R"]["oracle_pq"] for r in sub])), 4),
            "S4_act": round(float(np.mean([r["stages"]["S4_Fusion_DF_C4b"]["actual_pq"] for r in sub])), 4),
            "S4_orc": round(float(np.mean([r["stages"]["S4_Fusion_DF_C4b"]["oracle_pq"] for r in sub])), 4),
            "S5_act": round(float(np.mean([r["stages"]["S5_Fusion_Full6"]["actual_pq"] for r in sub])), 4),
            "S5_orc": round(float(np.mean([r["stages"]["S5_Fusion_Full6"]["oracle_pq"] for r in sub])), 4),
        }
        mode_report[m] = rec_m
        print(
            f"{m:<6} {rec_m['n']:4d} {rec_m['mean_win']:6.1f} {rec_m['mean_gt']:5.2f} "
            f"{rec_m['pct_g6p']:5.1f}% {rec_m['pct_wrap']:5.1f}% "
            f"{rec_m['S1_act']:7.4f} {rec_m['S4_act']:7.4f} {rec_m['S4_orc']:7.4f} "
            f"{rec_m['S4_orc']-rec_m['S4_act']:7.4f} {rec_m['S5_act']:7.4f} {rec_m['S5_orc']:7.4f}"
        )

    # 3) Stratified Window-Level: Mode x Crowding Bucket (separates Simpson's paradox from true RGB gap!)
    print("\n================ 3. STRATIFIED MODE x CROWDING (WINDOW-LEVEL S4 & S5) ================")
    strat_report: dict[str, Any] = {}
    hdr3 = f"{'Mode':<5} {'Bucket':<7} {'N_win':>6} {'GT/w':>5} {'S1_act':>7} {'S3_act':>7} {'S4_act':>7} {'S4_orc':>7} {'RnkGap':>7} {'ShCol':>6} {'NrMs':>6} {'HdMs':>6}"
    print(hdr3)
    print("-" * len(hdr3))
    for bkt in ("gt_1_2", "gt_3_5", "gt_6p"):
        strat_report[bkt] = {}
        for m in ("ALL", "RGBA", "RGB", "P", "1"):
            sub = df_win[df_win["bucket"] == bkt] if m == "ALL" else df_win[(df_win["bucket"] == bkt) & (df_win["mode"] == m)]
            if len(sub) == 0:
                continue
            r_s = {
                "n_win": int(len(sub)),
                "mean_gt": round(float(sub["n_gt"].mean()), 2),
                "S1_act": round(float(sub["S1_P4B5_wise50_act"].mean()), 4),
                "S1_orc": round(float(sub["S1_P4B5_wise50_orc"].mean()), 4),
                "S3_act": round(float(sub["S3_DF_pool_Rank2R_act"].mean()), 4),
                "S3_orc": round(float(sub["S3_DF_pool_Rank2R_orc"].mean()), 4),
                "S4_act": round(float(sub["S4_Fusion_DF_C4b_act"].mean()), 4),
                "S4_orc": round(float(sub["S4_Fusion_DF_C4b_orc"].mean()), 4),
                "S5_act": round(float(sub["S5_Fusion_Full6_act"].mean()), 4),
                "S5_orc": round(float(sub["S5_Fusion_Full6_orc"].mean()), 4),
                "S4_scoll": round(float(sub["S4_Fusion_DF_C4b_scoll"].mean()), 3),
                "S4_nmiss": round(float(sub["S4_Fusion_DF_C4b_nmiss"].mean()), 3),
                "S4_hmiss": round(float(sub["S4_Fusion_DF_C4b_hmiss"].mean()), 3),
                "S4_wmiss": round(float(sub["S4_Fusion_DF_C4b_wmiss"].mean()), 3),
                "S4_spur": round(float(sub["S4_Fusion_DF_C4b_spur"].mean()), 2),
                "S4_miss": round(float(sub["S4_Fusion_DF_C4b_miss"].mean()), 2),
            }
            strat_report[bkt][m] = r_s
            print(
                f"{m:<5} {bkt:<7} {r_s['n_win']:6d} {r_s['mean_gt']:5.2f} "
                f"{r_s['S1_act']:7.4f} {r_s['S3_act']:7.4f} {r_s['S4_act']:7.4f} {r_s['S4_orc']:7.4f} "
                f"{r_s['S4_orc']-r_s['S4_act']:7.4f} {r_s['S4_scoll']:6.3f} {r_s['S4_nmiss']:6.3f} {r_s['S4_hmiss']:6.3f}"
            )
        print("-" * len(hdr3))

    # 4) Oracle source composition in S4 and S5
    print("\n================ 4. ORACLE OPTIMAL MATCH SOURCE COMPOSITION (S4 & S5) ================")
    for st_name in ("S4_Fusion_DF_C4b", "S5_Fusion_Full6"):
        tot_df = int(df_win[f"{st_name}_sdf"].sum())
        tot_tw = int(df_win[f"{st_name}_stwin"].sum())
        tot_c4 = int(df_win[f"{st_name}_sc4b"].sum())
        tot_mc = int(df_win[f"{st_name}_smcf"].sum())
        tot = max(1, tot_df + tot_tw + tot_c4 + tot_mc)
        print(
            f"  {st_name:<20}: DF={tot_df} ({100*tot_df/tot:.1f}%), DF_Twin={tot_tw} ({100*tot_tw/tot:.1f}%), "
            f"C4b={tot_c4} ({100*tot_c4/tot:.1f}%), MCF={tot_mc} ({100*tot_mc/tot:.1f}%)"
        )

    # 5) Top-25 Worst RGB Wells & Top-25 Worst gt>=6 Wells (for S4)
    def _dump_worst(title: str, rows: list[dict[str, Any]], top_n: int = 25) -> list[dict[str, Any]]:
        rows_s = sorted(rows, key=lambda r: r["stages"]["S4_Fusion_DF_C4b"]["actual_pq"])[:top_n]
        print(f"\n================ {title} (n={len(rows_s)}) ================")
        h = f"{'wid':<10} {'md':<4} {'W':>5} {'win':>4} {'gt/w':>5} {'S1':>6} {'S3':>6} {'S4':>6} {'S4orc':>6} {'S5':>6} {'S5orc':>6} {'RnkGp':>6} {'ShCol':>5} {'NrMs':>5} {'HdMs':>5} {'Spur':>5}"
        print(h)
        print("-" * len(h))
        out_list = []
        for r in rows_s:
            s1 = r["stages"]["S1_P4B5_wise50"]
            s3 = r["stages"]["S3_DF_pool_Rank2R"]
            s4 = r["stages"]["S4_Fusion_DF_C4b"]
            s5 = r["stages"]["S5_Fusion_Full6"]
            item = {
                "wid": r["wid"],
                "mode": r["mode"],
                "H": r["H"],
                "W": r["W"],
                "n_win": r["n_win"],
                "mean_gt": round(r["mean_gt"], 2),
                "S1_act": round(s1["actual_pq"], 4),
                "S3_act": round(s3["actual_pq"], 4),
                "S4_act": round(s4["actual_pq"], 4),
                "S4_orc": round(s4["oracle_pq"], 4),
                "S5_act": round(s5["actual_pq"], 4),
                "S5_orc": round(s5["oracle_pq"], 4),
                "S4_ranker_gap": round(s4["oracle_pq"] - s4["actual_pq"], 4),
                "S4_shared_coll_w": round(s4["shared_coll_w"], 2),
                "S4_near_miss_w": round(s4["near_miss_w"], 2),
                "S4_hard_miss_w": round(s4["hard_miss_w"], 2),
                "S4_spur_w": round(s4["actual_spur"], 2),
            }
            out_list.append(item)
            print(
                f"{item['wid']:<10} {item['mode']:<4} {item['W']:5d} {item['n_win']:4d} {item['mean_gt']:5.2f} "
                f"{item['S1_act']:6.3f} {item['S3_act']:6.3f} {item['S4_act']:6.3f} {item['S4_orc']:6.3f} "
                f"{item['S5_act']:6.3f} {item['S5_orc']:6.3f} {item['S4_ranker_gap']:6.3f} "
                f"{item['S4_shared_coll_w']:5.2f} {item['S4_near_miss_w']:5.2f} {item['S4_hard_miss_w']:5.2f} {item['S4_spur_w']:5.2f}"
            )
        # Aggregate averages over worst 25
        print(
            f"  [AVG worst-{len(out_list)}] S4_act={np.mean([x['S4_act'] for x in out_list]):.4f} "
            f"S4_orc={np.mean([x['S4_orc'] for x in out_list]):.4f} "
            f"GenLoss={1.0 - np.mean([x['S4_orc'] for x in out_list]):.4f} "
            f"RnkLoss={np.mean([x['S4_ranker_gap'] for x in out_list]):.4f} | "
            f"ShCol={np.mean([x['S4_shared_coll_w'] for x in out_list]):.2f} "
            f"NrMs={np.mean([x['S4_near_miss_w'] for x in out_list]):.2f} "
            f"HdMs={np.mean([x['S4_hard_miss_w'] for x in out_list]):.2f} "
            f"Spur={np.mean([x['S4_spur_w'] for x in out_list]):.2f}"
        )
        return out_list

    worst_rgb = _dump_worst("5A. TOP-25 WORST RGB WELLS (S4)", [r for r in well_results if r["mode"] == "RGB"], 25)
    worst_g6 = _dump_worst("5B. TOP-25 WORST CROWDED (mean_gt >= 6) WELLS (S4)", [r for r in well_results if r["mean_gt"] >= 6.0], 25)

    # 6) Check frozen_v2 vs wise50 from test0_wise_ft.json
    wise_p = Path("/mnt/e/rogii_cache/v2_bilevel_ft/test0_wise_ft.json")
    wise_comp = {}
    if wise_p.is_file():
        wd = json.loads(wise_p.read_text())
        by_nm = {x["name"]: x["modes"] for x in wd}
        if "frozen_v2" in by_nm and "wise50" in by_nm:
            print("\n================ 6. FROZEN_V2 vs WISE50 ON TEST 0 (REEB_PQ & RECALL) ================")
            for m in ("RGBA", "RGB", "P", "1"):
                f_m = by_nm["frozen_v2"][m]
                w_m = by_nm["wise50"][m]
                wise_comp[m] = {
                    "frozen_reeb_pq": f_m["reeb_pq"],
                    "wise50_reeb_pq": w_m["reeb_pq"],
                    "delta_reeb_pq": round(w_m["reeb_pq"] - f_m["reeb_pq"], 4),
                    "frozen_rec045": f_m["rec_045"],
                    "wise50_rec045": w_m["rec_045"],
                    "frozen_iz_iou": f_m["iz_iou"],
                    "wise50_iz_iou": w_m["iz_iou"],
                    "frozen_hn_fp": f_m["hn_fp_045_pct"],
                    "wise50_hn_fp": w_m["hn_fp_045_pct"],
                }
                print(
                    f"  {m:<4}: reeb_pq frozen={f_m['reeb_pq']:.4f} vs wise50={w_m['reeb_pq']:.4f} ({w_m['reeb_pq']-f_m['reeb_pq']:+.4f}) | "
                    f"rec045={f_m['rec_045']:.2f}->{w_m['rec_045']:.2f} | iz_iou={f_m['iz_iou']:.4f}->{w_m['iz_iou']:.4f} | "
                    f"hn_fp={f_m['hn_fp_045_pct']:.3f}%->{w_m['hn_fp_045_pct']:.3f}%"
                )

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "n_wells": len(well_results),
        "n_windows": len(all_windows),
        "overall": summary_stages,
        "by_mode": mode_report,
        "stratified_mode_crowding": strat_report,
        "worst25_rgb": worst_rgb,
        "worst25_gt6p": worst_g6,
        "frozen_vs_wise50_test0": wise_comp,
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nAutopsy saved -> {out_json} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
