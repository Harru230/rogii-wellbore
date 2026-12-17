"""C1 Multi-Stream Fusion Ranker Training (`b11 OOF`) & Evaluation (`[b12-dev280-nested]`).

Strict protocol:
  * Read-only toward `df_fusion_v1/` (NEVER overwrites S4/S5 models or caches!).
  * Uses `b11` 160 training wells (disjoint from `b11_eval80`) + `b12-dev280` 280 wells (`holdout135` 100% locked).
  * Tests mode-routed C4b (`frozen_v2` on RGB, `wise50` on RGBA/P/1) STRICTLY on `b11 OOF` (`>= +0.003` gate).
  * Upgrades `WindowRanker2Round` with:
      - `DF v1` + `DF v2 (POOL_P4)` + `C4b` streams
      - `C1_FUSION_FEATURE_NAMES` (22 cross-stream + anti-spurious features) in BOTH R1 and R2
      - `use_dup_clusters=True` in R2 + 4 window/prior-kept context features
      - `LightGBM + HistGBDT` ensemble in R1, R2, and `WindowNgtRegressor`
      - Expected-PQ subset selection (Invariant I6) tuned strictly on `b11 OOF`
  * Outputs complete `[b12-dev280-nested]` table, 37.6% non-RGB test-mode-weighted PQ, and 10,000-draw
    paired bootstrap vs `S4_Fusion_DF_C4b (0.8024)` into `/mnt/e/rogii_cache/df_fusion_v2/`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.train_denseflux_fusion_ranker import (  # noqa: E402
    DEFAULT_B11_EXCLUDE,
    SEED,
    _atomic_zpkl_dump,
    _load_fast_metric,
    _load_zpkl,
    _window_crowding_breakdown,
    check_disk_guard,
)
from scripts.train_phase5_fusion_ranker import (  # noqa: E402
    _atomic_pickle_dump,
    _atomic_write_text,
    _git_commit_short,
    _load_excluded_b11_wells,
    paired_bootstrap,
)
from src.c1_fusion_ranker import (  # noqa: E402
    C1_FUSION_FEATURE_NAMES,
    C1WindowRanker2Round,
    add_c1_fusion_features,
    select_expected_pq_indices,
)
from src.denseflux_fusion import (  # noqa: E402
    DF2_ALT_TAG,
    DF2_MAIN_TAG,
    DF2_TWIN_TAG,
    DF_ALT_TAG,
    DF_MAIN_TAG,
    DF_TWIN_TAG,
)
from src.phase4_linker_ranker import (  # noqa: E402
    _greedy_best_match_score,
    build_window_training_data_for_well,
    extract_window_candidates,
)
from src.phase5_streams import union_tracks  # noqa: E402


# Fast Expected-PQ selection grid (tuned STRICTLY on b11 OOF; dup_nms tested on top-3 winners!)
C1_SEL_GRID: list[dict[str, Any]] = [
    {
        "tau_first": tf,
        "tau_win": tw,
        "alpha_pq": apq,
        "sort_by_r2": sr2,
        "dup_nms_thr": 0.0,
        "use_ngt": True,
    }
    for tf in (0.14, 0.22)
    for tw in (0.26, 0.31, 0.36)
    for apq in (0.0, 0.55, 0.80)
    for sr2 in (False, True)
]

# 37.6% non-RGB test shift sensitivity scenarios (identical to autopsy_dev280_post.py)
TEST_SHIFT_SCENARIOS: dict[str, dict[str, float]] = {
    "test_shift_50_50_P_1": {"RGB": 0.560, "RGBA": 0.064, "P": 0.188, "1": 0.188},
    "test_shift_75_25_1bit": {"RGB": 0.560, "RGBA": 0.064, "P": 0.094, "1": 0.282},
    "test_shift_75_25_P": {"RGB": 0.560, "RGBA": 0.064, "P": 0.282, "1": 0.094},
}


def _pack_c1_oof_predictions(
    records: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
    target_wids: Sequence[str],
) -> dict[str, str]:
    by_wid_win: dict[str, dict[int, list[list[np.ndarray]]]] = {w: {} for w in target_wids}
    for wr in records:
        wid = str(wr["well_id"])
        k = int(wr["k"])
        cands = wr.get("_ord_cands", [])
        if not cands:
            continue
        r1 = [float(c.get("oof_r1", 1.0)) for c in cands]
        r2 = [float(c.get("oof_r2", 0.0)) for c in cands]
        est_ngt = float(wr.get("_oof_ngt", 1.0)) if cfg.get("use_ngt", True) else None
        idxs = select_expected_pq_indices(
            cands,
            r1,
            r2,
            est_ngt=est_ngt,
            tau_first=float(cfg["tau_first"]),
            tau_win=float(cfg["tau_win"]),
            alpha_pq=float(cfg["alpha_pq"]),
            sort_by_r2=bool(cfg["sort_by_r2"]),
            dup_nms_thr=float(cfg["dup_nms_thr"]),
        )
        if idxs:
            by_wid_win.setdefault(wid, {})[k] = [cands[i]["parts"] for i in idxs]
    out: dict[str, str] = {}
    for w in target_wids:
        pcs = by_wid_win.get(w, {})
        if not pcs:
            out[w] = "[]"
        else:
            curves, _ = p4b.pack_window_pieces_to_slots(pcs, round_decimals=0)
            out[w] = p4b._format_curves_json(curves)
    return out


def _predict_pack_c1_well(
    ranker: C1WindowRanker2Round,
    records: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
) -> str:
    by_win: dict[int, list[list[np.ndarray]]] = {}
    for k, c_ord, r1, r2, est_ngt in ranker.score_well_windows_batched(records):
        idxs = select_expected_pq_indices(
            c_ord,
            r1.tolist(),
            r2.tolist(),
            est_ngt=est_ngt if cfg.get("use_ngt", True) else None,
            tau_first=float(cfg["tau_first"]),
            tau_win=float(cfg["tau_win"]),
            alpha_pq=float(cfg["alpha_pq"]),
            sort_by_r2=bool(cfg["sort_by_r2"]),
            dup_nms_thr=float(cfg["dup_nms_thr"]),
        )
        if idxs:
            by_win[int(k)] = [c_ord[i]["parts"] for i in idxs]
    if not by_win:
        return "[]"
    curves, _ = p4b.pack_window_pieces_to_slots(by_win, round_decimals=0)
    return p4b._format_curves_json(curves)


def _build_b11_worker(job: tuple) -> tuple[str, int]:
    wid, v1_pkl, df2_pkl, frz_pkl, out_rec_pkl = job
    out_p = Path(out_rec_pkl)
    if out_p.is_file():
        try:
            cached = _load_zpkl(out_p)
            return wid, len(cached)
        except Exception:
            pass

    rec1 = _load_zpkl(Path(v1_pkl))
    rec2 = _load_zpkl(Path(df2_pkl))
    c10_wise = rec1["c10_tracks"]
    ens_wise = rec1["ens_tracks"]
    df1 = rec1["df_tracks"]
    df2 = rec2["df_v2_tracks"]

    # Optional mode-routed frozen C4b tracks tagged distinctly so we can slice stages cleanly
    extra_frz: list[dict[str, Any]] = []
    if frz_pkl and Path(frz_pkl).is_file():
        recf = _load_zpkl(Path(frz_pkl))
        for tr in recf.get("c10_tracks", []):
            tc = dict(tr)
            tc["source_tag"] = "c4b_c10_frz"
            extra_frz.append(tc)
        for tr in recf.get("ens_tracks", []):
            tc = dict(tr)
            tc["source_tag"] = "c4b_ens_frz"
            extra_frz.append(tc)
        del recf

    all_trs = union_tracks(df1, df2, c10_wise, ens_wise, extra_frz)
    _, _, wr_full = build_window_training_data_for_well(
        all_trs, int(rec1["img_w"]), rec1["curves"], rec1["zone"], wid
    )
    for wr in wr_full:
        wr["mode"] = str(rec1.get("mode", "RGB"))
        for c in wr.get("cands", []):
            c.pop("tree", None)
            t_idx = c.get("track_idx")
            if t_idx is not None and 0 <= int(t_idx) < len(all_trs):
                dm = all_trs[int(t_idx)].get("df_meta")
                if dm is not None:
                    c["df_meta"] = dm
            if "pts_sampled" in c and c["pts_sampled"] is not None:
                c["pts_sampled"] = np.asarray(c["pts_sampled"], dtype=np.float32)
            if "parts" in c and c["parts"] is not None:
                c["parts"] = [np.asarray(p, dtype=np.float32) for p in c["parts"]]
    _atomic_zpkl_dump(out_p, wr_full)
    n_w = len(wr_full)
    del rec1, rec2, all_trs, extra_frz, wr_full
    gc.collect()
    return wid, n_w


def _load_sliced_b11_records(
    rec_dir: Path,
    b11_wids: Sequence[str],
    allowed_tags: frozenset[str],
    *,
    mode_routed_c4b: bool = False,
) -> list[dict[str, Any]]:
    """Stream per-well cached union records from disk and keep ONLY one stage in RAM (<3 GB peak!)."""
    out: list[dict[str, Any]] = []
    for wid in b11_wids:
        wrs = _load_zpkl(rec_dir / f"{wid}.zpkl")
        out.extend(_slice_stage_records(wrs, allowed_tags, mode_routed_c4b=mode_routed_c4b))
        del wrs
    gc.collect()
    return out


def _slice_stage_records(
    full_records: Sequence[dict[str, Any]],
    allowed_tags: frozenset[str],
    *,
    mode_routed_c4b: bool = False,
) -> list[dict[str, Any]]:
    """Slice union window records for one stage and compute C1 fusion features."""
    out: list[dict[str, Any]] = []
    for wr in full_records:
        mode = str(wr.get("mode", "RGB"))
        use_frz = bool(mode_routed_c4b and mode == "RGB")
        # Check if this RGB window actually has frozen tracks attached
        if use_frz:
            has_frz = any(str(c.get("source_tag")) in ("c4b_c10_frz", "c4b_ens_frz") for c in wr.get("cands", []))
            if not has_frz:
                use_frz = False

        cands = []
        for c in wr.get("cands", []):
            tag = str(c.get("source_tag") or "mcf_k2")
            if use_frz:
                if tag in ("c4b_c10", "c4b_ens"):
                    continue
                if tag == "c4b_c10_frz":
                    tag_eff = "c4b_c10"
                elif tag == "c4b_ens_frz":
                    tag_eff = "c4b_ens"
                else:
                    tag_eff = tag
            else:
                if tag in ("c4b_c10_frz", "c4b_ens_frz"):
                    continue
                tag_eff = tag

            if tag_eff in allowed_tags:
                cc = dict(c)
                cc["source_tag"] = tag_eff
                cc.pop("fusion_features", None)
                cands.append(cc)
        if cands:
            out.append(
                {
                    "well_id": wr["well_id"],
                    "k": wr["k"],
                    "n_gt": wr["n_gt"],
                    "mode": mode,
                    "cands": cands,
                }
            )
    add_c1_fusion_features(out)
    return out


def _fit_and_tune_c1_stage(
    label: str,
    b11_recs: list[dict[str, Any]],
    b11_df: pd.DataFrame,
    b11_wids: list[str],
    metric_mod: Any,
    *,
    use_fusion_in_r1: bool = True,
    use_dup_clusters: bool = True,
    use_hgb_ensemble: bool = True,
    w_lgb: float = 0.60,
) -> tuple[C1WindowRanker2Round, dict[str, Any], float]:
    t0 = time.time()
    ranker = C1WindowRanker2Round(
        seed=SEED,
        use_fusion_in_r1=use_fusion_in_r1,
        use_dup_clusters=use_dup_clusters,
        use_hgb_ensemble=use_hgb_ensemble,
        w_lgb=w_lgb,
        extra_feature_names=C1_FUSION_FEATURE_NAMES,
    )
    ranker.fit_oof(b11_recs, n_splits=5)
    ranker.set_single_thread_inference()

    # Fast proxy sweep over C1_SEL_GRID (on b11 OOF) -> exact official Rust metric check on top-6
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for ci, cfg in enumerate(C1_SEL_GRID):
        by_well: dict[str, list[float]] = {w: [] for w in b11_wids}
        for wr in b11_recs:
            cands = wr.get("_ord_cands", [])
            if not cands:
                continue
            r1 = [float(c.get("oof_r1", 1.0)) for c in cands]
            r2 = [float(c.get("oof_r2", 0.0)) for c in cands]
            est_ngt = float(wr.get("_oof_ngt", 1.0)) if cfg["use_ngt"] else None
            idxs = select_expected_pq_indices(
                cands,
                r1,
                r2,
                est_ngt=est_ngt,
                tau_first=float(cfg["tau_first"]),
                tau_win=float(cfg["tau_win"]),
                alpha_pq=float(cfg["alpha_pq"]),
                sort_by_r2=bool(cfg["sort_by_r2"]),
                dup_nms_thr=float(cfg["dup_nms_thr"]),
            )
            if idxs:
                F = np.vstack([cands[i]["f_vec"] for i in idxs])
                wpq = _greedy_best_match_score(F) / (0.5 * (float(wr["n_gt"]) + float(len(idxs))))
            else:
                wpq = 0.0
            by_well.setdefault(str(wr["well_id"]), []).append(wpq)
        mpq = float(np.mean([float(np.mean(v)) if v else 0.0 for v in by_well.values()]))
        scored.append((mpq, ci, cfg))
    scored.sort(key=lambda t: (-t[0], t[1]))

    best_cfg = scored[0][2]
    best_pq = -1.0
    # Verify top-4 fast configs + nms=0.85 variant of top-2 with official Rust metric on b11 OOF
    cand_cfgs = [(prox, cfg) for prox, _ci, cfg in scored[:4]]
    for prox, _ci, cfg in scored[:2]:
        c_nms = dict(cfg)
        c_nms["dup_nms_thr"] = 0.85
        cand_cfgs.append((prox, c_nms))

    for prox, cfg in cand_cfgs:
        pred_map = _pack_c1_oof_predictions(b11_recs, cfg, b11_wids)
        sub_w = pd.DataFrame({"id": b11_wids, "curves": [pred_map[w] for w in b11_wids]})
        det_w = metric_mod.score_per_well(b11_df, sub_w, "id", details=True, n_jobs=min(8, os.cpu_count() or 1))
        pq_w = float(np.mean([v[0] for v in det_w.values() if v is not None]))
        print(
            f"    [{label}] tf={cfg['tau_first']} tw={cfg['tau_win']} apq={cfg['alpha_pq']} "
            f"sr2={int(cfg['sort_by_r2'])} nms={cfg['dup_nms_thr']} ngt={int(cfg['use_ngt'])} "
            f"proxy={prox:.4f} | b11_OOF={pq_w:.4f}",
            flush=True,
        )
        if pq_w > best_pq:
            best_pq = pq_w
            best_cfg = dict(cfg)

    print(f"  ==> [{label}] SELECTED b11_OOF_PQ={best_pq:.4f} cfg={best_cfg} ({time.time()-t0:.1f}s)", flush=True)
    return ranker, best_cfg, best_pq


_DEV_CTX: dict[str, Any] = {}


def _init_dev_worker(models_pkl: str, stage_specs: list[tuple[str, list[str], bool]]) -> None:
    with open(models_pkl, "rb") as f:
        bundle = pickle.load(f)
    _DEV_CTX.clear()
    _DEV_CTX["bundle"] = bundle
    _DEV_CTX["specs"] = [(nm, frozenset(tags), bool(mr)) for nm, tags, mr in stage_specs]


def _predict_dev_worker(job: tuple[str, str, str, str]) -> tuple[str, str, dict[str, str]]:
    wid, v1_pkl, df2_pkl, frz_pkl = job
    bundle = _DEV_CTX["bundle"]
    rec1 = _load_zpkl(Path(v1_pkl))
    rec2 = _load_zpkl(Path(df2_pkl))
    mode = str(rec1.get("mode", "RGB"))

    extra_frz: list[dict[str, Any]] = []
    if frz_pkl and Path(frz_pkl).is_file():
        recf = _load_zpkl(Path(frz_pkl))
        for tr in recf.get("c10_tracks", []):
            tc = dict(tr)
            tc["source_tag"] = "c4b_c10_frz"
            extra_frz.append(tc)
        for tr in recf.get("ens_tracks", []):
            tc = dict(tr)
            tc["source_tag"] = "c4b_ens_frz"
            extra_frz.append(tc)
        del recf

    all_trs = union_tracks(rec1["df_tracks"], rec2["df_v2_tracks"], rec1["c10_tracks"], rec1["ens_tracks"], extra_frz)
    win_cands = extract_window_candidates(list(all_trs), img_w=int(rec1["img_w"]), min_win_arc=50.0)
    wr_full = []
    for k, cands in sorted(win_cands.items()):
        if not cands:
            continue
        for c in cands:
            c.pop("tree", None)
            t_idx = c.get("track_idx")
            if t_idx is not None and 0 <= int(t_idx) < len(all_trs):
                dm = all_trs[int(t_idx)].get("df_meta")
                if dm is not None:
                    c["df_meta"] = dm
        wr_full.append({"well_id": str(wid), "k": int(k), "n_gt": 0, "mode": mode, "cands": cands})

    preds: dict[str, str] = {}
    for name, allowed_tags, mr in _DEV_CTX["specs"]:
        recs_s = _slice_stage_records(wr_full, allowed_tags, mode_routed_c4b=mr)
        st = bundle["stages"][name]
        preds[name] = _predict_pack_c1_well(st["ranker"], recs_s, st["cfg"])

    del rec1, rec2, all_trs, extra_frz, win_cands, wr_full
    gc.collect()
    return wid, mode, preds


def _test_shift_weighted_pq(
    per_well_pq: dict[str, float],
    mode_by_wid: dict[str, str],
    s4_per_well: dict[str, float] | None,
    seed: int = SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    by_mode: dict[str, list[str]] = {}
    for w, m in mode_by_wid.items():
        if w in per_well_pq:
            by_mode.setdefault(m, []).append(w)

    out: dict[str, Any] = {}
    for sc_name, weights in TEST_SHIFT_SCENARIOS.items():
        # Point estimate
        pt = 0.0
        w_sum = 0.0
        for m, wm in weights.items():
            ws = by_mode.get(m, [])
            if ws:
                pt += wm * float(np.mean([per_well_pq[w] for w in ws]))
                w_sum += wm
        pt /= max(1e-9, w_sum)

        # 10,000 stratified bootstrap draws
        n_boot = 10000
        draws = np.zeros(n_boot, dtype=np.float64)
        deltas = np.zeros(n_boot, dtype=np.float64) if s4_per_well else None
        for m, wm in weights.items():
            ws = by_mode.get(m, [])
            if not ws:
                continue
            vals = np.asarray([per_well_pq[w] for w in ws], dtype=np.float64)
            idx = rng.integers(0, len(ws), size=(n_boot, len(ws)))
            draws += (wm / w_sum) * vals[idx].mean(axis=1)
            if deltas is not None and s4_per_well is not None:
                s4v = np.asarray([s4_per_well[w] for w in ws], dtype=np.float64)
                deltas += (wm / w_sum) * (vals[idx].mean(axis=1) - s4v[idx].mean(axis=1))

        entry: dict[str, Any] = {
            "pq": round(float(pt), 4),
            "ci95": [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)],
        }
        if deltas is not None:
            entry["delta_vs_s4"] = round(float(np.mean(deltas)), 4)
            entry["ci95_delta_vs_s4"] = [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)]
            entry["p_gt_s4"] = round(float((deltas > 0).mean()), 4)
        out[sc_name] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--v1-cache-dir", default="/mnt/e/rogii_cache/df_fusion_v1")
    ap.add_argument("--v2-dir", default="/mnt/e/rogii_cache/df_fusion_v2")
    ap.add_argument("--n-workers", type=int, default=6)
    ap.add_argument("--mode-route-gate", type=float, default=0.003)
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    args = ap.parse_args()

    t_all = time.time()
    check_disk_guard(args.min_free_gb)
    v1_dir = Path(args.v1_cache_dir)
    v2_dir = Path(args.v2_dir)
    v2_dir.mkdir(parents=True, exist_ok=True)

    metric_mod = _load_fast_metric(args.data_root)
    b11_csv = p4b.find("train_curves_b11.csv", args.data_root)
    b12_csv = p4b.find("train_curves_b12.csv", args.data_root)

    df11_all = pd.read_csv(b11_csv, dtype={"id": str})
    df11_all["Usage"] = "Public"
    excluded_b11 = _load_excluded_b11_wells(DEFAULT_B11_EXCLUDE)

    b11_wids = sorted(p.stem for p in (v1_dir / "b11_cache").glob("*.pkl"))
    assert len(b11_wids) == 160
    assert set(b11_wids).isdisjoint(excluded_b11), "b11_eval80 leak!"
    b11_df = df11_all[df11_all["id"].isin(set(b11_wids))].copy().reset_index(drop=True)

    df12_all = pd.read_csv(b12_csv, dtype={"id": str})
    df12_all["Usage"] = "Public"
    seen80, fresh200, dev280, holdout135 = p4b.split_b12_cohorts(df12_all, seed=SEED)
    assert len(holdout135) == 135
    dev_wids = [str(w) for w in dev280["id"]]
    seen80_set = set(seen80["id"].astype(str))
    fresh200_set = set(fresh200["id"].astype(str))
    assert set(dev_wids).isdisjoint(set(holdout135["id"].astype(str))), "holdout135 leak!"

    # Load S4 per-well baseline from v1 report for exact paired bootstrap
    s4_per_well: dict[str, float] | None = None
    s1_per_well: dict[str, float] | None = None
    v1_rep_p = v1_dir / "denseflux_fusion_report.json"
    if v1_rep_p.is_file():
        v1_rep = json.loads(v1_rep_p.read_text(encoding="utf-8"))
        # Check autopsy or report for per-well dicts
        if "per_well_pq" in v1_rep.get("stages", {}).get("S4_Fusion_DF_C4b", {}):
            s4_per_well = {str(k): float(v) for k, v in v1_rep["stages"]["S4_Fusion_DF_C4b"]["per_well_pq"].items()}
        if "per_well_pq" in v1_rep.get("stages", {}).get("S1_P4B5_wise50", {}):
            s1_per_well = {str(k): float(v) for k, v in v1_rep["stages"]["S1_P4B5_wise50"]["per_well_pq"].items()}
    post_p = v1_dir / "dev280_post_stats.json"
    if s4_per_well is None and post_p.is_file():
        ps = json.loads(post_p.read_text(encoding="utf-8"))
        if "per_well" in ps and "S4_Fusion_DF_C4b" in ps["per_well"]:
            s4_per_well = {str(k): float(v) for k, v in ps["per_well"]["S4_Fusion_DF_C4b"].items()}
            s1_per_well = {str(k): float(v) for k, v in ps["per_well"].get("S1_P4B5_wise50", {}).items()}

    # Step 1: Assemble compact per-well b11 union window records on E: (OOM-proof, reusable by Test B!)
    b11_rec_dir = v2_dir / "b11_union_recs"
    b11_rec_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Step 1: Building per-well b11 union window records ({len(b11_wids)} wells, workers={args.n_workers}) ===", flush=True)
    b11_jobs = []
    for wid in b11_wids:
        v1_p = str(v1_dir / "b11_cache" / f"{wid}.pkl")
        df2_p = str(v2_dir / "b11_dfv2_cache" / f"{wid}.pkl")
        frz_p = str(v2_dir / "b11_rgb_frozen_c4b" / f"{wid}.pkl")
        out_rp = str(b11_rec_dir / f"{wid}.zpkl")
        assert os.path.isfile(df2_p), f"Missing b11 dfv2 cache: {df2_p}"
        b11_jobs.append((wid, v1_p, df2_p, frz_p if os.path.isfile(frz_p) else "", out_rp))

    t1 = time.time()
    tot_b11_wins = 0
    with mp.get_context("spawn").Pool(processes=args.n_workers, maxtasksperchild=8) as pool:
        for i, (_wid, nw) in enumerate(pool.imap_unordered(_build_b11_worker, b11_jobs), 1):
            tot_b11_wins += nw
            if i % 40 == 0 or i == len(b11_jobs):
                print(f"  b11 union cached: {i}/{len(b11_jobs)} wells, windows={tot_b11_wins} ({time.time()-t1:.1f}s)", flush=True)

    # Step 2: Fit & evaluate all stages STRICTLY on b11 OOF (1 stage in RAM at a time!)
    print("\n=== Step 2: Training C1 stages STRICTLY on b11 OOF ===", flush=True)
    tags_s4 = frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG, "c4b_c10", "c4b_ens"})
    tags_df2_c4b = frozenset({DF2_MAIN_TAG, DF2_ALT_TAG, DF2_TWIN_TAG, "c4b_c10", "c4b_ens"})
    tags_full = frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG, DF2_MAIN_TAG, DF2_ALT_TAG, DF2_TWIN_TAG, "c4b_c10", "c4b_ens"})

    trained_stages: dict[str, dict[str, Any]] = {}
    b11_oof_scores: dict[str, float] = {}

    stage_plan_b11 = [
        ("C1_A1_S4_UpgradedRanker", tags_s4, False, True, True, True),
        ("C1_A2_DF2_P4_C4b", tags_df2_c4b, False, True, True, True),
        ("C1_A3_DF1_DF2_C4b_wise50", tags_full, False, True, True, True),
        ("C1_A4_DF1_DF2_C4b_ModeRouted", tags_full, True, True, True, True),
    ]

    for name, tags, mr, use_f_r1, use_dup, use_hgb in stage_plan_b11:
        recs_s = _load_sliced_b11_records(b11_rec_dir, b11_wids, tags, mode_routed_c4b=mr)
        rk, cfg, oof_pq = _fit_and_tune_c1_stage(
            name, recs_s, b11_df, b11_wids, metric_mod,
            use_fusion_in_r1=use_f_r1, use_dup_clusters=use_dup, use_hgb_ensemble=use_hgb,
        )
        trained_stages[name] = {"ranker": rk, "cfg": cfg, "b11_oof_pq": oof_pq, "tags": sorted(tags), "mode_routed_c4b": mr}
        b11_oof_scores[name] = oof_pq
        del recs_s
        gc.collect()

    # Strict b11 OOF decision gate for mode-routed C4b!
    delta_mr_b11 = b11_oof_scores["C1_A4_DF1_DF2_C4b_ModeRouted"] - b11_oof_scores["C1_A3_DF1_DF2_C4b_wise50"]
    accept_mode_routed = delta_mr_b11 >= float(args.mode_route_gate)
    print(
        f"\n=== MODE-ROUTED C4b STRICT b11 OOF GATE ===\n"
        f"  C1_A3_DF1_DF2_C4b_wise50     b11 OOF = {b11_oof_scores['C1_A3_DF1_DF2_C4b_wise50']:.4f}\n"
        f"  C1_A4_DF1_DF2_C4b_ModeRouted b11 OOF = {b11_oof_scores['C1_A4_DF1_DF2_C4b_ModeRouted']:.4f}\n"
        f"  Delta = {delta_mr_b11:+.4f} vs gate +{args.mode_route_gate:.4f} -> "
        f"{'ACCEPTED (extracting dev280 RGB frozen C4b)' if accept_mode_routed else 'REJECTED (skipped on dev280 & inference)'}",
        flush=True,
    )

    if accept_mode_routed:
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "extract_c1_dfv2_cache.py"),
            "--mode",
            "dev280-rgb-frozen",
            "--tile-batch",
            "6",
            "--decode-workers",
            "4",
        ]
        subprocess.run(cmd, check=True)

    # Save C1 models atomically before dev280 inference
    models_pkl = v2_dir / "c1_fusion_models.pkl"
    eval_stage_names = ["C1_A1_S4_UpgradedRanker", "C1_A2_DF2_P4_C4b", "C1_A3_DF1_DF2_C4b_wise50"]
    if accept_mode_routed:
        eval_stage_names.append("C1_A4_DF1_DF2_C4b_ModeRouted")

    bundle = {
        "schema": "c1_fusion_v2",
        "git_commit": _git_commit_short(),
        "b11_oof_scores": b11_oof_scores,
        "mode_routed_gate": {
            "delta_b11_oof": round(delta_mr_b11, 5),
            "threshold": float(args.mode_route_gate),
            "accepted": bool(accept_mode_routed),
        },
        "stages": trained_stages,
    }
    _atomic_pickle_dump(models_pkl, bundle)
    print(f"Saved C1 models -> {models_pkl}", flush=True)

    # Step 3: Evaluate on [b12-dev280-nested]
    print(f"\n=== Step 3: Evaluating {len(eval_stage_names)} stages on [b12-dev280-nested] (280 wells) ===", flush=True)
    dev_jobs = []
    for wid in dev_wids:
        v1_p = str(v1_dir / "dev280_cache" / f"{wid}.pkl")
        df2_p = str(v2_dir / "dev280_dfv2_cache" / f"{wid}.pkl")
        frz_p = str(v2_dir / "dev280_rgb_frozen_c4b" / f"{wid}.pkl")
        assert os.path.isfile(df2_p), f"Missing dev280 dfv2 cache: {df2_p}"
        dev_jobs.append((wid, v1_p, df2_p, frz_p if (accept_mode_routed and os.path.isfile(frz_p)) else ""))

    stage_specs = [
        (nm, trained_stages[nm]["tags"], trained_stages[nm]["mode_routed_c4b"])
        for nm in eval_stage_names
    ]

    preds_by_stage: dict[str, dict[str, str]] = {nm: {} for nm in eval_stage_names}
    mode_by_wid: dict[str, str] = {}
    t3 = time.time()
    with mp.get_context("spawn").Pool(
        processes=args.n_workers,
        initializer=_init_dev_worker,
        initargs=(str(models_pkl), stage_specs),
        maxtasksperchild=20,
    ) as pool:
        for i, (wid, mode, pr_map) in enumerate(pool.imap_unordered(_predict_dev_worker, dev_jobs), 1):
            mode_by_wid[wid] = mode
            for nm, js in pr_map.items():
                preds_by_stage[nm][wid] = js
            if i % 50 == 0 or i == len(dev_jobs):
                print(f"  dev280 predicted: {i}/{len(dev_jobs)} ({time.time()-t3:.1f}s)", flush=True)

    # If s4_per_well was not found in v1 report, reconstruct exact S4_Fusion_DF_C4b per-well scores from v1 models!
    if s4_per_well is None:
        print("Recomputing exact S4_Fusion_DF_C4b reference per-well scores from df_fusion_v1/denseflux_fusion_models.pkl...", flush=True)
        from scripts.train_denseflux_fusion_ranker import _predict_pack_well_records
        from src.denseflux_fusion import add_denseflux_fusion_features
        with open(v1_dir / "denseflux_fusion_models.pkl", "rb") as f:
            b_v1 = pickle.load(f)
        st_s4 = b_v1["stages"]["S4_Fusion_DF_C4b"]
        s4_preds = {}
        for wid in dev_wids:
            rec1 = _load_zpkl(v1_dir / "dev280_cache" / f"{wid}.pkl")
            trs = union_tracks(rec1["df_tracks"], rec1["c10_tracks"], rec1["ens_tracks"])
            wc = extract_window_candidates(list(trs), img_w=int(rec1["img_w"]), min_win_arc=50.0)
            recs_s4 = [{"well_id": wid, "k": int(k), "n_gt": 0, "cands": cs} for k, cs in sorted(wc.items()) if cs]
            add_denseflux_fusion_features(recs_s4, tracks=trs)
            for wr in recs_s4:
                for c in wr["cands"]:
                    c.pop("tree", None)
            s4_preds[wid] = _predict_pack_well_records(st_s4["ranker"], recs_s4, tuple(st_s4["cfg"]), wid)
        sub_s4 = pd.DataFrame({"id": dev_wids, "curves": [s4_preds[w] for w in dev_wids]})
        det_s4 = metric_mod.score_per_well(dev280, sub_s4, "id", details=True, n_jobs=min(8, os.cpu_count() or 1))
        s4_per_well = {str(k): float(v[0]) for k, v in det_s4.items() if v is not None}
        print(f"  Reconstructed S4_Fusion_DF_C4b mean PQ = {float(np.mean(list(s4_per_well.values()))):.4f}", flush=True)

    # Step 4: Score every stage with official Rust metric + full breakdowns + paired bootstrap vs S4
    report: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": _git_commit_short(),
        "b11_oof_scores": b11_oof_scores,
        "mode_routed_gate": bundle["mode_routed_gate"],
        "s4_ref_dev280_pq": round(float(np.mean(list(s4_per_well.values()))), 4) if s4_per_well else 0.8024,
        "stages": {},
    }

    print("\n================ C1 [b12-dev280-nested] RESULTS ================", flush=True)
    for nm in eval_stage_names:
        sub = pd.DataFrame({"id": dev_wids, "curves": [preds_by_stage[nm][w] for w in dev_wids]})
        det = metric_mod.score_per_well(dev280, sub, "id", details=True, n_jobs=min(8, os.cpu_count() or 1))
        pw = {str(k): float(v[0]) for k, v in det.items() if v is not None}
        vals = np.asarray([pw[w] for w in dev_wids if w in pw], dtype=np.float64)
        mean_pq = float(vals.mean())
        se = float(vals.std(ddof=1) / math.sqrt(len(vals)))
        s80 = float(np.mean([pw[w] for w in dev_wids if w in seen80_set and w in pw]))
        f200 = float(np.mean([pw[w] for w in dev_wids if w in fresh200_set and w in pw]))

        # Mode breakdown
        by_mode: dict[str, dict[str, Any]] = {}
        for m in sorted(set(mode_by_wid.values())):
            mw = [pw[w] for w in dev_wids if mode_by_wid.get(w) == m and w in pw]
            by_mode[m] = {"n": len(mw), "pq": round(float(np.mean(mw)), 4) if mw else None}

        # Crowding & spur/miss breakdown
        crowd = _window_crowding_breakdown(dev280, preds_by_stage[nm])
        all_sp = []
        all_ms = []
        for bk in ("gt_1_2", "gt_3_5", "gt_6p"):
            if crowd[bk]["n_win"] > 0:
                all_sp.append(crowd[bk]["spur_w"] * crowd[bk]["n_win"])
                all_ms.append(crowd[bk]["miss_w"] * crowd[bk]["n_win"])
        tot_w = sum(crowd[bk]["n_win"] for bk in ("gt_1_2", "gt_3_5", "gt_6p"))
        spur_w = sum(all_sp) / max(1, tot_w)
        miss_w = sum(all_ms) / max(1, tot_w)

        # Paired 10,000 bootstrap vs S4
        boot_s4 = None
        if s4_per_well is not None:
            boot_s4 = paired_bootstrap(s4_per_well, pw, dev_wids, seed=SEED)

        # Test-shift 37.6% non-RGB weighted PQ
        tshift = _test_shift_weighted_pq(pw, mode_by_wid, s4_per_well, seed=SEED)

        f209_pq = pw.get("f2091ad8")
        st_rep = {
            "b11_oof_pq": round(float(b11_oof_scores[nm]), 4),
            "dev280_pq": round(mean_pq, 4),
            "dev280_se": round(se, 4),
            "seen80_pq": round(s80, 4),
            "fresh200_pq": round(f200, 4),
            "spur_w": round(spur_w, 2),
            "miss_w": round(miss_w, 2),
            "by_mode": by_mode,
            "by_crowding": crowd,
            "test_shift_376_nonrgb": tshift,
            "vs_s4_bootstrap": boot_s4,
            "f2091ad8_pq": round(float(f209_pq), 4) if f209_pq is not None else None,
            "cfg": trained_stages[nm]["cfg"],
            "per_well_pq": {k: round(v, 5) for k, v in pw.items()},
        }
        report["stages"][nm] = st_rep

        d_str = ""
        if boot_s4 is not None:
            d_str = f" | vs S4: {boot_s4['delta']:+.4f} CI=[{boot_s4['ci'][0]:+.4f},{boot_s4['ci'][1]:+.4f}] P={boot_s4['p']:.4f}"
        ts50 = tshift["test_shift_50_50_P_1"]["pq"]
        print(
            f"  {nm:30s} | b11={st_rep['b11_oof_pq']:.4f} | dev280={mean_pq:.4f} (s80={s80:.4f} f200={f200:.4f}) "
            f"| testShift50={ts50:.4f} | spur={spur_w:.2f} miss={miss_w:.2f} | gt6p={crowd['gt_6p']['pq']:.4f} "
            f"| f209={st_rep['f2091ad8_pq']}{d_str}",
            flush=True,
        )

    rep_path = v2_dir / "c1_fusion_report.json"
    _atomic_write_text(rep_path, json.dumps(report, indent=2) + "\n")
    print(f"\nSaved full C1 report -> {rep_path} (total {(time.time()-t_all)/60.0:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
