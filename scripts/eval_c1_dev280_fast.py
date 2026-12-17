"""Fast batched `[b12-dev280-nested]` evaluation of saved `c1_fusion_models.pkl` (~3 min vs 2.3h!)."""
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

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.train_c1_fusion import _slice_stage_records, _test_shift_weighted_pq  # noqa: E402
from scripts.train_denseflux_fusion_ranker import (  # noqa: E402
    SEED,
    _load_fast_metric,
    _load_zpkl,
    _window_crowding_breakdown,
)
from scripts.train_phase5_fusion_ranker import _atomic_write_text, _git_commit_short, paired_bootstrap  # noqa: E402
from src.c1_fusion_ranker import select_expected_pq_indices  # noqa: E402
from src.phase4_linker_ranker import extract_window_candidates  # noqa: E402
from src.phase5_streams import union_tracks  # noqa: E402

_CTX: dict[str, Any] = {}


def _init_w(models_pkl: str, stage_specs: list[tuple[str, list[str], bool]]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    with open(models_pkl, "rb") as f:
        bundle = pickle.load(f)
    _CTX.clear()
    _CTX["bundle"] = bundle
    _CTX["specs"] = [(nm, frozenset(tags), bool(mr)) for nm, tags, mr in stage_specs]


def _predict_w(job: tuple[str, str, str]) -> tuple[str, str, dict[str, str]]:
    wid, v1_pkl, df2_pkl = job
    bundle = _CTX["bundle"]
    rec1 = _load_zpkl(Path(v1_pkl))
    rec2 = _load_zpkl(Path(df2_pkl))
    mode = str(rec1.get("mode", "RGB"))

    all_trs = union_tracks(rec1["df_tracks"], rec2["df_v2_tracks"], rec1["c10_tracks"], rec1["ens_tracks"])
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
    for name, allowed_tags, mr in _CTX["specs"]:
        recs_s = _slice_stage_records(wr_full, allowed_tags, mode_routed_c4b=mr)
        st = bundle["stages"][name]
        ranker = st["ranker"]
        cfg = st["cfg"]
        scored_wins = ranker.score_well_windows_batched(recs_s)
        by_win: dict[int, list[list[np.ndarray]]] = {}
        for k, c_ord, r1, r2, est_ngt in scored_wins:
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
            preds[name] = "[]"
        else:
            curves, _ = p4b.pack_window_pieces_to_slots(by_win, round_decimals=0)
            preds[name] = p4b._format_curves_json(curves)

    del rec1, rec2, all_trs, win_cands, wr_full
    gc.collect()
    return wid, mode, preds


def main() -> None:
    t0 = time.time()
    data_root = "/home/adamp/rogii_data"
    v1_dir = Path("/mnt/e/rogii_cache/df_fusion_v1")
    v2_dir = Path("/mnt/e/rogii_cache/df_fusion_v2")
    models_pkl = v2_dir / "c1_fusion_models.pkl"

    with open(models_pkl, "rb") as f:
        bundle = pickle.load(f)

    metric_mod = _load_fast_metric(data_root)
    b12_csv = p4b.find("train_curves_b12.csv", data_root)
    df12_all = pd.read_csv(b12_csv, dtype={"id": str})
    df12_all["Usage"] = "Public"
    seen80, fresh200, dev280, holdout135 = p4b.split_b12_cohorts(df12_all, seed=SEED)
    assert len(holdout135) == 135
    dev_wids = [str(w) for w in dev280["id"]]
    seen80_set = set(seen80["id"].astype(str))
    fresh200_set = set(fresh200["id"].astype(str))
    assert set(dev_wids).isdisjoint(set(holdout135["id"].astype(str))), "holdout135 leak!"

    eval_stage_names = ["C1_A1_S4_UpgradedRanker", "C1_A2_DF2_P4_C4b", "C1_A3_DF1_DF2_C4b_wise50"]
    stage_specs = [(nm, bundle["stages"][nm]["tags"], bundle["stages"][nm]["mode_routed_c4b"]) for nm in eval_stage_names]
    jobs = [(wid, str(v1_dir / "dev280_cache" / f"{wid}.pkl"), str(v2_dir / "dev280_dfv2_cache" / f"{wid}.pkl")) for wid in dev_wids]

    preds_by_stage: dict[str, dict[str, str]] = {nm: {} for nm in eval_stage_names}
    mode_by_wid: dict[str, str] = {}

    preds_cache_p = v2_dir / "c1_dev280_preds_cache.pkl"
    if preds_cache_p.is_file():
        with open(preds_cache_p, "rb") as f:
            pc = pickle.load(f)
        preds_by_stage = pc["preds_by_stage"]
        mode_by_wid = pc["mode_by_wid"]
        print(f"Loaded cached dev280 predictions from {preds_cache_p}", flush=True)
    else:
        print(f"=== Fast Batched C1 [b12-dev280-nested] Eval (280 wells, 4 workers, OMP=1) ===", flush=True)
        with mp.get_context("spawn").Pool(
            processes=4,
            initializer=_init_w,
            initargs=(str(models_pkl), stage_specs),
            maxtasksperchild=20,
        ) as pool:
            for i, (wid, mode, pr_map) in enumerate(pool.imap_unordered(_predict_w, jobs), 1):
                mode_by_wid[wid] = mode
                for nm, js in pr_map.items():
                    preds_by_stage[nm][wid] = js
                if i % 50 == 0 or i == len(jobs):
                    print(f"  dev280 predicted: {i}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)
        with open(preds_cache_p, "wb") as f:
            pickle.dump({"preds_by_stage": preds_by_stage, "mode_by_wid": mode_by_wid}, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Load exact S4_Fusion_DF_C4b reference per-well scores (0.01s from dev280_post_stats.json!)
    s4_per_well: dict[str, float] | None = None
    post_p = v1_dir / "dev280_post_stats.json"
    if post_p.is_file():
        ps = json.loads(post_p.read_text(encoding="utf-8"))
        pw_map = ps.get("per_well_pq") or ps.get("per_well") or {}
        if "S4_Fusion_DF_C4b" in pw_map:
            s4_per_well = {str(k): float(v) for k, v in pw_map["S4_Fusion_DF_C4b"].items()}
    if s4_per_well is None:
        v1_rep = json.loads((v1_dir / "denseflux_fusion_report.json").read_text(encoding="utf-8"))
        if "per_well_pq" in v1_rep.get("stages", {}).get("S4_Fusion_DF_C4b", {}):
            s4_per_well = {str(k): float(v) for k, v in v1_rep["stages"]["S4_Fusion_DF_C4b"]["per_well_pq"].items()}
    if s4_per_well is None:
        print("Reconstructing exact S4_Fusion_DF_C4b per-well scores...", flush=True)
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
        det_s4 = metric_mod.score_per_well(dev280, sub_s4, "id", details=True, n_jobs=6)
        s4_per_well = {str(k): float(v[0]) for k, v in det_s4.items() if v is not None}

    report: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": _git_commit_short(),
        "b11_oof_scores": bundle["b11_oof_scores"],
        "mode_routed_gate": bundle["mode_routed_gate"],
        "s4_ref_dev280_pq": round(float(np.mean(list(s4_per_well.values()))), 4) if s4_per_well else 0.8024,
        "stages": {},
    }

    print("\n================ C1 [b12-dev280-nested] ANCHOR RESULTS ================", flush=True)
    for nm in eval_stage_names:
        sub = pd.DataFrame({"id": dev_wids, "curves": [preds_by_stage[nm][w] for w in dev_wids]})
        det = metric_mod.score_per_well(dev280, sub, "id", details=True, n_jobs=6)
        pw = {str(k): float(v[0]) for k, v in det.items() if v is not None}
        vals = np.asarray([pw[w] for w in dev_wids if w in pw], dtype=np.float64)
        mean_pq = float(vals.mean())
        se = float(vals.std(ddof=1) / math.sqrt(len(vals)))
        s80 = float(np.mean([pw[w] for w in dev_wids if w in seen80_set and w in pw]))
        f200 = float(np.mean([pw[w] for w in dev_wids if w in fresh200_set and w in pw]))

        by_mode = {}
        for m in sorted(set(mode_by_wid.values())):
            mw = [pw[w] for w in dev_wids if mode_by_wid.get(w) == m and w in pw]
            by_mode[m] = {"n": len(mw), "pq": round(float(np.mean(mw)), 4) if mw else None}

        crowd = _window_crowding_breakdown(dev280, preds_by_stage[nm])
        tot_w = sum(crowd[bk]["n_win"] for bk in ("gt_1_2", "gt_3_5", "gt_6p"))
        spur_w = sum(crowd[bk]["spur_w"] * crowd[bk]["n_win"] for bk in ("gt_1_2", "gt_3_5", "gt_6p") if crowd[bk]["n_win"] > 0) / max(1, tot_w)
        miss_w = sum(crowd[bk]["miss_w"] * crowd[bk]["n_win"] for bk in ("gt_1_2", "gt_3_5", "gt_6p") if crowd[bk]["n_win"] > 0) / max(1, tot_w)

        boot_s4 = None
        if s4_per_well is not None:
            boot_s4 = paired_bootstrap(s4_per_well, pw, dev_wids, seed=SEED)
        tshift = _test_shift_weighted_pq(pw, mode_by_wid, s4_per_well, seed=SEED)
        f209 = pw.get("f2091ad8")

        st_rep = {
            "b11_oof_pq": round(float(bundle["b11_oof_scores"][nm]), 4),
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
            "f2091ad8_pq": round(float(f209), 4) if f209 is not None else None,
            "cfg": bundle["stages"][nm]["cfg"],
            "per_well_pq": {k: round(v, 5) for k, v in pw.items()},
        }
        report["stages"][nm] = st_rep
        d_str = f" | vs S4: {boot_s4['delta']:+.4f} CI=[{boot_s4['ci'][0]:+.4f},{boot_s4['ci'][1]:+.4f}] P={boot_s4['p']:.4f}" if boot_s4 else ""
        ts50 = tshift["test_shift_50_50_P_1"]["pq"]
        print(
            f"  {nm:28s} | b11={st_rep['b11_oof_pq']:.4f} | dev280={mean_pq:.4f} (s80={s80:.4f} f200={f200:.4f}) "
            f"| testShift50={ts50:.4f} | g12={crowd['gt_1_2']['pq']:.4f} g35={crowd['gt_3_5']['pq']:.4f} g6p={crowd['gt_6p']['pq']:.4f} "
            f"| spur={spur_w:.2f} miss={miss_w:.2f} | f209={st_rep['f2091ad8_pq']}{d_str}",
            flush=True,
        )

    rep_path = v2_dir / "c1_fusion_report.json"
    _atomic_write_text(rep_path, json.dumps(report, indent=2) + "\n")
    print(f"\nSaved C1 anchor report -> {rep_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
