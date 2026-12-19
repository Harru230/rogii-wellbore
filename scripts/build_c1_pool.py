"""Build compact C1 candidate pools (top-N by ranker r2 per window) for DAgger hybrid ranker.

Modes:
  dev280 : candidates assembled like train_c1_fusion._predict_dev_worker, scored by the saved A1 ranker.
  b11    : refit A1 ranker with 5-fold OOF on the 160 b11 wells (same recipe as train_c1_fusion), keep OOF r1/r2.

Output: <out>/c1_pool/<split>/<wid>.pkl  = {"wid","mode","img_w","wins":{k:{"cands":[...],"est_ngt":f}}}
Strictly read-only toward df_fusion_v1/v2; never touches holdout135.
"""
from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.train_c1_fusion import _load_sliced_b11_records, _slice_stage_records  # noqa: E402
from scripts.train_denseflux_fusion_ranker import DEFAULT_B11_EXCLUDE, SEED, _load_zpkl  # noqa: E402
from scripts.train_phase5_fusion_ranker import _load_excluded_b11_wells  # noqa: E402
from src.c1_fusion_ranker import C1_FUSION_FEATURE_NAMES, C1WindowRanker2Round, select_expected_pq_indices  # noqa: E402
from src.denseflux_fusion import DF_ALT_TAG, DF_MAIN_TAG, DF_TWIN_TAG  # noqa: E402
from src.phase4_linker_ranker import extract_window_candidates  # noqa: E402
from src.phase5_streams import union_tracks  # noqa: E402

TOPN = 24
A1_CFG = {"tau_first": 0.14, "tau_win": 0.36, "alpha_pq": 0.0, "sort_by_r2": False, "dup_nms_thr": 0.85, "use_ngt": True}
TAGS_S4 = frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG, "c4b_c10", "c4b_ens"})
V1 = Path("/mnt/e/rogii_cache/df_fusion_v1")
V2 = Path("/mnt/e/rogii_cache/df_fusion_v2")


def _atomic_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_bytes(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(tmp, path)


def pack_window(c_ord: list[dict[str, Any]], r1: list[float], r2: list[float], est_ngt: float) -> dict[str, Any]:
    """Keep top-N by r2; flag the cands that C1_A1 (frozen cfg) would select."""
    sel = set(
        select_expected_pq_indices(
            c_ord, list(r1), list(r2), est_ngt=est_ngt,
            tau_first=A1_CFG["tau_first"], tau_win=A1_CFG["tau_win"], alpha_pq=A1_CFG["alpha_pq"],
            sort_by_r2=A1_CFG["sort_by_r2"], dup_nms_thr=A1_CFG["dup_nms_thr"],
        )
    )
    order = sorted(range(len(c_ord)), key=lambda i: (-float(r2[i]), i))
    keep = sorted(set(order[:TOPN]) | sel, key=lambda i: (-float(r2[i]), i))
    cands = []
    for rank, i in enumerate(keep):
        c = c_ord[i]
        cands.append({
            "parts": [np.asarray(p, dtype=np.float32) for p in c["parts"]],
            "r1": float(r1[i]), "r2": float(r2[i]), "a1_sel": int(i in sel), "tag": str(c.get("source_tag", "")),
            "rank_r2": rank,
        })
    return {"cands": cands, "est_ngt": float(est_ngt), "n_total": len(c_ord)}


_CTX: dict[str, Any] = {}


def _init(models_pkl: str) -> None:
    with open(models_pkl, "rb") as f:
        b = pickle.load(f)
    st = b["stages"]["C1_A1_S4_UpgradedRanker"]
    ranker = st["ranker"]
    ranker.set_single_thread_inference()
    _CTX["ranker"] = ranker
    _CTX["cfg"] = st["cfg"]


def _dev_worker(job: tuple[str, str, str, str]) -> tuple[str, int]:
    wid, v1_pkl, df2_pkl, out = job
    if Path(out).is_file():
        return wid, -1
    rec1 = _load_zpkl(Path(v1_pkl))
    rec2 = _load_zpkl(Path(df2_pkl))
    mode = str(rec1.get("mode", "RGB"))
    all_trs = union_tracks(rec1["df_tracks"], rec2["df_v2_tracks"], rec1["c10_tracks"], rec1["ens_tracks"], [])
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
    recs = _slice_stage_records(wr_full, TAGS_S4, mode_routed_c4b=False)
    wins: dict[int, Any] = {}
    for k, c_ord, r1, r2, est_ngt in _CTX["ranker"].score_well_windows_batched(recs):
        wins[int(k)] = pack_window(c_ord, r1.tolist(), r2.tolist(), float(est_ngt))
    _atomic_dump(Path(out), {"wid": wid, "mode": mode, "img_w": int(rec1["img_w"]), "wins": wins})
    del rec1, rec2, all_trs, wr_full, recs
    gc.collect()
    return wid, len(wins)


def run_dev280(out_root: Path, workers: int) -> None:
    import scripts.train_denseflux_fusion_ranker as dfr  # noqa: F401

    data_root = "/home/adamp/rogii_data"
    b12 = pd.read_csv(p4b.find("train_curves_b12.csv", data_root), dtype={"id": str})
    b12["Usage"] = "Public"
    _s80, _f200, dev280, holdout = p4b.split_b12_cohorts(b12, seed=SEED)
    assert len(holdout) == 135 and set(dev280["id"].astype(str)).isdisjoint(set(holdout["id"].astype(str)))
    wids = [str(w) for w in dev280["id"]]
    jobs = [(w, str(V1 / "dev280_cache" / f"{w}.pkl"), str(V2 / "dev280_dfv2_cache" / f"{w}.pkl"),
             str(out_root / "c1_pool" / "dev280" / f"{w}.pkl")) for w in wids]
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(str(V2 / "c1_fusion_models.pkl"),), maxtasksperchild=20) as pool:
        for i, (w, n) in enumerate(pool.imap_unordered(_dev_worker, jobs), 1):
            if i % 20 == 0 or i == len(jobs):
                print(f"  dev280 c1 pool {i}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)


def run_b11(out_root: Path) -> None:
    b11_wids = sorted(p.stem for p in (V1 / "b11_cache").glob("*.pkl"))
    assert len(b11_wids) == 160
    assert set(b11_wids).isdisjoint(_load_excluded_b11_wells(DEFAULT_B11_EXCLUDE)), "b11_eval80 leak!"
    t0 = time.time()
    recs = _load_sliced_b11_records(V2 / "b11_union_recs", b11_wids, TAGS_S4, mode_routed_c4b=False)
    print(f"loaded {len(recs)} b11 windows ({time.time()-t0:.0f}s)", flush=True)
    ranker = C1WindowRanker2Round(
        seed=SEED, use_fusion_in_r1=True, use_dup_clusters=True, use_hgb_ensemble=True, w_lgb=0.60,
        extra_feature_names=C1_FUSION_FEATURE_NAMES,
    )
    ranker.fit_oof(recs, n_splits=5)
    print(f"fit_oof done ({time.time()-t0:.0f}s)", flush=True)
    by_w: dict[str, dict[int, Any]] = {w: {} for w in b11_wids}
    modes: dict[str, str] = {}
    for wr in recs:
        c_ord = wr.get("_ord_cands", [])
        if not c_ord:
            continue
        r1 = [float(c.get("oof_r1", 1.0)) for c in c_ord]
        r2 = [float(c.get("oof_r2", 0.0)) for c in c_ord]
        by_w[str(wr["well_id"])][int(wr["k"])] = pack_window(c_ord, r1, r2, float(wr.get("_oof_ngt", 1.0)))
        modes[str(wr["well_id"])] = str(wr.get("mode", "RGB"))
    for w in b11_wids:
        _atomic_dump(out_root / "c1_pool" / "b11" / f"{w}.pkl", {"wid": w, "mode": modes.get(w, "RGB"), "img_w": 0, "wins": by_w[w]})
    print(f"b11 c1 pool saved ({time.time()-t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev280", "b11"], required=True)
    ap.add_argument("--out-root", default="/mnt/e/rogii_cache/s2c_full_cache/dagger_v1")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    out_root = Path(a.out_root)
    if a.split == "dev280":
        run_dev280(out_root, a.workers)
    else:
        run_b11(out_root)


if __name__ == "__main__":
    main()
