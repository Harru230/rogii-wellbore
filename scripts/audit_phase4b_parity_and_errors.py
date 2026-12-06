"""Phase 4b audit: eval-path vs test-path parity on dev280 wells + exact 7-bucket missed / 6-bucket spurious forensics.

Runs, for the same wells, (a) the evaluation path (`kaggle_phase4b_b11_dev280`) and (b) the test path
(`kaggle_sub_phase4b._sub_p4b_worker`, the code that produces the Public LB submission), scores both with the
official metric and compares them. Forensics reuse the exact `y=0`-aligned window classifier from Phase 3a.
`holdout135` is never touched.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import kaggle_phase3a_prob2x_oracles as p3a  # noqa: E402
import kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
import kaggle_sub_phase4b as sub4b  # noqa: E402

AUDIT_STAGES = ("P4B_4_c4b_dual_rank2r", "P4B_5_full_union_rank2r")
MISSED_BUCKETS = tuple(p3a.MISSED_BUCKETS)
SPUR_BUCKETS = tuple(p3a.SPUR_BUCKETS)
SEED = 2026


def select_parity_well_ids(b12_df: pd.DataFrame, n_wells: int = 50, seed: int = SEED) -> list[str]:
    """Deterministic dev280 subset (seen80 + fresh200 strata); `holdout135` is never selected."""
    seen80, fresh200, _, _ = p4b.split_b12_cohorts(b12_df, seed=seed)
    rng = np.random.default_rng(seed)
    seen_ids = sorted(seen80["id"].astype(str).tolist())
    fresh_ids = sorted(fresh200["id"].astype(str).tolist())
    n_seen = min(len(seen_ids), int(round(n_wells * 80.0 / 280.0)))
    n_fresh = min(len(fresh_ids), max(0, n_wells - n_seen))
    pick_seen = [seen_ids[i] for i in rng.permutation(len(seen_ids))[:n_seen]]
    pick_fresh = [fresh_ids[i] for i in rng.permutation(len(fresh_ids))[:n_fresh]]
    chosen = pick_seen + pick_fresh
    if len(chosen) < n_wells:
        rest = [w for w in seen_ids + fresh_ids if w not in set(chosen)]
        chosen += [rest[i] for i in rng.permutation(len(rest))[: n_wells - len(chosen)]]
    return sorted(chosen)


def _clone_paths(p_paths: dict[str, str], dst_dir: Path) -> dict[str, str]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}
    for k, p in p_paths.items():
        if p and os.path.exists(p):
            dst = dst_dir / f"{k}_{Path(p).name}"
            shutil.copy2(p, dst)
            out[k] = str(dst)
        else:
            out[k] = p
    return out


def _poly_plain(poly: list) -> list:
    return [None if pt is None else [float(pt[0]), float(pt[1])] for pt in poly]


def _score_json(metric_mod, sol_1: pd.DataFrame, wid: str, curves_json: str) -> float | None:
    sub_1 = pd.DataFrame({"id": [wid], "curves": [curves_json]})
    det = metric_mod.score_per_well(sol_1, sub_1, "id", details=True, n_jobs=1)
    row = det.get(wid)
    return None if row is None else float(row[0])


def _eval_stage_curves(ctx: dict[str, Any], ext: dict[str, Any], W: int) -> dict[str, list]:
    tr_k2 = None
    out: dict[str, list] = {}
    tf4, tw4, apq4 = ctx["dual_cfg"]
    out["P4B_4_c4b_dual_rank2r"] = ctx["ranker_dual"].predict_and_pack_curves(
        ext["c10_tracks"] + ext["ens_tracks"], img_w=W, tau_win=tw4, tau_first=tf4, alpha_pq=apq4, round_decimals=0
    )
    ep = ctx["linker"].predict_proba(ext["X_edge"])
    tr_k2 = p4b.solve_dag_mcf_tracks(
        ext["graph"], ext["cand_edges"], ep, tau_edge=float(ctx["tau_edge"]), enable_k2=True,
        backend="auto", min_track_len=80.0, dp_tol=1.0,
    )
    tf5, tw5, apq5 = ctx["union_cfg"]
    out["P4B_5_full_union_rank2r"] = ctx["ranker_union"].predict_and_pack_curves(
        tr_k2 + ext["c10_tracks"] + ext["ens_tracks"], img_w=W, tau_win=tw5, tau_first=tf5, alpha_pq=apq5, round_decimals=0
    )
    out["_tr_k2"] = tr_k2
    return out


def _empty_acc() -> dict[str, Any]:
    return {
        "n_wells": 0,
        "eval_pq": [],
        "sub_pq": [],
        "local_pq": [],
        "abs_pq_diff": [],
        "local_vs_official_diff": [],
        "exact_json_match": 0,
        "n_windows": 0,
        "n_gt_win": 0,
        "n_pred_win": 0,
        "n_matched_win": 0,
        "missed": {k: 0 for k in MISSED_BUCKETS},
        "spur": {k: 0 for k in SPUR_BUCKETS},
        "info_short_gt_lt120": 0,
        "info_6a_multi_gt": 0,
        "info_6b_non_gt_contam": 0,
        "info_7a_linkable": 0,
        "info_7b_other_frag": 0,
        "matched_f": [],
        "pq_if_f1": [],
        "n_single_gt_win": 0,
        "single_gt_pq_sum": 0.0,
        "n_multi_gt_win": 0,
        "multi_gt_pq_sum": 0.0,
    }


def _accumulate(acc: dict[str, Any], st: dict[str, Any]) -> None:
    acc["n_windows"] += int(st["n_windows"])
    acc["n_gt_win"] += int(st["n_gt_win"])
    acc["n_pred_win"] += int(st["n_pred_win"])
    acc["n_matched_win"] += int(st["n_matched_win"])
    for k in MISSED_BUCKETS:
        acc["missed"][k] += int(st["missed_cnt"][k])
    for k in SPUR_BUCKETS:
        acc["spur"][k] += int(st["spur_cnt"][k])
    acc["info_short_gt_lt120"] += int(st["info_short_gt_lt120"])
    acc["info_6a_multi_gt"] += int(st["info_6a_multi_gt"])
    acc["info_6b_non_gt_contam"] += int(st["info_6b_non_gt_contam"])
    acc["info_7a_linkable"] += int(st["info_7a_linkable_B0"])
    acc["info_7b_other_frag"] += int(st["info_7b_other_frag"])
    acc["matched_f"].extend(float(x) for x in st["matched_f"])
    if st.get("well_pq_if_f1") is not None:
        acc["pq_if_f1"].append(float(st["well_pq_if_f1"]))
    acc["n_single_gt_win"] += int(st["n_single_gt_win"])
    acc["single_gt_pq_sum"] += float(st["single_gt_pq_sum"])
    acc["n_multi_gt_win"] += int(st["n_multi_gt_win"])
    acc["multi_gt_pq_sum"] += float(st["multi_gt_pq_sum"])


def _summarize(acc: dict[str, Any]) -> dict[str, Any]:
    mf = np.asarray(acc["matched_f"], dtype=np.float64)
    tot_missed = int(sum(acc["missed"].values()))
    tot_spur = int(sum(acc["spur"].values()))
    nw = max(1, int(acc["n_windows"]))
    return {
        "n_wells": int(acc["n_wells"]),
        "eval_pq_mean": float(np.mean(acc["eval_pq"])) if acc["eval_pq"] else None,
        "sub_pq_mean": float(np.mean(acc["sub_pq"])) if acc["sub_pq"] else None,
        "pq_if_matched_f1_mean": float(np.mean(acc["pq_if_f1"])) if acc["pq_if_f1"] else None,
        "max_abs_pq_diff_eval_vs_sub": float(np.max(acc["abs_pq_diff"])) if acc["abs_pq_diff"] else None,
        "exact_json_matches": int(acc["exact_json_match"]),
        "max_local_vs_official_diff": float(np.max(acc["local_vs_official_diff"])) if acc["local_vs_official_diff"] else None,
        "n_windows": int(acc["n_windows"]),
        "gt_per_win": acc["n_gt_win"] / nw,
        "pred_per_win": acc["n_pred_win"] / nw,
        "matched_per_win": acc["n_matched_win"] / nw,
        "missed_total": tot_missed,
        "spur_total": tot_spur,
        "missed_buckets": {
            k: {"count": int(v), "share": (v / tot_missed if tot_missed else 0.0), "per_win": v / nw}
            for k, v in acc["missed"].items()
        },
        "spur_buckets": {
            k: {"count": int(v), "share": (v / tot_spur if tot_spur else 0.0), "per_win": v / nw}
            for k, v in acc["spur"].items()
        },
        "info_short_gt_lt120": int(acc["info_short_gt_lt120"]),
        "info_6a_multi_gt": int(acc["info_6a_multi_gt"]),
        "info_6b_non_gt_contam": int(acc["info_6b_non_gt_contam"]),
        "info_7a_linkable": int(acc["info_7a_linkable"]),
        "info_7b_other_frag": int(acc["info_7b_other_frag"]),
        "matched_f": {
            "n": int(len(mf)),
            "mean": float(mf.mean()) if len(mf) else None,
            "p10": float(np.percentile(mf, 10)) if len(mf) else None,
            "p25": float(np.percentile(mf, 25)) if len(mf) else None,
            "p50": float(np.percentile(mf, 50)) if len(mf) else None,
            "p75": float(np.percentile(mf, 75)) if len(mf) else None,
        },
        "single_gt_windows": {
            "n": int(acc["n_single_gt_win"]),
            "mean_pq": acc["single_gt_pq_sum"] / max(1, acc["n_single_gt_win"]),
        },
        "multi_gt_windows": {
            "n": int(acc["n_multi_gt_win"]),
            "mean_pq": acc["multi_gt_pq_sum"] / max(1, acc["n_multi_gt_win"]),
        },
    }


def format_report(summary: dict[str, Any], well_ids: list[str]) -> str:
    L: list[str] = []
    par = summary["parity"]
    L.append("=== PHASE 4B AUDIT: EVAL-PATH vs TEST-PATH PARITY + MISSED/SPURIOUS FORENSICS (dev280 subset, holdout135 untouched) ===")
    L.append(f"wells={len(well_ids)} (seed={SEED}) | parity_pass={par['pass']} | max_abs_pq_diff={par['max_abs_pq_diff']:.6f} | "
             f"exact_json_matches={par['exact_json_matches']}/{par['n_stage_wells']} | "
             f"max_local_vs_official_diff={par['max_local_vs_official_diff']:.6f}")
    for sk in AUDIT_STAGES:
        s = summary["stages"][sk]
        L.append(f"\n--- {sk} ---")
        L.append(
            f"eval_pq={s['eval_pq_mean']:.4f} | sub_pq={s['sub_pq_mean']:.4f} | PQ_if_matched_F1=1.0: {s['pq_if_matched_f1_mean']:.4f} | "
            f"windows={s['n_windows']} | GT/win={s['gt_per_win']:.2f} pred/win={s['pred_per_win']:.2f} matched/win={s['matched_per_win']:.2f}"
        )
        mf = s["matched_f"]
        if mf["n"]:
            L.append(f"matched F: n={mf['n']} mean={mf['mean']:.4f} p10={mf['p10']:.4f} p25={mf['p25']:.4f} p50={mf['p50']:.4f} p75={mf['p75']:.4f}")
        L.append(f"single_GT windows n={s['single_gt_windows']['n']} mean_pq={s['single_gt_windows']['mean_pq']:.4f} | "
                 f"multi_GT windows n={s['multi_gt_windows']['n']} mean_pq={s['multi_gt_windows']['mean_pq']:.4f}")
        L.append(f"MISSED total={s['missed_total']} (info_short_gt<120px={s['info_short_gt_lt120']})")
        for k in MISSED_BUCKETS:
            b = s["missed_buckets"][k]
            extra = ""
            if k == "6_chimera_or_merged":
                extra = f" [6a_multi_gt={s['info_6a_multi_gt']}, 6b_non_gt={s['info_6b_non_gt_contam']}]"
            if k == "7_over_fragmented":
                extra = f" [7a_linkable={s['info_7a_linkable']}, 7b_other={s['info_7b_other_frag']}]"
            L.append(f"  {k:24s} {b['count']:7d} ({100.0 * b['share']:5.1f}%) per_win={b['per_win']:.3f}{extra}")
        L.append(f"SPURIOUS total={s['spur_total']}")
        for k in SPUR_BUCKETS:
            b = s["spur_buckets"][k]
            L.append(f"  {k:24s} {b['count']:7d} ({100.0 * b['share']:5.1f}%) per_win={b['per_win']:.3f}")
    return "\n".join(L) + "\n"


def run_audit(
    data_root: str | Path,
    out_dir: str | Path,
    v1_weights: str | Path | None = None,
    v2_weights: str | Path | None = None,
    models_pkl: str | Path | None = None,
    tmp_dir: str | Path = "/tmp/_p4b_audit_prob",
    n_wells: int = 50,
    tile_batch: int = 3,
    skip_sha_check: bool = False,
    well_ids: list[str] | None = None,
) -> dict[str, Any]:
    import torch

    t0 = time.time()
    data_root_s = str(data_root)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tmp_p = Path(tmp_dir)
    shutil.rmtree(tmp_p, ignore_errors=True)
    tmp_p.mkdir(parents=True, exist_ok=True)

    metric_dir = p4b._prepare_metric_dir(data_root_s)
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric as metric_mod

    pkl_path = Path(models_pkl) if models_pkl else Path(p4b.find("phase4b_trained_models.pkl", data_root_s))
    ctx = sub4b.load_phase4b_models_pkl(pkl_path)
    sub4b._init_sub_p4b_worker(str(pkl_path), AUDIT_STAGES[0])

    has_cuda = bool(torch.cuda.is_available())
    device = "cuda:0" if has_cuda else "cpu"
    v1_path = Path(v1_weights) if v1_weights else Path(p4b.find("resnet34d_b01_b10_ema.pt", data_root_s))
    v2_path = Path(v2_weights) if v2_weights else Path(p4b.find("convnext_tiny_v2_b01_b10_ema.pt", data_root_s))
    v1_sha = p4b.sha256_file(v1_path)
    v2_sha = p4b.sha256_file(v2_path)
    if not skip_sha_check:
        assert v1_sha.startswith(p4b.EXPECTED_V1_SHA_PREFIX), f"v1 SHA mismatch: {v1_sha}"
        assert v2_sha.startswith(p4b.EXPECTED_V2_SHA_PREFIX), f"v2 SHA mismatch: {v2_sha}"
    ck1 = torch.load(v1_path, map_location="cpu", weights_only=False)
    net1 = p4b.build_resnet34d_unet(pretrained=False)
    net1.load_state_dict(ck1["model"] if (isinstance(ck1, dict) and "model" in ck1) else ck1)
    net1 = net1.to(device).eval()
    ck2 = torch.load(v2_path, map_location="cpu", weights_only=False)
    net2 = p4b.build_convnext_v2_unet(pretrained=False)
    net2.load_state_dict(ck2["model"] if (isinstance(ck2, dict) and "model" in ck2) else ck2)
    net2 = net2.to(device).eval()
    del ck1, ck2
    gc.collect()

    b12_csv = p4b.find("train_curves_b12.csv", data_root_s)
    b12_imgs = p4b.find("train_images_b12", data_root_s)
    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    _, _, dev280, holdout135 = p4b.split_b12_cohorts(sol_full, seed=SEED)
    dev_ids_all = set(dev280["id"].astype(str))
    hold_ids = set(holdout135["id"].astype(str))
    ids = list(well_ids) if well_ids else select_parity_well_ids(sol_full, n_wells=n_wells, seed=SEED)
    assert set(ids).isdisjoint(hold_ids), "holdout135 well selected for audit!"
    assert set(ids) <= dev_ids_all, "audit well outside dev280!"
    row_by_id = {str(r.id): r for r in sol_full.itertuples(index=False)}

    accs = {sk: _empty_acc() for sk in AUDIT_STAGES}
    print(f"Phase 4b audit: {len(ids)} wells | device={device} | v1={v1_sha[:8]} v2={v2_sha[:8]} | pkl={pkl_path.name}", flush=True)

    for wi, wid in enumerate(ids, start=1):
        row = row_by_id[wid]
        img_p = os.path.join(b12_imgs, f"{wid}.tif")
        gt_c, gt_z = row.curves, row.zone
        p_paths = p4b.predict_well_5maps(img_p, net1, net2, device, int(tile_batch), str(tmp_p))
        sub_paths = {sk: _clone_paths(p_paths, tmp_p / f"clone_{sk}") for sk in AUDIT_STAGES}
        maps = p4b._load_and_unlink_5maps(p_paths)
        from PIL import Image
        with Image.open(img_p) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        H, W = img.shape[:2]
        z_ok = isinstance(gt_z, str) and bool(gt_z.strip())
        zone_json = gt_z if z_ok else json.dumps([[0.0, 0.0, float(W), float(H)]])
        sol_1 = pd.DataFrame({"id": [wid], "curves": [gt_c], "zone": [zone_json], "Usage": ["Public"]})
        zone_arr = np.asarray(json.loads(zone_json), dtype=np.float64)
        gt_list = json.loads(gt_c) if isinstance(gt_c, str) else gt_c

        ext = p4b._extract_graph_and_c4b_tracks(img, maps)
        stage_curves = _eval_stage_curves(ctx, ext, W)
        tr_k2 = stage_curves.pop("_tr_k2")
        raw_pool = {
            "P4B_4_c4b_dual_rank2r": ext["c10_tracks"] + ext["ens_tracks"],
            "P4B_5_full_union_rank2r": tr_k2 + ext["c10_tracks"] + ext["ens_tracks"],
        }
        prob_u8 = np.maximum(maps["v2_c10"], maps["ens_mix"])
        fg_p20 = prob_u8 >= int(round(0.20 * 255))
        fg_hyst = p4b.hysteresis_mask(maps["v2_c10"], 0.60, 0.36) | p4b.hysteresis_mask(maps["ens_mix"], 0.63, 0.40)

        for sk in AUDIT_STAGES:
            eval_json = p4b._format_curves_json(stage_curves[sk])
            sub4b._SUB_CTX["stage"] = sk
            _, sub_json, _ = sub4b._sub_p4b_worker((wid, img_p, sub_paths[sk]))
            eval_pq = _score_json(metric_mod, sol_1, wid, eval_json)
            sub_pq = _score_json(metric_mod, sol_1, wid, sub_json)
            a = accs[sk]
            a["n_wells"] += 1
            a["eval_pq"].append(eval_pq if eval_pq is not None else 0.0)
            a["sub_pq"].append(sub_pq if sub_pq is not None else 0.0)
            a["abs_pq_diff"].append(abs((eval_pq or 0.0) - (sub_pq or 0.0)))
            a["exact_json_match"] += int(eval_json == sub_json)

            raw_entries = [(0.0, 0.0, _poly_plain(t["poly"])) for t in raw_pool[sk] if t.get("poly")]
            st, _ = p3a.analyze_prob2x_windows_exact(
                gt_list, json.loads(eval_json), raw_entries, prob_u8, fg_p20, fg_hyst, zone_arr, img,
            )
            if st.get("well_pq") is not None and eval_pq is not None:
                a["local_pq"].append(float(st["well_pq"]))
                a["local_vs_official_diff"].append(abs(float(st["well_pq"]) - float(eval_pq)))
            _accumulate(a, st)

        maps.clear()
        del img, ext, stage_curves
        gc.collect()
        for sk in AUDIT_STAGES:
            shutil.rmtree(tmp_p / f"clone_{sk}", ignore_errors=True)
        if wi <= 3 or wi % 10 == 0 or wi == len(ids):
            e4 = np.mean(accs[AUDIT_STAGES[0]]["eval_pq"])
            e5 = np.mean(accs[AUDIT_STAGES[1]]["eval_pq"])
            print(f"  [audit] {wi}/{len(ids)} wells ({(time.time() - t0) / 60:.1f} min) running eval_pq P4B_4={e4:.4f} P4B_5={e5:.4f}", flush=True)

    stages_summary = {sk: _summarize(accs[sk]) for sk in AUDIT_STAGES}
    max_diff = max(float(stages_summary[sk]["max_abs_pq_diff_eval_vs_sub"] or 0.0) for sk in AUDIT_STAGES)
    n_exact = sum(int(stages_summary[sk]["exact_json_matches"]) for sk in AUDIT_STAGES)
    n_stage_wells = sum(int(stages_summary[sk]["n_wells"]) for sk in AUDIT_STAGES)
    max_local = max(float(stages_summary[sk]["max_local_vs_official_diff"] or 0.0) for sk in AUDIT_STAGES)
    summary = {
        "well_ids": ids,
        "parity": {
            "pass": bool(max_diff <= 1e-9 and n_exact == n_stage_wells),
            "max_abs_pq_diff": max_diff,
            "exact_json_matches": n_exact,
            "n_stage_wells": n_stage_wells,
            "max_local_vs_official_diff": max_local,
        },
        "stages": stages_summary,
        "minutes": (time.time() - t0) / 60.0,
        "v1_sha": v1_sha,
        "v2_sha": v2_sha,
    }
    report = format_report(summary, ids)
    (out_p / "phase4b_parity_and_errors_report.txt").write_text(report, encoding="utf-8")
    (out_p / "phase4b_parity_and_errors_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(report, flush=True)
    shutil.rmtree(tmp_p, ignore_errors=True)
    return summary


def run_smoke_synthetic() -> None:
    sub4b._install_mock_torch_if_needed()
    import cv2
    import torch
    from PIL import Image

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        data_p = td_p / "data"
        out_p = td_p / "out"
        for sub in ("train_images_b11", "train_images_b12"):
            (data_p / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).resolve().parents[1] / "src" / "curve_pq.py", data_p / "metric.py")
        w1_p, w2_p = td_p / "v1_smoke.pt", td_p / "v2_smoke.pt"
        torch.save({"model": p4b.build_resnet34d_unet(pretrained=False).state_dict(), "is_ema": True}, w1_p)
        torch.save({"model": p4b.build_convnext_v2_unet(pretrained=False).state_dict(), "is_ema": True}, w2_p)

        def _make_well(split_dir: Path, wid: str):
            H, W = 384, 320
            img = np.full((H, W, 3), 250, dtype=np.uint8)
            ys = np.linspace(30.0, 340.0, 220)
            c1 = np.column_stack([110.0 + 40.0 * np.sin((ys - 30.0) / 80.0), ys])
            c2 = np.column_stack([210.0 - 40.0 * np.sin((ys - 30.0) / 80.0), ys])
            for arr, col in ((c1, (20, 20, 220)), (c2, (220, 20, 20))):
                pts_i = np.rint(arr).astype(np.int32)
                for p0, p1 in zip(pts_i[:-1], pts_i[1:]):
                    cv2.line(img, tuple(p0), tuple(p1), col, 2)
            Image.fromarray(img).save(split_dir / f"{wid}.tif")
            return wid, json.dumps([np.rint(c1).astype(int).tolist(), np.rint(c2).astype(int).tolist()]), json.dumps([[0, 0, W, H]])

        b11_rows = [_make_well(data_p / "train_images_b11", f"sb11_{i}") for i in range(3)]
        b12_rows = [_make_well(data_p / "train_images_b12", f"sb12_{i}") for i in range(2)]
        pd.DataFrame(b11_rows, columns=["id", "curves", "zone"]).to_csv(data_p / "train_curves_b11.csv", index=False)
        pd.DataFrame(b12_rows, columns=["id", "curves", "zone"]).to_csv(data_p / "train_curves_b12.csv", index=False)

        p4b.run_phase4b(
            out_dir=out_p, data_root=data_p, v1_weights=w1_p, v2_weights=w2_p, tmp_prob_dir=td_p / "tmp_prob",
            cpu_workers=1, max_inflight=1, tile_batch=2, n_b11_limit=3, b12_limit=2, skip_sha_check=True,
        )
        summary = run_audit(
            data_root=data_p, out_dir=td_p / "audit_out", v1_weights=w1_p, v2_weights=w2_p,
            models_pkl=out_p / "phase4b_trained_models.pkl", tmp_dir=td_p / "audit_tmp", n_wells=2,
            tile_batch=2, skip_sha_check=True,
        )
        par = summary["parity"]
        assert par["pass"], par
        assert par["max_abs_pq_diff"] == 0.0, par
        assert par["exact_json_matches"] == par["n_stage_wells"] == 2 * len(AUDIT_STAGES), par
        assert par["max_local_vs_official_diff"] < 1e-9, par
        for sk in AUDIT_STAGES:
            st = summary["stages"][sk]
            assert st["n_windows"] > 0
            assert set(st["missed_buckets"]) == set(MISSED_BUCKETS)
            assert set(st["spur_buckets"]) == set(SPUR_BUCKETS)
        print("PHASE4B_AUDIT_SMOKE_OK!", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 4b eval-vs-test parity + missed/spurious forensics")
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--out-dir", default="/kaggle/working")
    ap.add_argument("--v1-weights", default=None)
    ap.add_argument("--v2-weights", default=None)
    ap.add_argument("--models-pkl", default=None)
    ap.add_argument("--tmp-dir", default="/tmp/_p4b_audit_prob")
    ap.add_argument("--n-wells", type=int, default=50)
    ap.add_argument("--tile-batch", type=int, default=3)
    ap.add_argument("--cpu-workers", type=int, default=1, help="accepted for orchestrator symmetry; audit runs sequentially")
    ap.add_argument("--max-inflight", type=int, default=1, help="accepted for orchestrator symmetry; audit runs sequentially")
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--smoke-synthetic", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.smoke_synthetic:
        run_smoke_synthetic()
        return
    run_audit(
        data_root=args.data_root, out_dir=args.out_dir, v1_weights=args.v1_weights, v2_weights=args.v2_weights,
        models_pkl=args.models_pkl, tmp_dir=args.tmp_dir, n_wells=args.n_wells, tile_batch=args.tile_batch,
        skip_sha_check=args.skip_sha_check,
    )


if __name__ == "__main__":
    main()
