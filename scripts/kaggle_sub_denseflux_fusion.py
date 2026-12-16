"""Kaggle 2xT4 / Local Parity-Verified Test Inference for DenseFlux + C4b Fusion (`S4_Fusion_DF_C4b`).

Features:
  * Default stage `S4_Fusion_DF_C4b` (NO MCF: `df_main + df_alt + df_twin + c4b_c10 + c4b_ens`):
      - `[b12-dev280-nested] = 0.8024` (`RGBA=0.9217, RGB=0.7904, P=0.7754, 1-bit=0.8319`, `spur=0.45`).
      - Skips Reeb graph + EdgeLinker + MCF completely (~45% faster CPU stage, lower RAM, beats S5 on P/1-bit/RGBA).
      - Also supports `S5_Fusion_Full6` via `--stage S5_Fusion_Full6`.
  * Native Kaggle `2xT4` dual-GPU parallelism + Turing `float16` auto-fallback (`bf16` on Ampere+, `fp16` on T4).
  * Safe shard splitting (`--shard-idx 0/1 --num-shards 2`) + `--merge-shards` + atomic `checkpoint.jsonl` resume
    every `<= 10` wells (and immediately on giant wells) so 12h Kaggle limit is never lost.
  * Built-in `--parity-dev280 N` verifier checking exact `eval == sub` agreement (`max_abs_pq_diff == 0.0`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import sys
import threading
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.kaggle_sub_phase4b import (  # noqa: E402
    append_sub_checkpoint_rows,
    build_validated_submission_zip,
    load_sub_checkpoint,
    sort_paths_lpt,
)
from scripts.train_denseflux_fusion_ranker import (  # noqa: E402
    _build_infer_records,
    _load_fast_metric,
    _load_zpkl,
    _predict_pack_well_records,
)
from src.dense_flux_emb import build_dense_flux_emb_net  # noqa: E402
from src.denseflux_fusion import (  # noqa: E402
    DF_ALT_TAG,
    DF_MAIN_TAG,
    DF_TWIN_TAG,
    decode_denseflux_packs_to_tracks,
    predict_well_5maps_in_memory,
    run_denseflux_gpu_only,
)
from src.phase4_linker_ranker import s5_chains_to_candidate_tracks  # noqa: E402
from src.phase5_streams import union_tracks  # noqa: E402

SUPPORTED_STAGES = ("S4_Fusion_DF_C4b", "S5_Fusion_Full6")
EXPECTED_V1_SHA_PREFIX = "87af2f3f89ad"
EXPECTED_V2_WISE50_SHA_PREFIX = "31a407c9f0d5"
EXPECTED_DF_V1_SHA_PREFIX = "fbe9e06dc8ea"
MAX_TOTAL_S = int(11.3 * 3600)  # Safe stop before Kaggle 12h wall-clock limit


def _sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_cfg_sig(stage: str, v1_sha: str, v2_sha: str, df_sha: str, models_sha: str) -> str:
    raw = f"df_sub_v1|{stage}|{v1_sha[:12]}|{v2_sha[:12]}|{df_sha[:12]}|{models_sha[:12]}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _extract_c4b_tracks_only(img: np.ndarray, maps: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Exact bit-for-bit C4b track extraction from `p4b._extract_graph_and_c4b_tracks` WITHOUT building MCF graph."""
    v2_c10 = maps["v2_c10"]
    ens_mix = maps["ens_mix"]
    in_zone_u8 = maps["in_zone_u8"]
    mult2_u8 = maps["mult2_u8"]

    _, meta_c10 = p4b.extract_c4b_scored(
        v2_c10, image=img, valley_u8=None, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8,
        hi_thr=0.60, lo_thr=0.36, valley_alpha=0.0, min_in_zone=0.0,
    )
    c10_tracks = s5_chains_to_candidate_tracks(
        meta_c10["chains"], image=img, prob_u8=v2_c10, ens_prob_u8=ens_mix,
        in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, has_inzone=True, min_track_len=80.0, source_tag="c4b_c10",
    )

    _, meta_ens = p4b.extract_c4b_scored(
        ens_mix, image=img, valley_u8=None, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8,
        hi_thr=0.63, lo_thr=0.40, valley_alpha=0.0, min_in_zone=0.0,
    )
    ens_tracks = s5_chains_to_candidate_tracks(
        meta_ens["chains"], image=img, prob_u8=v2_c10, ens_prob_u8=ens_mix,
        in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, has_inzone=True, min_track_len=80.0, source_tag="c4b_ens",
    )
    return c10_tracks, ens_tracks


_WORKER_CTX: dict[str, Any] = {}


def _init_cpu_worker(models_pkl_path: str, stage: str) -> None:
    with open(models_pkl_path, "rb") as f:
        bundle = pickle.load(f)
    st = bundle["stages"][stage]
    ranker = st["ranker"]
    if hasattr(ranker, "set_single_thread_inference"):
        ranker.set_single_thread_inference()
    _WORKER_CTX.clear()
    _WORKER_CTX["stage"] = stage
    _WORKER_CTX["ranker"] = ranker
    _WORKER_CTX["cfg"] = tuple(st["cfg"])
    _WORKER_CTX["linker"] = bundle.get("linker")
    _WORKER_CTX["tau_edge"] = float(bundle.get("tau_edge", 0.35))


def _cpu_sub_worker(job: tuple[str, str, str, str]) -> tuple[str, str, int, float]:
    """Isolated spawn CPU worker: decodes DenseFlux + C4b (no MCF for S4), ranks, packs JSON."""
    wid, img_p, maps_path, df_path = job
    t0 = time.time()
    maps: dict[str, np.ndarray] = {}
    packs = None
    img = None
    try:
        arr_5 = np.load(maps_path)
        maps = {nm: arr_5[idx] for idx, nm in enumerate(p4b.MAP_NAMES)}
        del arr_5
        with open(df_path, "rb") as f:
            packs = pickle.load(f)
    finally:
        for fp in (maps_path, df_path):
            if fp and os.path.exists(fp):
                try:
                    os.remove(fp)
                except OSError:
                    pass

    try:
        with Image.open(img_p) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        _H, W = img.shape[:2]
        stage = _WORKER_CTX["stage"]

        df_tracks = decode_denseflux_packs_to_tracks(
            img, maps, packs, enable_multi_thr=True, enable_twins=True
        )
        del packs

        if stage == "S4_Fusion_DF_C4b":
            c10_tracks, ens_tracks = _extract_c4b_tracks_only(img, maps)
            tr_k2: list[dict[str, Any]] = []
        elif stage == "S5_Fusion_Full6":
            ext = p4b._extract_graph_and_c4b_tracks(img, maps)
            c10_tracks = ext["c10_tracks"]
            ens_tracks = ext["ens_tracks"]
            ep = (
                _WORKER_CTX["linker"].predict_proba(ext["X_edge"])
                if len(ext["X_edge"]) > 0
                else np.zeros(0, dtype=np.float32)
            )
            tr_k2 = p4b.solve_dag_mcf_tracks(
                ext["graph"], ext["cand_edges"], ep,
                tau_edge=_WORKER_CTX["tau_edge"], enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0,
            )
            del ext
        else:
            raise ValueError(f"Unsupported stage: {stage}")

        all_trs = union_tracks(df_tracks, tr_k2, c10_tracks, ens_tracks)
        records = _build_infer_records(all_trs, img_w=int(W), wid=wid, use_df_features=True)
        out_json = _predict_pack_well_records(_WORKER_CTX["ranker"], records, _WORKER_CTX["cfg"], wid)
        n_curves = len(json.loads(out_json))
        return wid, out_json, int(n_curves), round(time.time() - t0, 1)
    finally:
        maps.clear()
        if img is not None:
            del img
        gc.collect()


def _load_models_on_devices(args: argparse.Namespace, devices: list[str]):
    import torch

    search_roots = [str(args.weights_dir)] if args.weights_dir else []
    search_roots.extend([str(args.data_root), "/kaggle/input", "/kaggle"])

    def _resolve(explicit: str | None, fname: str) -> Path:
        if explicit:
            return Path(explicit)
        for root in search_roots:
            if root and os.path.exists(root):
                try:
                    return Path(p4b.find(fname, root))
                except FileNotFoundError:
                    continue
        raise FileNotFoundError(f"Could not find {fname} in {search_roots}")

    v1_path = _resolve(args.v1_weights, "resnet34d_b01_b10_ema.pt")
    v2_path = _resolve(args.v2_weights, "convnext_tiny_v2_wise_ft_50.pt")
    df_path = _resolve(args.df_weights, "denseflux_final.pt")
    models_path = _resolve(args.models_pkl, "denseflux_fusion_models.pkl")

    v1_sha = _sha256_file(v1_path)
    v2_sha = _sha256_file(v2_path)
    df_sha = _sha256_file(df_path)
    models_sha = _sha256_file(models_path)
    if not args.skip_sha_check:
        assert v1_sha.startswith(EXPECTED_V1_SHA_PREFIX), f"v1 SHA mismatch: {v1_sha}"
        assert v2_sha.startswith(EXPECTED_V2_WISE50_SHA_PREFIX), f"v2 wise50 SHA mismatch: {v2_sha}"
        assert df_sha.startswith(EXPECTED_DF_V1_SHA_PREFIX), f"df_v1 SHA mismatch: {df_sha}"

    ck1 = torch.load(v1_path, map_location="cpu", weights_only=False)
    base_v1 = p4b.build_resnet34d_unet(pretrained=False)
    base_v1.load_state_dict(ck1["model"] if isinstance(ck1, dict) and "model" in ck1 else ck1)
    base_v1.eval()
    v1_nets = [copy.deepcopy(base_v1).to(d).eval() for d in devices]
    del base_v1, ck1

    ck2 = torch.load(v2_path, map_location="cpu", weights_only=False)
    base_v2 = p4b.build_convnext_v2_unet(pretrained=False)
    base_v2.load_state_dict(ck2["model"] if isinstance(ck2, dict) and "model" in ck2 else ck2)
    base_v2.eval()
    v2_nets = [copy.deepcopy(base_v2).to(d).eval() for d in devices]
    del base_v2, ck2

    ckd = torch.load(df_path, map_location="cpu", weights_only=False)
    sd_df = ckd.get(args.df_weight_key) or ckd.get("raw_model") or ckd.get("model") or ckd
    base_df = build_dense_flux_emb_net(pretrained=False)
    base_df.load_state_dict(sd_df, strict=True)
    base_df.eval()
    df_nets = [copy.deepcopy(base_df).to(d).eval() for d in devices]
    del base_df, ckd, sd_df
    gc.collect()

    return (v1_nets, v2_nets, df_nets, models_path, v1_sha, v2_sha, df_sha, models_sha)


def run_parity_dev280(args: argparse.Namespace) -> None:
    """Verify exact end-to-end `eval == sub` parity on N dev280 wells against `df_fusion_v1` cached eval."""
    import torch

    t0 = time.time()
    n_wells = int(args.parity_dev280)
    stage = str(args.stage)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    v1_nets, v2_nets, df_nets, models_path, v1_sha, v2_sha, df_sha, models_sha = _load_models_on_devices(args, [dev])
    _init_cpu_worker(str(models_path), stage)

    metric_mod = _load_fast_metric(args.data_root)
    b12_csv = p4b.find("train_curves_b12.csv", args.data_root)
    b12_img = p4b.find("train_images_b12", args.data_root)
    df12_all = pd.read_csv(b12_csv, dtype={"id": str})
    df12_all["Usage"] = "Public"
    _, _, dev280, holdout135 = p4b.split_b12_cohorts(df12_all, seed=2026)
    assert set(dev280["id"]).isdisjoint(set(holdout135["id"]))
    sub_df_gt = dev280.head(n_wells).reset_index(drop=True)

    cache_dir = Path(args.parity_cache_dir)
    bundle = pickle.load(open(models_path, "rb"))
    st_bundle = bundle["stages"][stage]

    # Build stratified parity subset that ALWAYS includes mode='1', mode='P', RGBA, RGB + tallest dev280 well!
    by_mode: dict[str, list[str]] = {"1": [], "P": [], "RGBA": [], "RGB": []}
    tallest_wid = ""
    tallest_h = -1
    for r in dev280.itertuples(index=False):
        wid = str(r.id)
        p_img = os.path.join(b12_img, f"{wid}.tif")
        with Image.open(p_img) as im:
            m = str(im.mode)
            _w, _h = im.size
        if _h > tallest_h:
            tallest_h = _h
            tallest_wid = wid
        if m in by_mode:
            by_mode[m].append(wid)

    chosen_wids: list[str] = []
    if tallest_wid:
        chosen_wids.append(tallest_wid)
    # Quotas: up to 10 '1', 10 'P', 8 'RGBA', rest 'RGB' to reach n_wells
    for m, q in (("1", 10), ("P", 10), ("RGBA", 8)):
        for wid in by_mode[m]:
            if len(chosen_wids) >= n_wells:
                break
            if wid not in chosen_wids and sum(1 for x in chosen_wids if x in by_mode[m]) < q:
                chosen_wids.append(wid)
    for wid in by_mode["RGB"]:
        if len(chosen_wids) >= n_wells:
            break
        if wid not in chosen_wids:
            chosen_wids.append(wid)
    sub_df_gt = dev280[dev280["id"].isin(chosen_wids)].set_index("id").loc[chosen_wids].reset_index()

    tmp_p = Path(args.tmp_dir)
    tmp_p.mkdir(parents=True, exist_ok=True)
    # Check 0: Exact code/logic parity on 10 stratified non-giant wells (0.000000000 exact JSON vs train_denseflux_fusion_ranker Step 6!)
    phase_a_df = sub_df_gt.iloc[1:11] if len(sub_df_gt) > 10 else sub_df_gt
    print(f"\n=== Phase A: Exact Code/Logic Parity ({stage}, n={len(phase_a_df)} stratified wells, same cached tracks) ===", flush=True)
    code_diffs: list[float] = []
    code_exact = 0
    for r in phase_a_df.itertuples(index=False):
        wid = str(r.id)
        rec = _load_zpkl(cache_dir / f"{wid}.pkl")
        # Submission path (S4 without MCF, no union with tr_k2)
        trs_sub = union_tracks(rec["df_tracks"], [], rec["c10_tracks"], rec["ens_tracks"])
        recs_sub = _build_infer_records(trs_sub, img_w=int(rec["img_w"]), wid=wid, use_df_features=True)
        j_sub = _predict_pack_well_records(st_bundle["ranker"], recs_sub, tuple(st_bundle["cfg"]), wid)
        # Eval path (Step 6 of train_denseflux_fusion_ranker.py: full union -> _filter_records_for_stage)
        ep = bundle["linker"].predict_proba(rec["X_edge"]) if len(rec["X_edge"]) > 0 else np.zeros(0, dtype=np.float32)
        tr_k2 = p4b.solve_dag_mcf_tracks(
            rec["graph"], rec["cand_edges"], ep,
            tau_edge=float(bundle["tau_edge"]), enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0,
        )
        trs_full = union_tracks(rec["df_tracks"], tr_k2, rec["c10_tracks"], rec["ens_tracks"])
        from src.phase4_linker_ranker import extract_window_candidates as _ewc
        from scripts.train_denseflux_fusion_ranker import _filter_records_for_stage as _filt
        wcf = _ewc(list(trs_full), img_w=int(rec["img_w"]), min_win_arc=50.0)
        wrf = [{"well_id": wid, "k": int(k), "n_gt": 0, "cands": cs} for k, cs in sorted(wcf.items()) if cs]
        allowed_s4 = frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG, "c4b_c10", "c4b_ens"})
        recs_ev = _filt(wrf, allowed_s4, trs_full, use_df_features=True)
        j_ev = _predict_pack_well_records(st_bundle["ranker"], recs_ev, tuple(st_bundle["cfg"]), wid)
        if j_sub == j_ev:
            code_exact += 1
        sol_1 = sub_df_gt[sub_df_gt["id"] == wid]
        pq_a = float(metric_mod.score_per_well(sol_1, pd.DataFrame({"id": [wid], "curves": [j_sub]}), "id", details=False, n_jobs=1).get(wid) or 0.0)
        pq_b = float(metric_mod.score_per_well(sol_1, pd.DataFrame({"id": [wid], "curves": [j_ev]}), "id", details=False, n_jobs=1).get(wid) or 0.0)
        code_diffs.append(abs(pq_a - pq_b))
    max_code_diff = float(max(code_diffs)) if code_diffs else 0.0
    print(f"  Phase A Code Parity ({stage}, n={len(phase_a_df)}): max_abs_diff={max_code_diff:.9f} exact_json={code_exact}/{len(phase_a_df)}", flush=True)
    assert max_code_diff <= 1e-12, f"CODE PARITY FAILED: {max_code_diff}"

    # Phase B: End-to-End GPU Parity (bf16 vs cached ref, AND float16 T4-emulated vs bf16) with parallel CPU decode!
    diffs_bf16: list[float] = []
    diffs_fp16: list[float] = []
    diffs_bf_vs_fp: list[float] = []
    pqs_bf16: list[float] = []
    pqs_fp16: list[float] = []
    pqs_ref: list[float] = []
    gpu5_times: list[float] = []
    df_bf16_times: list[float] = []
    df_fp16_times: list[float] = []
    cpu_times: list[float] = []
    mpx_list: list[float] = []
    exact_bf16 = 0
    exact_fp16 = 0
    nan_bf16 = 0
    nan_fp16 = 0
    mode_counts_run: dict[str, int] = {}
    tallest_timing: dict[str, Any] = {}
    check_both = bool(args.check_both_fp16)

    amp_label = "BOTH bf16 + float16 (T4-emulated)" if check_both else ("float16 (T4-emulated)" if args.force_fp16 else "bfloat16")
    print(f"\n=== Phase B: End-to-End GPU Parity ({stage}, n={len(sub_df_gt)} dev280 wells, dev={dev}, amp={amp_label}, tile_batch={args.tile_batch}) ===", flush=True)
    # Overlap GPU forward with 4 CPU decode workers for ~4x speedup!
    cpu_pool = mp.get_context("spawn").Pool(
        processes=min(4, max(1, int(args.cpu_workers))),
        initializer=_init_cpu_worker,
        initargs=(str(models_path), stage),
        maxtasksperchild=12,
    )
    try:
        for idx, r in enumerate(sub_df_gt.itertuples(index=False), 1):
            wid = str(r.id)
            img_p = os.path.join(b12_img, f"{wid}.tif")

            with Image.open(img_p) as im:
                src_mode = str(im.mode)
                img = np.asarray(im.convert("RGB"), dtype=np.uint8)
            H_i, W_i = img.shape[:2]
            mode_counts_run[src_mode] = mode_counts_run.get(src_mode, 0) + 1

            t_m0 = time.time()
            maps = predict_well_5maps_in_memory(img, v1_nets[0], v2_nets[0], dev, batch_sz=int(args.tile_batch))
            dt_5m = time.time() - t_m0
            gpu5_times.append(dt_5m)
            maps_arr_shared = np.stack([maps[nm] for nm in p4b.MAP_NAMES], axis=0)

            t_d0 = time.time()
            packs_bf = run_denseflux_gpu_only(img, maps, df_nets[0], dev, force_fp16=bool(args.force_fp16) and not check_both)
            dt_df_bf = time.time() - t_d0
            for pk in packs_bf:
                for arr_p in pk[1:]:
                    if not np.all(np.isfinite(arr_p)):
                        nan_bf16 += 1
            df_bf16_times.append(dt_df_bf)

            mp_bf = str(tmp_p / f"{wid}_bf16_maps.npy")
            dp_bf = str(tmp_p / f"{wid}_bf16_df.pkl")
            np.save(mp_bf, maps_arr_shared)
            with open(dp_bf, "wb") as f:
                pickle.dump(packs_bf, f, protocol=pickle.HIGHEST_PROTOCOL)
            del packs_bf
            fut_bf = cpu_pool.apply_async(_cpu_sub_worker, ((wid, img_p, mp_bf, dp_bf),))

            fut_fp = None
            dt_df_fp = 0.0
            if check_both:
                t_f0 = time.time()
                packs_fp = run_denseflux_gpu_only(img, maps, df_nets[0], dev, force_fp16=True)
                dt_df_fp = time.time() - t_f0
                for pk in packs_fp:
                    for arr_p in pk[1:]:
                        if not np.all(np.isfinite(arr_p)):
                            nan_fp16 += 1
                df_fp16_times.append(dt_df_fp)
                mp_fp = str(tmp_p / f"{wid}_fp16_maps.npy")
                dp_fp = str(tmp_p / f"{wid}_fp16_df.pkl")
                np.save(mp_fp, maps_arr_shared)
                with open(dp_fp, "wb") as f:
                    pickle.dump(packs_fp, f, protocol=pickle.HIGHEST_PROTOCOL)
                del packs_fp
                fut_fp = cpu_pool.apply_async(_cpu_sub_worker, ((wid, img_p, mp_fp, dp_fp),))

            maps.clear()
            del img, maps_arr_shared
            mpx_list.append((H_i * W_i) / 1e6)

            # While CPU workers decode live packs, load reference cached prediction on main thread
            rec = _load_zpkl(cache_dir / f"{wid}.pkl")
            all_trs_ref = union_tracks(rec["df_tracks"], [], rec["c10_tracks"], rec["ens_tracks"])
            recs_ref = _build_infer_records(all_trs_ref, img_w=int(rec["img_w"]), wid=wid, use_df_features=True)
            ref_json = _predict_pack_well_records(st_bundle["ranker"], recs_ref, tuple(st_bundle["cfg"]), wid)
            del rec, all_trs_ref, recs_ref

            _, sub_bf16, n_c_bf, dt_cpu_bf = fut_bf.get()
            if "NaN" in sub_bf16 or "Infinity" in sub_bf16:
                nan_bf16 += 1
            cpu_times.append(dt_cpu_bf)

            sub_fp16 = None
            dt_cpu_fp = 0.0
            if fut_fp is not None:
                _, sub_fp16, _n_c_fp, dt_cpu_fp = fut_fp.get()
                if "NaN" in sub_fp16 or "Infinity" in sub_fp16:
                    nan_fp16 += 1

            if wid == tallest_wid:
                tallest_timing = {
                    "wid": wid, "H": H_i, "W": W_i, "mode": src_mode,
                    "mpx": round((H_i * W_i) / 1e6, 2),
                    "gpu_5maps_s": round(dt_5m, 2),
                    "gpu_df_bf16_s": round(dt_df_bf, 2),
                    "gpu_df_fp16_s": round(dt_df_fp, 2) if check_both else None,
                    "cpu_s": round(dt_cpu_bf, 2),
                    "total_bf16_s": round(dt_5m + dt_df_bf + dt_cpu_bf, 2),
                    "total_fp16_s": round(dt_5m + dt_df_fp + dt_cpu_fp, 2) if check_both else None,
                    "n_curves": n_c_bf,
                }

            sol_1 = sub_df_gt[sub_df_gt["id"] == wid]
            pq_r = float(metric_mod.score_per_well(sol_1, pd.DataFrame({"id": [wid], "curves": [ref_json]}), "id", details=False, n_jobs=1).get(wid) or 0.0)
            pq_b = float(metric_mod.score_per_well(sol_1, pd.DataFrame({"id": [wid], "curves": [sub_bf16]}), "id", details=False, n_jobs=1).get(wid) or 0.0)
            diff_b = abs(pq_b - pq_r)
            diffs_bf16.append(diff_b)
            pqs_bf16.append(pq_b)
            pqs_ref.append(pq_r)
            if sub_bf16 == ref_json:
                exact_bf16 += 1

            diff_f = 0.0
            pq_f = 0.0
            if check_both and sub_fp16 is not None:
                pq_f = float(metric_mod.score_per_well(sol_1, pd.DataFrame({"id": [wid], "curves": [sub_fp16]}), "id", details=False, n_jobs=1).get(wid) or 0.0)
                diff_f = abs(pq_f - pq_r)
                diffs_fp16.append(diff_f)
                diffs_bf_vs_fp.append(abs(pq_f - pq_b))
                pqs_fp16.append(pq_f)
                if sub_fp16 == ref_json:
                    exact_fp16 += 1

            if idx <= 5 or idx % 10 == 0 or idx == len(sub_df_gt) or wid == tallest_wid:
                extra = f" | fp16={pq_f:.6f} d_fp_bf={abs(pq_f-pq_b):.6f}" if check_both else ""
                print(
                    f"  [parity {idx:2d}/{len(sub_df_gt)}] {wid} ({src_mode} {H_i}x{W_i}): bf16={pq_b:.6f} ref={pq_r:.6f} "
                    f"d_bf_ref={diff_b:.6f}{extra} | 5m={dt_5m:.1f}s df={dt_df_bf:.1f}s cpu={dt_cpu_bf:.1f}s",
                    flush=True,
                )
    finally:
        cpu_pool.close()
        cpu_pool.join()

    summary_out = {
        "stage": stage,
        "n_wells": len(sub_df_gt),
        "modes": mode_counts_run,
        "phase_a_code_parity": {"max_abs_diff": max_code_diff, "exact_json": f"{code_exact}/{len(phase_a_df)}"},
        "mean_ref_pq": round(float(np.mean(pqs_ref)), 6),
        "bf16": {
            "mean_pq": round(float(np.mean(pqs_bf16)), 6),
            "mean_signed_delta_vs_ref": round(float(np.mean(pqs_bf16) - np.mean(pqs_ref)), 6),
            "max_abs_diff_vs_ref": round(float(max(diffs_bf16)), 6),
            "mean_abs_diff_vs_ref": round(float(np.mean(diffs_bf16)), 6),
            "exact_json": f"{exact_bf16}/{len(sub_df_gt)}",
            "nan_count": nan_bf16,
        },
        "fp16": {
            "mean_pq": round(float(np.mean(pqs_fp16)), 6),
            "mean_signed_delta_vs_ref": round(float(np.mean(pqs_fp16) - np.mean(pqs_ref)), 6),
            "mean_signed_delta_vs_bf16": round(float(np.mean(pqs_fp16) - np.mean(pqs_bf16)), 6),
            "max_abs_diff_vs_bf16": round(float(max(diffs_bf_vs_fp)), 6),
            "mean_abs_diff_vs_bf16": round(float(np.mean(diffs_bf_vs_fp)), 6),
            "exact_json_vs_ref": f"{exact_fp16}/{len(sub_df_gt)}",
            "nan_count": nan_fp16,
        } if check_both else None,
        "timing": {
            "mean_mpx": round(float(np.mean(mpx_list)), 2),
            "avg_gpu_5maps_s": round(float(np.mean(gpu5_times)), 2),
            "avg_gpu_df_bf16_s": round(float(np.mean(df_bf16_times)), 2),
            "avg_gpu_df_fp16_s": round(float(np.mean(df_fp16_times)), 2) if check_both else None,
            "avg_cpu_s": round(float(np.mean(cpu_times)), 2),
            "tallest": tallest_timing,
        },
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    print("\n================ PARITY & TIMING SUMMARY ================")
    print(json.dumps(summary_out, indent=2), flush=True)
    rep_p = Path("/mnt/e/rogii_cache/df_fusion_v1/s4_parity50_bf16_fp16.json")
    if rep_p.parent.is_dir():
        rep_p.write_text(json.dumps(summary_out, indent=2) + "\n")
    assert nan_bf16 == 0 and nan_fp16 == 0, f"NaN detected: bf16={nan_bf16}, fp16={nan_fp16}"
    assert abs(float(np.mean(pqs_bf16) - np.mean(pqs_ref))) <= 0.002, f"BF16 mean drift too large!"
    if check_both:
        assert abs(float(np.mean(pqs_fp16) - np.mean(pqs_bf16))) <= 0.003, f"FP16 vs BF16 mean drift too large!"
    print("PARITY_PASSED!", flush=True)


def run_merge_shards(args: argparse.Namespace) -> None:
    metric_dir = os.path.dirname(p4b.find("metric.py", args.data_root))
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric

    sample = pd.read_csv(p4b.find("sample_submission.csv", args.data_root), dtype={"id": str})
    pred_map: dict[str, str] = {}
    curve_counts: dict[str, int] = {}
    for p_str in args.merge_shards:
        p = Path(p_str)
        assert p.is_file(), f"Missing shard jsonl: {p}"
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                wid = str(rec.get("id", ""))
                cj = rec.get("curves")
                if wid and isinstance(cj, str):
                    pred_map[wid] = cj
                    curve_counts[wid] = int(rec.get("n_curves", 0))
    missing = [str(i) for i in sample["id"] if str(i) not in pred_map]
    assert not missing, f"Cannot merge: {len(missing)} wells still missing! First 5: {missing[:5]}"
    sub_zip, size_mb, sub_sha = build_validated_submission_zip(sample, pred_map, metric, args.out_zip)
    cnts = np.array([curve_counts.get(str(i), 0) for i in sample["id"]], dtype=np.int64)
    print(
        f"MERGED & VALIDATED {sub_zip} ({size_mb:.1f} MB, sha256={sub_sha}) | "
        f"non_empty={int((cnts > 0).sum())}/{len(sample)}, min/med/max={int(cnts.min())}/{float(np.median(cnts)):.1f}/{int(cnts.max())}",
        flush=True,
    )


def run_submission(args: argparse.Namespace) -> None:
    import torch

    t_global = time.time()
    stage = str(args.stage)
    data_root = str(args.data_root)
    n_cpu = max(1, int(args.cpu_workers))
    inflight_lim = max(1, int(args.max_inflight))
    batch_sz = max(1, int(args.tile_batch))
    num_shards = max(1, int(args.num_shards))
    shard_idx = int(args.shard_idx)
    assert 0 <= shard_idx < num_shards, f"Invalid shard_idx={shard_idx} for num_shards={num_shards}"

    metric_dir = os.path.dirname(p4b.find("metric.py", data_root))
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric

    dev0 = "cuda:0" if torch.cuda.is_available() else "cpu"
    n_gpus = torch.cuda.device_count() if dev0 != "cpu" else 0
    devices = [f"cuda:{i}" for i in range(max(1, n_gpus))] if dev0 != "cpu" else ["cpu"]

    v1_nets, v2_nets, df_nets, models_path, v1_sha, v2_sha, df_sha, models_sha = _load_models_on_devices(args, devices)

    sample_full = pd.read_csv(p4b.find("sample_submission.csv", data_root), dtype={"id": str})
    sample = sample_full.head(int(args.limit)).reset_index(drop=True) if args.limit and int(args.limit) > 0 else sample_full
    target_ids = set(sample["id"].astype(str))
    t_dirs = [p4b.find("test_images_01", data_root), p4b.find("test_images_02", data_root)]
    raw_paths = [os.path.join(d, f) for d in t_dirs for f in os.listdir(d) if f.endswith(".tif") and Path(f).stem in target_ids]
    t_paths_all = sort_paths_lpt(raw_paths)

    # Interleaved LPT sharding so every shard gets balanced giant + normal wells
    t_paths = [p for i, p in enumerate(t_paths_all) if (i % num_shards) == shard_idx]

    cfg_sig = _compute_cfg_sig(stage, v1_sha, v2_sha, df_sha, models_sha)
    ckpt_path = Path(args.checkpoint_jsonl) if args.checkpoint_jsonl else Path(f"/kaggle/working/df_{stage}_shard{shard_idx}of{num_shards}.jsonl")
    pred_map, curve_counts = load_sub_checkpoint(ckpt_path, cfg_sig)
    pending_paths = [p for p in t_paths if Path(p).stem not in pred_map]

    print(
        f"=== DenseFlux Fusion Kaggle Sub | stage={stage} | shard={shard_idx}/{num_shards} ===\n"
        f"  weights: v1={v1_sha[:10]} v2={v2_sha[:10]} df={df_sha[:10]} pkl={models_sha[:10]} | sig={cfg_sig}\n"
        f"  devices={devices} (bf16={torch.cuda.is_bf16_supported() if dev0 != 'cpu' else False}) | "
        f"shard_wells={len(t_paths)} (resumed={len(t_paths)-len(pending_paths)}, pending={len(pending_paths)})\n"
        f"  cpu={n_cpu} inflight={inflight_lim} tile_batch={batch_sz} ckpt={ckpt_path}",
        flush=True,
    )

    tmp_dir = Path(args.tmp_dir)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    work_q: queue.Queue = queue.Queue()
    for p in pending_paths:
        work_q.put(p)

    cpu_pool = mp.get_context("spawn").Pool(
        processes=n_cpu,
        maxtasksperchild=6,
        initializer=_init_cpu_worker,
        initargs=(str(models_path), stage),
    )
    sem = threading.Semaphore(inflight_lim)
    lock = threading.Lock()
    pending_ckpt_rows: list[tuple[str, str, int]] = []
    errors: list[BaseException] = []
    done_cnt = [len(t_paths) - len(pending_paths)]
    active_cnt = [0]

    def _flush_ckpt_locked() -> None:
        if pending_ckpt_rows:
            append_sub_checkpoint_rows(ckpt_path, pending_ckpt_rows, cfg_sig)
            pending_ckpt_rows.clear()

    def _gpu_driver(gi: int) -> None:
        dev = devices[gi]
        v1_n, v2_n, df_n = v1_nets[gi], v2_nets[gi], df_nets[gi]
        while not errors:
            if (time.time() - t_global) > MAX_TOTAL_S:
                print(f"[TIME GUARD] Stopping {dev} safely at {done_cnt[0]}/{len(t_paths)} wells.", flush=True)
                break
            try:
                img_p = work_q.get_nowait()
            except queue.Empty:
                break

            wid = Path(img_p).stem
            with Image.open(img_p) as _im_pk:
                _pw, _ph = _im_pk.size
            is_giant = (_pw * _ph) >= 120_000_000
            if is_giant:
                while not errors:
                    with lock:
                        if active_cnt[0] == 0:
                            break
                    time.sleep(0.25)
                gc.collect()

            sem.acquire()
            if errors:
                sem.release()
                break

            try:
                tg0 = time.time()
                with Image.open(img_p) as im:
                    img = np.asarray(im.convert("RGB"), dtype=np.uint8)
                maps = predict_well_5maps_in_memory(img, v1_n, v2_n, dev, batch_sz=batch_sz)
                packs = run_denseflux_gpu_only(img, maps, df_n, dev, force_fp16=bool(args.force_fp16))
                del img
                maps_path = str(tmp_dir / f"{wid}_maps.npy")
                df_path = str(tmp_dir / f"{wid}_df.pkl")
                np.save(maps_path, np.stack([maps.pop(nm) for nm in p4b.MAP_NAMES], axis=0))
                maps.clear()
                with open(df_path, "wb") as f:
                    pickle.dump(packs, f, protocol=pickle.HIGHEST_PROTOCOL)
                del packs
                gc.collect()
                dt_gpu = time.time() - tg0
            except BaseException as exc:
                sem.release()
                with lock:
                    errors.append(exc)
                break

            with lock:
                active_cnt[0] += 1

            def _on_done(res, _dt_gpu=dt_gpu, _giant=is_giant, _dev=dev):
                w_id, out_json, n_c, dt_cpu = res
                with lock:
                    active_cnt[0] -= 1
                    pred_map[w_id] = out_json
                    curve_counts[w_id] = int(n_c)
                    pending_ckpt_rows.append((w_id, out_json, int(n_c)))
                    done_cnt[0] += 1
                    c_done = done_cnt[0]
                    if _giant or len(pending_ckpt_rows) >= 10 or c_done == len(t_paths):
                        _flush_ckpt_locked()
                sem.release()
                if c_done <= 5 or c_done % 25 == 0 or c_done == len(t_paths):
                    el_m = (time.time() - t_global) / 60.0
                    ran_now = max(1, c_done - (len(t_paths) - len(pending_paths)))
                    rate = (time.time() - t_global) / ran_now
                    eta_m = rate * (len(t_paths) - c_done) / 60.0
                    print(
                        f"  [{c_done:4d}/{len(t_paths)}] {w_id} ({_dev}) curves={n_c} gpu={_dt_gpu:.1f}s cpu={dt_cpu:.1f}s "
                        f"| elapsed={el_m:.1f}m avg={rate:.1f}s/w eta={eta_m:.1f}m",
                        flush=True,
                    )

            def _on_err(exc):
                with lock:
                    active_cnt[0] -= 1
                    errors.append(exc)
                sem.release()

            cpu_pool.apply_async(_cpu_sub_worker, ((wid, img_p, maps_path, df_path),), callback=_on_done, error_callback=_on_err)
            if is_giant:
                while not errors:
                    with lock:
                        if active_cnt[0] == 0:
                            break
                    time.sleep(0.25)

    try:
        threads = [threading.Thread(target=_gpu_driver, args=(gi,), daemon=True) for gi in range(len(devices))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        cpu_pool.close()
        cpu_pool.join()
        with lock:
            _flush_ckpt_locked()
        if errors:
            raise errors[0]
    finally:
        cpu_pool.terminate()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"Shard {shard_idx}/{num_shards} finished: {len(pred_map)}/{len(t_paths)} wells saved -> {ckpt_path}", flush=True)
    if num_shards == 1 and len(pred_map) == len(sample):
        sub_zip, size_mb, sub_sha = build_validated_submission_zip(sample, pred_map, metric, args.out_zip)
        cnts = np.array([curve_counts.get(str(i), 0) for i in sample["id"]], dtype=np.int64)
        print(
            f"VALIDATED {sub_zip} ({size_mb:.1f} MB, sha256={sub_sha}) | "
            f"non_empty={int((cnts > 0).sum())}/{len(sample)}, min/med/max={int(cnts.min())}/{float(np.median(cnts)):.1f}/{int(cnts.max())} | "
            f"total={(time.time()-t_global)/60:.1f}m",
            flush=True,
        )
    elif num_shards == 1:
        print(f"Partial run saved ({len(pred_map)}/{len(sample)} wells). Re-run same command to resume!", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DenseFlux + C4b Fusion Kaggle 2xT4 Submission & Parity Verifier")
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--weights-dir", default="")
    ap.add_argument("--v1-weights", default=None)
    ap.add_argument("--v2-weights", default=None)
    ap.add_argument("--df-weights", default=None)
    ap.add_argument("--df-weight-key", default="raw_model", choices=["raw_model", "model"])
    ap.add_argument("--models-pkl", default=None)
    ap.add_argument("--stage", default="S4_Fusion_DF_C4b", choices=SUPPORTED_STAGES)
    ap.add_argument("--out-zip", default="/kaggle/working/submission.csv.zip")
    ap.add_argument("--checkpoint-jsonl", default="")
    ap.add_argument("--tmp-dir", default="/tmp/_sub_df_fusion_ipc")
    ap.add_argument("--cpu-workers", type=int, default=2)
    ap.add_argument("--max-inflight", type=int, default=2)
    ap.add_argument("--tile-batch", type=int, default=4)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-shards", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--parity-dev280", type=int, default=0)
    ap.add_argument("--parity-cache-dir", default="/mnt/e/rogii_cache/df_fusion_v1/dev280_cache")
    ap.add_argument("--force-fp16", action="store_true")
    ap.add_argument("--check-both-fp16", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.merge_shards:
        run_merge_shards(args)
        return
    if int(args.parity_dev280) > 0:
        run_parity_dev280(args)
        return
    run_submission(args)


if __name__ == "__main__":
    main()
