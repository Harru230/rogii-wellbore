"""Phase 4b+ Paired 4-Arm Ablation (`b11` OOF n=180 -> `[b12-dev280-nested]`).

Evaluates Claude-endorsed Phase 4b+ additions with zero neural retraining:
  - `use_v2_extra`: `v2 ch[5]` `jump_prob` + `ch[6..9]` dual tangents in `EdgeLinkerGBDT` (39 -> 45 features)
  - `use_dup_clusters`: Round-2 duplicate-cluster fusion in `WindowRanker2Round` (40 -> 46 features)

4 paired arms (each evaluated for `dual` [`c10+ens`] and `union` [`mcf_k2+c10+ens`]):
  - ARM_0_base:         use_v2_extra=False, use_dup_clusters=False
  - ARM_1_v2_extra:     use_v2_extra=True,  use_dup_clusters=False
  - ARM_2_dup_clusters: use_v2_extra=False, use_dup_clusters=True
  - ARM_3_both:         use_v2_extra=True,  use_dup_clusters=True
"""
from __future__ import annotations

import argparse
import atexit
import copy
import gc
import importlib
import json
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", message="X does not have valid feature names.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

from src.phase4_linker_ranker import (
    EDGE_FEATURE_NAMES,
    EDGE_FEATURE_NAMES_PLUS,
    R1_FEATURE_NAMES,
    R2_FEATURE_NAMES,
    R2_FEATURE_NAMES_PLUS,
    EdgeLinkerGBDT,
    WindowRanker2Round,
    _greedy_best_match_score,
    build_window_training_data_for_well,
    enumerate_candidate_edges,
    extract_atomic_reeb_graph,
    label_candidate_edges_gt,
    solve_dag_mcf_tracks,
)
from src.reeb_v9_fast import carve_valley_prob_u8, hysteresis_mask, slice_and_pack_window_slots
from src.claude_diagnostics import (
    aggregate_claude_diagnostics,
    analyze_claude_well_diagnostics,
    compute_window_chimera_split_oracle,
    format_claude_diagnostics_report,
)
from src.v2_extra_infer import EXT_ALL_MAP_NAMES, predict_well_ext_maps
from scripts.kaggle_phase4b_b11_dev280 import (
    EXPECTED_V1_SHA_PREFIX,
    EXPECTED_V2_SHA_PREFIX,
    N_B11_TRAIN,
    SEED,
    TILE_BATCH,
    _format_curves_json,
    _pack_oof_rank2_predictions,
    _pick_fast_scratch_dir,
    _score_one,
    _select_two_thresh_indices,
    build_convnext_v2_unet,
    build_resnet34d_unet,
    extract_c4b_scored,
    find,
    s5_chains_to_candidate_tracks,
    sha256_file,
    sort_rows_lpt,
    split_b12_cohorts,
)

Image.MAX_IMAGE_PIXELS = None

ARM_ORDER: tuple[str, ...] = (
    "ARM_0_base",
    "ARM_1_v2_extra",
    "ARM_2_dup_clusters",
    "ARM_3_both",
)
ARM_SPECS: dict[str, tuple[bool, bool]] = {
    "ARM_0_base": (False, False),
    "ARM_1_v2_extra": (True, False),
    "ARM_2_dup_clusters": (False, True),
    "ARM_3_both": (True, True),
}
POOL_NAMES: tuple[str, ...] = ("dual", "union")
ACCEPT_MIN_B11_DELTA = 0.003
ACCEPT_MIN_B11_P = 0.95


def _prepare_metric_dir_plus(data_root: str) -> str:
    dst_dir = Path(tempfile.gettempdir()) / "rogii_metric_p4b_plus"
    dst_dir.mkdir(parents=True, exist_ok=True)
    try:
        src_metric = Path(find("metric.py", data_root))
    except FileNotFoundError:
        src_metric = REPO_ROOT / "src" / "curve_pq.py"
    shutil.copy2(src_metric, dst_dir / "metric.py")
    src_rs = src_metric.parent / "metric_native.rs"
    if not src_rs.is_file():
        src_rs = REPO_ROOT / "src" / "metric_native.rs"
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo" / "bin" / "rustc")
    if src_rs.is_file() and rustc and Path(rustc).is_file():
        ext = "dylib" if sys.platform == "darwin" else "so"
        so_path = dst_dir / f"libmetric_native.{ext}"
        if not so_path.is_file():
            subprocess.run([rustc, "--crate-type", "cdylib", "-C", "opt-level=3", str(src_rs), "-o", str(so_path)], check=False)
    return str(dst_dir)


def _load_and_unlink_ext_maps(p_paths: dict[str, str]) -> dict[str, np.ndarray]:
    maps: dict[str, np.ndarray] = {}
    try:
        for nm in EXT_ALL_MAP_NAMES:
            p_m = p_paths.get(nm, "")
            if p_m and os.path.exists(p_m):
                maps[nm] = np.load(p_m)
    finally:
        for p_m in p_paths.values():
            if p_m and os.path.exists(p_m):
                try:
                    os.remove(p_m)
                except OSError:
                    pass
    return maps


def _extract_graph_plus_and_c4b_tracks(
    img: np.ndarray,
    maps: dict[str, np.ndarray],
    gt_curves_oracle: Any = None,
) -> dict[str, Any]:
    v2_c10 = maps["v2_c10"]
    ens_mix = maps["ens_mix"]
    valley_u8 = maps["valley_u8"]
    mult2_u8 = maps["mult2_u8"]
    in_zone_u8 = maps["in_zone_u8"]
    jump_u8 = maps.get("jump_u8")
    tan_i8 = maps.get("tan_i8")

    prob_eff = carve_valley_prob_u8(v2_c10, valley_u8, alpha=0.35)
    fg = hysteresis_mask(prob_eff, hi_thr=0.60, lo_thr=0.36)
    graph = extract_atomic_reeb_graph(
        fg,
        image=img,
        prob_u8=v2_c10,
        split_prob_u8=prob_eff,
        ens_prob_u8=ens_mix,
        valley_u8=valley_u8,
        in_zone_u8=in_zone_u8,
        mult2_u8=mult2_u8,
        min_arc_len=12.0,
    )
    graph_o1 = None
    cand_edges_o1 = None
    X_edge_o1 = None
    if gt_curves_oracle is not None:
        graph_o1 = extract_atomic_reeb_graph(
            fg,
            image=img,
            prob_u8=v2_c10,
            split_prob_u8=prob_eff,
            ens_prob_u8=ens_mix,
            valley_u8=valley_u8,
            in_zone_u8=in_zone_u8,
            mult2_u8=mult2_u8,
            min_arc_len=12.0,
            gt_curves_oracle=gt_curves_oracle,
        )
        cand_edges_o1, X_edge_o1 = enumerate_candidate_edges(
            graph_o1,
            image=img,
            prob_u8=ens_mix,
            valley_u8=valley_u8,
            use_v2_extra=False,
        )
    del fg, prob_eff

    cand_edges, X_edge_plus = enumerate_candidate_edges(
        graph,
        image=img,
        prob_u8=ens_mix,
        valley_u8=valley_u8,
        jump_u8=jump_u8,
        tan_i8=tan_i8,
        use_v2_extra=True,
    )
    n_base = len(EDGE_FEATURE_NAMES)
    X_edge_base = X_edge_plus[:, :n_base].copy() if len(X_edge_plus) > 0 else np.zeros((0, n_base), dtype=np.float32)

    sc_c10, meta_c10 = extract_c4b_scored(
        v2_c10, image=img, valley_u8=None, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8,
        hi_thr=0.60, lo_thr=0.36, valley_alpha=0.0, min_in_zone=0.0,
    )
    c10_tracks = s5_chains_to_candidate_tracks(
        meta_c10["chains"], image=img, prob_u8=v2_c10, ens_prob_u8=ens_mix,
        in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, has_inzone=True, min_track_len=80.0, source_tag="c4b_c10",
    )

    sc_ens, meta_ens = extract_c4b_scored(
        ens_mix, image=img, valley_u8=None, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8,
        hi_thr=0.63, lo_thr=0.40, valley_alpha=0.0, min_in_zone=0.0,
    )
    ens_tracks = s5_chains_to_candidate_tracks(
        meta_ens["chains"], image=img, prob_u8=v2_c10, ens_prob_u8=ens_mix,
        in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, has_inzone=True, min_track_len=80.0, source_tag="c4b_ens",
    )
    return {
        "graph": graph,
        "cand_edges": cand_edges,
        "X_edge_base": X_edge_base,
        "X_edge_plus": X_edge_plus,
        "graph_o1": graph_o1,
        "cand_edges_o1": cand_edges_o1,
        "X_edge_o1": X_edge_o1,
        "c10_tracks": c10_tracks,
        "ens_tracks": ens_tracks,
    }


def _b11_ext_extract_worker(item: tuple) -> dict[str, Any]:
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    wid, img_p, gt_c, gt_z, p_paths, b11_cache_dir = item
    img = None
    maps: dict[str, np.ndarray] = {}
    try:
        maps = _load_and_unlink_ext_maps(p_paths)
        with Image.open(img_p) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        W = int(img.shape[1])
        ext = _extract_graph_plus_and_c4b_tracks(img, maps, gt_curves_oracle=gt_c)
        y_edge = label_candidate_edges_gt(ext["graph"], ext["cand_edges"], gt_c)
        y_edge_o1 = label_candidate_edges_gt(ext["graph_o1"], ext["cand_edges_o1"], gt_c)
        os.makedirs(b11_cache_dir, exist_ok=True)
        cache_p = os.path.join(b11_cache_dir, f"{wid}.pkl")
        with open(cache_p, "wb") as f:
            pickle.dump(
                {
                    "wid": wid,
                    "img_w": W,
                    "graph": ext["graph"],
                    "cand_edges": ext["cand_edges"],
                    "graph_o1": ext["graph_o1"],
                    "cand_edges_o1": ext["cand_edges_o1"],
                    "y_edge_o1": y_edge_o1,
                    "c10_tracks": ext["c10_tracks"],
                    "ens_tracks": ext["ens_tracks"],
                    "gt_json": gt_c,
                    "zone_json": gt_z,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        return {
            "wid": wid,
            "X_edge_base": ext["X_edge_base"],
            "X_edge_plus": ext["X_edge_plus"],
            "y_edge": y_edge,
            "X_edge_o1": ext["X_edge_o1"],
            "y_edge_o1": y_edge_o1,
        }
    finally:
        maps.clear()
        if img is not None:
            del img
        gc.collect()


def _build_single_pool_wr_worker(item: tuple) -> list[dict[str, Any]]:
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    wid, cache_p, pool_mode, ep, tau = item
    with open(cache_p, "rb") as f:
        rec = pickle.load(f)
    img_w = int(rec["img_w"])
    gt_json, zone_json = rec["gt_json"], rec["zone_json"]
    c10_tracks = rec["c10_tracks"]
    ens_tracks = rec["ens_tracks"]

    if pool_mode == "dual":
        tracks = c10_tracks + ens_tracks
    elif pool_mode in ("union_base", "union_plus"):
        tr_k2 = solve_dag_mcf_tracks(
            rec["graph"], rec["cand_edges"], ep, tau_edge=tau, enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0
        )
        tracks = tr_k2 + c10_tracks + ens_tracks
    elif pool_mode == "union_o1":
        tr_k2 = solve_dag_mcf_tracks(
            rec["graph_o1"], rec["cand_edges_o1"], ep, tau_edge=tau, enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0
        )
        tracks = tr_k2 + c10_tracks + ens_tracks
    elif pool_mode == "union_o2":
        tr_k2 = solve_dag_mcf_tracks(
            rec["graph_o1"], rec["cand_edges_o1"], rec["y_edge_o1"].astype(np.float64), tau_edge=0.50, enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0
        )
        tracks = tr_k2 + c10_tracks + ens_tracks
    else:
        raise ValueError(f"Unknown pool_mode={pool_mode!r}")

    _, _, wr = build_window_training_data_for_well(tracks, img_w, gt_json, zone_json, wid)
    for wr_rec in wr:
        for cand in wr_rec.get("cands", []):
            cand.pop("tree", None)
    return wr


def _tune_ranker_oof_plus(
    label: str,
    win_recs: list[dict[str, Any]],
    b11_used_df: pd.DataFrame,
    b11_wids: list[str],
    metric_mod: Any,
    use_dup_clusters: bool,
) -> tuple[WindowRanker2Round, tuple[float, float, float], float, dict[str, float]]:
    ranker = WindowRanker2Round(seed=SEED, accept_train_delta=0.38, use_dup_clusters=use_dup_clusters)
    oof_r2 = ranker.fit_oof(win_recs, n_splits=5)
    ranker.set_single_thread_inference()
    off_r2 = 0
    for wr in win_recs:
        for c in wr.get("_ord_cands", []):
            c["oof_r2"] = float(oof_r2[off_r2])
            off_r2 += 1

    grid = [(tf, tw, apq) for tf in (0.16, 0.24) for tw in (0.28, 0.35, 0.42) for apq in (0.0, 0.35)]
    proxy_ranked: list[tuple[float, float, float, float]] = []
    for tf, tw, apq in grid:
        by_well: dict[str, list[float]] = {w: [] for w in b11_wids}
        for wr in win_recs:
            cands = wr.get("_ord_cands", [])
            r1s = [float(c.get("oof_r1", 1.0)) for c in cands]
            r2s = [float(c.get("oof_r2", 0.0)) for c in cands]
            idxs = _select_two_thresh_indices(r1s, r2s, tau_first=tf, tau_win=tw, alpha_pq=apq)
            if idxs:
                F_sel = np.vstack([cands[i]["f_vec"] for i in idxs])
                wpq = _greedy_best_match_score(F_sel) / (0.5 * (float(wr["n_gt"]) + float(len(idxs))))
            else:
                wpq = 0.0
            by_well.setdefault(wr["well_id"], []).append(wpq)
        proxy_ranked.append((float(np.mean([float(np.mean(v)) if v else 0.0 for v in by_well.values()])), tf, tw, apq))

    proxy_ranked.sort(key=lambda x: -x[0])
    best_cfg = (float(proxy_ranked[0][1]), float(proxy_ranked[0][2]), float(proxy_ranked[0][3]))
    best_pq = -1.0
    best_pw_map: dict[str, float] = {}
    for prox_pq, tf, tw, apq in proxy_ranked[:3]:
        pred_map = _pack_oof_rank2_predictions(win_recs, tau_first=tf, tau_win=tw, alpha_pq=apq, target_wids=b11_wids)
        sub_w = pd.DataFrame({"id": b11_wids, "curves": [pred_map[w] for w in b11_wids]})
        det_w = metric_mod.score_per_well(b11_used_df, sub_w, "id", details=True, n_jobs=min(4, os.cpu_count() or 1))
        pq_w = float(np.mean([v[0] for v in det_w.values() if v is not None])) if det_w else 0.0
        if pq_w > best_pq:
            best_pq, best_cfg = pq_w, (float(tf), float(tw), float(apq))
            best_pw_map = {w: float(det_w[w][0]) for w in b11_wids if det_w.get(w) is not None}
    print(f"  [{label}] dup_clusters={use_dup_clusters} cfg={best_cfg} b11_OOF_PQ={best_pq:.4f}", flush=True)
    return ranker, best_cfg, best_pq, best_pw_map


def _write_heartbeat(
    out_p: Path,
    stage: str,
    done: int,
    total: int,
    t_global: float,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "stage": str(stage),
        "done": int(done),
        "total": int(total),
        "elapsed_min": round((time.time() - t_global) / 60.0, 2),
        "updated_unix": round(time.time(), 1),
    }
    if extra:
        payload.update(extra)
    tmp_p = out_p / ".progress_heartbeat.tmp"
    tmp_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_p.replace(out_p / "progress_heartbeat.json")


def _run_ext_gpu_pipeline(
    rows: list[tuple[str, str, str, str]],
    devices: list[str],
    v1_nets: list[Any],
    v2_nets: list[Any],
    tmp_prob_dir: str,
    n_cpu: int,
    inflight_lim: int,
    batch_sz: int,
    worker_fn: Any,
    worker_extra_args: tuple = (),
    worker_init: Any = None,
    worker_initargs: tuple = (),
    log_every: int = 25,
    label: str = "Phase4b+",
    max_elapsed_s: float | None = None,
    t_global_start: float | None = None,
    checkpoint_cb: Any = None,
    checkpoint_every: int = 50,
    heartbeat_cb: Any = None,
) -> list[Any]:
    t_start = time.time()
    os.makedirs(tmp_prob_dir, exist_ok=True)
    work_q: queue.Queue = queue.Queue()
    for row in rows:
        work_q.put(row)

    pool_kwargs: dict[str, Any] = {"processes": max(1, int(n_cpu)), "maxtasksperchild": 6}
    if worker_init is not None:
        pool_kwargs["initializer"] = worker_init
        pool_kwargs["initargs"] = worker_initargs
    cpu_pool = mp.get_context("spawn").Pool(**pool_kwargs)
    sem = threading.Semaphore(max(1, int(inflight_lim)))
    lock = threading.Lock()
    results: list[Any] = []
    errors: list[BaseException] = []
    done_cnt = [0]

    def _gpu_driver(gi: int) -> None:
        while not errors:
            if max_elapsed_s is not None and t_global_start is not None and (time.time() - t_global_start) >= max_elapsed_s:
                print(f"  [{label}] Runtime guard triggered at {(time.time() - t_global_start) / 60:.1f} min, stopping new wells.", flush=True)
                break
            try:
                wid, img_p, gt_c, gt_z = work_q.get_nowait()
            except queue.Empty:
                break
            sem.acquire()
            try:
                p_paths = predict_well_ext_maps(img_p, v1_nets[gi], v2_nets[gi], devices[gi], batch_sz, tmp_prob_dir)
            except BaseException as exc:
                sem.release()
                with lock:
                    errors.append(exc)
                break

            def _on_done(res):
                snap = None
                with lock:
                    results.append(res)
                    done_cnt[0] += 1
                    c_done = done_cnt[0]
                    if checkpoint_cb is not None and (c_done % checkpoint_every == 0 or c_done == len(rows)):
                        snap = list(results)
                sem.release()
                if c_done <= 3 or c_done % log_every == 0 or c_done == len(rows):
                    print(f"  [{label}] {c_done}/{len(rows)} wells ({(time.time() - t_start) / 60:.1f} min)", flush=True)
                    if heartbeat_cb is not None:
                        try:
                            heartbeat_cb(c_done, len(rows))
                        except Exception:
                            pass
                if snap is not None:
                    try:
                        checkpoint_cb(snap)
                    except Exception as cb_exc:
                        print(f"  [{label}] WARN checkpoint_cb failed: {cb_exc}", flush=True)

            def _on_err(exc):
                with lock:
                    errors.append(exc)
                sem.release()

            cpu_pool.apply_async(
                worker_fn,
                ((wid, img_p, gt_c, gt_z, p_paths, *worker_extra_args),),
                callback=_on_done,
                error_callback=_on_err,
            )

    try:
        threads = [threading.Thread(target=_gpu_driver, args=(gi,), daemon=True) for gi in range(len(devices))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        cpu_pool.close()
        cpu_pool.join()
        if errors:
            raise errors[0]
    finally:
        shutil.rmtree(tmp_prob_dir, ignore_errors=True)
    return results


_P4B_PLUS_CTX: dict[str, Any] = {}


def _init_p4b_plus_eval_worker(models_pkl_path: str, metric_dir: str) -> None:
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    metric_mod = importlib.import_module("metric")
    _P4B_PLUS_CTX.clear()
    with open(models_pkl_path, "rb") as f:
        _P4B_PLUS_CTX.update(pickle.load(f))
    _P4B_PLUS_CTX["metric_mod"] = metric_mod


def _eval_b12_p4b_plus_worker(item: tuple) -> dict[str, Any]:
    wid, img_p, gt_c, gt_z, p_paths = item
    img = None
    maps: dict[str, np.ndarray] = {}
    try:
        maps = _load_and_unlink_ext_maps(p_paths)
        with Image.open(img_p) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        H, W = img.shape[:2]
        z_ok = isinstance(gt_z, str) and bool(gt_z.strip())
        sol_1 = pd.DataFrame({
            "id": [wid],
            "curves": [gt_c],
            "zone": [gt_z if z_ok else json.dumps([[0.0, 0.0, float(W), float(H)]])],
            "Usage": ["Public"],
        })

        ctx = _P4B_PLUS_CTX
        metric_mod = ctx["metric_mod"]
        ext = _extract_graph_plus_and_c4b_tracks(img, maps)
        graph = ext["graph"]
        cand_edges = ext["cand_edges"]
        c10_tracks = ext["c10_tracks"]
        ens_tracks = ext["ens_tracks"]

        ep_base = ctx["linker_base"].predict_proba(ext["X_edge_base"])
        flow_info_base: dict[str, Any] = {}
        tr_k2_base = solve_dag_mcf_tracks(
            graph,
            cand_edges,
            ep_base,
            tau_edge=float(ctx["tau_base"]),
            enable_k2=True,
            backend="auto",
            min_track_len=80.0,
            dp_tol=1.0,
            out_flow_info=flow_info_base,
        )
        ep_plus = ctx["linker_plus"].predict_proba(ext["X_edge_plus"])
        tr_k2_plus = solve_dag_mcf_tracks(
            graph, cand_edges, ep_plus, tau_edge=float(ctx["tau_plus"]), enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0
        )

        pool_dual = c10_tracks + ens_tracks
        pool_union_base = tr_k2_base + pool_dual
        pool_union_plus = tr_k2_plus + pool_dual

        scores: dict[str, tuple[float, float, float, float] | None] = {}
        diag_curves: dict[str, list[Any]] = {}
        arms_cfg = ctx["arms"]
        for arm_name in ARM_ORDER:
            use_v2_extra, _ = ARM_SPECS[arm_name]
            arm_d = arms_cfg[arm_name]
            for pool_nm in POOL_NAMES:
                key = f"{arm_name}:{pool_nm}"
                tf, tw, apq = arm_d[pool_nm]["cfg"]
                ranker = arm_d[pool_nm]["ranker"]
                tracks = pool_dual if pool_nm == "dual" else (pool_union_plus if use_v2_extra else pool_union_base)
                curves = ranker.predict_and_pack_curves(tracks, img_w=W, tau_win=tw, tau_first=tf, alpha_pq=apq, round_decimals=0)
                scores[key] = _score_one(sol_1, wid, curves, metric_mod)
                if key in ("ARM_0_base:union", "ARM_2_dup_clusters:union"):
                    diag_curves[key] = curves

        zone_use = gt_z if z_ok else json.dumps([[0.0, 0.0, float(W), float(H)]])
        claude_diags = {
            k: analyze_claude_well_diagnostics(
                gt_c,
                zone_use,
                img,
                maps,
                graph,
                tr_k2_base,
                flow_info_base,
                pool_union_base,
                diag_curves[k],
            )
            for k in ("ARM_0_base:union", "ARM_2_dup_clusters:union")
        }
        return {"wid": wid, "scores": scores, "claude_diags": claude_diags}
    finally:
        maps.clear()
        if img is not None:
            del img
        gc.collect()


def _paired_bootstrap(ref_map: dict[str, float | None], cand_map: dict[str, float | None], wids: list[str], seed: int = SEED) -> dict[str, Any]:
    keys = [w for w in wids if ref_map.get(w) is not None and cand_map.get(w) is not None]
    if not keys:
        return {"n": 0, "ref": 0.0, "cand": 0.0, "delta": 0.0, "se": 0.0, "ci": [0.0, 0.0], "p": 0.0}
    ref_v = np.array([float(ref_map[w]) for w in keys], dtype=np.float64)
    cand_v = np.array([float(cand_map[w]) for w in keys], dtype=np.float64)
    diffs = cand_v - ref_v
    rng = np.random.default_rng(seed)
    bd = diffs[rng.integers(0, len(keys), size=(10_000, len(keys)))].mean(axis=1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    return {
        "n": len(keys),
        "ref": float(ref_v.mean()),
        "cand": float(cand_v.mean()),
        "delta": float(diffs.mean()),
        "se": float(bd.std(ddof=1)) if len(keys) > 1 else 0.0,
        "ci": [float(lo), float(hi)],
        "p": float((bd > 0).mean()),
    }


def _marg_bootstrap(pw_map: dict[str, float | None], wids: list[str], seed: int = SEED) -> dict[str, Any]:
    vals = np.array([float(pw_map[w]) for w in wids if pw_map.get(w) is not None], dtype=np.float64)
    if len(vals) == 0:
        return {"n": 0, "pq": 0.0, "se": 0.0, "ci": [0.0, 0.0]}
    rng = np.random.default_rng(seed)
    bm = vals[rng.integers(0, len(vals), size=(10_000, len(vals)))].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return {"n": len(vals), "pq": float(vals.mean()), "se": float(bm.std(ddof=1)) if len(vals) > 1 else 0.0, "ci": [float(lo), float(hi)]}


def run_phase4b_plus_ablation(
    out_dir: str | Path = "/kaggle/working",
    data_root: str | Path = "/kaggle/input",
    v1_weights: str | Path | None = None,
    v2_weights: str | Path | None = None,
    m1_override: Any = None,
    m2_override: Any = None,
    cpu_workers: int = 2,
    max_inflight: int = 3,
    tile_batch: int = TILE_BATCH,
    n_b11_limit: int = N_B11_TRAIN,
    b12_limit: int = 0,
    skip_sha_check: bool = False,
) -> dict[str, Any]:
    import torch

    t_global = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    data_root_str = str(data_root)
    tmp_prob_str = os.path.join(tempfile.gettempdir(), f"_p4b_plus_prob_{os.getpid()}")
    b11_cache_dir = os.path.join(tempfile.gettempdir(), f"_p4b_plus_b11_cache_{os.getpid()}")
    shutil.rmtree(b11_cache_dir, ignore_errors=True)
    shutil.rmtree(tmp_prob_str, ignore_errors=True)
    atexit.register(shutil.rmtree, b11_cache_dir, True)
    atexit.register(shutil.rmtree, tmp_prob_str, True)

    metric_dir = _prepare_metric_dir_plus(data_root_str)
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    import metric

    has_cuda = bool(torch.cuda.is_available())
    if has_cuda:
        torch.backends.cudnn.benchmark = True
        devices = [f"cuda:{i}" for i in range(max(1, torch.cuda.device_count()))]
    else:
        devices = ["cpu"]

    if m1_override is not None and m2_override is not None:
        v1_nets = [copy.deepcopy(m1_override).to(d).eval() for d in devices]
        v2_nets = [copy.deepcopy(m2_override).to(d).eval() for d in devices]
        v1_sha, v2_sha = "override", "override"
    else:
        v1_path = Path(v1_weights) if v1_weights else Path(find("resnet34d_b01_b10_ema.pt", data_root_str))
        v1_sha = sha256_file(v1_path)
        if not skip_sha_check:
            assert v1_sha.startswith(EXPECTED_V1_SHA_PREFIX), f"v1 SHA mismatch: {v1_sha}"
        v2_path = Path(v2_weights) if v2_weights else Path(find("convnext_tiny_v2_b01_b10_ema.pt", data_root_str))
        v2_sha = sha256_file(v2_path)
        if not skip_sha_check:
            assert v2_sha.startswith(EXPECTED_V2_SHA_PREFIX), f"v2 SHA mismatch: {v2_sha}"

        ck1 = torch.load(v1_path, map_location="cpu", weights_only=False)
        sd1 = ck1["model"] if (isinstance(ck1, dict) and "model" in ck1) else ck1
        v1_nets = []
        for d in devices:
            m1 = build_resnet34d_unet(pretrained=False)
            m1.load_state_dict(sd1)
            v1_nets.append(m1.to(d).eval())
        del ck1, sd1

        ck2 = torch.load(v2_path, map_location="cpu", weights_only=False)
        sd2 = ck2["model"] if (isinstance(ck2, dict) and "model" in ck2) else ck2
        v2_nets = []
        for d in devices:
            m2 = build_convnext_v2_unet(pretrained=False)
            m2.load_state_dict(sd2)
            v2_nets.append(m2.to(d).eval())
        del ck2, sd2
        gc.collect()

    b11_csv = find("train_curves_b11.csv", data_root_str)
    b11_imgs = find("train_images_b11", data_root_str)
    b12_csv = find("train_curves_b12.csv", data_root_str)
    b12_imgs = find("train_images_b12", data_root_str)

    b11_full = pd.read_csv(b11_csv, dtype={"id": str})
    b11_full["Usage"] = "Public"
    b11_sub = b11_full.sample(min(int(n_b11_limit), len(b11_full)), random_state=SEED).reset_index(drop=True)

    sol_full = pd.read_csv(b12_csv, dtype={"id": str})
    sol_full["Usage"] = "Public"
    assert set(b11_full["id"].astype(str)).isdisjoint(set(sol_full["id"].astype(str))), "b11/b12 overlap!"
    seen80, fresh200, dev280, holdout135 = split_b12_cohorts(sol_full, seed=SEED)
    if int(b12_limit) == 0:
        assert len(holdout135) == 135, f"Expected holdout135=135 locked, got {len(holdout135)}"
    else:
        dev280 = dev280.head(int(b12_limit)).reset_index(drop=True)

    ckpt_b11_pkl = out_p / "_ckpt_b11_step2_3.pkl"
    ckpt_dev280_pkl = out_p / "_ckpt_dev280_results.pkl"
    resumed_b11 = None
    if ckpt_b11_pkl.is_file():
        try:
            with open(ckpt_b11_pkl, "rb") as f:
                cand_ckpt = pickle.load(f)
            if (
                int(cand_ckpt.get("n_b11_limit", -1)) == int(n_b11_limit)
                and cand_ckpt.get("v1_sha") == v1_sha
                and cand_ckpt.get("v2_sha") == v2_sha
            ):
                resumed_b11 = cand_ckpt
                print(
                    f"Resuming Phase 4b+ from b11 checkpoint ({ckpt_b11_pkl.name}, n={cand_ckpt['n_b11_used']}); skipping Steps 1-3.",
                    flush=True,
                )
        except Exception as exc:
            print(f"WARN: ignoring corrupt b11 checkpoint {ckpt_b11_pkl.name}: {exc}", flush=True)

    if resumed_b11 is not None:
        n_b11_used = int(resumed_b11["n_b11_used"])
        auc_base_all = float(resumed_b11["auc_base_all"])
        auc_base_cross = float(resumed_b11["auc_base_cross"])
        auc_plus_all = float(resumed_b11["auc_plus_all"])
        auc_plus_cross = float(resumed_b11["auc_plus_cross"])
        tau_base = float(resumed_b11["tau_base"])
        tau_plus = float(resumed_b11["tau_plus"])
        tau_o1 = float(resumed_b11["tau_o1"])
        linker_base = resumed_b11["linker_base"]
        linker_plus = resumed_b11["linker_plus"]
        arms_trained = resumed_b11["arms_trained"]
        b11_oof_table = resumed_b11["b11_oof_table"]
        b11_deltas = resumed_b11["b11_deltas"]
        b11_oracle_summary = resumed_b11["b11_oracle_summary"]
        _write_heartbeat(out_p, "step3_resumed", n_b11_used, n_b11_used, t_global)
    else:
        b11_rows = sort_rows_lpt([(str(r.id), os.path.join(b11_imgs, f"{r.id}.tif"), r.curves, r.zone) for r in b11_sub.itertuples(index=False)])
        _write_heartbeat(out_p, "step1_b11_ext", 0, len(b11_rows), t_global)
        print(f"Phase 4b+ Step 1/4: Extended 7-map inference on b11 (n={len(b11_rows)}) across {devices}...", flush=True)
        b11_items = _run_ext_gpu_pipeline(
            b11_rows, devices, v1_nets, v2_nets, tmp_prob_str,
            n_cpu=cpu_workers, inflight_lim=max_inflight, batch_sz=tile_batch,
            worker_fn=_b11_ext_extract_worker, worker_extra_args=(b11_cache_dir,),
            log_every=25, label="b11_ext",
            heartbeat_cb=lambda d, tot: _write_heartbeat(out_p, "step1_b11_ext", d, tot, t_global),
        )

        used_wids = {it["wid"] for it in b11_items}
        b11_used_df = b11_sub[b11_sub["id"].astype(str).isin(used_wids)].reset_index(drop=True)
        b11_wids = [str(w) for w in b11_used_df["id"]]
        n_b11_used = len(b11_used_df)

        Xb_blocks = [it["X_edge_base"] for it in b11_items if len(it["X_edge_base"]) > 0]
        Xp_blocks = [it["X_edge_plus"] for it in b11_items if len(it["X_edge_plus"]) > 0]
        y_blocks = [it["y_edge"] for it in b11_items if len(it["y_edge"]) > 0]
        g_blocks = [np.full(len(it["y_edge"]), it["wid"]) for it in b11_items if len(it["y_edge"]) > 0]
        Xb_all = np.vstack(Xb_blocks).astype(np.float32) if Xb_blocks else np.zeros((0, len(EDGE_FEATURE_NAMES)), dtype=np.float32)
        Xp_all = np.vstack(Xp_blocks).astype(np.float32) if Xp_blocks else np.zeros((0, len(EDGE_FEATURE_NAMES_PLUS)), dtype=np.float32)
        y_all = np.concatenate(y_blocks) if y_blocks else np.zeros(0, dtype=np.int32)
        g_all = np.concatenate(g_blocks) if g_blocks else np.zeros(0, dtype=object)

        n_splits_b11 = min(5, max(2, len(np.unique(g_all)))) if len(g_all) > 0 else 2
        linker_base = EdgeLinkerGBDT(seed=SEED)
        oof_ep_base = linker_base.fit_oof(Xb_all, y_all, g_all, n_splits=n_splits_b11)
        linker_base.set_single_thread_inference()

        linker_plus = EdgeLinkerGBDT(seed=SEED)
        oof_ep_plus = linker_plus.fit_oof(Xp_all, y_all, g_all, n_splits=n_splits_b11)
        linker_plus.set_single_thread_inference()

        auc_base_all = float(roc_auc_score(y_all, oof_ep_base)) if len(np.unique(y_all)) > 1 else 0.5
        auc_plus_all = float(roc_auc_score(y_all, oof_ep_plus)) if len(np.unique(y_all)) > 1 else 0.5
        cross_mask = (Xb_all[:, 0] > 0.5) | (Xb_all[:, 10] > 1.5) | (Xb_all[:, 11] > 1.5) if len(Xb_all) > 0 else np.zeros(0, dtype=bool)
        if np.any(cross_mask) and len(np.unique(y_all[cross_mask])) > 1:
            auc_base_cross = float(roc_auc_score(y_all[cross_mask], oof_ep_base[cross_mask]))
            auc_plus_cross = float(roc_auc_score(y_all[cross_mask], oof_ep_plus[cross_mask]))
        else:
            auc_base_cross, auc_plus_cross = auc_base_all, auc_plus_all

        Xo1_blocks = [it["X_edge_o1"] for it in b11_items if it.get("X_edge_o1") is not None and len(it["X_edge_o1"]) > 0]
        yo1_blocks = [it["y_edge_o1"] for it in b11_items if it.get("y_edge_o1") is not None and len(it["y_edge_o1"]) > 0]
        go1_blocks = [np.full(len(it["y_edge_o1"]), it["wid"]) for it in b11_items if it.get("y_edge_o1") is not None and len(it["y_edge_o1"]) > 0]
        Xo1_all = np.vstack(Xo1_blocks).astype(np.float32) if Xo1_blocks else np.zeros((0, len(EDGE_FEATURE_NAMES)), dtype=np.float32)
        yo1_all = np.concatenate(yo1_blocks) if yo1_blocks else np.zeros(0, dtype=np.int32)
        go1_all = np.concatenate(go1_blocks) if go1_blocks else np.zeros(0, dtype=object)

        linker_o1 = EdgeLinkerGBDT(seed=SEED)
        oof_ep_o1 = linker_o1.fit_oof(Xo1_all, yo1_all, go1_all, n_splits=min(5, max(2, len(np.unique(go1_all)))) if len(go1_all) > 0 else 2)
        linker_o1.set_single_thread_inference()
        auc_o1_all = float(roc_auc_score(yo1_all, oof_ep_o1)) if len(np.unique(yo1_all)) > 1 else 0.5

        print(
            f"Step 2/4 EdgeLinker b11 OOF AUC: base={auc_base_all:.4f} (cross={auc_base_cross:.4f}) | "
            f"v2_extra={auc_plus_all:.4f} (cross={auc_plus_cross:.4f}) | O1_gt_split={auc_o1_all:.4f}",
            flush=True,
        )
        _write_heartbeat(out_p, "step2_edge_linker_done", 1, 1, t_global, {"auc_base": round(auc_base_all, 4), "auc_plus": round(auc_plus_all, 4)})

        ep_b_map, ep_p_map, ep_o1_map = {}, {}, {}
        b11_item_wids: list[str] = []
        off = 0
        off_o1 = 0
        for it in b11_items:
            wid_i = str(it["wid"])
            b11_item_wids.append(wid_i)
            m = len(it["y_edge"])
            ep_b_map[wid_i] = oof_ep_base[off:off + m]
            ep_p_map[wid_i] = oof_ep_plus[off:off + m]
            off += m
            mo1 = len(it["y_edge_o1"]) if it.get("y_edge_o1") is not None else 0
            ep_o1_map[wid_i] = oof_ep_o1[off_o1:off_o1 + mo1]
            off_o1 += mo1

        # Free edge feature matrices before tau sweep & Step 3 Ranker2R fitting to prevent OOM
        del b11_items, Xb_blocks, Xp_blocks, y_blocks, g_blocks, Xb_all, Xp_all, y_all, g_all
        del Xo1_blocks, yo1_blocks, go1_blocks, Xo1_all, yo1_all, go1_all, oof_ep_base, oof_ep_plus, oof_ep_o1
        gc.collect()

        def _sweep_tau(ep_map: dict[str, np.ndarray], tag: str, graph_key: str = "graph", edge_key: str = "cand_edges") -> float:
            sweep_df = b11_used_df.head(min(48, len(b11_used_df))).copy()
            best_te, best_pq = 0.45, -1.0
            for tau_e in (0.35, 0.45, 0.55):
                preds_sw = []
                for w in sweep_df["id"].astype(str):
                    with open(os.path.join(b11_cache_dir, f"{w}.pkl"), "rb") as f:
                        rec = pickle.load(f)
                    trs = solve_dag_mcf_tracks(rec[graph_key], rec[edge_key], ep_map[w], tau_edge=tau_e, enable_k2=True, backend="auto", min_track_len=80.0)
                    cs, _ = slice_and_pack_window_slots([t["poly"] for t in trs], eps_y=0.6, round_decimals=0) if trs else ([], 0)
                    preds_sw.append(_format_curves_json(cs))
                sub_sw = pd.DataFrame({"id": sweep_df["id"], "curves": preds_sw})
                det_sw = metric.score_per_well(sweep_df, sub_sw, "id", details=True, n_jobs=min(8, os.cpu_count() or 1))
                pq_sw = float(np.mean([v[0] for v in det_sw.values() if v is not None])) if det_sw else 0.0
                if pq_sw > best_pq:
                    best_pq, best_te = pq_sw, float(tau_e)
            print(f"  [{tag}] tau_edge={best_te:.2f} (pq={best_pq:.4f})", flush=True)
            return best_te

        tau_base = _sweep_tau(ep_b_map, "base")
        tau_plus = _sweep_tau(ep_p_map, "v2_extra")
        tau_o1 = _sweep_tau(ep_o1_map, "O1_gt_split", graph_key="graph_o1", edge_key="cand_edges_o1")

        print("Step 3/4: Building MCF k=2 & fitting 4-arm Ranker2R + O1/O2 Chimera Oracle sequentially...", flush=True)

        def _collect_wr_pool(pool_mode: str, ep_map: dict[str, np.ndarray] | None, tau: float) -> list[dict[str, Any]]:
            tasks = [
                (wid_i, os.path.join(b11_cache_dir, f"{wid_i}.pkl"), pool_mode, ep_map[wid_i] if ep_map is not None else None, tau)
                for wid_i in b11_item_wids
            ]
            wr_out: list[dict[str, Any]] = []
            with mp.get_context("spawn").Pool(processes=min(2, max(1, cpu_workers)), maxtasksperchild=6) as pool:
                for wr in pool.imap(_build_single_pool_wr_worker, tasks, chunksize=1):
                    wr_out.extend(wr)
            return wr_out

        arms_trained: dict[str, dict[str, Any]] = {arm: {} for arm in ARM_ORDER}
        b11_oof_table: dict[str, dict[str, Any]] = {arm: {} for arm in ARM_ORDER}

        # Pool 1: dual (shared by ARM_0/ARM_1 and ARM_2/ARM_3)
        wr_dual = _collect_wr_pool("dual", None, 0.0)
        rk_d0, cfg_d0, pq_d0, pw_d0 = _tune_ranker_oof_plus("ARM_0_base:dual", wr_dual, b11_used_df, b11_wids, metric, use_dup_clusters=False)
        for arm_n in ("ARM_0_base", "ARM_1_v2_extra"):
            arms_trained[arm_n]["dual"] = {"ranker": rk_d0, "cfg": cfg_d0}
            b11_oof_table[arm_n]["dual"] = {"pq": pq_d0, "cfg": list(cfg_d0), "pw": pw_d0}
        rk_d2, cfg_d2, pq_d2, pw_d2 = _tune_ranker_oof_plus("ARM_2_dup_clusters:dual", wr_dual, b11_used_df, b11_wids, metric, use_dup_clusters=True)
        for arm_n in ("ARM_2_dup_clusters", "ARM_3_both"):
            arms_trained[arm_n]["dual"] = {"ranker": rk_d2, "cfg": cfg_d2}
            b11_oof_table[arm_n]["dual"] = {"pq": pq_d2, "cfg": list(cfg_d2), "pw": pw_d2}
        del wr_dual
        gc.collect()
        _write_heartbeat(out_p, "step3_pool_dual_done", 1, 4, t_global)

        # Pool 2: union_base + O3 chimera split oracle (must run before ARM_2 overwrites oof_r2)
        wr_ub = _collect_wr_pool("union_base", ep_b_map, tau_base)
        rk_u0, cfg_u0, pq_u0, pw_u0 = _tune_ranker_oof_plus("ARM_0_base:union", wr_ub, b11_used_df, b11_wids, metric, use_dup_clusters=False)
        arms_trained["ARM_0_base"]["union"] = {"ranker": rk_u0, "cfg": cfg_u0}
        b11_oof_table["ARM_0_base"]["union"] = {"pq": pq_u0, "cfg": list(cfg_u0), "pw": pw_u0}

        base_u_preds = _pack_oof_rank2_predictions(
            wr_ub, tau_first=float(cfg_u0[0]), tau_win=float(cfg_u0[1]), alpha_pq=float(cfg_u0[2]), target_wids=b11_wids
        )
        pw_o3: dict[str, float] = {}
        o3_chimeras_split = 0
        for r in b11_used_df.itertuples(index=False):
            wid_r = str(r.id)
            o3_res = compute_window_chimera_split_oracle(r.curves, base_u_preds.get(wid_r, "[]"), r.zone)
            o3_chimeras_split += int(o3_res["n_chimeras_split"])
            if o3_res["well_pq_oracle"] is not None:
                pw_o3[wid_r] = float(o3_res["well_pq_oracle"])
        pq_o3 = float(np.mean(list(pw_o3.values()))) if pw_o3 else 0.0

        rk_u2, cfg_u2, pq_u2, pw_u2 = _tune_ranker_oof_plus("ARM_2_dup_clusters:union", wr_ub, b11_used_df, b11_wids, metric, use_dup_clusters=True)
        arms_trained["ARM_2_dup_clusters"]["union"] = {"ranker": rk_u2, "cfg": cfg_u2}
        b11_oof_table["ARM_2_dup_clusters"]["union"] = {"pq": pq_u2, "cfg": list(cfg_u2), "pw": pw_u2}
        del wr_ub, base_u_preds
        gc.collect()
        _write_heartbeat(out_p, "step3_pool_union_base_done", 2, 4, t_global)

        # Pool 3: union_plus
        wr_up = _collect_wr_pool("union_plus", ep_p_map, tau_plus)
        rk_u1, cfg_u1, pq_u1, pw_u1 = _tune_ranker_oof_plus("ARM_1_v2_extra:union", wr_up, b11_used_df, b11_wids, metric, use_dup_clusters=False)
        arms_trained["ARM_1_v2_extra"]["union"] = {"ranker": rk_u1, "cfg": cfg_u1}
        b11_oof_table["ARM_1_v2_extra"]["union"] = {"pq": pq_u1, "cfg": list(cfg_u1), "pw": pw_u1}
        rk_u3, cfg_u3, pq_u3, pw_u3 = _tune_ranker_oof_plus("ARM_3_both:union", wr_up, b11_used_df, b11_wids, metric, use_dup_clusters=True)
        arms_trained["ARM_3_both"]["union"] = {"ranker": rk_u3, "cfg": cfg_u3}
        b11_oof_table["ARM_3_both"]["union"] = {"pq": pq_u3, "cfg": list(cfg_u3), "pw": pw_u3}
        del wr_up
        gc.collect()
        _write_heartbeat(out_p, "step3_pool_union_plus_done", 3, 4, t_global)

        # Pool 4 & 5: O1 and O2 Chimera Oracles
        wr_o1 = _collect_wr_pool("union_o1", ep_o1_map, tau_o1)
        _, _, pq_o1, pw_o1 = _tune_ranker_oof_plus("O1_gt_run_split", wr_o1, b11_used_df, b11_wids, metric, use_dup_clusters=False)
        del wr_o1
        gc.collect()

        wr_o2 = _collect_wr_pool("union_o2", None, 0.50)
        _, _, pq_o2, pw_o2 = _tune_ranker_oof_plus("O2_gt_run_split_gt_edges", wr_o2, b11_used_df, b11_wids, metric, use_dup_clusters=False)
        del wr_o2, ep_b_map, ep_p_map, ep_o1_map
        shutil.rmtree(b11_cache_dir, ignore_errors=True)
        gc.collect()
        _write_heartbeat(out_p, "step3_oracles_done", 4, 4, t_global)

        ref_base_u_pw = b11_oof_table["ARM_0_base"]["union"]["pw"]
        o1_boot = _paired_bootstrap(ref_base_u_pw, pw_o1, b11_wids, seed=SEED)
        o2_boot = _paired_bootstrap(ref_base_u_pw, pw_o2, b11_wids, seed=SEED)
        o3_boot = _paired_bootstrap(ref_base_u_pw, pw_o3, b11_wids, seed=SEED)
        b11_oracle_summary: dict[str, Any] = {
            "ARM_0_base_union": {"pq": float(b11_oof_table["ARM_0_base"]["union"]["pq"])},
            "O1_gt_run_split": {"tag": "[oracle]", "pq": float(pq_o1), "delta": float(o1_boot["delta"]), "se": float(o1_boot["se"]), "p": float(o1_boot["p"]), "ci": o1_boot["ci"], "edge_auc": auc_o1_all},
            "O2_gt_run_split_gt_edges": {"tag": "[oracle]", "pq": float(pq_o2), "delta": float(o2_boot["delta"]), "se": float(o2_boot["se"]), "p": float(o2_boot["p"]), "ci": o2_boot["ci"]},
            "O3_window_chimera_split": {"tag": "[oracle]", "pq": float(pq_o3), "delta": float(o3_boot["delta"]), "se": float(o3_boot["se"]), "p": float(o3_boot["p"]), "ci": o3_boot["ci"], "n_chimeras_split": int(o3_chimeras_split)},
            "v3b_oracle_gate": {
                "threshold": 0.015,
                "deciding_oracle": "O1_gt_run_split",
                "o1_delta": float(o1_boot["delta"]),
                "o1_se": float(o1_boot["se"]),
                "o1_ci": o1_boot["ci"],
                "o2_delta": float(o2_boot["delta"]),
                "o3_delta": float(o3_boot["delta"]),
                "o1_pass": bool(o1_boot["delta"] >= 0.015),
                "o2_pass": bool(o2_boot["delta"] >= 0.015),
                "v3b_pilot_recommended": bool(o1_boot["delta"] >= 0.015),
            },
        }

        gc.collect()

        b11_deltas: dict[str, dict[str, Any]] = {}
        for pool_nm in POOL_NAMES:
            ref_pw = b11_oof_table["ARM_0_base"][pool_nm]["pw"]
            b11_deltas[pool_nm] = {}
            for arm_name in ARM_ORDER[1:]:
                b11_deltas[pool_nm][arm_name] = _paired_bootstrap(ref_pw, b11_oof_table[arm_name][pool_nm]["pw"], b11_wids, seed=SEED)

        # Incremental disk checkpoint right after b11 OOF & O1..O3 oracle (never lose if Step 4 times out)
        b11_ckpt = {
            "n_b11_train": n_b11_used,
            "edge_oof_auc": {
                "base_all": auc_base_all,
                "base_cross": auc_base_cross,
                "plus_all": auc_plus_all,
                "plus_cross": auc_plus_cross,
            },
            "tau_edge": {"base": tau_base, "plus": tau_plus, "o1": tau_o1},
            "b11_oof": {
                arm: {p: {"pq": b11_oof_table[arm][p]["pq"], "cfg": b11_oof_table[arm][p]["cfg"]} for p in POOL_NAMES}
                for arm in ARM_ORDER
            },
            "b11_deltas_vs_base": b11_deltas,
            "b11_chimera_oracle": b11_oracle_summary,
            "elapsed_min": round((time.time() - t_global) / 60.0, 2),
        }
        (out_p / "b11_stage_checkpoint.json").write_text(json.dumps(b11_ckpt, indent=2) + "\n", encoding="utf-8")
        b11_txt_lines = [
            f"=== B11 CHECKPOINT (n={n_b11_used}, elapsed={b11_ckpt['elapsed_min']:.1f} min) ===",
            format_claude_diagnostics_report(b11_oracle_summary, {}),
            "--- b11 OOF ARM_0..3 (paired vs ARM_0_base) ---",
        ]
        for arm_name in ARM_ORDER:
            d_pq = b11_oof_table[arm_name]["dual"]["pq"]
            u_pq = b11_oof_table[arm_name]["union"]["pq"]
            if arm_name == "ARM_0_base":
                b11_txt_lines.append(f"  {arm_name:20s} | dual={d_pq:.4f} | union={u_pq:.4f}")
            else:
                dd = b11_deltas["dual"][arm_name]
                ud = b11_deltas["union"][arm_name]
                b11_txt_lines.append(
                    f"  {arm_name:20s} | dual={d_pq:.4f} ({dd['delta']:+.4f}, SE={dd['se']:.4f}, P={dd['p']:.4f}) | "
                    f"union={u_pq:.4f} ({ud['delta']:+.4f}, SE={ud['se']:.4f}, P={ud['p']:.4f})"
                )
        b11_txt = "\n".join(b11_txt_lines) + "\n"
        (out_p / "b11_oracle_and_oof_report.txt").write_text(b11_txt, encoding="utf-8")
        print(b11_txt, flush=True)

        tmp_b11_ckpt = out_p / f"._{ckpt_b11_pkl.name}.tmp"
        with open(tmp_b11_ckpt, "wb") as f:
            pickle.dump(
                {
                    "n_b11_limit": int(n_b11_limit),
                    "n_b11_used": n_b11_used,
                    "v1_sha": v1_sha,
                    "v2_sha": v2_sha,
                    "auc_base_all": auc_base_all,
                    "auc_base_cross": auc_base_cross,
                    "auc_plus_all": auc_plus_all,
                    "auc_plus_cross": auc_plus_cross,
                    "tau_base": tau_base,
                    "tau_plus": tau_plus,
                    "tau_o1": tau_o1,
                    "linker_base": linker_base,
                    "linker_plus": linker_plus,
                    "arms_trained": arms_trained,
                    "b11_oof_table": b11_oof_table,
                    "b11_deltas": b11_deltas,
                    "b11_oracle_summary": b11_oracle_summary,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        tmp_b11_ckpt.replace(ckpt_b11_pkl)

    models_pkl_path = out_p / "phase4b_plus_all_arms_tmp.pkl"
    with open(models_pkl_path, "wb") as f:
        pickle.dump(
            {
                "linker_base": linker_base,
                "tau_base": tau_base,
                "linker_plus": linker_plus,
                "tau_plus": tau_plus,
                "arms": arms_trained,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    resumed_b12_results: list[dict[str, Any]] = []
    if ckpt_dev280_pkl.is_file():
        try:
            with open(ckpt_dev280_pkl, "rb") as f:
                cand_d280 = pickle.load(f)
            if cand_d280.get("v1_sha") == v1_sha and cand_d280.get("v2_sha") == v2_sha:
                resumed_b12_results = list(cand_d280.get("results", []))
                print(
                    f"Resuming Step 4/4 dev280 from checkpoint: {len(resumed_b12_results)} wells already completed.",
                    flush=True,
                )
        except Exception as exc:
            print(f"WARN: ignoring corrupt dev280 checkpoint {ckpt_dev280_pkl.name}: {exc}", flush=True)

    done_b12_wids = {str(r["wid"]) for r in resumed_b12_results}
    all_b12_rows = sort_rows_lpt([(str(r.id), os.path.join(b12_imgs, f"{r.id}.tif"), r.curves, r.zone) for r in dev280.itertuples(index=False)])
    rem_b12_rows = [row for row in all_b12_rows if row[0] not in done_b12_wids]

    def _dev280_ckpt_cb(snap: list[dict[str, Any]]) -> None:
        merged = resumed_b12_results + list(snap)
        snap_by_wid = {r["wid"]: r["scores"] for r in merged}
        snap_wids = list(snap_by_wid.keys())
        snap_deltas: dict[str, Any] = {}
        for pool_nm in POOL_NAMES:
            ref_pw = {w: (snap_by_wid[w][f"ARM_0_base:{pool_nm}"][0] if snap_by_wid[w].get(f"ARM_0_base:{pool_nm}") is not None else None) for w in snap_wids}
            snap_deltas[pool_nm] = {
                arm_name: _paired_bootstrap(
                    ref_pw,
                    {w: (snap_by_wid[w][f"{arm_name}:{pool_nm}"][0] if snap_by_wid[w].get(f"{arm_name}:{pool_nm}") is not None else None) for w in snap_wids},
                    snap_wids,
                    seed=SEED,
                )
                for arm_name in ARM_ORDER[1:]
            }
        snap_diags = {
            k: aggregate_claude_diagnostics([r["claude_diags"][k] for r in merged if "claude_diags" in r and k in r["claude_diags"]])
            for k in ("ARM_0_base:union", "ARM_2_dup_clusters:union")
        }
        (out_p / "dev280_progress_checkpoint.json").write_text(
            json.dumps(
                {
                    "n_done": len(snap_wids),
                    "elapsed_min": round((time.time() - t_global) / 60.0, 2),
                    "deltas_vs_base": snap_deltas,
                    "dev280_union_diags": snap_diags,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        tmp_d280_ckpt = out_p / f"._{ckpt_dev280_pkl.name}.tmp"
        with open(tmp_d280_ckpt, "wb") as f:
            pickle.dump({"v1_sha": v1_sha, "v2_sha": v2_sha, "results": merged}, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_d280_ckpt.replace(ckpt_dev280_pkl)

    _write_heartbeat(out_p, "step4_b12_dev280", len(resumed_b12_results), len(all_b12_rows), t_global)
    print(f"Step 4/4: Evaluating 4 arms x 2 pools strictly [nested] on b12-dev280 (remaining {len(rem_b12_rows)}/{len(all_b12_rows)})...", flush=True)
    if rem_b12_rows:
        new_b12_results = _run_ext_gpu_pipeline(
            rem_b12_rows, devices, v1_nets, v2_nets, tmp_prob_str,
            n_cpu=cpu_workers, inflight_lim=max_inflight, batch_sz=tile_batch,
            worker_fn=_eval_b12_p4b_plus_worker,
            worker_init=_init_p4b_plus_eval_worker,
            worker_initargs=(str(models_pkl_path), metric_dir),
            log_every=25, label="b12_ext",
            max_elapsed_s=11.2 * 3600.0,
            t_global_start=t_global,
            checkpoint_cb=_dev280_ckpt_cb,
            checkpoint_every=50,
            heartbeat_cb=lambda d, tot: _write_heartbeat(
                out_p, "step4_b12_dev280", len(resumed_b12_results) + d, len(all_b12_rows), t_global
            ),
        )
        b12_results = resumed_b12_results + new_b12_results
    else:
        b12_results = resumed_b12_results

    by_wid = {r["wid"]: r["scores"] for r in b12_results}
    cohorts = [
        ("dev280", "[b12-dev280-nested]", [str(w) for w in dev280["id"] if str(w) in by_wid]),
        ("seen80", "[b12-seen80-nested]", [str(w) for w in seen80["id"] if str(w) in by_wid]),
        ("fresh200", "[b12-fresh200-nested]", [str(w) for w in fresh200["id"] if str(w) in by_wid]),
    ]
    cohorts_summary: dict[str, Any] = {}
    for coh_name, coh_tag, wids_c in cohorts:
        if not wids_c:
            continue
        coh_d: dict[str, Any] = {"tag": coh_tag, "n": len(wids_c), "arms": {}, "deltas_vs_base": {}}
        for arm_name in ARM_ORDER:
            coh_d["arms"][arm_name] = {}
            for pool_nm in POOL_NAMES:
                key = f"{arm_name}:{pool_nm}"
                pw = {w: (by_wid[w][key][0] if by_wid[w].get(key) is not None else None) for w in wids_c}
                coh_d["arms"][arm_name][pool_nm] = _marg_bootstrap(pw, wids_c, seed=SEED)
        for pool_nm in POOL_NAMES:
            ref_pw = {w: (by_wid[w][f"ARM_0_base:{pool_nm}"][0] if by_wid[w].get(f"ARM_0_base:{pool_nm}") is not None else None) for w in wids_c}
            coh_d["deltas_vs_base"][pool_nm] = {}
            for arm_name in ARM_ORDER[1:]:
                cand_pw = {w: (by_wid[w][f"{arm_name}:{pool_nm}"][0] if by_wid[w].get(f"{arm_name}:{pool_nm}") is not None else None) for w in wids_c}
                coh_d["deltas_vs_base"][pool_nm][arm_name] = _paired_bootstrap(ref_pw, cand_pw, wids_c, seed=SEED)
        cohorts_summary[coh_name] = coh_d

    # Acceptance gate evaluation (`b11_oof_delta >= +0.003 AND P > 0.95` AND positive `dev280` confirmation)
    best_arm = "ARM_0_base"
    best_b11_union = b11_oof_table["ARM_0_base"]["union"]["pq"]
    acceptance: dict[str, Any] = {}
    for arm_name in ARM_ORDER[1:]:
        b11_d = b11_deltas["union"][arm_name]
        dev_d = cohorts_summary.get("dev280", {}).get("deltas_vs_base", {}).get("union", {}).get(arm_name, {"delta": 0.0})
        passed = bool(b11_d["delta"] >= ACCEPT_MIN_B11_DELTA and b11_d["p"] > ACCEPT_MIN_B11_P and dev_d["delta"] > 0.0)
        acceptance[arm_name] = {
            "b11_union_delta": b11_d["delta"],
            "b11_union_p": b11_d["p"],
            "dev280_union_delta": dev_d["delta"],
            "accepted": passed,
        }
        if passed and b11_oof_table[arm_name]["union"]["pq"] > best_b11_union:
            best_b11_union = b11_oof_table[arm_name]["union"]["pq"]
            best_arm = arm_name

    # Save final winning models pickle (or clean metadata if none passed)
    final_pkl = out_p / "phase4b_plus_models.pkl"
    use_v2_win, use_dup_win = ARM_SPECS[best_arm]
    final_payload: dict[str, Any] = {
        "winning_arm": best_arm,
        "gate_passed": best_arm != "ARM_0_base",
        "use_v2_extra": use_v2_win,
        "use_dup_clusters": use_dup_win,
        "edge_feature_names": EDGE_FEATURE_NAMES_PLUS if use_v2_win else EDGE_FEATURE_NAMES,
        "r1_feature_names": R1_FEATURE_NAMES,
        "r2_feature_names": R2_FEATURE_NAMES_PLUS if use_dup_win else R2_FEATURE_NAMES,
        "v1_sha": v1_sha,
        "v2_sha": v2_sha,
    }
    if best_arm != "ARM_0_base":
        final_payload.update({
            "linker": linker_plus if use_v2_win else linker_base,
            "tau_edge": tau_plus if use_v2_win else tau_base,
            "ranker_dual": arms_trained[best_arm]["dual"]["ranker"],
            "dual_cfg": arms_trained[best_arm]["dual"]["cfg"],
            "ranker_union": arms_trained[best_arm]["union"]["ranker"],
            "union_cfg": arms_trained[best_arm]["union"]["cfg"],
        })
    with open(final_pkl, "wb") as f:
        pickle.dump(final_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    models_pkl_path.unlink(missing_ok=True)

    dev280_diags_agg = {
        k: aggregate_claude_diagnostics([r["claude_diags"][k] for r in b12_results if "claude_diags" in r and k in r["claude_diags"]])
        for k in ("ARM_0_base:union", "ARM_2_dup_clusters:union")
    }
    claude_diag_payload = {
        "b11_chimera_oracle": b11_oracle_summary,
        "dev280_union": dev280_diags_agg,
    }
    claude_diag_txt = format_claude_diagnostics_report(b11_oracle_summary, dev280_diags_agg)

    summary = {
        "v1_sha": v1_sha,
        "v2_sha": v2_sha,
        "n_b11_train": n_b11_used,
        "n_b12_dev_eval": len(b12_results),
        "n_holdout135_untouched": len(holdout135),
        "edge_feature_dims": {"base": len(EDGE_FEATURE_NAMES), "plus": len(EDGE_FEATURE_NAMES_PLUS)},
        "r2_feature_dims": {"base": len(R2_FEATURE_NAMES), "plus": len(R2_FEATURE_NAMES_PLUS)},
        "edge_oof_auc": {
            "base_all": auc_base_all,
            "base_cross": auc_base_cross,
            "plus_all": auc_plus_all,
            "plus_cross": auc_plus_cross,
        },
        "tau_edge": {"base": tau_base, "plus": tau_plus, "o1": tau_o1},
        "b11_oof": {
            arm: {p: {"pq": b11_oof_table[arm][p]["pq"], "cfg": b11_oof_table[arm][p]["cfg"]} for p in POOL_NAMES}
            for arm in ARM_ORDER
        },
        "b11_deltas_vs_base": b11_deltas,
        "cohorts": cohorts_summary,
        "acceptance": acceptance,
        "winning_arm": best_arm,
        "gate_passed": best_arm != "ARM_0_base",
        "claude_diagnostics": claude_diag_payload,
        "elapsed_min": round((time.time() - t_global) / 60.0, 2),
    }

    lines = [
        f"=== PHASE 4B+ PAIRED 4-ARM ABLATION (b11 n={n_b11_used}, b12-dev n={len(b12_results)}, holdout135={len(holdout135)} locked) ===",
        f"EdgeLinker b11 OOF AUC: base={auc_base_all:.4f} (cross={auc_base_cross:.4f}) | v2_extra={auc_plus_all:.4f} (cross={auc_plus_cross:.4f})",
        f"Gate rule: b11_oof_delta >= +{ACCEPT_MIN_B11_DELTA:.3f} & P > {ACCEPT_MIN_B11_P:.2f} & dev280_delta > 0.0 -> winning_arm={best_arm}",
        "",
        "--- b11 OOF (5-fold GroupKFold) ---",
    ]
    for arm in ARM_ORDER:
        d_pq = b11_oof_table[arm]["dual"]["pq"]
        u_pq = b11_oof_table[arm]["union"]["pq"]
        if arm == "ARM_0_base":
            lines.append(f"  {arm:20s} | dual={d_pq:.4f} | union={u_pq:.4f}")
        else:
            dd = b11_deltas["dual"][arm]
            ud = b11_deltas["union"][arm]
            lines.append(
                f"  {arm:20s} | dual={d_pq:.4f} ({dd['delta']:+.4f}, P={dd['p']:.4f}) | "
                f"union={u_pq:.4f} ({ud['delta']:+.4f}, P={ud['p']:.4f})"
            )
    for coh_name in ("dev280", "seen80", "fresh200"):
        if coh_name not in cohorts_summary:
            continue
        cd = cohorts_summary[coh_name]
        lines.append(f"\n--- {coh_name} ({cd['tag']}, n={cd['n']}) ---")
        for arm in ARM_ORDER:
            da = cd["arms"][arm]["dual"]
            ua = cd["arms"][arm]["union"]
            if arm == "ARM_0_base":
                lines.append(f"  {arm:20s} | dual={da['pq']:.4f} | union={ua['pq']:.4f}")
            else:
                dd = cd["deltas_vs_base"]["dual"][arm]
                ud = cd["deltas_vs_base"]["union"][arm]
                lines.append(
                    f"  {arm:20s} | dual={da['pq']:.4f} ({dd['delta']:+.4f}, P={dd['p']:.4f}) | "
                    f"union={ua['pq']:.4f} ({ud['delta']:+.4f}, P={ud['p']:.4f})"
                )

    (out_p / "phase4b_plus_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_p / "phase4b_plus_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_p / "claude_diagnostics_report.txt").write_text(claude_diag_txt, encoding="utf-8")
    (out_p / "claude_diagnostics_summary.json").write_text(json.dumps(claude_diag_payload, indent=2) + "\n", encoding="utf-8")
    ckpt_b11_pkl.unlink(missing_ok=True)
    ckpt_dev280_pkl.unlink(missing_ok=True)
    _write_heartbeat(out_p, "done", len(all_b12_rows), len(all_b12_rows), t_global)
    print(claude_diag_txt, flush=True)
    print(f"Phase 4b+ DONE in {summary['elapsed_min']:.1f} min -> {out_p / 'phase4b_plus_report.txt'}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 4b+ Paired 4-Arm Ablation (b11 OOF -> b12-dev280)")
    ap.add_argument("--out-dir", default="/kaggle/working")
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--v1-weights", default="")
    ap.add_argument("--v2-weights", default="")
    ap.add_argument("--cpu-workers", type=int, default=2)
    ap.add_argument("--max-inflight", type=int, default=3)
    ap.add_argument("--tile-batch", type=int, default=TILE_BATCH)
    ap.add_argument("--n-b11-limit", type=int, default=N_B11_TRAIN)
    ap.add_argument("--b12-limit", type=int, default=0)
    ap.add_argument("--skip-sha-check", action="store_true")
    args = ap.parse_args()
    run_phase4b_plus_ablation(
        out_dir=args.out_dir,
        data_root=args.data_root,
        v1_weights=args.v1_weights or None,
        v2_weights=args.v2_weights or None,
        cpu_workers=args.cpu_workers,
        max_inflight=args.max_inflight,
        tile_batch=args.tile_batch,
        n_b11_limit=args.n_b11_limit,
        b12_limit=args.b12_limit,
        skip_sha_check=bool(args.skip_sha_check),
    )


if __name__ == "__main__":
    main()
