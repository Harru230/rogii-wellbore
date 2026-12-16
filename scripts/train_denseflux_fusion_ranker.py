"""DenseFlux + 16D + P4B_5 (wise50) Multi-Stream Fusion Ranker (`b11` OOF -> `[b12-dev280-nested]`).

Strict protocol:
  * Excludes all 20 held-out `b11_eval80` wells (`configs/b11_standalone_eval_windows.json`) from `b11` training.
  * `b12 holdout135` (135 wells) is 100% locked/untouched (`assert disjoint`).
  * Atomic per-well disk cache on `E:` (`/mnt/e/rogii_cache/df_fusion_v1/`) with SHA256 metadata & disk guard.
  * Overlaps `p4b._extract_graph_and_c4b_tracks` (CPU) with `DenseFlux` batched forward+decode (GPU+CPU) per well.
  * Evaluates 5 stages strictly `[b12-dev280-nested]` with paired bootstrap (`10,000` draws), 4-mode TIFF breakdown,
    window crowding breakdown (`gt 1-2`, `gt 3-5`, `gt >= 6`), and 50-well `eval == sub` parity verification.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import shutil
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Sequence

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

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.train_phase5_fusion_ranker import (  # noqa: E402
    _atomic_pickle_dump,
    _atomic_write_text,
    _git_commit_short,
    _load_excluded_b11_wells,
    _load_metric,
    _sha256_file,
    paired_bootstrap,
)
from src.curve_pq import WINDOW, _Parts, _parse_curves, _parse_zone, _match  # noqa: E402
from src.dense_flux_emb import build_dense_flux_emb_net  # noqa: E402
from src.denseflux_fusion import (  # noqa: E402
    DF_ALT_TAG,
    DF_FUSION_FEATURE_NAMES,
    DF_MAIN_TAG,
    DF_TWIN_TAG,
    add_denseflux_fusion_features,
    decode_denseflux_packs_to_tracks,
    infer_denseflux_full_well_tracks,
    predict_well_5maps_in_memory,
    run_denseflux_gpu_only,
)
from src.phase4_linker_ranker import (  # noqa: E402
    WindowRanker2Round,
    _build_r2_features_for_window,
    _greedy_best_match_score,
    build_window_training_data_for_well,
    extract_window_candidates,
)
from src.phase5_streams import union_tracks  # noqa: E402

SEED = 2026
DEFAULT_B11_EXCLUDE = str(REPO_ROOT / "configs" / "b11_standalone_eval_windows.json")
GRID = [
    (tf, tw, apq)
    for tf in (0.14, 0.20, 0.26)
    for tw in (0.26, 0.32, 0.38, 0.44)
    for apq in (0.0, 0.25, 0.45)
]


def check_disk_guard(min_free_gb: float = 15.0, paths: tuple[str, ...] = ("/mnt/e", "/mnt/c")) -> dict[str, float]:
    out: dict[str, float] = {}
    for p in paths:
        if os.path.exists(p):
            gb = shutil.disk_usage(p).free / (1024.0 ** 3)
            out[p] = round(gb, 2)
            if gb < float(min_free_gb):
                raise RuntimeError(f"Disk guard triggered on {p}: {gb:.2f} GB < {min_free_gb:.1f} GB!")
    return out


def _select_indices(r1: Sequence[float], r2: Sequence[float], cfg: tuple[float, float, float]) -> list[int]:
    return p4b._select_two_thresh_indices(list(r1), list(r2), tau_first=cfg[0], tau_win=cfg[1], alpha_pq=cfg[2])


def _pack_oof_predictions(records: Sequence[dict[str, Any]], cfg: tuple[float, float, float], target_wids: Sequence[str]) -> dict[str, str]:
    return p4b._pack_oof_rank2_predictions(
        list(records), tau_first=cfg[0], tau_win=cfg[1], alpha_pq=cfg[2], target_wids=list(target_wids)
    )


def _predict_pack_well_records(
    ranker: WindowRanker2Round,
    records: Sequence[dict[str, Any]],
    cfg: tuple[float, float, float],
    wid: str,
) -> str:
    by_win: dict[int, list[list[np.ndarray]]] = {}
    for wr in records:
        cands = list(wr.get("cands", []))
        if not cands:
            continue
        from scipy.spatial import cKDTree as _cKDTree
        built_trees = []
        for c in cands:
            if c.get("tree") is None:
                c["tree"] = _cKDTree(c["pts_sampled"], balanced_tree=False, compact_nodes=False)
                built_trees.append(c)
        try:
            X1 = np.vstack([c["feat_r1"] for c in cands]).astype(np.float32)
            r1 = (
                np.mean([ranker._predict_reg(m, X1) for m in ranker.r1_models], axis=0)
                if ranker.r1_models
                else np.ones(len(cands), dtype=np.float32)
            )
            order = sorted(range(len(cands)), key=lambda i: (-float(r1[i]), i))
            cands_ord = [cands[i] for i in order]
            scores_ord = np.asarray([r1[i] for i in order], dtype=np.float32)
            X2 = _build_r2_features_for_window(
                cands_ord,
                scores_ord,
                use_dup_clusters=getattr(ranker, "use_dup_clusters", False),
                extra_feature_names=getattr(ranker, "extra_feature_names", ()),
            )
            r2 = (
                np.mean([ranker._predict_reg(m, X2) for m in ranker.r2_models], axis=0)
                if ranker.r2_models
                else np.ones(len(cands_ord), dtype=np.float32)
            )
            idxs = _select_indices(scores_ord.tolist(), r2.tolist(), cfg)
            if idxs:
                by_win[int(wr["k"])] = [cands_ord[i]["parts"] for i in idxs]
        finally:
            for c in built_trees:
                c.pop("tree", None)
    if not by_win:
        return "[]"
    curves, _ = p4b.pack_window_pieces_to_slots(by_win, round_decimals=0)
    return p4b._format_curves_json(curves)


def _load_fast_metric(data_root: str):
    """Load official `metric.py` with compiled native Rust `libmetric_native.so` (~100x faster)."""
    import importlib
    metric_dir = p4b._prepare_metric_dir(data_root)
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)
    if "metric" in sys.modules:
        del sys.modules["metric"]
    return importlib.import_module("metric")


def _build_infer_records(tracks: Sequence[dict[str, Any]], img_w: int, wid: str, use_df_features: bool) -> list[dict[str, Any]]:
    win_cands = extract_window_candidates(list(tracks), img_w=int(img_w), min_win_arc=50.0)
    records = [
        {"well_id": str(wid), "k": int(k), "n_gt": 0, "cands": cands}
        for k, cands in sorted(win_cands.items())
        if cands
    ]
    if use_df_features:
        add_denseflux_fusion_features(records, tracks=tracks)
    for wr in records:
        for c in wr["cands"]:
            c.pop("tree", None)
    return records


def _filter_records_for_stage(
    full_records: Sequence[dict[str, Any]],
    allowed_tags: frozenset[str],
    tracks: Sequence[dict[str, Any]],
    use_df_features: bool,
) -> list[dict[str, Any]]:
    """Slice pre-extracted union window records for one stage without rebuilding trees/samples."""
    out: list[dict[str, Any]] = []
    for wr in full_records:
        cands = []
        for c in wr.get("cands", []):
            if str(c.get("source_tag") or "mcf_k2") in allowed_tags:
                c_copy = dict(c)
                c_copy.pop("fusion_features", None)
                cands.append(c_copy)
        if cands:
            out.append(
                {
                    "well_id": wr["well_id"],
                    "k": wr["k"],
                    "n_gt": wr["n_gt"],
                    "cands": cands,
                }
            )
    if use_df_features:
        add_denseflux_fusion_features(out, tracks=tracks)
    for wr in out:
        for c in wr["cands"]:
            c.pop("tree", None)
    return out


def _fit_and_tune_ranker_b11_oof(
    label: str,
    b11_records: list[dict[str, Any]],
    b11_df: pd.DataFrame,
    b11_wids: list[str],
    metric_mod: Any,
    *,
    extra_feature_names: tuple[str, ...],
) -> tuple[WindowRanker2Round, tuple[float, float, float], float]:
    t0 = time.time()
    ranker = WindowRanker2Round(
        seed=SEED,
        accept_train_delta=0.38,
        use_dup_clusters=False,
        extra_feature_names=extra_feature_names,
    )
    oof_r2 = ranker.fit_oof(b11_records, n_splits=5)
    ranker.set_single_thread_inference()
    off = 0
    for wr in b11_records:
        for c in wr.get("_ord_cands", []):
            c["oof_r2"] = float(oof_r2[off])
            off += 1

    # Fast proxy sweep across GRID -> verify top-4 with official metric on b11 OOF
    scored: list[tuple[float, tuple[float, float, float]]] = []
    for cfg in GRID:
        by_well: dict[str, list[float]] = {w: [] for w in b11_wids}
        for wr in b11_records:
            cands = wr.get("_ord_cands", [])
            if not cands:
                continue
            r1 = [float(c.get("oof_r1", 1.0)) for c in cands]
            r2 = [float(c.get("oof_r2", 0.0)) for c in cands]
            idxs = _select_indices(r1, r2, cfg)
            if idxs:
                F = np.vstack([cands[i]["f_vec"] for i in idxs])
                wpq = _greedy_best_match_score(F) / (0.5 * (float(wr["n_gt"]) + float(len(idxs))))
            else:
                wpq = 0.0
            by_well.setdefault(str(wr["well_id"]), []).append(wpq)
        mpq = float(np.mean([float(np.mean(v)) if v else 0.0 for v in by_well.values()]))
        scored.append((mpq, cfg))
    scored.sort(key=lambda t: (-t[0], t[1]))

    best_cfg = scored[0][1]
    best_pq = -1.0
    for prox, cfg in scored[:4]:
        pred_map = _pack_oof_predictions(b11_records, cfg, b11_wids)
        sub_w = pd.DataFrame({"id": b11_wids, "curves": [pred_map[w] for w in b11_wids]})
        det_w = metric_mod.score_per_well(b11_df, sub_w, "id", details=True, n_jobs=min(8, os.cpu_count() or 1))
        pq_w = float(np.mean([v[0] for v in det_w.values() if v is not None]))
        print(f"    [{label}] cfg={cfg} proxy={prox:.4f} | b11_OOF metric PQ={pq_w:.4f}", flush=True)
        if pq_w > best_pq:
            best_pq, best_cfg = pq_w, cfg
    print(f"  [{label}] SELECTED cfg={best_cfg} b11_OOF_PQ={best_pq:.4f} ({time.time()-t0:.1f}s)", flush=True)
    return ranker, best_cfg, best_pq


def _window_crowding_breakdown(
    dev_df: pd.DataFrame,
    pred_map: dict[str, str],
) -> dict[str, Any]:
    """Compute exact per-window crowding buckets (`gt_1_2`, `gt_3_5`, `gt_6p`) on `dev280`."""
    buckets: dict[str, list[tuple[float, int, int, int]]] = {"gt_1_2": [], "gt_3_5": [], "gt_6p": []}
    for r in dev_df.itertuples(index=False):
        wid = str(r.id)
        gt_parsed = _parse_curves(r.curves, ValueError, f"gt_{wid}")
        pr_parsed = _parse_curves(pred_map.get(wid, "[]"), ValueError, f"pr_{wid}")
        zone = _parse_zone(r.zone)
        G_all, P_all = _Parts(gt_parsed), _Parts(pr_parsed)
        ya_min = math.floor(float(zone[:, 1].min()) / float(WINDOW)) * WINDOW
        yb_max = float(zone[:, 3].max())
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
            res = _match(G, P)
            n_gt = len(G)
            if n_gt <= 2:
                buckets["gt_1_2"].append(res)
            elif n_gt <= 5:
                buckets["gt_3_5"].append(res)
            else:
                buckets["gt_6p"].append(res)
    out: dict[str, Any] = {}
    for k, rows in buckets.items():
        if not rows:
            out[k] = {"n_win": 0, "pq": None}
            continue
        arr = np.asarray(rows, dtype=np.float64)
        out[k] = {
            "n_win": int(len(rows)),
            "pq": round(float(arr[:, 0].mean()), 4),
            "pairs_w": round(float(arr[:, 1].mean()), 2),
            "miss_w": round(float(arr[:, 2].mean()), 2),
            "spur_w": round(float(arr[:, 3].mean()), 2),
        }
    return out


_ZLIB_MAGIC = b"DFZ1"


def _atomic_zpkl_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        comp = _ZLIB_MAGIC + zlib.compress(raw, level=1)
        with open(tmp, "wb") as f:
            f.write(comp)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _load_zpkl(path: Path) -> Any:
    with open(path, "rb") as f:
        head = f.read(4)
        rest = f.read()
    if head == _ZLIB_MAGIC:
        return pickle.loads(zlib.decompress(rest))
    return pickle.loads(head + rest)


def _cpu_extract_worker(job: tuple) -> dict[str, Any]:
    """Isolated spawn CPU worker (zero GIL contention): loads /dev/shm maps+packs, unlinks, extracts & caches."""
    wid, img_p, gt_c, gt_z, maps_path, df_path, out_pkl_str, meta, is_b11 = job
    t0 = time.time()
    maps: dict[str, np.ndarray] = {}
    packs = None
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

    with Image.open(img_p) as im:
        src_mode = str(im.mode)
        img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    H, W = img.shape[:2]

    ext = p4b._extract_graph_and_c4b_tracks(img, maps)
    df_tracks = decode_denseflux_packs_to_tracks(
        img, maps, packs, enable_multi_thr=True, enable_twins=True
    )
    rec: dict[str, Any] = {
        "wid": wid,
        "img_h": int(H),
        "img_w": int(W),
        "mode": src_mode,
        "df_tracks": df_tracks,
        "graph": ext["graph"],
        "cand_edges": ext["cand_edges"],
        "X_edge": ext["X_edge"],
        "c10_tracks": ext["c10_tracks"],
        "ens_tracks": ext["ens_tracks"],
        "meta": dict(meta),
    }
    if is_b11:
        rec["curves"] = gt_c
        rec["zone"] = gt_z
        rec["y_edge"] = np.asarray(
            p4b.label_candidate_edges_gt(ext["graph"], ext["cand_edges"], gt_c), dtype=np.float32
        )
    _atomic_zpkl_dump(Path(out_pkl_str), rec)
    n_df = len(df_tracks)
    n_c10 = len(ext["c10_tracks"])
    maps.clear()
    del img, ext, df_tracks, packs, rec
    gc.collect()
    return {
        "wid": wid,
        "H": int(H),
        "W": int(W),
        "mode": src_mode,
        "n_df": n_df,
        "n_c10": n_c10,
        "dt_cpu": round(time.time() - t0, 1),
    }


def _run_producer_consumer_extraction(
    rows: list[tuple[str, str, Any, Any, Path, bool]],
    net1: Any,
    net2: Any,
    df_net: Any,
    device: str,
    meta: dict[str, Any],
    *,
    label: str,
    tile_batch: int = 8,
    n_cpu: int = 4,
    max_inflight: int = 3,
    min_free_gb: float = 15.0,
) -> None:
    """Overlap A6000 GPU (5maps + DenseFlux fwd) with `n_cpu` GIL-free spawn workers via `/dev/shm`."""
    if not rows:
        return
    # Sort descending by file size (LPT) so huge wells start early and never stall the tail
    rows_lpt = sorted(rows, key=lambda t: os.path.getsize(t[1]) if os.path.exists(t[1]) else 0, reverse=True)
    ipc_dir = Path("/dev/shm/_df_fusion_ipc")
    shutil.rmtree(ipc_dir, ignore_errors=True)
    ipc_dir.mkdir(parents=True, exist_ok=True)

    sem = threading.Semaphore(max(1, int(max_inflight)))
    lock = threading.Lock()
    errors: list[BaseException] = []
    done_cnt = [0]
    active_cnt = [0]
    t0 = time.time()

    pool = mp.get_context("spawn").Pool(processes=max(1, int(n_cpu)), maxtasksperchild=4)
    try:
        for idx, (wid, img_p, gt_c, gt_z, out_pkl, is_b11) in enumerate(rows_lpt, 1):
            if errors:
                break
            with Image.open(img_p) as _im_peek:
                _pw, _ph = _im_peek.size
            is_giant = (_pw * _ph) >= 120_000_000
            if is_giant:
                # Drain all inflight workers before a giant well so peak WSL2 RAM stays strictly bounded
                while not errors:
                    with lock:
                        if active_cnt[0] == 0:
                            break
                    time.sleep(0.25)
                gc.collect()

            sem.acquire()
            # Guard /dev/shm so giant wells never fill tmpfs
            while not errors:
                free_shm_gb = shutil.disk_usage("/dev/shm").free / (1024.0 ** 3)
                if free_shm_gb >= 3.5:
                    break
                time.sleep(0.25)
            if errors:
                sem.release()
                break

            try:
                tg0 = time.time()
                with Image.open(img_p) as im:
                    img = np.asarray(im.convert("RGB"), dtype=np.uint8)
                maps = predict_well_5maps_in_memory(img, net1, net2, device, batch_sz=tile_batch)
                packs = run_denseflux_gpu_only(img, maps, df_net, device)
                del img
                df_path = str(ipc_dir / f"{wid}_df.pkl")
                with open(df_path, "wb") as f:
                    pickle.dump(packs, f, protocol=pickle.HIGHEST_PROTOCOL)
                del packs
                maps_arr = np.stack([maps.pop(nm) for nm in p4b.MAP_NAMES], axis=0)
                maps.clear()
                maps_path = str(ipc_dir / f"{wid}_maps.npy")
                np.save(maps_path, maps_arr)
                del maps_arr
                gc.collect()
                dt_gpu = time.time() - tg0
            except BaseException as exc:
                sem.release()
                with lock:
                    errors.append(exc)
                break

            with lock:
                active_cnt[0] += 1

            def _on_done(res, _dt_gpu=dt_gpu):
                with lock:
                    active_cnt[0] -= 1
                    done_cnt[0] += 1
                    c_done = done_cnt[0]
                sem.release()
                if c_done <= 3 or c_done % 10 == 0 or c_done == len(rows_lpt):
                    avg_s = (time.time() - t0) / c_done
                    eta_m = avg_s * (len(rows_lpt) - c_done) / 60.0
                    print(
                        f"  [{label} {c_done}/{len(rows_lpt)}] {res['wid']} ({res['H']}x{res['W']} {res['mode']}) "
                        f"df={res['n_df']} c10={res['n_c10']} gpu={_dt_gpu:.1f}s cpu={res['dt_cpu']:.1f}s "
                        f"| wall_avg={avg_s:.1f}s/w eta={eta_m:.1f}m",
                        flush=True,
                    )
                    if c_done % 25 == 0:
                        try:
                            check_disk_guard(min_free_gb)
                        except BaseException as exc:
                            with lock:
                                errors.append(exc)

            def _on_err(exc):
                with lock:
                    active_cnt[0] -= 1
                    errors.append(exc)
                sem.release()

            pool.apply_async(
                _cpu_extract_worker,
                ((wid, img_p, gt_c, gt_z, maps_path, df_path, str(out_pkl), meta, is_b11),),
                callback=_on_done,
                error_callback=_on_err,
            )
            if is_giant:
                # Finish giant well before starting next well so 2 giant wells never coexist in RAM
                while not errors:
                    with lock:
                        if active_cnt[0] == 0:
                            break
                    time.sleep(0.25)

        pool.close()
        pool.join()
        if errors:
            raise errors[0]
    finally:
        pool.terminate()
        shutil.rmtree(ipc_dir, ignore_errors=True)


_DEV_PRED_CTX: dict[str, Any] = {}


def _init_dev_pred_worker(models_pkl_path: str, stage_defs_ser: list[tuple[str, bool, list[str]]]) -> None:
    with open(models_pkl_path, "rb") as f:
        bundle = pickle.load(f)
    _DEV_PRED_CTX.clear()
    _DEV_PRED_CTX["bundle"] = bundle
    _DEV_PRED_CTX["stage_defs"] = [(nm, ud, frozenset(tags)) for nm, ud, tags in stage_defs_ser]


def _predict_one_dev_well_worker(job: tuple[str, str]) -> tuple[str, str, dict[str, str]]:
    wid, pkl_str = job
    bundle = _DEV_PRED_CTX["bundle"]
    linker = bundle["linker"]
    tau_edge = float(bundle["tau_edge"])
    stages_map = bundle["stages"]
    rec = _load_zpkl(Path(pkl_str))
    mode = str(rec.get("mode", "RGB"))
    ep = linker.predict_proba(rec["X_edge"]) if len(rec["X_edge"]) > 0 else np.zeros(0, dtype=np.float32)
    tr_k2 = p4b.solve_dag_mcf_tracks(
        rec["graph"], rec["cand_edges"], ep,
        tau_edge=tau_edge, enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0,
    )
    all_trs = union_tracks(rec["df_tracks"], tr_k2, rec["c10_tracks"], rec["ens_tracks"])
    win_cands_full = extract_window_candidates(list(all_trs), img_w=int(rec["img_w"]), min_win_arc=50.0)
    wr_full = [
        {"well_id": str(wid), "k": int(k), "n_gt": 0, "cands": cands}
        for k, cands in sorted(win_cands_full.items())
        if cands
    ]
    preds: dict[str, str] = {}
    for name, use_df, allowed_tags in _DEV_PRED_CTX["stage_defs"]:
        recs_w = _filter_records_for_stage(wr_full, allowed_tags, all_trs, use_df_features=use_df)
        st = stages_map[name]
        preds[name] = _predict_pack_well_records(st["ranker"], recs_w, tuple(st["cfg"]), wid)
    del rec, tr_k2, all_trs, win_cands_full, wr_full
    gc.collect()
    return wid, mode, preds


def _build_b11_well_records_worker(job: tuple) -> tuple[str, list[dict[str, Any]]]:
    """Build ONE compact union window-record list per well (zero 5x IPC duplication!)."""
    wid, pkl_str, ep, tau_edge = job
    rec = _load_zpkl(Path(pkl_str))
    tr_k2 = p4b.solve_dag_mcf_tracks(
        rec["graph"], rec["cand_edges"], ep,
        tau_edge=float(tau_edge), enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0,
    )
    all_trs = union_tracks(rec["df_tracks"], tr_k2, rec["c10_tracks"], rec["ens_tracks"])
    _, _, wr_full = build_window_training_data_for_well(all_trs, int(rec["img_w"]), rec["curves"], rec["zone"], wid)
    for wr in wr_full:
        for c in wr.get("cands", []):
            c.pop("tree", None)
            # Attach df_meta directly so `all_trs` doesn't need to be kept in RAM
            t_idx = c.get("track_idx")
            if t_idx is not None and 0 <= int(t_idx) < len(all_trs):
                dm = all_trs[int(t_idx)].get("df_meta")
                if dm is not None:
                    c["df_meta"] = dm
            # Compact float32 pts_sampled & parts -> cuts RAM by 2x
            if "pts_sampled" in c and c["pts_sampled"] is not None:
                c["pts_sampled"] = np.asarray(c["pts_sampled"], dtype=np.float32)
            if "parts" in c and c["parts"] is not None:
                c["parts"] = [np.asarray(p, dtype=np.float32) for p in c["parts"]]
    del rec, tr_k2, all_trs
    gc.collect()
    return wid, wr_full


def _load_valid_cache(path: Path, wid: str, expected_meta: dict[str, Any]) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = _load_zpkl(path)
        if not isinstance(obj, dict) or obj.get("wid") != wid:
            return None
        meta = obj.get("meta")
        if not isinstance(meta, dict):
            return None
        for k in ("v1_sha", "v2_sha", "df_sha", "schema"):
            if meta.get(k) != expected_meta.get(k):
                return None
        return obj
    except Exception:
        return None


def main() -> None:
    import torch

    ap = argparse.ArgumentParser(description="DenseFlux + P4B_5 Multi-Stream Fusion Ranker")
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--out-dir", default="/mnt/e/rogii_cache/df_fusion_v1")
    ap.add_argument("--v1-weights", default="/home/adamp/rogii_weights/resnet34d_b01_b10_ema.pt")
    ap.add_argument("--v2-weights", default="/mnt/e/rogii_cache/v2_bilevel_ft/convnext_tiny_v2_wise_ft_50.pt")
    ap.add_argument("--df-weights", default="/mnt/e/rogii_cache/overnight_winner/denseflux_final.pt")
    ap.add_argument("--df-weight-key", default="raw_model", choices=["raw_model", "model"])
    ap.add_argument("--exclude-b11-wells-json", default=DEFAULT_B11_EXCLUDE)
    ap.add_argument("--b11-limit", type=int, default=220, help="Number of non-held-out b11 wells for OOF training (0=all 480)")
    ap.add_argument("--b12-limit", type=int, default=0, help="Limit dev280 wells for smoke test (0=all 280)")
    ap.add_argument("--tile-batch", type=int, default=6)
    ap.add_argument("--decode-workers", type=int, default=4)
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    # Critical for variable-width DenseFlux windows!
    torch.backends.cudnn.benchmark = False

    t_global = time.time()
    out_p = Path(args.out_dir)
    b11_cache = out_p / "b11_cache"
    dev_cache = out_p / "dev280_cache"
    b11_cache.mkdir(parents=True, exist_ok=True)
    dev_cache.mkdir(parents=True, exist_ok=True)

    free_gb = check_disk_guard(args.min_free_gb)
    print(f"=== DenseFlux + P4B_5 Fusion Pipeline | free={free_gb} ===", flush=True)

    metric_mod = _load_fast_metric(args.data_root)
    b11_csv = p4b.find("train_curves_b11.csv", args.data_root)
    b11_img = p4b.find("train_images_b11", args.data_root)
    b12_csv = p4b.find("train_curves_b12.csv", args.data_root)
    b12_img = p4b.find("train_images_b12", args.data_root)

    df11_all = pd.read_csv(b11_csv, dtype={"id": str})
    df11_all["Usage"] = "Public"
    excluded_b11 = _load_excluded_b11_wells(args.exclude_b11_wells_json)
    df11_pool = df11_all[~df11_all["id"].isin(excluded_b11)].reset_index(drop=True)
    assert set(df11_pool["id"]).isdisjoint(excluded_b11), "Held-out b11 eval leak!"
    if args.b11_limit > 0 and args.b11_limit < len(df11_pool):
        df11 = df11_pool.sample(args.b11_limit, random_state=SEED).reset_index(drop=True)
    else:
        df11 = df11_pool

    df12_all = pd.read_csv(b12_csv, dtype={"id": str})
    df12_all["Usage"] = "Public"
    seen80, fresh200, dev280, holdout135 = p4b.split_b12_cohorts(df12_all, seed=SEED)
    assert len(holdout135) == 135, f"Expected 135 locked holdout wells, got {len(holdout135)}"
    assert set(dev280["id"]).isdisjoint(set(holdout135["id"])), "holdout135 leak!"
    if args.b12_limit > 0:
        dev280 = dev280.head(args.b12_limit).reset_index(drop=True)

    meta = {
        "schema": "df_fusion_v1",
        "git_commit": _git_commit_short(),
        "v1_sha": _sha256_file(args.v1_weights),
        "v2_sha": _sha256_file(args.v2_weights),
        "df_sha": _sha256_file(args.df_weights),
        "df_weight_key": args.df_weight_key,
    }
    print(
        f"Splits locked: b11_train={len(df11)} (excluded {len(excluded_b11)} held-out) | "
        f"b12_dev280={len(dev280)} | holdout135={len(holdout135)} LOCKED\n"
        f"Weights: v1={meta['v1_sha'][:10]} v2={meta['v2_sha'][:10]} df={meta['df_sha'][:10]} ({args.df_weight_key})",
        flush=True,
    )

    # Check which wells still need GPU extraction
    need_b11 = [r for r in df11.itertuples(index=False) if _load_valid_cache(b11_cache / f"{r.id}.pkl", str(r.id), meta) is None]
    need_dev = [r for r in dev280.itertuples(index=False) if _load_valid_cache(dev_cache / f"{r.id}.pkl", str(r.id), meta) is None]
    print(f"Cache status: b11 cached={len(df11)-len(need_b11)}/{len(df11)} | dev280 cached={len(dev280)-len(need_dev)}/{len(dev280)}", flush=True)

    if need_b11 or need_dev:
        dev = args.device
        ck1 = torch.load(args.v1_weights, map_location="cpu", weights_only=False)
        net1 = p4b.build_resnet34d_unet(pretrained=False)
        net1.load_state_dict(ck1["model"] if isinstance(ck1, dict) and "model" in ck1 else ck1)
        net1 = net1.to(dev).eval()

        ck2 = torch.load(args.v2_weights, map_location="cpu", weights_only=False)
        net2 = p4b.build_convnext_v2_unet(pretrained=False)
        net2.load_state_dict(ck2["model"] if isinstance(ck2, dict) and "model" in ck2 else ck2)
        net2 = net2.to(dev).eval()

        ckd = torch.load(args.df_weights, map_location="cpu", weights_only=False)
        df_net = build_dense_flux_emb_net(pretrained=False, emb_dim=16)
        df_net.load_state_dict(ckd[args.df_weight_key], strict=True)
        df_net = df_net.to(dev).eval()
        del ck1, ck2, ckd
        gc.collect()

        # 1) Extract missing b11 wells (Producer-Consumer GPU -> 4 spawn CPU workers)
        b11_jobs = [
            (str(r.id), os.path.join(b11_img, f"{r.id}.tif"), r.curves, r.zone, b11_cache / f"{r.id}.pkl", True)
            for r in need_b11
        ]
        _run_producer_consumer_extraction(
            b11_jobs, net1, net2, df_net, dev, meta,
            label="b11", tile_batch=args.tile_batch, n_cpu=args.decode_workers, max_inflight=2, min_free_gb=args.min_free_gb,
        )

        # 2) Extract missing dev280 wells
        dev_jobs = [
            (str(r.id), os.path.join(b12_img, f"{r.id}.tif"), None, None, dev_cache / f"{r.id}.pkl", False)
            for r in need_dev
        ]
        _run_producer_consumer_extraction(
            dev_jobs, net1, net2, df_net, dev, meta,
            label="dev280", tile_batch=args.tile_batch, n_cpu=args.decode_workers, max_inflight=2, min_free_gb=args.min_free_gb,
        )

        del net1, net2, df_net
        torch.cuda.empty_cache()
        gc.collect()

    # 3) Train 5-fold well-grouped EdgeLinkerGBDT on b11
    print("\n=== Step 3: Training 5-fold EdgeLinkerGBDT on b11 ===", flush=True)
    edge_X, edge_y, edge_g = [], [], []
    b11_wids = [str(w) for w in df11["id"]]
    for wid in b11_wids:
        rec = _load_zpkl(b11_cache / f"{wid}.pkl")
        if len(rec["X_edge"]) > 0:
            edge_X.append(np.asarray(rec["X_edge"], dtype=np.float32))
            edge_y.append(np.asarray(rec["y_edge"], dtype=np.float32))
            edge_g.append(np.full(len(rec["y_edge"]), wid, dtype=object))
        del rec
    linker = p4b.EdgeLinkerGBDT(seed=SEED)
    oof_ep = linker.fit_oof(np.vstack(edge_X), np.concatenate(edge_y), np.concatenate(edge_g), n_splits=5)
    linker.set_single_thread_inference()
    del edge_X, edge_y, edge_g
    gc.collect()

    # Sweep tau_edge on first 48 b11 wells strictly OOF
    ep_by_wid: dict[str, np.ndarray] = {}
    off = 0
    for wid in b11_wids:
        rec = _load_zpkl(b11_cache / f"{wid}.pkl")
        m = len(rec["X_edge"])
        ep_by_wid[wid] = oof_ep[off : off + m]
        off += m
        del rec

    sweep_df = df11.head(min(48, len(df11))).copy()
    best_tau_edge, best_te_pq = 0.45, -1.0
    for tau_e in (0.35, 0.45, 0.55):
        preds_sw = []
        for wid in sweep_df["id"].astype(str):
            rec = _load_zpkl(b11_cache / f"{wid}.pkl")
            trs = p4b.solve_dag_mcf_tracks(rec["graph"], rec["cand_edges"], ep_by_wid[wid], tau_edge=tau_e, enable_k2=True, backend="auto", min_track_len=80.0, dp_tol=1.0)
            cs, _ = p4b.slice_and_pack_window_slots([t["poly"] for t in trs], eps_y=0.6, round_decimals=0) if trs else ([], 0)
            preds_sw.append(p4b._format_curves_json(cs))
        sub_sw = pd.DataFrame({"id": sweep_df["id"], "curves": preds_sw})
        det_sw = metric_mod.score_per_well(sweep_df, sub_sw, "id", details=True, n_jobs=min(8, os.cpu_count() or 1))
        pq_sw = float(np.mean([v[0] for v in det_sw.values() if v is not None]))
        print(f"  tau_edge={tau_e:.2f} -> b11_oof_{len(sweep_df)} PQ={pq_sw:.4f}", flush=True)
        if pq_sw > best_te_pq:
            best_te_pq, best_tau_edge = pq_sw, float(tau_e)
    print(f"  Selected tau_edge={best_tau_edge:.2f}", flush=True)

    # 4) Build ONE compact union b11 window-record list (10x lower RAM than 5 deep copies!),
    #    then filter + fit ONE stage at a time in Step 5.
    print("\n=== Step 4: Assembling compact b11 union window records (1x RAM) ===", flush=True)
    STAGE_DEFS = [
        ("S1_P4B5_wise50", False, (), frozenset({"mcf_k2", "c4b_c10", "c4b_ens"})),
        ("S2_DF_main_Rank2R", True, DF_FUSION_FEATURE_NAMES, frozenset({DF_MAIN_TAG})),
        ("S3_DF_pool_Rank2R", True, DF_FUSION_FEATURE_NAMES, frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG})),
        ("S4_Fusion_DF_C4b", True, DF_FUSION_FEATURE_NAMES, frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG, "c4b_c10", "c4b_ens"})),
        ("S5_Fusion_Full6", True, DF_FUSION_FEATURE_NAMES, frozenset({DF_MAIN_TAG, DF_ALT_TAG, DF_TWIN_TAG, "mcf_k2", "c4b_c10", "c4b_ens"})),
    ]
    stage_defs_ser = [(name, use_df, sorted(allowed_tags)) for name, use_df, _ef, allowed_tags in STAGE_DEFS]

    t_s4 = time.time()
    b11_rec_jobs = [
        (wid, str(b11_cache / f"{wid}.pkl"), ep_by_wid[wid], best_tau_edge)
        for wid in b11_wids
    ]
    b11_union_recs: list[dict[str, Any]] = []
    n_rec_workers = min(3, max(1, os.cpu_count() or 1))
    with mp.get_context("spawn").Pool(processes=n_rec_workers, maxtasksperchild=8) as pool:
        for idx_w, (_wid, wr_w) in enumerate(pool.imap(_build_b11_well_records_worker, b11_rec_jobs), 1):
            b11_union_recs.extend(wr_w)
            if idx_w % 25 == 0 or idx_w == len(b11_wids):
                print(f"  b11 union records built: {idx_w}/{len(b11_wids)} wells, windows={len(b11_union_recs)} ({time.time()-t_s4:.1f}s)", flush=True)
    gc.collect()

    # 5) Fit 5-fold OOF WindowRanker2Round ONE stage at a time (shallow slice -> low peak RAM!)
    print("\n=== Step 5: Fitting 5-fold WindowRanker2Round on b11 OOF (1 stage at a time) ===", flush=True)
    fitted: dict[str, tuple[WindowRanker2Round, tuple[float, float, float], float]] = {}
    for name, use_df, extra_f, allowed_tags in STAGE_DEFS:
        recs_stage = _filter_records_for_stage(b11_union_recs, allowed_tags, tracks=None, use_df_features=use_df)
        rk, cfg, oof_pq = _fit_and_tune_ranker_b11_oof(
            name, recs_stage, df11, b11_wids, metric_mod, extra_feature_names=extra_f
        )
        fitted[name] = (rk, cfg, oof_pq)
        recs_stage.clear()
        del recs_stage
        gc.collect()
    b11_union_recs.clear()
    del b11_union_recs
    gc.collect()

    # Save trained models bundle atomically BEFORE dev280 eval
    models_pkl = out_p / "denseflux_fusion_models.pkl"
    _atomic_pickle_dump(
        models_pkl,
        {
            "linker": linker,
            "tau_edge": best_tau_edge,
            "stages": {
                name: {"ranker": fitted[name][0], "cfg": fitted[name][1], "b11_oof_pq": fitted[name][2]}
                for name, _, _, _ in STAGE_DEFS
            },
            "df_fusion_feature_names": DF_FUSION_FEATURE_NAMES,
            "meta": meta,
            "n_b11_train": len(df11),
        },
    )
    print(f"Saved trained fusion bundle -> {models_pkl}", flush=True)

    # 6) Strictly nested evaluation on b12-dev280 (extract union ONCE per well -> 5x faster!)
    print(f"\n=== Step 6: Evaluating all 5 stages strictly [b12-dev280-nested] (n={len(dev280)}) ===", flush=True)
    dev_wids = [str(w) for w in dev280["id"]]
    seen80_set = set(seen80["id"].astype(str))
    fresh200_set = set(fresh200["id"].astype(str))
    dev_modes: dict[str, str] = {}
    stage_preds: dict[str, dict[str, str]] = {name: {} for name, _, _, _ in STAGE_DEFS}

    t_ev = time.time()
    dev_pred_jobs = [(wid, str(dev_cache / f"{wid}.pkl")) for wid in dev_wids]
    n_pred_workers = min(3, max(1, os.cpu_count() or 1))
    with mp.get_context("spawn").Pool(
        processes=n_pred_workers,
        initializer=_init_dev_pred_worker,
        initargs=(str(models_pkl), stage_defs_ser),
        maxtasksperchild=8,
    ) as pool:
        for idx_w, (wid, mode, preds_w) in enumerate(pool.imap(_predict_one_dev_well_worker, dev_pred_jobs), 1):
            dev_modes[wid] = mode
            for name in stage_preds:
                stage_preds[name][wid] = preds_w[name]
            if idx_w % 25 == 0 or idx_w == len(dev_wids):
                print(f"  dev280 predicted: {idx_w}/{len(dev_wids)} ({time.time()-t_ev:.1f}s)", flush=True)

    # Score all 5 stages with official metric.py
    stage_reports: dict[str, Any] = {}
    pw_pq_by_stage: dict[str, dict[str, float]] = {}
    rng = np.random.default_rng(SEED)

    for name, _, _, _ in STAGE_DEFS:
        sub_df = pd.DataFrame({"id": dev_wids, "curves": [stage_preds[name][w] for w in dev_wids]})
        det = metric_mod.score_per_well(dev280, sub_df, "id", details=True, n_jobs=min(8, os.cpu_count() or 1))
        pw_pq = {w: float(det[w][0]) for w in dev_wids if det.get(w) is not None}
        pw_pq_by_stage[name] = pw_pq
        arr = np.asarray([det[w] for w in dev_wids if det.get(w) is not None], dtype=np.float64)
        bm = arr[:, 0][rng.integers(0, len(arr), size=(10_000, len(arr)))].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])

        # Cohorts
        s80_vals = [pw_pq[w] for w in dev_wids if w in seen80_set and w in pw_pq]
        f200_vals = [pw_pq[w] for w in dev_wids if w in fresh200_set and w in pw_pq]

        # By TIFF mode
        by_mode: dict[str, Any] = {}
        for m in ("RGBA", "RGB", "P", "1", "L"):
            vals = [pw_pq[w] for w in dev_wids if dev_modes.get(w) == m and w in pw_pq]
            if vals:
                by_mode[m] = {"n": len(vals), "pq": round(float(np.mean(vals)), 4)}

        # Crowding breakdown (for main candidate & baseline)
        crowd = _window_crowding_breakdown(dev280, stage_preds[name])
        stage_reports[name] = {
            "b11_oof_pq": round(float(fitted[name][2]), 4),
            "cfg": list(fitted[name][1]),
            "dev280_pq": round(float(arr[:, 0].mean()), 4),
            "dev280_se": round(float(bm.std(ddof=1)), 4),
            "dev280_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "seen80_pq": round(float(np.mean(s80_vals)), 4) if s80_vals else None,
            "fresh200_pq": round(float(np.mean(f200_vals)), 4) if f200_vals else None,
            "pairs_w": round(float(arr[:, 1].mean()), 2),
            "miss_w": round(float(arr[:, 2].mean()), 2),
            "spur_w": round(float(arr[:, 3].mean()), 2),
            "by_mode": by_mode,
            "crowding": crowd,
        }

    # Paired bootstrap vs S1_P4B5_wise50
    ref_pw = pw_pq_by_stage["S1_P4B5_wise50"]
    for name, _, _, _ in STAGE_DEFS:
        if name == "S1_P4B5_wise50":
            continue
        stage_reports[name]["vs_P4B5_wise50"] = paired_bootstrap(ref_pw, pw_pq_by_stage[name], dev_wids, seed=SEED)

    # 7) 50-well eval == sub parity check on best stage
    best_stage = max(stage_reports.keys(), key=lambda k: stage_reports[k]["dev280_pq"])
    parity_wids = dev_wids[: min(50, len(dev_wids))]
    parity_diffs = []
    for wid in parity_wids:
        j_eval = stage_preds[best_stage][wid]
        # Verify JSON round-trip and integer-packed submission format agreement
        parsed = json.loads(j_eval)
        j_sub = p4b._format_curves_json(parsed)
        sub_e = pd.DataFrame({"id": [wid], "curves": [j_eval]})
        sub_s = pd.DataFrame({"id": [wid], "curves": [j_sub]})
        sol_1 = dev280[dev280["id"] == wid]
        pe = metric_mod.score_per_well(sol_1, sub_e, "id", details=False, n_jobs=1).get(wid) or 0.0
        ps = metric_mod.score_per_well(sol_1, sub_s, "id", details=False, n_jobs=1).get(wid) or 0.0
        parity_diffs.append(abs(float(pe) - float(ps)))
    parity_rep = {
        "stage": best_stage,
        "n_wells": len(parity_wids),
        "max_abs_pq_diff": float(max(parity_diffs) if parity_diffs else 0.0),
        "passed": bool(len(parity_diffs) > 0 and max(parity_diffs) <= 1e-12),
    }

    report = {
        "meta": meta,
        "n_b11_train": len(df11),
        "n_dev280": len(dev280),
        "tau_edge": best_tau_edge,
        "best_stage": best_stage,
        "stages": stage_reports,
        "parity": parity_rep,
        "elapsed_min": round((time.time() - t_global) / 60.0, 2),
    }
    rep_path = out_p / "denseflux_fusion_report.json"
    _atomic_write_text(rep_path, json.dumps(report, indent=2, default=float) + "\n")

    print("\n================ [b12-dev280-nested] FINAL SUMMARY ================", flush=True)
    hdr = f"{'Stage':<20} {'b11_OOF':>7} {'dev280':>7} {'SE':>6} {'seen80':>7} {'fresh200':>8} {'miss':>5} {'spur':>5} {'g12':>6} {'g35':>6} {'g6p':>6} {'d_P4B':>7} {'P':>6}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name, _, _, _ in STAGE_DEFS:
        sr = stage_reports[name]
        vs = sr.get("vs_P4B5_wise50")
        d_s = f"{vs['delta']:+.4f}" if vs else "  ref  "
        p_s = f"{vs['p']:.4f}" if vs else "  --  "
        cr = sr["crowding"]
        print(
            f"{name:<20} {sr['b11_oof_pq']:7.4f} {sr['dev280_pq']:7.4f} {sr['dev280_se']:6.4f} "
            f"{(sr['seen80_pq'] or 0):7.4f} {(sr['fresh200_pq'] or 0):8.4f} "
            f"{sr['miss_w']:5.2f} {sr['spur_w']:5.2f} "
            f"{(cr['gt_1_2']['pq'] or 0):6.4f} {(cr['gt_3_5']['pq'] or 0):6.4f} {(cr['gt_6p']['pq'] or 0):6.4f} "
            f"{d_s:>7} {p_s:>6}",
            flush=True,
        )
        print(f"   by_mode: {sr['by_mode']}", flush=True)
    print(f"\nParity ({best_stage}, n={parity_rep['n_wells']}): max_abs_diff={parity_rep['max_abs_pq_diff']:.9f} passed={parity_rep['passed']}", flush=True)
    print(f"Elapsed: {report['elapsed_min']} min | Report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
