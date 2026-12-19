"""End-to-end production inference & submission pipeline for frozen `dPQ_blend_1p_BP` (C1 U Seed2Curve).

Modes:
  parity     : 12 stratified dev280 wells (RGB/RGBA/P/1-bit + W>1280) vs stored pool_v2/dagger_v2.
               Verifies max_abs_pq_diff < 1e-6 and 100% valid JSON (aborts on failure!).
  holdout135 : One-time unlock & evaluation of b12-holdout135 (135 wells, NO tuning).
               Saves /mnt/e/rogii_cache/s2c_full_cache/holdout135_freeze_report.json.
  test       : 1,000-well test inference (LPT widest-first, per-well atomic resume, zero 2D maps on disk).
               Saves compact 1D pool + JSON pred per well -> /mnt/e/rogii_cache/test_pool_v2/.
               Auto-builds & validates /mnt/e/rogii_submissions/submission_s2c_dpq_v2.csv.zip.
  chain      : parity -> (abort if fail) -> holdout135 -> test + submission zip.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pickle
import resource
import sys
import time
import warnings
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

import cv2

cv2.setNumThreads(1)
import numpy as np
import pandas as pd
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.build_c1_pool import TAGS_S4, pack_window  # noqa: E402
from scripts.build_hybrid_pool import (  # noqa: E402
    H2,
    INACT,
    SEED,
    STRIDE,
    clip_parts,
    f_matrix,
    rasterize_parts,
    s2c_parts,
)
from scripts.kaggle_sub_denseflux_fusion import _extract_c4b_tracks_only  # noqa: E402
from scripts.run_bakeoff import _parse_zone as _bb_parse_zone  # noqa: E402
from scripts.run_s2c_gate0_and_cache import infer_strip_batched  # noqa: E402
from scripts.run_s2c_pass1_recache import NSEED_CANDS  # noqa: E402
from scripts.train_c1_fusion import _slice_stage_records  # noqa: E402
from scripts.train_dagger_v2 import (  # noqa: E402
    BlendPredictor,
    TrajV2,
    aggregate,
    finish_geom,
    geom_stats,
    prep_pool_v2,
    target_cfg,
    win_record,
)
from scripts.train_seed2curve_full import Seed2CurveFullNet  # noqa: E402
from src.curve_pq import WINDOW, _Parts, _parse_curves, _parse_zone, _prepare  # noqa: E402
from src.dense_flux_emb import build_dense_flux_emb_net  # noqa: E402
from src.denseflux_fusion import (  # noqa: E402
    decode_denseflux_packs_to_tracks,
    predict_well_5maps_in_memory,
    run_denseflux_gpu_only,
)
from src.phase4_linker_ranker import extract_window_candidates  # noqa: E402
from src.phase5_streams import union_tracks  # noqa: E402
from src.s2c_hybrid_pipeline import (  # noqa: E402
    greedy_medoid_cluster,
    select_pass1_isolated_seeds,
    select_pass2_residual_seeds,
)
from src.window_query_segmenter import plan_scoring_windows  # noqa: E402

DATA_ROOT = Path("/home/adamp/rogii_data")
TEST_IMG_ROOT = Path("/mnt/e/rogii_test_images")
TEST_POOL_DIR = Path("/mnt/e/rogii_cache/test_pool_v2")
TEST_PRED_DIR = TEST_POOL_DIR / "preds"
SUB_OUT_DIR = Path("/mnt/e/rogii_submissions")
SUB_ZIP_PATH = SUB_OUT_DIR / "submission_s2c_dpq_v2.csv.zip"
HOLDOUT_REPORT = Path("/mnt/e/rogii_cache/s2c_full_cache/holdout135_freeze_report.json")
DAGGER_V2_DIR = Path("/mnt/e/rogii_cache/s2c_full_cache/dagger_v2")
POOL_V2_DEV280 = Path("/mnt/e/rogii_cache/s2c_full_cache/dagger_v1/pool_v2/dev280")

W_V1 = Path("/mnt/e/rogii_cache/kaggle_staging_v1/resnet34d_b01_b10_ema.pt")
W_V2 = Path("/mnt/e/rogii_cache/kaggle_staging_v1/convnext_tiny_v2_wise_ft_50.pt")
W_DF1 = Path("/mnt/e/rogii_cache/kaggle_staging_v1/denseflux_final.pt")
W_DF2 = Path("/mnt/e/rogii_cache/denseflux_v2/denseflux_v2_final.pt")
W_S2C = Path("/mnt/e/rogii_cache/seed2curve_full/best_ema.pt")
W_C1_MODELS = Path("/mnt/e/rogii_cache/df_fusion_v2/c1_fusion_models.pkl")
W_DAGGER_V2 = DAGGER_V2_DIR / "models.pkl"


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0


def free_gb(path: str = "/mnt/e") -> float:
    st = os.statvfs(path)
    return (st.f_bavail * st.f_frsize) / (1024.0 ** 3)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_pickle(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_bytes(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(tmp, path)


def atomic_text(path: Path, txt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(txt, encoding="utf-8")
    os.replace(tmp, path)


def load_rgb_safe(img_p: Path) -> tuple[np.ndarray, int, int, str]:
    """Safely load any TIFF mode (RGB, RGBA, P, 1, L, I;16, CMYK, etc.) as uint8 RGB."""
    with Image.open(img_p) as im:
        w, h = im.size
        mode = str(im.mode)
        if mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            arr = np.asarray(im, dtype=np.float32)
            lo, hi = float(np.min(arr)), float(np.max(arr))
            if hi > lo:
                arr = (arr - lo) * (255.0 / (hi - lo))
            else:
                arr = np.zeros_like(arr)
            u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
            rgb = np.stack([u8, u8, u8], axis=-1) if u8.ndim == 2 else u8[:, :, :3]
        else:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return rgb, int(w), int(h), mode


def load_all_models(device: str = "cuda:0") -> dict[str, Any]:
    torch.backends.cudnn.benchmark = True
    torch.cuda.set_per_process_memory_fraction(0.85, 0)
    t0 = time.time()

    ck1 = torch.load(W_V1, map_location="cpu", weights_only=False)
    v1_net = p4b.build_resnet34d_unet(pretrained=False)
    v1_net.load_state_dict(ck1["model"] if isinstance(ck1, dict) and "model" in ck1 else ck1)
    v1_net = v1_net.to(device).eval()
    del ck1

    ck2 = torch.load(W_V2, map_location="cpu", weights_only=False)
    v2_net = p4b.build_convnext_v2_unet(pretrained=False)
    v2_net.load_state_dict(ck2["model"] if isinstance(ck2, dict) and "model" in ck2 else ck2)
    v2_net = v2_net.to(device).eval()
    del ck2

    ckd1 = torch.load(W_DF1, map_location="cpu", weights_only=False)
    df1_net = build_dense_flux_emb_net(pretrained=False)
    df1_net.load_state_dict(ckd1.get("raw_model") or ckd1.get("model") or ckd1, strict=True)
    df1_net = df1_net.to(device).eval()
    del ckd1

    ckd2 = torch.load(W_DF2, map_location="cpu", weights_only=False)
    df2_net = build_dense_flux_emb_net(pretrained=False, emb_dim=16)
    df2_net.load_state_dict(ckd2.get("raw_model") or ckd2.get("model") or ckd2, strict=True)
    df2_net = df2_net.to(device).eval()
    del ckd2

    cks = torch.load(W_S2C, map_location="cpu", weights_only=False)
    s2c_net = Seed2CurveFullNet(backbone="convnext_small.fb_in1k", pretrained=False)
    s2c_net.load_state_dict(cks.get("ema", cks), strict=False)
    s2c_net = s2c_net.to(device).eval()
    del cks
    gc.collect()

    with open(W_C1_MODELS, "rb") as f:
        c1_bundle = pickle.load(f)
    c1_ranker = c1_bundle["stages"]["C1_A1_S4_UpgradedRanker"]["ranker"]
    if hasattr(c1_ranker, "set_single_thread_inference"):
        c1_ranker.set_single_thread_inference()
    del c1_bundle

    with open(W_DAGGER_V2, "rb") as f:
        dv2 = pickle.load(f)
    dpq_b = dv2["branches"]["dPQ"]
    dpq_pred = BlendPredictor(dpq_b["final_lgb"], dpq_b["final_hgb"], w_lgb=float(dpq_b["w_lgb"]))
    dpq_cfg = dpq_b["cfgs"]["1p_BP"]
    da_pred = None
    da_cfg = None
    if "dA" in dv2["branches"]:
        da_b = dv2["branches"]["dA"]
        da_pred = BlendPredictor(da_b["final_lgb"], da_b["final_hgb"], w_lgb=float(da_b["w_lgb"]))
        da_cfg = da_b["cfgs"]["2p_BP"]

    print(
        f"[models] loaded on {device} in {time.time()-t0:.1f}s | dPQ_1p_BP={dpq_cfg} | peak RSS {peak_gb():.2f} GB",
        flush=True,
    )
    return {
        "device": device,
        "v1_net": v1_net,
        "v2_net": v2_net,
        "df1_net": df1_net,
        "df2_net": df2_net,
        "s2c_net": s2c_net,
        "c1_ranker": c1_ranker,
        "dpq_pred": dpq_pred,
        "dpq_cfg": dpq_cfg,
        "da_pred": da_pred,
        "da_cfg": da_cfg,
    }


def _select_from_traj(tr: TrajV2, cf: dict[str, Any]) -> list[int]:
    if cf["mode"] == "1p":
        fn = lambda n, t=cf["tau"]: t  # noqa: E731
    else:
        fn = lambda n, a=cf["tau0"], b=cf["tau1"]: a + b / (n + 1.0)  # noqa: E731
    return tr.select(fn, bool(cf["bp"]), cf.get("tau_prune"))


def build_hybrid_well_in_memory(
    wid: str,
    img_p: Path,
    models: dict[str, Any],
    *,
    zone_str: str | None = None,
    curves_str: str | None = None,
    tile_batch: int = 16,
    keep_parts_for_save: bool = True,
) -> dict[str, Any]:
    """Full RAW TIFF -> C1 + S2C(Pass1+Pass2) -> compact 1D hybrid pool (ZERO 2D maps written to disk)."""
    dev = models["device"]
    rgb, w, h, mode = load_rgb_safe(img_p)

    # 1. GPU: 5-maps + DF1 + DF2 in memory (NO disk writes! OOM backoff on giant W=5100 wells)
    try:
        maps = predict_well_5maps_in_memory(rgb, models["v1_net"], models["v2_net"], dev, batch_sz=tile_batch)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        maps = predict_well_5maps_in_memory(rgb, models["v1_net"], models["v2_net"], dev, batch_sz=max(1, tile_batch // 4))
    df1_packs = run_denseflux_gpu_only(rgb, maps, models["df1_net"], dev)
    df2_packs = run_denseflux_gpu_only(rgb, maps, models["df2_net"], dev)

    # 2. CPU: decode tracks (exact parity with build_c1_pool + extract_c1_dfv2_cache)
    df1_tracks = decode_denseflux_packs_to_tracks(rgb, maps, df1_packs, enable_multi_thr=True, enable_twins=True)
    del df1_packs
    df2_tracks = decode_denseflux_packs_to_tracks(
        rgb,
        maps,
        df2_packs,
        enable_multi_thr=True,
        enable_twins=True,
        bridge_mode=True,
        extra_bridge_view=True,
        crowded_twins=True,
        tag_prefix="df2",
    )
    del df2_packs
    c10_tracks, ens_tracks = _extract_c4b_tracks_only(rgb, maps)
    del maps

    # 3. C1 candidate pool + frozen b11 C1 rankers (r1, r2)
    all_trs = union_tracks(df1_tracks, df2_tracks, c10_tracks, ens_tracks, [])
    win_cands = extract_window_candidates(list(all_trs), img_w=int(w), min_win_arc=50.0)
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
    c1_wins: dict[int, Any] = {}
    for k, c_ord, r1, r2, est_ngt in models["c1_ranker"].score_well_windows_batched(recs):
        c1_wins[int(k)] = pack_window(c_ord, r1.tolist(), r2.tolist(), float(est_ngt))
    del df1_tracks, df2_tracks, c10_tracks, ens_tracks, all_trs, wr_full, recs

    # 4. Plan windows (zone-aware for eval/holdout, full image for test when zone_str is None)
    if zone_str is not None and str(zone_str).strip() and str(zone_str).strip() != "[]":
        zone = _parse_zone(zone_str)
        z_arr = _bb_parse_zone(zone_str, w, h)
    else:
        zone = np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)
        z_arr = np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float32)

    plan = plan_scoring_windows(h, z_arr, window_h=1600, context=64)
    s2c_by_k: dict[int, Any] = {int(win.y_score0 // WINDOW): win for win in plan}

    # 5. Seed2Curve Pass 1 + Pass 2 in full_width mode (exact match to run_s2c_pass1_recache.py)
    s2c_clusters: dict[int, list] = {}
    s2c_seeds: dict[int, list] = {}
    for k, win in sorted(s2c_by_k.items()):
        crop = rgb[win.y_ctx0 : win.y_ctx1]
        pw = c1_wins.get(k)
        c1c = []
        if pw:
            keep = [c for c in pw["cands"] if c["rank_r2"] < NSEED_CANDS or c["a1_sel"]]
            c1c = [{"parts": c["parts"], "score": c["r2"]} for c in keep]
        p1_seeds = select_pass1_isolated_seeds(c1c, win_h=crop.shape[0], win_w=crop.shape[1], y_ctx0=win.y_ctx0, seeds_per_curve=2, max_seeds=48)
        p1_recs = infer_strip_batched(models["s2c_net"], crop, p1_seeds, pass_id=1, device=dev)
        ink_proxy = 1.0 - crop.mean(axis=2).astype(np.float32) / 255.0
        p2_seeds = select_pass2_residual_seeds(ink_proxy, p1_recs, mode=mode)
        p2_recs = infer_strip_batched(models["s2c_net"], crop, p2_seeds, pass_id=2, device=dev)
        seeds_out = [
            (float(rec["seed_xy"][0]), float(rec["seed_xy"][1]), float(rec["ann"]), float(rec["f1"]), int(rec["pass_id"]))
            for rec in (p1_recs + p2_recs)
        ]
        cl = greedy_medoid_cluster(p1_recs + p2_recs)
        for c in cl:
            c.pop("parts", None)
            c["x_px"] = np.asarray(c["x_px"], dtype=np.float32)
            c["pres_prob"] = np.asarray(c["pres_prob"], dtype=np.float16)
        s2c_clusters[k] = cl
        s2c_seeds[k] = seeds_out

    # 6. Assemble compact 1D hybrid window pool (exact match to build_hybrid_pool.py)
    G_all = _Parts(_parse_curves(curves_str, ValueError, f"gt_{wid}")) if curves_str is not None else None
    ya_min = math.floor(float(zone[:, 1].min()) / WINDOW) * WINDOW
    yb_max = float(zone[:, 3].max())
    wins_out: dict[int, Any] = {}
    for ya in np.arange(ya_min, yb_max, WINDOW):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        Gw = G_all.window(zc) if G_all is not None else None
        if G_all is not None and not Gw:
            continue
        k = int(ya // WINDOW)
        y0, y1 = float(ya), float(ya + WINDOW)
        yctx0 = int(max(0, ya - 64))
        cands: list[dict[str, Any]] = []
        P_prep: list[Any] = []
        pw = c1_wins.get(k)
        est_ngt = float(pw["est_ngt"]) if pw else 0.0

        if pw:
            for c in pw["cands"]:
                parts = clip_parts(c["parts"], y0, y1)
                if not parts:
                    continue
                pc = _prepare(parts, zc)
                if pc is None:
                    continue
                cands.append({
                    "src": 1, "parts": parts, "ann": c["r2"], "f1": c["r1"],
                    "cycle_consistency": 1.0, "cluster_size": 1, "seed_y_span": 0.0,
                    "pass_id": 0, "is_c1": 1, "best_c1_f1": 1.0,
                    "a1_sel": int(c["a1_sel"]), "c1_rank": int(c["rank_r2"]),
                })
                P_prep.append(pc)
        n_c1 = len(cands)

        if k in s2c_by_k:
            win = s2c_by_k[k]
            cl = list(s2c_clusters.get(k, []))
            cl.sort(key=lambda c: -float(c["ann"]) * float(c["f1"]))
            for c in cl[:40]:
                parts = s2c_parts(
                    np.asarray(c["x_px"], dtype=np.float32),
                    np.asarray(c["pres_prob"], dtype=np.float32),
                    win.y_ctx0, y0, y1,
                )
                if not parts:
                    continue
                pc = _prepare(parts, zc)
                if pc is None:
                    continue
                cands.append({
                    "src": 0, "parts": parts, "ann": float(c["ann"]), "f1": float(c["f1"]),
                    "cycle_consistency": float(c["cycle_consistency"]), "cluster_size": int(c["cluster_size"]),
                    "seed_y_span": float(c["seed_y_span"]), "pass_id": int(c["pass_id"]),
                    "is_c1": 0, "best_c1_f1": 0.0, "a1_sel": 0, "c1_rank": -1,
                })
                P_prep.append(pc)

        if cands:
            crop = rgb[yctx0 : min(h, int(y1) + 64)].mean(axis=2).astype(np.float32)
            ink = 1.0 - crop / 255.0
            for c in cands:
                xr = rasterize_parts(c["parts"], yctx0)
                act = xr != INACT
                xf = xr.astype(np.float32) / 8.0
                c["x_u16"] = xr
                ir = np.zeros(H2, dtype=np.float16)
                rows = np.nonzero(act)[0]
                if len(rows):
                    ys = np.clip(np.rint(rows * STRIDE).astype(int), 0, ink.shape[0] - 1)
                    xs = np.clip(np.rint(xf[rows]).astype(int), 0, ink.shape[1] - 1)
                    ir[rows] = ink[ys, xs]
                c["ink_row"] = ir
                r_top = int((y0 - yctx0) / STRIDE)
                r_bot = int((y1 - yctx0) / STRIDE)
                c["cont_top"] = float(act[max(0, r_top) : r_top + 6].any())
                c["cont_bot"] = float(act[max(0, r_bot - 6) : r_bot + 1].any())

        F = f_matrix(Gw, P_prep).astype(np.float16) if (Gw is not None and cands) else np.zeros((len(cands), len(Gw) if Gw is not None else 0), dtype=np.float16)
        seeds = s2c_seeds.get(k, [])
        wins_out[k] = {
            "y0": y0, "y1": y1, "yctx0": yctx0,
            "n_gt": len(Gw) if Gw is not None else 0,
            "est_ngt": est_ngt, "n_c1": n_c1,
            "cands": cands, "F": F, "seeds": seeds,
        }

    del rgb, s2c_clusters, s2c_seeds, c1_wins
    gc.collect()
    return {"wid": wid, "mode": mode, "W": int(w), "H": int(h), "wins": wins_out}


def score_and_pack_well(
    pool_raw: dict[str, Any],
    models: dict[str, Any],
    *,
    run_alt: bool = True,
) -> tuple[str, dict[int, list[int]], dict[str, dict[int, list[int]]]]:
    """Run prep_pool_v2 + dPQ_blend_1p_BP (+ optional C1_A1 / dA_hgb_2p_BP) -> packed JSON string."""
    import copy

    pool_prep = prep_pool_v2(copy.deepcopy(pool_raw), keep_parts=True)
    by_win_parts: dict[int, list[list[np.ndarray]]] = {}
    sels_main: dict[int, list[int]] = {}
    sels_alt: dict[str, dict[int, list[int]]] = {"C1_A1": {}, "dA_2p_BP": {}}
    sf_dpq = target_cfg("dPQ")["stop_floor"]
    sf_da = target_cfg("dA")["stop_floor"]

    for k, win in sorted(pool_prep["wins"].items()):
        if not win["cands"]:
            sels_main[k] = []
            sels_alt["C1_A1"][k] = []
            sels_alt["dA_2p_BP"][k] = []
            continue
        tr = TrajV2(win, models["dpq_pred"].predict, sf_dpq)
        S = _select_from_traj(tr, models["dpq_cfg"])
        sels_main[k] = S
        if S:
            by_win_parts[int(k)] = [win["cands"][i]["parts"] for i in S]
        if run_alt:
            sels_alt["C1_A1"][k] = [i for i, c in enumerate(win["cands"]) if c["a1_sel"]]
            if models["da_pred"] is not None:
                tr_a = TrajV2(win, models["da_pred"].predict, sf_da)
                sels_alt["dA_2p_BP"][k] = _select_from_traj(tr_a, models["da_cfg"])
            else:
                sels_alt["dA_2p_BP"][k] = []

    if by_win_parts:
        curves, _ = p4b.pack_window_pieces_to_slots(by_win_parts, round_decimals=0)
        pred_json = p4b._format_curves_json(curves)
    else:
        pred_json = "[]"
    # Validate JSON immediately
    parsed = json.loads(pred_json)
    assert isinstance(parsed, list), "pred_json is not a JSON list"
    return pred_json, sels_main, sels_alt


def run_parity(models: dict[str, Any], n_wells: int = 12) -> bool:
    """Stratified dev280 parity check against stored pool_v2/dagger_v2."""
    print(f"\n=== STEP 2: PARITY CHECK ({n_wells} stratified dev280 wells) ===", flush=True)
    b12 = pd.read_csv(DATA_ROOT / "train_curves_b12.csv", dtype={"id": str})
    b12["Usage"] = "Public"
    _s80, _f200, dev280, holdout = p4b.split_b12_cohorts(b12, seed=SEED)
    assert set(dev280["id"].astype(str)).isdisjoint(set(holdout["id"].astype(str)))

    rows_by_id = {str(r.id): r for r in dev280.itertuples(index=False)}
    # Pick stratified wells across RGB, RGBA, P, 1, and W>1280
    buckets: dict[str, list[str]] = {"RGB": [], "RGBA": [], "P": [], "1": [], "W>1280": []}
    for p in sorted(POOL_V2_DEV280.glob("*.pkl")):
        d = pickle.loads(p.read_bytes())
        wid, m, w = d["wid"], d["mode"], d["W"]
        if wid not in rows_by_id:
            continue
        if w > 1280 and len(buckets["W>1280"]) < 3:
            buckets["W>1280"].append(wid)
        if m in buckets and len(buckets[m]) < 3:
            buckets[m].append(wid)
        if all(len(v) >= 2 for v in buckets.values()) and len(set(sum(buckets.values(), []))) >= n_wells:
            break
    chosen = []
    for k in ("RGB", "RGBA", "P", "1", "W>1280"):
        for wid in buckets[k]:
            if wid not in chosen:
                chosen.append(wid)
    chosen = chosen[:n_wells]
    print(f"[parity] selected {len(chosen)} wells: {chosen}", flush=True)

    max_diff = 0.0
    n_json_ok = 0
    for idx, wid in enumerate(chosen, 1):
        r = rows_by_id[wid]
        img_p = DATA_ROOT / "train_images_b12" / f"{wid}.tif"
        # Reference from stored pool_v2
        ref_raw = pickle.loads((POOL_V2_DEV280 / f"{wid}.pkl").read_bytes())
        ref_prep = prep_pool_v2(pickle.loads((POOL_V2_DEV280 / f"{wid}.pkl").read_bytes()), keep_parts=True)
        # Live end-to-end
        live_raw = build_hybrid_well_in_memory(wid, img_p, models, zone_str=r.zone, curves_str=r.curves)
        pred_json, live_sels, _ = score_and_pack_well(live_raw, models)
        parsed = json.loads(pred_json)
        if isinstance(parsed, list):
            n_json_ok += 1

        sf = target_cfg("dPQ")["stop_floor"]
        w_diffs = []
        pr_list, pl_list = [], []
        for k, rw in sorted(ref_prep["wins"].items()):
            tr_r = TrajV2(rw, models["dpq_pred"].predict, sf)
            Sr = _select_from_traj(tr_r, models["dpq_cfg"])
            pr = win_record(rw, Sr, wid, int(k))["pq"]
            if k in live_raw["wins"]:
                lw = live_raw["wins"][k]
                Sl = live_sels.get(k, [])
                pl = win_record(lw, Sl, wid, int(k))["pq"]
            else:
                pl = 0.0
            pr_list.append(float(pr))
            pl_list.append(float(pl))
            d_pq = abs(float(pr) - float(pl))
            w_diffs.append(d_pq)
            max_diff = max(max_diff, d_pq)
        print(
            f"  [parity {idx:2d}/{len(chosen)}] {wid} mode={live_raw['mode']:4s} W={live_raw['W']:4d} "
            f"n_win={len(ref_raw['wins']):2d} n_curves={len(parsed):3d} ref_pq={np.mean(pr_list):.5f} live_pq={np.mean(pl_list):.5f} "
            f"well_diff={abs(np.mean(pr_list)-np.mean(pl_list)):.6e} max_win_diff={max(w_diffs) if w_diffs else 0:.6e}",
            flush=True,
        )
        del live_raw, ref_raw, ref_prep
        gc.collect()

    ok = (max_diff < 1e-6) and (n_json_ok == len(chosen))
    print(f"[parity] RESULT: max_abs_pq_diff={max_diff:.6e} valid_json={n_json_ok}/{len(chosen)} -> {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def run_holdout135(models: dict[str, Any]) -> dict[str, Any]:
    """One-time unlock & evaluation of b12-holdout135 (135 wells, NO tuning!)."""
    print("\n=== STEP 3: ONE-TIME HOLDOUT135 FREEZE EVAL (135 wells, NO TUNING) ===", flush=True)
    b12 = pd.read_csv(DATA_ROOT / "train_curves_b12.csv", dtype={"id": str})
    b12["Usage"] = "Public"
    _s80, _f200, _dev280, holdout = p4b.split_b12_cohorts(b12, seed=SEED)
    assert len(holdout) == 135, f"Expected 135 holdout wells, got {len(holdout)}"
    t0 = time.time()
    meta: dict[str, dict[str, Any]] = {}
    names = ["dPQ_blend_1p_BP", "C1_A1", "dA_2p_BP"]
    recs: dict[str, list] = {n: [] for n in names}
    geo = {n: {"n": 0.0, "dx": 0.0, "n48": 0.0} for n in names}

    for i, r in enumerate(holdout.itertuples(index=False), 1):
        wid = str(r.id)
        img_p = DATA_ROOT / "train_images_b12" / f"{wid}.tif"
        pool_raw = build_hybrid_well_in_memory(wid, img_p, models, zone_str=r.zone, curves_str=r.curves)
        meta[wid] = {"mode": pool_raw["mode"], "W": pool_raw["W"]}
        _pj, sels_main, sels_alt = score_and_pack_well(pool_raw, models)

        zone = _parse_zone(r.zone)
        Gall = _Parts(_parse_curves(r.curves, ValueError, wid))
        for k, win in sorted(pool_raw["wins"].items()):
            zc = zone.copy()
            zc[:, 1] = np.maximum(zc[:, 1], win["y0"])
            zc[:, 3] = np.minimum(zc[:, 3], win["y1"])
            zc = zc[zc[:, 3] > zc[:, 1]]
            Gw = Gall.window(zc)
            for nm, S in (("dPQ_blend_1p_BP", sels_main[k]), ("C1_A1", sels_alt["C1_A1"][k]), ("dA_2p_BP", sels_alt["dA_2p_BP"][k])):
                recs[nm].append(win_record(win, S, wid, int(k)))
                geom_stats(win, S, Gw, zc, geo[nm])
        del pool_raw
        gc.collect()
        if i % 15 == 0 or i == len(holdout):
            dt = time.time() - t0
            print(f"  [holdout135] {i}/135 ({dt:.0f}s, {dt/i:.1f}s/w) peak {peak_gb():.2f} GB free_E={free_gb():.1f}G", flush=True)

    out: dict[str, Any] = {"n_wells": len(holdout), "minutes": round((time.time() - t0) / 60.0, 1), "results": {}}
    for nm in names:
        ag = aggregate(recs[nm], meta)
        ag.update(finish_geom(geo[nm]))
        ag.pop("per_well_pq", None)
        out["results"][nm] = ag
        print(
            f"[holdout135] {nm:18s} ov={ag['overall']} tw={ag['test_weighted']['test_actual_1000']} "
            f"gt12={ag['by_crowding']['gt_1_2']['pq']} gt35={ag['by_crowding']['gt_3_5']['pq']} gt6p={ag['by_crowding']['gt_6p']['pq']} "
            f"spur={ag['spur_per_win']} miss={ag['miss_per_win']} mF1={ag['mean_matched_F1']}",
            flush=True,
        )
    atomic_text(HOLDOUT_REPORT, json.dumps(out, indent=1))
    print(f"[holdout135] Saved {HOLDOUT_REPORT}", flush=True)
    return out


def list_test_tiffs_lpt() -> list[tuple[str, Path, int, int, str]]:
    """List all 1,000 test TIFFs sorted LPT (widest/largest area first) so any OOM shows up immediately."""
    items = []
    for sub in ("test_images_01", "test_images_02"):
        d = TEST_IMG_ROOT / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.tif*")):
            with Image.open(p) as im:
                w, h = im.size
                mode = str(im.mode)
            items.append((p.stem, p, int(w), int(h), mode))
    items.sort(key=lambda t: (-t[2], -(t[2] * t[3]), t[0]))
    return items


def build_and_verify_submission_zip(sample_csv: Path) -> dict[str, Any]:
    samp = pd.read_csv(sample_csv, dtype={"id": str})
    ids = list(samp["id"].astype(str))
    preds = []
    n_valid = 0
    n_non_empty = 0
    counts = []
    for wid in ids:
        pp = TEST_PRED_DIR / f"{wid}.json"
        txt = pp.read_text(encoding="utf-8") if pp.is_file() else "[]"
        try:
            arr = json.loads(txt)
            if isinstance(arr, list):
                n_valid += 1
                counts.append(len(arr))
                if len(arr) > 0:
                    n_non_empty += 1
            else:
                counts.append(0)
        except Exception:
            counts.append(0)
        preds.append(txt)

    sub_df = pd.DataFrame({"id": ids, "curves": preds})
    SUB_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_zip = SUB_ZIP_PATH.with_name(SUB_ZIP_PATH.name + ".tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("submission.csv", sub_df.to_csv(index=False))
    os.replace(tmp_zip, SUB_ZIP_PATH)

    with zipfile.ZipFile(SUB_ZIP_PATH, "r") as zf:
        bad = zf.testzip()
    sha = sha256_file(SUB_ZIP_PATH)
    stats = {
        "path": str(SUB_ZIP_PATH),
        "rows": len(sub_df),
        "unique_ids": int(sub_df["id"].nunique()),
        "id_match_sample": list(sub_df["id"]) == ids,
        "valid_json": n_valid,
        "non_empty": n_non_empty,
        "min_curves": int(min(counts)) if counts else 0,
        "med_curves": float(np.median(counts)) if counts else 0.0,
        "max_curves": int(max(counts)) if counts else 0,
        "testzip_ok": bad is None,
        "size_mb": round(SUB_ZIP_PATH.stat().st_size / (1024.0 ** 2), 2),
        "sha256": sha,
    }
    print(f"[SUBMISSION VERIFIED] {json.dumps(stats)}", flush=True)
    atomic_text(SUB_OUT_DIR / "submission_s2c_dpq_v2_manifest.json", json.dumps(stats, indent=1))
    return stats


def _c1_gpu_only(rgb: np.ndarray, models: dict[str, Any], tile_batch: int = 16):
    dev = models["device"]
    try:
        maps = predict_well_5maps_in_memory(rgb, models["v1_net"], models["v2_net"], dev, batch_sz=tile_batch)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        maps = predict_well_5maps_in_memory(rgb, models["v1_net"], models["v2_net"], dev, batch_sz=max(1, tile_batch // 4))
    df1_packs = run_denseflux_gpu_only(rgb, maps, models["df1_net"], dev)
    df2_packs = run_denseflux_gpu_only(rgb, maps, models["df2_net"], dev)
    return maps, df1_packs, df2_packs


def _c1_cpu_decode(wid: str, rgb: np.ndarray, w: int, h: int, mode: str, maps: Any, df1_packs: Any, df2_packs: Any, c1_ranker: Any) -> dict[int, Any]:
    df1_tracks = decode_denseflux_packs_to_tracks(rgb, maps, df1_packs, enable_multi_thr=True, enable_twins=True)
    del df1_packs
    df2_tracks = decode_denseflux_packs_to_tracks(
        rgb, maps, df2_packs, enable_multi_thr=True, enable_twins=True,
        bridge_mode=True, extra_bridge_view=True, crowded_twins=True, tag_prefix="df2",
    )
    del df2_packs
    c10_tracks, ens_tracks = _extract_c4b_tracks_only(rgb, maps)
    del maps
    all_trs = union_tracks(df1_tracks, df2_tracks, c10_tracks, ens_tracks, [])
    win_cands = extract_window_candidates(list(all_trs), img_w=int(w), min_win_arc=50.0)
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
    c1_wins: dict[int, Any] = {}
    for k, c_ord, r1, r2, est_ngt in c1_ranker.score_well_windows_batched(recs):
        c1_wins[int(k)] = pack_window(c_ord, r1.tolist(), r2.tolist(), float(est_ngt))
    del df1_tracks, df2_tracks, c10_tracks, ens_tracks, all_trs, wr_full, recs
    return c1_wins


def _finish_s2c_and_pool(wid: str, rgb: np.ndarray, w: int, h: int, mode: str, c1_wins: dict[int, Any], models: dict[str, Any]) -> dict[str, Any]:
    dev = models["device"]
    zone = np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)
    z_arr = np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float32)
    plan = plan_scoring_windows(h, z_arr, window_h=1600, context=64)
    s2c_by_k: dict[int, Any] = {int(win.y_score0 // WINDOW): win for win in plan}
    s2c_clusters: dict[int, list] = {}
    s2c_seeds: dict[int, list] = {}
    for k, win in sorted(s2c_by_k.items()):
        crop = rgb[win.y_ctx0 : win.y_ctx1]
        pw = c1_wins.get(k)
        c1c = []
        if pw:
            keep = [c for c in pw["cands"] if c["rank_r2"] < NSEED_CANDS or c["a1_sel"]]
            c1c = [{"parts": c["parts"], "score": c["r2"]} for c in keep]
        p1_seeds = select_pass1_isolated_seeds(c1c, win_h=crop.shape[0], win_w=crop.shape[1], y_ctx0=win.y_ctx0, seeds_per_curve=2, max_seeds=48)
        p1_recs = infer_strip_batched(models["s2c_net"], crop, p1_seeds, pass_id=1, device=dev)
        ink_proxy = 1.0 - crop.mean(axis=2).astype(np.float32) / 255.0
        p2_seeds = select_pass2_residual_seeds(ink_proxy, p1_recs, mode=mode)
        p2_recs = infer_strip_batched(models["s2c_net"], crop, p2_seeds, pass_id=2, device=dev)
        seeds_out = [
            (float(rec["seed_xy"][0]), float(rec["seed_xy"][1]), float(rec["ann"]), float(rec["f1"]), int(rec["pass_id"]))
            for rec in (p1_recs + p2_recs)
        ]
        cl = greedy_medoid_cluster(p1_recs + p2_recs)
        for c in cl:
            c.pop("parts", None)
            c["x_px"] = np.asarray(c["x_px"], dtype=np.float32)
            c["pres_prob"] = np.asarray(c["pres_prob"], dtype=np.float16)
        s2c_clusters[k] = cl
        s2c_seeds[k] = seeds_out

    ya_min = math.floor(float(zone[:, 1].min()) / WINDOW) * WINDOW
    yb_max = float(zone[:, 3].max())
    wins_out: dict[int, Any] = {}
    for ya in np.arange(ya_min, yb_max, WINDOW):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        k = int(ya // WINDOW)
        y0, y1 = float(ya), float(ya + WINDOW)
        yctx0 = int(max(0, ya - 64))
        cands: list[dict[str, Any]] = []
        pw = c1_wins.get(k)
        est_ngt = float(pw["est_ngt"]) if pw else 0.0
        if pw:
            for c in pw["cands"]:
                parts = clip_parts(c["parts"], y0, y1)
                if not parts or _prepare(parts, zc) is None:
                    continue
                cands.append({
                    "src": 1, "parts": parts, "ann": c["r2"], "f1": c["r1"],
                    "cycle_consistency": 1.0, "cluster_size": 1, "seed_y_span": 0.0,
                    "pass_id": 0, "is_c1": 1, "best_c1_f1": 1.0,
                    "a1_sel": int(c["a1_sel"]), "c1_rank": int(c["rank_r2"]),
                })
        n_c1 = len(cands)
        if k in s2c_by_k:
            win = s2c_by_k[k]
            cl = list(s2c_clusters.get(k, []))
            cl.sort(key=lambda c: -float(c["ann"]) * float(c["f1"]))
            for c in cl[:40]:
                parts = s2c_parts(np.asarray(c["x_px"], dtype=np.float32), np.asarray(c["pres_prob"], dtype=np.float32), win.y_ctx0, y0, y1)
                if not parts or _prepare(parts, zc) is None:
                    continue
                cands.append({
                    "src": 0, "parts": parts, "ann": float(c["ann"]), "f1": float(c["f1"]),
                    "cycle_consistency": float(c["cycle_consistency"]), "cluster_size": int(c["cluster_size"]),
                    "seed_y_span": float(c["seed_y_span"]), "pass_id": int(c["pass_id"]),
                    "is_c1": 0, "best_c1_f1": 0.0, "a1_sel": 0, "c1_rank": -1,
                })
        if cands:
            crop = rgb[yctx0 : min(h, int(y1) + 64)].mean(axis=2).astype(np.float32)
            ink = 1.0 - crop / 255.0
            for c in cands:
                xr = rasterize_parts(c["parts"], yctx0)
                act = xr != INACT
                xf = xr.astype(np.float32) / 8.0
                c["x_u16"] = xr
                ir = np.zeros(H2, dtype=np.float16)
                rows = np.nonzero(act)[0]
                if len(rows):
                    ys = np.clip(np.rint(rows * STRIDE).astype(int), 0, ink.shape[0] - 1)
                    xs = np.clip(np.rint(xf[rows]).astype(int), 0, ink.shape[1] - 1)
                    ir[rows] = ink[ys, xs]
                c["ink_row"] = ir
                r_top = int((y0 - yctx0) / STRIDE)
                r_bot = int((y1 - yctx0) / STRIDE)
                c["cont_top"] = float(act[max(0, r_top) : r_top + 6].any())
                c["cont_bot"] = float(act[max(0, r_bot - 6) : r_bot + 1].any())
        wins_out[k] = {
            "y0": y0, "y1": y1, "yctx0": yctx0, "n_gt": 0,
            "est_ngt": est_ngt, "n_c1": n_c1, "cands": cands,
            "F": np.zeros((len(cands), 0), dtype=np.float16),
            "seeds": s2c_seeds.get(k, []),
        }
    return {"wid": wid, "mode": mode, "W": int(w), "H": int(h), "wins": wins_out}


def run_test(models: dict[str, Any], limit: int = 0) -> None:
    from concurrent.futures import ThreadPoolExecutor

    print("\n=== STEP 4: 1,000-WELL TEST INFERENCE (LPT, async GPU->CPU overlap, zero 2D maps on disk) ===", flush=True)
    TEST_POOL_DIR.mkdir(parents=True, exist_ok=True)
    TEST_PRED_DIR.mkdir(parents=True, exist_ok=True)
    items = list_test_tiffs_lpt()
    print(f"[test] found {len(items)} TIFFs | widest={items[0][0]} W={items[0][2]} H={items[0][3]} mode={items[0][4]}", flush=True)
    if limit:
        items = items[:limit]
    total_wins = sum(math.ceil(t[3] / 1600) for t in items)
    pending = [
        (idx, wid, img_p, w, h, mode)
        for idx, (wid, img_p, w, h, mode) in enumerate(items, 1)
        if not ((TEST_POOL_DIR / f"{wid}.pkl").is_file() and (TEST_PRED_DIR / f"{wid}.json").is_file())
    ]
    done_wins = total_wins - sum(math.ceil(t[4] / 1600) for t in pending)
    print(f"[test] total_wins={total_wins} already_done_wins={done_wins} pending_wells={len(pending)}", flush=True)

    t0 = time.time()
    n_run = 0
    run_wins = 0
    c1_ex = ThreadPoolExecutor(max_workers=1)
    pack_ex = ThreadPoolExecutor(max_workers=1)
    pending_c1 = None
    pending_pack = None

    def _drain_pack():
        nonlocal pending_pack, n_run, done_wins, run_wins
        if pending_pack is None:
            return
        fut, p_idx, p_wid, p_w, p_h, p_mode = pending_pack
        fut.result()
        pending_pack = None
        n_run += 1
        nw = math.ceil(p_h / 1600)
        done_wins += nw
        run_wins += nw
        if p_idx <= 10 or p_idx % 10 == 0 or p_idx == len(items) or n_run == 1:
            dt = time.time() - t0
            spw_win = dt / max(1, run_wins)
            rem_wins = total_wins - done_wins
            eta_h = (rem_wins * spw_win) / 3600.0
            print(
                f"[test] {p_idx}/{len(items)} (run={n_run}) last={p_wid}({p_mode},{p_w}x{p_h},{nw}w) "
                f"wins={done_wins}/{total_wins} {spw_win:.2f}s/win ETA={eta_h:.2f}h RSS={peak_gb():.2f}G free_E={free_gb():.1f}G",
                flush=True,
            )

    def _pack_and_save(p_wid: str, pool_raw: dict[str, Any]) -> None:
        pred_json, _, _ = score_and_pack_well(pool_raw, models, run_alt=False)
        atomic_text(TEST_PRED_DIR / f"{p_wid}.json", pred_json)
        atomic_pickle(TEST_POOL_DIR / f"{p_wid}.pkl", pool_raw)
        del pool_raw
        gc.collect()

    def _drain_c1():
        nonlocal pending_c1, pending_pack
        if pending_c1 is None:
            return
        fut, p_idx, p_wid, p_rgb, p_w, p_h, p_mode = pending_c1
        c1_wins = fut.result()
        pending_c1 = None
        pool_raw = _finish_s2c_and_pool(p_wid, p_rgb, p_w, p_h, p_mode, c1_wins, models)
        del p_rgb, c1_wins
        _drain_pack()
        pending_pack = (pack_ex.submit(_pack_and_save, p_wid, pool_raw), p_idx, p_wid, p_w, p_h, p_mode)

    try:
        for idx, wid, img_p, w, h, mode in pending:
            if free_gb("/mnt/e") < 8.0:
                raise RuntimeError(f"LOW DISK GUARD on /mnt/e: {free_gb('/mnt/e'):.2f} GB free!")
            is_giant = (w * h > 200_000_000) or (w > 2500)
            if is_giant:
                _drain_c1()
                _drain_pack()
            rgb, rw, rh, rmode = load_rgb_safe(img_p)
            maps, df1_packs, df2_packs = _c1_gpu_only(rgb, models, tile_batch=16)
            _drain_c1()
            if is_giant:
                c1_wins = _c1_cpu_decode(wid, rgb, rw, rh, rmode, maps, df1_packs, df2_packs, models["c1_ranker"])
                del maps, df1_packs, df2_packs
                gc.collect()
                pool_raw = _finish_s2c_and_pool(wid, rgb, rw, rh, rmode, c1_wins, models)
                del rgb, c1_wins
                gc.collect()
                _drain_pack()
                pending_pack = (pack_ex.submit(_pack_and_save, wid, pool_raw), idx, wid, rw, rh, rmode)
                _drain_pack()
                torch.cuda.empty_cache()
            else:
                fut_c1 = c1_ex.submit(_c1_cpu_decode, wid, rgb, rw, rh, rmode, maps, df1_packs, df2_packs, models["c1_ranker"])
                pending_c1 = (fut_c1, idx, wid, rgb, rw, rh, rmode)
                del maps, df1_packs, df2_packs
        _drain_c1()
        _drain_pack()
    finally:
        c1_ex.shutdown(wait=True)
        pack_ex.shutdown(wait=True)

    sample_csv = TEST_IMG_ROOT / "sample_submission.csv"
    if not sample_csv.is_file():
        sample_csv = DATA_ROOT / "sample_submission.csv"
    if limit == 0:
        build_and_verify_submission_zip(sample_csv)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["parity", "holdout135", "test", "chain", "holdout_then_test"], required=True)
    ap.add_argument("--parity-wells", type=int, default=12)
    ap.add_argument("--test-limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    models = load_all_models(device=a.device)
    if a.mode == "parity":
        ok = run_parity(models, a.parity_wells)
        sys.exit(0 if ok else 2)
    elif a.mode == "holdout135":
        run_holdout135(models)
    elif a.mode == "test":
        run_test(models, limit=a.test_limit)
    elif a.mode == "holdout_then_test":
        run_holdout135(models)
        run_test(models, limit=a.test_limit)
    else:
        ok = run_parity(models, a.parity_wells)
        if not ok:
            print("ABORTING CHAIN: parity check FAILED!", flush=True)
            sys.exit(2)
        run_holdout135(models)
        run_test(models, limit=a.test_limit)


if __name__ == "__main__":
    main()
