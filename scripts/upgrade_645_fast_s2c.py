"""High-throughput SPT (smallest-first) Seed2Curve + dPQ_blend_1p_BP upgrader for the remaining 645 test wells.

Zero-loss speedups vs run_final_sub_s2c_dagger.py:
  1. Drops dead-code `df2_net` / `df2_tracks` (100% filtered out by TAGS_S4 anyway -> 0.000000 diff).
  2. Runs `s2c_net.encode_image` ONCE per window crop and reuses `enc` for Pass 1 AND Pass 2 (0.000000 diff).
  3. Vectorizes 3-bin local soft-argmax directly ON GPU (avoids 70 MB/win PCIe copy + 3.1M Python loop iters).
  4. Fast 1-pass fp16 `v1 + v2_wise50` 5-map predictor with dynamic width padding `pad_w` (~9x faster 5maps).
  5. Multi-shard (`--shard-idx / --num-shards`) smallest-first (SPT) execution saving compact JSONs to
     `/mnt/e/rogii_cache/s2c_fast_645/<wid>.json` (zero giant .pkl writes, preserves 19 GB free on E:).

Priority order during `--merge-only`:
  1. `/mnt/e/rogii_cache/test_pool_v2/preds/<wid>.json` (355 full 2-pass TTA S2C + dPQ_v2 wells)
  2. `/mnt/e/rogii_cache/s2c_fast_645/<wid>.json`       (newly upgraded Fast-S2C + dPQ_v2 wells)
  3. `/mnt/e/rogii_cache/fast_preds_645/<wid>.json`     (fallback 20:00 raw v2+C4b wells)
"""
from __future__ import annotations

import argparse
import copy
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
from scripts.build_hybrid_pool import H2, INACT, SEED, STRIDE, clip_parts, rasterize_parts, s2c_parts  # noqa: E402
from scripts.kaggle_sub_denseflux_fusion import _extract_c4b_tracks_only  # noqa: E402
from scripts.run_s2c_pass1_recache import NSEED_CANDS  # noqa: E402
from scripts.train_c1_fusion import _slice_stage_records  # noqa: E402
from scripts.train_dagger_v2 import BlendPredictor, TrajV2, prep_pool_v2, target_cfg  # noqa: E402
from scripts.train_denseflux_fusion_ranker import _build_infer_records, _predict_pack_well_records  # noqa: E402
from scripts.train_seed2curve_full import Seed2CurveFullNet  # noqa: E402
from src.curve_pq import WINDOW, _parse_curves, _parse_zone, _prepare, score_well  # noqa: E402
from src.dense_flux_emb import build_dense_flux_emb_net  # noqa: E402
from src.denseflux_fusion import decode_denseflux_packs_to_tracks, run_denseflux_gpu_only  # noqa: E402
from src.phase4_linker_ranker import extract_window_candidates  # noqa: E402
from src.phase5_streams import union_tracks  # noqa: E402
from src.s2c_hybrid_pipeline import (  # noqa: E402
    greedy_medoid_cluster,
    select_pass1_isolated_seeds,
    select_pass2_residual_seeds,
)
from src.seed2curve import build_4ch_window_input, pad_to_multiple  # noqa: E402
from src.window_query_segmenter import plan_scoring_windows  # noqa: E402

DATA_ROOT = Path("/home/adamp/rogii_data")
TEST_IMG_ROOT = Path("/mnt/e/rogii_test_images")
BEST_PRED_DIR = Path("/mnt/e/rogii_cache/test_pool_v2/preds")
S2C_FAST_DIR = Path("/mnt/e/rogii_cache/s2c_fast_645")
S4_FAST_DIR = Path("/mnt/e/rogii_cache/s4_fast_645")
FALLBACK_FAST_DIR = Path("/mnt/e/rogii_cache/fast_preds_645")
SUB_OUT_DIR = Path("/mnt/e/rogii_submissions")
SAMPLE_CSV = TEST_IMG_ROOT / "sample_submission.csv"

W_V1 = Path("/mnt/e/rogii_cache/kaggle_staging_v1/resnet34d_b01_b10_ema.pt")
W_V2 = Path("/mnt/e/rogii_cache/kaggle_staging_v1/convnext_tiny_v2_wise_ft_50.pt")
W_DF1 = Path("/mnt/e/rogii_cache/kaggle_staging_v1/denseflux_final.pt")
W_S2C = Path("/mnt/e/rogii_cache/seed2curve_full/best_ema.pt")
W_C1_MODELS = Path("/mnt/e/rogii_cache/df_fusion_v2/c1_fusion_models.pkl")
W_S4_MODELS = Path("/mnt/e/rogii_cache/kaggle_staging_v1/denseflux_fusion_models.pkl")
W_DAGGER_V2 = Path("/mnt/e/rogii_cache/s2c_full_cache/dagger_v2/models.pkl")


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_text(path: Path, txt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(txt, encoding="utf-8")
    os.replace(tmp, path)


def load_rgb_safe(img_p: Path) -> tuple[np.ndarray, int, int, str]:
    with Image.open(img_p) as im:
        w, h = im.size
        mode = str(im.mode)
        if mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            arr = np.asarray(im, dtype=np.float32)
            lo, hi = float(arr.min()), float(arr.max())
            arr = ((arr - lo) * (255.0 / (hi - lo))) if hi > lo else np.zeros_like(arr)
            u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
            rgb = np.stack([u8, u8, u8], axis=-1) if u8.ndim == 2 else u8[:, :, :3]
        else:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return rgb, int(w), int(h), mode


def load_fast_s2c_models(device: str = "cuda:0") -> dict[str, Any]:
    torch.backends.cudnn.benchmark = True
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

    with open(W_S4_MODELS, "rb") as f:
        s4_b = pickle.load(f)
    s4_st = s4_b["stages"]["S4_Fusion_DF_C4b"]
    s4_ranker = s4_st["ranker"]
    if hasattr(s4_ranker, "set_single_thread_inference"):
        s4_ranker.set_single_thread_inference()
    s4_cfg = tuple(s4_st["cfg"])
    del s4_b

    print(f"[models] loaded on {device} in {time.time()-t0:.1f}s | RSS {peak_gb():.2f} GB", flush=True)
    return {
        "device": device,
        "v1_net": v1_net,
        "v2_net": v2_net,
        "df1_net": df1_net,
        "s2c_net": s2c_net,
        "c1_ranker": c1_ranker,
        "s4_ranker": s4_ranker,
        "s4_cfg": s4_cfg,
        "dpq_pred": dpq_pred,
        "dpq_cfg": dpq_cfg,
    }


def predict_5maps_1pass_fast(img: np.ndarray, m1: Any, m2: Any, device: str, batch_sz: int = 8) -> dict[str, np.ndarray]:
    """Exact 5-map blend (`0.45*v1 + 0.30*v2_c15 + 0.25*v2_c10`) in 1-pass fp16 with dynamic width padding."""
    H, W, _ = img.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)
    ys = list(range(0, H, p4b.CORE_H))
    xs = list(range(0, W, p4b.CORE_W))
    all_tiles = [(yi, y, xi, x) for yi, y in enumerate(ys) for xi, x in enumerate(xs)]
    n_maps = 5

    band_h = min(H, (batch_sz + 1) * int(p4b.CORE_H) + 4 * int(p4b.OVERLAP))
    acc_g = torch.zeros((n_maps, band_h, W), dtype=torch.float32, device=device)
    w_acc_g = torch.zeros((band_h, W), dtype=torch.float32, device=device)
    probs_cpu = np.zeros((n_maps, H, W), dtype=np.uint8)
    w_cache: dict[tuple, torch.Tensor] = {}
    strip_y0 = 0

    def _flush(y_ready: int) -> None:
        nonlocal strip_y0
        y_ready = min(H, max(strip_y0, int(y_ready)))
        n_rows = y_ready - strip_y0
        if n_rows <= 0:
            return
        w_sub = torch.clamp(w_acc_g[:n_rows], min=1e-6)
        l_sub = torch.clamp(acc_g[:, :n_rows] / w_sub.unsqueeze(0), -20.0, 20.0)
        p_u8 = torch.clamp(torch.round(torch.sigmoid(l_sub) * 255.0), 0.0, 255.0).to(torch.uint8)
        probs_cpu[:, strip_y0 : strip_y0 + n_rows] = p_u8.cpu().numpy()
        tail = band_h - n_rows
        if tail > 0:
            acc_g[:, :tail] = acc_g[:, n_rows:].clone()
            w_acc_g[:tail] = w_acc_g[n_rows:].clone()
        acc_g[:, tail:].zero_()
        w_acc_g[tail:].zero_()
        strip_y0 = y_ready

    pad_w = min(p4b.CROP_W, max(64, ((min(W, p4b.CROP_W) + 31) // 32) * 32))
    batch_np = np.empty((batch_sz, p4b.CROP_H, pad_w, 4), dtype=np.uint8)
    with torch.inference_mode():
        for b0 in range(0, len(all_tiles), batch_sz):
            sel = all_tiles[b0 : b0 + batch_sz]
            n_sel = len(sel)
            batch_np[:n_sel].fill(255)
            meta = []
            for j, (yi, y, xi, x) in enumerate(sel):
                y0, x0 = max(0, y - p4b.OVERLAP), max(0, x - p4b.OVERLAP)
                y1, x1 = min(H, y + p4b.CORE_H + p4b.OVERLAP), min(W, x + p4b.CORE_W + p4b.OVERLAP)
                crop = img[y0:y1, x0:x1]
                hh, ww = crop.shape[:2]
                batch_np[j, :hh, :ww, :3] = crop
                batch_np[j, :, :ww, 3] = gx_lut[x0 : x0 + ww][None, :]
                meta.append((yi, xi, y0, x0, hh, ww))

            t_in = torch.from_numpy(batch_np[:n_sel]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() * (1.0 / 255.0)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                o1_all = m1(t_in)[:, 0]
                o2_all = m2(t_in)[:, :5]

            for j, (yi, xi, y0, x0, hh, ww) in enumerate(meta):
                l1 = o1_all[j, :hh, :ww].float()
                o2 = o2_all[j, :, :hh, :ww].float()
                l2_c10 = o2[0]
                l2_c15 = o2[1]
                ens_mix = 0.45 * l1 + 0.30 * l2_c15 + 0.25 * l2_c10
                fused = torch.stack([l2_c10, ens_mix, o2[2], o2[3], o2[4]], dim=0)

                top_r, bot_r = (yi > 0), (yi + 1 < len(ys))
                left_r, right_r = (xi > 0), (xi + 1 < len(xs))
                wkey = (int(hh), int(ww), top_r, bot_r, left_r, right_r)
                wt = w_cache.get(wkey)
                if wt is None:
                    w_np = p4b.make_tile_blend_weights(hh, ww, top_r, bot_r, left_r, right_r, ramp_px=p4b.RAMP_PX).astype(np.float32)
                    wt = torch.from_numpy(w_np).to(device)
                    w_cache[wkey] = wt

                ry0 = y0 - strip_y0
                ry1 = ry0 + hh
                acc_g[:, ry0:ry1, x0 : x0 + ww] += wt.unsqueeze(0) * fused
                w_acc_g[ry0:ry1, x0 : x0 + ww] += wt

            next_idx = b0 + n_sel
            if next_idx < len(all_tiles):
                _flush(max(0, all_tiles[next_idx][1] - p4b.OVERLAP))
            else:
                _flush(H)
    _flush(H)
    del acc_g, w_acc_g, w_cache
    return {nm: probs_cpu[i] for i, nm in enumerate(p4b.MAP_NAMES)}


def _gpu_decode_seeds_fast(
    model: Seed2CurveFullNet,
    enc: Any,
    h2: int,
    w2: int,
    seeds_xy: list[tuple[float, float, float]],
    *,
    pass_id: int,
    batch_seeds: int = 24,
    device: str = "cuda:0",
    stride: float = 2.0,
) -> list[dict[str, Any]]:
    """Decode seeds using already-computed `enc` + GPU-vectorized 3-bin local soft-argmax (exact match)."""
    if not seeds_xy:
        return []
    recs: list[dict[str, Any]] = []
    bs = max(1, min(batch_seeds, int(24 * 1700 / max(w2 * 2, 1700))))
    s0 = 0
    with torch.inference_mode():
        while s0 < len(seeds_xy):
            chunk = seeds_xy[s0 : s0 + bs]
            pts = torch.tensor([[t[1], t[2]] for t in chunk], dtype=torch.float32, device=device)
            try:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model.decode_seeds_full(enc, pts, chunk_k=len(chunk))
            except torch.OutOfMemoryError:
                out = None
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                continue
            s0 += len(chunk)

            # GPU-vectorized 3-bin local soft-argmax (exact match to decode_1d_local_softargmax)
            rx = out["row_x_logit"][:, :h2, :w2].float()  # (K, h2, w2)
            rp = out["row_present_logit"][:, :h2].float()  # (K, h2)
            pres_prob = torch.sigmoid(torch.clamp(rp, -30.0, 30.0))
            arg = torch.argmax(rx, dim=-1)  # (K, h2)

            offs = torch.tensor([-1, 0, 1], device=device, dtype=torch.long)  # (3,)
            idx3 = arg.unsqueeze(-1) + offs  # (K, h2, 3)
            valid = (idx3 >= 0) & (idx3 < w2)
            idx3_clamped = torch.clamp(idx3, 0, w2 - 1)
            loc = torch.gather(rx, dim=-1, index=idx3_clamped).double()
            loc = torch.where(valid, loc, torch.full_like(loc, -1e30))
            loc = loc - loc.max(dim=-1, keepdim=True).values
            w_soft = torch.exp(loc)
            w_soft = torch.where(valid, w_soft, torch.zeros_like(w_soft))
            w_soft = w_soft / (w_soft.sum(dim=-1, keepdim=True) + 1e-12)
            x_sub_g = ((idx3_clamped.double() * w_soft).sum(dim=-1) * float(stride)).float()

            xq_np = torch.clamp(torch.round(x_sub_g * 8.0), 0, 65535).to(torch.uint16).cpu().numpy()
            pq_np = torch.clamp(torch.round(pres_prob * 255.0), 0, 255).to(torch.uint8).cpu().numpy()
            ann_np = torch.sigmoid(out["ann_logit"].float()).cpu().numpy()
            f1_np = torch.sigmoid(out["f1_logit"].float()).cpu().numpy()
            del out, rx, rp

            for i, (prio, sx, sy) in enumerate(chunk):
                recs.append({
                    "x_u16": xq_np[i],
                    "p_u8": pq_np[i],
                    "stride": float(stride),
                    "ann": float(ann_np[i]),
                    "f1": float(f1_np[i]),
                    "seed_xy": (float(sx), float(sy)),
                    "seed_priority": float(prio),
                    "pass_id": int(pass_id),
                })
    return recs


def infer_well_fast_s2c(wid: str, img_p: Path, models: dict[str, Any], zone_str: str | None = None) -> tuple[str, int]:
    dev = models["device"]
    rgb, w, h, mode = load_rgb_safe(img_p)

    # 1. Fast 1-pass 5maps + DF1 (NO dead-code DF2!)
    maps = predict_5maps_1pass_fast(rgb, models["v1_net"], models["v2_net"], dev, batch_sz=8)
    df1_packs = run_denseflux_gpu_only(rgb, maps, models["df1_net"], dev)
    df1_tracks = decode_denseflux_packs_to_tracks(rgb, maps, df1_packs, enable_multi_thr=True, enable_twins=True)
    del df1_packs
    c10_tracks, ens_tracks = _extract_c4b_tracks_only(rgb, maps)
    del maps

    # 2. C1 candidate pool + frozen b11 C1 rankers (exact TAGS_S4)
    all_trs = union_tracks(df1_tracks, [], c10_tracks, ens_tracks, [])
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
    del df1_tracks, c10_tracks, ens_tracks, all_trs, wr_full, recs

    # 3. Window plan
    if zone_str is not None and str(zone_str).strip() and str(zone_str).strip() != "[]":
        from scripts.run_bakeoff import _parse_zone as _bb_parse_zone

        zone = _parse_zone(zone_str)
        z_arr = _bb_parse_zone(zone_str, w, h)
    else:
        zone = np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)
        z_arr = np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float32)

    plan = plan_scoring_windows(h, z_arr, window_h=1600, context=64)
    s2c_by_k: dict[int, Any] = {int(win.y_score0 // WINDOW): win for win in plan}

    # 4. Seed2Curve Pass 1 + Pass 2 sharing SINGLE `encode_image` + GPU soft-argmax
    s2c_clusters: dict[int, list] = {}
    s2c_seeds: dict[int, list] = {}
    with torch.inference_mode():
        for k, win in sorted(s2c_by_k.items()):
            crop = rgb[win.y_ctx0 : win.y_ctx1]
            pw = c1_wins.get(k)
            c1c = []
            if pw:
                keep = [c for c in pw["cands"] if c["rank_r2"] < NSEED_CANDS or c["a1_sel"]]
                c1c = [{"parts": c["parts"], "score": c["r2"]} for c in keep]
            p1_seeds = select_pass1_isolated_seeds(c1c, win_h=crop.shape[0], win_w=crop.shape[1], y_ctx0=win.y_ctx0, seeds_per_curve=2, max_seeds=48)
            ink_proxy = 1.0 - crop.mean(axis=2).astype(np.float32) / 255.0

            # Encode strip ONCE for both Pass 1 and Pass 2!
            x4 = build_4ch_window_input(crop)
            x_pad, oh, ow = pad_to_multiple(x4, multiple=32, pad_val=0.0)
            h2, w2 = oh // 2, ow // 2
            enc = None
            if p1_seeds:
                x_t = torch.from_numpy(x_pad).unsqueeze(0).to(dev, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    enc = models["s2c_net"].encode_image(x_t)
                del x_t
                p1_recs = _gpu_decode_seeds_fast(models["s2c_net"], enc, h2, w2, p1_seeds, pass_id=1, device=dev)
            else:
                p1_recs = []

            p2_seeds = select_pass2_residual_seeds(ink_proxy, p1_recs, mode=mode)
            if p2_seeds:
                if enc is None:
                    x_t = torch.from_numpy(x_pad).unsqueeze(0).to(dev, non_blocking=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        enc = models["s2c_net"].encode_image(x_t)
                    del x_t
                p2_recs = _gpu_decode_seeds_fast(models["s2c_net"], enc, h2, w2, p2_seeds, pass_id=2, device=dev)
            else:
                p2_recs = []
            del enc

            all_recs = p1_recs + p2_recs
            seeds_out = [
                (float(rec["seed_xy"][0]), float(rec["seed_xy"][1]), float(rec["ann"]), float(rec["f1"]), int(rec["pass_id"]))
                for rec in all_recs
            ]
            cl = greedy_medoid_cluster(all_recs)
            for c in cl:
                c.pop("parts", None)
                c["x_px"] = np.asarray(c["x_px"], dtype=np.float32)
                c["pres_prob"] = np.asarray(c["pres_prob"], dtype=np.float16)
            s2c_clusters[k] = cl
            s2c_seeds[k] = seeds_out

    # 5. Build hybrid pool in memory + run dPQ_blend_1p_BP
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
            crop_g = rgb[yctx0 : min(h, int(y1) + 64)].mean(axis=2).astype(np.float32)
            ink = 1.0 - crop_g / 255.0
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

    del rgb, s2c_clusters, s2c_seeds, c1_wins
    pool_prep = prep_pool_v2({"wid": wid, "mode": mode, "W": int(w), "H": int(h), "wins": wins_out}, keep_parts=True)
    by_win_parts: dict[int, list[list[np.ndarray]]] = {}
    sf_dpq = target_cfg("dPQ")["stop_floor"]
    cf = models["dpq_cfg"]
    fn = (lambda n, t=cf["tau"]: t) if cf["mode"] == "1p" else (lambda n, a=cf["tau0"], b=cf["tau1"]: a + b / (n + 1.0))

    for k, win in sorted(pool_prep["wins"].items()):
        if not win["cands"]:
            continue
        tr = TrajV2(win, models["dpq_pred"].predict, sf_dpq)
        S = tr.select(fn, bool(cf["bp"]), cf.get("tau_prune"))
        if S:
            by_win_parts[int(k)] = [win["cands"][i]["parts"] for i in S]

    del pool_prep
    gc.collect()
    if by_win_parts:
        curves, _ = p4b.pack_window_pieces_to_slots(by_win_parts, round_decimals=0)
        pj = p4b._format_curves_json(curves)
        n_c = len(curves)
    else:
        pj, n_c = "[]", 0
    assert isinstance(json.loads(pj), list)
    return pj, n_c


def infer_well_fast_s4(wid: str, img_p: Path, models: dict[str, Any]) -> tuple[str, int]:
    """Fast 1-pass 5maps + DF1 + Twins + C4b + S4 WindowRanker2Round (~0.802 PQ, ~3.5x faster than S2C)."""
    dev = models["device"]
    rgb, w, _h, _mode = load_rgb_safe(img_p)
    maps = predict_5maps_1pass_fast(rgb, models["v1_net"], models["v2_net"], dev, batch_sz=8)
    df1_packs = run_denseflux_gpu_only(rgb, maps, models["df1_net"], dev)
    df1_tracks = decode_denseflux_packs_to_tracks(rgb, maps, df1_packs, enable_multi_thr=True, enable_twins=True)
    del df1_packs
    c10_tracks, ens_tracks = _extract_c4b_tracks_only(rgb, maps)
    del maps, rgb
    all_trs = union_tracks(df1_tracks, [], c10_tracks, ens_tracks)
    records = _build_infer_records(all_trs, img_w=int(w), wid=wid, use_df_features=True)
    pj = _predict_pack_well_records(models["s4_ranker"], records, models["s4_cfg"], wid)
    del df1_tracks, c10_tracks, ens_tracks, all_trs, records
    gc.collect()
    arr = json.loads(pj)
    assert isinstance(arr, list)
    return pj, len(arr)


def build_upgraded_submission(out_name: str = "submission_upgraded_s2c_v3.csv.zip") -> dict[str, Any]:
    samp = pd.read_csv(SAMPLE_CSV, dtype={"id": str})
    ids = list(samp["id"].astype(str))
    preds = []
    n_s2c_full, n_s2c_fast, n_s4_fast, n_fallback, n_miss, n_valid, n_non_empty = 0, 0, 0, 0, 0, 0, 0
    counts = []
    for wid in ids:
        p1 = BEST_PRED_DIR / f"{wid}.json"
        p2 = S2C_FAST_DIR / f"{wid}.json"
        p2b = S4_FAST_DIR / f"{wid}.json"
        p3 = FALLBACK_FAST_DIR / f"{wid}.json"
        if p1.is_file():
            txt = p1.read_text(encoding="utf-8")
            n_s2c_full += 1
        elif p2.is_file():
            txt = p2.read_text(encoding="utf-8")
            n_s2c_fast += 1
        elif p2b.is_file():
            txt = p2b.read_text(encoding="utf-8")
            n_s4_fast += 1
        elif p3.is_file():
            txt = p3.read_text(encoding="utf-8")
            n_fallback += 1
        else:
            txt = "[]"
            n_miss += 1
        arr = json.loads(txt)
        if isinstance(arr, list):
            n_valid += 1
            counts.append(len(arr))
            if len(arr) > 0:
                n_non_empty += 1
        else:
            counts.append(0)
        preds.append(txt)

    sub_df = pd.DataFrame({"id": ids, "curves": preds})
    SUB_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_zip = SUB_OUT_DIR / out_name
    tmp_zip = out_zip.with_name(out_zip.name + f".tmp{os.getpid()}")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("submission.csv", sub_df.to_csv(index=False))
    os.replace(tmp_zip, out_zip)
    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()

    stats = {
        "path": str(out_zip),
        "rows": len(sub_df),
        "unique_ids": int(sub_df["id"].nunique()),
        "id_match_sample": list(sub_df["id"]) == ids,
        "n_s2c_full_355": n_s2c_full,
        "n_s2c_fast_upgraded": n_s2c_fast,
        "n_s4_fast_upgraded": n_s4_fast,
        "n_total_s2c": n_s2c_full + n_s2c_fast,
        "n_total_upgraded": n_s2c_full + n_s2c_fast + n_s4_fast,
        "n_fallback_c4b": n_fallback,
        "n_missing": n_miss,
        "valid_json": n_valid,
        "non_empty": n_non_empty,
        "min_curves": int(min(counts)),
        "med_curves": float(np.median(counts)),
        "max_curves": int(max(counts)),
        "testzip_ok": bad is None,
        "size_mb": round(out_zip.stat().st_size / (1024.0 ** 2), 2),
        "sha256": sha256_file(out_zip),
    }
    atomic_text(SUB_OUT_DIR / (out_name.replace(".csv.zip", "_manifest.json")), json.dumps(stats, indent=1))
    print(f"[UPGRADED SUBMISSION VERIFIED] {json.dumps(stats)}", flush=True)
    return stats


def run_smoke_dev280(models: dict[str, Any]) -> None:
    from scripts.train_denseflux_fusion_ranker import _load_fast_metric

    metric_mod = _load_fast_metric(str(DATA_ROOT))
    b12 = pd.read_csv(DATA_ROOT / "train_curves_b12.csv", dtype={"id": str})
    b12["Usage"] = "Public"
    _s80, _f200, dev280, _hold = p4b.split_b12_cohorts(b12, seed=SEED)
    rows_by_id = {str(r.id): r for r in dev280.itertuples(index=False)}
    # Test on f0380104 (RGB, 72.9 Mpx, known ref PQ = 0.9899) + 1 P + 1 1-bit
    pool_dir = Path("/mnt/e/rogii_cache/s2c_full_cache/dagger_v1/pool_v2/dev280")
    wids = ["f0380104"]
    for m_want in ("P", "1"):
        for p in sorted(pool_dir.glob("*.pkl")):
            d = pickle.loads(p.read_bytes())
            if d["mode"] == m_want and d["W"] <= 1700 and d["H"] <= 50000:
                wids.append(d["wid"])
                break
    t0 = time.time()
    tot_mpx = 0.0
    pqs = []
    for wid in wids:
        r = rows_by_id[wid]
        img_p = DATA_ROOT / "train_images_b12" / f"{wid}.tif"
        with Image.open(img_p) as im:
            w, h = im.size
            m = str(im.mode)
        tw = time.time()
        pj, nc = infer_well_fast_s2c(wid, img_p, models, zone_str=r.zone)
        dt = time.time() - tw
        mp = (w * h) / 1e6
        tot_mpx += mp
        sub_df = pd.DataFrame({"id": [wid], "curves": [pj]})
        sol_df = pd.DataFrame({"id": [wid], "curves": [r.curves], "zone": [r.zone]})
        pq = float(metric_mod.score(sol_df, sub_df, "id"))
        pqs.append(pq)
        print(f"  [smoke] {wid} mode={m:4s} {w}x{h} ({mp:.1f}Mpx) c={nc:2d} PQ={pq:.4f} in {dt:.1f}s ({mp/dt:.2f} Mpx/s)", flush=True)
    dt_all = time.time() - t0
    print(f"[smoke] mean_PQ={np.mean(pqs):.4f} total={tot_mpx:.1f}Mpx in {dt_all:.1f}s ({tot_mpx/dt_all:.2f} Mpx/s 1-proc)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "run", "merge"], required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--s2c-cutoff", type=int, default=330, help="Smallest N of 645 run Fast-S2C; rest run Fast-S4 first, then loop back to Fast-S2C")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-name", default="submission_upgraded_s2c_v3.csv.zip")
    a = ap.parse_args()

    if a.mode == "merge":
        build_upgraded_submission(a.out_name)
        return

    models = load_fast_s2c_models("cuda:0")
    if a.mode == "smoke":
        run_smoke_dev280(models)
        return

    S2C_FAST_DIR.mkdir(parents=True, exist_ok=True)
    S4_FAST_DIR.mkdir(parents=True, exist_ok=True)
    # Deterministic full list of 645 non-BEST_PRED_DIR wells sorted strictly SMALLEST-FIRST (SPT)
    all_rem = []
    for sub in ("test_images_01", "test_images_02"):
        for p in sorted((TEST_IMG_ROOT / sub).glob("*.tif*")):
            wid = p.stem
            if (BEST_PRED_DIR / f"{wid}.json").is_file():
                continue
            with Image.open(p) as im:
                w, h = im.size
                m = str(im.mode)
            all_rem.append((w * h, wid, p, int(w), int(h), m))
    all_rem.sort(key=lambda t: (t[0], t[1]))

    # Build 3-stage queue for this shard:
    #   Stage 1: global_i < s2c_cutoff -> Fast-S2C (highest quality ~0.851 on smallest 330 wells!)
    #   Stage 2: global_i >= s2c_cutoff -> Fast-S4 (~0.802 floor on all remaining 315 larger wells!)
    #   Stage 3: global_i >= s2c_cutoff -> bonus upgrade from Fast-S4 to Fast-S2C if time remains!
    stage_jobs: list[tuple[str, int, int, str, Path, int, int, str]] = []
    for gi, (area, wid, p, w, h, m) in enumerate(all_rem):
        if gi % a.num_shards != a.shard_idx:
            continue
        if gi < a.s2c_cutoff:
            if not (S2C_FAST_DIR / f"{wid}.json").is_file():
                stage_jobs.append(("s2c_s1", gi, area, wid, p, w, h, m))
    for gi, (area, wid, p, w, h, m) in enumerate(all_rem):
        if gi % a.num_shards != a.shard_idx:
            continue
        if gi >= a.s2c_cutoff:
            if not (S2C_FAST_DIR / f"{wid}.json").is_file() and not (S4_FAST_DIR / f"{wid}.json").is_file():
                stage_jobs.append(("s4_s2", gi, area, wid, p, w, h, m))
    for gi, (area, wid, p, w, h, m) in enumerate(all_rem):
        if gi % a.num_shards != a.shard_idx:
            continue
        if gi >= a.s2c_cutoff:
            if not (S2C_FAST_DIR / f"{wid}.json").is_file():
                stage_jobs.append(("s2c_bonus", gi, area, wid, p, w, h, m))

    if a.limit:
        stage_jobs = stage_jobs[: a.limit]
    print(
        f"[upgrader s{a.shard_idx}/{a.num_shards}] queued={len(stage_jobs)} jobs "
        f"(s1_s2c={sum(x[0]=='s2c_s1' for x in stage_jobs)}, s2_s4={sum(x[0]=='s4_s2' for x in stage_jobs)}, bonus_s2c={sum(x[0]=='s2c_bonus' for x in stage_jobs)})",
        flush=True,
    )

    t0 = time.time()
    done_mpx = 0.0
    for idx, (stg, gi, area, wid, img_p, w, h, m) in enumerate(stage_jobs, 1):
        if stg in ("s2c_s1", "s2c_bonus"):
            dst = S2C_FAST_DIR / f"{wid}.json"
            if dst.is_file():
                continue
            pj, nc = infer_well_fast_s2c(wid, img_p, models, zone_str=None)
        else:
            dst = S4_FAST_DIR / f"{wid}.json"
            if dst.is_file() or (S2C_FAST_DIR / f"{wid}.json").is_file():
                continue
            pj, nc = infer_well_fast_s4(wid, img_p, models)
        atomic_text(dst, pj)
        done_mpx += area / 1e6
        if idx <= 3 or idx % 10 == 0 or idx == len(stage_jobs):
            dt = time.time() - t0
            rate = done_mpx / max(1e-6, dt)
            print(
                f"[s{a.shard_idx}/{a.num_shards} {stg}] {idx}/{len(stage_jobs)} gi={gi} {wid}({m},{w}x{h},c={nc}) "
                f"el={dt/60:.1f}m rate={rate:.2f}Mpx/s RSS={peak_gb():.2f}G",
                flush=True,
            )


if __name__ == "__main__":
    main()
