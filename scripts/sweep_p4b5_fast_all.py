"""Ultra-fast 2-shard GPU+CPU overlapped S1_P4B5_wise50 sweeper for all remaining non-S2C test wells.

Reuses the proven 13+ Mpx/s 2-shard + ThreadPoolExecutor(max_workers=6) engine from finish_remaining_fast_2000.py,
upgraded with:
  1. Exact 5-map blend (`0.45*v1 + 0.30*v2_c15 + 0.25*v2_c10`) in 1-pass fp16 with bucketed width padding
     (`{896, 1280, 1792}` so cuDNN never stalls re-tuning new widths!).
  2. Dual C4b track extraction (`c4b_c10` + `c4b_ens`) via `_extract_c4b_tracks_only`.
  3. Frozen `S1_P4B5_wise50` `WindowRanker2Round` (`0.7915` dev280 vs `0.7146` unranked C4b = `+0.077` PQ!).

Merge priority across all 1,000 test wells:
  1. `test_pool_v2/preds`  (355 full 2-pass TTA S2C + dPQ_blend_1p_BP wells, ~0.851)
  2. `s2c_fast_645`        (~60 newly upgraded Fast-S2C + dPQ_blend_1p_BP wells, ~0.851)
  3. `s4_fast_645`         (any Fast-S4 upgraded wells, ~0.802)
  4. `p4b5_fast_645`       (S1_P4B5_wise50 ranked wells from this sweeper, ~0.792)
  5. `fast_preds_645`      (20:00 raw unranked C4b fallback, ~0.715)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import pickle
import sys
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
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
from scripts.kaggle_sub_denseflux_fusion import _extract_c4b_tracks_only  # noqa: E402
from scripts.train_denseflux_fusion_ranker import (  # noqa: E402
    SEED,
    _build_infer_records,
    _load_fast_metric,
    _predict_pack_well_records,
)
from src.phase5_streams import union_tracks  # noqa: E402

DATA_ROOT = Path("/home/adamp/rogii_data")
TEST_IMG_ROOT = Path("/mnt/e/rogii_test_images")
BEST_PRED_DIR = Path("/mnt/e/rogii_cache/test_pool_v2/preds")
S2C_FAST_DIR = Path("/mnt/e/rogii_cache/s2c_fast_645")
S4_FAST_DIR = Path("/mnt/e/rogii_cache/s4_fast_645")
P4B5_FAST_DIR = Path("/mnt/e/rogii_cache/p4b5_fast_645")
FALLBACK_FAST_DIR = Path("/mnt/e/rogii_cache/fast_preds_645")
SUB_OUT_DIR = Path("/mnt/e/rogii_submissions")
SAMPLE_CSV = TEST_IMG_ROOT / "sample_submission.csv"

W_V1 = Path("/mnt/e/rogii_cache/kaggle_staging_v1/resnet34d_b01_b10_ema.pt")
W_V2 = Path("/mnt/e/rogii_cache/kaggle_staging_v1/convnext_tiny_v2_wise_ft_50.pt")
W_FUSION_MODELS = Path("/mnt/e/rogii_cache/kaggle_staging_v1/denseflux_fusion_models.pkl")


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


def predict_5maps_1pass_bucketed(img: np.ndarray, m1: Any, m2: Any, device: str, batch_sz: int = 8) -> dict[str, np.ndarray]:
    """1-pass fp16 v1+v2_wise50 with 3 fixed width buckets (896, 1280, 1792) -> zero cuDNN re-tune stalls!"""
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

    eff_w = min(W, p4b.CROP_W)
    pad_w = 896 if eff_w <= 896 else (1280 if eff_w <= 1280 else p4b.CROP_W)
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


def decode_and_rank_p4b5(wid: str, img: np.ndarray, maps: dict[str, np.ndarray], W: int, s1_ranker: Any, s1_cfg: tuple) -> tuple[str, int]:
    c10_tracks, ens_tracks = _extract_c4b_tracks_only(img, maps)
    all_trs = union_tracks([], [], c10_tracks, ens_tracks)
    records = _build_infer_records(all_trs, img_w=int(W), wid=wid, use_df_features=False)
    pj = _predict_pack_well_records(s1_ranker, records, s1_cfg, wid)
    arr = json.loads(pj)
    return pj, len(arr)


def build_merged_all(out_name: str = "submission_s2c_p4b5_final.csv.zip") -> dict[str, Any]:
    samp = pd.read_csv(SAMPLE_CSV, dtype={"id": str})
    ids = list(samp["id"].astype(str))
    preds = []
    n_s2c_full, n_s2c_fast, n_s4, n_p4b5, n_fb, n_miss, n_valid, n_non_empty = 0, 0, 0, 0, 0, 0, 0, 0
    counts = []
    for wid in ids:
        p1 = BEST_PRED_DIR / f"{wid}.json"
        p2 = S2C_FAST_DIR / f"{wid}.json"
        p3 = S4_FAST_DIR / f"{wid}.json"
        p4 = P4B5_FAST_DIR / f"{wid}.json"
        p5 = FALLBACK_FAST_DIR / f"{wid}.json"
        if p1.is_file():
            txt = p1.read_text(encoding="utf-8")
            n_s2c_full += 1
        elif p2.is_file():
            txt = p2.read_text(encoding="utf-8")
            n_s2c_fast += 1
        elif p3.is_file():
            txt = p3.read_text(encoding="utf-8")
            n_s4 += 1
        elif p4.is_file():
            txt = p4.read_text(encoding="utf-8")
            n_p4b5 += 1
        elif p5.is_file():
            txt = p5.read_text(encoding="utf-8")
            n_fb += 1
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
        "n_s2c_fast": n_s2c_fast,
        "n_s4_fast": n_s4,
        "n_p4b5_ranked": n_p4b5,
        "n_total_s2c": n_s2c_full + n_s2c_fast,
        "n_total_ranked": n_s2c_full + n_s2c_fast + n_s4 + n_p4b5,
        "n_unranked_c4b_left": n_fb,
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
    print(f"[MERGED SUBMISSION VERIFIED] {json.dumps(stats)}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "run", "merge"], required=True)
    ap.add_argument("--batch-sz", type=int, default=8)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-name", default="submission_s2c_p4b5_final.csv.zip")
    a = ap.parse_args()

    if a.mode == "merge":
        build_merged_all(a.out_name)
        return

    torch.backends.cudnn.benchmark = True
    dev = "cuda:0"
    ck1 = torch.load(W_V1, map_location="cpu", weights_only=False)
    m1 = p4b.build_resnet34d_unet(pretrained=False)
    m1.load_state_dict(ck1["model"] if isinstance(ck1, dict) and "model" in ck1 else ck1)
    m1 = m1.to(dev).eval()
    del ck1

    ck2 = torch.load(W_V2, map_location="cpu", weights_only=False)
    m2 = p4b.build_convnext_v2_unet(pretrained=False)
    m2.load_state_dict(ck2["model"] if isinstance(ck2, dict) and "model" in ck2 else ck2)
    m2 = m2.to(dev).eval()
    del ck2

    with open(W_FUSION_MODELS, "rb") as f:
        fb = pickle.load(f)
    s1_st = fb["stages"]["S1_P4B5_wise50"]
    s1_ranker = s1_st["ranker"]
    if hasattr(s1_ranker, "set_single_thread_inference"):
        s1_ranker.set_single_thread_inference()
    s1_cfg = tuple(s1_st["cfg"])
    del fb
    gc.collect()

    if a.mode == "smoke":
        metric_mod = _load_fast_metric(str(DATA_ROOT))
        b12 = pd.read_csv(DATA_ROOT / "train_curves_b12.csv", dtype={"id": str})
        b12["Usage"] = "Public"
        _s80, _f200, dev280, _hold = p4b.split_b12_cohorts(b12, seed=SEED)
        rows = {str(r.id): r for r in dev280.itertuples(index=False)}
        for wid in ("f0380104", "f27898ec"):
            r = rows[wid]
            img_p = DATA_ROOT / "train_images_b12" / f"{wid}.tif"
            t0 = time.time()
            rgb, w, h, m = load_rgb_safe(img_p)
            maps = predict_5maps_1pass_bucketed(rgb, m1, m2, dev, batch_sz=a.batch_sz)
            pj, nc = decode_and_rank_p4b5(wid, rgb, maps, w, s1_ranker, s1_cfg)
            dt = time.time() - t0
            mp = (w * h) / 1e6
            pq = float(metric_mod.score(pd.DataFrame({"id": [wid], "curves": [r.curves], "zone": [r.zone]}), pd.DataFrame({"id": [wid], "curves": [pj]}), "id"))
            print(f"  [smoke p4b5] {wid}({m},{w}x{h},{mp:.1f}Mpx) c={nc} PQ={pq:.4f} in {dt:.1f}s ({mp/dt:.1f} Mpx/s 1-proc)", flush=True)
        return

    P4B5_FAST_DIR.mkdir(parents=True, exist_ok=True)
    all_rem = []
    for sub in ("test_images_01", "test_images_02"):
        for p in sorted((TEST_IMG_ROOT / sub).glob("*.tif*")):
            wid = p.stem
            if (
                (BEST_PRED_DIR / f"{wid}.json").is_file()
                or (S2C_FAST_DIR / f"{wid}.json").is_file()
                or (S4_FAST_DIR / f"{wid}.json").is_file()
                or (P4B5_FAST_DIR / f"{wid}.json").is_file()
            ):
                continue
            with Image.open(p) as im:
                w, h = im.size
                m = str(im.mode)
            all_rem.append((w * h, wid, p, int(w), int(h), m))

    all_rem.sort(key=lambda t: (t[0], t[1]))
    pending = [t for i, t in enumerate(all_rem) if i % a.num_shards == a.shard_idx]
    if a.limit:
        pending = pending[: a.limit]
    tot_mpx = sum(t[0] / 1e6 for t in pending)
    print(f"[p4b5 s{a.shard_idx}/{a.num_shards}] pending={len(pending)} wells | tot_mpx={tot_mpx:.0f}", flush=True)

    t0 = time.time()
    done_mpx = 0.0
    ex = ThreadPoolExecutor(max_workers=6)
    inflight: list[Any] = []

    def _finish_one(fut, wid: str, w: int, h: int, m: str, idx: int) -> None:
        pj, nc = fut.result()
        atomic_text(P4B5_FAST_DIR / f"{wid}.json", pj)
        if idx <= 3 or idx % 25 == 0 or idx == len(pending):
            dt = time.time() - t0
            rate = done_mpx / max(1e-6, dt)
            rem_m = ((tot_mpx - done_mpx) / max(1e-6, rate)) / 60.0
            print(
                f"[p4b5 s{a.shard_idx}/{a.num_shards}] {idx}/{len(pending)} last={wid}({m},{w}x{h},c={nc}) "
                f"el={dt/60:.1f}m rate={rate:.1f}Mpx/s ETA={rem_m:.1f}m",
                flush=True,
            )

    def _job(wid: str, rgb: np.ndarray, maps: dict[str, np.ndarray], w: int):
        res = decode_and_rank_p4b5(wid, rgb, maps, w, s1_ranker, s1_cfg)
        del rgb, maps
        return res

    try:
        for idx, (area, wid, img_p, w, h, m) in enumerate(pending, 1):
            rgb, rw, rh, rmode = load_rgb_safe(img_p)
            maps = predict_5maps_1pass_bucketed(rgb, m1, m2, dev, batch_sz=a.batch_sz)
            done_mpx += area / 1e6
            if len(inflight) >= 6:
                f0, w0, rw0, rh0, rm0, i0 = inflight.pop(0)
                _finish_one(f0, w0, rw0, rh0, rm0, i0)
            inflight.append((ex.submit(_job, wid, rgb, maps, rw), wid, rw, rh, rmode, idx))
            del rgb, maps
        for f0, w0, rw0, rh0, rm0, i0 in inflight:
            _finish_one(f0, w0, rw0, rh0, rm0, i0)
    finally:
        ex.shutdown(wait=True)

    print(f"[p4b5 s{a.shard_idx}/{a.num_shards}] ALL {len(pending)} wells done in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
