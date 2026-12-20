"""Ultra-fast rescue finish for remaining ~645 test wells using 1-pass v2_wise50 (bf16, no flip TTA) + C4b.

Reuses all 355+ completed best-model predictions from /mnt/e/rogii_cache/test_pool_v2/preds/
and fills only missing wells into /mnt/e/rogii_cache/fast_preds_645/.
At the end, merges all 1,000 wells in sample_submission.csv order ->
  /mnt/e/rogii_submissions/submission_final_2000.csv.zip (fully validated + SHA-256).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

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
from src.curve_pq import WINDOW  # noqa: E402
from src.phase4_linker_ranker import extract_window_candidates, s5_chains_to_candidate_tracks  # noqa: E402

TEST_IMG_ROOT = Path("/mnt/e/rogii_test_images")
BEST_PRED_DIR = Path("/mnt/e/rogii_cache/test_pool_v2/preds")
FAST_PRED_DIR = Path("/mnt/e/rogii_cache/fast_preds_645")
SUB_OUT_DIR = Path("/mnt/e/rogii_submissions")
SUB_ZIP_PATH = SUB_OUT_DIR / "submission_final_2000.csv.zip"
W_V2 = Path("/mnt/e/rogii_cache/kaggle_staging_v1/convnext_tiny_v2_wise_ft_50.pt")
SAMPLE_CSV = TEST_IMG_ROOT / "sample_submission.csv"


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


def predict_v2_fast_1pass(img: np.ndarray, m2: Any, device: str, batch_sz: int = 8) -> dict[str, np.ndarray]:
    """Single-pass fp16 GPU-fused ConvNeXt-v2-wise50 inference with dynamic width padding (~23 Mpx/s)."""
    H, W, _ = img.shape
    gx_lut = np.rint(np.linspace(0.0, 255.0, max(2, W))).astype(np.uint8)
    ys = list(range(0, H, p4b.CORE_H))
    xs = list(range(0, W, p4b.CORE_W))
    all_tiles = [(yi, y, xi, x) for yi, y in enumerate(ys) for xi, x in enumerate(xs)]
    n_maps = 5  # v2_c10, ens_mix, valley_u8, mult2_u8, in_zone_u8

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

    # Dynamic padded width (multiple of 32) avoids padding narrow W=850 logs to 1792!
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
                o2_all = m2(t_in)[:, :5]

            for j, (yi, xi, y0, x0, hh, ww) in enumerate(meta):
                o2 = o2_all[j, :, :hh, :ww].float()
                l2_c10 = o2[0]
                l2_c15 = o2[1]
                ens_mix = 0.55 * l2_c15 + 0.45 * l2_c10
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


def decode_and_pack_c4b(wid: str, img: np.ndarray, maps: dict[str, np.ndarray], W: int) -> tuple[str, int]:
    v2_c10 = maps["v2_c10"]
    ens_mix = maps["ens_mix"]
    in_zone_u8 = maps["in_zone_u8"]
    mult2_u8 = maps["mult2_u8"]

    # High-precision C4b extraction (uses real in_zone + mult2 from v2_wise50)
    _, meta_c10 = p4b.extract_c4b_scored(
        v2_c10, image=img, valley_u8=None, in_zone_u8=in_zone_u8, mult2_u8=mult2_u8,
        hi_thr=0.60, lo_thr=0.36, valley_alpha=0.0, min_in_zone=0.0,
    )
    tracks = s5_chains_to_candidate_tracks(
        meta_c10["chains"], image=img, prob_u8=v2_c10, ens_prob_u8=ens_mix,
        in_zone_u8=in_zone_u8, mult2_u8=mult2_u8, has_inzone=True, min_track_len=80.0, source_tag="c4b_c10",
    )
    # Filter to likely in-zone real curves cleanly (matches P4B_5 operating point)
    by_win: dict[int, list[list[np.ndarray]]] = {}
    win_cands = extract_window_candidates(list(tracks), img_w=int(W), min_win_arc=50.0)
    for k, cands in sorted(win_cands.items()):
        keep = [c["parts"] for c in cands if float(c.get("in_zone_mean", 1.0)) >= 0.30]
        if not keep and cands:
            keep = [c["parts"] for c in cands if float(c.get("prob_mean", 0.0)) >= 0.55]
        if keep:
            by_win[int(k)] = keep
    if not by_win:
        return "[]", 0
    curves, _ = p4b.pack_window_pieces_to_slots(by_win, round_decimals=0)
    pj = p4b._format_curves_json(curves)
    return pj, len(curves)


def build_merged_submission() -> dict[str, Any]:
    samp = pd.read_csv(SAMPLE_CSV, dtype={"id": str})
    ids = list(samp["id"].astype(str))
    preds = []
    n_s2c = 0
    n_fast = 0
    n_miss = 0
    n_valid = 0
    n_non_empty = 0
    counts = []
    for wid in ids:
        p_best = BEST_PRED_DIR / f"{wid}.json"
        p_fast = FAST_PRED_DIR / f"{wid}.json"
        if p_best.is_file():
            txt = p_best.read_text(encoding="utf-8")
            n_s2c += 1
        elif p_fast.is_file():
            txt = p_fast.read_text(encoding="utf-8")
            n_fast += 1
        else:
            txt = "[]"
            n_miss += 1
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
    stats = {
        "path": str(SUB_ZIP_PATH),
        "rows": len(sub_df),
        "unique_ids": int(sub_df["id"].nunique()),
        "id_match_sample": list(sub_df["id"]) == ids,
        "n_s2c_dpq_v2": n_s2c,
        "n_v2_c4b_fast": n_fast,
        "n_missing": n_miss,
        "valid_json": n_valid,
        "non_empty": n_non_empty,
        "min_curves": int(min(counts)) if counts else 0,
        "med_curves": float(np.median(counts)) if counts else 0.0,
        "max_curves": int(max(counts)) if counts else 0,
        "testzip_ok": bad is None,
        "size_mb": round(SUB_ZIP_PATH.stat().st_size / (1024.0 ** 2), 2),
        "sha256": sha256_file(SUB_ZIP_PATH),
    }
    atomic_text(SUB_OUT_DIR / "submission_final_2000_manifest.json", json.dumps(stats, indent=1))
    print(f"[SUBMISSION VERIFIED] {json.dumps(stats)}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-sz", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args()

    if a.merge_only:
        build_merged_submission()
        return

    FAST_PRED_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    dev = "cuda:0"
    ck2 = torch.load(W_V2, map_location="cpu", weights_only=False)
    m2 = p4b.build_convnext_v2_unet(pretrained=False)
    m2.load_state_dict(ck2["model"] if isinstance(ck2, dict) and "model" in ck2 else ck2)
    m2 = m2.to(dev).eval()
    del ck2
    gc.collect()

    # Collect pending wells NOT in BEST_PRED_DIR and NOT in FAST_PRED_DIR
    pending = []
    for sub in ("test_images_01", "test_images_02"):
        for p in sorted((TEST_IMG_ROOT / sub).glob("*.tif*")):
            wid = p.stem
            if (BEST_PRED_DIR / f"{wid}.json").is_file() or (FAST_PRED_DIR / f"{wid}.json").is_file():
                continue
            with Image.open(p) as im:
                w, h = im.size
                m = str(im.mode)
            pending.append((wid, p, int(w), int(h), m))
    # Sort smallest-first so we immediately bank maximum wells, or largest-first? Default smallest-first is super steady
    pending.sort(key=lambda t: (t[2] * t[3], t[0]))
    if a.num_shards > 1:
        pending = [t for i, t in enumerate(pending) if i % a.num_shards == a.shard_idx]
    if a.limit:
        pending = pending[: a.limit]
    total_mpx = sum(t[2] * t[3] / 1e6 for t in pending)
    print(f"[fast s{a.shard_idx}/{a.num_shards}] pending={len(pending)} wells | total_mpx={total_mpx:.0f} | batch_sz={a.batch_sz}", flush=True)

    t0 = time.time()
    done_mpx = 0.0
    ex = ThreadPoolExecutor(max_workers=6)
    inflight: list[Any] = []

    def _finish_one(fut, wid: str, w: int, h: int, m: str, idx: int) -> None:
        pj, nc = fut.result()
        atomic_text(FAST_PRED_DIR / f"{wid}.json", pj)
        if idx <= 5 or idx % 25 == 0 or idx == len(pending):
            dt = time.time() - t0
            rate = done_mpx / max(1e-6, dt)
            rem_min = ((total_mpx - done_mpx) / max(1e-6, rate)) / 60.0
            print(
                f"[fast] {idx}/{len(pending)} last={wid}({m},{w}x{h},c={nc}) "
                f"elapsed={dt/60:.1f}m rate={rate:.1f}Mpx/s ETA={rem_min:.1f}m",
                flush=True,
            )

    def _decode_job(wid: str, rgb: np.ndarray, maps: dict[str, np.ndarray], w: int):
        res = decode_and_pack_c4b(wid, rgb, maps, w)
        del rgb, maps
        return res

    try:
        for idx, (wid, img_p, w, h, m) in enumerate(pending, 1):
            rgb, rw, rh, rmode = load_rgb_safe(img_p)
            maps = predict_v2_fast_1pass(rgb, m2, dev, batch_sz=a.batch_sz)
            done_mpx += (rw * rh) / 1e6
            if len(inflight) >= 6:
                f0, w0, rw0, rh0, rm0, i0 = inflight.pop(0)
                _finish_one(f0, w0, rw0, rh0, rm0, i0)
            inflight.append((ex.submit(_decode_job, wid, rgb, maps, rw), wid, rw, rh, rmode, idx))
            del rgb, maps
        for f0, w0, rw0, rh0, rm0, i0 in inflight:
            _finish_one(f0, w0, rw0, rh0, rm0, i0)
    finally:
        ex.shutdown(wait=True)

    print(f"[fast s{a.shard_idx}/{a.num_shards}] ALL {len(pending)} wells done in {(time.time()-t0)/60:.1f} min!", flush=True)
    if a.limit == 0 and not a.skip_merge:
        build_merged_submission()


if __name__ == "__main__":
    main()
