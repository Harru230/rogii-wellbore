"""Gate-0 Benchmark (RAW vs EMA, ms/strip, W~1700 full-width vs W1024 free-overlap)
& Compact 1D Cache Builder for b11 + b12-dev280 (strictly skipping holdout135).

All outputs go to `/mnt/e/rogii_cache/s2c_full_cache/`.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

import numpy as np
import pandas as pd
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.run_bakeoff import _parse_zone, check_disk_guard  # noqa: E402
from scripts.train_seed2curve_full import Seed2CurveFullNet  # noqa: E402
from src.s2c_hybrid_pipeline import (  # noqa: E402
    decode_1d_local_softargmax,
    greedy_medoid_cluster,
    pack_compact_1d_curve,
    select_pass1_isolated_seeds,
    select_pass2_residual_seeds,
)
from src.seed2curve import build_4ch_window_input, pad_to_multiple  # noqa: E402
from src.window_query_segmenter import plan_scoring_windows  # noqa: E402


@torch.inference_mode()
def infer_strip_batched(
    model: Seed2CurveFullNet,
    rgb_strip: np.ndarray,
    seeds_xy: list[tuple[float, float, float]],
    *,
    pass_id: int,
    batch_seeds: int = 24,
    device: str = "cuda:0",
) -> list[dict[str, Any]]:
    """Run encoder ONCE per strip and decode seeds in batches of `batch_seeds`."""
    if not seeds_xy:
        return []
    x4 = build_4ch_window_input(rgb_strip)
    x_pad, oh, ow = pad_to_multiple(x4, multiple=32, pad_val=0.0)
    x_t = torch.from_numpy(x_pad).unsqueeze(0).to(device, non_blocking=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        enc = model.encode_image(x_t)

    h2, w2 = oh // 2, ow // 2
    recs: list[dict[str, Any]] = []
    # width-adaptive batch (wide strips blow up dec_c1 activations) + OOM backoff
    bs = max(1, min(batch_seeds, int(24 * 1700 / max(ow, 1700))))
    chunks: list[list] = []
    s0 = 0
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
        rx = out["row_x_logit"][:, :h2, :w2].float().cpu().numpy()
        rp = out["row_present_logit"][:, :h2].float().cpu().numpy()
        ann = torch.sigmoid(out["ann_logit"].float()).cpu().numpy()
        f1 = torch.sigmoid(out["f1_logit"].float()).cpu().numpy()
        del out
        for i, (prio, sx, sy) in enumerate(chunk):
            x_sub, p_prob, _ = decode_1d_local_softargmax(rx[i], rp[i], stride=2.0)
            recs.append(
                pack_compact_1d_curve(
                    x_sub,
                    p_prob,
                    ann=float(ann[i]),
                    f1=float(f1[i]),
                    seed_xy=(sx, sy),
                    seed_priority=float(prio),
                    pass_id=pass_id,
                    stride=2.0,
                )
            )
    return recs


def run_gate0_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """15-min Gate-0 benchmark: RAW vs EMA, ms/strip, 1000-well ETA, W~1700 full vs W1024."""
    from scripts.run_test_a_seed2curve import evaluate_test_a_dev280

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.ckpt_dir) / "last.pt"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)

    res: dict[str, Any] = {}
    for tag in ("raw", "ema"):
        sd = ck["model"] if tag == "raw" else ck["ema"]
        m = Seed2CurveFullNet(backbone=args.backbone, pretrained=False).to(args.device).eval()
        m.load_state_dict(sd, strict=False)
        t0 = time.time()
        ev = evaluate_test_a_dev280(
            m, args.data_root, Path(args.v1_cache_dir), Path(args.v2_dir), args.device, n_eval_wins=80
        )
        res[tag] = {"eval80": ev, "elapsed_s": round(time.time() - t0, 1)}

    # Speed benchmark on wide W~1700 strips: full-width vs W1024 free-overlap
    rng = np.random.default_rng(42)
    m = Seed2CurveFullNet(backbone=args.backbone, pretrained=False).to(args.device).eval()
    m.load_state_dict(ck["ema"], strict=False)
    dummy_wide = rng.integers(0, 255, size=(1728, 1700, 3), dtype=np.uint8)
    dummy_seeds = [(0.9, float(100 + i * 50), float(200 + i * 40)) for i in range(24)]
    # Warmup
    _ = infer_strip_batched(m, dummy_wide[:, :1024], dummy_seeds, pass_id=1, device=args.device)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(10):
        _ = infer_strip_batched(m, dummy_wide, dummy_seeds, pass_id=1, device=args.device)
    torch.cuda.synchronize()
    ms_full = (time.time() - t0) * 100.0

    t0 = time.time()
    for _ in range(10):
        _ = infer_strip_batched(m, dummy_wide[:, :1024], dummy_seeds, pass_id=1, device=args.device)
        _ = infer_strip_batched(m, dummy_wide[:, 1700 - 1024 :], dummy_seeds, pass_id=1, device=args.device)
    torch.cuda.synchronize()
    ms_ov = (time.time() - t0) * 100.0

    res["wide_1700_bench"] = {
        "ms_full_width": round(ms_full, 1),
        "ms_w1024_free_overlap": round(ms_ov, 1),
        "est_1000_wells_hours_full": round((ms_full / 1000.0) * 28.0 * 1000.0 / 3600.0, 2),
        "est_1000_wells_hours_w1024": round((ms_ov / 1000.0) * 28.0 * 1000.0 / 3600.0, 2),
    }
    raw_u = float(res["raw"]["eval80"].get("union_c1_plus_s2c_oracle_gt6", 0.0))
    ema_u = float(res["ema"]["eval80"].get("union_c1_plus_s2c_oracle_gt6", 0.0))
    winner_ckpt = "raw" if raw_u > ema_u + 1e-4 else "ema"
    # Safe tie-break: W1024_free_overlap unless full_width is faster/<=10h
    winner_wide = (
        "full_width"
        if (res["wide_1700_bench"]["est_1000_wells_hours_full"] <= 10.0 and ms_full < ms_ov)
        else "W1024_free_overlap"
    )
    res["selected"] = {"ckpt_key": winner_ckpt, "wide_mode": winner_wide}
    (out_dir / "gate0_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Gate-0 saved -> {out_dir / 'gate0_report.json'} (selected={res['selected']})", flush=True)
    return res


def cache_cohort_compact_1d(args: argparse.Namespace) -> None:
    """Cache compact 1D predictions for b11 + b12-dev280 (holdout135 strictly skipped)."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_disk_guard(min_free_gb=float(args.min_free_gb))

    import gc

    gate0_p = out_dir / "gate0_report.json"
    ckpt_key = "ema"
    wide_mode = "W1024_free_overlap"
    if gate0_p.is_file():
        g0 = json.loads(gate0_p.read_text(encoding="utf-8"))
        sel = g0.get("selected", {})
        ckpt_key = str(sel.get("ckpt_key", "ema"))
        wide_mode = str(sel.get("wide_mode", "W1024_free_overlap"))
    print(f"Cache using Gate-0 config: ckpt_key={ckpt_key}, wide_mode={wide_mode}", flush=True)

    ckpt_p = Path(args.ckpt_dir) / ("best_ema.pt" if (ckpt_key == "ema" and (Path(args.ckpt_dir) / "best_ema.pt").is_file()) else "last.pt")
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model = Seed2CurveFullNet(backbone=args.backbone, pretrained=False).to(args.device).eval()
    sd_key = "model" if (ckpt_key == "raw" and "model" in ck) else "ema"
    model.load_state_dict(ck.get(sd_key, ck), strict=False)
    del ck
    gc.collect()

    b11_df = pd.read_csv(Path(args.data_root) / "train_curves_b11.csv", dtype={"id": str})
    b12_df = pd.read_csv(Path(args.data_root) / "train_curves_b12.csv", dtype={"id": str})
    from scripts.train_denseflux_fusion_ranker import SEED
    _s80, _f200, dev280, holdout135 = p4b.split_b12_cohorts(b12_df, seed=SEED)
    assert set(dev280["id"]).isdisjoint(set(holdout135["id"])), "holdout135 leak!"

    c1_b11 = pickle.loads((Path(args.v2_dir) / "c1_b11_preds_cache.pkl").read_bytes()) if (Path(args.v2_dir) / "c1_b11_preds_cache.pkl").is_file() else {}
    c1_dev = pickle.loads((Path(args.v2_dir) / "c1_dev280_preds_cache.pkl").read_bytes()) if (Path(args.v2_dir) / "c1_dev280_preds_cache.pkl").is_file() else {}

    # Cache dev280 first, then b11 (strictly 1 well at a time, gc.collect() per well)
    tasks = [("dev280", dev280, Path(args.data_root) / "train_images_b12", c1_dev),
             ("b11", b11_df, Path(args.data_root) / "train_images_b11", c1_b11)]

    for cname, df, img_dir, c1_map in tasks:
        cdir = out_dir / cname
        cdir.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(df.itertuples(index=False)):
            wid = str(r.id)
            dst = cdir / f"{wid}.pkl"
            if dst.is_file():
                continue
            img_p = img_dir / f"{wid}.tif"
            if not img_p.is_file():
                continue
            with Image.open(img_p) as im:
                w, h = im.size
                mode = str(im.mode)
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            z_arr = _parse_zone(r.zone, w, h)
            wins = plan_scoring_windows(h, z_arr, window_h=1600, context=64)
            c1_well = c1_map.get(wid, {})
            win_out: dict[int, list[dict[str, Any]]] = {}

            for wi, win in enumerate(wins):
                crop = rgb[win.y_ctx0 : win.y_ctx1]
                # Full-width if w <= 1280, else free-overlap W1024 strips
                strips = [(0, crop)] if (w <= 1280 or wide_mode == "full_width") else [(0, crop[:, :1024]), (w - 1024, crop[:, w - 1024 :])]
                c1_cands = c1_well.get(wi, [])
                all_recs: list[dict[str, Any]] = []
                for x0, st_rgb in strips:
                    sh, sw = st_rgb.shape[:2]
                    # Shift C1 candidates to strip local coords
                    local_c1 = []
                    for c in c1_cands:
                        pts = [np.asarray(p) - np.array([float(x0), 0.0]) for p in c.get("parts", [])]
                        local_c1.append({**c, "parts": pts})
                    p1_seeds = select_pass1_isolated_seeds(local_c1, win_h=sh, win_w=sw, y_ctx0=win.y_ctx0)
                    p1_recs = infer_strip_batched(model, st_rgb, p1_seeds, pass_id=1, device=args.device)
                    # Pass 2 residual ink using grayscale fallback if v2_c10 map not loaded
                    ink_proxy = 1.0 - st_rgb.mean(axis=2).astype(np.float32) / 255.0
                    p2_seeds = select_pass2_residual_seeds(ink_proxy, p1_recs, mode=mode)
                    p2_recs = infer_strip_batched(model, st_rgb, p2_seeds, pass_id=2, device=args.device)
                    for rec in p1_recs + p2_recs:
                        rec["x_u16"] = np.clip(rec["x_u16"].astype(np.int32) + int(x0 * 8), 0, 65535).astype(np.uint16)
                        all_recs.append(rec)
                win_out[wi] = greedy_medoid_cluster(all_recs)

            tmp = cdir / f"{wid}.pkl.tmp"
            tmp.write_bytes(pickle.dumps(win_out, protocol=pickle.HIGHEST_PROTOCOL))
            os.replace(tmp, dst)
            del rgb, win_out
            gc.collect()
            if (i + 1) % 25 == 0:
                check_disk_guard(min_free_gb=float(args.min_free_gb))
                print(f"[{cname}] cached {i+1}/{len(df)} wells", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/home/adamp/rogii_data")
    ap.add_argument("--v1-cache-dir", default="/mnt/e/rogii_cache/df_fusion_v1")
    ap.add_argument("--v2-dir", default="/mnt/e/rogii_cache/df_fusion_v2")
    ap.add_argument("--ckpt-dir", default="/mnt/e/rogii_cache/seed2curve_full")
    ap.add_argument("--out-dir", default="/mnt/e/rogii_cache/s2c_full_cache")
    ap.add_argument("--backbone", default="convnext_small.fb_in1k")
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--gate0", action="store_true")
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.65, 0)
    if args.gate0:
        run_gate0_benchmark(args)
    if args.cache:
        cache_cohort_compact_1d(args)


if __name__ == "__main__":
    main()
