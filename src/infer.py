"""Tiled multi-GPU inference, `[b12-oof]` evaluation, and validated `submission.csv.zip` writer."""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import curve_pq
from src.dataset import find_data_path
from src.tracker import curves_from_mask_v2

Image.MAX_IMAGE_PIXELS = None


def _cpu_trace_worker(args):
    img_path, npz_path, thresh, junc_thresh = args
    try:
        image = np.asarray(Image.open(img_path).convert("RGB"))
        data = np.load(npz_path)
        prob = data["prob"]
        junc = data["junc"]
        os.remove(npz_path)
        curves = curves_from_mask_v2(
            mask=(prob >= int(thresh * 255)),
            image=image,
            junction_mask=(junc >= int(junc_thresh * 255)),
        )
        return json.dumps(curves, separators=(",", ":"))
    except Exception as exc:
        print(f"WARN: Failed well {img_path}: {exc} -> writing []")
        return "[]"


def validate_submission_df(sub: pd.DataFrame, sample: pd.DataFrame) -> None:
    """Strict pre-upload check against all 5 competition submission limits."""
    if list(sub.columns) != ["id", "curves"]:
        raise ValueError(f"Expected columns ['id', 'curves'], got {list(sub.columns)}")
    if len(sub) != len(sample) or (sub["id"].values != sample["id"].values).any():
        raise ValueError("Submission IDs do not match sample_submission.csv 1-to-1")
    for row in sub.itertuples(index=False):
        # `_parse_curves` with `ParticipantVisibleError` validates JSON, <=300 curves, <=5M pts, <=1M coord, <=2M length
        curve_pq._parse_curves(row.curves, curve_pq.ParticipantVisibleError, f"well {row.id}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Path to trained .pt checkpoint")
    ap.add_argument("--arch", default=None, help="Override model architecture if not stored in checkpoint")
    ap.add_argument("--mode", choices=["val", "submit", "both"], default="both")
    ap.add_argument("--val-limit", type=int, default=60, help="Wells of b12 for validation (0 = all b12)")
    ap.add_argument("--test-limit", type=int, default=0, help="Limit test wells for smoke test (0 = all 1000)")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--thresh", type=float, default=0.25)
    ap.add_argument("--junc-thresh", type=float, default=0.35)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="submission.csv.zip")
    args = ap.parse_args()

    # Fork worker pool BEFORE touching CUDA (AGENTS.md gotcha #2)
    pool = Pool(min(args.workers, os.cpu_count() or 1))

    import torch
    from src.model import build_model

    dev0 = "cuda:0" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.weights, map_location=dev0)
    arch = args.arch or ckpt.get("arch", "resunet")
    net = build_model(arch, pretrained=False).to(dev0)
    net.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    net.eval()  # AGENTS.md gotcha #1: forgetting eval() halves score!
    assert not net.training, "Model MUST be in eval() mode!"

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    nets = [copy.deepcopy(net).to(d).eval() for d in devices]
    amp_dtype = torch.bfloat16 if (dev0 != "cpu" and torch.cuda.is_bf16_supported()) else torch.float16
    gpu_execs = [ThreadPoolExecutor(max_workers=1) for _ in devices]
    os.makedirs("/tmp/rogii_prob", exist_ok=True)

    @torch.no_grad()
    def predict_well_gpu(img_path: str, gpu_idx: int) -> str:
        d, m = devices[gpu_idx], nets[gpu_idx]
        assert not m.training
        image = np.asarray(Image.open(img_path).convert("RGB"))
        H, W, _ = image.shape
        prob_out = np.zeros((H, W), dtype=np.uint8)
        junc_out = np.zeros((H, W), dtype=np.uint8)
        side = args.tile + 2 * args.overlap
        tiles = [(y, x) for y in range(0, H, args.tile) for x in range(0, W, args.tile)]

        for b in range(0, len(tiles), 4):
            sel = tiles[b:b + 4]
            batch = np.full((len(sel), side, side, 3), 255, dtype=np.uint8)
            origins = []
            for j, (y, x) in enumerate(sel):
                y0, x0 = max(0, y - args.overlap), max(0, x - args.overlap)
                crop = image[y0:min(H, y + args.tile + args.overlap), x0:min(W, x + args.tile + args.overlap)]
                batch[j, :crop.shape[0], :crop.shape[1]] = crop
                origins.append((y - y0, x - x0))
            t = torch.from_numpy(batch).to(d).permute(0, 3, 1, 2).float() / 255.0
            with torch.autocast("cuda", dtype=amp_dtype, enabled=(d != "cpu")):
                logits = m(t).float()
                p_c = (torch.sigmoid(logits[:, 0]) * 255.0).round().byte().cpu().numpy()
                p_j = (torch.sigmoid(logits[:, 1]) * 255.0).round().byte().cpu().numpy()
            for j, (y, x) in enumerate(sel):
                hh, ww = min(args.tile, H - y), min(args.tile, W - x)
                oy, ox = origins[j]
                prob_out[y:y + hh, x:x + ww] = p_c[j, oy:oy + hh, ox:ox + ww]
                junc_out[y:y + hh, x:x + ww] = p_j[j, oy:oy + hh, ox:ox + ww]

        npz_path = f"/tmp/rogii_prob/{Path(img_path).stem}.npz"
        np.savez(npz_path, prob=prob_out, junc=junc_out)
        return npz_path

    def trace_paths(paths: list[str]) -> list[str]:
        out, waiting = {}, []
        chunk_sz = max(4, len(devices) * args.workers * 2)
        for c0 in range(0, len(paths), chunk_sz):
            chunk = paths[c0:c0 + chunk_sz]
            futs = [gpu_execs[i % len(devices)].submit(predict_well_gpu, p, i % len(devices)) for i, p in enumerate(chunk)]
            for p_prev, r_prev in waiting:
                out[p_prev] = r_prev.get()
            waiting = [
                (p_cur, pool.apply_async(_cpu_trace_worker, ((p_cur, f.result(), args.thresh, args.junc_thresh),)))
                for p_cur, f in zip(chunk, futs)
            ]
            print(f"  traced {c0 + len(chunk)} / {len(paths)}", flush=True)
        for p_prev, r_prev in waiting:
            out[p_prev] = r_prev.get()
        return [out[p] for p in paths]

    if args.mode in ("val", "both"):
        val_csv = find_data_path("train_curves_b12.csv")
        val_img_dir = find_data_path("train_images_b12")
        val_df = pd.read_csv(val_csv, dtype={"id": str})
        if args.val_limit and len(val_df) > args.val_limit:
            val_df = val_df.sample(args.val_limit, random_state=0).reset_index(drop=True)
        val_df["Usage"] = "Public"
        t0 = time.time()
        val_paths = [os.path.join(val_img_dir, f"{i}.tif") for i in val_df["id"]]
        sub_val = pd.DataFrame({"id": val_df["id"], "curves": trace_paths(val_paths)})
        det = curve_pq.score_summary(val_df, sub_val, "id")
        print(
            f"[b12-oof] (file=train_curves_b12.csv, n={len(val_df)}, {time.time() - t0:.1f}s) "
            f"key=curve_pq: {det['curve_pq']:.4f} | pairs/win={det['pairs_per_win']:.2f} "
            f"| missed/win={det['missed_per_win']:.2f} | spurious/win={det['spurious_per_win']:.2f}"
        )

    if args.mode in ("submit", "both"):
        sample_path = find_data_path("sample_submission.csv")
        sample = pd.read_csv(sample_path, dtype={"id": str})
        test_dirs = [find_data_path("test_images_01"), find_data_path("test_images_02")]
        test_paths = sorted(
            os.path.join(d, f) for d in test_dirs for f in os.listdir(d) if f.endswith(".tif")
        )
        if args.test_limit:
            test_paths = test_paths[:args.test_limit]
        t0 = time.time()
        pred_map = dict(zip([Path(p).stem for p in test_paths], trace_paths(test_paths)))
        # Failed or skipped wells MUST still be written as "[]" (AGENTS.md gotcha #3)
        sub = pd.DataFrame({"id": sample["id"], "curves": [pred_map.get(i, "[]") for i in sample["id"]]})
        validate_submission_df(sub, sample)
        with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("submission.csv", sub.to_csv(index=False))
        print(f"Wrote validated {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB, {len(sub)} wells in {time.time() - t0:.1f}s)")

    pool.close()
    pool.join()


if __name__ == "__main__":
    main()
