"""Standalone Curve-PQ & spurious/window evaluation on the fixed b11 window set.

Evaluates one or more Phase 5 checkpoints (e.g. `epoch_1.pt` and
`phase5_query_inst_ema.pt`) on the fixed 80-window `b11` manifest defined in
`DECISION_RULES.md` (`configs/b11_standalone_eval_windows.json`).

Uses the unmodified official `src/curve_pq.score_well(..., details=True)` to
compute exact per-window `(Curve-PQ, pairs, missed, spurious)` and applies the
`DECISION_RULES.md` thresholds:
  * `mean_pq >= 0.73`       -> `CONTINUE`
  * `0.65 <= mean_pq < 0.73` -> `AUX_STREAM_ONLY`
  * `mean_pq < 0.65`         -> `CONSIDER_STOP`
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.curve_pq import _parse_curves, score_well  # noqa: E402
from src.window_query_segmenter import (  # noqa: E402
    DEFAULT_ATTN_STRIDES,
    MASK_STRIDE,
    N_QUERIES,
    WINDOW_H,
    _normalize_metric_curves,
    build_phase5_input,
    build_window_query_segmenter,
    compute_frozen_v2_maps,
    decode_masks_to_curves,
    load_frozen_v2_model,
    local_zone_rects,
    localize_curves,
    plan_scoring_windows,
    rel_x_values,
    select_query_masks,
)

DEFAULT_MANIFEST = REPO_ROOT / "configs" / "b11_standalone_eval_windows.json"
CONTINUE_THRESHOLD = 0.73
AUX_THRESHOLD = 0.65


def standalone_decision(mean_pq: float) -> str:
    """Apply `DECISION_RULES.md` standalone `Curve-PQ` rule."""
    val = float(mean_pq)
    if val >= CONTINUE_THRESHOLD:
        return "CONTINUE"
    if val >= AUX_THRESHOLD:
        return "AUX_STREAM_ONLY"
    return "CONSIDER_STOP"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def score_window_detailed(
    gt_parts: Sequence[Any],
    pred_curves: Sequence[Any],
    height: int,
    width: int,
    zone: Any | None = None,
) -> tuple[float, int, int, int] | None:
    """Exact `(pq, pairs, missed, spurious)` for one window via unmodified `score_well`."""
    if zone is None:
        z = np.array([[0.0, 0.0, float(width), float(height)]], dtype=np.float64)
    else:
        z = np.asarray(zone, dtype=np.float64).reshape(-1, 4)
    res = score_well(
        _normalize_metric_curves(gt_parts),
        _normalize_metric_curves(pred_curves),
        z,
        details=True,
    )
    if res is None:
        return None
    pq, pairs, missed, spurious = res
    return (float(pq), int(pairs), int(missed), int(spurious))


def load_checkpoint_model(
    ckpt_path: str | Path,
    *,
    device: str,
    weights_key: str = "auto",
) -> tuple[Any, dict[str, Any]]:
    """Load either an EMA export (`phase5_query_inst_ema.pt`) or a training checkpoint (`epoch_1.pt`)."""
    import torch

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise ValueError(f"Unsupported checkpoint format: {ckpt_path}")

    if weights_key == "auto":
        chosen_key = "ema" if "ema" in ck and isinstance(ck["ema"], dict) else "model"
    else:
        chosen_key = weights_key
        if chosen_key not in ck:
            raise KeyError(f"Key '{chosen_key}' not in {ckpt_path} (available: {list(ck.keys())})")

    attn_strides = tuple(int(s) for s in ck.get("attn_strides", DEFAULT_ATTN_STRIDES))
    backbone = str(ck.get("backbone", "convnext_base.fb_in1k"))
    n_queries = int(ck.get("n_queries", N_QUERIES))
    model = build_window_query_segmenter(
        backbone=backbone,
        n_queries=n_queries,
        attn_strides=attn_strides,
        pretrained=False,
        grad_checkpointing=False,
    )
    model.load_state_dict(ck[chosen_key], strict=True)
    model = model.to(device).eval()
    meta = {
        "path": str(ckpt_path),
        "name": Path(ckpt_path).name,
        "sha256": sha256_file(ckpt_path),
        "weights_key": chosen_key,
        "backbone": backbone,
        "n_queries": n_queries,
        "attn_strides": list(attn_strides),
        "epoch": ck.get("epoch"),
        "global_step": ck.get("global_step"),
    }
    return model, meta


def _read_rgb_crop(path: str, y0: int, y1: int, width: int) -> np.ndarray:
    from scripts.train_phase5_query_inst import _read_rgb_crop as _fast_crop

    return _fast_crop(path, y0, y1, width)


def _summarize_window_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if r.get("pq") is not None]
    pqs = [float(r["pq"]) for r in valid]
    spurious = [int(r["spurious"]) for r in valid]
    missed = [int(r["missed"]) for r in valid]
    pairs = [int(r["pairs"]) for r in valid]
    n_pred = [int(r["n_pred"]) for r in valid]
    n_gt = [int(r["n_gt"]) for r in valid]
    mean_pq = float(np.mean(pqs)) if pqs else 0.0
    return {
        "n_windows": len(valid),
        "mean_pq": mean_pq,
        "median_pq": float(np.median(pqs)) if pqs else 0.0,
        "spurious_per_window": float(np.mean(spurious)) if spurious else 0.0,
        "missed_per_window": float(np.mean(missed)) if missed else 0.0,
        "pairs_per_window": float(np.mean(pairs)) if pairs else 0.0,
        "pred_per_window": float(np.mean(n_pred)) if n_pred else 0.0,
        "gt_per_window": float(np.mean(n_gt)) if n_gt else 0.0,
        "spurious_total": int(sum(spurious)),
        "missed_total": int(sum(missed)),
        "pairs_total": int(sum(pairs)),
        "decision": standalone_decision(mean_pq),
    }


def run_mock(out_json: str | Path | None = None) -> dict[str, Any]:
    """Fast CPU-only self-test verifying metric scoring and `DECISION_RULES.md` verdicts."""
    y = np.linspace(20.0, 1500.0, 300)
    gt = [[np.column_stack([200.0 + 30.0 * np.sin(y / 200.0), y])]]
    pred_good = [[np.column_stack([201.0 + 30.0 * np.sin(y / 200.0), y])]]
    pred_spurious = pred_good + [[np.column_stack([500.0 + np.zeros_like(y), y])]]

    r_good = score_window_detailed(gt, pred_good, 1600, 800)
    r_spur = score_window_detailed(gt, pred_spurious, 1600, 800)
    assert r_good is not None and r_spur is not None

    rep = {
        "mode": "mock",
        "thresholds": {"continue": CONTINUE_THRESHOLD, "aux_stream_only": AUX_THRESHOLD},
        "checkpoints": [
            {
                "meta": {"name": "mock_epoch_1.pt", "weights_key": "ema"},
                "summary": _summarize_window_rows(
                    [
                        {
                            "well_id": "mock_0",
                            "k": 0,
                            "pq": r_spur[0],
                            "pairs": r_spur[1],
                            "missed": r_spur[2],
                            "spurious": r_spur[3],
                            "n_pred": 2,
                            "n_gt": 1,
                        }
                    ]
                ),
            },
            {
                "meta": {"name": "mock_final_ema.pt", "weights_key": "model"},
                "summary": _summarize_window_rows(
                    [
                        {
                            "well_id": "mock_0",
                            "k": 0,
                            "pq": r_good[0],
                            "pairs": r_good[1],
                            "missed": r_good[2],
                            "spurious": r_good[3],
                            "n_pred": 1,
                            "n_gt": 1,
                        }
                    ]
                ),
            },
        ],
    }
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)
    return rep


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    t0 = time.time()
    manifest_p = Path(args.manifest)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    win_specs = list(manifest["windows"])
    if int(args.limit) > 0:
        win_specs = win_specs[: int(args.limit)]

    data_root = Path(args.data_root)
    b11_csv = data_root / "train_curves_b11.csv"
    b11_img = data_root / "train_images_b11"
    df11 = pd.read_csv(b11_csv, dtype={"id": str}).set_index("id")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    v2_model = load_frozen_v2_model(str(args.v2_weights), device=device)

    # Pre-compute RGB + frozen v2 maps once per window (cached on disk if --cache-dir given).
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    prepared: list[dict[str, Any]] = []
    for wi, spec in enumerate(win_specs):
        wid = str(spec["well_id"])
        row = df11.loc[wid]
        img_p = str(b11_img / f"{wid}.tif")
        width = int(spec["width"])
        height = int(spec["height"])
        zone = np.asarray(json.loads(row["zone"]), dtype=np.float64).reshape(-1, 4)
        wins = plan_scoring_windows(height, zone, window_h=WINDOW_H)
        win = next(w for w in wins if int(w.y_score0) == int(spec["y_score0"]))

        key = f"{wid}_{win.y_ctx0}_{win.y_ctx1}_{width}"
        rgb = None
        maps = None
        if cache_dir is not None:
            cp = cache_dir / f"{key}.npz"
            if cp.is_file():
                try:
                    with np.load(cp) as z:
                        rgb = z["rgb_u8"]
                        maps = z["maps_u8"].astype(np.float32) * (1.0 / 255.0)
                except (OSError, ValueError, KeyError):
                    cp.unlink(missing_ok=True)
        if rgb is None:
            rgb = _read_rgb_crop(img_p, win.y_ctx0, win.y_ctx1, width)
        rel_u8 = np.rint(rel_x_values(width) * 255.0).astype(np.uint8)
        if maps is None:
            maps = compute_frozen_v2_maps(v2_model, rgb, rel_u8, device)
            if cache_dir is not None:
                cp = cache_dir / f"{key}.npz"
                tmp = cp.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    maps_u8=np.rint(np.clip(maps, 0.0, 1.0) * 255.0).astype(np.uint8),
                    rgb_u8=rgb,
                )
                os.replace(tmp, cp)

        gt_parsed = _parse_curves(row["curves"], ValueError, wid)
        gt_local = localize_curves(gt_parsed, win.y_ctx0)
        zone_local = local_zone_rects(zone, win, width)
        prepared.append(
            {
                "well_id": wid,
                "k": int(spec["k"]),
                "y_score0": int(win.y_score0),
                "y_score1": int(win.y_score1),
                "height": int(win.height),
                "width": width,
                "rgb": rgb,
                "rel_u8": rel_u8,
                "maps": maps,
                "gt_local": gt_local,
                "zone_local": zone_local,
            }
        )
        if (wi + 1) % 20 == 0 or (wi + 1) == len(win_specs):
            print(f"[standalone prep] {wi + 1}/{len(win_specs)} windows ready", flush=True)

    # Offload v2 model before running Phase 5 checkpoints
    v2_model.to("cpu")
    del v2_model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    from scripts.train_phase5_query_inst import _bucket_hw

    ckpt_paths = list(args.checkpoints)
    results: list[dict[str, Any]] = []
    for ckpt_p in ckpt_paths:
        model, meta = load_checkpoint_model(ckpt_p, device=device, weights_key=args.weights_key)
        rows: list[dict[str, Any]] = []
        p_obj_vals: list[float] = []
        with torch.inference_mode():
            for item in prepared:
                x_np = build_phase5_input(item["rgb"], item["rel_u8"], item["maps"])
                bh, bw = _bucket_hw(item["height"], item["width"])
                x_pad = np.zeros((1, x_np.shape[0], bh, bw), dtype=np.float32)
                x_pad[0, :, : item["height"], : item["width"]] = x_np
                x_t = torch.from_numpy(x_pad).to(device=device, dtype=torch.float32)
                if use_bf16:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(x_t)
                else:
                    out = model(x_t)
                obj_probs = torch.sigmoid(out["objectness_logits"])[0].float().cpu().numpy()
                p_obj_vals.extend(obj_probs.tolist())

                sel_masks = select_query_masks(
                    out,
                    obj_thr=float(args.obj_thr),
                    mask_thr=float(args.mask_thr),
                    crop_hw=(item["height"], item["width"]),
                )
                pred_curves = decode_masks_to_curves(
                    sel_masks,
                    item["maps"][0],
                    mask_stride=MASK_STRIDE,
                    mask_thr=float(args.mask_thr),
                )
                scored = score_window_detailed(
                    item["gt_local"],
                    pred_curves,
                    item["height"],
                    item["width"],
                    zone=item["zone_local"] if item["zone_local"].size else None,
                )
                if scored is None:
                    rows.append(
                        {
                            "well_id": item["well_id"],
                            "k": item["k"],
                            "pq": None,
                            "pairs": 0,
                            "missed": 0,
                            "spurious": len(pred_curves),
                            "n_pred": len(pred_curves),
                            "n_gt": 0,
                        }
                    )
                else:
                    pq, pairs, missed, spurious = scored
                    rows.append(
                        {
                            "well_id": item["well_id"],
                            "k": item["k"],
                            "pq": pq,
                            "pairs": pairs,
                            "missed": missed,
                            "spurious": spurious,
                            "n_pred": pairs + spurious,
                            "n_gt": pairs + missed,
                        }
                    )
                del x_t, out
        summary = _summarize_window_rows(rows)
        summary["p_obj_mean"] = float(np.mean(p_obj_vals)) if p_obj_vals else 0.0
        summary["p_obj_max"] = float(np.max(p_obj_vals)) if p_obj_vals else 0.0
        print(
            f"[standalone] {meta['name']} ({meta['weights_key']}): "
            f"mean_pq={summary['mean_pq']:.4f} median_pq={summary['median_pq']:.4f} "
            f"spurious/win={summary['spurious_per_window']:.3f} missed/win={summary['missed_per_window']:.3f} "
            f"pred/win={summary['pred_per_window']:.2f} gt/win={summary['gt_per_window']:.2f} "
            f"-> {summary['decision']}",
            flush=True,
        )
        results.append({"meta": meta, "summary": summary, "windows": rows})
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()

    report = {
        "mode": "real",
        "manifest": str(manifest_p),
        "n_windows": len(prepared),
        "obj_thr": float(args.obj_thr),
        "mask_thr": float(args.mask_thr),
        "thresholds": {"continue": CONTINUE_THRESHOLD, "aux_stream_only": AUX_THRESHOLD},
        "checkpoints": results,
        "elapsed_s": round(time.time() - t0, 2),
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out_p)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Standalone b11 Curve-PQ & spurious/window eval for Phase 5")
    ap.add_argument("--data-root", default=os.path.expanduser("~/rogii_data"))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--v2-weights", default=os.path.expanduser("~/rogii_weights/convnext_tiny_v2_b01_b10_ema.pt"))
    ap.add_argument(
        "--checkpoints",
        nargs="+",
        default=[],
        help="One or more Phase 5 checkpoints (e.g. epoch_1.pt phase5_query_inst_ema.pt)",
    )
    ap.add_argument("--weights-key", choices=["auto", "ema", "model"], default="auto")
    ap.add_argument("--obj-thr", type=float, default=0.50)
    ap.add_argument("--mask-thr", type=float, default=0.45)
    ap.add_argument("--cache-dir", default="", help="Optional disk cache for window RGB+v2 maps (e.g. /mnt/e/rogii_cache/b11_standalone_v2)")
    ap.add_argument("--out-json", default="", help="Output JSON report path")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on windows for smoke test")
    ap.add_argument("--mock", action="store_true", help="CPU-only mock self-test")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mock:
        run_mock(args.out_json or None)
        return
    if not args.checkpoints:
        raise SystemExit("Pass --checkpoints <epoch_1.pt> <phase5_query_inst_ema.pt> (or --mock)")
    run_eval(args)


if __name__ == "__main__":
    main()
