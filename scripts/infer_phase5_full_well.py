"""Phase 5 full-well inference CLI (`1600 px` windows, `+/- 64 px` context, V-flip TTA).

    python -u scripts/infer_phase5_full_well.py \
        --data-root /path/to/data --images-dir /path/to/test_images_01 \
        --phase5-weights /path/phase5_query_inst_ema.pt \
        --v2-weights /path/convnext_tiny_v2_b01_b10_ema.pt \
        --out-jsonl /path/phase5_test.jsonl

Every well is written as one JSON line and flushed, so the file is resumable:
re-running skips IDs already present. `--mock` runs the complete window / TTA /
snap / pack pipeline without torch on a synthetic well (CPU smoke test).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase5_infer import (  # noqa: E402
    constant_map_fn,
    curves_to_json,
    infer_well,
    pack_chains_to_slots,
    pad_to_stride,
    ridge_predictor,
)
from src.reeb_v9_fast import slice_and_pack_window_slots  # noqa: E402
from src.window_query_segmenter import (  # noqa: E402
    CONTEXT_PX,
    MASK_STRIDE,
    WINDOW_H,
    INPUT_CHANNEL_NAMES,
    load_frozen_v2_model,
    load_phase5_model,
    plan_scoring_windows,
    rel_x_values,
)


def make_torch_predictor(model: Any, device: Any):
    """Wrap the torch model in the numpy predictor protocol used by `infer_well`."""
    import torch

    use_cuda = str(device).startswith("cuda")

    def _predict(x7: np.ndarray) -> dict[str, Any]:
        x_pad, _ = pad_to_stride(np.asarray(x7, dtype=np.float32), 32)
        t = torch.from_numpy(x_pad).unsqueeze(0).to(device)
        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else _nullctx():
                out = model(t)
        prob = torch.sigmoid(out["mask_logits"]).float()[0].cpu().numpy()
        obj = torch.sigmoid(out["objectness_logits"]).float()[0].cpu().numpy()
        return {"mask_prob": prob, "obj": obj}

    return _predict


class _nullctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> bool:
        return False


def make_v2_map_fn(v2_model: Any, device: Any):
    from src.window_query_segmenter import compute_frozen_v2_maps

    def _maps(rgb: np.ndarray, rel_u8: np.ndarray) -> np.ndarray:
        return np.asarray(compute_frozen_v2_maps(v2_model, rgb, rel_u8, device), dtype=np.float32)

    return _maps


def load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.is_file():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            wid = str(rec.get("id", ""))
            if wid:
                done.add(wid)
    return done


def append_record(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def list_images(images_dir: str, limit: int = 0) -> list[Path]:
    paths = sorted(Path(images_dir).glob("*.tif"))
    if not paths:
        paths = sorted(Path(images_dir).glob("*.png"))
    return paths[: int(limit)] if int(limit) > 0 else paths


def _mock_well(height: int = 700, width: int = 400) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:height, 0:width]
    centre = 0.25 * width + 0.35 * yy
    ridge = np.exp(-((xx - centre) ** 2) / (2.0 * 1.3**2)).astype(np.float32)
    image = np.full((height, width, 3), 250, dtype=np.uint8)
    image[:, :, 0] = np.clip(255.0 - 120.0 * ridge, 0, 255).astype(np.uint8)
    zone = np.asarray([[0.0, 0.0, float(width), float(height)]], dtype=np.float64)
    return image, zone, ridge


def run_mock(args: argparse.Namespace) -> dict[str, Any]:
    """Exercise windows -> TTA -> snap -> pack without torch or data."""
    image, zone, ridge = _mock_well()
    curves, diag = infer_well(
        image,
        zone,
        ridge_predictor(stride=1, channel=0, thr=0.5),
        constant_map_fn(
            ridge,
            width=image.shape[1],
            y_offsets=[
                w.y_ctx0
                for w in plan_scoring_windows(image.shape[0], zone, window_h=int(args.mock_window_h), context=16)
            ],
        ),
        window_h=int(args.mock_window_h),
        context=16,
        tta_vflip=True,
        return_diagnostics=True,
    )
    packed, n_packed = slice_and_pack_window_slots(curves, window_h=float(args.mock_window_h))
    rec = {
        "id": "mock_well",
        "n_curves": len(curves),
        "n_packed": int(n_packed),
        "diagnostics": diag,
        "curves": curves_to_json(packed),
    }
    append_record(Path(args.out_jsonl), rec)
    return rec


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = load_phase5_model(args.phase5_weights, device=device)
    v2_model = load_frozen_v2_model(args.v2_weights, device=device)
    predictor = make_torch_predictor(model, device)
    map_fn = make_v2_map_fn(v2_model, device)

    out_p = Path(args.out_jsonl)
    done = load_done_ids(out_p)
    paths = [p for p in list_images(args.images_dir, args.limit) if p.stem not in done]
    print(
        f"[phase5 infer] device={device} wells={len(paths)} (done={len(done)}) "
        f"tta_vflip={bool(args.tta_vflip)} window_h={args.window_h}",
        flush=True,
    )
    t0 = time.time()
    summary: dict[str, Any] = {"n_done": len(done), "n_new": 0, "curves": 0, "seconds": 0.0}
    for i, img_p in enumerate(paths):
        with Image.open(img_p) as im:
            image = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = image.shape[:2]
        zone = np.asarray([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)
        curves, chains, diag = infer_well(
            image,
            zone,
            predictor,
            map_fn,
            window_h=int(args.window_h),
            context=int(args.context),
            tta_vflip=bool(args.tta_vflip),
            obj_thr=float(args.obj_thr),
            mask_thr=float(args.mask_thr),
            return_diagnostics=True,
            return_chains=True,
        )
        # Identity-preserving packing: chain `j` keeps slot `j` across windows.
        packed, n_packed = pack_chains_to_slots(chains, diag["n_windows"], window_h=int(args.window_h))
        rec = {
            "id": img_p.stem,
            "height": int(h),
            "width": int(w),
            "n_curves": len(curves),
            "n_packed": int(n_packed),
            "diagnostics": diag,
            "curves": curves_to_json(packed),
        }
        append_record(out_p, rec)
        summary["n_new"] += 1
        summary["curves"] += int(n_packed)
        if i == 0 or (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            print(
                f"  {i + 1}/{len(paths)} {img_p.stem} curves={n_packed} "
                f"windows={diag['n_windows']} {(elapsed / max(1, i + 1)):.1f}s/well",
                flush=True,
            )
    summary["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 5 full-well inference (1600px windows, V-flip TTA)")
    ap.add_argument("--images-dir", default="")
    ap.add_argument("--phase5-weights", default="")
    ap.add_argument("--v2-weights", default="")
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--window-h", type=int, default=WINDOW_H)
    ap.add_argument("--context", type=int, default=CONTEXT_PX)
    ap.add_argument("--tta-vflip", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--obj-thr", type=float, default=0.5)
    ap.add_argument("--mask-thr", type=float, default=0.45)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--mock-window-h", type=int, default=160)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mock:
        rec = run_mock(args)
        print(json.dumps({k: rec[k] for k in ("id", "n_curves", "n_packed")}, indent=2), flush=True)
        return
    if not args.images_dir or not args.phase5_weights or not args.v2_weights:
        raise SystemExit("--images-dir, --phase5-weights and --v2-weights are required (or use --mock)")
    run(args)


if __name__ == "__main__":
    main()
