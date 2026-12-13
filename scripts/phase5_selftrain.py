"""Phase 5 test-time self-training (`HANDOFF.md` section 3.2.3).

Pipeline
--------
1. Run the current Phase 5 EMA on raw wells (test images or `fresh200`).
2. Keep only **ultra-clean windows**: every selected curve has `R2 >= 0.85`
   against the frozen `v2_c10` ridge and the window mask entropy is low.
   Pseudo instance masks are rebuilt from those curves, never from GT.
3. Fine-tune for one short epoch at `lr = 2e-5` with a 70 % real (`b01..b10`)
   / 30 % pseudo replay mix, EMA on.
4. `--analog` validates the recipe on `fresh200`: pseudo-labels come from the
   model's own predictions; GT is used only for the final `Curve-PQ` read-out.

No GT from `b12` is ever used to pick pseudo windows. `holdout135` is not
read at all (`split_b12_cohorts` only splits ids, but we restrict to fresh200).

`--mock` exercises selection, the 70/30 schedule and the report without torch.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase5_infer import (  # noqa: E402
    build_phase5_input,
    curve_parts,
    decode_masks_to_curves,
    numpy_select_masks,
    predict_window,
)
from src.window_query_segmenter import (  # noqa: E402
    MASK_STRIDE,
    build_window_instance_targets,
    globalize_parts,
    plan_scoring_windows,
    rel_x_values,
)

SEED = 2026
GX_LUT_SCALE = 255.0
FINAL_EMA_NAME = "phase5_selftrain_ema.pt"


# --- Clean-window selection -------------------------------------------------


def curve_r2_vs_ridge(part: np.ndarray, ridge: np.ndarray, *, half_width: int = 6) -> float:
    """R2 of a traced curve against the ridge's weighted centre per row.

    `part` is `(n,2)` in window coordinates; `ridge` is the frozen `v2_c10`
    probability map for the same window. Rows without any ridge mass are
    skipped, and rows where the curve is far outside the ridge are capped at
    `half_width` so one outlier cannot dominate.
    """
    a = np.asarray(part, dtype=np.float64)
    r = np.asarray(ridge, dtype=np.float64)
    if a.ndim != 2 or len(a) < 8 or r.ndim != 2:
        return 0.0
    h, w = r.shape
    xs = np.clip(np.rint(a[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.rint(a[:, 1]).astype(int), 0, h - 1)
    target = np.full(len(a), np.nan, dtype=np.float64)
    for i in range(len(a)):
        y = int(ys[i])
        x0 = max(0, int(xs[i]) - int(half_width))
        x1 = min(w, int(xs[i]) + int(half_width) + 1)
        row = r[y, x0:x1]
        mass = float(row.sum())
        if mass <= 1e-6:
            continue
        target[i] = float((row * np.arange(x0, x1)).sum() / mass)
    ok = np.isfinite(target)
    if int(ok.sum()) < 8:
        return 0.0
    pred = a[ok, 0]
    tgt = target[ok]
    ss_tot = float(((tgt - tgt.mean()) ** 2).sum())
    if ss_tot <= 1e-9:
        return 0.0
    ss_res = float(np.minimum((pred - tgt) ** 2, float(half_width) ** 2).sum())
    return float(max(0.0, 1.0 - ss_res / ss_tot))


def mask_entropy(prob: np.ndarray) -> float:
    """Mean binary entropy of the mask logits inside the uncertain band."""
    p = np.asarray(prob, dtype=np.float64).reshape(-1)
    p = p[(p > 0.02) & (p < 0.98)]
    if p.size == 0:
        return 0.0
    h = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    return float(h.mean() / np.log(2.0))


def window_is_clean(
    parts: Sequence[np.ndarray],
    ridge: np.ndarray,
    *,
    mask_prob: np.ndarray | None = None,
    min_r2: float = 0.85,
    max_entropy: float = 0.35,
) -> tuple[bool, dict[str, Any]]:
    if not parts:
        return False, {"n_curves": 0, "r2_min": 0.0, "entropy": 1.0}
    r2 = [curve_r2_vs_ridge(p, ridge) for p in parts]
    ent = mask_entropy(ridge if mask_prob is None else mask_prob)
    ok = bool(min(r2) >= float(min_r2) and ent <= float(max_entropy))
    return ok, {"n_curves": len(parts), "r2_min": float(min(r2)), "entropy": float(ent)}


def select_pseudo_windows(
    wells: Sequence[dict[str, Any]],
    predictor: Any,
    map_fn: Any,
    *,
    out_dir: Path,
    min_r2: float = 0.85,
    max_entropy: float = 0.35,
    max_windows: int = 0,
    log_every: int = 20,
    tta_vflip: bool = False,
) -> dict[str, Any]:
    """Predict every window and cache `x7` + pseudo instance targets for clean ones."""
    out_dir.mkdir(parents=True, exist_ok=True)
    kept: list[dict[str, Any]] = []
    t0 = time.time()
    for wi, well in enumerate(wells):
        zone = np.asarray(json.loads(well["zone"]), dtype=np.float64).reshape(-1, 4)
        w = int(well["width"])
        rel_u8 = np.rint(rel_x_values(w) * GX_LUT_SCALE).astype(np.uint8)
        with Image.open(well["path"]) as im:
            image = np.asarray(im.convert("RGB"), dtype=np.uint8)
        wins = plan_scoring_windows(int(well["height"]), zone)
        for win in wins:
            rgb = np.ascontiguousarray(image[win.y_ctx0 : win.y_ctx1, :, :3])
            maps = np.asarray(map_fn(rgb, rel_u8), dtype=np.float32)
            x7 = build_phase5_input(rgb, rel_u8, maps)
            pred = predict_window(predictor, x7, tta_vflip=bool(tta_vflip))
            masks = numpy_select_masks(
                pred, obj_thr=0.5, mask_thr=0.45, min_area=12, crop_hw=(win.height, w)
            )
            curves = decode_masks_to_curves(
                masks, maps[0], mask_stride=MASK_STRIDE, mask_thr=0.45, min_len=50.0
            )
            # decode returns [[x, y], ..., None, ...] curves in window-local coords;
            # split on None before quality checks and globalizing so multi-part
            # curves never fail float conversion and stay grouped per instance.
            local_curves = [ps for ps in (curve_parts(c) for c in curves) if ps]
            flat_local = [p for ps in local_curves for p in ps if len(p) >= 2]
            ok, stats = window_is_clean(
                flat_local,
                maps[0],
                mask_prob=np.asarray(pred["mask_prob"], dtype=np.float32),
                min_r2=min_r2,
                max_entropy=max_entropy,
            )
            if not ok:
                continue
            glob_curves = [globalize_parts(ps, win.y_ctx0) for ps in local_curves]
            glob_curves = [ps for ps in glob_curves if ps]
            tgt = build_window_instance_targets(glob_curves, zone, win, w)
            if int(tgt["n_curves"]) == 0:
                continue
            name = f"{well['wid']}_{win.y_score0:06d}.npz"
            np.savez_compressed(
                out_dir / name,
                x7=x7.astype(np.float16),
                masks=tgt["masks"].astype(np.float16),
                objectness=tgt["objectness"].astype(np.float32),
                overlap=tgt["overlap"].astype(np.float16),
                valid=tgt["valid"].astype(np.float16),
                width=np.asarray([w], dtype=np.int64),
                height=np.asarray([win.height], dtype=np.int64),
            )
            kept.append(
                {
                    "file": name,
                    "well_id": str(well["wid"]),
                    "y_score0": int(win.y_score0),
                    **stats,
                }
            )
            if max_windows and len(kept) >= int(max_windows):
                break
        if max_windows and len(kept) >= int(max_windows):
            break
        if (wi + 1) % max(1, int(log_every)) == 0:
            print(
                f"  [pseudo] wells={wi + 1}/{len(wells)} kept={len(kept)} "
                f"{(time.time() - t0) / max(1, wi + 1):.1f}s/well",
                flush=True,
            )
    rep = {
        "n_wells": len(wells),
        "n_kept": len(kept),
        "min_r2": float(min_r2),
        "max_entropy": float(max_entropy),
        "seconds": round(time.time() - t0, 1),
        "windows": kept,
    }
    (out_dir / "pseudo_manifest.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


# --- Fine-tune --------------------------------------------------------------


def replay_mix(real: list[Any], pseudo: list[Any], *, pseudo_fraction: float = 0.30):
    """Deterministic 70/30 stream: emit a pseudo sample once the running share
    of pseudo items reaches `pseudo_fraction`."""
    if not pseudo:
        return list(real)
    if not real:
        return list(pseudo) * 1
    f = float(np.clip(pseudo_fraction, 1e-3, 0.999))
    out: list[Any] = []
    i = j = 0
    acc = 0.0
    while i < len(real) or j < len(pseudo):
        acc += f
        if acc >= 1.0 and j < len(pseudo):
            out.append(pseudo[j])
            j += 1
            acc -= 1.0
        elif i < len(real):
            out.append(real[i])
            i += 1
        else:
            out.append(pseudo[j])
            j += 1
    return out


def load_pseudo_sample(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    z = np.load(path)
    tgt = {
        "masks": z["masks"],
        "objectness": z["objectness"],
        "overlap": z["overlap"],
        "valid": z["valid"],
    }
    return z["x7"].astype(np.float32), tgt


def finetune(
    *,
    base_weights: str,
    pseudo_dir: Path,
    data_root: str,
    out_dir: Path,
    steps: int = 400,
    lr: float = 2e-5,
    ema_decay: float = 0.999,
    pseudo_fraction: float = 0.30,
    save_every_steps: int = 50,
    save_every_min: float = 15.0,
) -> dict[str, Any]:
    import torch

    from src.ckpt_resume import atomic_torch_save, build_ckpt_payload, should_checkpoint
    from src.window_query_segmenter import (
        INPUT_CHANNEL_NAMES,
        build_window_query_segmenter,
        load_frozen_v2_model,
        window_query_loss,
    )
    from scripts.train_phase5_query_inst import (
        _bucket_hw,
        _ema_update,
        _select_overfit_samples,
        _to_torch,
        _window_arrays,
        build_window_index,
        collect_wells,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(base_weights, map_location="cpu", weights_only=False)
    meta = ck if "attn_strides" in ck or "backbone" in ck else {}
    backbone = str(meta.get("backbone", "convnext_base.fb_in1k"))
    n_queries = int(meta.get("n_queries", 8))
    attn = tuple(int(s) for s in meta.get("attn_strides", [32]))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    model = build_window_query_segmenter(backbone=backbone, n_queries=n_queries, attn_strides=attn, pretrained=False).to(device)
    ema = build_window_query_segmenter(backbone=backbone, n_queries=n_queries, attn_strides=attn, pretrained=False).to(device)
    base_state = ck.get("ema", ck.get("model", ck))
    model.load_state_dict(base_state)
    ema.load_state_dict(base_state)
    ema.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.01)

    wells = collect_wells(data_root, ("b01", "b02", "b03", "b04", "b05", "b06", "b07", "b08", "b09", "b10"))
    idx = build_window_index(wells, out_dir)
    real_picks = _select_overfit_samples(wells, idx, max(steps, 16))
    v2_model = load_frozen_v2_model(str(Path(data_root) / "convnext_tiny_v2_b01_b10_ema.pt"), device=device)

    pseudo_files = sorted(pseudo_dir.glob("*.npz"))
    if not pseudo_files:
        raise FileNotFoundError(f"no pseudo windows in {pseudo_dir}")
    pseudo: list[tuple[np.ndarray, dict[str, Any]]] = [
        load_pseudo_sample(p) for p in pseudo_files
    ]
    print(f"[selftrain] real={len(real_picks)} pseudo={len(pseudo)} mix={pseudo_fraction:.2f}", flush=True)

    order = replay_mix(list(range(len(real_picks))), list(range(len(pseudo))), pseudo_fraction=pseudo_fraction)
    t0 = time.time()
    last_step, last_s = 0, time.time()
    hist: list[dict[str, float]] = []
    model.train()
    for step in range(int(steps)):
        pick = order[step % len(order)]
        if pick < len(real_picks):
            well, ya, yb = real_picks[pick]
            x7, tgt, _win, _ridge = _window_arrays(well, ya, yb, v2_model=v2_model, device=device)
            kind = "real"
        else:
            x7, tgt = pseudo[pick - len(real_picks)]
            kind = "pseudo"
        # Bucket from the tensor itself: the pseudo branch has no `well`/`_win`.
        x_t, gt = _to_torch([x7], [tgt], device, bucket_hw=_bucket_hw(x7.shape[1], x7.shape[2]))
        with torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else _nullctx():
            pred = model(x_t)
            loss, parts = window_query_loss(pred, gt["masks"], gt["obj"], gt["overlap"], gt["valid"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        _ema_update(ema, model, float(ema_decay))
        if step == 0 or (step + 1) % 20 == 0:
            hist.append({"step": float(step + 1), "kind": 1.0 if kind == "pseudo" else 0.0, **{k: float(v) for k, v in parts.items()}})
            print(f"[selftrain {step + 1}/{steps}] {kind} loss={parts['loss']:.3f} dice={parts['dice']:.3f}", flush=True)
        if should_checkpoint(step + 1, last_step, time.time(), last_s, save_every_steps, save_every_min):
            payload = build_ckpt_payload(
                {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                 "backbone": backbone, "n_queries": n_queries, "attn_strides": list(attn)},
                epoch_index=0, chunk_pos=step + 1, global_step=step + 1, in_epoch=True, total_chunks=int(steps),
            )
            atomic_torch_save(payload, out_dir / "last.pt")
            last_step, last_s = step + 1, time.time()
            print(f"[selftrain ckpt] step={step + 1}", flush=True)

    atomic_torch_save(
        {"model": ema.state_dict(), "backbone": backbone, "n_queries": n_queries, "attn_strides": list(attn)},
        out_dir / FINAL_EMA_NAME,
    )
    rep = {
        "mode": "finetune",
        "base_weights": str(base_weights),
        "steps": int(steps),
        "lr": float(lr),
        "pseudo_fraction": float(pseudo_fraction),
        "n_real_picks": len(real_picks),
        "n_pseudo": len(pseudo),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "history": hist,
        "weights": str(out_dir / FINAL_EMA_NAME),
    }
    (out_dir / "phase5_selftrain_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


# --- Analog validation on fresh200 -----------------------------------------


def analog_eval(
    *,
    weights: str,
    data_root: str,
    out_dir: Path,
    v2_weights: str,
    limit: int = 0,
    window_h: int = 1600,
    tta_vflip: bool = False,
) -> dict[str, Any]:
    """Score one Phase 5 checkpoint on `fresh200` (GT read-only, never trained on)."""
    import pandas as pd
    import torch

    import scripts.kaggle_phase4b_b11_dev280 as p4b
    from scripts.infer_phase5_full_well import make_torch_predictor, make_v2_map_fn
    from src.phase5_infer import infer_well
    from src.phase5_streams import curve_list_to_parts
    from src.window_query_segmenter import load_frozen_v2_model, load_phase5_model, score_window_pq

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = load_phase5_model(weights, device=device)
    v2_model = load_frozen_v2_model(v2_weights, device=device)
    predictor = make_torch_predictor(model, device)
    map_fn = make_v2_map_fn(v2_model, device)

    df12 = pd.read_csv(p4b.find("train_curves_b12.csv", data_root), dtype={"id": str})
    _seen80, fresh200, _dev280, _holdout135 = p4b.split_b12_cohorts(df12, seed=SEED)
    if int(limit) > 0:
        fresh200 = fresh200.head(int(limit)).reset_index(drop=True)
    img_dir = p4b.find("train_images_b12", data_root)

    scores: list[float] = []
    for r in fresh200.itertuples(index=False):
        img_p = os.path.join(img_dir, f"{r.id}.tif")
        with Image.open(img_p) as im:
            image = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = image.shape[:2]
        zone = np.asarray(json.loads(r.zone), dtype=np.float64).reshape(-1, 4)
        pred_curves = infer_well(
            image, zone, predictor, map_fn,
            window_h=int(window_h), tta_vflip=bool(tta_vflip),
        )
        gt = p4b._parse_curves(r.curves, Exception, f"well {r.id}")
        pq = score_window_pq(gt, curve_list_to_parts(pred_curves), h, w, zone=zone)
        scores.append(float(pq or 0.0))
    rep = {
        "mode": "analog_fresh200",
        "n_wells": len(scores),
        "mean_pq": float(np.mean(scores)) if scores else 0.0,
        "median_pq": float(np.median(scores)) if scores else 0.0,
        "per_well": {str(w): float(s) for w, s in zip(fresh200["id"], scores)},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase5_selftrain_analog.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


# --- Mock -------------------------------------------------------------------


def _mock_well(h: int = 480, w: int = 320) -> dict[str, Any]:
    import cv2

    yy, xx = np.mgrid[0:h, 0:w]
    centre = 0.35 * w + 60.0 * np.sin(yy / 60.0)
    ridge = np.exp(-((xx - centre) ** 2) / (2.0 * 1.4**2)).astype(np.float32)
    image = np.full((h, w, 3), 250, dtype=np.uint8)
    image[:, :, 0] = np.clip(255.0 - 150.0 * ridge, 0, 255).astype(np.uint8)
    p = Path("/tmp/_phase5_selftrain_mock.png")
    with Image.fromarray(image) as im:
        im.save(p)
    return {
        "wid": "mock_well",
        "path": str(p),
        "height": h,
        "width": w,
        "zone": json.dumps([[0.0, 0.0, float(w), float(h)]]),
        "curves": "[]",
    }


def run_mock(out_dir: Path) -> dict[str, Any]:
    from src.phase5_infer import constant_map_fn, ridge_predictor

    well = _mock_well()
    yy = np.arange(well["height"])
    centre = 0.35 * well["width"] + 60.0 * np.sin(yy / 60.0)
    xx = np.arange(well["width"])[None, :]
    ridge = np.exp(-((xx - centre[:, None]) ** 2) / (2.0 * 1.4**2)).astype(np.float32)

    def map_fn(rgb: np.ndarray, rel_u8: np.ndarray) -> np.ndarray:
        hh = int(rgb.shape[0])
        ww = int(rel_u8.reshape(-1).shape[0])
        out = np.zeros((3, hh, ww), dtype=np.float32)
        out[0] = ridge[:hh, :ww]
        return out

    rep = select_pseudo_windows(
        [well],
        ridge_predictor(stride=4, channel=4, thr=0.45),
        map_fn,
        out_dir=out_dir,
        max_windows=2,
    )
    mix = replay_mix(list("ABCDEFGHIJ"), list("PQRS"), pseudo_fraction=0.30)
    joined = "".join(mix)
    rep["mock_mix"] = joined
    rep["mock_pseudo_share"] = round(sum(ch in "PQRS" for ch in joined) / max(1, len(joined)), 3)
    (out_dir / "phase5_selftrain_mock_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("n_kept", "mock_mix", "mock_pseudo_share")}, indent=2), flush=True)
    return rep


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 5 test-time self-training")
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--out-dir", default="/kaggle/working/phase5_selftrain")
    ap.add_argument("--base-weights", default="")
    ap.add_argument("--v2-weights", default="")
    ap.add_argument("--source", choices=("test", "fresh200"), default="test")
    ap.add_argument("--images-dir", default="")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--min-r2", type=float, default=0.85)
    ap.add_argument("--max-entropy", type=float, default=0.35)
    ap.add_argument("--max-pseudo", type=int, default=600)
    ap.add_argument("--pseudo-fraction", type=float, default=0.30)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-pseudo", action="store_true")
    ap.add_argument("--skip-finetune", action="store_true")
    ap.add_argument("--analog", action="store_true")
    ap.add_argument("--mock", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    if args.mock:
        run_mock(out_p)
        return
    if not args.base_weights:
        raise SystemExit("--base-weights is required")

    import pandas as pd

    import scripts.kaggle_phase4b_b11_dev280 as p4b
    from scripts.infer_phase5_full_well import make_torch_predictor, make_v2_map_fn, list_images
    from src.window_query_segmenter import load_frozen_v2_model, load_phase5_model

    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    v2_path = args.v2_weights or p4b.find("convnext_tiny_v2_b01_b10_ema.pt", args.data_root)
    v2_model = load_frozen_v2_model(v2_path, device=device)

    if args.source == "fresh200":
        df12 = pd.read_csv(p4b.find("train_curves_b12.csv", args.data_root), dtype={"id": str})
        _s, fresh200, _d, _h = p4b.split_b12_cohorts(df12, seed=SEED)
        if int(args.limit) > 0:
            fresh200 = fresh200.head(int(args.limit)).reset_index(drop=True)
        img_dir = p4b.find("train_images_b12", args.data_root)
        wells = [
            {"wid": str(r.id), "path": os.path.join(img_dir, f"{r.id}.tif"),
             "height": int(r.height) if hasattr(r, "height") else 0,
             "width": int(r.width) if hasattr(r, "width") else 0,
             "zone": r.zone, "curves": "[]"}
            for r in fresh200.itertuples(index=False)
        ]
        for well in wells:
            with Image.open(well["path"]) as im:
                well["width"], well["height"] = im.size
    else:
        images_dir = args.images_dir or p4b.find("test_images_01", args.data_root)
        wells = []
        for p in list_images(images_dir, args.limit):
            with Image.open(p) as im:
                w, h = im.size
            wells.append({"wid": p.stem, "path": str(p), "height": h, "width": w,
                          "zone": json.dumps([[0.0, 0.0, float(w), float(h)]]), "curves": "[]"})

    model = load_phase5_model(args.base_weights, device=device)
    pseudo_dir = out_p / "pseudo_windows"
    if not args.skip_pseudo:
        rep = select_pseudo_windows(
            wells, make_torch_predictor(model, device), make_v2_map_fn(v2_model, device),
            out_dir=pseudo_dir, min_r2=float(args.min_r2), max_entropy=float(args.max_entropy),
            max_windows=int(args.max_pseudo),
        )
        print(json.dumps({"n_kept": rep["n_kept"]}, indent=2), flush=True)
    if not args.skip_finetune:
        finetune(
            base_weights=args.base_weights, pseudo_dir=pseudo_dir, data_root=args.data_root,
            out_dir=out_p, steps=int(args.steps), lr=float(args.lr),
            pseudo_fraction=float(args.pseudo_fraction),
        )
    if args.analog:
        analog_eval(
            weights=str(out_p / FINAL_EMA_NAME), data_root=args.data_root, out_dir=out_p,
            v2_weights=v2_path, limit=int(args.limit),
        )


if __name__ == "__main__":
    main()
