"""Phase 5 `eval == sub` parity audit on 50 wells.

The Phase 4b audit compares two different code paths. The Phase 5 risk is
narrower: the same prediction can be encoded by (a) the evaluation formatter
on `infer_well` curves, or (b) the submission slot packer used by the 1,000-well
run. If those two encoders disagree, a dev280 score no longer predicts the LB.

This script asserts, per well:

* `max_abs_pq_diff == 0.000000` between the eval and sub encodings,
* identical curve JSON after rounding,
* `n_agree == n_wells` (100/100 at 50 wells).

`--mock` runs the whole audit on synthetic wells without torch/data.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase5_infer import (  # noqa: E402
    chains_to_curves,
    constant_map_fn,
    curves_to_json,
    infer_well,
    pack_chains_to_slots,
    ridge_predictor,
)

SEED = 2026


def eval_json_from_chains(chains: Sequence[dict[str, Any]]) -> tuple[str, int]:
    """Evaluation encoding: curves -> slot-aware pack -> integer JSON."""
    packed, n = pack_chains_to_slots(chains, _n_windows(chains), window_h=1600)
    return curves_to_json(packed), int(n)


def _n_windows(chains: Sequence[dict[str, Any]]) -> int:
    ks = [k for ch in chains for k in ch["pieces"].keys()]
    return (max(ks) + 1) if ks else 1


def sub_json_from_chains(chains: Sequence[dict[str, Any]]) -> tuple[str, int]:
    """Submission encoding: the exact helper used by `kaggle_sub_phase5.py`."""
    from scripts.kaggle_phase4b_b11_dev280 import _format_curves_json

    packed, n = pack_chains_to_slots(chains, _n_windows(chains), window_h=1600)
    return _format_curves_json(packed), int(n)


def _score(metric_mod: Any, gt_curves: str, zone: str, wid: str, curves_json: str) -> float:
    import pandas as pd

    sol = pd.DataFrame({"id": [wid], "curves": [gt_curves], "zone": [zone]})
    sub = pd.DataFrame({"id": [wid], "curves": [curves_json]})
    det = metric_mod.score_per_well(sol, sub, "id", details=True, n_jobs=1)
    v = det.get(wid)
    return float(v[0]) if v is not None else 0.0


def audit_well(
    *,
    image: np.ndarray,
    zone: str,
    gt_curves: str,
    wid: str,
    predictor: Any,
    map_fn: Any,
    metric_mod: Any,
    window_h: int = 1600,
    tta_vflip: bool = False,
) -> dict[str, Any]:
    z = np.asarray(json.loads(zone), dtype=np.float64).reshape(-1, 4)
    curves, chains = infer_well(
        image, z, predictor, map_fn,
        window_h=int(window_h), tta_vflip=bool(tta_vflip), return_chains=True,
    )
    # Eval encoding: raw stitched curves. Sub encoding: identity slot packer.
    eval_json = curves_to_json(curves)
    n_eval = len(curves)
    sub_json, n_sub = sub_json_from_chains(chains)
    eval_pq = _score(metric_mod, gt_curves, zone, wid, eval_json)
    sub_pq = _score(metric_mod, gt_curves, zone, wid, sub_json)
    roundtrip = curves_to_json(json.loads(eval_json), round_decimals=None) == eval_json
    return {
        "id": wid,
        "n_curves": int(n_eval),
        "json_equal": bool(eval_json == sub_json),
        "roundtrip_int": bool(roundtrip),
        "eval_pq": eval_pq,
        "sub_pq": sub_pq,
        "abs_diff": abs(float(eval_pq) - float(sub_pq)),
    }


def run_mock(n_wells: int = 50) -> dict[str, Any]:
    """Synthetic wells; `score_window_pq` stands in for the official metric."""
    from src.window_query_segmenter import rasterize_parts, score_window_pq

    class _MockMetric:
        @staticmethod
        def score_per_well(sol, sub, id_col, details=False, n_jobs=1):
            from src.phase5_streams import curve_list_to_parts

            out = {}
            for (wid, gtc, zone), subc in zip(sol.itertuples(index=False), sub["curves"]):
                z = np.asarray(json.loads(zone), dtype=np.float64).reshape(-1, 4)
                h = int(max(z[:, 3]))
                w = int(max(z[:, 2]))
                gt = curve_list_to_parts(json.loads(gtc))
                pred = curve_list_to_parts(json.loads(subc))
                out[wid] = (float(score_window_pq(gt, pred, h, w, zone=z) or 0.0),)
            return out

    rows: list[dict[str, Any]] = []
    for i in range(int(n_wells)):
        h, w = 480, 320
        y0 = 10.0
        curve = np.asarray([(0.3 * w, y0), (0.3 * w, 0.4 * h), (0.9 * w, 0.4 * h), (0.9 * w, h - 10.0)])
        ridge = rasterize_parts([curve], h, w, stride=1, radius=1.2)
        image = np.full((h, w, 3), 250, np.uint8)
        image[:, :, 0] = np.clip(255.0 - 140.0 * ridge, 0, 255).astype(np.uint8)
        zone = json.dumps([[0.0, 0.0, float(w), float(h)]])
        gt_curves = json.dumps([[[float(x), float(y)] for x, y in curve]])
        rows.append(
            audit_well(
                image=image, zone=zone, gt_curves=gt_curves, wid=f"mock_{i:03d}",
                predictor=ridge_predictor(stride=4, channel=4, thr=0.45),
                map_fn=constant_map_fn(ridge, width=w),
                metric_mod=_MockMetric, window_h=320, tta_vflip=True,
            )
        )
    return summarize(rows, mode="mock")


def summarize(rows: Sequence[dict[str, Any]], *, mode: str) -> dict[str, Any]:
    n = len(rows)
    agree = sum(1 for r in rows if r["json_equal"] and r["abs_diff"] <= 1e-12)
    rep = {
        "mode": mode,
        "n_wells": n,
        "n_agree": int(agree),
        "n_json_equal": int(sum(1 for r in rows if r["json_equal"])),
        "n_roundtrip_int": int(sum(1 for r in rows if r["roundtrip_int"])),
        "max_abs_pq_diff": float(max((r["abs_diff"] for r in rows), default=0.0)),
        "mean_eval_pq": float(np.mean([r["eval_pq"] for r in rows])) if rows else 0.0,
        "passed": bool(n > 0 and agree == n),
        "wells": list(rows),
    }
    return rep


def pick_wells(df, n: int, seed: int = SEED) -> list[str]:
    import scripts.kaggle_phase4b_b11_dev280 as p4b

    _seen, _fresh, dev280, holdout135 = p4b.split_b12_cohorts(df, seed=seed)
    hold = set(holdout135["id"].astype(str))
    rng = np.random.default_rng(seed)
    ids = [str(x) for x in dev280["id"].astype(str).tolist()]
    rng.shuffle(ids)
    out = [w for w in ids if w not in hold][: int(n)]
    assert set(out).isdisjoint(hold), "holdout135 selected for audit"
    return out


def run_real(args: argparse.Namespace) -> dict[str, Any]:
    import pandas as pd
    import torch
    from PIL import Image

    import scripts.kaggle_phase4b_b11_dev280 as p4b
    from scripts.infer_phase5_full_well import make_torch_predictor, make_v2_map_fn
    from src.window_query_segmenter import load_frozen_v2_model, load_phase5_model

    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    metric_mod = _load_metric(args.data_root)
    df = pd.read_csv(p4b.find("train_curves_b12.csv", args.data_root), dtype={"id": str})
    ids = pick_wells(df, int(args.n_wells))
    row_by = {str(r.id): r for r in df.itertuples(index=False)}
    img_dir = p4b.find("train_images_b12", args.data_root)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = load_phase5_model(args.phase5_weights, device=device)
    v2_model = load_frozen_v2_model(args.v2_weights, device=device)
    predictor = make_torch_predictor(model, device)
    map_fn = make_v2_map_fn(v2_model, device)

    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for i, wid in enumerate(ids, start=1):
        with Image.open(os.path.join(img_dir, f"{wid}.tif")) as im:
            image = np.asarray(im.convert("RGB"), dtype=np.uint8)
        r = row_by[wid]
        h, w = image.shape[:2]
        zone = r.zone if isinstance(r.zone, str) and r.zone.strip() else json.dumps([[0, 0, float(w), float(h)]])
        rows.append(
            audit_well(
                image=image, zone=zone, gt_curves=r.curves, wid=wid,
                predictor=predictor, map_fn=map_fn, metric_mod=metric_mod,
                window_h=int(args.window_h), tta_vflip=bool(args.tta_vflip),
            )
        )
        if i == 1 or i % 5 == 0:
            print(f"  [parity {i}/{len(ids)}] last_diff={rows[-1]['abs_diff']:.9f} {(time.time() - t0) / i:.1f}s/well", flush=True)
    rep = summarize(rows, mode="real")
    rep["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    (out_p / "phase5_parity_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("n_wells", "n_agree", "max_abs_pq_diff", "passed")}, indent=2), flush=True)
    return rep


def _load_metric(data_root: str):
    import importlib.util

    for dp, _dn, fns in os.walk(data_root):
        if "metric.py" in fns:
            p = os.path.join(dp, "metric.py")
            spec = importlib.util.spec_from_file_location("metric", p)
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            sys.modules["metric"] = mod
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("metric.py not found")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 5 eval-vs-sub parity audit")
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--out-dir", default="/kaggle/working/phase5_parity")
    ap.add_argument("--phase5-weights", default="")
    ap.add_argument("--v2-weights", default="")
    ap.add_argument("--n-wells", type=int, default=50)
    ap.add_argument("--window-h", type=int, default=1600)
    ap.add_argument("--tta-vflip", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--mock", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mock:
        rep = run_mock(int(args.n_wells))
        print(json.dumps({k: rep[k] for k in ("n_wells", "n_agree", "max_abs_pq_diff", "passed")}, indent=2))
        return
    if not args.phase5_weights or not args.v2_weights:
        raise SystemExit("--phase5-weights and --v2-weights are required (or use --mock)")
    run_real(args)


if __name__ == "__main__":
    main()
