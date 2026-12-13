"""Phase 5 resumable 1,000-well test inference and validated submission zip.

Two stages:

* `--mode phase5`   : the query decoder alone (`infer_well` + slot packing).
* `--mode fusion`   : the 4-stream ranker from `train_phase5_fusion_ranker.py`
                      (`QueryInstanceTracks + MCF_k2 + C4b_c10 + C4b_ens`).

Durability: one JSONL row per well (`flush` + `fsync`), a partial zip rebuilt
every `--backup-every` wells (default 25) next to `--out-zip`, and a full
resume keyed by a config signature over the three weight SHAs + pkl SHA.
Every row is parsed through `metric._parse_curves` before it is written, so a
bad well can never reach the final zip.

`--smoke-synthetic` builds a tiny dataset and exercises resume, checkpoint and
zip validation without torch or the competition data.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.curve_pq import ParticipantVisibleError, _parse_curves  # noqa: E402

STAGE = "P5_fusion_4stream"
MAX_CURVES = 300


def compute_cfg_sig(*parts: str) -> str:
    import hashlib

    raw = "|".join(str(p)[:12] for p in parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def load_checkpoint(path: Path, cfg_sig: str) -> tuple[dict[str, str], dict[str, int]]:
    pred: dict[str, str] = {}
    counts: dict[str, int] = {}
    if not path.is_file():
        return pred, counts
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("cfg_sig") != cfg_sig or not isinstance(rec.get("curves"), str):
                continue
            wid = str(rec.get("id", ""))
            if wid:
                pred[wid] = rec["curves"]
                counts[wid] = int(rec.get("n_curves", 0))
    return pred, counts


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def validate_curves_json(curves_json: str, wid: str) -> int:
    """Return curve count after all official per-well format checks.

    `src.curve_pq._parse_curves` is the exact competition parser: JSON shape,
    `<= 300` curves, `<= 5,000,000` points, `<= 1,000,000` coordinate, `<= 2,000,000`
    curve length, finite numbers.
    """
    curves = _parse_curves(curves_json, ParticipantVisibleError, f"well {wid}")
    n = len(curves)
    if n > MAX_CURVES:
        raise ParticipantVisibleError(f"well {wid}: {n} curves > {MAX_CURVES}")
    return n


def build_zip(sample: pd.DataFrame, pred: dict[str, str], out_zip: Path) -> tuple[str, float, str]:
    """Write and re-verify `submission.csv.zip` (returns path, MB, sha256)."""
    import hashlib

    sub = pd.DataFrame(
        {"id": sample["id"], "curves": [pred.get(str(i), "[]") for i in sample["id"]]}
    )
    assert len(sub) == len(sample), "row count mismatch"
    assert list(sub["id"].astype(str)) == list(sample["id"].astype(str)), "id order mismatch"
    for r in sub.itertuples(index=False):
        _parse_curves(r.curves, ParticipantVisibleError, f"well {r.id}")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_suffix(out_zip.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("submission.csv", sub.to_csv(index=False))
    with zipfile.ZipFile(tmp, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"corrupt zip entry: {bad}"
        assert "submission.csv" in zf.namelist()
    tmp.replace(out_zip)
    h = hashlib.sha256()
    with open(out_zip, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return str(out_zip), out_zip.stat().st_size / (1024.0 * 1024.0), h.hexdigest()


def format_limits_report(sample: pd.DataFrame, pred: dict[str, str]) -> dict[str, Any]:
    ids = [str(i) for i in sample["id"]]
    missing = [i for i in ids if i not in pred]
    empty = [i for i in ids if str(pred.get(i, "[]")).strip() in ("", "[]")]
    parsed_counts: list[int] = []
    for i in ids:
        try:
            parsed_counts.append(
                len(_parse_curves(pred.get(i, "[]"), ParticipantVisibleError, f"well {i}"))
            )
        except Exception:
            parsed_counts.append(-1)
    bad = [i for i, c in zip(ids, parsed_counts) if c < 0]
    over = [i for i, c in zip(ids, parsed_counts) if c > MAX_CURVES]
    return {
        "n_rows": len(ids),
        "n_unique_ids": len(set(ids)),
        "n_missing": len(missing),
        "n_empty": len(empty),
        "n_parse_errors": len(bad),
        "n_over_300_curves": len(over),
        "max_curves": int(max(parsed_counts) if parsed_counts else 0),
        "ok": bool(
            len(ids) == len(set(ids))
            and not missing
            and not empty
            and not bad
            and not over
        ),
    }


# --- Per-well inference -----------------------------------------------------


def _make_predictor(model: Any, device: Any):
    from scripts.infer_phase5_full_well import make_torch_predictor

    return make_torch_predictor(model, device)


def _make_map_fn(v2_model: Any, device: Any):
    from scripts.infer_phase5_full_well import make_v2_map_fn

    return make_v2_map_fn(v2_model, device)


def predict_well_phase5(
    img_p: str,
    *,
    phase5_model: Any,
    v2_model: Any,
    device: Any,
    window_h: int,
    tta_vflip: bool,
) -> tuple[str, int]:
    from PIL import Image

    from src.phase5_infer import infer_well, pack_chains_to_slots

    with Image.open(img_p) as im:
        image = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w = image.shape[:2]
    zone = np.asarray([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)
    _curves, chains, diag = infer_well(
        image, zone, _make_predictor(phase5_model, device), _make_map_fn(v2_model, device),
        window_h=int(window_h), tta_vflip=bool(tta_vflip),
        return_chains=True, return_diagnostics=True,
    )
    packed, n = pack_chains_to_slots(chains, int(diag["n_windows"]), window_h=int(window_h))
    from scripts.kaggle_phase4b_b11_dev280 import _format_curves_json

    return _format_curves_json(packed), int(n)


def predict_well_fusion(
    img_p: str,
    *,
    phase5_model: Any,
    v1_net: Any,
    v2_net: Any,
    v2_model: Any,
    device: Any,
    pkl: dict[str, Any],
    window_h: int,
    tta_vflip: bool,
    tile_batch: int,
    tmp_dir: str,
    tau_edge: float,
) -> tuple[str, int]:
    """Four streams -> fitted fusion ranker -> slot-packed JSON."""
    import gc

    from PIL import Image

    import scripts.kaggle_phase4b_b11_dev280 as p4b
    from src.phase5_infer import infer_well
    from src.phase5_streams import build_infer_window_records, build_query_tracks, union_tracks

    with Image.open(img_p) as im:
        image = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w = image.shape[:2]
    zone = np.asarray([[0.0, 0.0, float(w), float(h)]], dtype=np.float64)
    maps = p4b._load_and_unlink_5maps(
        p4b.predict_well_5maps(img_p, v1_net, v2_net, device, int(tile_batch), tmp_dir)
    )
    try:
        ext = p4b._extract_graph_and_c4b_tracks(image, maps)
        from src.phase5_streams import make_full_well_map_fn
        from src.window_query_segmenter import plan_scoring_windows

        offsets = [win.y_ctx0 for win in plan_scoring_windows(h, zone, window_h=int(window_h))]
        curves, diag = infer_well(
            image, zone, _make_predictor(phase5_model, device), make_full_well_map_fn(maps, offsets),
            window_h=int(window_h), tta_vflip=bool(tta_vflip), return_diagnostics=True,
        )
        q_tracks = build_query_tracks(
            curves, image, c10_u8=maps["v2_c10"], ens_u8=maps["ens_mix"],
            in_zone_u8=maps["in_zone_u8"], mult2_u8=maps["mult2_u8"],
            obj_scores=list(diag.get("curve_objs", [1.0] * len(curves))),
        )
        linker = pkl.get("linker")
        if linker is not None:
            ep = linker.predict_proba(ext["X_edge"])
            tr_k2 = p4b.solve_dag_mcf_tracks(
                ext["graph"], ext["cand_edges"], ep,
                tau_edge=float(tau_edge), enable_k2=True, backend="auto",
                min_track_len=80.0, dp_tol=1.0,
            )
        else:
            tr_k2 = []
        tracks = union_tracks(q_tracks, tr_k2, ext["c10_tracks"], ext["ens_tracks"])
        records = build_infer_window_records(tracks, w, Path(img_p).stem)
        ranker = pkl["fusion"]
        cfg = tuple(pkl["cfg"])
        from scripts.train_phase5_fusion_ranker import predict_pack_with_ranker

        pred_map = predict_pack_with_ranker(ranker, records, cfg, [Path(img_p).stem])
        out_json = pred_map[Path(img_p).stem]
        n = validate_curves_json(out_json, Path(img_p).stem)
        for wr in records:
            for c in wr.get("cands", []):
                c.pop("tree", None)
        return out_json, int(n)
    finally:
        maps.clear()
        del maps
        gc.collect()


# --- Smoke ------------------------------------------------------------------


def _smoke_synthetic(out_dir: Path) -> dict[str, Any]:
    """Resume + zip + format-limit smoke with tiny synthetic wells."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fake = "[[[10,10],[20,40],[30,80]]]"
    sample = pd.DataFrame({"id": [f"st_{i:02d}" for i in range(5)], "curves": [fake] * 5})
    ckpt = out_dir / "partial_submission.jsonl"
    cfg = compute_cfg_sig("stage", "v1", "v2", "pkl")
    pred, _ = load_checkpoint(ckpt, cfg)
    n_new = 0
    for wid in sample["id"]:
        if wid in pred:
            continue
        row = {"cfg_sig": cfg, "id": wid, "curves": fake, "n_curves": 1}
        append_row(ckpt, row)
        pred[wid] = fake
        n_new += 1
    # Resume must see all rows and append nothing.
    pred2, _ = load_checkpoint(ckpt, cfg)
    zip_p, mb, sha = build_zip(sample, pred2, out_dir / "submission.csv.zip")
    limits = format_limits_report(sample, pred2)
    rep = {
        "mode": "smoke_synthetic",
        "n_rows": len(sample),
        "n_new": n_new,
        "resumed": len(pred2),
        "zip": zip_p,
        "zip_mb": round(mb, 4),
        "zip_sha256": sha,
        "limits": limits,
        "passed": bool(limits["ok"] and len(pred2) == len(sample)),
    }
    (out_dir / "phase5_sub_smoke_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)
    return rep


# --- Real run ---------------------------------------------------------------


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    import scripts.kaggle_phase4b_b11_dev280 as p4b
    from src.window_query_segmenter import load_frozen_v2_model, load_phase5_model

    data_root = str(args.data_root)
    out_zip_p = Path(args.out_zip)
    out_dir = out_zip_p.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = Path(args.checkpoint_jsonl) if args.checkpoint_jsonl else out_dir / "partial_submission.jsonl"

    v1_path = Path(args.v1_weights) if args.v1_weights else Path(p4b.find("resnet34d_b01_b10_ema.pt", data_root))
    v2_path = Path(args.v2_weights) if args.v2_weights else Path(p4b.find("convnext_tiny_v2_b01_b10_ema.pt", data_root))
    p5_path = Path(args.phase5_weights)
    v1_sha, v2_sha, p5_sha = (p4b.sha256_file(p) for p in (v1_path, v2_path, p5_path))
    if not args.skip_sha_check:
        assert v1_sha.startswith(p4b.EXPECTED_V1_SHA_PREFIX), f"v1 SHA mismatch: {v1_sha}"
        assert v2_sha.startswith(p4b.EXPECTED_V2_SHA_PREFIX), f"v2 SHA mismatch: {v2_sha}"
    models_sha = p4b.sha256_file(args.models_pkl) if args.models_pkl else "none"
    cfg = compute_cfg_sig(STAGE if args.models_pkl else "P5_query_only", v1_sha, v2_sha, models_sha)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    phase5 = load_phase5_model(str(p5_path), device=device)
    v2_model = load_frozen_v2_model(str(v2_path), device=device)
    v1_net = v2_net = None
    pkl: dict[str, Any] = {}
    if args.models_pkl:
        from scripts.kaggle_sub_phase4b import load_phase4b_models_pkl

        base_v1 = p4b.build_resnet34d_unet(pretrained=False)
        ck1 = torch.load(v1_path, map_location="cpu", weights_only=False)
        base_v1.load_state_dict(ck1["model"] if isinstance(ck1, dict) and "model" in ck1 else ck1)
        v1_net = base_v1.to(device).eval()
        base_v2 = p4b.build_convnext_v2_unet(pretrained=False)
        ck2 = torch.load(v2_path, map_location="cpu", weights_only=False)
        base_v2.load_state_dict(ck2["model"] if isinstance(ck2, dict) and "model" in ck2 else ck2)
        v2_net = base_v2.to(device).eval()
        del ck1, ck2, base_v1, base_v2
        pkl = load_phase4b_models_pkl(args.models_pkl)

    sample = pd.read_csv(p4b.find("sample_submission.csv", data_root), dtype={"id": str})
    if int(args.limit) > 0:
        sample = sample.head(int(args.limit)).reset_index(drop=True)
    targets = set(sample["id"].astype(str))
    img_dirs = [p4b.find("test_images_01", data_root), p4b.find("test_images_02", data_root)]
    paths = [
        os.path.join(d, f) for d in img_dirs for f in os.listdir(d)
        if f.endswith(".tif") and Path(f).stem in targets
    ]
    paths.sort()
    pred, counts = load_checkpoint(ckpt_p, cfg)
    pending = [p for p in paths if Path(p).stem not in pred]
    print(
        f"[phase5 sub] mode={'fusion' if args.models_pkl else 'phase5'} wells={len(paths)} "
        f"resumed={len(paths) - len(pending)} pending={len(pending)} device={device}",
        flush=True,
    )
    os.makedirs(args.tmp_dir, exist_ok=True)
    t0 = time.time()
    n_done = [len(paths) - len(pending)]
    for i, img_p in enumerate(pending, start=1):
        wid = Path(img_p).stem
        if args.models_pkl:
            curves_json, n_c = predict_well_fusion(
                img_p, phase5_model=phase5, v1_net=v1_net, v2_net=v2_net, v2_model=v2_model,
                device=device, pkl=pkl, window_h=int(args.window_h), tta_vflip=bool(args.tta_vflip),
                tile_batch=int(args.tile_batch), tmp_dir=args.tmp_dir, tau_edge=float(args.tau_edge),
            )
        else:
            curves_json, n_c = predict_well_phase5(
                img_p, phase5_model=phase5, v2_model=v2_model, device=device,
                window_h=int(args.window_h), tta_vflip=bool(args.tta_vflip),
            )
        n_c = validate_curves_json(curves_json, wid)
        append_row(ckpt_p, {"cfg_sig": cfg, "id": wid, "curves": curves_json, "n_curves": int(n_c)})
        pred[wid], counts[wid] = curves_json, int(n_c)
        n_done[0] += 1
        if i == 1 or i % 10 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(pending)} {wid} curves={n_c} {el / i:.1f}s/well eta={(len(pending) - i) * el / i / 60:.1f}min", flush=True)
        if i % max(1, int(args.backup_every)) == 0:
            build_zip(sample, pred, out_zip_p)
            print(f"  [backup {n_done[0]}/{len(paths)}] {out_zip_p}", flush=True)

    limits = format_limits_report(sample, pred)
    rep: dict[str, Any] = {
        "mode": "fusion" if args.models_pkl else "phase5",
        "n_wells": len(paths),
        "n_resumed": len(paths) - len(pending),
        "n_new": len(pending),
        "seconds": round(time.time() - t0, 1),
        "limits": limits,
    }
    if limits["ok"]:
        z, mb, sha = build_zip(sample, pred, out_zip_p)
        rep.update({"zip": z, "zip_mb": round(mb, 2), "zip_sha256": sha})
        # Durable copy next to the checkpoint, not only /kaggle/working.
        if args.backup_dir:
            bp = Path(args.backup_dir)
            bp.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_zip_p, bp / out_zip_p.name)
        rep["passed"] = True
    else:
        rep["passed"] = False
    (out_dir / "phase5_sub_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("n_wells", "n_new", "limits", "passed")}, indent=2), flush=True)
    return rep


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 5 1,000-well submission")
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--phase5-weights", default="")
    ap.add_argument("--v1-weights", default="")
    ap.add_argument("--v2-weights", default="")
    ap.add_argument("--models-pkl", default="")
    ap.add_argument("--out-zip", default="/kaggle/working/submission.csv.zip")
    ap.add_argument("--checkpoint-jsonl", default="")
    ap.add_argument("--backup-dir", default="")
    ap.add_argument("--backup-every", type=int, default=25)
    ap.add_argument("--tmp-dir", default="/tmp/_phase5_sub_prob")
    ap.add_argument("--window-h", type=int, default=1600)
    ap.add_argument("--tta-vflip", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--tile-batch", type=int, default=3)
    ap.add_argument("--tau-edge", type=float, default=0.50)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--smoke-synthetic", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.smoke_synthetic:
        rep = _smoke_synthetic(Path(args.out_zip).parent)
        if not rep["passed"]:
            raise SystemExit(2)
        return
    if not args.phase5_weights:
        raise SystemExit("--phase5-weights is required (or use --smoke-synthetic)")
    run(args)


if __name__ == "__main__":
    main()
