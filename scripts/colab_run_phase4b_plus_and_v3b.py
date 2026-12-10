"""Colab G4/A100/L4 & Local GPU orchestrator for `Phase 4b+` 4-arm ablation and `v3-B` embedding pilot."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import zipfile

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.colab_run_phase4b_eval_and_submit import (
    DEFAULT_V1,
    DEFAULT_V2,
    DRIVE_ROOT,
    EXPECTED_V1_SHA_PREFIX,
    EXPECTED_V2_SHA_PREFIX,
    ZIPS_DIR,
    _compile_native_libs,
    _download_kaggle_zip,
    _ensure_packages_and_rustc,
    _install_kaggle_credentials,
    _read_ram_gb,
    _resolve_weights,
    _stream_extract_zip,
    should_extract_train_b11_b12_member,
)

RESULTS_DATASET_ID = "adamppal/rogii-phase4b-plus-results"
B01_B10_CSV_NAMES = {f"train_curves_b{i:02d}.csv" for i in range(1, 11)}
B01_B10_IMG_DIRS = {f"train_images_b{i:02d}" for i in range(1, 11)}


def should_extract_b01_b10_member(member_name: str) -> bool:
    """Include ONLY `train_curves_b01..b10.csv` and `train_images_b01..b10/*.tif`."""
    if not member_name or member_name.endswith("/"):
        return False
    norm = member_name.lstrip("./")
    if not norm:
        return False
    parts = PurePosixPath(norm).parts
    if any(p.startswith(".") or p == "__MACOSX" or p.startswith("train_masks_") for p in parts):
        return False
    if parts[-1] in B01_B10_CSV_NAMES:
        return True
    return parts[-1].endswith(".tif") and any(p in B01_B10_IMG_DIRS for p in parts[:-1])


def should_extract_metric_only_member(member_name: str) -> bool:
    """Include ONLY `metric.py`, `metric_native.rs`, `AGENTS.md` from test zip."""
    if not member_name or member_name.endswith("/"):
        return False
    norm = member_name.lstrip("./")
    if not norm:
        return False
    parts = PurePosixPath(norm).parts
    if any(p.startswith(".") or p == "__MACOSX" for p in parts):
        return False
    return parts[-1] in {"metric.py", "metric_native.rs", "AGENTS.md"}


def choose_gpu_profile(vram_gb: float, ram_gb: float, cpu_count: int) -> dict[str, int]:
    """Return safe inference/training profile sized for GPU VRAM, host RAM, and CPUs."""
    v = float(vram_gb)
    r = float(ram_gb)
    cpus = max(2, int(cpu_count))
    if v >= 40.0:
        tile_batch, micro_batch, grad_accum = 6, 8, 1
    elif v >= 20.0:
        tile_batch, micro_batch, grad_accum = 4, 4, 2
    else:
        tile_batch, micro_batch, grad_accum = 2, 2, 4

    if r >= 38.0:
        cpu_workers = min(6, max(2, cpus - 2))
        max_inflight = cpu_workers + 2
    elif r >= 22.0:
        cpu_workers = min(3, max(2, cpus - 1))
        max_inflight = cpu_workers + 1
    else:
        cpu_workers = 2
        max_inflight = 3

    return {
        "tile_batch": tile_batch,
        "cpu_workers": cpu_workers,
        "max_inflight": max_inflight,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
    }


def _detect_vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return float(props.total_memory) / (1024.0 ** 3)
    except Exception:
        pass
    return 16.0


def _upload_plus_reports_to_kaggle(run_dir: Path) -> None:
    try:
        stage = Path("/content/_p4bp_results_upload")
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True, exist_ok=True)
        copied = 0
        for fn in (
            "phase4b_plus_report.txt",
            "phase4b_plus_summary.json",
            "claude_diagnostics_report.txt",
            "claude_diagnostics_summary.json",
            "b11_oracle_and_oof_report.txt",
            "b11_stage_checkpoint.json",
            "dev280_progress_checkpoint.json",
            "progress_heartbeat.json",
            "V3B_STOPGATE_DECISION.json",
            "v3b_stopgate_report.txt",
            "v3b_train_log.json",
            "CRASH_TRACEBACK.txt",
        ):
            src = run_dir / fn
            if src.is_file():
                shutil.copy2(src, stage / fn)
                copied += 1
        pkl = run_dir / "phase4b_plus_models.pkl"
        if pkl.is_file() and pkl.stat().st_size < 150 * 1024 * 1024:
            shutil.copy2(pkl, stage / pkl.name)
            copied += 1
        if copied == 0:
            return
        meta = {
            "title": "rogii-phase4b-plus-results",
            "id": RESULTS_DATASET_ID,
            "licenses": [{"name": "other"}],
        }
        (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        r = subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(stage), "-m", "update phase4b+ / v3b results", "--dir-mode", "zip"],
            capture_output=True, text=True, check=False,
        )
        out = (r.stdout + "\n" + r.stderr).strip()
        if (r.returncode != 0) or ("error" in out.lower()):
            r2 = subprocess.run(
                ["kaggle", "datasets", "create", "-p", str(stage), "--dir-mode", "zip"],
                capture_output=True, text=True, check=False,
            )
            print(f"Kaggle dataset create fallback rc={r2.returncode}: {(r2.stdout + ' ' + r2.stderr).strip()}", flush=True)
        else:
            print(f"Kaggle dataset version rc={r.returncode}: {out}", flush=True)
    except Exception as exc:
        print(f"WARN: Kaggle upload skipped: {exc}", flush=True)


def run_orchestrator(
    mode: str = "phase4b-plus",
    data_root: Path = Path("/content/rogii_p4bp_data"),
    drive_root: Path = DRIVE_ROOT,
    out_dir: Path | None = None,
    v1_weights: str = "",
    v2_weights: str = "",
    epochs: int = 2,
    wells_per_epoch: int = 400,
) -> None:
    run_dir = out_dir or (drive_root / "runs" / "phase4b_plus")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "CRASH_TRACEBACK.txt").unlink(missing_ok=True)
    if (drive_root / ".secrets" / "kaggle.json").is_file():
        _install_kaggle_credentials()
    _ensure_packages_and_rustc()

    prof = choose_gpu_profile(_detect_vram_gb(), _read_ram_gb(), os.cpu_count() or 4)
    print(f"GPU/Host profile: {prof} | mode={mode}", flush=True)

    train_zip = _download_kaggle_zip("asimandia/rogii-wellbore-train", ZIPS_DIR, "rogii-wellbore-train.zip")
    test_zip = _download_kaggle_zip("asimandia/rogii-wellbore-test", ZIPS_DIR, "rogii-wellbore-test.zip")

    _stream_extract_zip(test_zip, data_root, should_extract_metric_only_member, label="metric")
    _stream_extract_zip(train_zip, data_root, should_extract_train_b11_b12_member, label="b11_b12")
    if mode in ("v3b-pilot", "all"):
        _stream_extract_zip(train_zip, data_root, should_extract_b01_b10_member, label="b01_b10")
    _compile_native_libs(REPO_DIR, data_root)

    v1_p = Path(v1_weights) if v1_weights else _resolve_weights(
        DEFAULT_V1, "resnet34d_b01_b10_ema.pt", EXPECTED_V1_SHA_PREFIX, "adamppal/rogii-v1-weights", data_root
    )
    v2_p = Path(v2_weights) if v2_weights else _resolve_weights(
        DEFAULT_V2, "convnext_tiny_v2_b01_b10_ema.pt", EXPECTED_V2_SHA_PREFIX, "adamppal/rogii-v2-weights", data_root
    )

    if mode in ("phase4b-plus", "all"):
        cmd_p4bp = [
            sys.executable, "-u", str(REPO_DIR / "scripts" / "kaggle_phase4b_plus_ablation.py"),
            "--out-dir", str(run_dir),
            "--data-root", str(data_root),
            "--v1-weights", str(v1_p),
            "--v2-weights", str(v2_p),
            "--cpu-workers", str(prof["cpu_workers"]),
            "--max-inflight", str(prof["max_inflight"]),
            "--tile-batch", str(prof["tile_batch"]),
        ]
        print("RUN:", " ".join(cmd_p4bp), flush=True)
        subprocess.run(cmd_p4bp, check=True, cwd=str(REPO_DIR))
        _upload_plus_reports_to_kaggle(run_dir)

    if mode in ("v3b-pilot", "all"):
        v3b_dir = run_dir / "v3b_pilot"
        v3b_dir.mkdir(parents=True, exist_ok=True)
        cmd_train = [
            sys.executable, "-u", str(REPO_DIR / "scripts" / "train_v3b_embedding.py"),
            "--data-root", str(data_root),
            "--out-dir", str(v3b_dir),
            "--v2-weights", str(v2_p),
            "--epochs", str(epochs),
            "--wells-per-epoch", str(wells_per_epoch),
            "--micro-batch", str(prof["micro_batch"]),
            "--grad-accum", str(prof["grad_accum"]),
        ]
        print("RUN:", " ".join(cmd_train), flush=True)
        subprocess.run(cmd_train, check=True, cwd=str(REPO_DIR))
        for fn in ("v3b_train_log.json",):
            if (v3b_dir / fn).is_file():
                shutil.copy2(v3b_dir / fn, run_dir / fn)

        v3b_ema = v3b_dir / "convnext_tiny_v3b_emb12_ema.pt"
        cmd_sg = [
            sys.executable, "-u", str(REPO_DIR / "scripts" / "eval_v3b_stopgate.py"),
            "--data-root", str(data_root),
            "--out-dir", str(run_dir),
            "--v3b-weights", str(v3b_ema),
            "--v1-weights", str(v1_p),
            "--cpu-workers", str(prof["cpu_workers"]),
            "--max-inflight", str(prof["max_inflight"]),
            "--tile-batch", str(max(2, min(4, prof["tile_batch"]))),
        ]
        print("RUN:", " ".join(cmd_sg), flush=True)
        subprocess.run(cmd_sg, check=True, cwd=str(REPO_DIR))
        _upload_plus_reports_to_kaggle(run_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab/GPU orchestrator for Phase 4b+ and v3-B pilot")
    ap.add_argument("--mode", choices=("phase4b-plus", "v3b-pilot", "all"), default="phase4b-plus")
    ap.add_argument("--data-root", default="/content/rogii_p4bp_data")
    ap.add_argument("--drive-root", default=str(DRIVE_ROOT))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--v1-weights", default="")
    ap.add_argument("--v2-weights", default="")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--wells-per-epoch", type=int, default=400)
    args = ap.parse_args()
    run_orchestrator(
        mode=args.mode,
        data_root=Path(args.data_root),
        drive_root=Path(args.drive_root),
        out_dir=Path(args.out_dir) if args.out_dir else None,
        v1_weights=args.v1_weights,
        v2_weights=args.v2_weights,
        epochs=args.epochs,
        wells_per_epoch=args.wells_per_epoch,
    )


if __name__ == "__main__":
    main()
