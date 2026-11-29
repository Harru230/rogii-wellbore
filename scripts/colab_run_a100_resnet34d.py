"""Colab A100 orchestrator for crash-proof, resumable, Drive-backed ROGII `resnet34d` training & eval."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import time
import zipfile


REPO_DIR = Path(__file__).resolve().parents[1]
DRIVE_ROOT = Path("/content/drive/MyDrive/rogii")
ZIPS_DIR = DRIVE_ROOT / "kaggle_zips"
SECRETS_KAGGLE = DRIVE_ROOT / ".secrets" / "kaggle.json"
OVERFLOW_DIR = DRIVE_ROOT / "data_overflow"
DATA_ROOT = Path("/content/rogii_data")
RUN_DIR = DRIVE_ROOT / "runs" / "resnet34d_b01_b10_full"
SMOKE_DIR = DRIVE_ROOT / "runs" / "_smoke_preflight"

TEST_META_NAMES = {"metric.py", "metric_native.rs", "sample_submission.csv", "AGENTS.md"}
_TRAIN_CURVES_RE = re.compile(r"^train_curves_(b0[1-9]|b10|b12)\.csv$")
_TRAIN_IMG_DIR_RE = re.compile(r"^train_images_(b0[1-9]|b10|b12)$")


def should_extract_train_member(member_name: str) -> bool:
    """Include ONLY b01..b10 and b12 curves/images; skip train_masks_* and b11."""
    if not member_name or member_name.endswith("/"):
        return False
    norm = member_name.lstrip("./")
    if not norm:
        return False
    parts = PurePosixPath(norm).parts
    if any(p.startswith(".") or p == "__MACOSX" or p.startswith("train_masks_") for p in parts):
        return False
    if any("b11" in p for p in parts):
        return False
    fname = parts[-1]
    if _TRAIN_CURVES_RE.match(fname):
        return True
    return any(_TRAIN_IMG_DIR_RE.match(p) for p in parts[:-1])


def should_extract_test_member(member_name: str) -> bool:
    """Include ONLY official metric/sample metadata from test zip during train+eval."""
    if not member_name or member_name.endswith("/"):
        return False
    norm = member_name.lstrip("./")
    if not norm:
        return False
    parts = PurePosixPath(norm).parts
    if any(p.startswith(".") or p == "__MACOSX" for p in parts):
        return False
    return parts[-1] in TEST_META_NAMES


def _free_gb(path: Path) -> float:
    probe = path if path.exists() else path.parent
    return shutil.disk_usage(probe).free / (1024.0 ** 3)


def _is_valid_zip_directory(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return len(zf.infolist()) > 0
    except Exception:
        return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _install_kaggle_credentials() -> None:
    if not SECRETS_KAGGLE.is_file():
        raise FileNotFoundError(f"Missing Kaggle credentials at {SECRETS_KAGGLE}")
    payload = SECRETS_KAGGLE.read_bytes()
    for dst in (Path.home() / ".config" / "kaggle" / "kaggle.json", Path.home() / ".kaggle" / "kaggle.json"):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload)
        os.chmod(dst, 0o600)


def _ensure_packages_and_rustc() -> None:
    import importlib.util

    for mod_name, pip_name in (("kaggle", "kaggle"), ("timm", "timm")):
        if importlib.util.find_spec(mod_name) is None:
            print(f"Installing {pip_name} ...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)
    if shutil.which("rustc") is None and not (Path.home() / ".cargo" / "bin" / "rustc").is_file():
        print("Installing rustc via apt-get (for 20x faster official metric_native.so)...", flush=True)
        res = subprocess.run(
            ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rustc"],
            check=False,
        )
        if res.returncode != 0:
            print("WARN: Could not install rustc; falling back to pure-Python metric.", flush=True)


def _download_kaggle_zip(slug: str, dest_dir: Path, expected_zip_name: str) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / expected_zip_name
    if _is_valid_zip_directory(zip_path):
        print(f"Cached valid zip on Drive: {zip_path} ({zip_path.stat().st_size / (1024.0**3):.2f} GiB)", flush=True)
        return zip_path
    if zip_path.exists():
        print(f"Removing incomplete cached zip: {zip_path}", flush=True)
        zip_path.unlink()

    print(f"Downloading {slug} -> {dest_dir} ...", flush=True)
    proc = subprocess.Popen(
        ["kaggle", "datasets", "download", "-q", "-d", slug, "-p", str(dest_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    t0 = time.time()
    while proc.poll() is None:
        time.sleep(20)
        sz_bytes = sum(p.stat().st_size for p in dest_dir.glob("*") if p.is_file() and expected_zip_name.removesuffix(".zip") in p.name)
        print(
            f"  [download] {slug}: {sz_bytes / (1024.0**3):.2f} GiB on Drive ({time.time() - t0:.0f}s)",
            flush=True,
        )
    out = proc.stdout.read() if proc.stdout else ""
    if proc.returncode != 0:
        raise RuntimeError(f"kaggle datasets download failed for {slug} (rc={proc.returncode}):\n{out}")
    if not _is_valid_zip_directory(zip_path):
        cands = [p for p in dest_dir.glob("*.zip") if _is_valid_zip_directory(p) and expected_zip_name.removesuffix(".zip") in p.name]
        if cands:
            zip_path = cands[0]
        else:
            raise RuntimeError(f"Downloaded zip {zip_path} failed directory validation.")
    print(f"Download complete: {zip_path} ({zip_path.stat().st_size / (1024.0**3):.2f} GiB)", flush=True)
    return zip_path


def _stream_extract_zip(zip_path: Path, data_root: Path, filter_fn, label: str) -> None:
    data_root.mkdir(parents=True, exist_ok=True)
    extracted, skipped, overflowed = 0, 0, 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [zi for zi in zf.infolist() if filter_fn(zi.filename)]
        print(f"Extracting {len(infos)} selected files from {zip_path.name} ({label}) -> {data_root}", flush=True)
        for idx, zi in enumerate(infos, start=1):
            rel = Path(*PurePosixPath(zi.filename.lstrip("./")).parts)
            dst = data_root / rel
            if dst.exists() and dst.stat().st_size == zi.file_size:
                skipped += 1
                continue

            if not dst.parent.exists():
                free_gb = _free_gb(data_root)
                is_batch_img_dir = bool(_TRAIN_IMG_DIR_RE.match(dst.parent.name))
                min_needed_gb = 26.0 if is_batch_img_dir else 18.0
                if free_gb < min_needed_gb:
                    ov_dir = OVERFLOW_DIR / rel.parent
                    ov_dir.mkdir(parents=True, exist_ok=True)
                    dst.parent.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.parent.exists() and not dst.parent.is_symlink():
                        os.symlink(ov_dir, dst.parent)
                        overflowed += 1
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)

            target_write = dst
            if idx % 100 == 0 and _free_gb(data_root) < 18.0:
                ov_file = OVERFLOW_DIR / rel
                ov_file.parent.mkdir(parents=True, exist_ok=True)
                target_write = ov_file
                overflowed += 1

            tmp_write = Path(f"{target_write}.part")
            with zf.open(zi, "r") as src, open(tmp_write, "wb") as out_f:
                shutil.copyfileobj(src, out_f, length=16 * 1024 * 1024)
            os.replace(tmp_write, target_write)
            if target_write != dst:
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                os.symlink(target_write, dst)
            extracted += 1
            if extracted % 500 == 0:
                print(
                    f"  [extract:{label}] {idx}/{len(infos)} (extracted={extracted}, skipped={skipped}, /content_free={_free_gb(data_root):.1f} GiB)",
                    flush=True,
                )
    print(f"Extraction finished ({label}): extracted={extracted}, skipped={skipped}, overflow_links={overflowed}, /content_free={_free_gb(data_root):.1f} GiB", flush=True)


def _find_one(name: str, root: Path) -> Path:
    for dp, dns, fns in os.walk(root, followlinks=True):
        if name in fns or name in dns:
            return Path(dp) / name
    raise FileNotFoundError(f"{name} not found under {root}")


def _compile_native_libs(repo_dir: Path, data_root: Path) -> None:
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo" / "bin" / "rustc")
    if not Path(rustc).is_file():
        print("WARN: rustc missing — skipping native metric compilation.", flush=True)
        return
    repo_rs = repo_dir / "src" / "metric_native.rs"
    repo_so = repo_dir / "src" / "libmetric_native.so"
    subprocess.run([rustc, "--crate-type", "cdylib", "-C", "opt-level=3", str(repo_rs), "-o", str(repo_so)], check=True)
    print(f"Compiled {repo_so}", flush=True)

    metric_py = _find_one("metric.py", data_root)
    data_rs = metric_py.parent / "metric_native.rs"
    if data_rs.is_file():
        data_so = metric_py.parent / "libmetric_native.so"
        subprocess.run([rustc, "--crate-type", "cdylib", "-C", "opt-level=3", str(data_rs), "-o", str(data_so)], check=True)
        print(f"Compiled {data_so}", flush=True)


def stage_setup() -> None:
    import torch

    assert torch.cuda.is_available(), "CUDA GPU is required on Colab runtime! Select A100/L4 GPU."
    p = torch.cuda.get_device_properties(0)
    mem_gb = p.total_memory / (1024.0 ** 3)
    ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024.0 ** 3)
    print(
        f"=== COLAB SETUP === GPU={p.name} ({mem_gb:.1f} GB VRAM) | CPU={os.cpu_count()} | RAM={ram_gb:.1f} GB | "
        f"/content_free={_free_gb(Path('/content')):.1f} GiB | Drive_free={_free_gb(DRIVE_ROOT):.1f} GiB",
        flush=True,
    )
    if not DRIVE_ROOT.parent.exists():
        raise RuntimeError(f"Google Drive is not mounted at {DRIVE_ROOT.parent}")
    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    _install_kaggle_credentials()
    _ensure_packages_and_rustc()

    test_zip = _download_kaggle_zip("asimandia/rogii-wellbore-test", ZIPS_DIR, "rogii-wellbore-test.zip")
    train_zip = _download_kaggle_zip("asimandia/rogii-wellbore-train", ZIPS_DIR, "rogii-wellbore-train.zip")

    _stream_extract_zip(test_zip, DATA_ROOT, should_extract_test_member, "test-meta")
    _stream_extract_zip(train_zip, DATA_ROOT, should_extract_train_member, "train-b01..b10,b12")

    for i in range(1, 11):
        _find_one(f"train_curves_b{i:02d}.csv", DATA_ROOT)
        _find_one(f"train_images_b{i:02d}", DATA_ROOT)
    b12_csv = _find_one("train_curves_b12.csv", DATA_ROOT)
    _find_one("train_images_b12", DATA_ROOT)
    metric_py = _find_one("metric.py", DATA_ROOT)

    _compile_native_libs(REPO_DIR, DATA_ROOT)

    print("Running crosscheck.py parity verification ...", flush=True)
    chk = subprocess.run(
        [
            sys.executable,
            str(REPO_DIR / "crosscheck.py"),
            "--csv", str(b12_csv),
            "--metric-path", str(metric_py),
            "--limit", "25",
        ],
        cwd=str(REPO_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    print(chk.stdout.strip(), flush=True)
    assert "SHODA" in chk.stdout, f"crosscheck failed:\n{chk.stdout}\n{chk.stderr}"
    print("COLAB SETUP + DATA STAGING + METRIC CROSSCHECK PASSED.", flush=True)


def stage_smoke() -> None:
    import torch

    shutil.rmtree(SMOKE_DIR, ignore_errors=True)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    train_script = REPO_DIR / "scripts" / "train_a6000_resnet34d_full.py"

    print("=== SMOKE PHASE A: 3 chunks across 2 mini-epochs on b01 + Drive backup ===", flush=True)
    subprocess.run(
        [
            sys.executable, "-u", str(train_script),
            "--mode", "train",
            "--data-root", str(DATA_ROOT),
            "--batches", "b01",
            "--epochs", "2",
            "--wells-per-epoch", "32",
            "--save-every-chunks", "1",
            "--stop-after-chunks", "3",
            "--num-workers", "2",
            "--out-dir", str(SMOKE_DIR),
        ],
        cwd=str(REPO_DIR),
        check=True,
    )
    for req in ("last.pt", "last_prev.pt", "run_manifest.json", "epoch_1.pt"):
        assert (SMOKE_DIR / req).is_file() and (SMOKE_DIR / req).stat().st_size > 0, f"Missing smoke artifact {req}"

    print("=== SMOKE PHASE B: Auto-resume from Drive + EMA proof + 2-well b12 eval ===", flush=True)
    subprocess.run(
        [
            sys.executable, "-u", str(train_script),
            "--mode", "both",
            "--data-root", str(DATA_ROOT),
            "--batches", "b01",
            "--epochs", "2",
            "--wells-per-epoch", "32",
            "--auto-resume",
            "--eval-limit", "2",
            "--eval-workers", "2",
            "--out-dir", str(SMOKE_DIR),
        ],
        cwd=str(REPO_DIR),
        check=True,
    )
    assert (SMOKE_DIR / "resnet34d_b01_b10_ema.pt").is_file()
    rep_p = SMOKE_DIR / "eval_dev280_report.txt"
    assert rep_p.is_file() and "STRICT [nested]" in rep_p.read_text(encoding="utf-8")

    sys.path.insert(0, str(REPO_DIR / "scripts"))
    import train_a6000_resnet34d_full as m

    ck = torch.load(SMOKE_DIR / "last.pt", map_location="cpu", weights_only=False)
    diff = m.compute_ema_vs_raw_max_diff(ck["model"], ck["raw_model"])
    assert ck.get("is_ema") is True and diff > 0.0, f"Bad EMA check: is_ema={ck.get('is_ema')}, diff={diff}"
    print(f"Verified EMA weights loaded: is_ema=True, max_diff={diff:.6f}", flush=True)

    shutil.rmtree(SMOKE_DIR, ignore_errors=True)
    print("COLAB PREFLIGHT SMOKE TEST PASSED — SAFE TO LAUNCH 6-EPOCH RUN", flush=True)


def _run_subprocess_teed(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    lines_since_sync = 0
    last_sync_t = time.time()
    with open(log_path, "a", encoding="utf-8") as lf:
        for line in proc.stdout:
            clean = line.rstrip("\n")
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            sys.stdout.write(clean + "\n")
            sys.stdout.flush()
            lf.write(f"[{ts}] {clean}\n")
            lines_since_sync += 1
            if lines_since_sync >= 10 or (time.time() - last_sync_t) >= 15.0:
                lf.flush()
                os.fsync(lf.fileno())
                lines_since_sync = 0
                last_sync_t = time.time()
        lf.flush()
        os.fsync(lf.fileno())
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")


def stage_run_all() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    train_script = REPO_DIR / "scripts" / "train_a6000_resnet34d_full.py"
    log_path = RUN_DIR / "train_eval_live.log"
    ema_weights = RUN_DIR / "resnet34d_b01_b10_ema.pt"
    eval_report = RUN_DIR / "eval_dev280_report.txt"

    if not ema_weights.is_file():
        print("=== SUBPROCESS 1/2: FULL 6-EPOCH RESNET34D TRAINING (b01..b10, Drive backup every 40 chunks) ===", flush=True)
        _run_subprocess_teed(
            [
                sys.executable, "-u", str(train_script),
                "--mode", "train",
                "--data-root", str(DATA_ROOT),
                "--out-dir", str(RUN_DIR),
                "--auto-resume",
                "--save-every-chunks", "40",
                "--num-workers", "4",
            ],
            log_path,
        )
    else:
        print(f"Found existing final EMA weights -> skipping training: {ema_weights}", flush=True)

    assert ema_weights.is_file() and ema_weights.stat().st_size > 0, f"Final EMA weights missing: {ema_weights}"

    if not eval_report.is_file():
        print("=== SUBPROCESS 2/2: ISOLATED b12 DEV280 [NESTED] EVAL (fresh OS process, resumable every 40 wells) ===", flush=True)
        _run_subprocess_teed(
            [
                sys.executable, "-u", str(train_script),
                "--mode", "eval",
                "--data-root", str(DATA_ROOT),
                "--out-dir", str(RUN_DIR),
                "--weights", str(ema_weights),
                "--eval-workers", "8",
            ],
            log_path,
        )
    else:
        print(f"Found existing eval report -> skipping eval: {eval_report}", flush=True)

    assert eval_report.is_file() and eval_report.stat().st_size > 0, f"Evaluation report missing: {eval_report}"
    ema_sha = _sha256_file(ema_weights)
    summary = {
        "utc_completed": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "ema_weights": str(ema_weights),
        "ema_sha256": ema_sha,
        "eval_report": str(eval_report),
    }
    (RUN_DIR / "DONE_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.sync()
    print("\n=== FINAL DEV280 NESTED REPORT ===", flush=True)
    print(eval_report.read_text(encoding="utf-8"), flush=True)
    print("FULL 6-EPOCH TRAIN + DEV280 NESTED EVAL COMPLETE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab A100 orchestrator for ROGII resnet34d training & evaluation")
    ap.add_argument("--stage", choices=["setup", "smoke", "run-all"], required=True)
    args = ap.parse_args()
    if args.stage == "setup":
        stage_setup()
    elif args.stage == "smoke":
        stage_smoke()
    elif args.stage == "run-all":
        stage_run_all()


if __name__ == "__main__":
    main()
