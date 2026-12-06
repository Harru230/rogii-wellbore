"""Colab L4/A100 High-RAM orchestrator for Phase 4b-1 (b11->dev280) + Phase 4b-2 (1,000 test wells + auto-submit)."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import time
import zipfile

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_DIR = Path(__file__).resolve().parents[1]
DRIVE_ROOT = Path("/content/drive/MyDrive/rogii")
ZIPS_DIR = DRIVE_ROOT / "kaggle_zips"
SECRETS_KAGGLE = DRIVE_ROOT / ".secrets" / "kaggle.json"
OVERFLOW_DIR = DRIVE_ROOT / "data_overflow"
DATA_ROOT = Path("/content/rogii_p4b_data")
RUN_DIR = DRIVE_ROOT / "runs" / "phase4b"
SMOKE_DIR = Path("/content/_smoke_p4b")

DEFAULT_V1 = DRIVE_ROOT / "runs" / "resnet34d_b01_b10_full" / "resnet34d_b01_b10_ema.pt"
DEFAULT_V2 = DRIVE_ROOT / "runs" / "convnext_tiny_v2_b01_b10" / "convnext_tiny_v2_b01_b10_ema.pt"
EXPECTED_V1_SHA_PREFIX = "87af2f3f"
EXPECTED_V2_SHA_PREFIX = "c4987bd4"
COMPETITION_SLUG = "rogii-2-wellbore-curve-tracing"
RESULTS_DATASET_ID = "adamppal/rogii-phase4b-results"

TEST_META_NAMES = {"metric.py", "metric_native.rs", "sample_submission.csv", "AGENTS.md"}
CAND_SUB_STAGES = (
    "P4B_2_mcf_k2",
    "P4B_3_c10_rank2r",
    "P4B_4_c4b_dual_rank2r",
    "P4B_5_full_union_rank2r",
)
CAND_SIMPLICITY_ORDER = CAND_SUB_STAGES


def should_extract_train_b11_b12_member(member_name: str) -> bool:
    """Include ONLY train_curves_b11/b12.csv and train_images_b11/b12/* (skip b01..b10 and train_masks_*)."""
    if not member_name or member_name.endswith("/"):
        return False
    norm = member_name.lstrip("./")
    if not norm:
        return False
    parts = PurePosixPath(norm).parts
    if any(p.startswith(".") or p == "__MACOSX" or p.startswith("train_masks_") for p in parts):
        return False
    if parts[-1] in ("train_curves_b11.csv", "train_curves_b12.csv"):
        return True
    return any(p in ("train_images_b11", "train_images_b12") for p in parts[:-1])


def should_extract_test_full_member(member_name: str) -> bool:
    """Include metric/sample metadata plus .tif images in test_images_01 and test_images_02."""
    if not member_name or member_name.endswith("/"):
        return False
    norm = member_name.lstrip("./")
    if not norm:
        return False
    parts = PurePosixPath(norm).parts
    if any(p.startswith(".") or p == "__MACOSX" for p in parts):
        return False
    if parts[-1] in TEST_META_NAMES:
        return True
    return parts[-1].endswith(".tif") and any(p in ("test_images_01", "test_images_02") for p in parts[:-1])


def _read_ram_gb() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    return 16.0


def choose_worker_profile(ram_gb: float, cpu_count: int) -> tuple[int, int, int]:
    """Return safe (cpu_workers, max_inflight, base_tile_batch) sized for runtime RAM and CPUs."""
    cpus = max(2, int(cpu_count))
    if ram_gb >= 38.0:
        cw = min(6, max(2, cpus - 2))
        return cw, cw + 2, 3
    if ram_gb >= 22.0:
        cw = min(3, max(2, cpus - 1))
        return cw, cw + 1, 3
    return 2, 3, 2


def choose_gpu_tile_batch(vram_gb: float, base_batch: int = 3) -> int:
    """Scale GPU inference tile batch (2*bs stacked for V-flip TTA): L4/A100 -> 6 (12 tiles), T4 -> 3 (6 tiles)."""
    if float(vram_gb) >= 20.0:
        return 6
    if float(vram_gb) >= 14.0:
        return 3
    return 2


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


def _find_one(name: str, root: Path) -> Path:
    for dp, dns, fns in os.walk(root, followlinks=True):
        if name in fns or name in dns:
            return Path(dp) / name
    raise FileNotFoundError(f"{name} not found under {root}")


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

    for mod_name, pip_name in (("kaggle", "kaggle"), ("timm", "timm"), ("lightgbm", "lightgbm")):
        if importlib.util.find_spec(mod_name) is None:
            print(f"Installing {pip_name} ...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)
    if shutil.which("rustc") is None and not (Path.home() / ".cargo" / "bin" / "rustc").is_file():
        print("Installing rustc via apt-get ...", flush=True)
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
        zip_path.unlink()
    print(f"Downloading {slug} -> {dest_dir} ...", flush=True)
    subprocess.run(["kaggle", "datasets", "download", "-q", "-d", slug, "-p", str(dest_dir)], check=True)
    assert _is_valid_zip_directory(zip_path), f"Downloaded zip {zip_path} invalid"
    return zip_path


def _resolve_weights(default_path: Path, filename: str, sha_prefix: str, kaggle_slug: str, dest_dir: Path) -> Path:
    candidates: list[Path] = [default_path]
    if DRIVE_ROOT.exists():
        try:
            candidates.append(_find_one(filename, DRIVE_ROOT))
        except FileNotFoundError:
            pass
    for cand in candidates:
        if cand.is_file():
            sha = _sha256_file(cand)
            if sha.startswith(sha_prefix):
                print(f"Verified cached weights: {cand} (sha256={sha[:12]})", flush=True)
                return cand
    dl_dir = dest_dir / "_weights_cache"
    dl_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading weights {kaggle_slug} -> {dl_dir} ...", flush=True)
    subprocess.run(["kaggle", "datasets", "download", "-q", "-d", kaggle_slug, "-p", str(dl_dir), "--unzip", "--force"], check=True)
    found = _find_one(filename, dl_dir)
    sha = _sha256_file(found)
    assert sha.startswith(sha_prefix), f"{filename} SHA mismatch: {sha}"
    return found


def _stream_extract_zip(zip_path: Path, data_root: Path, filter_fn, label: str) -> None:
    data_root.mkdir(parents=True, exist_ok=True)
    extracted, skipped, overflowed = 0, 0, 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [zi for zi in zf.infolist() if filter_fn(zi.filename)]
        print(f"Checking/extracting {len(infos)} selected files from {zip_path.name} ({label}) -> {data_root}", flush=True)
        for idx, zi in enumerate(infos, start=1):
            rel = Path(*PurePosixPath(zi.filename.lstrip("./")).parts)
            dst = data_root / rel
            if dst.exists() and dst.stat().st_size == zi.file_size:
                skipped += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            target_write = dst
            if idx % 100 == 0 and _free_gb(data_root) < 6.0:
                ov_file = OVERFLOW_DIR / "phase4b" / rel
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
            if extracted % 200 == 0:
                print(f"  [extract:{label}] {idx}/{len(infos)} (extracted={extracted}, skipped={skipped})", flush=True)
    print(f"Extraction finished ({label}): extracted={extracted}, skipped={skipped}, overflow_links={overflowed}", flush=True)


def _compile_native_libs(repo_dir: Path, data_root: Path) -> None:
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo" / "bin" / "rustc")
    if not Path(rustc).is_file():
        return
    repo_rs = repo_dir / "src" / "metric_native.rs"
    repo_so = repo_dir / "src" / "libmetric_native.so"
    if repo_rs.is_file():
        subprocess.run([rustc, "--crate-type", "cdylib", "-C", "opt-level=3", str(repo_rs), "-o", str(repo_so)], check=True)
    metric_py = _find_one("metric.py", data_root)
    data_rs = metric_py.parent / "metric_native.rs"
    if data_rs.is_file():
        data_so = metric_py.parent / "libmetric_native.so"
        subprocess.run([rustc, "--crate-type", "cdylib", "-C", "opt-level=3", str(data_rs), "-o", str(data_so)], check=True)


def _upload_small_reports_to_kaggle() -> None:
    try:
        stage = Path("/content/_p4b_results_upload")
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True, exist_ok=True)
        copied = 0
        for fn in (
            "phase4b_dev280_report.txt",
            "phase4b_dev280_summary.json",
            "phase4b_parity_and_errors_report.txt",
            "phase4b_parity_and_errors_summary.json",
            "WINNING_STAGE_SELECTION.json",
            "SUBMISSION_MANIFEST.json",
            "PUBLIC_LB_RESULT.txt",
            "CRASH_TRACEBACK.txt",
        ):
            src = RUN_DIR / fn
            if src.is_file():
                shutil.copy2(src, stage / fn)
                copied += 1
        pkl = RUN_DIR / "phase4b_trained_models.pkl"
        if pkl.is_file() and pkl.stat().st_size < 150 * 1024 * 1024:
            shutil.copy2(pkl, stage / pkl.name)
            copied += 1
        live_log = RUN_DIR / "phase4b_live.log"
        if live_log.is_file():
            tail = "\n".join(live_log.read_text(encoding="utf-8", errors="replace").splitlines()[-120:]) + "\n"
            (stage / "phase4b_live_tail.txt").write_text(tail, encoding="utf-8")
            copied += 1
        if copied > 0:
            meta = {"title": "rogii-phase4b-results", "id": RESULTS_DATASET_ID, "licenses": [{"name": "other"}]}
            (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            r = subprocess.run(
                ["kaggle", "datasets", "version", "-p", str(stage), "-m", "update phase4b results", "--dir-mode", "zip"],
                capture_output=True, text=True, check=False,
            )
            out = (r.stdout + "\n" + r.stderr).strip()
            ok = (r.returncode == 0) and ("error" not in out.lower())
            if not ok:
                r2 = subprocess.run(
                    ["kaggle", "datasets", "create", "-p", str(stage), "--dir-mode", "zip"],
                    capture_output=True, text=True, check=False,
                )
                out2 = (r2.stdout + "\n" + r2.stderr).strip()
                print(f"Kaggle dataset upload (create fallback rc={r2.returncode}): {out2}", flush=True)
            else:
                print(f"Kaggle dataset upload (version rc={r.returncode}): {out}", flush=True)
    except Exception as exc:
        print(f"WARN: report upload skipped: {exc}", flush=True)


def select_winning_p4b_stage(summary: dict, enforce_gates: bool = True) -> dict:
    """Select simplest candidate within 1 SE on `b11` OOF and gate submission vs `D4` (`>= +0.0030 & P > 0.95`)."""
    dev280 = summary["cohorts"]["dev280"]
    d2_pq = float(dev280["P4B_0_d2_c10_ref"]["pq"])
    d4_pq = float(dev280["P4B_1_d4_ens_ref"]["pq"])
    if enforce_gates:
        assert 0.7200 <= d2_pq <= 0.7450, f"P4B_0_d2_c10_ref drifted out of [0.7200, 0.7450]: {d2_pq:.4f}"
        assert 0.7150 <= d4_pq <= 0.7450, f"P4B_1_d4_ens_ref drifted out of [0.7150, 0.7450]: {d4_pq:.4f}"

    oof_pqs = summary.get("oof_pqs", {})
    sel_1se = summary.get("selected_1se_stage")
    has_oof = any(sk in oof_pqs for sk in CAND_SIMPLICITY_ORDER)
    if sel_1se in CAND_SIMPLICITY_ORDER:
        best_stage = str(sel_1se)
        selected_by = "b11_oof_1se_parsimony"
    elif has_oof:
        best_stage = max(
            CAND_SIMPLICITY_ORDER,
            key=lambda sk: (round(float(oof_pqs.get(sk, -1.0)), 6), -CAND_SIMPLICITY_ORDER.index(sk)),
        )
        selected_by = "b11_oof_pq"
    else:
        best_stage = max(
            CAND_SIMPLICITY_ORDER,
            key=lambda sk: (round(float(dev280[sk]["pq"]), 6), -CAND_SIMPLICITY_ORDER.index(sk)),
        )
        selected_by = "dev280_fallback"
    dev280_max_stage = max(
        CAND_SIMPLICITY_ORDER,
        key=lambda sk: (round(float(dev280[sk]["pq"]), 6), -round(float(dev280[sk]["spur"]), 6)),
    )
    best_pq = float(dev280[best_stage]["pq"])
    d4_cmp = dev280[best_stage].get("delta_vs_d4")
    if isinstance(d4_cmp, dict):
        delta_d4 = float(d4_cmp.get("delta", best_pq - d4_pq))
        p_d4 = float(d4_cmp.get("p", 0.0))
        se_d4 = float(d4_cmp.get("se", 0.0))
        ci_d4 = list(d4_cmp.get("ci", [delta_d4, delta_d4]))
    else:
        delta_d4 = best_pq - d4_pq
        p_d4 = 0.0
        se_d4 = 0.0
        ci_d4 = [delta_d4, delta_d4]
    should_submit = (not enforce_gates) or (delta_d4 >= 0.0030 and p_d4 > 0.95)
    return {
        "best_stage": best_stage,
        "selected_by": selected_by,
        "b11_oof_pq": float(oof_pqs.get(best_stage, -1.0)),
        "dev280_max_stage": dev280_max_stage,
        "nested_pq": best_pq,
        "spur": float(dev280[best_stage]["spur"]),
        "d2_ref_pq": d2_pq,
        "d4_ref_pq": d4_pq,
        "delta_vs_d2": best_pq - d2_pq,
        "delta_vs_d4": delta_d4,
        "se_vs_d4": se_d4,
        "ci_vs_d4": ci_d4,
        "p_vs_d4": p_d4,
        "should_submit": should_submit,
    }


def _run_subprocess_teed(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, cwd=str(REPO_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    lines_since_sync, last_sync_t = 0, time.time()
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


def _submit_and_poll_lb(sub_zip: Path, message: str, out_path: Path) -> None:
    print(f"Submitting {sub_zip} -> {COMPETITION_SLUG} ...", flush=True)
    sub_res = subprocess.run(
        ["kaggle", "competitions", "submit", "-c", COMPETITION_SLUG, "-f", str(sub_zip), "-m", message],
        capture_output=True, text=True, check=False,
    )
    print(sub_res.stdout.strip(), flush=True)
    if sub_res.stderr.strip():
        print(sub_res.stderr.strip(), flush=True)
    if sub_res.returncode != 0:
        raise RuntimeError(f"kaggle competitions submit failed (rc={sub_res.returncode})")

    captured = ""
    for attempt in range(1, 9):
        time.sleep(15)
        res = subprocess.run(
            ["kaggle", "competitions", "submissions", "-c", COMPETITION_SLUG, "--csv"],
            capture_output=True, text=True, check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            continue
        lines = [ln for ln in res.stdout.splitlines() if ln.strip() and not ln.startswith("Warning:")]
        csv_text = "\n".join(lines)
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        if not rows:
            continue
        top = rows[0]
        captured = json.dumps({"poll_attempt": attempt, "latest": top, "raw_csv": csv_text}, indent=2) + "\n"
        print(f"  [LB poll {attempt}/8] status={top.get('status')} publicScore={top.get('publicScore')}", flush=True)
        if "COMPLETE" in str(top.get("status", "")).upper() or str(top.get("publicScore", "")).strip():
            break

    out_path.write_text(captured or (sub_res.stdout + "\n" + sub_res.stderr), encoding="utf-8")
    os.sync()
    print(f"Saved Public LB response -> {out_path}", flush=True)


def stage_setup() -> tuple[Path, Path, tuple[int, int, int]]:
    import torch

    assert torch.cuda.is_available(), "CUDA GPU is required on Colab runtime! Select L4 or A100 High-RAM."
    p = torch.cuda.get_device_properties(0)
    mem_vram_gb = p.total_memory / (1024.0 ** 3)
    ram_gb = _read_ram_gb()
    cpu_cnt = os.cpu_count() or 2
    cw, inf, base_tb = choose_worker_profile(ram_gb, cpu_cnt)
    tb = choose_gpu_tile_batch(mem_vram_gb, base_tb)
    profile = (cw, inf, tb)
    print(
        f"=== COLAB PHASE 4B SETUP === GPU={p.name} ({mem_vram_gb:.1f} GB VRAM) | "
        f"RAM={ram_gb:.1f} GiB | CPUs={cpu_cnt} | profile(cpu,inflight,batch)={profile} | "
        f"Drive_free={_free_gb(DRIVE_ROOT):.1f} GiB",
        flush=True,
    )
    if not DRIVE_ROOT.parent.exists():
        raise RuntimeError(f"Google Drive not mounted at {DRIVE_ROOT.parent}")
    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    _install_kaggle_credentials()
    _ensure_packages_and_rustc()
    v1_path = _resolve_weights(DEFAULT_V1, "resnet34d_b01_b10_ema.pt", EXPECTED_V1_SHA_PREFIX, "adamppal/rogii-v1-weights", RUN_DIR)
    v2_path = _resolve_weights(DEFAULT_V2, "convnext_tiny_v2_b01_b10_ema.pt", EXPECTED_V2_SHA_PREFIX, "adamppal/rogii-v2-weights", RUN_DIR)
    return v1_path, v2_path, profile


def stage_run_all(force_eval: bool = False, force_sub: bool = False, auto_submit: bool = True) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RUN_DIR / "phase4b_live.log"
    eval_script = REPO_DIR / "scripts" / "kaggle_phase4b_b11_dev280.py"
    sub_script = REPO_DIR / "scripts" / "kaggle_sub_phase4b.py"
    report_p = RUN_DIR / "phase4b_dev280_report.txt"
    summary_p = RUN_DIR / "phase4b_dev280_summary.json"
    models_pkl = RUN_DIR / "phase4b_trained_models.pkl"
    win_p = RUN_DIR / "WINNING_STAGE_SELECTION.json"
    sub_zip = RUN_DIR / "submission.csv.zip"
    ckpt_p = RUN_DIR / "test_preds_ckpt.jsonl"
    manifest_p = RUN_DIR / "SUBMISSION_MANIFEST.json"
    lb_p = RUN_DIR / "PUBLIC_LB_RESULT.txt"

    v1_path, v2_path, (cw, inf, tb) = stage_setup()
    test_zip = _download_kaggle_zip("asimandia/rogii-wellbore-test", ZIPS_DIR, "rogii-wellbore-test.zip")

    has_existing_eval = (not force_eval) and summary_p.is_file() and models_pkl.is_file()
    if not has_existing_eval:
        train_zip = _download_kaggle_zip("asimandia/rogii-wellbore-train", ZIPS_DIR, "rogii-wellbore-train.zip")
        _stream_extract_zip(train_zip, DATA_ROOT, should_extract_train_b11_b12_member, "train-b11-b12")
        _stream_extract_zip(test_zip, DATA_ROOT, lambda m: Path(m).name in TEST_META_NAMES, "test-meta")
        b12_csv = _find_one("train_curves_b12.csv", DATA_ROOT)
        metric_py = _find_one("metric.py", DATA_ROOT)
        _compile_native_libs(REPO_DIR, DATA_ROOT)
        chk = subprocess.run(
            [sys.executable, str(REPO_DIR / "crosscheck.py"), "--csv", str(b12_csv), "--metric-path", str(metric_py), "--limit", "25"],
            cwd=str(REPO_DIR), capture_output=True, text=True, check=True,
        )
        assert "SHODA" in chk.stdout, f"crosscheck failed:\n{chk.stdout}\n{chk.stderr}"

        print("=== PHASE 4B STEP 1/2: TRAIN b11 OOF + EVAL B12 DEV280 [NESTED] ===", flush=True)
        _run_subprocess_teed(
            [
                sys.executable, "-u", str(eval_script),
                "--data-root", str(DATA_ROOT),
                "--out-dir", str(RUN_DIR),
                "--v1-weights", str(v1_path),
                "--v2-weights", str(v2_path),
                "--tmp-dir", "/content/_p4b_eval_prob",
                "--cpu-workers", str(cw),
                "--max-inflight", str(inf),
                "--tile-batch", str(tb),
            ],
            log_path,
        )
        os.sync()
        _upload_small_reports_to_kaggle()
        for sub_dir in ("train_images_b11", "train_images_b12"):
            for p_found in DATA_ROOT.rglob(sub_dir):
                if p_found.is_dir():
                    shutil.rmtree(p_found, ignore_errors=True)
    else:
        print(f"Found existing Phase 4b dev280 eval + models -> skipping Step 1: {summary_p}", flush=True)

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    win = select_winning_p4b_stage(summary, enforce_gates=True)
    win_p.write_text(json.dumps(win, indent=2) + "\n", encoding="utf-8")
    os.sync()
    _upload_small_reports_to_kaggle()
    print(f"Selected winning Phase 4b config -> {json.dumps(win)}", flush=True)
    if not win["should_submit"]:
        print(
            f"Winning stage {win['best_stage']} did not clear D4 bootstrap gate "
            f"(delta_vs_d4={win['delta_vs_d4']:+.4f} < +0.0030 or P={win['p_vs_d4']:.4f} <= 0.95). Stopping.",
            flush=True,
        )
        _upload_small_reports_to_kaggle()
        return

    audit_summary_p = RUN_DIR / "phase4b_parity_and_errors_summary.json"
    if not audit_summary_p.is_file():
        try:
            import pandas as pd

            sys.path.insert(0, str(REPO_DIR / "scripts"))
            from audit_phase4b_parity_and_errors import select_parity_well_ids

            train_zip_a = _download_kaggle_zip("asimandia/rogii-wellbore-train", ZIPS_DIR, "rogii-wellbore-train.zip")
            _stream_extract_zip(
                train_zip_a, DATA_ROOT,
                lambda m: Path(m).name == "train_curves_b12.csv", "audit-b12-csv",
            )
            _stream_extract_zip(test_zip, DATA_ROOT, lambda m: Path(m).name in TEST_META_NAMES, "audit-test-meta")
            b12_csv_a = _find_one("train_curves_b12.csv", DATA_ROOT)
            sel_ids = set(select_parity_well_ids(pd.read_csv(b12_csv_a, dtype={"id": str}), n_wells=50, seed=2026))
            _stream_extract_zip(
                train_zip_a, DATA_ROOT,
                lambda m: (
                    Path(m).suffix == ".tif" and Path(m).stem in sel_ids
                    and any(p == "train_images_b12" for p in PurePosixPath(m.lstrip("./")).parts[:-1])
                ),
                "audit-b12-50wells",
            )
            _compile_native_libs(REPO_DIR, DATA_ROOT)
            print("=== PHASE 4B AUDIT: 50-well eval-vs-test parity + missed/spurious forensics ===", flush=True)
            _run_subprocess_teed(
                [
                    sys.executable, "-u", str(REPO_DIR / "scripts" / "audit_phase4b_parity_and_errors.py"),
                    "--data-root", str(DATA_ROOT),
                    "--out-dir", str(RUN_DIR),
                    "--v1-weights", str(v1_path),
                    "--v2-weights", str(v2_path),
                    "--models-pkl", str(models_pkl),
                    "--tmp-dir", "/content/_p4b_audit_prob",
                    "--n-wells", "50",
                    "--tile-batch", str(tb),
                ],
                log_path,
            )
            os.sync()
            for p_found in DATA_ROOT.rglob("train_images_b12"):
                if p_found.is_dir():
                    shutil.rmtree(p_found, ignore_errors=True)
            _upload_small_reports_to_kaggle()
        except Exception as exc:  # audit must never block the submission itself
            print(f"WARN: parity/forensics audit failed, continuing to Step 2/2: {exc!r}", flush=True)

    if force_sub or not sub_zip.is_file():
        _stream_extract_zip(test_zip, DATA_ROOT, should_extract_test_full_member, "test-full")
        _compile_native_libs(REPO_DIR, DATA_ROOT)
        print(f"=== PHASE 4B STEP 2/2: TEST SET (1,000 WELLS) `{win['best_stage']}` -> SUBMISSION ZIP ===", flush=True)
        _run_subprocess_teed(
            [
                sys.executable, "-u", str(sub_script),
                "--data-root", str(DATA_ROOT),
                "--v1-weights", str(v1_path),
                "--v2-weights", str(v2_path),
                "--models-pkl", str(models_pkl),
                "--stage", str(win["best_stage"]),
                "--out-zip", str(sub_zip),
                "--checkpoint-jsonl", str(ckpt_p),
                "--tmp-dir", "/content/_p4b_sub_prob",
                "--cpu-workers", str(cw),
                "--max-inflight", str(inf),
                "--tile-batch", str(tb),
            ],
            log_path,
        )
    else:
        print(f"Found existing submission zip -> {sub_zip}", flush=True)

    repro = summary.get("repro", {})
    git_commit = str(repro.get("git_commit", "unknown"))
    info_p = REPO_DIR / "REPO_INFO.json"
    if (not git_commit or git_commit == "unknown") and info_p.is_file():
        try:
            git_commit = str(json.loads(info_p.read_text(encoding="utf-8")).get("git_commit", "unknown"))
        except Exception:
            pass
    assert sub_zip.is_file() and sub_zip.stat().st_size > 0
    manifest = {
        "utc_completed": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "git_commit": git_commit,
        "repro": repro,
        "v1_weights": str(v1_path),
        "v1_sha256": _sha256_file(v1_path),
        "v2_weights": str(v2_path),
        "v2_sha256": _sha256_file(v2_path),
        "models_pkl_sha256": _sha256_file(models_pkl),
        "submission_zip": str(sub_zip),
        "submission_sha256": _sha256_file(sub_zip),
        "submission_size_mb": sub_zip.stat().st_size / (1024.0 * 1024.0),
        "winning_stage": win,
    }
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.sync()

    if auto_submit and not lb_p.is_file():
        msg = (
            f"Phase 4b {win['best_stage']} | v2 10ch+v1 prob2x+MCF(k=2)+Rank2R "
            f"(dev280={win['nested_pq']:.4f}, d4={win['delta_vs_d4']:+.4f} P={win['p_vs_d4']:.4f}, "
            f"spur={win['spur']:.2f}, commit={git_commit[:8]})"
        )
        _submit_and_poll_lb(sub_zip, msg, lb_p)

    _upload_small_reports_to_kaggle()
    print("COLAB PHASE 4B EVAL + SUBMISSION COMPLETE.", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Colab High-RAM orchestrator for Phase 4b eval & submission")
    ap.add_argument("--stage", choices=["setup", "run-all"], default="run-all")
    ap.add_argument("--force-eval", action="store_true")
    ap.add_argument("--force-sub", action="store_true")
    ap.add_argument("--no-auto-submit", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.stage == "setup":
        stage_setup()
    else:
        stage_run_all(force_eval=args.force_eval, force_sub=args.force_sub, auto_submit=(not args.no_auto_submit))


if __name__ == "__main__":
    main()
