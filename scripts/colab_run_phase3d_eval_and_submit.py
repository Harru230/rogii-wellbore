"""Colab L4/A100 High-RAM orchestrator for Phase 3d dev280 eval + Public LB test submission."""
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
DATA_ROOT = Path("/content/rogii_p3d_data")
RUN_DIR = DRIVE_ROOT / "runs" / "phase3d_v2_ensemble"
SMOKE_DIR = Path("/content/_smoke_p3d")

DEFAULT_V1 = DRIVE_ROOT / "runs" / "resnet34d_b01_b10_full" / "resnet34d_b01_b10_ema.pt"
DEFAULT_V2 = DRIVE_ROOT / "runs" / "convnext_tiny_v2_b01_b10" / "convnext_tiny_v2_b01_b10_ema.pt"
EXPECTED_V1_SHA_PREFIX = "87af2f3f"
EXPECTED_V2_SHA_PREFIX = "c4987bd4"
COMPETITION_SLUG = "rogii-2-wellbore-curve-tracing"

TEST_META_NAMES = {"metric.py", "metric_native.rs", "sample_submission.csv", "AGENTS.md"}

STAGE_ORDER = [
    "D0_v1_c4b_ref",
    "D1_v2_c15_c4b",
    "D2_v2_c10_c4b",
    "D3_ens_c15_c4b",
    "D4_ens_mix_c4b",
    "D5_ens_c15_vsep",
    "D6_ens_c15_vsep_iz",
    "D7_ens_mix_vsep_iz",
    "D8_ens_mix_full_slot",
]

STAGE_CONFIGS: dict[str, dict] = {
    "D0_v1_c4b_ref": {"blend_mode": "v1_ref", "sel_hi": 0.65, "sel_lo": 0.42, "use_valley_sep": 0, "valley_alpha": 0.0, "use_in_zone": 0, "min_in_zone": 0.0, "enable_slot_pack": 0},
    "D1_v2_c15_c4b": {"blend_mode": "v2_c15", "sel_hi": 0.65, "sel_lo": 0.42, "use_valley_sep": 0, "valley_alpha": 0.0, "use_in_zone": 0, "min_in_zone": 0.0, "enable_slot_pack": 0},
    "D2_v2_c10_c4b": {"blend_mode": "v2_c10", "sel_hi": 0.60, "sel_lo": 0.36, "use_valley_sep": 0, "valley_alpha": 0.0, "use_in_zone": 0, "min_in_zone": 0.0, "enable_slot_pack": 0},
    "D3_ens_c15_c4b": {"blend_mode": "ens_c15", "sel_hi": 0.65, "sel_lo": 0.42, "use_valley_sep": 0, "valley_alpha": 0.0, "use_in_zone": 0, "min_in_zone": 0.0, "enable_slot_pack": 0},
    "D4_ens_mix_c4b": {"blend_mode": "ens_mix", "sel_hi": 0.63, "sel_lo": 0.40, "use_valley_sep": 0, "valley_alpha": 0.0, "use_in_zone": 0, "min_in_zone": 0.0, "enable_slot_pack": 0},
    "D5_ens_c15_vsep": {"blend_mode": "ens_c15", "sel_hi": 0.65, "sel_lo": 0.42, "use_valley_sep": 1, "valley_alpha": 0.45, "use_in_zone": 0, "min_in_zone": 0.0, "enable_slot_pack": 0},
    "D6_ens_c15_vsep_iz": {"blend_mode": "ens_c15", "sel_hi": 0.65, "sel_lo": 0.42, "use_valley_sep": 1, "valley_alpha": 0.45, "use_in_zone": 1, "min_in_zone": 0.45, "enable_slot_pack": 0},
    "D7_ens_mix_vsep_iz": {"blend_mode": "ens_mix", "sel_hi": 0.63, "sel_lo": 0.40, "use_valley_sep": 1, "valley_alpha": 0.45, "use_in_zone": 1, "min_in_zone": 0.45, "enable_slot_pack": 0},
    "D8_ens_mix_full_slot": {"blend_mode": "ens_mix", "sel_hi": 0.63, "sel_lo": 0.40, "use_valley_sep": 1, "valley_alpha": 0.45, "use_in_zone": 1, "min_in_zone": 0.45, "enable_slot_pack": 1},
}


def should_extract_train_b12_member(member_name: str) -> bool:
    """Include ONLY train_curves_b12.csv and train_images_b12/* (skip b01..b11 and train_masks_*)."""
    if not member_name or member_name.endswith("/"):
        return False
    norm = member_name.lstrip("./")
    if not norm:
        return False
    parts = PurePosixPath(norm).parts
    if any(p.startswith(".") or p == "__MACOSX" or p.startswith("train_masks_") for p in parts):
        return False
    if parts[-1] == "train_curves_b12.csv":
        return True
    return any(p == "train_images_b12" for p in parts[:-1])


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
    """Return safe (cpu_workers, max_inflight, tile_batch) sized for runtime RAM and CPUs."""
    cpus = max(2, int(cpu_count))
    if ram_gb >= 38.0:
        cw = min(6, max(2, cpus - 2))
        return cw, cw + 2, 6
    if ram_gb >= 22.0:
        cw = min(3, max(2, cpus - 1))
        return cw, cw + 1, 6
    return 2, 3, 4


def choose_gpu_tile_batch(vram_gb: float, base_batch: int = 6) -> int:
    """Scale GPU inference tile batch size using available CUDA VRAM."""
    if float(vram_gb) >= 20.0:
        return 12
    if float(vram_gb) >= 14.0:
        return 8
    return int(base_batch)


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

    for mod_name, pip_name in (("kaggle", "kaggle"), ("timm", "timm")):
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
                ov_file = OVERFLOW_DIR / "phase3d" / rel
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


def select_winning_submission_config(summary: dict, enforce_gates: bool = True) -> dict:
    """Select the winning Phase 3d submission config strictly from `[b12-dev280-nested]` metrics."""
    stages = summary["stages"]
    if enforce_gates:
        d0_pq = float(stages["D0_v1_c4b_ref"]["nested_pq"])
        d1_pq = float(stages["D1_v2_c15_c4b"]["nested_pq"])
        assert 0.7080 <= d0_pq <= 0.7140, f"D0_v1_c4b_ref drifted out of [0.7080, 0.7140]: {d0_pq:.4f}"
        assert d1_pq >= 0.6500, f"D1_v2_c15_c4b below 0.6500 gate: {d1_pq:.4f}"

    best_stage = max(
        STAGE_ORDER,
        key=lambda sk: (round(float(stages[sk]["nested_pq"]), 6), round(float(stages[sk].get("fixed_074", 0.0)), 6)),
    )
    cfg = dict(STAGE_CONFIGS[best_stage])
    slot_delta = float(stages["D8_ens_mix_full_slot"]["nested_pq"]) - float(stages["D7_ens_mix_vsep_iz"]["nested_pq"])
    upgraded_slot = False
    if best_stage != "D8_ens_mix_full_slot" and slot_delta >= -0.0002:
        cfg["enable_slot_pack"] = 1
        upgraded_slot = True

    sel_conf = float(stages[best_stage]["full_conf"])
    best_nested = float(stages[best_stage]["nested_pq"])
    should_submit = (not enforce_gates) or (best_nested >= 0.7100)
    return {
        "best_stage": best_stage,
        "nested_pq": best_nested,
        "fixed_074": float(stages[best_stage].get("fixed_074", 0.0)),
        "slot_pack_delta_d8_vs_d7": slot_delta,
        "upgraded_slot_pack": upgraded_slot,
        "sel_conf": sel_conf,
        "should_submit": should_submit,
        **cfg,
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


def stage_setup(need_train_b12: bool = True, need_v1: bool = True) -> tuple[Path | None, Path, tuple[int, int, int]]:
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
        f"=== COLAB PHASE 3D SETUP === GPU={p.name} ({mem_vram_gb:.1f} GB VRAM) | "
        f"RAM={ram_gb:.1f} GiB | CPUs={cpu_cnt} | profile(cpu,inflight,batch)={profile} | "
        f"need_train_b12={need_train_b12} | need_v1={need_v1} | Drive_free={_free_gb(DRIVE_ROOT):.1f} GiB",
        flush=True,
    )
    if ram_gb < 22.0:
        print("WARN: Runtime RAM < 22 GiB (High-RAM toggle may be off); forcing safe low-RAM worker profile (2, 3, 4).", flush=True)
    if not DRIVE_ROOT.parent.exists():
        raise RuntimeError(f"Google Drive not mounted at {DRIVE_ROOT.parent}")
    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    _install_kaggle_credentials()
    _ensure_packages_and_rustc()

    v1_path = (
        _resolve_weights(DEFAULT_V1, "resnet34d_b01_b10_ema.pt", EXPECTED_V1_SHA_PREFIX, "adamppal/rogii-v1-weights", RUN_DIR)
        if need_v1
        else None
    )
    v2_path = _resolve_weights(DEFAULT_V2, "convnext_tiny_v2_b01_b10_ema.pt", EXPECTED_V2_SHA_PREFIX, "adamppal/rogii-v2-weights", RUN_DIR)

    test_zip = _download_kaggle_zip("asimandia/rogii-wellbore-test", ZIPS_DIR, "rogii-wellbore-test.zip")
    if need_train_b12:
        train_zip = _download_kaggle_zip("asimandia/rogii-wellbore-train", ZIPS_DIR, "rogii-wellbore-train.zip")
        _stream_extract_zip(train_zip, DATA_ROOT, should_extract_train_b12_member, "train-b12")
    _stream_extract_zip(test_zip, DATA_ROOT, should_extract_test_full_member, "test-full")

    if need_train_b12:
        b12_csv = _find_one("train_curves_b12.csv", DATA_ROOT)
        _find_one("train_images_b12", DATA_ROOT)
    _find_one("sample_submission.csv", DATA_ROOT)
    _find_one("test_images_01", DATA_ROOT)
    _find_one("test_images_02", DATA_ROOT)
    metric_py = _find_one("metric.py", DATA_ROOT)

    _compile_native_libs(REPO_DIR, DATA_ROOT)
    if need_train_b12:
        chk = subprocess.run(
            [sys.executable, str(REPO_DIR / "crosscheck.py"), "--csv", str(b12_csv), "--metric-path", str(metric_py), "--limit", "25"],
            cwd=str(REPO_DIR), capture_output=True, text=True, check=True,
        )
        assert "SHODA" in chk.stdout, f"crosscheck failed:\n{chk.stdout}\n{chk.stderr}"
    print("COLAB PHASE 3D SETUP + STAGING PASSED.", flush=True)
    return v1_path, v2_path, profile


def stage_smoke() -> None:
    v1_path, v2_path, (cw, inf, tb) = stage_setup()
    assert v1_path is not None
    shutil.rmtree(SMOKE_DIR, ignore_errors=True)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    eval_script = REPO_DIR / "scripts" / "kaggle_phase3d_v2_ensemble_dev280.py"
    sub_script = REPO_DIR / "scripts" / "kaggle_sub_phase3d_v1v2_c4b.py"

    print("=== PHASE 3D SMOKE A: 2-well dev280 eval ===", flush=True)
    subprocess.run(
        [
            sys.executable, "-u", str(eval_script),
            "--data-root", str(DATA_ROOT),
            "--v1-weights", str(v1_path),
            "--v2-weights", str(v2_path),
            "--out-dir", str(SMOKE_DIR),
            "--tmp-dir", str(SMOKE_DIR / "_tmp_eval"),
            "--cpu-workers", str(min(2, cw)),
            "--max-inflight", str(min(3, inf)),
            "--tile-batch", str(tb),
            "--limit", "2",
        ],
        cwd=str(REPO_DIR), check=True,
    )
    summary_p = SMOKE_DIR / "phase3d_v2_ensemble_dev280_summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    win = select_winning_submission_config(summary, enforce_gates=False)

    print("=== PHASE 3D SMOKE B: 2-well test submission zip + checkpoint ===", flush=True)
    sub_zip = SMOKE_DIR / "smoke_submission.csv.zip"
    ckpt_p = SMOKE_DIR / "smoke_ckpt.jsonl"
    subprocess.run(
        [
            sys.executable, "-u", str(sub_script),
            "--data-root", str(DATA_ROOT),
            "--v1-weights", str(v1_path),
            "--v2-weights", str(v2_path),
            "--out-zip", str(sub_zip),
            "--checkpoint-jsonl", str(ckpt_p),
            "--tmp-dir", str(SMOKE_DIR / "_tmp_sub"),
            "--cpu-workers", str(min(2, cw)),
            "--max-inflight", str(min(3, inf)),
            "--tile-batch", str(tb),
            "--limit", "2",
            "--blend-mode", str(win["blend_mode"]),
            "--sel-hi", str(win["sel_hi"]),
            "--sel-lo", str(win["sel_lo"]),
            "--sel-conf", str(win["sel_conf"]),
            "--use-valley-sep", str(int(win["use_valley_sep"])),
            "--valley-alpha", str(win["valley_alpha"]),
            "--use-in-zone", str(int(win["use_in_zone"])),
            "--min-in-zone", str(win["min_in_zone"]),
            "--enable-slot-pack", str(int(win["enable_slot_pack"])),
        ],
        cwd=str(REPO_DIR), check=True,
    )
    assert sub_zip.is_file() and ckpt_p.is_file()
    shutil.rmtree(SMOKE_DIR, ignore_errors=True)
    print("COLAB PHASE 3D SMOKE PASSED.", flush=True)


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


def stage_run_all(force_eval: bool = False, force_sub: bool = False, auto_submit: bool = True) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RUN_DIR / "phase3d_live.log"
    eval_script = REPO_DIR / "scripts" / "kaggle_phase3d_v2_ensemble_dev280.py"
    sub_script = REPO_DIR / "scripts" / "kaggle_sub_phase3d_v1v2_c4b.py"
    report_p = RUN_DIR / "phase3d_v2_ensemble_dev280_report.txt"
    summary_p = RUN_DIR / "phase3d_v2_ensemble_dev280_summary.json"
    win_p = RUN_DIR / "WINNING_STAGE_SELECTION.json"
    sub_zip = RUN_DIR / "submission.csv.zip"
    ckpt_p = RUN_DIR / "test_preds_ckpt.jsonl"
    manifest_p = RUN_DIR / "SUBMISSION_MANIFEST.json"
    lb_p = RUN_DIR / "PUBLIC_LB_RESULT.txt"

    has_existing_eval = (not force_eval) and summary_p.is_file()
    if has_existing_eval:
        summary = json.loads(summary_p.read_text(encoding="utf-8"))
        win = select_winning_submission_config(summary, enforce_gates=True)
        need_v1 = win["blend_mode"] in ("ens_mix", "ens_c15", "v1_ref")
        v1_path, v2_path, (cw, inf, tb) = stage_setup(need_train_b12=False, need_v1=need_v1)
        print(f"Found existing dev280 summary -> skipping eval & train-b12 staging: {summary_p}", flush=True)
    else:
        v1_path, v2_path, (cw, inf, tb) = stage_setup(need_train_b12=True, need_v1=True)
        assert v1_path is not None
        print("=== PHASE 3D STEP 1/2: FULL B12 DEV280 [NESTED] EVAL ===", flush=True)
        _run_subprocess_teed(
            [
                sys.executable, "-u", str(eval_script),
                "--data-root", str(DATA_ROOT),
                "--v1-weights", str(v1_path),
                "--v2-weights", str(v2_path),
                "--out-report", str(report_p),
                "--out-summary", str(summary_p),
                "--tmp-dir", "/content/_p3d_eval_prob",
                "--cpu-workers", str(cw),
                "--max-inflight", str(inf),
                "--tile-batch", str(tb),
            ],
            log_path,
        )
        summary = json.loads(summary_p.read_text(encoding="utf-8"))
        win = select_winning_submission_config(summary, enforce_gates=True)

    win_p.write_text(json.dumps(win, indent=2) + "\n", encoding="utf-8")
    os.sync()
    print(f"Selected winning config -> {json.dumps(win)}", flush=True)
    if not win["should_submit"]:
        raise RuntimeError(f"Winning stage {win['best_stage']} failed submission gate: {win['nested_pq']:.4f}")

    if force_sub or not sub_zip.is_file():
        print("=== PHASE 3D STEP 2/2: TEST SET (1000 WELLS) INFERENCE + SUBMISSION ZIP ===", flush=True)
        sub_cmd = [
            sys.executable, "-u", str(sub_script),
            "--data-root", str(DATA_ROOT),
            "--v2-weights", str(v2_path),
            "--out-zip", str(sub_zip),
            "--checkpoint-jsonl", str(ckpt_p),
            "--tmp-dir", "/content/_p3d_sub_prob",
            "--cpu-workers", str(cw),
            "--max-inflight", str(inf),
            "--tile-batch", str(tb),
            "--blend-mode", str(win["blend_mode"]),
            "--sel-hi", str(win["sel_hi"]),
            "--sel-lo", str(win["sel_lo"]),
            "--sel-conf", str(win["sel_conf"]),
            "--use-valley-sep", str(int(win["use_valley_sep"])),
            "--valley-alpha", str(win["valley_alpha"]),
            "--use-in-zone", str(int(win["use_in_zone"])),
            "--min-in-zone", str(win["min_in_zone"]),
            "--enable-slot-pack", str(int(win["enable_slot_pack"])),
        ]
        if v1_path is not None:
            sub_cmd.extend(["--v1-weights", str(v1_path)])
        _run_subprocess_teed(sub_cmd, log_path)
    else:
        print(f"Found existing submission zip -> {sub_zip}", flush=True)

    assert sub_zip.is_file() and sub_zip.stat().st_size > 0
    sub_sha = _sha256_file(sub_zip)
    manifest = {
        "utc_completed": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "v1_weights": (str(v1_path) if v1_path is not None else "unused"),
        "v1_sha256": (_sha256_file(v1_path) if v1_path is not None else "unused"),
        "v2_weights": str(v2_path),
        "v2_sha256": _sha256_file(v2_path),
        "submission_zip": str(sub_zip),
        "submission_sha256": sub_sha,
        "submission_size_mb": sub_zip.stat().st_size / (1024.0 * 1024.0),
        "winning_config": win,
    }
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.sync()

    if auto_submit and not lb_p.is_file():
        msg = (
            f"Phase 3d 1x v1 + 1x v2 EMA | {win['best_stage']} | "
            f"thr=({win['sel_hi']:.2f},{win['sel_lo']:.2f})@{win['sel_conf']:.2f} "
            f"(b12-dev280-nested={win['nested_pq']:.4f})"
        )
        _submit_and_poll_lb(sub_zip, msg, lb_p)

    print("COLAB PHASE 3D EVAL + SUBMISSION COMPLETE.", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Colab High-RAM orchestrator for Phase 3d eval & submission")
    ap.add_argument("--stage", choices=["setup", "smoke", "run-all"], required=True)
    ap.add_argument("--force-eval", action="store_true")
    ap.add_argument("--force-sub", action="store_true")
    ap.add_argument("--no-auto-submit", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.stage == "setup":
        stage_setup()
    elif args.stage == "smoke":
        stage_smoke()
    elif args.stage == "run-all":
        stage_run_all(force_eval=args.force_eval, force_sub=args.force_sub, auto_submit=(not args.no_auto_submit))


if __name__ == "__main__":
    main()
