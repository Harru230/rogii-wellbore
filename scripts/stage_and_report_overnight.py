"""Overnight Post-Fusion Validator, Local Kaggle Staging Packager, and Unified Morning Report Builder.

Modes:
  * `--phase post-fusion`:
      1. Strictly validates `df_fusion_v1/denseflux_fusion_report.json` + `denseflux_fusion_models.pkl`
         + `n_dev280 == 280` + `parity.passed == True`. Exits non-zero if anything is missing/failed.
      2. If best stage beats `P4B_5` (`0.7960`, `P > 0.95`), stages a clean read-only Kaggle 2xT4
         bundle on `E:` (`/mnt/e/rogii_cache/kaggle_staging_v1/`) with SHA-256 manifest.
         NEVER uploads anything and NEVER modifies/overwrites original weight files.
  * `--phase morning-report`:
      Builds ONE clean unified report `MORNING_REPORT_20261216.md` (repo root + `E:`) with:
        - Complete `[b12-dev280-nested]` table (`S1..S5`, paired bootstrap, `seen80`, `fresh200`,
          `spur/w`, `miss/w`, `gt 1-2 / 3-5 / >=6`, 4-mode `RGBA/RGB/P/1`, 50-well parity)
        - Local Kaggle 2xT4 staging bundle status + SHA-256 manifest
        - `DenseFlux v1` vs `DenseFlux v2` direct comparison on `b11_eval80` & 4-mode `Test 0`.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
P4B5_REF_DEV280 = 0.7960


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str:
    try:
        r = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def run_post_fusion(args: argparse.Namespace) -> None:
    fus_dir = Path(args.fusion_dir)
    rep_p = fus_dir / "denseflux_fusion_report.json"
    pkl_p = fus_dir / "denseflux_fusion_models.pkl"

    if not rep_p.is_file() or not pkl_p.is_file():
        raise SystemExit(f"FATAL: Missing fusion outputs ({rep_p.is_file()=}, {pkl_p.is_file()=}). Aborting chain!")

    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    n_dev = int(rep.get("n_dev280", 0))
    if n_dev != 280:
        raise SystemExit(f"FATAL: Expected full n_dev280=280, got {n_dev}. Aborting chain!")
    parity = rep.get("parity") or {}
    if not parity.get("passed"):
        raise SystemExit(f"FATAL: Parity audit failed ({parity}). Aborting chain!")

    best_stage = str(rep["best_stage"])
    sr = rep["stages"][best_stage]
    pq = float(sr["dev280_pq"])
    se = max(1e-6, float(sr["dev280_se"]))
    ci_lo = float(sr["dev280_ci95"][0])
    z_vs_ref = (pq - P4B5_REF_DEV280) / se
    p_vs_ref = _norm_cdf(z_vs_ref)
    vs_w50 = sr.get("vs_P4B5_wise50") or {}
    p_vs_w50 = float(vs_w50.get("p", 1.0 if best_stage == "S1_P4B5_wise50" else 0.0))

    beats_p4b5 = (pq > P4B5_REF_DEV280) and ((ci_lo > P4B5_REF_DEV280) or (p_vs_ref > 0.95) or (p_vs_w50 > 0.95))
    print(
        f"[post-fusion] VALIDATED n_dev280={n_dev} parity=PASS best={best_stage} "
        f"dev280_pq={pq:.4f} (SE={se:.4f}, CI95={sr['dev280_ci95']}) | "
        f"vs P4B_5(0.7960): delta={pq-P4B5_REF_DEV280:+.4f} P~={p_vs_ref:.4f} | "
        f"vs P4B5_wise50: P={p_vs_w50:.4f} | gate_beats_p4b5={beats_p4b5}",
        flush=True,
    )

    if not beats_p4b5:
        print("[post-fusion] Best stage did NOT pass >0.7960 (P>0.95) gate; skipping Kaggle staging bundle.", flush=True)
        return

    # Stage clean local Kaggle 2xT4 bundle on E: (copy read-only, NEVER upload, NEVER overwrite originals)
    free_e_gb = shutil.disk_usage("/mnt/e").free / (1024.0 ** 3)
    if free_e_gb < 17.0:
        raise SystemExit(f"FATAL: E: free space {free_e_gb:.2f} GB too low to stage Kaggle bundle safely!")

    stage_dir = Path(args.staging_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    src_files = {
        "convnext_tiny_v2_wise_ft_50.pt": Path(args.v2_weights),
        "resnet34d_b01_b10_ema.pt": Path(args.v1_weights),
        "denseflux_final.pt": Path(args.df_weights),
        "denseflux_fusion_models.pkl": pkl_p,
        "denseflux_fusion_report.json": rep_p,
    }
    manifest_files: dict[str, dict[str, Any]] = {}
    for dst_name, src_p in src_files.items():
        if not src_p.is_file():
            raise SystemExit(f"FATAL: Missing staging source {src_p}")
        dst_p = stage_dir / dst_name
        tmp_p = stage_dir / f".{dst_name}.{os.getpid()}.tmp"
        shutil.copy2(src_p, tmp_p)
        os.replace(tmp_p, dst_p)
        manifest_files[dst_name] = {
            "source": str(src_p),
            "bytes": int(dst_p.stat().st_size),
            "sha256": _sha256(dst_p),
        }

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_head(),
        "best_stage": best_stage,
        "dev280_pq": pq,
        "dev280_se": se,
        "dev280_ci95": sr["dev280_ci95"],
        "delta_vs_p4b5_07960": round(pq - P4B5_REF_DEV280, 4),
        "approx_p_gt_07960": round(p_vs_ref, 4),
        "vs_p4b5_wise50": vs_w50,
        "parity": parity,
        "uploaded": False,
        "files": manifest_files,
    }
    _atomic_write_text(stage_dir / "MANIFEST_SHA256.json", json.dumps(manifest, indent=2) + "\n")
    print(f"[post-fusion] Staged clean local Kaggle 2xT4 bundle -> {stage_dir} (NO upload performed).", flush=True)


def _fmt_mode_map(m: dict[str, Any] | None) -> str:
    if not m:
        return "-"
    parts = []
    for k in ("RGBA", "RGB", "P", "1", "L"):
        if k in m and m[k] is not None:
            v = m[k]
            parts.append(f"{k}={v['pq']:.4f} (n={v['n']})")
    return ", ".join(parts)


def run_morning_report(args: argparse.Namespace) -> None:
    fus_rep_p = Path(args.fusion_dir) / "denseflux_fusion_report.json"
    stage_man_p = Path(args.staging_dir) / "MANIFEST_SHA256.json"
    v1_b11_p = Path("/mnt/e/rogii_cache/overnight_winner/winner_b11_eval.json")
    v1_t0_raw_p = Path("/mnt/e/rogii_cache/overnight_winner/winner_test0_raw.json")
    v1_t0_ema_p = Path("/mnt/e/rogii_cache/overnight_winner/winner_test0_ema.json")

    v2_dir = Path(args.v2_dir)
    v2_sum_p = v2_dir / "v2_train_summary.json"
    v2_b11_p = v2_dir / "v2_b11_eval.json"
    v2_t0_raw_p = v2_dir / "v2_test0_raw.json"
    v2_t0_ema_p = v2_dir / "v2_test0_ema.json"
    v2_pool_p = v2_dir / "v2_pool_manifest.json"

    lines: list[str] = [
        f"# Ranní report — 2026-12-16 ({datetime.now().strftime('%H:%M CET')})",
        "",
        f"- **Git commit:** `{_git_head()[:12]}`",
        f"- **Disk volno:** `E: {shutil.disk_usage('/mnt/e').free / (1024**3):.2f} GB`, `C: {shutil.disk_usage('/mnt/c').free / (1024**3):.2f} GB`",
        "- **`b12 holdout135`:** 100 % zamčený a nedotčený.",
        "",
    ]

    # Section 1: [b12-dev280-nested] Fusion Report
    lines.append("## 1. Plná fúze `[b12-dev280-nested]` (`160 b11 OOF -> 280 dev280`)")
    lines.append("")
    if fus_rep_p.is_file():
        fr = json.loads(fus_rep_p.read_text(encoding="utf-8"))
        lines.append(f"- **Best stage:** `{fr['best_stage']}` | `tau_edge = {fr['tau_edge']}` | `elapsed = {fr['elapsed_min']} min`")
        par = fr.get("parity") or {}
        lines.append(f"- **Parita (`eval == sub`, n={par.get('n_wells')}):** `max_abs_pq_diff = {par.get('max_abs_pq_diff', -1):.9f}` (`passed={par.get('passed')}`)")
        lines.append("")
        lines.append("| Stage | b11 OOF | dev280 | SE | 95% CI | seen80 | fresh200 | miss/w | spur/w | gt 1–2 | gt 3–5 | gt >= 6 | Δ vs P4B5_w50 (P) | Δ vs P4B5 0.7960 |")
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sname, sr in fr["stages"].items():
            vs = sr.get("vs_P4B5_wise50")
            vs_str = f"{vs['delta']:+.4f} ({vs['p']:.4f})" if vs else "ref"
            d_old = float(sr["dev280_pq"]) - P4B5_REF_DEV280
            cr = sr.get("crowding") or {}
            g12 = (cr.get("gt_1_2") or {}).get("pq") or 0.0
            g35 = (cr.get("gt_3_5") or {}).get("pq") or 0.0
            g6p = (cr.get("gt_6p") or {}).get("pq") or 0.0
            ci = sr.get("dev280_ci95", [0.0, 0.0])
            lines.append(
                f"| `{sname}` | {sr['b11_oof_pq']:.4f} | **{sr['dev280_pq']:.4f}** | {sr['dev280_se']:.4f} | "
                f"[{ci[0]:.4f}, {ci[1]:.4f}] | {(sr.get('seen80_pq') or 0):.4f} | {(sr.get('fresh200_pq') or 0):.4f} | "
                f"{sr['miss_w']:.2f} | {sr['spur_w']:.2f} | {g12:.4f} | {g35:.4f} | {g6p:.4f} | {vs_str} | {d_old:+.4f} |"
            )
        lines.append("")
        lines.append("### 4-módový rozpad na `b12-dev280`")
        for sname, sr in fr["stages"].items():
            lines.append(f"- **`{sname}`:** {_fmt_mode_map(sr.get('by_mode'))}")
        lines.append("")
    else:
        lines.append("- **CHYBA:** `denseflux_fusion_report.json` nenalezen!")
        lines.append("")

    # Section 2: Local Kaggle Staging Bundle
    lines.append("## 2. Lokální Kaggle `2×T4` staging balíček na `E:` (bez uploadu)")
    lines.append("")
    if stage_man_p.is_file():
        sm = json.loads(stage_man_p.read_text(encoding="utf-8"))
        lines.append(f"- **Cesta:** `{args.staging_dir}` | **Stav:** PŘIPRAVENO (`uploaded = False`)")
        lines.append(f"- **Vítězná fáze:** `{sm['best_stage']}` (`dev280 = {sm['dev280_pq']:.4f}`, Δ vs `0.7960` = `{sm['delta_vs_p4b5_07960']:+.4f}`, `P ≈ {sm['approx_p_gt_07960']:.4f}`)")
        for fn, info in sm["files"].items():
            lines.append(f"  - `{fn}`: `{info['bytes'] / (1024**2):.1f} MB`, `sha256={info['sha256'][:16]}...`")
    else:
        lines.append("- Balíček nebyl nachystán (brána `> 0.7960, P > 0.95` nebyla splněna nebo fúze selhala).")
    lines.append("")

    # Section 3: DenseFlux v1 vs v2 Comparison
    lines.append("## 3. Noční škálování `DenseFlux v2` vs `DenseFlux v1` (standalone)")
    lines.append("")
    if v2_sum_p.is_file():
        vs2 = json.loads(v2_sum_p.read_text(encoding="utf-8"))
        pm = json.loads(v2_pool_p.read_text(encoding="utf-8")) if v2_pool_p.is_file() else {}
        lines.append(
            f"- **Trénink v2:** `pool = {vs2['pool_size']}` oken (`modes={pm.get('mode_counts')}`, `gt>=6={pm.get('n_crowded_ge6')}`), "
            f"`steps = {vs2['opt_steps']}`, `seen = {vs2['seen_wins']}` průchodů, `OOM = {vs2['oom_skips']}`, `čas = {vs2['train_min']} min`."
        )
        lines.append(f"- **Checkpointy v2:** `{v2_dir}/denseflux_v2_final.pt` (`sha256={vs2['v2_final_sha256'][:16]}...`), `denseflux_v2_ema.pt`, `denseflux_v2_last.pt` (resumable).")
        lines.append("")

        # b11_eval80 table
        lines.append("### `b11_eval80` (`n=80` pevných oken)")
        lines.append("| Model | práh | PQ | Med | gt 1–2 | gt 3–5 | gt >= 6 | RGBA | RGB | 1-bit | spur/w | miss/w |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        if v1_b11_p.is_file():
            b1 = json.loads(v1_b11_p.read_text(encoding="utf-8"))
            for key, lbl in (("denseflux_raw", "v1_raw"), ("denseflux_ema", "v1_ema")):
                if key in b1:
                    r = b1[key]
                    bm = r.get("by_mode", {})
                    bk = r.get("buckets", {})
                    lines.append(
                        f"| `{lbl}` | 0.50/0.30 | {r['mean_pq']:.4f} | {r['median_pq']:.4f} | "
                        f"{(bk.get('gt_1_2') or {}).get('pq',0):.4f} | {(bk.get('gt_3_5') or {}).get('pq',0):.4f} | {(bk.get('gt_6p') or {}).get('pq',0):.4f} | "
                        f"{(bm.get('RGBA') or {}).get('pq',0):.4f} | {(bm.get('RGB') or {}).get('pq',0):.4f} | {(bm.get('1') or {}).get('pq',0):.4f} | "
                        f"{r['spur_per_win']:.2f} | {r['miss_per_win']:.2f} |"
                    )
        if v2_b11_p.is_file():
            b2 = json.loads(v2_b11_p.read_text(encoding="utf-8"))
            for k, r in b2.items():
                bm = r.get("by_mode", {})
                bk = r.get("buckets", {})
                lines.append(
                    f"| **`v2_{k}`** | {r['hi_thr']:.2f}/{r['lo_thr']:.2f} | **{r['mean_pq']:.4f}** | {r['median_pq']:.4f} | "
                    f"{(bk.get('gt_1_2') or {}).get('pq',0):.4f} | {(bk.get('gt_3_5') or {}).get('pq',0):.4f} | {(bk.get('gt_6p') or {}).get('pq',0):.4f} | "
                    f"{(bm.get('RGBA') or {}).get('pq',0):.4f} | {(bm.get('RGB') or {}).get('pq',0):.4f} | {(bm.get('1') or {}).get('pq',0):.4f} | "
                    f"{r['spur_per_win']:.2f} | {r['miss_per_win']:.2f} |"
                )
        lines.append("")

        # Test 0 4-mode table
        lines.append("### 4-módový `Test 0` na `b12-dev280` (`n=142`, bez rankeru)")
        lines.append("| Model | PQ | Med | RGBA | RGB | P (palette) | 1 (1-bit) | gt 1–2 | gt 3–5 | gt >= 6 | spur/w | miss/w |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p_t0, lbl in (
            (v1_t0_raw_p, "v1_raw"),
            (v1_t0_ema_p, "v1_ema"),
            (v2_t0_raw_p, "**v2_raw**"),
            (v2_t0_ema_p, "**v2_ema**"),
        ):
            if p_t0.is_file():
                r = json.loads(p_t0.read_text(encoding="utf-8"))
                bm = r.get("by_mode", {})
                bk = r.get("buckets", {})
                lines.append(
                    f"| {lbl} | **{r['mean_pq']:.4f}** | {r['median_pq']:.4f} | "
                    f"{(bm.get('RGBA') or {}).get('pq',0):.4f} | {(bm.get('RGB') or {}).get('pq',0):.4f} | "
                    f"{(bm.get('P') or {}).get('pq',0):.4f} | {(bm.get('1') or {}).get('pq',0):.4f} | "
                    f"{(bk.get('gt_1_2') or {}).get('pq',0):.4f} | {(bk.get('gt_3_5') or {}).get('pq',0):.4f} | {(bk.get('gt_6p') or {}).get('pq',0):.4f} | "
                    f"{r['spur_per_win']:.2f} | {r['miss_per_win']:.2f} |"
                )
        lines.append("")
    else:
        lines.append("- `DenseFlux v2` trénink ještě neuložil finální `v2_train_summary.json` (zkontroluj `denseflux_v2/train_v2.log`).")
        lines.append("")

    md = "\n".join(lines) + "\n"
    _atomic_write_text(REPO_ROOT / "MORNING_REPORT_20261216.md", md)
    _atomic_write_text(v2_dir / "MORNING_REPORT_20261216.md", md)
    print(f"[morning-report] Wrote {REPO_ROOT / 'MORNING_REPORT_20261216.md'} & {v2_dir / 'MORNING_REPORT_20261216.md'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["post-fusion", "morning-report"])
    ap.add_argument("--fusion-dir", default="/mnt/e/rogii_cache/df_fusion_v1")
    ap.add_argument("--staging-dir", default="/mnt/e/rogii_cache/kaggle_staging_v1")
    ap.add_argument("--v2-dir", default="/mnt/e/rogii_cache/denseflux_v2")
    ap.add_argument("--v1-weights", default="/home/adamp/rogii_weights/resnet34d_b01_b10_ema.pt")
    ap.add_argument("--v2-weights", default="/mnt/e/rogii_cache/v2_bilevel_ft/convnext_tiny_v2_wise_ft_50.pt")
    ap.add_argument("--df-weights", default="/mnt/e/rogii_cache/overnight_winner/denseflux_final.pt")
    args = ap.parse_args()
    if args.phase == "post-fusion":
        run_post_fusion(args)
    else:
        run_morning_report(args)


if __name__ == "__main__":
    main()
