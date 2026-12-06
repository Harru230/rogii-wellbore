"""Single-shot pre-freeze evaluation harness for locked `b12 holdout135` (`135` wells)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from typing import Any
import zipfile

import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.bootstrap import bootstrap_mean, paired_bootstrap  # noqa: E402

SEED = 2026
SEEN80_LIMIT = 80
FRESH200_LIMIT = 200
DEFAULT_LOCK_FILE = REPO_DIR / "work" / "HOLDOUT135_EVALUATED.lock"


def split_b12_cohorts(
    sol_full: pd.DataFrame,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic 3-way partition of b12: seen80 + fresh200 = dev280, plus locked holdout135."""
    seen80 = sol_full.sample(min(SEEN80_LIMIT, len(sol_full)), random_state=seed).reset_index(drop=True)
    seen_ids = set(seen80["id"].astype(str))
    pool = sol_full[~sol_full["id"].astype(str).isin(seen_ids)]
    fresh200 = pool.sample(min(FRESH200_LIMIT, len(pool)), random_state=seed).reset_index(drop=True)
    dev280 = pd.concat([seen80, fresh200], ignore_index=True)
    dev_ids = set(dev280["id"].astype(str))
    holdout135 = sol_full[~sol_full["id"].astype(str).isin(dev_ids)].reset_index(drop=True)

    holdout_ids = set(holdout135["id"].astype(str))
    fresh_ids = set(fresh200["id"].astype(str))
    assert len(seen_ids & holdout_ids) == 0, "Cohort overlap between seen80 and holdout135"
    assert len(fresh_ids & holdout_ids) == 0, "Cohort overlap between fresh200 and holdout135"
    assert len(seen_ids) + len(fresh_ids) + len(holdout_ids) == len(sol_full), "Cohort partition size mismatch"
    return seen80, fresh200, dev280, holdout135


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _load_metric_module(metric_path: Path):
    spec = importlib.util.spec_from_file_location("official_metric_freeze", str(metric_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load metric module from {metric_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_prediction_df(path: Path, holdout_ids: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Candidate prediction file not found: {path}")
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")]
            if len(csv_names) != 1:
                raise ValueError(f"Expected 1 CSV inside {path}, found {csv_names}")
            with zf.open(csv_names[0], "r") as fp:
                df = pd.read_csv(fp)
    else:
        df = pd.read_csv(path)
    if "id" not in df.columns or "curves" not in df.columns:
        raise ValueError(f"Prediction file {path} must contain 'id' and 'curves' columns")
    df["id"] = df["id"].astype(str)
    sub = df[df["id"].isin(holdout_ids)].copy()
    return sub[["id", "curves"]].reset_index(drop=True)


def enforce_single_shot_lock(confirm_flag: bool, lock_file: Path) -> None:
    """Block execution on real data unless explicitly confirmed and not previously evaluated."""
    if not confirm_flag:
        raise RuntimeError(
            "Safety lock: refusing to evaluate locked b12 holdout135 without --confirm-final-freeze-single-shot."
        )
    if lock_file.exists():
        raise RuntimeError(
            f"Safety lock: holdout135 was already evaluated (lock file exists at {lock_file})."
        )


def evaluate_holdout135(
    gt_csv: Path,
    metric_path: Path,
    candidates: list[tuple[str, Path]],
    out_dir: Path,
    lock_file: Path,
    confirm_final_freeze_single_shot: bool = False,
    is_synthetic: bool = False,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate final submission candidates once on locked holdout135 with paired bootstrap."""
    if not is_synthetic:
        enforce_single_shot_lock(confirm_final_freeze_single_shot, lock_file)
    if not candidates:
        raise ValueError("At least one candidate (name=path) is required.")

    sol_full = pd.read_csv(gt_csv)
    sol_full["id"] = sol_full["id"].astype(str)
    if is_synthetic:
        holdout_df = sol_full.copy()
    else:
        _, _, _, holdout_df = split_b12_cohorts(sol_full, seed=seed)

    holdout_ids = set(holdout_df["id"].astype(str))
    metric = _load_metric_module(metric_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    cand_reports: dict[str, Any] = {}
    per_well_scores: dict[str, dict[str, float | None]] = {}
    for name, pred_path in candidates:
        sub_df = _load_prediction_df(pred_path, holdout_ids)
        det = metric.score_per_well(holdout_df, sub_df, "id", details=True, n_jobs=1)
        pw_pq: dict[str, float | None] = {}
        pairs_l, missed_l, spur_l = [], [], []
        for wid in holdout_df["id"]:
            val = det.get(wid)
            if val is None:
                pw_pq[wid] = None
            elif isinstance(val, (tuple, list)):
                pw_pq[wid] = float(val[0])
                pairs_l.append(float(val[1]))
                missed_l.append(float(val[2]))
                spur_l.append(float(val[3]))
            else:
                pw_pq[wid] = float(val)
        boot = bootstrap_mean(pw_pq, n_boot=10_000, seed=seed)
        per_well_scores[name] = pw_pq
        cand_reports[name] = {
            "path": str(pred_path),
            "sha256": _sha256_file(pred_path),
            "n_wells_scored": boot["n_wells"],
            "curve_pq": boot["mean"],
            "se": boot["se"],
            "ci95": [boot["ci95_lo"], boot["ci95_hi"]],
            "pairs_per_win": float(np.mean(pairs_l)) if pairs_l else None,
            "missed_per_win": float(np.mean(missed_l)) if missed_l else None,
            "spurious_per_win": float(np.mean(spur_l)) if spur_l else None,
        }

    ref_name = candidates[0][0]
    paired_vs_ref: dict[str, Any] = {}
    for name, _ in candidates[1:]:
        paired_vs_ref[f"{name}_vs_{ref_name}"] = paired_bootstrap(
            per_well_scores[ref_name],
            per_well_scores[name],
            n_boot=10_000,
            seed=seed,
        )

    report = {
        "utc_evaluated": datetime.now(timezone.utc).isoformat(),
        "tag": "[b12-holdout135-freeze]" if not is_synthetic else "[synthetic-smoke]",
        "gt_csv": str(gt_csv),
        "gt_sha256": _sha256_file(gt_csv),
        "n_holdout_wells": len(holdout_df),
        "seed": seed,
        "candidates": cand_reports,
        "paired_vs_ref": paired_vs_ref,
    }

    json_p = out_dir / "FREEZE_HOLDOUT135_REPORT.json"
    txt_p = out_dir / "FREEZE_HOLDOUT135_REPORT.txt"
    json_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"=== PRE-FREEZE HOLDOUT135 EVALUATION ({report['tag']}, n={len(holdout_df)}, seed={seed}) ===",
        "candidate | curve_pq | se | 95%_CI | pairs/w | missed/w | spur/w | sha256[:12]",
        "-" * 96,
    ]
    for name, cr in cand_reports.items():
        ci = cr["ci95"]
        p_s = f"{cr['pairs_per_win']:.2f}" if cr["pairs_per_win"] is not None else "-"
        m_s = f"{cr['missed_per_win']:.2f}" if cr["missed_per_win"] is not None else "-"
        s_s = f"{cr['spurious_per_win']:.2f}" if cr["spurious_per_win"] is not None else "-"
        lines.append(
            f"{name:16s} | {cr['curve_pq']:8.4f} | {cr['se']:6.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | "
            f"{p_s:7s} | {m_s:8s} | {s_s:6s} | {cr['sha256'][:12]}"
        )
    for cmp_name, cmp_d in paired_vs_ref.items():
        lines.append(
            f"  {cmp_name}: delta={cmp_d['delta']:+.4f} (SE={cmp_d['se']:.4f}, "
            f"CI=[{cmp_d['ci95_lo']:+.4f}, {cmp_d['ci95_hi']:+.4f}], P={cmp_d['p_better']:.4f})"
        )
    txt_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not is_synthetic:
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        lock_file.write_text(
            json.dumps({"utc_locked": report["utc_evaluated"], "report_json": str(json_p)}, indent=2) + "\n",
            encoding="utf-8",
        )
    return report


def run_smoke_synthetic() -> dict[str, Any]:
    """Run an offline synthetic smoke test without touching real b12."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        gt_rows, c1_rows, c2_rows = [], [], []
        for idx in range(4):
            wid = f"syn_h_{idx}"
            gt_curves = [[[100.0, float(y)] for y in range(20, 220, 10)]]
            c1_rows.append((wid, json.dumps(gt_curves)))
            c2_rows.append((wid, json.dumps([[[102.0, float(y)] for y in range(20, 220, 10)]])))
            gt_rows.append((wid, json.dumps(gt_curves), json.dumps([[0, 0, 300, 300]])))

        gt_csv = td_p / "gt.csv"
        c1_csv = td_p / "cand1.csv"
        c2_zip = td_p / "cand2.csv.zip"
        pd.DataFrame(gt_rows, columns=["id", "curves", "zone"]).to_csv(gt_csv, index=False)
        pd.DataFrame(c1_rows, columns=["id", "curves"]).to_csv(c1_csv, index=False)
        c2_inner = td_p / "submission.csv"
        pd.DataFrame(c2_rows, columns=["id", "curves"]).to_csv(c2_inner, index=False)
        with zipfile.ZipFile(c2_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(c2_inner, arcname="submission.csv")

        rep = evaluate_holdout135(
            gt_csv=gt_csv,
            metric_path=REPO_DIR / "src" / "curve_pq.py",
            candidates=[("cand1", c1_csv), ("cand2", c2_zip)],
            out_dir=td_p / "out",
            lock_file=td_p / "HOLDOUT.lock",
            is_synthetic=True,
        )
        assert rep["candidates"]["cand1"]["curve_pq"] == 1.0
        print("HOLDOUT135_SMOKE_SYNTHETIC_OK!")
        return rep


def _parse_candidate_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"Expected name=path for --candidates, got: {raw}")
    name, p_str = raw.split("=", 1)
    return name.strip(), Path(p_str.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Locked single-shot pre-freeze evaluation on b12 holdout135")
    ap.add_argument("--gt-csv", default=None)
    ap.add_argument("--metric-path", default=None)
    ap.add_argument("--candidates", nargs="+", default=[], help="List of name=pred_csv_or_zip")
    ap.add_argument("--out-dir", default=str(REPO_DIR / "work" / "freeze_holdout135"))
    ap.add_argument("--lock-file", default=str(DEFAULT_LOCK_FILE))
    ap.add_argument("--confirm-final-freeze-single-shot", action="store_true")
    ap.add_argument("--smoke-synthetic", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke_synthetic:
        run_smoke_synthetic()
        return 0
    if not args.gt_csv or not args.metric_path or not args.candidates:
        raise ValueError("--gt-csv, --metric-path, and --candidates are required outside --smoke-synthetic.")
    cands = [_parse_candidate_arg(c) for c in args.candidates]
    rep = evaluate_holdout135(
        gt_csv=Path(args.gt_csv),
        metric_path=Path(args.metric_path),
        candidates=cands,
        out_dir=Path(args.out_dir),
        lock_file=Path(args.lock_file),
        confirm_final_freeze_single_shot=args.confirm_final_freeze_single_shot,
        is_synthetic=False,
    )
    print((Path(args.out_dir) / "FREEZE_HOLDOUT135_REPORT.txt").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
