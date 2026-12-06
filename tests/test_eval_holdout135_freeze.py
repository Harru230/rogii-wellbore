"""Unit tests for locked b12 holdout135 pre-freeze evaluation harness."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_holdout135_freeze as eh  # noqa: E402


def test_split_b12_cohorts_disjointness() -> None:
    rows = [{"id": f"w_{i:03d}", "curves": "[]", "zone": "[]"} for i in range(415)]
    df = pd.DataFrame(rows)
    seen80, fresh200, dev280, holdout135 = eh.split_b12_cohorts(df, seed=eh.SEED)
    assert len(seen80) == 80
    assert len(fresh200) == 200
    assert len(dev280) == 280
    assert len(holdout135) == 135
    assert set(seen80["id"]).isdisjoint(set(holdout135["id"]))
    assert set(fresh200["id"]).isdisjoint(set(holdout135["id"]))
    assert set(dev280["id"]) | set(holdout135["id"]) == set(df["id"])


def test_safety_lock_blocks_unconfirmed_and_rerun(tmp_path: Path) -> None:
    lock_p = tmp_path / "HOLDOUT135_EVALUATED.lock"
    with pytest.raises(RuntimeError, match="confirm-final-freeze-single-shot"):
        eh.enforce_single_shot_lock(confirm_flag=False, lock_file=lock_p)

    eh.enforce_single_shot_lock(confirm_flag=True, lock_file=lock_p)
    lock_p.write_text("locked\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="already evaluated"):
        eh.enforce_single_shot_lock(confirm_flag=True, lock_file=lock_p)


def test_end_to_end_synthetic_freeze_eval_and_lock(tmp_path: Path) -> None:
    gt_rows, c1_rows, c2_rows = [], [], []
    # 284 wells so split_b12_cohorts (80 + 200) leaves 4 wells in holdout135
    for idx in range(284):
        wid = f"w_h_{idx:03d}"
        gt_curves = [[[100.0, float(y)] for y in range(20, 220, 10)]]
        c2_curves = [[[101.0, float(y)] for y in range(20, 220, 10)]]
        c1_rows.append((wid, json.dumps(gt_curves)))
        c2_rows.append((wid, json.dumps(c2_curves)))
        gt_rows.append((wid, json.dumps(gt_curves), json.dumps([[0, 0, 300, 300]])))

    gt_csv = tmp_path / "gt.csv"
    c1_csv = tmp_path / "cand1.csv"
    c2_zip = tmp_path / "cand2.csv.zip"
    pd.DataFrame(gt_rows, columns=["id", "curves", "zone"]).to_csv(gt_csv, index=False)
    pd.DataFrame(c1_rows, columns=["id", "curves"]).to_csv(c1_csv, index=False)
    c2_inner = tmp_path / "sub.csv"
    pd.DataFrame(c2_rows, columns=["id", "curves"]).to_csv(c2_inner, index=False)
    with zipfile.ZipFile(c2_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(c2_inner, arcname="sub.csv")

    out_dir = tmp_path / "out"
    lock_p = tmp_path / "HOLDOUT.lock"
    rep = eh.evaluate_holdout135(
        gt_csv=gt_csv,
        metric_path=REPO_ROOT / "src" / "curve_pq.py",
        candidates=[("cand1", c1_csv), ("cand2", c2_zip)],
        out_dir=out_dir,
        lock_file=lock_p,
        confirm_final_freeze_single_shot=True,
        is_synthetic=False,
    )
    assert rep["candidates"]["cand1"]["curve_pq"] == 1.0
    assert rep["candidates"]["cand2"]["curve_pq"] == 1.0
    assert "cand2_vs_cand1" in rep["paired_vs_ref"]
    assert (out_dir / "FREEZE_HOLDOUT135_REPORT.json").is_file()
    assert (out_dir / "FREEZE_HOLDOUT135_REPORT.txt").is_file()
    assert lock_p.is_file()

    # Second run must fail due to lock file
    with pytest.raises(RuntimeError, match="already evaluated"):
        eh.evaluate_holdout135(
            gt_csv=gt_csv,
            metric_path=REPO_ROOT / "src" / "curve_pq.py",
            candidates=[("cand1", c1_csv)],
            out_dir=out_dir,
            lock_file=lock_p,
            confirm_final_freeze_single_shot=True,
            is_synthetic=False,
        )
