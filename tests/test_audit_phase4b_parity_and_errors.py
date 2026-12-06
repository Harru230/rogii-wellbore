from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

from scripts import audit_phase4b_parity_and_errors as audit
from scripts import kaggle_phase4b_b11_dev280 as p4b


def _fake_b12(n: int = 415) -> pd.DataFrame:
    return pd.DataFrame({"id": [f"w{i:04d}" for i in range(n)], "curves": ["[]"] * n, "zone": ["[]"] * n})


def test_select_parity_well_ids_stratified_and_excludes_holdout() -> None:
    df = _fake_b12()
    ids = audit.select_parity_well_ids(df, n_wells=50, seed=2026)
    _, _, dev280, holdout135 = p4b.split_b12_cohorts(df, seed=2026)
    assert len(ids) == 50 and len(set(ids)) == 50
    assert set(ids) <= set(dev280["id"].astype(str))
    assert set(ids).isdisjoint(set(holdout135["id"].astype(str)))
    seen80, _, _, _ = p4b.split_b12_cohorts(df, seed=2026)
    assert len(set(ids) & set(seen80["id"].astype(str))) == 14
    assert ids == audit.select_parity_well_ids(df, n_wells=50, seed=2026)


def test_select_parity_well_ids_small_pool_tops_up() -> None:
    ids = audit.select_parity_well_ids(_fake_b12(2), n_wells=2, seed=2026)
    assert len(ids) == 2


def test_audit_smoke_synthetic_parity_and_buckets() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_phase4b_parity_and_errors.py"
    res = subprocess.run([sys.executable, str(script), "--smoke-synthetic"], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    assert "PHASE4B_AUDIT_SMOKE_OK!" in res.stdout
