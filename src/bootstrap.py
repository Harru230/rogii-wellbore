"""Well-level bootstrap confidence intervals and paired significance testing (Solar protocol)."""
from __future__ import annotations

import numpy as np


def bootstrap_mean(per_well: dict[str, float | None], n_boot: int = 10_000, seed: int = 2026) -> dict:
    """Compute mean, SE, and 95% CI across scored wells."""
    vals = np.array([v for k, v in sorted(per_well.items()) if v is not None], dtype=np.float64)
    n = len(vals)
    if n == 0:
        return {"n_wells": 0, "mean": 0.0, "se": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n_wells": n,
        "mean": float(vals.mean()),
        "se": float(means.std(ddof=1)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
    }


def paired_bootstrap(
    ref_per_well: dict[str, float | None],
    cand_per_well: dict[str, float | None],
    n_boot: int = 10_000,
    seed: int = 2026,
) -> dict:
    """Paired bootstrap over wells present in both dicts (`cand - ref`).

    Accept rule (Solar Know-How Section 4): nested `delta >= +0.002` AND `p_better > 0.95`.
    """
    keys = sorted(k for k, v in ref_per_well.items() if v is not None and cand_per_well.get(k) is not None)
    n = len(keys)
    if n == 0:
        return {"n_wells": 0, "delta": 0.0, "se": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_better": 0.0}
    ref = np.array([ref_per_well[k] for k in keys], dtype=np.float64)
    cand = np.array([cand_per_well[k] for k in keys], dtype=np.float64)
    diffs = cand - ref
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_deltas = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "n_wells": n,
        "ref_mean": float(ref.mean()),
        "cand_mean": float(cand.mean()),
        "delta": float(diffs.mean()),
        "se": float(boot_deltas.std(ddof=1)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_better": float((boot_deltas > 0.0).mean()),
    }
