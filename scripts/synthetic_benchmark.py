"""Generates a realistic synthetic multi-track well-log benchmark & runs `oracle.py` error decomposition.

Simulates 12 wells (1200 x 6400 px = four 1600-row evaluation windows per well, 2 annotated tracks):
  - Overlapping/crossing continuous curves per track (2 to 4 curves per track)
  - Dashed / occluded curves with `null` gaps (including occasional short <50px dashes)
  - Wrap-around "jumping lines" leaving the right edge of a track and re-entering on the left edge
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from oracle import run_oracle  # noqa: E402


def generate_synthetic_wells(n_wells: int = 12, height: int = 6400, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    tracks = [(60.0, 420.0), (500.0, 880.0)]  # two annotated tracks; x in [920, 1200] left unannotated

    for w_idx in range(n_wells):
        wid = f"syn{w_idx:05d}"
        zone = [[t0, 20.0, t1, float(height - 20)] for (t0, t1) in tracks]
        curves = []

        for t_idx, (x_lo, x_hi) in enumerate(tracks):
            t_mid = 0.5 * (x_lo + x_hi)
            t_amp = 0.38 * (x_hi - x_lo)
            n_cur = int(rng.integers(2, 4))  # 2 or 3 curves in this track that cross each other

            for c_idx in range(n_cur):
                ys = np.arange(40.0, height - 40.0, 8.0)
                f1 = rng.uniform(0.0018, 0.0045)
                f2 = rng.uniform(0.006, 0.014)
                p1 = rng.uniform(0, 2 * np.pi)
                p2 = rng.uniform(0, 2 * np.pi)
                raw_x = t_mid + t_amp * (0.72 * np.sin(f1 * ys + p1) + 0.38 * np.cos(f2 * ys + p2))

                # Make one curve in every second well a wrap-around "jumping line"
                is_jumping = (t_idx == 1 and c_idx == 0 and w_idx % 2 == 0)
                if is_jumping:
                    width_t = (x_hi - x_lo) - 20.0
                    unwrapped = (raw_x - (x_lo + 10.0)) + 1.35 * width_t * np.sin(0.0012 * ys + p1)
                    xs = (x_lo + 10.0) + np.mod(unwrapped, width_t)
                else:
                    xs = np.clip(raw_x, x_lo + 8.0, x_hi - 8.0)

                # Make one curve dashed/gapped (with `null` gaps, plus occasional short <50px segments)
                is_gapped = (c_idx == n_cur - 1 and t_idx == 0)
                poly = []
                if is_gapped:
                    i = 0
                    while i < len(ys):
                        run_steps = int(rng.choice([5, 18, 35, 55], p=[0.15, 0.35, 0.30, 0.20]))  # 5*8=40px (<50px!)
                        chunk = np.column_stack([xs[i:i + run_steps], ys[i:i + run_steps]])
                        if len(chunk) >= 2:
                            if poly:
                                poly.append(None)
                            poly.extend(np.rint(chunk).astype(int).tolist())
                        gap_steps = int(rng.integers(4, 16))  # 32..128 px vertical gap
                        i += run_steps + gap_steps
                else:
                    pts = np.column_stack([xs, ys])
                    poly = np.rint(pts).astype(int).tolist()

                if len([p for p in poly if p is not None]) >= 2:
                    curves.append(poly)

        rows.append({
            "id": wid,
            "curves": json.dumps(curves, separators=(",", ":")),
            "zone": json.dumps(zone, separators=(",", ":")),
        })

    return pd.DataFrame(rows)


def main():
    out_csv = Path("work/synthetic_b12.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_wells(n_wells=12, height=6400, seed=2026)
    df.to_csv(out_csv, index=False)
    run_oracle(
        df=df,
        source_file=str(out_csv),
        eval_tag="[synthetic-sim]",
        widths=(1, 5),
        masks_dir=None,
        images_dir=None,
    )


if __name__ == "__main__":
    main()
