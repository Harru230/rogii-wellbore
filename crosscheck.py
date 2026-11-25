"""crosscheck.py - Verifies exact parity between local `src.curve_pq` (Python & Rust) and official `metric.py`."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import pandas as pd

from oracle import break_at_null_gaps
from src import curve_pq as local_metric


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/train_curves_b12.csv")
    ap.add_argument("--metric-path", default="data/metric.py")
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    if not os.path.isfile(args.csv):
        print(f"SKIP: {args.csv} not found yet. Download train_curves_b12.csv first.")
        sys.exit(0)

    sol = pd.read_csv(args.csv, dtype={"id": str}).head(args.limit).reset_index(drop=True)
    sol["Usage"] = "Public"
    preds = []
    for c_str in sol["curves"]:
        cs = break_at_null_gaps(json.loads(c_str))
        preds.append(json.dumps(cs[::2] if len(cs) > 1 else cs, separators=(",", ":")))
    sub = pd.DataFrame({"id": sol["id"], "curves": preds})

    s_py = local_metric.score(sol, sub, "id", n_jobs=1, use_native=False)
    s_rs = local_metric.score(sol, sub, "id", n_jobs=1, use_native=True)
    print(f"local Python Curve-PQ: {s_py:.8f}")
    print(f"local Rust   Curve-PQ: {s_rs:.8f}")

    if os.path.isfile(args.metric_path):
        spec = importlib.util.spec_from_file_location("official_metric", args.metric_path)
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        s_off = float(official.score(sol, sub, "id"))
        print(f"official     Curve-PQ: {s_off:.8f}")
        ok = abs(s_off - s_py) < 1e-6 and abs(s_off - s_rs) < 1e-6
    else:
        print(f"(official {args.metric_path} not downloaded yet; checking Python vs Rust kernel)")
        ok = abs(s_py - s_rs) < 1e-6

    print("SHODA" if ok else "ROZDIL - zkontroluj verze")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
