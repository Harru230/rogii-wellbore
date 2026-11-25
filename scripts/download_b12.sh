#!/usr/bin/env bash
# Downloads ONLY the lightweight files needed for the local CPU Oracle & validation setup:
#   - metric.py, metric_native.rs, AGENTS.md, sample_submission.csv
#   - train_curves_b12.csv (~450 MB uncompressed)
# Optional flag `--with-masks` also downloads `train_masks_b12` PNGs.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data

if ! command -v kaggle >/dev/null 2>&1; then
    echo "ERROR: kaggle CLI not found. Install via: pip install kaggle && place ~/.kaggle/kaggle.json"
    exit 1
fi

echo "Downloading official metric.py, AGENTS.md, sample_submission.csv, and train_curves_b12.csv..."
for f in metric.py metric_native.rs AGENTS.md sample_submission.csv train_curves_b12.csv train_manifest.csv; do
    kaggle competitions download -c rogii-2-wellbore-curve-tracing -f "$f" -p data/
    if [ -f "data/${f}.zip" ]; then
        unzip -qo "data/${f}.zip" -d data/
        rm -f "data/${f}.zip"
    fi
done

echo "Compiling native Rust Curve-PQ kernel..."
bash scripts/build_native.sh

echo "Running metric crosscheck against official data/metric.py..."
python crosscheck.py --csv data/train_curves_b12.csv --metric-path data/metric.py --limit 25

echo "Ready! Run the full b12 Oracle & error decomposition with:"
echo "  python oracle.py --csv data/train_curves_b12.csv --widths 1,5 --limit 60 --out work/oracle_b12_60.csv"
