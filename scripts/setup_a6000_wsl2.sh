#!/usr/bin/env bash
# Idempotent WSL2 Ubuntu setup & data readiness check for RTX A6000 full training (`b01..b10` + `b12` OOF).
set -euo pipefail

cd "$(dirname "$0")/.."
DATA_ROOT="${ROGII_DATA_ROOT:-data}"
DO_DOWNLOAD=0
if [ "${1:-}" = "--download" ]; then
    DO_DOWNLOAD=1
fi

mkdir -p "$DATA_ROOT" work/checkpoints

if [ ! -d ".venv" ]; then
    echo "Creating Python .venv..."
    python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "Installing core dependencies..."
python -m pip install --upgrade pip >/dev/null
pip install -r requirements.txt kaggle >/dev/null

if ! python -c "import torch; assert torch.cuda.is_available(), torch.cuda.is_available()" 2>/dev/null; then
    echo "WARN: PyTorch CUDA is NOT active in .venv."
    echo "Install CUDA PyTorch in .venv with:"
    echo "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126"
    exit 1
fi
python -c "import torch; print('CUDA devices:', [f'{i}:{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory/1024**3:.1f}GB)' for i in range(torch.cuda.device_count())])"

if command -v rustc >/dev/null 2>&1 || [ -x "$HOME/.cargo/bin/rustc" ]; then
    bash scripts/build_native.sh
else
    echo "INFO: rustc not found; crosscheck/metric will still work cleanly."
fi

have_all_data=1
for req in metric.py sample_submission.csv train_curves_b12.csv; do
    if ! find "$DATA_ROOT" -maxdepth 3 -name "$req" | grep -q .; then
        have_all_data=0
    fi
done
for i in $(seq -w 1 10); do
    if ! find "$DATA_ROOT" -maxdepth 3 -name "train_curves_b${i}.csv" | grep -q . || \
       ! find "$DATA_ROOT" -maxdepth 3 -type d -name "train_images_b${i}" | grep -q .; then
        have_all_data=0
    fi
done
if ! find "$DATA_ROOT" -maxdepth 3 -type d -name "train_images_b12" | grep -q .; then
    have_all_data=0
fi

if [ "$have_all_data" -eq 0 ]; then
    if [ "$DO_DOWNLOAD" -eq 1 ]; then
        echo "Downloading asimandia/rogii-wellbore-test and asimandia/rogii-wellbore-train into $DATA_ROOT ..."
        kaggle datasets download -d asimandia/rogii-wellbore-test -p "$DATA_ROOT"
        if [ -f "$DATA_ROOT/rogii-wellbore-test.zip" ]; then
            unzip -qo "$DATA_ROOT/rogii-wellbore-test.zip" -d "$DATA_ROOT"
            rm -f "$DATA_ROOT/rogii-wellbore-test.zip"
        fi
        kaggle datasets download -d asimandia/rogii-wellbore-train -p "$DATA_ROOT"
        if [ -f "$DATA_ROOT/rogii-wellbore-train.zip" ]; then
            unzip -qo "$DATA_ROOT/rogii-wellbore-train.zip" -x "train_masks_*" -d "$DATA_ROOT"
            rm -f "$DATA_ROOT/rogii-wellbore-train.zip"
        fi
    else
        echo "ERROR: Missing required b01..b10, b12, or test files under $DATA_ROOT."
        echo "Re-run with: bash scripts/setup_a6000_wsl2.sh --download"
        exit 1
    fi
fi

echo "Running metric crosscheck..."
METRIC_PATH="$(find "$DATA_ROOT" -maxdepth 3 -name "metric.py" | head -n 1)"
B12_CSV="$(find "$DATA_ROOT" -maxdepth 3 -name "train_curves_b12.csv" | head -n 1)"
python crosscheck.py --csv "$B12_CSV" --metric-path "$METRIC_PATH" --limit 25

echo "SETUP OK — ready to launch A6000 full training."
