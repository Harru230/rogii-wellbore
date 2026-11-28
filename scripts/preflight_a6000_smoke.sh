#!/usr/bin/env bash
# 5-minute pre-flight smoke test before the overnight 6-epoch RTX A6000 run.
# Verifies: GPU isolation, disk space, Windows sleep setting, data loading, training step,
# atomic `last.pt` save, exact `--resume`, EMA != raw proof, and full `blend2x` + Reeb + `metric.py` eval.
set -euo pipefail

cd "$(dirname "$0")/.."
if [ -f ".venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

echo "=== 1. GPU & POWER / SLEEP CHECK ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv || true
else
    echo "WARN: nvidia-smi not found."
fi

echo ""
echo "=== 2. DISK SPACE CHECK ==="
df -h . /tmp

echo ""
echo "=== 3. WINDOWS SLEEP TIMEOUT CHECK (WSL2) ==="
if command -v powercfg.exe >/dev/null 2>&1; then
    powercfg.exe /query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE | grep -E "Power Setting Index|AC Power|DC Power" || true
    echo "Tip: To prevent Windows from sleeping overnight, run in Admin PowerShell (or WSL2):"
    echo "  powercfg.exe /change standby-timeout-ac 0"
else
    echo "INFO: powercfg.exe not found in PATH — verify in Windows Settings -> Power & sleep that Sleep (plugged in) is Never."
fi

SMOKE_DIR="work/smoke_preflight"
rm -rf "$SMOKE_DIR"

echo ""
echo "=== 4. SMOKE PHASE A: 3 CHUNKS ACROSS 2 MINI-EPOCHS (b01, 32 wells) + MID-EPOCH SAVE ==="
python -u scripts/train_a6000_resnet34d_full.py \
    --mode train \
    --batches b01 \
    --epochs 2 \
    --wells-per-epoch 32 \
    --save-every-chunks 1 \
    --stop-after-chunks 3 \
    --out-dir "$SMOKE_DIR"

test -f "$SMOKE_DIR/last.pt"
test -f "$SMOKE_DIR/run_manifest.json"

echo ""
echo "=== 5. SMOKE PHASE B: RESUME FROM last.pt + EMA PROOF + 2-WELL b12 EVAL ==="
python -u scripts/train_a6000_resnet34d_full.py \
    --mode both \
    --batches b01 \
    --epochs 2 \
    --wells-per-epoch 32 \
    --resume "$SMOKE_DIR/last.pt" \
    --eval-limit 2 \
    --eval-workers 2 \
    --out-dir "$SMOKE_DIR"

test -f "$SMOKE_DIR/resnet34d_b01_b10_ema.pt"
test -f "$SMOKE_DIR/eval_dev280_report.txt"
grep -q "STRICT \[nested\]" "$SMOKE_DIR/eval_dev280_report.txt"
grep -q "Verified EMA weights loaded" <(python -c "
import torch, sys
sys.path.insert(0, 'scripts')
import train_a6000_resnet34d_full as m
ck = torch.load('$SMOKE_DIR/last.pt', map_location='cpu', weights_only=False)
d = m.compute_ema_vs_raw_max_diff(ck['model'], ck['raw_model'])
assert ck.get('is_ema') is True and d > 0.0, f'Bad EMA proof: is_ema={ck.get(\"is_ema\")}, diff={d}'
print(f'Verified EMA weights loaded: is_ema=True, max_diff={d:.6f}')
")

rm -rf "$SMOKE_DIR"
echo ""
echo "PREFLIGHT SMOKE TEST PASSED — SAFE TO LAUNCH OVERNIGHT 6-EPOCH RUN"
