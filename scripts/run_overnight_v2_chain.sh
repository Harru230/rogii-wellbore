#!/usr/bin/env bash
set -euo pipefail

# Automated overnight chain:
#   1. Wait cleanly for running dev280 fusion PID to complete.
#   2. Validate [b12-dev280-nested] report + models + 50-well parity.
#      If fusion failed -> write FAILED and abort (NEVER write DONE!).
#   3. If best stage beats P4B_5 (0.7960, P > 0.95) -> stage clean local Kaggle 2xT4 bundle on E:.
#   4. Expand wise50 pool (+6,000 targeted mode='P' & gt>=6 b01..b10 windows) and
#      warm-start train DenseFlux v2 into /mnt/e/rogii_cache/denseflux_v2/ until 05:45 CET soft stop,
#      followed by b11_eval80 + 4-mode Test 0 comparison.
#   5. Build unified MORNING_REPORT_20261216.md and write DONE ONLY on 100% success.

FUSION_PID="${1:-}"
REPO_DIR="$HOME/rogii"
PY="$REPO_DIR/.venv/bin/python"
V2_DIR="/mnt/e/rogii_cache/denseflux_v2"
STATUS_FILE="$V2_DIR/CHAIN_STATUS.txt"
CHAIN_LOG="$V2_DIR/chain.log"

mkdir -p "$V2_DIR"
exec > >(tee -a "$CHAIN_LOG") 2>&1

on_err() {
    local rc=$?
    local ts
    ts="$(date '+%Y-%m-%d %H:%M:%S')"
    echo "FAILED rc=$rc at $ts" > "$STATUS_FILE"
    echo "[CHAIN] FAILED (rc=$rc) at $ts — NEVER writing DONE."
    exit "$rc"
}
trap on_err ERR

cd "$REPO_DIR"
echo "RUNNING started $(date '+%Y-%m-%d %H:%M:%S') waiting_pid=${FUSION_PID:-none}" > "$STATUS_FILE"
echo "=== [CHAIN] Started $(date '+%Y-%m-%d %H:%M:%S') | waiting for fusion PID=${FUSION_PID:-none} ==="

if [[ -n "$FUSION_PID" ]]; then
    while kill -0 "$FUSION_PID" 2>/dev/null; do
        sleep 20
    done
    echo "=== [CHAIN] Fusion PID $FUSION_PID exited at $(date '+%Y-%m-%d %H:%M:%S') ==="
fi

# Step 1: Validate fusion & stage local Kaggle bundle on E: (aborts chain if fusion failed!)
echo "=== [CHAIN] Step 1/3: Post-fusion validation & Kaggle staging ==="
"$PY" -u scripts/stage_and_report_overnight.py --phase post-fusion

# Always write preliminary report immediately after fusion succeeds so even if v2 is interrupted, dev280 is summarized
"$PY" -u scripts/stage_and_report_overnight.py --phase morning-report

# Step 2: Targeted DenseFlux v2 pool expansion + warm-start training until 05:45 CET soft stop + evals
echo "=== [CHAIN] Step 2/3: DenseFlux v2 targeted scaling -> 05:45 CET soft stop ==="
"$PY" -u scripts/train_denseflux_v2.py \
    --out-dir "$V2_DIR" \
    --add-palette 2500 \
    --add-crowded 2500 \
    --add-bilevel 500 \
    --add-rgb 500 \
    --epochs 3 \
    --grad-accum 4 \
    --lr-enc 2.0e-5 \
    --lr-dec 1.2e-4 \
    --ema-decay 0.996 \
    --p-v2-drop 0.25 \
    --w-hn 4.0 \
    --w-mult2 0.75 \
    --stop-at-hhmm 05:45 \
    --ckpt-every-min 12.0 \
    --min-free-gb 15.0 \
    --resume

# Step 3: Unified morning report (fusion + staging + DenseFlux v1 vs v2)
echo "=== [CHAIN] Step 3/3: Building unified MORNING_REPORT_20261216.md ==="
"$PY" -u scripts/stage_and_report_overnight.py --phase morning-report

sync
echo "DONE $(date '+%Y-%m-%d %H:%M:%S')" > "$STATUS_FILE"
echo "=== [CHAIN] ALL STEPS COMPLETED CLEANLY at $(date '+%Y-%m-%d %H:%M:%S') ==="
