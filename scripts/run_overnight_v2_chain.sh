#!/usr/bin/env bash
set -euo pipefail

# Unified rock-solid overnight chain:
#   Step 0: Finish dev280 fusion (resumes atomically from 160/160 b11 + 7/280 dev280 cache).
#   Step 1: Validate [b12-dev280-nested] report + models + 50-well parity -> stage local Kaggle 2xT4 bundle.
#           If fusion fails -> write FAILED and abort (NEVER write DONE!).
#   Step 2: Expand wise50 pool (+6,000 targeted mode='P' & gt>=6 b01..b10 windows) and warm-start
#           DenseFlux v2 into /mnt/e/rogii_cache/denseflux_v2/ until 05:45 CET soft stop + evals.
#   Step 3: Build unified MORNING_REPORT_20261216.md and write DONE ONLY on 100% success.

REPO_DIR="$HOME/rogii"
PY="$REPO_DIR/.venv/bin/python"
FUSION_DIR="/mnt/e/rogii_cache/df_fusion_v1"
V2_DIR="/mnt/e/rogii_cache/denseflux_v2"
STATUS_FILE="$V2_DIR/CHAIN_STATUS.txt"
CHAIN_LOG="$V2_DIR/chain.log"

mkdir -p "$V2_DIR" "$FUSION_DIR"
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
rm -rf /dev/shm/_df_fusion_ipc
echo "RUNNING started $(date '+%Y-%m-%d %H:%M:%S')" > "$STATUS_FILE"
echo "=== [CHAIN] Started $(date '+%Y-%m-%d %H:%M:%S') ==="

# Step 0: Run / resume full 160 b11 + 280 dev280 fusion pipeline (skip if already validated complete)
if [[ -f "$FUSION_DIR/denseflux_fusion_report.json" && -f "$FUSION_DIR/denseflux_fusion_models.pkl" ]]; then
    echo "=== [CHAIN] Step 0/3: Reusing completed dev280 fusion report & models ==="
else
    echo "=== [CHAIN] Step 0/3: DenseFlux + P4B_5 (wise50) fusion (160 b11 + 280 dev280) ==="
    "$PY" -u scripts/train_denseflux_fusion_ranker.py \
        --b11-limit 160 \
        --b12-limit 0 \
        --tile-batch 6 \
        --decode-workers 2 2>&1 | tee -a "$FUSION_DIR/full_run.log"
fi

# Step 1: Validate fusion & stage local Kaggle bundle on E: (aborts chain if fusion failed!)
echo "=== [CHAIN] Step 1/3: Post-fusion validation & Kaggle staging ==="
"$PY" -u scripts/stage_and_report_overnight.py --phase post-fusion
"$PY" -u scripts/stage_and_report_overnight.py --phase morning-report

# Step 2: Targeted DenseFlux v2 pool expansion (+3,000 P & gt>=6 -> 12,000 total) + warm-start training until 05:45 CET
echo "=== [CHAIN] Step 2/3: DenseFlux v2 targeted scaling -> 05:45 CET soft stop ==="
"$PY" -u scripts/train_denseflux_v2.py \
    --out-dir "$V2_DIR" \
    --add-palette 1500 \
    --add-crowded 1500 \
    --add-bilevel 0 \
    --add-rgb 0 \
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
