#!/usr/bin/env bash
# Optional night watcher (DO NOT LAUNCH without user GO).
# Waits for PID 485 (train_seed2curve_full.py) to exit, then runs Gate-0 (15 min)
# and compact 1D caching for b11 + dev280 onto /mnt/e/rogii_cache/s2c_full_cache/.
set -euo pipefail

cd /home/adamp/rogii
mkdir -p /mnt/e/rogii_cache/s2c_full_cache

echo "[watcher] Waiting for train_seed2curve_full.py to finish..."
while pgrep -f "train_seed2curve_full.py" > /dev/null; do
    sleep 60
done

echo "[watcher] Training finished. Starting Gate-0 benchmark..."
.venv/bin/python -u scripts/run_s2c_gate0_and_cache.py --gate0 \
    2>&1 | tee /mnt/e/rogii_cache/s2c_full_cache/gate0.log

echo "[watcher] Starting compact 1D cache for b11 + dev280..."
.venv/bin/python -u scripts/run_s2c_gate0_and_cache.py --cache \
    2>&1 | tee /mnt/e/rogii_cache/s2c_full_cache/cache.log

echo "[watcher] DONE."
