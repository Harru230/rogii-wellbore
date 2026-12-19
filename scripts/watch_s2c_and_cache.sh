#!/usr/bin/env bash
# Night watcher: waits strictly for target PID of train_seed2curve_full.py,
# sleeps 20s after GPU release, runs Gate-0 (auto-selecting RAW/EMA & full/W1024),
# and caches dev280 -> b11 onto /mnt/e/rogii_cache/s2c_full_cache/.
set -euo pipefail

TARGET_PID="${1:?Usage: watch_s2c_and_cache.sh <PID>}"
cd /home/adamp/rogii
mkdir -p /mnt/e/rogii_cache/s2c_full_cache

echo "[watcher] Monitoring PID ${TARGET_PID}..."
while ps -p "${TARGET_PID}" > /dev/null 2>&1; do
    sleep 60
done

echo "[watcher] PID ${TARGET_PID} finished. Waiting 20s for GPU release..."
sleep 20

echo "[watcher] Starting Gate-0 benchmark..."
.venv/bin/python -u scripts/run_s2c_gate0_and_cache.py --gate0 \
    2>&1 | tee /mnt/e/rogii_cache/s2c_full_cache/gate0.log

echo "[watcher] Starting compact 1D cache (dev280 -> b11)..."
.venv/bin/python -u scripts/run_s2c_gate0_and_cache.py --cache \
    2>&1 | tee /mnt/e/rogii_cache/s2c_full_cache/cache.log

echo "[watcher] ALL_DONE."
