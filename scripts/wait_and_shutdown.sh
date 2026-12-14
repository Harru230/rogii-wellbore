#!/usr/bin/env bash
# Wait for an active ROGII training/fusion/eval process to finish, flush disk
# caches, and then shut down the PC cleanly. Never interrupts a running job.
#
# Usage:
#   bash scripts/wait_and_shutdown.sh 'train_phase5_fusion_ranker\.py|run_pc_autopilot\.sh'
set -euo pipefail

PATTERN="${1:-run_pc_autopilot\\.sh|train_phase5_query_inst\\.py|train_phase5_fusion_ranker\\.py|eval_phase5_standalone\\.py}"
POLL_SEC="${POLL_SEC:-60}"

echo "[wait_and_shutdown] watching pattern: $PATTERN (poll=${POLL_SEC}s)"
while pgrep -f "$PATTERN" >/dev/null 2>&1; do
  sleep "$POLL_SEC"
done

echo "[wait_and_shutdown] no matching processes running; syncing disks..."
sync

if [ -x "/mnt/c/Windows/System32/shutdown.exe" ]; then
  echo "[wait_and_shutdown] invoking Windows shutdown (/s /t 60)"
  /mnt/c/Windows/System32/shutdown.exe /s /t 60
else
  echo "[wait_and_shutdown] invoking Linux shutdown -h +1"
  shutdown -h +1
fi
