#!/usr/bin/env bash
# Phase 5 one-command autopilot for the RTX A6000 (WSL2), non-interactive.
#
#   bash scripts/run_pc_autopilot.sh
#
# Optional environment:
#   DATA=/path/to/data          (must contain train_curves_b12.csv)
#   W1=/path/resnet34d_b01_b10_ema.pt
#   W2=/path/convnext_tiny_v2_b01_b10_ema.pt
#   OUT=/path/to/run_dir        (default: $HOME/rogii_autopilot_runs/<timestamp>)
#   PHASE5_EPOCHS=5             PHASE5_WINDOWS=2400      PHASE5_GRAD_ACCUM=4
#                               (fixed warm pool: one cold pass + 5 warm epochs ~= 10-13 h on A6000)
#   PHASE5_V2_CACHE_GB=120      uint8 train-mode v2/rgb LRU cache budget (0 disables)
#   PHASE5_CACHE_ROOT=/mnt/e/rogii_cache/p5_run1  external cache dir (b11_cache, dev280_cache, tmp_prob)
#   PHASE5_EXCLUDE_B11_JSON=configs/b11_standalone_eval_windows.json
#   PHASE5_VERIFY_DETERMINISM_N=0  recompute N cached b11 wells to check determinism
#   PHASE5_EMA_DECAY=0.995      EMA decay for Run 1 train steps
#   PHASE5_FULL_TRAIN=1         set 0 for the gates only (smoke + overfit)
#   PHASE5_FUSION=1             set 0 to skip the four-stream fusion-ranker
#   PHASE5_PARITY=1             set 0 to skip the 50-well eval==sub audit
#   PHASE5_SUBMIT=1             set 0 to skip the submission zip
#   PHASE5_SELFTRAIN=0          set 1 for the test-time self-training pass
#   SELFTRAIN_STEPS=400         SELFTRAIN_SOURCE=test|fresh200
#   SKIP_PYTEST=0               set 1 to skip tests
#
# Hard aborts: missing data, wrong weight SHA-256, failed smoke or overfit gate.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$HOME/rogii_autopilot_runs/$STAMP}"
if [ -z "${PHASE5_CACHE_ROOT:-}" ]; then
  if [ -d "/mnt/e" ]; then
    PHASE5_CACHE_ROOT="/mnt/e/rogii_cache/$(basename "$OUT")"
  else
    PHASE5_CACHE_ROOT="$OUT"
  fi
fi
PHASE5_B11_CACHE_DIR="${PHASE5_B11_CACHE_DIR:-$PHASE5_CACHE_ROOT/b11_cache}"
PHASE5_DEV280_CACHE_DIR="${PHASE5_DEV280_CACHE_DIR:-$PHASE5_CACHE_ROOT/dev280_cache}"
PHASE5_TMP_DIR="${PHASE5_TMP_DIR:-$PHASE5_CACHE_ROOT/tmp_prob}"
PHASE5_EXCLUDE_B11_JSON="${PHASE5_EXCLUDE_B11_JSON:-$REPO/configs/b11_standalone_eval_windows.json}"
mkdir -p "$OUT/logs" "$OUT/phase5" "$PHASE5_B11_CACHE_DIR" "$PHASE5_DEV280_CACHE_DIR" "$PHASE5_TMP_DIR"
SUMMARY="$OUT/SUMMARY_FOR_AGENT.txt"
LOG="$OUT/autopilot.log"
exec > >(tee -a "$LOG") 2>&1

say() { printf '\n=== %s ===\n' "$*"; }

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

# Hard abort, but never without a summary for the agent to read.
fatal() {
  local rc="$1"; shift
  local msg="$*"
  {
    echo "PHASE 5 AUTOPILOT ABORTED ($STAMP, rc=$rc)"
    echo "$msg"
    echo
    echo "repo=$REPO"
    echo "out=$OUT"
    echo "DATA=${DATA:-<unset>}"
    echo "W1=${W1:-<unset>} sha256=${SHA1:-<none>}"
    echo "W2=${W2:-<unset>} sha256=${SHA2:-<none>}"
    echo
    echo "--- autopilot.log tail ---"
    tail -80 "$LOG" 2>/dev/null || true
  } > "$SUMMARY"
  echo "FATAL: $msg" >&2
  exit "$rc"
}

PY="python"
if [ -x "$REPO/.venv/bin/python" ]; then
  PY="$REPO/.venv/bin/python"
fi

say "Phase 5 autopilot $STAMP"
echo "repo=$REPO"
echo "python=$PY"
echo "out=$OUT"

# ---------------------------------------------------------------- 1. data/weights
say "1/8 discover data and weights"

find_one() {
  local name="$1"
  local roots=("${@:2}")
  local r
  for r in "${roots[@]}"; do
    [ -d "$r" ] || continue
    local hit
    hit="$(find "$r" -maxdepth 6 -type f -name "$name" -print -quit 2>/dev/null || true)"
    if [ -n "$hit" ]; then printf '%s\n' "$hit"; return 0; fi
  done
  return 1
}

if [ -z "${DATA:-}" ]; then
  SEARCH_ROOTS=(
    "$HOME/rogii_data" "$HOME/data" "$HOME/kaggle/input" "$REPO/data" "$REPO/work"
    "/kaggle/input" "/data" "/mnt/c" "/mnt/d" "/mnt/e" "/mnt/f" "/mnt/g" "$HOME"
  )
  for cand in "${SEARCH_ROOTS[@]}"; do
    [ -d "$cand" ] || continue
    hit="$(find "$cand" -maxdepth 6 -type f -name train_curves_b12.csv -print -quit 2>/dev/null || true)"
    if [ -n "$hit" ]; then DATA="$(dirname "$hit")"; break; fi
  done
fi
if [ -z "${DATA:-}" ] || [ ! -f "$DATA/train_curves_b12.csv" ]; then
  fatal 10 "DATA not found or missing train_curves_b12.csv (set DATA=/path/to/data)"
fi
DATA="$(cd "$DATA" && pwd)"
echo "DATA=$DATA"

if [ -z "${W1:-}" ]; then
  W1="$(find_one resnet34d_b01_b10_ema.pt "$DATA" "$REPO" "$HOME" || true)"
fi
if [ -z "${W2:-}" ]; then
  W2="$(find_one convnext_tiny_v2_b01_b10_ema.pt "$DATA" "$REPO" "$HOME" || true)"
fi
if [ -z "${W1:-}" ] || [ ! -f "$W1" ]; then fatal 11 "W1 (resnet34d_b01_b10_ema.pt) not found"; fi
if [ -z "${W2:-}" ] || [ ! -f "$W2" ]; then fatal 12 "W2 (convnext_tiny_v2_b01_b10_ema.pt) not found"; fi
W1="$(cd "$(dirname "$W1")" && pwd)/$(basename "$W1")"
W2="$(cd "$(dirname "$W2")" && pwd)/$(basename "$W2")"
echo "W1=$W1"
echo "W2=$W2"

SHA1="$(sha256_of "$W1")"
SHA2="$(sha256_of "$W2")"
echo "W1 sha256=$SHA1"
echo "W2 sha256=$SHA2"
if [ "${SHA1:0:8}" != "87af2f3f" ]; then fatal 13 "W1 SHA-256 prefix ${SHA1:0:8} != 87af2f3f"; fi
if [ "${SHA2:0:8}" != "c4987bd4" ]; then fatal 14 "W2 SHA-256 prefix ${SHA2:0:8} != c4987bd4"; fi
echo "SHA check: OK"

# ---------------------------------------------------------------- 2. metric native
say "2/8 native metric"
EXT="so"
[ "$(uname -s)" = "Darwin" ] && EXT="dylib"
SO="$REPO/src/libmetric_native.$EXT"
if [ ! -f "$SO" ]; then
  RUSTC="$(command -v rustc || true)"
  [ -z "$RUSTC" ] && [ -x "$HOME/.cargo/bin/rustc" ] && RUSTC="$HOME/.cargo/bin/rustc"
  if [ -n "${RUSTC:-}" ] && [ -f "$REPO/src/metric_native.rs" ]; then
    echo "compiling src/metric_native.rs -> $SO"
    "$RUSTC" --crate-type cdylib -C opt-level=3 "$REPO/src/metric_native.rs" -o "$SO"
  else
    echo "WARN: rustc unavailable; python metric fallback will be used (slower)"
  fi
fi
[ -f "$SO" ] && echo "native metric: $SO ($(sha256_of "$SO"))"

# ---------------------------------------------------------------- 3. env report
say "3/8 environment"
"$PY" - <<'PYEOF' | tee "$OUT/env_report.txt"
import json, platform, sys
try:
    import torch
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else None,
        "bf16": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
    }
except Exception as exc:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "torch_error": repr(exc)}
print(json.dumps(info, indent=2))
PYEOF
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv | tee -a "$OUT/env_report.txt" || true
"$PY" - <<'PYEOF' | tee -a "$OUT/env_report.txt"
import json
from src.window_query_segmenter import CONTEXT_PX, WINDOW_H, estimate_attention_tokens
print(json.dumps({"attention_tokens_multiscale_1728x3500": estimate_attention_tokens(WINDOW_H + 2 * CONTEXT_PX, 3500, (16, 32))}, indent=2))
PYEOF

# ---------------------------------------------------------------- 4. tests
if [ "${SKIP_PYTEST:-0}" != "1" ]; then
  say "4/8 pytest (phase5 torch + inference + streams)"
  set +e
  "$PY" -m pytest -q tests/test_window_query_segmenter_torch.py tests/test_phase5_infer.py \
      tests/test_phase5_streams.py tests/test_phase5_scripts.py tests/test_phase5_lazy_imports.py \
      tests/test_window_query_segmenter.py tests/test_train_phase5_query_inst.py \
      > "$OUT/logs/pytest.log" 2>&1
  RC=$?
  set -e
  tail -20 "$OUT/logs/pytest.log"
  if [ $RC -ne 0 ]; then
    fatal 20 "pytest failed (rc=$RC), see $OUT/logs/pytest.log"
  fi
else
  say "4/8 pytest skipped (SKIP_PYTEST=1)"
fi

# ---------------------------------------------------------------- 5. smoke
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
  say "5/8 Phase 5 smoke (5 windows incl. tallest well)"
  set +e
  "$PY" -u scripts/train_phase5_query_inst.py \
    --data-root "$DATA" --out-dir "$OUT/phase5/smoke" --v2-weights "$W2" \
    --mode smoke --smoke-windows 5 --attn-stride 16,32 --grad-checkpointing \
    > "$OUT/logs/phase5_smoke.log" 2>&1
  RC=$?
  set -e
  tail -40 "$OUT/logs/phase5_smoke.log"
  if [ $RC -ne 0 ]; then
    fatal 21 "smoke failed (rc=$RC), see $OUT/logs/phase5_smoke.log"
  fi
  cp -f "$OUT/phase5/smoke/phase5_smoke_report.json" "$OUT/" 2>/dev/null || true
else
  say "5/8 smoke skipped (SKIP_SMOKE=1)"
fi

# ---------------------------------------------------------------- 6. overfit gate
if [ "${SKIP_OVERFIT:-0}" != "1" ]; then
  say "6/8 Phase 5 overfit gate (8 mixed windows, oracle decode + raw model, target mean_pq > 0.90)"
  set +e
  "$PY" -u scripts/train_phase5_query_inst.py \
    --data-root "$DATA" --out-dir "$OUT/phase5/overfit" --v2-weights "$W2" \
    --mode overfit --overfit-windows 8 --overfit-steps 1200 --overfit-eval-every 200 \
    --overfit-threshold 0.90 --oracle-threshold 0.95 \
    --backbone-lr-mult 0.15 --warmup-steps 100 \
    --attn-stride 16,32 --grad-checkpointing \
    > "$OUT/logs/phase5_overfit.log" 2>&1
  RC=$?
  set -e
  tail -40 "$OUT/logs/phase5_overfit.log"
  cp -f "$OUT/phase5/overfit/phase5_overfit_report.json" "$OUT/" 2>/dev/null || true
  if [ $RC -eq 3 ]; then
    fatal 22 "overfit gate failed (mean_pq <= 0.90). Do NOT start a long train."
  elif [ $RC -ne 0 ]; then
    fatal 23 "overfit run failed (rc=$RC), see $OUT/logs/phase5_overfit.log"
  fi
  echo "overfit gate: PASSED"
else
  say "6/8 overfit gate skipped (SKIP_OVERFIT=1; already passed on same code)"
fi

# ---------------------------------------------------------------- 7. optional long runs
# Every step below records its own status. A failure here never hides the
# summary: the gates above already decided whether a long run may start.
STATUS_TRAIN="skipped"
STATUS_FUSION="skipped"
STATUS_PARITY="skipped"
STATUS_SUBMIT="skipped"
STATUS_SELFTRAIN="skipped"
P5_CKPT="$OUT/phase5/train/phase5_query_inst_ema.pt"

if [ "${PHASE5_FULL_TRAIN:-1}" = "1" ]; then
  say "7/8 Phase 5 full train (b01..b10, ${PHASE5_EPOCHS:-5} epochs x ${PHASE5_WINDOWS:-2400} pool)"
  MAX_RETRIES="${PHASE5_MAX_RETRIES:-3}"
  ATTEMPT=0
  PREV_FAIL_STEP="__none__"
  RC=1
  while [ "$ATTEMPT" -le "$MAX_RETRIES" ]; do
    ATTEMPT=$((ATTEMPT + 1))
    [ "$ATTEMPT" -gt 1 ] && echo "[autopilot] resuming train attempt $ATTEMPT/$((MAX_RETRIES + 1)) from checkpoint"
    set +e
    "$PY" -u scripts/train_phase5_query_inst.py \
      --data-root "$DATA" --out-dir "$OUT/phase5/train" --v2-weights "$W2" \
      --mode train --epochs "${PHASE5_EPOCHS:-5}" --windows-per-epoch "${PHASE5_WINDOWS:-2400}" \
      --grad-accum "${PHASE5_GRAD_ACCUM:-4}" \
      --ema-decay "${PHASE5_EMA_DECAY:-0.995}" \
      --save-every-steps "${PHASE5_SAVE_EVERY_STEPS:-200}" \
      --save-every-min "${PHASE5_SAVE_EVERY_MIN:-15}" \
      --attn-stride 16,32 --grad-checkpointing \
      --v2-cache-gb "${PHASE5_V2_CACHE_GB:-120}" \
      >> "$OUT/logs/phase5_train.log" 2>&1
    RC=$?
    set -e
    if [ $RC -eq 0 ] && [ -f "$P5_CKPT" ]; then
      break
    fi
    CUR_STEP="$("$PY" -c 'import json, sys; p=sys.argv[1]
try:
    print(json.load(open(p)).get("global_step", -1))
except Exception:
    print(-1)' "$OUT/phase5/train/phase5_heartbeat.json" 2>/dev/null || echo -1)"
    echo "[autopilot] train attempt $ATTEMPT failed rc=$RC at global_step=$CUR_STEP"
    if [ "$CUR_STEP" = "$PREV_FAIL_STEP" ]; then
      echo "[autopilot] aborting retries: failed twice at identical global_step=$CUR_STEP"
      break
    fi
    PREV_FAIL_STEP="$CUR_STEP"
    sleep 5
  done
  tail -20 "$OUT/logs/phase5_train.log" 2>/dev/null || true
  if [ $RC -eq 0 ] && [ -f "$P5_CKPT" ]; then STATUS_TRAIN="ok"; else STATUS_TRAIN="failed rc=$RC"; fi
  echo "train status: $STATUS_TRAIN ($P5_CKPT)"
  cp -f "$OUT/phase5/train/phase5_run_report.json" "$OUT/" 2>/dev/null || true
fi

if [ -f "$P5_CKPT" ] && [[ "$STATUS_TRAIN" != failed* ]] && [ "${PHASE5_FUSION:-1}" = "1" ]; then
  say "7b/8 four-stream fusion ranker (b11 OOF, dev280 paired bootstrap)"
  FUSION_EXTRA=()
  [ -f "$PHASE5_EXCLUDE_B11_JSON" ] && FUSION_EXTRA+=(--exclude-b11-wells-json "$PHASE5_EXCLUDE_B11_JSON")
  [ "${PHASE5_VERIFY_DETERMINISM_N:-0}" -gt 0 ] && FUSION_EXTRA+=(--verify-determinism-n "$PHASE5_VERIFY_DETERMINISM_N")
  set +e
  "$PY" -u scripts/train_phase5_fusion_ranker.py \
    --data-root "$DATA" --out-dir "$OUT/phase5/fusion" \
    --b11-cache-dir "$PHASE5_B11_CACHE_DIR" \
    --dev280-cache-dir "$PHASE5_DEV280_CACHE_DIR" \
    --phase5-weights "$P5_CKPT" --v1-weights "$W1" --v2-weights "$W2" \
    --tmp-dir "$PHASE5_TMP_DIR" --no-tta-vflip \
    "${FUSION_EXTRA[@]}" \
    >> "$OUT/logs/phase5_fusion.log" 2>&1
  RC=$?
  set -e
  tail -20 "$OUT/logs/phase5_fusion.log" 2>/dev/null || true
  cp -f "$OUT/phase5/fusion/phase5_fusion_report.json" "$OUT/" 2>/dev/null || true
  if [ $RC -eq 0 ] && [ -f "$OUT/phase5/fusion/phase5_fusion_rankers.pkl" ]; then
    STATUS_FUSION="ok"
  else
    STATUS_FUSION="failed rc=$RC"
  fi
  echo "fusion status: $STATUS_FUSION"
fi

if [ -f "$P5_CKPT" ] && [[ "$STATUS_TRAIN" != failed* ]] && [ "${PHASE5_PARITY:-1}" = "1" ]; then
  say "7c/8 eval==sub parity audit (50 wells)"
  set +e
  "$PY" -u scripts/audit_phase5_eval_sub_parity.py \
    --data-root "$DATA" --out-dir "$OUT/phase5/parity" \
    --phase5-weights "$P5_CKPT" --v2-weights "$W2" --n-wells 50 --no-tta-vflip \
    >> "$OUT/logs/phase5_parity.log" 2>&1
  RC=$?
  set -e
  tail -10 "$OUT/logs/phase5_parity.log" 2>/dev/null || true
  cp -f "$OUT/phase5/parity/phase5_parity_report.json" "$OUT/" 2>/dev/null || true
  STATUS_PARITY="$([ $RC -eq 0 ] && echo ok || echo "failed rc=$RC")"
  echo "parity status: $STATUS_PARITY"
fi

if [ "$STATUS_TRAIN" = "ok" ] && [ "${PHASE5_SELFTRAIN:-0}" = "1" ]; then
  say "7e/8 test-time self-training (ultra-clean windows + 70/30 replay)"
  ST_ARGS=(--source "${SELFTRAIN_SOURCE:-test}" --steps "${SELFTRAIN_STEPS:-400}")
  [ "${SELFTRAIN_ANALOG:-1}" = "1" ] && ST_ARGS+=(--analog)
  set +e
  "$PY" -u scripts/phase5_selftrain.py \
    --data-root "$DATA" --out-dir "$OUT/phase5/selftrain" \
    --base-weights "$P5_CKPT" --v2-weights "$W2" "${ST_ARGS[@]}" \
    >> "$OUT/logs/phase5_selftrain.log" 2>&1
  RC=$?
  set -e
  tail -20 "$OUT/logs/phase5_selftrain.log" 2>/dev/null || true
  cp -f "$OUT/phase5/selftrain/phase5_selftrain_report.json" "$OUT/" 2>/dev/null || true
  cp -f "$OUT/phase5/selftrain/phase5_selftrain_analog.json" "$OUT/" 2>/dev/null || true
  STATUS_SELFTRAIN="$([ $RC -eq 0 ] && echo ok || echo "failed rc=$RC")"
  echo "selftrain status: $STATUS_SELFTRAIN"
fi

if [ -f "$P5_CKPT" ] && [[ "$STATUS_TRAIN" != failed* ]] && [ "${PHASE5_SUBMIT:-1}" = "1" ]; then
  if [ -f "$DATA/sample_submission.csv" ] || find "$DATA" -maxdepth 3 -name sample_submission.csv -print -quit 2>/dev/null | grep -q .; then
    say "7d/8 submission (durable JSONL + zip every 25 wells)"
    SUB_PKL=()
    [ "$STATUS_FUSION" = "ok" ] && SUB_PKL=(--models-pkl "$OUT/phase5/fusion/phase5_fusion_rankers.pkl")
    set +e
    "$PY" -u scripts/kaggle_sub_phase5.py \
      --data-root "$DATA" --phase5-weights "$P5_CKPT" \
      --v1-weights "$W1" --v2-weights "$W2" "${SUB_PKL[@]}" \
      --tmp-dir "$PHASE5_TMP_DIR" --no-tta-vflip \
      --out-zip "$OUT/submission.csv.zip" --checkpoint-jsonl "$OUT/partial_submission.jsonl" \
      --backup-dir "$OUT/backups" --backup-every 25 \
      >> "$OUT/logs/phase5_sub.log" 2>&1
    RC=$?
    set -e
    tail -20 "$OUT/logs/phase5_sub.log" 2>/dev/null || true
    cp -f "$OUT/phase5_sub_report.json" "$OUT/" 2>/dev/null || true
    STATUS_SUBMIT="$([ $RC -eq 0 ] && echo ok || echo "failed rc=$RC")"
    echo "submit status: $STATUS_SUBMIT"
  else
    STATUS_SUBMIT="skipped (no sample_submission.csv under DATA)"
    echo "submit status: $STATUS_SUBMIT"
  fi
fi

# ---------------------------------------------------------------- 8. summary
say "8/8 summary"
{
  echo "PHASE 5 AUTOPILOT SUMMARY ($STAMP)"
  echo "repo:   $REPO"
  echo "git:    $(git rev-parse --short HEAD 2>/dev/null || echo unknown) $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo '')"
  echo "out:    $OUT"
  echo "DATA:   $DATA"
  echo "W1:     $W1  sha256=$SHA1"
  echo "W2:     $W2  sha256=$SHA2"
  echo "so:     ${SO:-none}"
  echo "phase5 ckpt: $P5_CKPT"
  echo "status: train=$STATUS_TRAIN  fusion=$STATUS_FUSION  parity=$STATUS_PARITY  selftrain=$STATUS_SELFTRAIN  submit=$STATUS_SUBMIT"
  echo
  echo "--- env_report.txt ---"
  cat "$OUT/env_report.txt" 2>/dev/null || true
  echo
  for f in phase5_smoke_report.json phase5_overfit_report.json phase5_run_report.json phase5_fusion_report.json phase5_parity_report.json phase5_selftrain_report.json phase5_selftrain_analog.json phase5_sub_report.json; do
    echo "--- $f ---"
    cat "$OUT/$f" 2>/dev/null || echo "(not produced)"
    echo
  done
  echo "--- tail of logs ---"
  echo "[smoke]";   tail -5 "$OUT/logs/phase5_smoke.log" 2>/dev/null || true
  echo "[overfit]"; tail -5 "$OUT/logs/phase5_overfit.log" 2>/dev/null || true
  echo "[train]";   tail -5 "$OUT/logs/phase5_train.log" 2>/dev/null || true
  echo "[fusion]";  tail -10 "$OUT/logs/phase5_fusion.log" 2>/dev/null || true
  echo "[parity]";  tail -5 "$OUT/logs/phase5_parity.log" 2>/dev/null || true
  echo "[selftrain]"; tail -10 "$OUT/logs/phase5_selftrain.log" 2>/dev/null || true
  echo "[submit]";  tail -10 "$OUT/logs/phase5_sub.log" 2>/dev/null || true
} > "$SUMMARY"

ANY_FAIL=0
for st in "$STATUS_TRAIN" "$STATUS_FUSION" "$STATUS_PARITY" "$STATUS_SELFTRAIN" "$STATUS_SUBMIT"; do
  case "$st" in
    failed*) ANY_FAIL=1 ;;
  esac
done

echo
if [ "$ANY_FAIL" -ne 0 ]; then
  echo "FAILED (train=$STATUS_TRAIN fusion=$STATUS_FUSION parity=$STATUS_PARITY selftrain=$STATUS_SELFTRAIN submit=$STATUS_SUBMIT). Summary:"
  echo "  $SUMMARY"
  exit 1
fi
echo "DONE. Send this file back:"
echo "  $SUMMARY"
