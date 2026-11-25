#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
RUSTC="${RUSTC:-$(command -v rustc || echo "$HOME/.cargo/bin/rustc")}"

if [ ! -x "$RUSTC" ]; then
    echo "WARN: rustc not found; src/curve_pq.py will use pure-Python fallback."
    exit 0
fi

if [ "$(uname -s)" = "Darwin" ]; then
    OUT="src/libmetric_native.dylib"
else
    OUT="src/libmetric_native.so"
fi

echo "Compiling src/metric_native.rs -> $OUT ..."
"$RUSTC" --crate-type cdylib -C opt-level=3 src/metric_native.rs -o "$OUT"
echo "PASS: Built $OUT"
