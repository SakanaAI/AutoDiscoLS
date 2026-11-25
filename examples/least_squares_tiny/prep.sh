#!/bin/bash
# Build the example's training and test bundles (4000x500, seconds). Their seed ranges must not overlap;
# `auto-disco-ls plan` checks. EPS must match `evaluation.eps` in the config. Existing bundles are kept,
# so delete benchmarks/ after changing anything here.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
M="${M:-4000}"; N="${N:-500}"; COND="${COND:-1e6}"; RESID="${RESID:-1e-3}"; EPS="${EPS:-1e-3}"

build () {  # split count seed
  [ -f "$HERE/benchmarks/tiny_$1/meta.npz" ] && { echo "  [skip] tiny_$1"; return; }
  "$PYTHON" -m autodiscols.benchmark --out "$HERE/benchmarks/tiny_$1" --m "$M" --n "$N" \
    --ensembles smooth_decay --num-matrices "$2" --cond "$COND" --resid "$RESID" --eps "$EPS" --seed "$3"
}

build train 3 20260101
build test    2 20260301
