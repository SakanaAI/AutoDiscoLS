#!/bin/bash
# The champion against the baselines on the test bundle. A timed phase, so `auto-disco-ls submit`
# requests the whole node (--exclusive --mem=0). Every timing cell runs in its own process with BLAS
# on one thread.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONUNBUFFERED=1
cd "$AUTODISCOLS_EXPERIMENT_DIR"
"$AUTODISCOLS_PYTHON" -m autodiscols report \
    --config "$AUTODISCOLS_CONFIG" --experiment-dir "$AUTODISCOLS_EXPERIMENT_DIR"
