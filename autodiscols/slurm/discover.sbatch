#!/bin/bash
# One evolution against the training bundle, then the champion harvest. Submitted by
# `auto-disco-ls submit`, which derives --cpus-per-task from the config and sets the AUTODISCOLS_*
# variables. BLAS runs single-threaded: parallelism comes from the evaluation processes.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONUNBUFFERED=1
cd "$AUTODISCOLS_EXPERIMENT_DIR"
"$AUTODISCOLS_PYTHON" -m autodiscols discover \
    --config "$AUTODISCOLS_CONFIG" --experiment-dir "$AUTODISCOLS_EXPERIMENT_DIR"
