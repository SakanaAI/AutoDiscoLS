#!/bin/bash
# Build the study's bundles, then check them. Submitted by `auto-disco-ls submit --prep`, which sets
# the resources, the logs and the AUTODISCOLS_* variables. `plan` exits nonzero if a bundle is missing
# or the training and test bundles overlap, which cancels the rest of the chain.
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$AUTODISCOLS_EXPERIMENT_DIR"
PYTHON="$AUTODISCOLS_PYTHON" bash "$AUTODISCOLS_PREP"
"$AUTODISCOLS_PYTHON" -m autodiscols plan \
    --config "$AUTODISCOLS_CONFIG" --experiment-dir "$AUTODISCOLS_EXPERIMENT_DIR"
