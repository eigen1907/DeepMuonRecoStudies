#!/usr/bin/env bash
# Stage 03: Plot dataset distributions for any configured dataset.
# Usage: bash scripts/03_eval_dataset/run.sh [phase2-mc|run3-mc|run3-data] [EXTRA_ARGS...]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

if [[ $# -gt 0 && "$1" != -* ]]; then
  dataset="$1"
  shift
  exec uv run python scripts/03_eval_dataset/plot.py \
    --dataset "$dataset" \
    --local-cache "/tmp/${USER}/h5_cache" "$@"
else
  exec uv run python scripts/03_eval_dataset/plot.py \
    --local-cache "/tmp/${USER}/h5_cache" "$@"
fi
