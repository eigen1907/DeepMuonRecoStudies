#!/usr/bin/env bash
# Stage 06: Evaluate a trained model on test.h5 (auto-runs stage 05 predict if missing).
# Usage: bash scripts/06_eval_model/run.sh --model output/04_model/<exp>/<run> [--dataset phase2-mc] [...]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

uv run python scripts/06_eval_model/plot.py \
  --local-cache "/tmp/${USER}/h5_cache" "$@"
