#!/usr/bin/env bash
# Stage 07: Export a trained run to ONNX and verify numerical parity against PyTorch.
#
# Usage:
#   bash scripts/07_export_onnx/run.sh --model output/04_model/<exp>/<run> [--h5 ...]
#   bash scripts/07_export_onnx/run.sh --only-export --model ... [--output ...]
#   bash scripts/07_export_onnx/run.sh --only-validate --model ... [--onnx ...] [--h5 ...]
set -euo pipefail

stage_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
studies=$(cd -- "$stage_dir/../.." && pwd)
model_repo="$(dirname -- "$studies")/DeepMuonReco"
py="$model_repo/.venv/bin/python"
[[ -x "$py" ]] || { echo "ERROR: $py missing. Run: bash scripts/setup_env.sh" >&2; exit 1; }

do_export=1
do_validate=1
model=""
output=""
onnx=""
h5=""
events=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only-export) do_validate=0; shift ;;
    --only-validate) do_export=0; shift ;;
    --model) model="$2"; shift 2 ;;
    --output) output="$2"; shift 2 ;;
    --onnx) onnx="$2"; shift 2 ;;
    --h5) h5="$2"; shift 2 ;;
    --events) events="$2"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

export_args=()
val_args=()
[[ -n "$model" ]] && export_args+=(--model "$model") && val_args+=(--model "$model")
[[ -n "$output" ]] && export_args+=(--output "$output")
[[ -n "$onnx" ]] && val_args+=(--onnx "$onnx")
[[ -n "$h5" ]] && val_args+=(--h5 "$h5")
[[ -n "$events" ]] && val_args+=(--events "$events")

if (( do_export )); then
  PYTHONPATH="$model_repo/src:$studies/src:$stage_dir" "$py" "$stage_dir/export.py" "${export_args[@]}"
fi
if (( do_validate )); then
  PYTHONPATH="$model_repo/src:$studies/src:$stage_dir" "$py" "$stage_dir/validate.py" "${val_args[@]}"
fi
