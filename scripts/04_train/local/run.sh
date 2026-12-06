#!/usr/bin/env bash
# Stage 04 (local multi-GPU): Launch DeepMuonReco training in zellij using YAML presets.
#
# Usage:
#   bash scripts/04_train/local/run.sh [--dataset phase2-mc] [--experiment default|sanity] [--gpus "0 1 2 3"] [-- HYDRA_ARGS...]
set -euo pipefail

studies=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
dataset="phase2-mc"
experiment="default"
gpus_override=""
extra_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) dataset="$2"; shift 2 ;;
    --experiment) experiment="$2"; shift 2 ;;
    --gpus) gpus_override="$2"; shift 2 ;;
    --) shift; extra_args+=("$@"); break ;;
    -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
    *) extra_args+=("$1"); shift ;;
  esac
done

# shellcheck source=../../../configs/load.sh
source "$studies/configs/load.sh" "$dataset" "$experiment"

if [[ -n "$gpus_override" ]]; then
  gpus="$gpus_override"
elif [[ "$experiment" == "sanity" ]]; then
  gpus="0"
else
  gpus="${DMR_LOCAL_GPUS:-0}"
fi

data_dir="$studies/output/02_dataset/$DMR_DATASET_TAG"
log_dir="$studies/output/04_model"
read -r -a preset_arr <<< "${DMR_HYDRA_ARGS:-}"
if [[ " ${preset_arr[*]:-} ${extra_args[*]:-} " != *" exp="* ]]; then
  preset_arr=("exp=$DMR_DATASET_TAG" "${preset_arr[@]}")
fi

cd "$studies/../DeepMuonReco"
session="${experiment}-$(date +%y%m%d-%H%M%S)-$$"
zellij attach -b "$session"
for gpu in $gpus; do
  zellij --session "$session" action new-tab --cwd "$PWD" --name "gpu$gpu" -- \
    env CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$PWD/src:$studies/src" uv run python scripts/train.py \
    --config-dir "$studies/configs/hydra" \
    "paths.data_dir=$data_dir" \
    "paths.log_dir=$log_dir" \
    "${preset_arr[@]}" \
    "${extra_args[@]}"
done
printf 'zellij attach %s\n' "$session"
