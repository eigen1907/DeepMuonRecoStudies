#!/usr/bin/env bash
# Stage 05: Generate chunked val/test prediction scores using DeepMuonReco/.venv.
#
# Usage:
#   bash scripts/05_predict/run.sh --model output/04_model/<exp>/<run> \
#     [--dataset phase2-mc|run3-mc|run3-data] [--data-dir PATH] [--split both|val|test] [HYDRA_ARGS...]
set -euo pipefail

studies=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
model_repo="$(dirname -- "$studies")/DeepMuonReco"

model=""
dataset=""
data_dir_override=""
split_mode="both"
extra_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) model="$2"; shift 2 ;;
    --dataset) dataset="$2"; shift 2 ;;
    --data-dir) data_dir_override="$2"; shift 2 ;;
    --split) split_mode="$2"; shift 2 ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) extra_args+=("$1"); shift ;;
  esac
done

[[ -n "$model" ]] || { echo "ERROR: --model is required (e.g. output/04_model/phase2-mc/<run>)" >&2; exit 2; }
[[ -x "$model_repo/.venv/bin/python" ]] || {
  echo "ERROR: $model_repo/.venv missing. Run: bash scripts/setup_env.sh" >&2; exit 1;
}

model_abs=$(readlink -f "$model")
if [[ -f "$model_abs" ]]; then
  ckpt="$model_abs"
  run_root=$(dirname "$(dirname "$ckpt")")
else
  run_root="$model_abs"
  ckpt="$run_root/checkpoints/best.pt"
fi

exp_name=$(basename "$(dirname "$run_root")")
run_name=$(basename "$run_root")
if [[ -z "$dataset" ]]; then
  if [[ -f "$studies/configs/datasets/$exp_name.yaml" ]]; then
    dataset="$exp_name"
  else
    dataset="phase2-mc"
  fi
fi

# shellcheck source=../../configs/load.sh
source "$studies/configs/load.sh" "$dataset"
data_dir="${data_dir_override:-$studies/output/02_dataset/$DMR_DATASET_TAG}"

data_abs=$(readlink -f "$data_dir")
eval_tag=$(basename "$data_abs")
if [[ "$eval_tag" == "$exp_name" ]]; then
  pred_dir="$studies/output/05_predict/$exp_name/$run_name"
else
  pred_dir="$studies/output/05_predict/$exp_name/$run_name/on_$eval_tag"
fi

case "$split_mode" in
  both) splits=(val test) ;;
  val|test) splits=("$split_mode") ;;
  *) echo "ERROR: --split must be val, test, or both" >&2; exit 2 ;;
esac

cd "$model_repo"
for split in "${splits[@]}"; do
  echo "=== Predicting split=$split -> $pred_dir/$split.h5 ==="
  PYTHONPATH="src:$studies/src" "$model_repo/.venv/bin/python" "$studies/scripts/05_predict/predict.py" \
    -c "$ckpt" -s "$split" \
    "paths.${split}_file=$data_abs/${split}.h5" \
    "paths.prediction_dir=$pred_dir" \
    "torch.precision=float32" \
    "${extra_args[@]}"
done
