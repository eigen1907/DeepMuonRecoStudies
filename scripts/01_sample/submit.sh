#!/usr/bin/env bash
# Stage 01: Unified Slurm sample-production dispatcher (KHU cluster).
#
# Usage:
#   bash scripts/01_sample/submit.sh phase2-mc {rereco INPUT_LIST | ntuple}
#   bash scripts/01_sample/submit.sh run3-mc   {gensim | minbias | premix | digiraw | reco | ntuple}
#   bash scripts/01_sample/submit.sh run3-data [--test] [INPUT_LIST]
set -euo pipefail

stage_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
studies=$(cd -- "$stage_dir/../.." && pwd)
dataset=${1:-}
[[ -n "$dataset" ]] || { sed -n '2,8p' "$0" >&2; exit 2; }
shift

# shellcheck source=../../configs/load.sh
source "$studies/configs/load.sh" "$dataset"
tag="$DMR_SAMPLE_TAG"

case "$dataset" in
  phase2-mc)
    case ${1:-} in
      rereco)
        [[ $# == 2 ]] || { echo "Usage: $0 phase2-mc rereco INPUT_LIST" >&2; exit 2; }
        exec bash "$stage_dir/slurm/phase2/submit_rereco.sh" "$2" "$tag"
        ;;
      ntuple)
        [[ $# == 1 ]] || { echo "Usage: $0 phase2-mc ntuple" >&2; exit 2; }
        exec bash "$stage_dir/slurm/phase2/submit_ntuple.sh" "$tag"
        ;;
      *) echo "Usage: $0 phase2-mc {rereco INPUT_LIST|ntuple}" >&2; exit 2 ;;
    esac
    ;;
  run3-mc)
    store="${DMR_CHUNK_ROOT:-$HOME/workspace/.store/deepmuonreco/chunk}"
    gensim="$store/$tag/gensim"
    minbias="$store/$tag/minbias"
    case ${1:-} in
      gensim)  exec bash "$stage_dir/slurm/run3/submit_gensim.sh" ;;
      minbias) exec bash "$stage_dir/slurm/run3/submit_gensim.sh" --minbias 2490 ;;
      premix)  exec bash "$stage_dir/slurm/run3/submit_processing.sh" premix "$tag" "$gensim" "$minbias" ;;
      digiraw) exec bash "$stage_dir/slurm/run3/submit_processing.sh" digiraw "$tag" "$gensim" ;;
      reco|ntuple) exec bash "$stage_dir/slurm/run3/submit_processing.sh" "$1" "$tag" ;;
      *) echo "Usage: $0 run3-mc {gensim|minbias|premix|digiraw|reco|ntuple}" >&2; exit 2 ;;
    esac
    ;;
  run3-data)
    exec bash "$stage_dir/slurm/run3/submit_data_ntuple.sh" "$@"
    ;;
  *)
    echo "Unknown dataset: $dataset (expected: phase2-mc | run3-mc | run3-data)" >&2
    exit 2
    ;;
esac
