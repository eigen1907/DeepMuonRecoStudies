#!/usr/bin/env bash
# Stage 01: Create and build a CMSSW area with DeepMuonRecoNtuplizer linked under src/.
# Supports both CVMFS sites (lxplus/uos) and local Apptainer runtime (khu/lugia),
# and both Phase-2 (CMSSW_14_0_9) and Run-3 (CMSSW_14_0_21_patch1).
#
# Usage:
#   bash scripts/01_sample/setup_cmssw.sh [phase2-mc|run3-mc|run3-data]
#   DMR_SITE=khu bash scripts/01_sample/setup_cmssw.sh run3-mc
set -euo pipefail

stage_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
studies=$(cd -- "$stage_dir/../.." && pwd)
dataset="${1:-phase2-mc}"

# shellcheck source=../../configs/load.sh
source "$studies/configs/load.sh" "$dataset"

sample_repo="$DMR_WORKSPACE_DIR/DeepMuonRecoNtuplizer"
[[ -d "$sample_repo/Analyzer" ]] || { echo "ERROR: Missing pure CMSSW repo: $sample_repo" >&2; exit 1; }

base="$DMR_CMSSW_WORK_DIR/$DMR_CMSSW_VERSION"
echo "Setting up $DMR_CMSSW_VERSION for dataset=$DMR_DATASET_NAME (site=$DMR_SITE, runtime=$DMR_CMSSW_RUNTIME, arch=$DMR_SCRAM_ARCH)"
echo "  CMSSW base : $base"
echo "  Package    : $sample_repo"

mkdir -p "$(dirname "$base")"

build_cmd='
set -euo pipefail
export SCRAM_ARCH="$1"
cmsset="$2"
version="$3"
base="$4"
repo="$5"

set +u
source "$cmsset"
set -u

mkdir -p "$(dirname "$base")"
if [[ ! -d "$base/src" ]]; then
  cd "$(dirname "$base")"
  scram project CMSSW "$version"
fi

cd "$base/src"
if [[ ! -e DeepMuonRecoNtuplizer && ! -L DeepMuonRecoNtuplizer ]]; then
  ln -s "$repo" DeepMuonRecoNtuplizer
elif [[ $(readlink -f DeepMuonRecoNtuplizer) != $(readlink -f "$repo") ]]; then
  echo "ERROR: $base/src/DeepMuonRecoNtuplizer points to a different repository" >&2
  exit 1
fi

status="$base/.deepmuonreco-build-status"
printf "building\n" > "$status"
set +u
eval "$(scram runtime -sh)"
set -u
scram b -j 4
printf "ready\n" > "$status"
'

if [[ "$DMR_CMSSW_RUNTIME" == "apptainer" ]]; then
  command -v apptainer >/dev/null || { echo "ERROR: Apptainer is required on site=$DMR_SITE" >&2; exit 1; }
  bash "$stage_dir/slurm/setup_khu_runtime.sh"
  apptainer exec --cleanenv --bind "$HOME:$HOME" "$DMR_APPTAINER_IMAGE" \
    bash -c "$build_cmd" _ "$DMR_SCRAM_ARCH" "$DMR_CMSSET_SCRIPT" "$DMR_CMSSW_VERSION" "$base" "$sample_repo"
else
  bash -c "$build_cmd" _ "$DMR_SCRAM_ARCH" "$DMR_CMSSET_SCRIPT" "$DMR_CMSSW_VERSION" "$base" "$sample_repo"
fi

echo "DONE: $base"
