#!/usr/bin/env bash
#SBATCH --mem=8G
#SBATCH --time=24:00:00

set -euo pipefail
stage=${1:?processing stage required}
events=${2:?event count required}
output=${3:?output directory required}
index=$(( ${4:?array offset required} + ${SLURM_ARRAY_TASK_ID:?submit as an array} ))
input_dir=${5:?input directory required}
secondary_dir=${6:-}
ratio=${7:-0}
repo=${8:?repository path required}

case $stage in
  premix) cfg=run_mc_premix_cfg.py ;;
  digiraw) cfg=run_mc_digiraw_premix_cfg.py ;;
  reco) cfg=run_mc_reco_cfg.py ;;
  ntuple) cfg=run_ntuple_cfg.py ;;
  *) echo "Unknown processing stage: $stage" >&2; exit 2 ;;
esac
input="$input_dir/output_$index.root"
final="$output/output_$index.root"
work="$output/.partial/${stage}_${index}_${SLURM_JOB_ID}"
partial="$work/output_$index.root"
[[ -s $input ]] || { echo "Missing or empty input: $input" >&2; exit 1; }
if [[ -s $final ]]; then
  echo "Already exists: $final"
  exit 0
fi
[[ ! -e $final ]] || { echo "Empty output exists: $final" >&2; exit 1; }
mkdir -p "$work"
secondary=
trap 'rm -rf -- "$work"' EXIT

if [[ $stage == premix ]]; then
  [[ $ratio =~ ^[1-9][0-9]*$ ]] || { echo "Invalid MinBias ratio: $ratio" >&2; exit 2; }
  secondary="$work/minbias.txt"
  for ((j=0; j<ratio; j++)); do
    mb_index=$(( index * ratio + j ))
    mb_file="$secondary_dir/output_$mb_index.root"
    [[ -s $mb_file ]] || { echo "Missing or empty MinBias input: $mb_file" >&2; exit 1; }
    printf 'file:%s\n' "$mb_file"
  done > "$secondary"
elif [[ $stage == digiraw ]]; then
  secondary="$secondary_dir/output_$index.root"
  [[ -s $secondary ]] || { echo "Missing or empty premix input: $secondary" >&2; exit 1; }
fi

if [[ $stage == ntuple ]]; then
  cmssw_base="$HOME/workspace/deepmuonreco/CMSSW/CMSSW_14_0_21_patch1"
  status="$cmssw_base/.deepmuonreco-build-status"
  build_status=
  if [[ -f $status ]]; then read -r build_status < "$status"; fi
  [[ $build_status == ready ]] || {
    echo "Run 3 CMSSW plugin is not built. Run bash scripts/01_sample/setup_cmssw.sh run3-mc once." >&2
    exit 1
  }
else
  cmssw_base="$HOME/workspace/deepmuonreco/CMSSW/runtime/el8_amd64_gcc12/cms/cmssw-patch/CMSSW_14_0_21_patch1"
fi

echo "[$(date -Is)] START stage=$stage index=$index events=$events input=$input node=$(hostname)"
apptainer exec --cleanenv \
  --bind "$HOME:$HOME" \
  "$HOME/workspace/.store/deepmuonreco/containers/cmssw-el8.sif" \
  bash -s -- "$repo" "$cfg" "$stage" "$events" "$index" "$input" "$partial" "$secondary" "$cmssw_base" <<'IN_CONTAINER'
set -euo pipefail
repo=$1
cfg=$2
stage=$3
events=$4
index=$5
input=$6
partial=$7
secondary=$8
cmssw_base=$9
export SCRAM_ARCH=el8_amd64_gcc12
set +u
source "$HOME/workspace/deepmuonreco/CMSSW/runtime/cmsset_default.sh"
set -u
cd "$cmssw_base/src"
runtime=$(scram runtime -sh)
eval "$runtime"
command -v cmsRun >/dev/null
cd "$(dirname "$partial")"
case $stage in
  premix)
    cmsRun "$repo/Run3/test/$cfg" minbiasList="$secondary" \
      maxEvents="$events" jobIndex="$index" outputFile="$partial"
    ;;
  digiraw)
    cmsRun "$repo/Run3/test/$cfg" inputFiles="file:$input" \
      premixFile="file:$secondary" maxEvents="$events" \
      jobIndex="$index" outputFile="$partial"
    ;;
  reco)
    cmsRun "$repo/Run3/test/$cfg" inputFiles="file:$input" \
      maxEvents="$events" outputFile="$partial"
    ;;
  ntuple)
    cmsRun "$repo/Run3/test/$cfg" inputFiles="file:$input" \
      maxEvents="$events" isMC=true isPremix=true outputFile="$partial"
    ;;
esac
IN_CONTAINER

test -s "$partial"
if [[ -e $final ]]; then
  echo "Output appeared while running: $final" >&2
  exit 1
fi
mv "$partial" "$final"
echo "[$(date -Is)] DONE $final"
