#!/usr/bin/env bash
# Submit a DeepMuonReco GPU training job to CERN HTCondor (A100 / H100 NVL / H200).
#
# Usage:
#   bash scripts/04_train/condor/submit.sh [OPTIONS] [-- HYDRA_OVERRIDES...]
#
# Options:
#   --dataset NAME       Dataset config under configs/datasets/ (default: phase2-mc)
#   --experiment NAME    Experiment preset under configs/experiments/ (default|sanity)
#   --data-dir PATH      Override directory containing train.h5 and val.h5
#   --output-dir PATH    Override EOS directory for saved runs
#   --flavour NAME       HTCondor JobFlavour (default from site/experiment config)
#   --memory SIZE        RequestMemory (default: 80GB)
#   --cpus N             RequestCpus (default: 8)
#   --disk SIZE          RequestDisk (default: 30GB)
#   --min-gpu-cc VER     Minimum GPU compute capability (default: 8.0 for A100/H100/H200)
#   --name LABEL         Log filename prefix (default: <dataset>_<experiment>)
#   --stage              Copy train.h5/val.h5 to worker scratch via xrdcp (default)
#   --no-stage           Read H5 directly from EOS instead of copying to scratch
#   --dry-run            Validate submit file via condor_submit -dry-run without submitting
set -euo pipefail

condor_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
studies=$(cd -- "$condor_dir/../../.." && pwd)
workspace=$(dirname -- "$studies")
code_dir="$workspace/DeepMuonReco"

dataset="phase2-mc"
experiment=""
data_dir_override=""
output_dir_override=""
flavour_override=""
memory_override=""
cpus_override=""
disk_override=""
min_gpu_cc_override=""
job_name=""
stage_data_override=""
dry_run="0"
extra_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) dataset="$2"; shift 2 ;;
    --experiment) experiment="$2"; shift 2 ;;
    --data-dir) data_dir_override=$(readlink -f "$2"); shift 2 ;;
    --output-dir) output_dir_override=$(readlink -f "$2"); shift 2 ;;
    --flavour) flavour_override="$2"; shift 2 ;;
    --memory) memory_override="$2"; shift 2 ;;
    --cpus) cpus_override="$2"; shift 2 ;;
    --disk) disk_override="$2"; shift 2 ;;
    --min-gpu-cc) min_gpu_cc_override="$2"; shift 2 ;;
    --name) job_name="$2"; shift 2 ;;
    --stage) stage_data_override="1"; shift ;;
    --no-stage) stage_data_override="0"; shift ;;
    --dry-run) dry_run="1"; shift ;;
    --) shift; extra_args+=("$@"); break ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) extra_args+=("$1"); shift ;;
  esac
done

# Load 3-layer config: site -> dataset -> optional experiment preset
# shellcheck source=../../../configs/load.sh
source "$studies/configs/load.sh" "$dataset" "$experiment"

data_dir="${data_dir_override:-$DMR_OUTPUT_ROOT/02_dataset/$DMR_DATASET_TAG}"
output_dir="${output_dir_override:-$DMR_OUTPUT_ROOT/04_model}"
env_bundle="${DMR_ENV_BUNDLE}"
# Keep HTCondor event logs on AFS (tiny text files) to avoid EOS FUSE flock issues.
log_dir="$studies/.condor_logs"

flavour="${flavour_override:-${DMR_CONDOR_FLAVOUR:-workday}}"
memory="${memory_override:-${DMR_CONDOR_MEMORY:-80GB}}"
cpus="${cpus_override:-${DMR_CONDOR_CPUS:-8}}"
disk="${disk_override:-${DMR_CONDOR_DISK:-300GB}}"
min_gpu_cc="${min_gpu_cc_override:-${DMR_CONDOR_MIN_GPU_CC:-8.0}}"
stage_data="${stage_data_override:-${DMR_CONDOR_STAGE_DATA:-1}}"
job_name="${job_name:-${DMR_DATASET_TAG}_${experiment:-train}}"

mkdir -p "$log_dir"

if ! klist -s 2>/dev/null; then
  echo "ERROR: No valid Kerberos ticket. Run 'kinit' first so worker nodes can access EOS." >&2
  exit 1
fi

if [[ ! -f "$env_bundle" ]]; then
  echo "ERROR: Environment bundle not found: $env_bundle" >&2
  echo "Run: bash $studies/scripts/setup_env.sh --rebuild" >&2
  exit 1
fi

if [[ "$dry_run" == "0" && ( ! -f "$data_dir/train.h5" || ! -f "$data_dir/val.h5" ) ]]; then
  echo "ERROR: train.h5 and/or val.h5 not found in $data_dir" >&2
  echo "Merge chunks first with: uv run python scripts/02_dataset/merge_h5.py --dir $data_dir" >&2
  exit 1
fi

preset_args="${DMR_HYDRA_ARGS:-}"
user_args="${extra_args[*]:-}"
args_str=$(echo "$preset_args $user_args" | xargs)
if [[ " $args_str " != *" exp="* ]]; then
  args_str=$(echo "exp=$DMR_DATASET_TAG $args_str" | xargs)
fi
if [[ -n "$experiment" && " $args_str " != *" run="* ]]; then
  args_str=$(echo "$args_str run=${experiment}_$(date +%y%m%d-%H%M%S)" | xargs)
fi

echo "Submitting HTCondor GPU job:"
echo "  config     = site=$DMR_SITE, dataset=$DMR_DATASET_NAME, experiment=${experiment:-<none>}"
echo "  code_dir   = $code_dir"
echo "  data_dir   = $data_dir (stage=$stage_data)"
echo "  output_dir = $output_dir"
echo "  env_bundle = $env_bundle"
echo "  resources  = 1 GPU (cc >= $min_gpu_cc), $cpus CPUs, $memory RAM, $disk disk, flavour=$flavour"
echo "  log_dir    = $log_dir"
echo "  extra_args = ${args_str:-<default no-hit config>}"

submit_cmd=(
  condor_submit
  "condor_dir=$condor_dir"
  "code_dir=$code_dir"
  "studies_dir=$studies"
  "data_dir=$data_dir"
  "output_dir=$output_dir"
  "env_bundle=$env_bundle"
  "log_dir=$log_dir"
  "flavour=$flavour"
  "memory=$memory"
  "cpus=$cpus"
  "disk=$disk"
  "min_gpu_cc=$min_gpu_cc"
  "job_name=$job_name"
  "stage_data=$stage_data"
  "extra_args=$args_str"
)

if [[ "$dry_run" == "1" ]]; then
  tmp_ad=$(mktemp)
  trap 'rm -f "$tmp_ad"' EXIT
  "${submit_cmd[@]}" -dry-run "$tmp_ad" "$condor_dir/job.sub"
  echo "=== Dry-run ClassAd (key attributes) ==="
  grep -E '^(Cmd|Args|RequestGpus|RequestCpus|RequestMemory|RequestDisk|JobFlavour|SendCredential|Requirements|GPUs)' "$tmp_ad" || true
else
  "${submit_cmd[@]}" "$condor_dir/job.sub"
fi
