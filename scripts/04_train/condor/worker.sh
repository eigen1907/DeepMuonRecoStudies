#!/usr/bin/env bash
set -euo pipefail

echo "=== HTCondor GPU training job ==="
echo "Host: $(hostname)"
echo "Date: $(date -Is)"
echo "Scratch: ${_CONDOR_SCRATCH_DIR:-$PWD}"
echo "Args: $*"

nvidia-smi || { echo "ERROR: nvidia-smi failed" >&2; exit 1; }
free -h || true
df -h "${_CONDOR_SCRATCH_DIR:-$PWD}" || true

: "${DMR_CODE_DIR:?DMR_CODE_DIR is required}"
: "${DMR_DATA_DIR:?DMR_DATA_DIR is required}"
: "${DMR_OUTPUT_DIR:?DMR_OUTPUT_DIR is required}"
: "${DMR_ENV_BUNDLE:?DMR_ENV_BUNDLE is required}"

SCRATCH="${_CONDOR_SCRATCH_DIR:-$(mktemp -d)}"
ENV_DIR="$SCRATCH/env"
LOCAL_LOG_DIR="$SCRATCH/model_out"
mkdir -p "$ENV_DIR" "$LOCAL_LOG_DIR"

if [[ ! -f "$DMR_DATA_DIR/train.h5" || ! -f "$DMR_DATA_DIR/val.h5" ]]; then
  echo "ERROR: train.h5 and/or val.h5 not found in $DMR_DATA_DIR" >&2
  ls -la "$DMR_DATA_DIR" >&2 || true
  exit 1
fi

echo "=== Unpacking Python environment from EOS ==="
zstd -dc "$DMR_ENV_BUNDLE" | tar -C "$ENV_DIR" -xf -
sed -i "s|^home = .*|home = $ENV_DIR/python/bin|" "$ENV_DIR/venv/pyvenv.cfg"
PYTHON="$ENV_DIR/venv/bin/python"

"$PYTHON" -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available'
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
print(f'PyTorch {torch.__version__} (CUDA {torch.version.cuda}) on {name} (cc {cap[0]}.{cap[1]}), bf16={torch.cuda.is_bf16_supported()}')
"

if [[ "${DMR_STAGE_DATA:-1}" == "1" ]]; then
  echo "=== Staging train.h5 and val.h5 to local scratch ==="
  LOCAL_DATA_DIR="$SCRATCH/data"
  mkdir -p "$LOCAL_DATA_DIR"
  cp -v "$DMR_DATA_DIR/train.h5" "$DMR_DATA_DIR/val.h5" "$LOCAL_DATA_DIR/"
  DATA_DIR="$LOCAL_DATA_DIR"
else
  DATA_DIR="$DMR_DATA_DIR"
fi

sync_results() {
  local rc=$?
  echo "=== Syncing outputs to EOS ($DMR_OUTPUT_DIR) [exit code=$rc] ==="
  mkdir -p "$DMR_OUTPUT_DIR"
  local synced=0
  for exp_dir in "$LOCAL_LOG_DIR"/*; do
    [[ -d "$exp_dir" ]] || continue
    local exp_name
    exp_name=$(basename "$exp_dir")
    [[ "$exp_name" == ".aim" ]] && continue
    for run_dir in "$exp_dir"/*; do
      [[ -d "$run_dir" ]] || continue
      local run_name dest
      run_name=$(basename "$run_dir")
      dest="$DMR_OUTPUT_DIR/$exp_name/$run_name"
      mkdir -p "$dest"
      cp -a "$run_dir/." "$dest/"
      if [[ -d "$LOCAL_LOG_DIR/.aim" ]]; then
        tar -C "$LOCAL_LOG_DIR" -cf - .aim | zstd -T0 -3 -f -o "$dest/aim_repo.tar.zst" || true
      fi
      echo "Synced run -> $dest"
      synced=1
    done
  done
  if [[ "$synced" == "0" ]]; then
    echo "WARNING: No run directory found under $LOCAL_LOG_DIR" >&2
  fi
  return "$rc"
}
trap sync_results EXIT

echo "=== Starting DeepMuonReco training ==="
cd "$DMR_CODE_DIR"
export PYTHONPATH="$DMR_CODE_DIR/src"
"$PYTHON" "$DMR_CODE_DIR/scripts/train.py" \
  "paths.data_dir=$DATA_DIR" \
  "paths.log_dir=$LOCAL_LOG_DIR" \
  "torch.num_threads=${OMP_NUM_THREADS:-8}" \
  "$@"
