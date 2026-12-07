#!/usr/bin/env bash
# Set up (or rebuild) the relocatable DeepMuonReco PyTorch environment and EOS output link.
#
# Usage:
#   bash scripts/setup_env.sh            # Unpack EOS PyTorch bundle to /tmp & link output/ -> EOS
#   bash scripts/setup_env.sh --rebuild  # Rebuild bundle from DeepMuonReco/uv.lock & save to EOS
set -euo pipefail

studies=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
workspace=$(dirname -- "$studies")
code_dir="$workspace/DeepMuonReco"

# Load site + default dataset config
# shellcheck source=../configs/load.sh
source "$studies/configs/load.sh" phase2-mc

eos_base="${DMR_EOS_BASE:-/eos/user/${USER:0:1}/${USER}/deepmuonreco}"
output_root="${DMR_OUTPUT_ROOT:-$eos_base/output}"
bundle="${DMR_ENV_BUNDLE:-$eos_base/env/deepmuonreco-env.tar.zst}"
stage="/tmp/${USER}/deepmuonreco-env"

# Ensure unified EOS output root and stage subdirectories exist
mkdir -p "$output_root"/{01_sample,02_dataset,03_eval_dataset,04_model,05_predict,06_eval_model,06_eval_prop_model,07_onnx,08_eval_cmssw}

if [[ -L "$studies/output" || ! -e "$studies/output" ]]; then
  ln -sfn "$output_root" "$studies/output"
  echo "Linked $studies/output -> $output_root"
fi

if [[ "${1:-}" == "--rebuild" ]]; then
  export UV_CACHE_DIR="/tmp/${USER}/uv-cache"
  export UV_LINK_MODE=copy
  mkdir -p "$UV_CACHE_DIR" "$eos_base/env"

  rm -rf "$stage"
  mkdir -p "$stage/python_install"
  UV_PYTHON_INSTALL_DIR="$stage/python_install" uv python install 3.12
  py_dir=$(find "$stage/python_install" -maxdepth 1 -mindepth 1 -type d -name 'cpython-3.12.*' | head -n 1)
  [[ -n "$py_dir" ]] || { echo "ERROR: Failed to locate installed CPython 3.12" >&2; exit 1; }
  mv "$py_dir" "$stage/python"
  rm -rf "$stage/python_install"

  uv venv --relocatable --python "$stage/python/bin/python3.12" "$stage/venv"
  (cd "$code_dir" && UV_PROJECT_ENVIRONMENT="$stage/venv" uv sync --frozen --no-install-project --no-dev)

  ln -sfn ../../python/bin/python3.12 "$stage/venv/bin/python"
  ln -sfn python "$stage/venv/bin/python3"
  ln -sfn python "$stage/venv/bin/python3.12"

  tar -C "$stage" -cf - python venv | zstd -T0 -3 -f -o "${bundle}.tmp"
  mv -f "${bundle}.tmp" "$bundle"
  echo "Saved bundle: $bundle ($(du -h "$bundle" | cut -f1))"
else
  if [[ ! -f "$bundle" ]]; then
    echo "ERROR: Bundle not found: $bundle (run with --rebuild first)" >&2
    exit 1
  fi
  rm -rf "$stage"
  mkdir -p "$stage"
  zstd -dc "$bundle" | tar -C "$stage" -xf -
  sed -i "s|^home = .*|home = $stage/python/bin|" "$stage/venv/pyvenv.cfg"
fi

ln -sfn "$stage/venv" "$code_dir/.venv"
echo "Linked $code_dir/.venv -> $stage/venv"
"$code_dir/.venv/bin/python" -c "import torch, onnx, onnxruntime; print('Ready: torch', torch.__version__, 'ort', onnxruntime.__version__)"
