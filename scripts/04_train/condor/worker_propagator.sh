#!/usr/bin/env bash
set -euo pipefail

echo "=== HTCondor Propagator+Matcher GPU Job ==="
echo "Host: $(hostname) | Date: $(date -Is)"
echo "Args: $*"
nvidia-smi || { echo "ERROR: nvidia-smi failed" >&2; exit 1; }
df -h "${_CONDOR_SCRATCH_DIR:-$PWD}" || true

RUN_NAME="$1"
shift

: "${DMR_STUDIES_DIR:?DMR_STUDIES_DIR required}"
: "${DMR_CODE_DIR:?DMR_CODE_DIR required}"
: "${DMR_DATA_DIR:?DMR_DATA_DIR required}"
: "${DMR_EOS_OUT_ROOT:?DMR_EOS_OUT_ROOT required}"
: "${DMR_ENV_BUNDLE:?DMR_ENV_BUNDLE required}"
DATASET_TAG="${DMR_DATASET_TAG:-phase2-mc}"
SWEEP_GROUP="${DMR_SWEEP_GROUP:-$DATASET_TAG}"

SCRATCH="${_CONDOR_SCRATCH_DIR:-$(mktemp -d)}"
ENV_DIR="$SCRATCH/env"
DATA_DIR="$SCRATCH/data"
LOCAL_OUT="$SCRATCH/out"
CACHE_DIR="$SCRATCH/cache"
mkdir -p "$ENV_DIR" "$DATA_DIR" "$LOCAL_OUT/04_model" "$LOCAL_OUT/05_predict" "$LOCAL_OUT/06_eval_model" "$LOCAL_OUT/06_eval_prop_model" "$LOCAL_OUT/07_onnx" "$CACHE_DIR"

eos_stage() {
  local src="$1" dst="$2" url="" t0 t1 dt sz
  t0=$(date +%s)
  if [[ "$src" =~ ^/eos/(home-|user/)([a-z0-9])/(.+)$ ]]; then
    url="root://eoshome-${BASH_REMATCH[2]}.cern.ch//eos/user/${BASH_REMATCH[2]}/${BASH_REMATCH[3]}"
  fi
  if [[ -n "$url" ]] && command -v xrdcp >/dev/null 2>&1; then
    if xrdcp -f -s "$url" "$dst"; then
      t1=$(date +%s); dt=$(( t1 > t0 ? t1 - t0 : 1 )); sz=$(stat -c %s "$dst")
      echo "Staged $(basename "$dst") ($((sz / 1000000)) MB) in ${dt}s ($((sz / 1000000 / dt)) MB/s)"
      return 0
    fi
  fi
  cp -v "$src" "$dst"
}

echo "=== Unpacking Python env bundle ==="
eos_stage "$DMR_ENV_BUNDLE" "$SCRATCH/env_bundle.tar.zst"
zstd -dc "$SCRATCH/env_bundle.tar.zst" | tar -C "$ENV_DIR" -xf -
rm -f "$SCRATCH/env_bundle.tar.zst"
sed -i "s|^home = .*|home = $ENV_DIR/python/bin|" "$ENV_DIR/venv/pyvenv.cfg"
PYTHON="$ENV_DIR/venv/bin/python"

echo "=== Staging Flat CSR HDF5 splits (train/val/test) ==="
for sp in train val test; do
  eos_stage "$DMR_DATA_DIR/${sp}.h5" "$DATA_DIR/${sp}.h5"
done

cleanup_and_sync() {
  local rc=$?
  echo "=== Syncing Stage 04/05/06/07 outputs to EOS [rc=$rc] ==="
  for stage in 04_model 05_predict 06_eval_model 06_eval_prop_model 07_onnx; do
    if [[ -d "$LOCAL_OUT/$stage" ]] && [[ -n "$(ls -A "$LOCAL_OUT/$stage" 2>/dev/null || true)" ]]; then
      local dst="$DMR_EOS_OUT_ROOT/$stage/$SWEEP_GROUP"
      mkdir -p "$dst"
      cp -a "$LOCAL_OUT/$stage/." "$dst/"
      echo "Synced $stage -> $dst"
    fi
  done
  rm -rf "$DATA_DIR" "$CACHE_DIR" "$ENV_DIR" "$LOCAL_OUT"
  return "$rc"
}
trap cleanup_and_sync EXIT

export PYTHONPATH="$DMR_CODE_DIR/src:$DMR_STUDIES_DIR/src"
export HDF5_USE_FILE_LOCKING=FALSE

echo "=== Running Stage 04 + 05 + 07: $RUN_NAME ==="
"$PYTHON" -m studies.propagator.pipeline \
  --run-name "$RUN_NAME" \
  --data-dir "$DATA_DIR" \
  --out-model-dir "$LOCAL_OUT/04_model/$RUN_NAME" \
  --out-pred-dir "$LOCAL_OUT/05_predict" \
  --out-onnx-dir "$LOCAL_OUT/07_onnx" \
  --eval-tag "$DATASET_TAG" \
  --scratch-dir "$CACHE_DIR" \
  "$@"

echo "=== Running Stage 06 official CMS plots for all exported variants ==="
found_preds=0
for pred_run_dir in "$LOCAL_OUT/05_predict"/*; do
  [[ -f "$pred_run_dir/test.h5" ]] || continue
  found_preds=1
  tag=$(basename "$pred_run_dir")
  "$PYTHON" "$DMR_STUDIES_DIR/scripts/06_eval_model/plot.py" \
    --pred-dir "$pred_run_dir" \
    --run-tag "$SWEEP_GROUP/$tag" \
    --dataset "$DATASET_TAG" \
    --h5 "$DATA_DIR/test.h5" \
    --output "$LOCAL_OUT/06_eval_model/$tag"
done

if [[ "$found_preds" -eq 0 && -f "$LOCAL_OUT/04_model/$RUN_NAME/propagator.pt" ]]; then
  echo "=== Running Stage 06 standalone Propagator physics plots ==="
  "$PYTHON" "$DMR_STUDIES_DIR/scripts/06_eval_prop_model/plot.py" \
    --dataset "$DATASET_TAG" \
    --prop-ckpt "$LOCAL_OUT/04_model/$RUN_NAME/propagator.pt" \
    --run-name "$RUN_NAME" \
    --h5 "$DATA_DIR/test.h5" \
    --max-events 5000 \
    --output "$LOCAL_OUT/06_eval_prop_model/$RUN_NAME"
fi

echo "=== DONE $RUN_NAME ==="
