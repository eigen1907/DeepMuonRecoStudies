#!/usr/bin/env bash
set -euo pipefail

# Stage 08 HTCondor CMSSW benchmark worker: runs one mode
# (baseline | cpu_nonfilter | cpu_filter | gpu_nonfilter | gpu_filter)
# on Phase-2 RAW events and copies FastTimerService outputs back to EOS.

RUN_KEY="$1"      # e.g. phase2-mc/prop-resmlp-160x3__mlp-128x4
MODE="$2"         # baseline | cpu_nonfilter | cpu_filter | gpu_nonfilter | gpu_filter
EVENTS="${3:-100}"
THRESHOLD="${4:-auto}"
EVAL_TAG="${5:-phase2-mc}"
SKIP_EVENTS="${6:-0}"
CHUNK_TAG="${7:-}"
[[ "$CHUNK_TAG" != "all" ]] || CHUNK_TAG=""

: "${DMR_WORKSPACE_DIR:?DMR_WORKSPACE_DIR required}"
: "${DMR_STUDIES_DIR:?DMR_STUDIES_DIR required}"
: "${DMR_OUTPUT_ROOT:?DMR_OUTPUT_ROOT required}"

RAW_INPUT="${DMR_BENCH_INPUT:-${DMR_PHASE2_RAW_DEFAULT:?DMR_BENCH_INPUT required}}"
CMSSW_VER="${DMR_CMSSW_VERSION:-CMSSW_14_0_9}"
STREAM_INPUT="${DMR_STREAM_INPUT:-0}"
MODEL_PATH="$DMR_OUTPUT_ROOT/07_onnx/$RUN_KEY/model.onnx"

echo "=== Condor Stage 08 CMSSW Benchmark ==="
echo "Host: $(hostname) | Date: $(date -Is)"
echo "RUN_KEY=$RUN_KEY MODE=$MODE EVENTS=$EVENTS SKIP=$SKIP_EVENTS CHUNK=${CHUNK_TAG:-all} THRESHOLD=$THRESHOLD STREAM=$STREAM_INPUT"
[[ "$MODE" != gpu_* ]] || nvidia-smi || { echo "ERROR: GPU requested but nvidia-smi failed" >&2; exit 1; }

if [[ "$THRESHOLD" == "auto" ]]; then
  if [[ "$MODE" == "baseline" ]]; then
    THRESHOLD="0.5"
  else
    THRESHOLD=$(PYTHONPATH="$DMR_STUDIES_DIR/src" python3 - "$DMR_OUTPUT_ROOT" "$RUN_KEY" "$EVAL_TAG" <<'PY'
import json, sys
from pathlib import Path
out_root, run_key, eval_tag = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
candidates = [
    out_root / "07_onnx" / run_key / "working_points.json",
    out_root / "06_eval_model" / run_key / "metrics.json",
    out_root / "06_eval_model" / run_key / f"on_{eval_tag}" / "metrics.json",
    out_root / "07_onnx" / run_key / "onnx_meta.json",
]
for p in candidates:
    if not p.is_file():
        continue
    d = json.loads(p.read_text())
    wps = d.get("working_points")
    if isinstance(wps, list):
        by_tpr = {round(float(w["tpr_requested"]), 6): float(w["threshold"]) for w in wps}
        if 0.999 in by_tpr:
            print(f"{by_tpr[0.999]:.8f}")
            sys.exit(0)
sys.exit(f"Could not auto-resolve 99.9% threshold from {candidates}")
PY
)
  fi
fi

SCRATCH="${_CONDOR_SCRATCH_DIR:-$(mktemp -d)}"
LOCAL_RUN="$SCRATCH/run_$MODE"
mkdir -p "$LOCAL_RUN"

LOCAL_RAW="$SCRATCH/input_raw.root"
trap 'rm -rf "$LOCAL_RAW" "$LOCAL_RUN" "$SCRATCH/model.onnx"' EXIT
if [[ "$STREAM_INPUT" == "1" ]]; then
  if [[ -n "$CHUNK_TAG" ]]; then
    sleep $((RANDOM % 20))
  fi
  if [[ "$RAW_INPUT" =~ ^/eos/(home-|user/)([a-z0-9])/(.+)$ ]]; then
    CMS_INPUT="root://eoshome-${BASH_REMATCH[2]}.cern.ch//eos/user/${BASH_REMATCH[2]}/${BASH_REMATCH[3]}"
  else
    CMS_INPUT="file:$RAW_INPUT"
  fi
else
  if [[ "$RAW_INPUT" =~ ^/eos/(home-|user/)([a-z0-9])/(.+)$ ]]; then
    xrdcp -f -s "root://eoshome-${BASH_REMATCH[2]}.cern.ch//eos/user/${BASH_REMATCH[2]}/${BASH_REMATCH[3]}" "$LOCAL_RAW" \
      || cp "$RAW_INPUT" "$LOCAL_RAW"
  else
    cp "$RAW_INPUT" "$LOCAL_RAW"
  fi
  CMS_INPUT="file:$LOCAL_RAW"
fi

AREA=onnx
BACKEND=cpu
[[ "$MODE" != gpu_* ]] || BACKEND=cuda
if [[ "$MODE" == "baseline" ]]; then
  AREA=base
  BACKEND=none
fi

USE_OUTER_STATE="${DMR_USE_OUTER_STATE:-}"
if [[ -z "$USE_OUTER_STATE" ]]; then
  USE_OUTER_STATE=$(python3 - "$MODEL_PATH" "$RUN_KEY" <<'PY'
import json, sys
from pathlib import Path
mpath, rk = Path(sys.argv[1]), sys.argv[2]
meta_p = mpath.with_name("onnx_meta.json")
if meta_p.is_file():
    d = json.loads(meta_p.read_text())
    ts = str(d.get("track_state", "")).lower()
    if ts in ("outer", "inner"):
        print(1 if ts == "outer" else 0)
        sys.exit(0)
    if d.get("arch") or d.get("matcher") == "deepsets_station":
        print(1)
        sys.exit(0)
print(1 if ("/prop-" in f"/{rk}" or "-prop-" in rk) else 0)
PY
  )
fi

printf '%s\n' "mode=$MODE" "input=file:$RAW_INPUT" "maxEvents=$EVENTS" \
  "threshold=$THRESHOLD" "backend=$BACKEND" > "$LOCAL_RUN/settings.txt"
if [[ "$SKIP_EVENTS" != "0" || -n "$CHUNK_TAG" ]]; then
  printf 'skipEvents=%s\nchunk=%s\nhost=%s\n' "$SKIP_EVENTS" "${CHUNK_TAG:-all}" "$(hostname)" >> "$LOCAL_RUN/settings.txt"
fi
if [[ "$MODE" != "baseline" ]]; then
  cp "$MODEL_PATH" "$SCRATCH/model.onnx"
  printf 'modelSHA256=%s\nuseOuterState=%s\n' "$(sha256sum "$SCRATCH/model.onnx" | cut -d ' ' -f 1)" "$USE_OUTER_STATE" >> "$LOCAL_RUN/settings.txt"
  MODEL_ARG="$SCRATCH/model.onnx"
else
  MODEL_ARG="$MODEL_PATH"
fi

export SCRAM_ARCH=el9_amd64_gcc12
set +u
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd "$DMR_WORKSPACE_DIR/cmssw/$AREA/$CMSSW_VER/src"
eval "$(scram runtime -sh)"
set -u

cd "$LOCAL_RUN"
if [[ "$EVAL_TAG" == run3-* ]]; then
  BENCH_CFG="$DMR_STUDIES_DIR/scripts/08_eval_cmssw/benchmark_run3_cfg.py"
  EXTRA_ARGS=("isData=${DMR_IS_DATA:-0}" "globalTag=${DMR_GLOBAL_TAG:-}")
else
  BENCH_CFG="$DMR_STUDIES_DIR/scripts/08_eval_cmssw/benchmark_cfg.py"
  EXTRA_ARGS=()
fi
echo "Running cmsRun $(basename "$BENCH_CFG") ($CMSSW_VER, mode=$MODE, events=$EVENTS, skip=$SKIP_EVENTS, threshold=$THRESHOLD, useOuterState=$USE_OUTER_STATE)..."
rc=0
for attempt in 1 2; do
  set +e
  /usr/bin/time -v -o time.txt cmsRun "$BENCH_CFG" \
    "mode=$MODE" "inputFiles=$CMS_INPUT" "maxEvents=$EVENTS" "skipEvents=$SKIP_EVENTS" \
    "threshold=$THRESHOLD" "modelPath=$MODEL_ARG" "useOuterState=$USE_OUTER_STATE" "${EXTRA_ARGS[@]}" > run.log 2>&1
  rc=$?
  set -e
  if [[ $rc -eq 0 ]]; then
    break
  fi
  echo "cmsRun attempt $attempt failed (exit=$rc)" >&2
  tail -n 25 run.log >&2 || true
  if [[ $attempt -lt 2 && ($rc -eq 84 || $rc -eq 85) ]]; then
    echo "Transient XRootD/file error (exit=$rc); retrying after 15s..." >&2
    rm -f resources.json
    sleep 15
  else
    exit $rc
  fi
done

grep -aE "MuonIdONNX inference:|DeepMuonReco selection:" run.log || true

python3 - "$MODE" "$EVENTS" <<'PY'
import json, sys
mode, requested = sys.argv[1], int(sys.argv[2])
r = json.load(open("resources.json"))
done = r["total"]["events"]
assert done == requested, f"Completed {done} != {requested}"
mods = {m["label"]: m for m in r["modules"]}
for k in ("muons1stStep", *([] if mode == "baseline" else ["muonIdONNX"])):
    print(f"  {k:16s}: real={mods[k]['time_real']/mods[k]['events']:7.2f} ms/evt | thread={mods[k]['time_thread']/mods[k]['events']:7.2f} ms/evt")
PY

TRAIN_DS="${RUN_KEY%%/*}"
if [[ "$EVAL_TAG" == "$TRAIN_DS" ]]; then
  BASE_DEST="$DMR_OUTPUT_ROOT/08_eval_cmssw/$RUN_KEY"
else
  BASE_DEST="$DMR_OUTPUT_ROOT/08_eval_cmssw/$RUN_KEY/on_$EVAL_TAG"
fi
if [[ -n "$CHUNK_TAG" ]]; then
  DEST="$BASE_DEST/chunks/$MODE/$CHUNK_TAG"
else
  DEST="$BASE_DEST/runs/$MODE"
fi
mkdir -p "$DEST"
cp -a "$LOCAL_RUN/." "$DEST/"
echo "Saved Stage 08 benchmark -> $DEST"
