#!/usr/bin/env bash
# Stage 08: Run baseline vs CPU/CUDA ONNX Phase-2 RECO benchmark in CMSSW and plot timing.
#
# Usage:
#   bash scripts/08_eval_cmssw/run.sh CASE|all [RAW_INPUT] [EVENTS=100] [THRESHOLD=auto]
#
# Optional environment overrides:
#   RUN=phase2-mc/lca               Model run key (<train_dataset>/<model>) under output/07_onnx/
#   DATASET=phase2-mc               Eval dataset label (phase2-mc | run3-mc | run3-data)
#   MODEL_PATH=/path/to/model.onnx  Explicit ONNX model path override
set -eo pipefail

studies=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
workspace=$(dirname -- "$studies")
run_key=${RUN:-phase2-mc/lca}
train_dataset=${run_key%%/*}
eval_dataset=${DATASET:-$train_dataset}
# shellcheck source=../../configs/load.sh
source "$studies/configs/load.sh" "$eval_dataset"

mode=${1:-}
default_input=$(PYTHONPATH="$studies/src" python3 - "$eval_dataset" <<'PY'
import sys
from studies.config import load_yaml_config
cfg = load_yaml_config(dataset=sys.argv[1])
b = cfg["site"].get("benchmark_inputs", {})
print(b.get(sys.argv[1], cfg["site"].get("phase2_raw", {}).get("default_file", "")))
PY
)
input=${2:-$default_input}
events=${3:-$([[ "$eval_dataset" == run3-* ]] && echo 1000 || echo 100)}
threshold=${4:-}
cmssw_ver="${DMR_CMSSW_VERSION:-CMSSW_14_0_9}"
if [[ "$eval_dataset" == run3-* ]]; then
  bench_cfg="$studies/scripts/08_eval_cmssw/benchmark_run3_cfg.py"
  is_data=$([[ "$eval_dataset" == "run3-data" ]] && echo 1 || echo 0)
  extra_cfg_args=("isData=$is_data" "globalTag=${DMR_GLOBAL_TAG:-}")
else
  bench_cfg="$studies/scripts/08_eval_cmssw/benchmark_cfg.py"
  extra_cfg_args=()
fi

model_path=${MODEL_PATH:-$studies/output/07_onnx/$run_key/model.onnx}
if [[ "$eval_dataset" == "$train_dataset" ]]; then
  eval_root="$studies/output/08_eval_cmssw/$run_key"
else
  eval_root="$studies/output/08_eval_cmssw/$run_key/on_$eval_dataset"
fi
runs_root="$eval_root/runs"
plots_root="$eval_root/plots"

# Auto-resolve 99.9% working point via shared studies.paths CLI if threshold omitted.
if [[ -z "$threshold" ]]; then
  threshold=$(PYTHONPATH="$studies/src" python3 -m studies.paths \
    --working-point "$run_key" --dataset "$eval_dataset" --model-path "$model_path")
fi

use_outer_state="${USE_OUTER_STATE:-}"
if [[ -z "$use_outer_state" ]]; then
  use_outer_state=$(python3 - "$model_path" "$run_key" <<'PY'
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

case "$mode" in
  baseline|cpu_nonfilter|cpu_filter|gpu_nonfilter|gpu_filter) modes=("$mode") ;;
  all) modes=(baseline cpu_nonfilter cpu_filter gpu_nonfilter gpu_filter) ;;
  *) echo "Usage: $0 CASE|all [RAW_INPUT] [EVENTS=100] [THRESHOLD=auto]" >&2; exit 2 ;;
esac
[[ -n "$input" ]] || { echo "Pass the original, fully transferred RAW file." >&2; exit 2; }
[[ "$mode" == baseline || -f "$model_path" ]] || { echo "ONNX model not found: $model_path" >&2; exit 2; }

input=$(python3 - "$input" "$events" "$threshold" <<'PY'
import math
import os
import struct
import sys

value, events, threshold = sys.argv[1:]
if int(events) < -1:
    sys.exit("EVENTS must be -1 (all events), 0, or positive")
if not math.isfinite(float(threshold)) or not 0 <= float(threshold) <= 1:
    sys.exit("THRESHOLD must be a probability between 0 and 1")
if value.startswith("root://"):
    print(value)
else:
    path = os.path.abspath(value.removeprefix("file:"))
    with open(path, "rb") as source:
        header = source.read(32)
    if len(header) < 20 or header[:4] != b"root":
        sys.exit("Not a ROOT file: " + path)
    version = struct.unpack(">I", header[4:8])[0]
    expected = struct.unpack(">Q", header[12:20])[0] if version >= 1000000 else struct.unpack(">I", header[12:16])[0]
    if os.path.getsize(path) < expected:
        sys.exit("Input transfer incomplete: " + path)
    print("file:" + path)
PY
)

for run_mode in "${modes[@]}"; do
  area=onnx
  backend=cpu
  [[ "$run_mode" != gpu_* ]] || backend=cuda
  if [[ "$run_mode" == baseline ]]; then
    area=base
    backend=none
  fi
  output="$runs_root/$run_mode"
  mkdir -p "$output"
  printf '%s\n' "mode=$run_mode" "input=$input" "maxEvents=$events" \
    "threshold=$threshold" "backend=$backend" > "$output/settings.txt"
  if [[ "$run_mode" != baseline ]]; then
    printf 'modelSHA256=%s\nuseOuterState=%s\n' "$(sha256sum "$model_path" | cut -d ' ' -f 1)" "$use_outer_state" >> "$output/settings.txt"
  fi
  rm -f "$output/resources.json"
  printf 'Running %s (%s events, threshold=%s, useOuterState=%s)...\n' "$run_mode" "$events" "$threshold" "$use_outer_state"
  (
    export SCRAM_ARCH=el9_amd64_gcc12
    source /cvmfs/cms.cern.ch/cmsset_default.sh
    cd "$workspace/cmssw/$area/$cmssw_ver/src"
    eval "$(scram runtime -sh)"
    cd "$output"
    if ! /usr/bin/time -v -o time.txt cmsRun "$bench_cfg" \
      "mode=$run_mode" "inputFiles=$input" "maxEvents=$events" \
      "threshold=$threshold" "modelPath=$model_path" "useOuterState=$use_outer_state" "${extra_cfg_args[@]}" > run.log 2>&1; then
      tail -n 30 run.log >&2
      echo "Full log: $output/run.log" >&2
      exit 1
    fi
    python3 - "$run_mode" "$events" <<'PY'
import json
import sys

mode, requested = sys.argv[1], int(sys.argv[2])
result = json.load(open("resources.json"))
completed = result["total"]["events"]
if requested > 0 and completed != requested:
    sys.exit(f"Incomplete run: requested {requested}, completed {completed}")
required = ["recoProducts", "muons1stStep"] + ([] if mode == "baseline" else ["muonIdONNX"])
counts = {row["label"]: row["events"] for row in result["modules"]}
if requested != 0 and (completed == 0 or any(counts.get(label) != completed for label in required)):
    sys.exit("Reconstruction did not execute for every event: " + str({label: counts.get(label, 0) for label in required}))
PY
  )
done
if [[ "$mode" == all && "$events" != 0 ]]; then
  (
    export SCRAM_ARCH=el9_amd64_gcc12
    source /cvmfs/cms.cern.ch/cmsset_default.sh
    cd "$workspace/cmssw/base/$cmssw_ver/src"
    eval "$(scram runtime -sh)"
    python3 "$studies/scripts/08_eval_cmssw/plot.py" \
      --input "$runs_root" --output "$plots_root"
  )
else
  echo "Saved: $output"
fi
