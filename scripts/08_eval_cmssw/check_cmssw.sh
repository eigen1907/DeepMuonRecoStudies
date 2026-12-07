#!/usr/bin/env bash
# Stage 08: Inspect (and optionally build) the CMSSW baseline and ONNX areas.
# Usage: bash scripts/08_eval_cmssw/check_cmssw.sh [phase2|run3|all] [--build]
set -euo pipefail

studies=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
workspace=$(dirname -- "$studies")
arch="el9_amd64_gcc12"

target="all"
do_build=0
for arg in "$@"; do
  case "$arg" in
    --build) do_build=1 ;;
    phase2|run3|all) target="$arg" ;;
    *) echo "Usage: $0 [phase2|run3|all] [--build]" >&2; exit 2 ;;
  esac
done

case "$target" in
  phase2) releases=(CMSSW_14_0_9) ;;
  run3)   releases=(CMSSW_14_0_21_patch1) ;;
  all)    releases=(CMSSW_14_0_9 CMSSW_14_0_21_patch1) ;;
esac

for rel in "${releases[@]}"; do
  echo "=== $rel ==="
  for name in base onnx; do
    area="$workspace/cmssw/$name/$rel"
    if [[ -d "$area/src" ]]; then
      echo "  [OK] $name: $area"
    else
      echo "  [MISSING] $name: $area" >&2
      exit 1
    fi
  done
  onnx_area="$workspace/cmssw/onnx/$rel"
  git -C "$onnx_area/src" status -sb
  git -C "$onnx_area/src" log -1 --oneline
  ls -lh "$onnx_area/lib/$arch"/*MuonIdentification*.so 2>/dev/null || echo "  (not built yet)"

  if [[ "$do_build" -eq 1 ]]; then
    echo "=== Building RecoMuon/MuonIdentification in $onnx_area ==="
    (
      export SCRAM_ARCH="$arch"
      set +u
      source /cvmfs/cms.cern.ch/cmsset_default.sh
      cd "$onnx_area/src"
      eval "$(scram runtime -sh)"
      set -u
      scram b -j 8
    )
  fi
done
