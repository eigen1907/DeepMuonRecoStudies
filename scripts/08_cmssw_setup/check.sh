#!/usr/bin/env bash
# Stage 08: Inspect (and optionally build) the CMSSW baseline and ONNX areas.
# Usage: bash scripts/08_cmssw_setup/check_cmssw.sh [--build]
set -euo pipefail

studies=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
workspace=$(dirname -- "$studies")
base_area="$workspace/cmssw/base/CMSSW_14_0_9"
onnx_area="$workspace/cmssw/onnx/CMSSW_14_0_9"
arch="el9_amd64_gcc12"

echo "=== CMSSW areas ==="
for name in base onnx; do
  area="$workspace/cmssw/$name/CMSSW_14_0_9"
  if [[ -d "$area/src" ]]; then
    echo "  [OK] $name: $area"
  else
    echo "  [MISSING] $name: $area" >&2
    exit 1
  fi
done

echo "=== cmssw/onnx git status ==="
git -C "$onnx_area/src" status -sb
git -C "$onnx_area/src" log -1 --oneline

echo "=== Compiled RecoMuon/MuonIdentification plugins ($arch) ==="
ls -lh "$onnx_area/lib/$arch"/*MuonIdentification*.so 2>/dev/null || echo "  (not built yet)"

if [[ "${1:-}" == "--build" ]]; then
  echo "=== Building RecoMuon/MuonIdentification in $onnx_area ==="
  export SCRAM_ARCH="$arch"
  set +u
  source /cvmfs/cms.cern.ch/cmsset_default.sh
  cd "$onnx_area/src"
  eval "$(scram runtime -sh)"
  set -u
  scram b -j 8
fi
