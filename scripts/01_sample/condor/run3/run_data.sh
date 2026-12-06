#!/usr/bin/env bash
set -euo pipefail

# Run-3 Data AOD -> DeepMuonRecoNtuplizer HTCondor worker (zero Re-RECO needed)
EVENTS="$1"
SKIP="$2"
LFN="$3"
OUTFILE="$4"
NTHREADS="${5:-2}"

: "${DMR_CMSSW_BASE:?Missing DMR_CMSSW_BASE}"

export SCRAM_ARCH=el9_amd64_gcc12
set +u
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd "${DMR_CMSSW_BASE}/src"
eval "$(scram runtime -sh)"
set -u
cd "${_CONDOR_SCRATCH_DIR:-$PWD}"

CFG="${DMR_CMSSW_BASE}/src/DeepMuonRecoNtuplizer/Run3/test/run_ntuple_cfg.py"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then rm -f "$OUTFILE"; fi; exit $rc' EXIT

run_with_redirector() {
  local redir="$1"
  echo "[run_data] Trying ${redir}/${LFN} (events=${EVENTS}, skip=${SKIP}) -> ${OUTFILE}"
  rm -f "$OUTFILE"
  cmsRun "$CFG" \
    "inputFiles=${redir}/${LFN}" \
    "outputFile=${OUTFILE}" \
    isMC=False \
    "maxEvents=${EVENTS}" \
    "skipEvents=${SKIP}" \
    "nThreads=${NTHREADS}"
}

if ! run_with_redirector "root://xrootd-cms.infn.it/"; then
  echo "[run_data] EU AAA failed, falling back to global AAA" >&2
  run_with_redirector "root://cms-xrd-global.cern.ch/"
fi

python3 - "$OUTFILE" "$EVENTS" <<'PY'
import sys, ROOT
fn, expected = sys.argv[1], int(sys.argv[2])
f = ROOT.TFile.Open(fn)
assert f and not f.IsZombie(), f"Corrupt ROOT file: {fn}"
t = f.Get("deepMuonRecoNtuplizer/tree")
assert t, f"Missing deepMuonRecoNtuplizer/tree in {fn}"
n = int(t.GetEntries())
f.Close()
assert n == expected, f"Expected {expected} entries, got {n}"
print(f"[run_data] VERIFIED {fn}: {n} entries")
PY
