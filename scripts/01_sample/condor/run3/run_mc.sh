#!/usr/bin/env bash
set -euo pipefail

# Single-job Run-3 MC production (zero intermediate EOS disk):
#   Step 1: SingleMuFlatPt2To100 GEN-SIM -> local gensim.root
#   Step 2: DIGI2RAW + PreMix (streaming Premixlib2024 over AAA) -> local digiraw.root
#   Step 3: Single-pass RAW2DIGI + L1Reco + RECO + DeepMuonRecoNtuplizer -> $OUTFILE
EVENTS="$1"
JOB_IDX="$2"
PREMIX_LFN="$3"
FALLBACK_LFN="$4"
OUTFILE="$5"
NTHREADS="${6:-4}"

: "${DMR_CMSSW_BASE:?Missing DMR_CMSSW_BASE}"

export SCRAM_ARCH=el9_amd64_gcc12
set +u
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd "${DMR_CMSSW_BASE}/src"
eval "$(scram runtime -sh)"
set -u
cd "${_CONDOR_SCRATCH_DIR:-$PWD}"

CFG_DIR="${DMR_CMSSW_BASE}/src/DeepMuonRecoNtuplizer/Run3/test"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then rm -f "$OUTFILE"; fi; exit $rc' EXIT

echo "[run_mc] Step 1/3: GEN-SIM (events=${EVENTS}, jobIndex=${JOB_IDX})"
cmsRun "$CFG_DIR/run_mc_signal_gensim_cfg.py" "maxEvents=${EVENTS}" "jobIndex=${JOB_IDX}" outputFile=gensim.root
GENSIM_F=$(ls gensim*.root | head -n 1)
[[ -s "$GENSIM_F" ]] || { echo "ERROR: gensim output missing" >&2; exit 1; }

run_premix() {
  local redir="$1" lfn="$2"
  echo "[run_mc] Step 2/3: DIGI2RAW+PreMix via ${redir}/${lfn}"
  rm -f digiraw*.root
  cmsRun "$CFG_DIR/run_mc_digiraw_premix_cfg.py" \
    "inputFiles=file:${GENSIM_F}" "premixFile=${redir}/${lfn}" \
    "maxEvents=${EVENTS}" "jobIndex=${JOB_IDX}" outputFile=digiraw.root
}

if ! run_premix "root://xrootd-cms.infn.it/" "$PREMIX_LFN"; then
  if ! run_premix "root://xrootd-cms.infn.it/" "$FALLBACK_LFN"; then
    run_premix "root://cms-xrd-global.cern.ch/" "$FALLBACK_LFN"
  fi
fi
rm -f "$GENSIM_F"
DIGI_F=$(ls digiraw*.root | head -n 1)
[[ -s "$DIGI_F" ]] || { echo "ERROR: digiraw output missing" >&2; exit 1; }

echo "[run_mc] Step 3/3: Single-pass RECO + DeepMuonRecoNtuplizer -> ${OUTFILE}"
rm -f "$OUTFILE"
cmsRun "$CFG_DIR/run_mc_reco_ntuple_cfg.py" \
  "inputFiles=file:${DIGI_F}" "outputFile=${OUTFILE}" isPremix=True "maxEvents=${EVENTS}" "nThreads=${NTHREADS}"
rm -f "$DIGI_F"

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
print(f"[run_mc] VERIFIED {fn}: {n} entries")
PY
