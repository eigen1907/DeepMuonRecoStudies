#!/usr/bin/env bash
set -euo pipefail

# Single-pass Phase-2 DIGI-RAW -> on-the-fly RECO + DeepMuonRecoNtuplizer HTCondor worker
events="$1"
skip_events="$2"
input_lfn="$3"
output_file="$4"
threads="${5:-4}"

: "${DMR_CMSSW_BASE:?Missing DMR_CMSSW_BASE}"
: "${_CONDOR_SCRATCH_DIR:?Not running in a Condor scratch directory}"

export SCRAM_ARCH=el9_amd64_gcc12
set +u
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd "${DMR_CMSSW_BASE}/src"
eval "$(scram runtime -sh)"
set -u

if [[ "${CMSSW_VERSION}" != "CMSSW_14_0_9" ]]; then
    echo "Expected CMSSW_14_0_9, got ${CMSSW_VERSION}" >&2
    exit 2
fi

cd "${_CONDOR_SCRATCH_DIR}"
cfg="${DMR_CMSSW_BASE}/src/DeepMuonRecoNtuplizer/Phase2/test/run_rereco_ntuple_cfg.py"

trap 'rc=$?; if [[ $rc -ne 0 ]]; then rm -f "${output_file}"; fi; exit $rc' EXIT

urls=()
if [[ "${input_lfn}" == /store/* ]]; then
    urls=(
        "root://xrootd-cms.infn.it/${input_lfn}"
        "root://cms-xrd-global.cern.ch/${input_lfn}"
    )
else
    urls=("${input_lfn}")
fi

echo "[$(date -Is)] host=$(hostname) events=${events} skip=${skip_events} threads=${threads} out=${output_file}"

success=0
for url in "${urls[@]}"; do
    echo "[$(date -Is)] Running cmsRun on ${url}"
    rm -f "${output_file}"
    if cmsRun "${cfg}" \
        inputFiles="${url}" \
        outputFile="${output_file}" \
        maxEvents="${events}" \
        skipEvents="${skip_events}" \
        threads="${threads}" \
        saveHits=True; then
        if python3 - "${output_file}" "${events}" <<'PY'
import sys, ROOT
path, expected = sys.argv[1], int(sys.argv[2])
f = ROOT.TFile.Open(path)
if not f or f.IsZombie():
    sys.exit(f"Zombie or unreadable ROOT file: {path}")
t = f.Get("deepMuonRecoNtuplizer/tree")
if not t:
    sys.exit(f"Missing deepMuonRecoNtuplizer/tree in {path}")
n = int(t.GetEntries())
f.Close()
if n != expected:
    sys.exit(f"Event count mismatch in {path}: got {n}, expected {expected}")
print(f"VERIFIED {path}: {n} entries", flush=True)
PY
        then
            success=1
            break
        fi
    fi
    echo "[$(date -Is)] Attempt failed for ${url}, trying fallback if available..." >&2
    rm -f "${output_file}"
done

if [[ "${success}" -ne 1 ]]; then
    echo "[$(date -Is)] All attempts failed for ${input_lfn}" >&2
    exit 1
fi

ls -lh "${output_file}"
echo "[$(date -Is)] DONE ${output_file}"
