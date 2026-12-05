#!/usr/bin/env bash
# Install the shared Phase 2 and Run 3 binaries once, on a node with Apptainer.
set -euo pipefail

runtime="$HOME/workspace/deepmuonreco/CMSSW/runtime"
image="$HOME/workspace/.store/deepmuonreco/containers/cmssw-el8.sif"
command -v apptainer >/dev/null
mkdir -p "$runtime" "$(dirname "$image")"
if [[ ! -s $image ]]; then
  APPTAINER_TMPDIR=/tmp apptainer build --mksquashfs-args '-processors 2' \
    "$image" docker://cmssw/el8:x86_64-d20261016
fi

# Keep the site's Frontier/storage configuration without reading it over NFS in jobs.
if [[ ! -e $runtime/SITECONF/local ]]; then
  site=$(readlink -f /cvmfs/cms.cern.ch/SITECONF/local)
  mkdir -p "$runtime/SITECONF"
  cp -rL "$site" "$runtime/SITECONF/"
  ln -s "$(basename "$site")" "$runtime/SITECONF/local"
  sed -i "s|/cvmfs/cms.cern.ch/SITECONF|$runtime/SITECONF|g" \
    "$runtime/SITECONF/local/JobConfig/site-local-config.xml"
fi

if [[ ! -r $runtime/SITECONF/T1_US_FNAL/storage.json ]]; then
  mkdir -p "$runtime/SITECONF/T1_US_FNAL"
  cp /cvmfs/cms.cern.ch/SITECONF/T1_US_FNAL/storage.json "$runtime/SITECONF/T1_US_FNAL/"
fi
# The KISTI proxies are unreachable here; use the working FNAL/CERN proxies.
sed -i '/cms-squid.*sdfarm.kr:3128/d; s/<backupproxy /<proxy /g' \
  "$runtime/SITECONF/local/JobConfig/site-local-config.xml"

apptainer exec --cleanenv --bind "$HOME:$HOME" "$image" \
  bash -s -- "$runtime" <<'IN_CONTAINER'
set -euo pipefail
runtime=$1
export VO_CMS_SW_DIR="$runtime"
export SCRAM_ARCH=el8_amd64_gcc12
if [[ ! -x $runtime/common/cmspkg ]]; then
  curl -fLsS https://cmsrep.cern.ch/cmssw/repos/bootstrap.sh -o "$runtime/bootstrap.sh"
  bash "$runtime/bootstrap.sh" setup -path "$runtime" -arch "$SCRAM_ARCH"
fi
for package in cms+cmssw+CMSSW_14_0_9 cms+cmssw-patch+CMSSW_14_0_21_patch1; do
  "$runtime/common/cmspkg" -a "$SCRAM_ARCH" -j 12 -y install "$package"
done
echo "DONE: shared CMSSW runtime installed in $runtime"
IN_CONTAINER
