#!/usr/bin/env bash
# Shared 3-layer YAML config loader for bash scripts:
#   Layer 1: Site       (configs/sites/<site>.yaml)
#   Layer 2: Dataset    (configs/datasets/<dataset>.yaml)
#   Layer 3: Experiment (configs/experiments/<exp>.yaml)
#
# Usage (source from any script inside DeepMuonRecoStudies):
#   source "$studies/configs/load.sh" [DATASET=phase2-mc] [EXPERIMENT=]

_dmr_cfg_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
_dmr_studies_dir=$(cd -- "$_dmr_cfg_dir/.." && pwd)

_dmr_py="$_dmr_studies_dir/.venv/bin/python"
_dmr_pypath=""
if [[ ! -x "$_dmr_py" ]] || ! "$_dmr_py" -c "import yaml" 2>/dev/null; then
  _dmr_py="python3"
  _dmr_pypath="$_dmr_studies_dir/src"
fi

_dmr_args=(--export-bash)
[[ -n "${DMR_SITE:-}" ]] && _dmr_args+=(--site "$DMR_SITE")
[[ -n "${1:-}" ]] && _dmr_args+=(--dataset "$1")
[[ -n "${2:-}" ]] && _dmr_args+=(--experiment "$2")

if [[ -n "$_dmr_pypath" ]]; then
  _dmr_exports=$(PYTHONPATH="$_dmr_pypath${PYTHONPATH:+:$PYTHONPATH}" "$_dmr_py" -m studies.config "${_dmr_args[@]}")
else
  _dmr_exports=$("$_dmr_py" -m studies.config "${_dmr_args[@]}")
fi
eval "$_dmr_exports"

unset _dmr_cfg_dir _dmr_studies_dir _dmr_py _dmr_pypath _dmr_args _dmr_exports
