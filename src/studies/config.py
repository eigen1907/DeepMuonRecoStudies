"""YAML 3-layer config loader (site -> dataset -> experiment) for Python and Bash."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shlex
import socket
from typing import Any

import yaml

from studies.paths import CONFIGS, ROOT, WORKSPACE


_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _context() -> dict[str, str]:
    user = os.environ.get("USER", "")
    return {
        "user": user,
        "user_initial": user[:1],
        "home": str(Path.home()),
        "studies_dir": str(ROOT),
        "workspace_dir": str(WORKSPACE),
    }


def _interpolate(obj: Any, ctx: dict[str, str]) -> Any:
    if isinstance(obj, str):
        return _VAR_PATTERN.sub(lambda m: ctx.get(m.group(1), m.group(0)), obj)
    if isinstance(obj, list):
        return [_interpolate(item, ctx) for item in obj]
    if isinstance(obj, dict):
        return {k: _interpolate(v, ctx) for k, v in obj.items()}
    return obj


def _load_yaml(path: Path, ctx: dict[str, str]) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    return _interpolate(data, ctx)


def detect_site() -> str:
    explicit = os.environ.get("DMR_SITE")
    if explicit:
        return explicit
    host = socket.getfqdn()
    user = os.environ.get("USER", "")
    if "lxplus" in host or (user and Path(f"/eos/user/{user[0]}/{user}").is_dir()):
        return "lxplus"
    if (user and Path(f"/users/hep/{user}").is_dir()) or (
        Path.home() / "workspace/.store/deepmuonreco"
    ).is_dir():
        return "khu"
    return "lxplus"


def load_yaml_config(
    site: str | None = None,
    dataset: str | None = None,
    experiment: str | None = None,
) -> dict[str, Any]:
    """Load structured YAML dicts for site, dataset, and optional experiment."""
    ctx = _context()
    site_name = site or detect_site()
    site_cfg = _load_yaml(CONFIGS / "sites" / f"{site_name}.yaml", ctx)

    dataset_name = (
        dataset
        or os.environ.get("DMR_DATASET")
        or site_cfg.get("default_dataset", "phase2-mc")
    )
    dataset_cfg = _load_yaml(CONFIGS / "datasets" / f"{dataset_name}.yaml", ctx)

    exp_cfg: dict[str, Any] = {}
    if experiment:
        exp_ctx = {**ctx, "dataset": str(dataset_cfg.get("tag", dataset_name))}
        exp_cfg = _load_yaml(CONFIGS / "experiments" / f"{experiment}.yaml", exp_ctx)

    return {
        "site": site_cfg,
        "dataset": dataset_cfg,
        "experiment": exp_cfg,
        "paths": {
            "studies_dir": str(ROOT),
            "workspace_dir": str(WORKSPACE),
        },
    }


def to_env_vars(cfg: dict[str, Any]) -> dict[str, str]:
    """Flatten structured YAML config to DMR_* shell variables."""
    site = cfg["site"]
    ds = cfg["dataset"]
    exp = cfg["experiment"]
    s_cmssw = site.get("cmssw", {})
    s_store = site.get("storage", {})
    s_raw = site.get("phase2_raw", {})
    s_condor = {**site.get("condor", {}), **ds.get("condor", {}), **exp.get("condor", {})}
    d_cmssw = ds.get("cmssw", {})
    d_split = ds.get("split", {})

    env: dict[str, str] = {
        "DMR_STUDIES_DIR": cfg["paths"]["studies_dir"],
        "DMR_WORKSPACE_DIR": cfg["paths"]["workspace_dir"],
        "DMR_SITE": str(site.get("site", "")),
        "DMR_SCHEDULER": str(site.get("scheduler", "")),
        "DMR_CMSSW_RUNTIME": str(s_cmssw.get("runtime", "")),
        "DMR_SCRAM_ARCH": str(s_cmssw.get("scram_arch", "")),
        "DMR_CMSSET_SCRIPT": str(s_cmssw.get("cmsset_script", "")),
        "DMR_CMSSW_WORK_DIR": str(s_cmssw.get("work_dir", "")),
        "DMR_STORAGE_BASE": str(s_store.get("base", "")),
        "DMR_OUTPUT_ROOT": str(s_store.get("output_root", "")),
        "DMR_DEFAULT_DATASET": str(site.get("default_dataset", "phase2-mc")),
        # Dataset layer
        "DMR_DATASET": str(ds.get("name", "")),
        "DMR_DATASET_NAME": str(ds.get("name", "")),
        "DMR_DATASET_TAG": str(ds.get("tag", "")),
        "DMR_SAMPLE_TAG": str(ds.get("sample_tag", ds.get("tag", ""))),
        "DMR_SAMPLE_FAMILY": str(ds.get("family", "")),
        "DMR_IS_DATA": "1" if ds.get("is_data") else "0",
        "DMR_COM_ENERGY": str(ds.get("com_energy", "")),
        "DMR_SAMPLE_LABEL": str(ds.get("label", "")),
        "DMR_CMSSW_VERSION": str(d_cmssw.get("version", "")),
        "DMR_CMSSW_ERA": str(d_cmssw.get("era", "")),
        "DMR_GLOBAL_TAG": str(d_cmssw.get("global_tag", "")),
        "DMR_GEOMETRY": str(d_cmssw.get("geometry", "")),
        "DMR_TRAIN_EVENTS": str(d_split.get("train", "")),
        "DMR_VAL_EVENTS": str(d_split.get("val", "")),
        "DMR_TEST_EVENTS": str(d_split.get("test", "")),
        "DMR_SPLIT_SEED": str(d_split.get("seed", "")),
    }

    optional_map = {
        "DMR_EOS_BASE": s_store.get("eos_base"),
        "DMR_ENV_BUNDLE": s_store.get("env_bundle"),
        "DMR_CHUNK_ROOT": s_store.get("chunk_root"),
        "DMR_APPTAINER_IMAGE": s_cmssw.get("apptainer_image"),
        "DMR_PHASE2_RAW_DIR": s_raw.get("dir"),
        "DMR_PHASE2_RAW_DEFAULT": s_raw.get("default_file"),
        "DMR_INPUT_LIST": d_cmssw.get("input_list"),
        "DMR_CONDOR_FLAVOUR": s_condor.get("flavour"),
        "DMR_CONDOR_MEMORY": s_condor.get("memory"),
        "DMR_CONDOR_CPUS": s_condor.get("cpus"),
        "DMR_CONDOR_DISK": s_condor.get("disk"),
        "DMR_CONDOR_MIN_GPU_CC": s_condor.get("min_gpu_cc"),
        "DMR_EXP_NAME": exp.get("exp_name"),
    }
    for key, val in optional_map.items():
        if val is not None:
            env[key] = str(val)

    if "stage_data" in s_condor:
        env["DMR_CONDOR_STAGE_DATA"] = "1" if s_condor["stage_data"] else "0"
    if "local_gpus" in site:
        env["DMR_LOCAL_GPUS"] = " ".join(str(g) for g in site["local_gpus"])
    if "hydra_args" in exp:
        env["DMR_HYDRA_ARGS"] = " ".join(str(a) for a in exp["hydra_args"])

    return env


def load_config(
    site: str | None = None,
    dataset: str | None = None,
    experiment: str | None = None,
) -> dict[str, str]:
    """Return flattened DMR_* dict (compatible with bash configs/load.sh)."""
    return to_env_vars(load_yaml_config(site=site, dataset=dataset, experiment=experiment))


def infer_dataset_name(h5_path: Path) -> str:
    """Resolve dataset config name from an H5 path's parent tag or filename."""
    text = str(h5_path).lower()
    if "run3-data" in text or "data-run3" in text or "muon0" in text:
        return "run3-data"
    if "run3" in text:
        return "run3-mc"
    return "phase2-mc"


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Export YAML 3-layer configs as shell variables.")
    parser.add_argument("--site", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--export-bash", action="store_true")
    args = parser.parse_args()

    env = load_config(site=args.site, dataset=args.dataset, experiment=args.experiment)
    if args.export_bash:
        for key, value in sorted(env.items()):
            print(f"{key}={shlex.quote(value)}")
    else:
        print(yaml.safe_dump(load_yaml_config(args.site, args.dataset, args.experiment), sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
