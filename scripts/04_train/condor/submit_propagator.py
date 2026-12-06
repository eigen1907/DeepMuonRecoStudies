#!/usr/bin/env python3
"""Submit YAML-configured Propagator + Matcher GPU sweep jobs to HTCondor.

Reads site, dataset, and experiment settings from `configs/` (zero hardcoded paths).
Example:
  python3 scripts/04_train/condor/submit_propagator.py --dataset phase2-mc --experiment propagator_grid --yes
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from studies.config import load_yaml_config
from studies.paths import CONFIGS, MODEL_REPO, ROOT


def _build_cli_args(run_cfg: dict, exp_path: Path, eos_out: Path) -> str:
    parts: list[str] = []
    if run_cfg.get("oracle_prop"):
        parts.append("--oracle-prop")
    else:
        parts.append(f"--arch {run_cfg.get('arch', 'resmlp')}")
    if run_cfg.get("prop_only"):
        parts.append("--prop-only")
    key_flags = (
        ("hidden_dim", "--hidden-dim"),
        ("num_blocks", "--num-blocks"),
        ("dropout", "--dropout"),
        ("prop_epochs", "--prop-epochs"),
        ("prop_lr", "--prop-lr"),
        ("prop_wd", "--prop-wd"),
        ("w_pos", "--w-pos"),
        ("w_dir", "--w-dir"),
        ("stratify_power", "--stratify-power"),
    )
    for k, flag in key_flags:
        if k in run_cfg and run_cfg[k] is not None:
            parts.append(f"{flag} {run_cfg[k]}")
    if run_cfg.get("resume_prop"):
        rp = str(run_cfg["resume_prop"]).replace("${eos_out}", str(eos_out))
        parts.append(f"--resume-prop {rp}")
    if run_cfg.get("export_topk"):
        parts.append("--export-topk")
    if run_cfg.get("matcher_presets"):
        parts.append("--matcher-presets " + " ".join(str(x) for x in run_cfg["matcher_presets"]))
    if run_cfg.get("also_export"):
        parts.append("--also-export " + " ".join(str(x) for x in run_cfg["also_export"]))
    if not run_cfg.get("prop_only"):
        parts.append(f"--matcher-config {exp_path}")
    return " ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="phase2-mc", help="Dataset config under configs/datasets/")
    ap.add_argument("--experiment", default="prop_grid", help="Experiment YAML under configs/experiments/")
    ap.add_argument("--sweep-group", default=None, help="Output dataset group dir (default: <dataset>)")
    ap.add_argument("--only", nargs="+", default=None, help="Run only selected run names from YAML")
    ap.add_argument("--yes", action="store_true", help="Actually submit via condor_submit")
    args = ap.parse_args()

    cfg = load_yaml_config(dataset=args.dataset, experiment=args.experiment)
    exp = cfg["experiment"]
    if exp.get("family") != "propagator":
        raise SystemExit(f"Experiment '{args.experiment}' has family={exp.get('family')!r} (expected 'propagator')")

    exp_path = (CONFIGS / "experiments" / f"{args.experiment}.yaml").resolve()
    out_root = Path(cfg["site"]["storage"]["output_root"])
    env_bundle = Path(cfg["site"]["storage"]["env_bundle"])
    data_dir = out_root / "02_dataset" / cfg["dataset"]["tag"]
    sweep_group = args.sweep_group or cfg["dataset"]["tag"]
    condor_cfg = {**cfg["site"].get("condor", {}), **cfg["dataset"].get("condor", {}), **exp.get("condor", {})}

    runs: dict[str, dict] = exp.get("runs", {})
    if args.only:
        wanted = set(args.only)
        runs = {k: v for k, v in runs.items() if k in wanted}
    if not runs:
        raise SystemExit("No runs selected.")

    worker = ROOT / "scripts/04_train/condor/worker_propagator.sh"

    log_dir = ROOT / "logs" / f"{args.experiment}_{args.dataset}"
    log_dir.mkdir(parents=True, exist_ok=True)
    sub_file = log_dir / "sweep.sub"

    cpus = int(condor_cfg.get("cpus", 6))
    mem = str(condor_cfg.get("memory", "18GB"))
    disk = str(condor_cfg.get("disk", "190GB"))
    flavour = str(condor_cfg.get("flavour", "tomorrow"))
    min_cc = str(condor_cfg.get("min_gpu_cc", "7.0"))

    env_str = (
        f"DMR_CODE_DIR={MODEL_REPO} DMR_STUDIES_DIR={ROOT} "
        f"DMR_DATA_DIR={data_dir} DMR_EOS_OUT_ROOT={out_root} "
        f"DMR_ENV_BUNDLE={env_bundle} DMR_DATASET_TAG={cfg['dataset']['tag']} "
        f"DMR_SWEEP_GROUP={sweep_group} OMP_NUM_THREADS={cpus}"
    )

    lines = [
        "universe = vanilla",
        f"executable = {worker}",
        "MY.SendCredential = True",
        f'+JobFlavour = "{flavour}"',
        "request_gpus = 1",
        f"gpus_minimum_capability = {min_cc}",
        f"request_cpus = {cpus}",
        f"request_memory = {mem}",
        f"request_disk = {disk}",
        "should_transfer_files = YES",
        "when_to_transfer_output = ON_EXIT",
        'transfer_output_files = ""',
        f'environment = "{env_str}"',
        f'JobBatchName = "{args.experiment}-{args.dataset}"',
        f"output = {log_dir}/$(run_name)_$(ClusterId)_$(ProcId).out",
        f"error  = {log_dir}/$(run_name)_$(ClusterId)_$(ProcId).err",
        f"log    = {log_dir}/sweep_$(ClusterId).log",
        "arguments = $(run_name) $(cli_args)",
        "queue run_name, cli_args from (",
    ]
    for rname, rcfg in runs.items():
        cli = _build_cli_args(rcfg, exp_path, out_root)
        lines.append(f"  {rname}, {cli}")
    lines.append(")")
    sub_file.write_text("\n".join(lines) + "\n")

    print(f"Wrote {sub_file} ({len(runs)} GPU jobs -> {out_root}/*/{sweep_group}/):")
    for rname, rcfg in runs.items():
        print(f"  - {rname:26s}: {rcfg.get('note', '')}")

    if not args.yes:
        print("\nDry-run mode. Pass --yes to submit.")
        return 0

    subprocess.run(["condor_submit", str(sub_file)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
