#!/usr/bin/env python3
"""Submit parallel HTCondor Stage 08 CMSSW CPU+GPU timing benchmarks for ONNX models."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from studies.config import load_yaml_config
from studies.paths import ROOT, WORKSPACE


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Run keys under output/07_onnx/ (e.g. phase2-mc/prop-resmlp-160x3__mlp-128x4)",
    )
    ap.add_argument("--events", type=int, default=None, help="Events per job (default: 100 for phase2, 1000 for run3)")
    ap.add_argument("--modes", nargs="+", default=["baseline", "cpu_nonfilter", "cpu_filter"])
    ap.add_argument("--dataset", default="phase2-mc", help="Evaluation dataset config (phase2-mc | run3-mc | run3-data)")
    ap.add_argument("--input", default=None, help="Optional override ROOT input path")
    ap.add_argument("--baseline-each", action="store_true", help="Run baseline separately for every run (default: once)")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml_config(dataset=args.dataset)
    out_root = Path(cfg["site"]["storage"]["output_root"])
    is_run3 = args.dataset.startswith("run3-")
    events = args.events if args.events is not None else (1000 if is_run3 else 100)
    b_inputs = cfg["site"].get("benchmark_inputs", {})
    raw_input = args.input or b_inputs.get(args.dataset) or cfg["site"]["phase2_raw"]["default_file"]
    cmssw_ver = cfg["dataset"]["cmssw"]["version"]
    global_tag = cfg["dataset"]["cmssw"].get("global_tag", "")
    is_data = "1" if cfg["dataset"].get("is_data", False) else "0"
    disk_req = "15GB" if is_run3 else "65GB"
    flavour = "longlunch" if is_run3 else "workday"
    condor_dir = Path(__file__).resolve().parent
    log_dir = ROOT / "logs" / "condor_cmssw_bench"
    log_dir.mkdir(parents=True, exist_ok=True)

    cpu_rows: list[tuple[str, ...]] = []
    gpu_rows: list[tuple[str, ...]] = []
    baseline_added = False

    for rk in args.runs:
        mpath = out_root / "07_onnx" / rk / "model.onnx"
        if not mpath.is_file():
            raise FileNotFoundError(f"Missing ONNX model: {mpath}")
        for mode in args.modes:
            if mode == "baseline" and baseline_added and not args.baseline_each:
                continue
            row = (rk, mode, str(events), "auto", args.dataset, rk.replace("/", "__"))
            if mode.startswith("gpu_"):
                gpu_rows.append(row)
            else:
                cpu_rows.append(row)
            if mode == "baseline":
                baseline_added = True

    env_str = (
        f"DMR_WORKSPACE_DIR={WORKSPACE} DMR_STUDIES_DIR={ROOT} "
        f"DMR_OUTPUT_ROOT={out_root} DMR_BENCH_INPUT={raw_input} "
        f"DMR_CMSSW_VERSION={cmssw_ver} DMR_GLOBAL_TAG={global_tag} DMR_IS_DATA={is_data}"
    )

    def write_sub(name: str, rows: list[tuple[str, ...]], need_gpu: bool) -> Path:
        p = log_dir / f"bench_{args.dataset}_{name}.sub"
        lines = [
            "universe = vanilla",
            f"executable = {condor_dir / 'worker.sh'}",
            "MY.SendCredential = True",
            'transfer_output_files = ""',
            f'environment = "{env_str}"',
            f'+JobFlavour = "{flavour}"',
            "request_cpus = 4",
            "request_memory = 12GB",
            f"request_disk = {disk_req}",
        ]
        if need_gpu:
            lines += ["request_gpus = 1", "gpus_minimum_capability = 7.0"]
        lines += [
            f'JobBatchName = "cmssw-bench-{args.dataset}-{name}"',
            f"output = {log_dir}/$(tag)_$(mode)_$(ClusterId)_$(ProcId).out",
            f"error  = {log_dir}/$(tag)_$(mode)_$(ClusterId)_$(ProcId).err",
            f"log    = {log_dir}/bench_{args.dataset}_{name}_$(ClusterId).log",
            "arguments = $(rk) $(mode) $(evts) $(thr) $(eval_tag)",
            "queue rk, mode, evts, thr, eval_tag, tag from (",
        ]
        for r in rows:
            lines.append("  " + ", ".join(r))
        lines.append(")")
        p.write_text("\n".join(lines) + "\n")
        return p

    subs = []
    if cpu_rows:
        subs.append(write_sub("cpu", cpu_rows, need_gpu=False))
    if gpu_rows:
        subs.append(write_sub("gpu", gpu_rows, need_gpu=True))

    print(f"Prepared {len(cpu_rows)} CPU + {len(gpu_rows)} GPU CMSSW benchmark jobs ({args.dataset}, {cmssw_ver}, {events} evts each).")
    if not args.yes:
        print("Dry-run mode. Pass --yes to submit.")
        return 0

    for s in subs:
        subprocess.run(["condor_submit", str(s)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
