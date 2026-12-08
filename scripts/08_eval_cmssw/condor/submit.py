#!/usr/bin/env python3
"""Submit parallel HTCondor Stage 08 CMSSW CPU+GPU timing benchmarks for ONNX models.

Supports splitting large Phase-2 benchmarks (e.g. 1,000 events) into fixed-size
chunks (e.g. 25 events x 40 jobs) via ``--chunk-size``, pinning a uniform CERN
HTCondor CPU class (``--cpu-req``) so merged per-event timings are unaffected by
hardware heterogeneity, and streaming EOS input over XRootD to avoid redundant
48 GB scratch transfers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from studies.config import load_yaml_config
from studies.paths import ROOT, WORKSPACE

DEFAULT_CPU_REQ = "(CpuFamily == 23 && CpuModelNumber == 49 && int(HEPSCORE_PER_CORE) == 16)"


def _chunk_done(dest: Path, expected_events: int) -> bool:
    res = dest / "resources.json"
    if not res.is_file():
        return False
    try:
        data = json.loads(res.read_text())
        return int(data.get("total", {}).get("events", -1)) == expected_events
    except (OSError, ValueError, TypeError):
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Run keys under output/07_onnx/ (e.g. phase2-mc/prop-resmlp-128x4-match-arb-mlp-32)",
    )
    ap.add_argument("--events", type=int, default=1000, help="Total events to benchmark (default: 1000)")
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Events per Condor job (default: 25 for phase2-mc when events > 100, else 0 = unchunked)",
    )
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["baseline", "cpu_filter"],
        help="Modes to run (default: baseline cpu_filter)",
    )
    ap.add_argument("--dataset", default="phase2-mc", help="Evaluation dataset config (phase2-mc | run3-mc | run3-data)")
    ap.add_argument("--input", default=None, help="Optional override ROOT input path")
    ap.add_argument("--baseline-each", action="store_true", help="Run baseline separately for every run (default: once)")
    ap.add_argument(
        "--stream-input",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Stream EOS input via XRootD instead of xrdcp to scratch (default: True when chunked on phase2)",
    )
    ap.add_argument(
        "--cpu-req",
        default="auto",
        help="HTCondor Requirements expression to pin uniform CPU hardware ('auto', 'none', or ClassAd expr)",
    )
    ap.add_argument("--flavour", default=None, help="Override HTCondor +JobFlavour (e.g. longlunch, workday)")
    ap.add_argument("--prio", type=int, default=0, help="HTCondor job priority (higher runs first within your queue)")
    ap.add_argument("--batch-suffix", default="", help="Optional suffix for .sub filename and JobBatchName")
    ap.add_argument("--skip-existing", action="store_true", help="Skip chunks/runs whose resources.json already matches")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml_config(dataset=args.dataset)
    out_root = Path(cfg["site"]["storage"]["output_root"])
    is_run3 = args.dataset.startswith("run3-")
    events = int(args.events)
    if args.chunk_size is None:
        chunk_size = 25 if (not is_run3 and events > 100) else 0
    else:
        chunk_size = int(args.chunk_size)
    if chunk_size < 0:
        raise ValueError("--chunk-size must be >= 0")

    stream_input = (chunk_size > 0 and not is_run3) if args.stream_input is None else bool(args.stream_input)

    b_inputs = cfg["site"].get("benchmark_inputs", {})
    raw_input = args.input or b_inputs.get(args.dataset) or cfg["site"]["phase2_raw"]["default_file"]
    cmssw_ver = cfg["dataset"]["cmssw"]["version"]
    global_tag = cfg["dataset"]["cmssw"].get("global_tag", "")
    is_data = "1" if cfg["dataset"].get("is_data", False) else "0"
    disk_req = "10GB" if (stream_input or is_run3) else "65GB"
    if args.flavour:
        flavour = args.flavour
    elif is_run3 or (chunk_size > 0 and chunk_size <= 50):
        flavour = "longlunch"
    else:
        flavour = "workday"

    if args.cpu_req == "auto":
        cpu_req = DEFAULT_CPU_REQ if chunk_size > 0 else ""
    elif args.cpu_req.lower() == "none":
        cpu_req = ""
    else:
        cpu_req = args.cpu_req

    if chunk_size > 0:
        chunks: list[tuple[int, int, str]] = []
        idx = 0
        for skip in range(0, events, chunk_size):
            n_ev = min(chunk_size, events - skip)
            chunks.append((skip, n_ev, f"chunk_{idx:02d}"))
            idx += 1
    else:
        chunks = [(0, events, "all")]

    condor_dir = Path(__file__).resolve().parent
    log_dir = ROOT / "logs" / "condor_cmssw_bench"
    log_dir.mkdir(parents=True, exist_ok=True)

    cpu_rows: list[tuple[str, ...]] = []
    gpu_rows: list[tuple[str, ...]] = []
    baseline_added = False
    skipped = 0

    for rk in args.runs:
        mpath = out_root / "07_onnx" / rk / "model.onnx"
        if not mpath.is_file():
            raise FileNotFoundError(f"Missing ONNX model: {mpath}")
        train_ds = rk.split("/", 1)[0]
        base_dest = (
            out_root / "08_eval_cmssw" / rk
            if args.dataset == train_ds
            else out_root / "08_eval_cmssw" / rk / f"on_{args.dataset}"
        )
        for mode in args.modes:
            if mode == "baseline" and baseline_added and not args.baseline_each:
                continue
            for skip, n_ev, ctag in chunks:
                dest = (base_dest / "chunks" / mode / ctag) if ctag != "all" else (base_dest / "runs" / mode)
                if args.skip_existing and _chunk_done(dest, n_ev):
                    skipped += 1
                    continue
                row = (rk, mode, str(n_ev), "auto", args.dataset, str(skip), ctag, rk.replace("/", "__"))
                if mode.startswith("gpu_"):
                    gpu_rows.append(row)
                else:
                    cpu_rows.append(row)
            if mode == "baseline":
                baseline_added = True

    env_str = (
        f"DMR_WORKSPACE_DIR={WORKSPACE} DMR_STUDIES_DIR={ROOT} "
        f"DMR_OUTPUT_ROOT={out_root} DMR_BENCH_INPUT={raw_input} "
        f"DMR_CMSSW_VERSION={cmssw_ver} DMR_GLOBAL_TAG={global_tag} "
        f"DMR_IS_DATA={is_data} DMR_STREAM_INPUT={'1' if stream_input else '0'}"
    )

    def write_sub(name: str, rows: list[tuple[str, ...]], need_gpu: bool) -> Path:
        suf = f"_{args.batch_suffix}" if args.batch_suffix else ""
        p = log_dir / f"bench_{args.dataset}_{name}{suf}.sub"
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
        if args.prio:
            lines += [f"priority = {args.prio}"]
        if need_gpu:
            lines += ["request_gpus = 1", "gpus_minimum_capability = 7.0"]
        elif cpu_req:
            lines += [f"Requirements = {cpu_req}"]
        batch_name = f"cmssw-bench-{args.dataset}-{name}" + (f"-{args.batch_suffix}" if args.batch_suffix else "")
        lines += [
            f'JobBatchName = "{batch_name}"',
            f"output = {log_dir}/$(tag)_$(mode)_$(chunk)_$(ClusterId)_$(ProcId).out",
            f"error  = {log_dir}/$(tag)_$(mode)_$(chunk)_$(ClusterId)_$(ProcId).err",
            f"log    = {log_dir}/bench_{args.dataset}_{name}{suf}_$(ClusterId).log",
            "arguments = $(rk) $(mode) $(evts) $(thr) $(eval_tag) $(skip) $(chunk)",
            "queue rk, mode, evts, thr, eval_tag, skip, chunk, tag from (",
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

    chunk_desc = f"{len(chunks)} chunks x {chunk_size} evts = {events} evts" if chunk_size > 0 else f"{events} evts"
    print(
        f"Prepared {len(cpu_rows)} CPU + {len(gpu_rows)} GPU CMSSW benchmark jobs "
        f"({args.dataset}, {cmssw_ver}, {chunk_desc}, flavour={flavour}, stream={stream_input}, skipped={skipped})."
    )
    if cpu_req:
        print(f"CPU Requirements: {cpu_req}")
    if not args.yes:
        print("Dry-run mode. Pass --yes to submit.")
        return 0

    for s in subs:
        subprocess.run(["condor_submit", str(s)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
