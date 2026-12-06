#!/usr/bin/env python3
"""Plan and submit resumable Run-3 MC (SingleMu + Premixlib2024) DeepMuonRecoNtuplizer Condor jobs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from studies.config import load_yaml_config
from studies.paths import ROOT

CHUNK_SIZE = 500


def find_proxy() -> Path:
    res = subprocess.run(["voms-proxy-info", "-path"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        raise SystemExit("No VOMS proxy found; run `voms-proxy-init --voms cms --valid 192:00`")
    return Path(res.stdout.strip())


def load_or_build_manifest(premix_list: Path, out_root: Path, splits: list[tuple[str, int]]) -> dict:
    mpath = out_root / "manifest_249k.json"
    if mpath.is_file():
        return json.loads(mpath.read_text())

    premix_lfns = [ln.strip() for ln in premix_list.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(premix_lfns) < 10:
        raise RuntimeError(f"Premix file list too short: {premix_list}")

    jobs, job_idx = [], 0
    for sp_name, sp_evts in splits:
        got, sp_idx = 0, 0
        while got < sp_evts:
            take = min(CHUNK_SIZE, sp_evts - got)
            jobs.append({
                "split": sp_name,
                "events": take,
                "job_index": job_idx,
                "premix_lfn": premix_lfns[job_idx % len(premix_lfns)],
                "fallback_lfn": premix_lfns[(job_idx + 17) % len(premix_lfns)],
                "output_file": f"{sp_name}_c{sp_idx:03d}.root",
            })
            got += take
            sp_idx += 1
            job_idx += 1

    manifest = {"dataset": "run3-mc", "total_events": sum(v for _, v in splits), "splits": dict(splits), "jobs": jobs}
    out_root.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-materialize", type=int, default=120)
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml_config(dataset="run3-mc")
    ds = cfg["dataset"]
    cmssw_base = Path(cfg["site"]["cmssw"]["work_dir"]) / ds["cmssw"]["version"]
    out_root = Path(cfg["site"]["storage"]["output_root"]) / "02_dataset" / ds["tag"]
    chunks_dir = out_root / "chunks"
    log_dir = ROOT / "logs" / "run3-mc-sample"
    condor_dir = Path(__file__).resolve().parent
    chunks_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    splits = [(sp, int(ds["split"][sp])) for sp in ("train", "val", "test")]
    manifest = load_or_build_manifest(Path(ds["cmssw"]["premix_list"]), out_root, splits)

    pending = [j for j in manifest["jobs"] if not (chunks_dir / j["output_file"]).is_file()]
    print(f"Run-3 MC: {len(manifest['jobs']) - len(pending)}/{len(manifest['jobs'])} done, {len(pending)} pending")
    if not pending:
        return 0

    persistent_proxy = log_dir / "x509up"
    shutil.copy2(find_proxy(), persistent_proxy)
    persistent_proxy.chmod(0o600)

    sub_path = log_dir / "run3_mc.sub"
    lines = [
        "universe = vanilla",
        f"executable = {condor_dir / 'run_mc.sh'}",
        f'environment = "DMR_CMSSW_BASE={cmssw_base}"',
        "MY.SendCredential = True",
        "use_x509userproxy = true",
        f"x509userproxy = {persistent_proxy}",
        '+JobFlavour = "workday"',
        "request_cpus = 4",
        "request_memory = 10GB",
        "request_disk = 8GB",
        "max_retries = 2",
        f"max_materialize = {args.max_materialize}",
        "should_transfer_files = YES",
        "when_to_transfer_output = ON_EXIT",
        "transfer_output_files = $(outfile)",
        f"output_destination = root://eosuser.cern.ch/{chunks_dir}",
        "MY.XRDCP_CREATE_DIR = True",
        'JobBatchName = "run3-mc-sample"',
        f"output = {log_dir}/mc_$(ClusterId)_$(ProcId).out",
        f"error  = {log_dir}/mc_$(ClusterId)_$(ProcId).err",
        f"log    = {log_dir}/mc_$(ClusterId).log",
        "arguments = $(evts) $(job_idx) $(p1) $(p2) $(outfile) 4",
        "queue evts, job_idx, p1, p2, outfile from (",
    ]
    for j in pending:
        lines.append(f"  {j['events']}, {j['job_index']}, {j['premix_lfn']}, {j['fallback_lfn']}, {j['output_file']}")
    lines.append(")")
    sub_path.write_text("\n".join(lines) + "\n")

    if not args.yes:
        print(f"Dry-run mode ({len(pending)} jobs). Pass --yes to submit.")
        return 0
    subprocess.run(["condor_submit", str(sub_path)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
