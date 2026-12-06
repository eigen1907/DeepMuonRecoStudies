#!/usr/bin/env python3
"""Plan and submit resumable Run-3 Data AOD DeepMuonRecoNtuplizer HTCondor jobs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from studies.config import load_yaml_config
from studies.paths import ROOT

CHUNK_SIZE = 1000


def find_proxy() -> Path:
    res = subprocess.run(["voms-proxy-info", "-path"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        raise SystemExit("No VOMS proxy found; run `voms-proxy-init --voms cms --valid 192:00`")
    return Path(res.stdout.strip())


def query_file_events(lfn: str, proxy: Path) -> int:
    env = {**os.environ, "X509_USER_PROXY": str(proxy)}
    out = subprocess.check_output(["dasgoclient", "-json", "-query", f"file={lfn}"], env=env, text=True)
    for rec in json.loads(out):
        for fobj in rec.get("file", []):
            if "nevents" in fobj:
                return int(fobj["nevents"])
    raise RuntimeError(f"Could not find nevents in DAS for {lfn}")


def load_or_build_manifest(input_list: Path, out_root: Path, splits: list[tuple[str, int]], proxy: Path) -> dict:
    mpath = out_root / "manifest_249k.json"
    if mpath.is_file():
        return json.loads(mpath.read_text())

    lfns = [
        line.split("#", 1)[0].strip()
        for line in input_list.read_text().splitlines()
        if line.split("#", 1)[0].strip()
    ]
    chunks_by_file = []
    for lfn in lfns:
        nev = query_file_events(lfn, proxy)
        chunks_by_file.append([(min(CHUNK_SIZE, nev - sk), sk, lfn) for sk in range(0, nev, CHUNK_SIZE)])

    flat_chunks = [
        fchunks[ci]
        for ci in range(max(len(c) for c in chunks_by_file))
        for fchunks in chunks_by_file
        if ci < len(fchunks)
    ]

    jobs, idx = [], 0
    for sp_name, sp_evts in splits:
        got, sp_idx = 0, 0
        while got < sp_evts:
            ev, sk, lfn = flat_chunks[idx]
            idx += 1
            take = min(ev, sp_evts - got)
            jobs.append({"split": sp_name, "events": take, "skip": sk, "lfn": lfn, "output_file": f"{sp_name}_c{sp_idx:03d}.root"})
            got += take
            sp_idx += 1

    manifest = {"dataset": "run3-data", "total_events": sum(n for _, n in splits), "splits": dict(splits), "jobs": jobs}
    out_root.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-materialize", type=int, default=100)
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml_config(dataset="run3-data")
    ds = cfg["dataset"]
    cmssw_base = Path(cfg["site"]["cmssw"]["work_dir"]) / ds["cmssw"]["version"]
    out_root = Path(cfg["site"]["storage"]["output_root"]) / "02_dataset" / ds["tag"]
    chunks_dir = out_root / "chunks"
    log_dir = ROOT / "logs" / "run3-data-sample"
    condor_dir = Path(__file__).resolve().parent
    chunks_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    proxy = find_proxy()
    splits = [(sp, int(ds["split"][sp])) for sp in ("train", "val", "test")]
    manifest = load_or_build_manifest(Path(ds["cmssw"]["input_list"]), out_root, splits, proxy)

    pending = [j for j in manifest["jobs"] if not (chunks_dir / j["output_file"]).is_file()]
    print(f"Run-3 Data: {len(manifest['jobs']) - len(pending)}/{len(manifest['jobs'])} done, {len(pending)} pending")
    if not pending:
        return 0

    persistent_proxy = log_dir / "x509up"
    shutil.copy2(proxy, persistent_proxy)
    persistent_proxy.chmod(0o600)

    sub_path = log_dir / "run3_data.sub"
    lines = [
        "universe = vanilla",
        f"executable = {condor_dir / 'run_data.sh'}",
        f'environment = "DMR_CMSSW_BASE={cmssw_base}"',
        "MY.SendCredential = True",
        "use_x509userproxy = true",
        f"x509userproxy = {persistent_proxy}",
        '+JobFlavour = "longlunch"',
        "request_cpus = 2",
        "request_memory = 6GB",
        "request_disk = 2GB",
        "max_retries = 2",
        f"max_materialize = {args.max_materialize}",
        "should_transfer_files = YES",
        "when_to_transfer_output = ON_EXIT",
        "transfer_output_files = $(outfile)",
        f"output_destination = root://eosuser.cern.ch/{chunks_dir}",
        "MY.XRDCP_CREATE_DIR = True",
        'JobBatchName = "run3-data-sample"',
        f"output = {log_dir}/data_$(ClusterId)_$(ProcId).out",
        f"error  = {log_dir}/data_$(ClusterId)_$(ProcId).err",
        f"log    = {log_dir}/data_$(ClusterId).log",
        "arguments = $(evts) $(skip) $(lfn) $(outfile) 2",
        "queue evts, skip, lfn, outfile from (",
    ]
    for j in pending:
        lines.append(f"  {j['events']}, {j['skip']}, {j['lfn']}, {j['output_file']}")
    lines.append(")")
    sub_path.write_text("\n".join(lines) + "\n")

    if not args.yes:
        print(f"Dry-run mode ({len(pending)} jobs). Pass --yes to submit.")
        return 0
    subprocess.run(["condor_submit", str(sub_path)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
