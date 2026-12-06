#!/usr/bin/env python3
"""Plan and submit resumable Phase-2 MC single-pass RECO + DeepMuonRecoNtuplizer HTCondor jobs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

from studies.config import load_yaml_config
from studies.paths import ROOT

EVENTS_PER_FILE = 1000
CHUNK_SIZE = 200


def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def fetch_das_files(dataset: str, cache_json: Path) -> list[str]:
    if cache_json.is_file():
        data = json.loads(cache_json.read_text())
    else:
        res = run(["/cvmfs/cms.cern.ch/common/dasgoclient", "-json", "-query", f"file dataset={dataset}"])
        if res.returncode != 0:
            die(f"dasgoclient failed:\n{res.stdout}")
        data = json.loads(res.stdout)
        cache_json.write_text(json.dumps(data))

    files = sorted({
        entry["name"]
        for row in data
        for entry in row.get("file", [])
        if int(entry.get("nevents", 0)) == EVENTS_PER_FILE
    })
    if not files:
        die(f"No {EVENTS_PER_FILE}-event files returned by DAS for {dataset}")
    return files


def build_manifest(
    dataset: str,
    all_files: list[str],
    splits: dict[str, int],
    seed: int,
    manifest_path: Path,
) -> dict:
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text())

    shuffled = list(all_files)
    random.Random(seed).shuffle(shuffled)

    manifest = {
        "dataset": dataset,
        "seed": seed,
        "events_per_file": EVENTS_PER_FILE,
        "chunk_size": CHUNK_SIZE,
        "splits": {},
        "jobs": [],
    }
    pos = 0
    for sp in ("train", "val", "test"):
        target_files = int(splits[sp]) // EVENTS_PER_FILE
        flist = shuffled[pos : pos + target_files]
        pos += target_files
        manifest["splits"][sp] = {
            "n_files": target_files,
            "n_events": target_files * EVENTS_PER_FILE,
            "files": flist,
        }
        for file_idx, lfn in enumerate(flist):
            for chunk_idx, skip in enumerate(range(0, EVENTS_PER_FILE, CHUNK_SIZE)):
                manifest["jobs"].append({
                    "split": sp,
                    "file_idx": file_idx,
                    "chunk_idx": chunk_idx,
                    "events": CHUNK_SIZE,
                    "skip_events": skip,
                    "input_lfn": lfn,
                    "output_file": f"{sp}_f{file_idx:03d}_c{chunk_idx}.root",
                })

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def active_outputs_in_condor(batch_name: str) -> set[str]:
    res = run(["condor_q", "-constraint", f'JobBatchName == "{batch_name}"', "-af", "Args"])
    if res.returncode != 0:
        return set()
    return {ln.strip().split()[3] for ln in res.stdout.splitlines() if len(ln.strip().split()) >= 4}


def find_proxy() -> Path:
    res = run(["voms-proxy-info", "-path"])
    if res.returncode != 0:
        die("No VOMS proxy found; run `voms-proxy-init --voms cms --valid 192:00`")
    return Path(res.stdout.strip())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-name", default="phase2-mc-sample")
    ap.add_argument("--das-cache", type=Path, default=Path("/tmp/phase2_das_files.json"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--memory", default="12000MB")
    ap.add_argument("--flavour", default="workday")
    ap.add_argument("--max-materialize", type=int, default=120)
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml_config(dataset="phase2-mc")
    ds = cfg["dataset"]
    cmssw_base = Path(cfg["site"]["cmssw"]["work_dir"]) / ds["cmssw"]["version"]
    eos_root = Path(cfg["site"]["storage"]["output_root"]) / "02_dataset" / ds["tag"]
    chunks_dir = eos_root / "chunks"
    manifest_path = eos_root / "manifest_249k.json"
    condor_dir = Path(__file__).resolve().parent

    all_files = fetch_das_files(ds["cmssw"]["das_dataset"], args.das_cache)
    manifest = build_manifest(ds["cmssw"]["das_dataset"], all_files, ds["split"], int(ds["split"]["seed"]), manifest_path)
    active = active_outputs_in_condor(args.batch_name)

    complete, in_flight, to_submit = [], [], []
    for job in manifest["jobs"]:
        out_path = chunks_dir / job["output_file"]
        if out_path.is_file() and out_path.stat().st_size >= 1_000_000:
            complete.append(job)
        elif job["output_file"] in active:
            in_flight.append(job)
        else:
            to_submit.append(job)

    print(f"manifest : {manifest_path}")
    print("splits   : " + ", ".join(f"{k}={v['n_events']:,} ({v['n_files']} files)" for k, v in manifest["splits"].items()))
    print(f"status   : {len(complete)} complete, {len(in_flight)} in Condor, {len(to_submit)} to submit (total {len(manifest['jobs'])})")
    if not to_submit:
        return 0

    log_dir = ROOT / "logs" / args.batch_name
    log_dir.mkdir(parents=True, exist_ok=True)
    job_list = log_dir / "jobs.tsv"
    job_list.write_text(
        "\n".join(f"{j['events']} {j['skip_events']} {j['input_lfn']} {j['output_file']}" for j in to_submit) + "\n"
    )
    if not args.yes:
        print(f"Dry-run mode ({len(to_submit)} jobs). Pass --yes to submit.")
        return 0

    persistent_proxy = log_dir / "x509up"
    shutil.copy2(find_proxy(), persistent_proxy)
    persistent_proxy.chmod(0o600)

    cmd = [
        "condor_submit",
        "-batch-name", args.batch_name,
        f"condor_dir={condor_dir}",
        f"cmssw_base={cmssw_base}",
        f"job_list={job_list}",
        f"log_root={log_dir}",
        f"proxy={persistent_proxy}",
        f"output_destination=root://eosuser.cern.ch/{chunks_dir}/",
        f"threads={args.threads}",
        f"memory={args.memory}",
        f"flavour={args.flavour}",
        f"max_materialize={args.max_materialize}",
        str(condor_dir / "submit_phase2.sub"),
    ]
    res = run(cmd)
    print(res.stdout, end="")
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
