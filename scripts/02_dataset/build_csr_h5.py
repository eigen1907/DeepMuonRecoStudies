#!/usr/bin/env python3
"""Stage 02: Convert DeepMuonRecoNtuplizer ROOT file(s) into canonical Flat CSR HDF5 (`lzf`).

Supports two modes:
  1. Direct mode:  --inputs a.root b.root --output split.h5
  2. Manifest mode (HTCondor chunks):
       --dir output/02_dataset/phase2-mc --manifest manifest_249k.json --splits train val test

Canonical Flat CSR v2 naming applied during conversion:
  - prop_*            -> track_prop_*          (shape [N_trk, 10])
  - match_*           -> track_muon_match_*    (with track_muon_match_offsets)
  - track_outer_x/y/z -> track_outer_vx/vy/vz  (matching track_px/py/pz, track_vx/vy/vz)
  - evt_run/lumi/evt  -> event_run, event_lumi, event_number (drops evt_n_*_tracks)
  - ensures `track_is_good_track` is present
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import uproot

from studies.h5_io import upload_atomic

N_SURFACES = 10
SURFACE_NAMES = [
    "MB1_R433.6", "MB2_R515.6", "MB3_R623.5", "MB4_R727.3",
    "ME0_Z538.8", "ME11_Z602.0", "ME12_Z695.2",
    "ME2_Z828.0", "ME3_Z935.0", "ME4_Z1025.0",
]

TREE_CANDIDATES = ("deepMuonRecoNtuplizer/tree", "propagatorNtuplizer/tree")
DROP_ROOT_BRANCHES = {"evt_n_all_tracks", "evt_n_good_tracks", "event_n_tracks", "event_n_good_tracks"}

EXACT_RENAME = {
    "evt_run": "event_run",
    "evt_lumi": "event_lumi",
    "evt_event": "event_number",
    "track_outer_x": "track_outer_vx",
    "track_outer_y": "track_outer_vy",
    "track_outer_z": "track_outer_vz",
    "track_outer_px": "track_outer_px",
    "track_outer_py": "track_outer_py",
    "track_outer_pz": "track_outer_pz",
    "prop_x": "track_prop_vx",
    "prop_y": "track_prop_vy",
    "prop_z": "track_prop_vz",
}

COLLECTION_REF_KEYS = {
    "track": "track_pt",
    "dt_seg": "dt_seg_rawid",
    "csc_seg": "csc_seg_rawid",
    "gem_seg": "gem_seg_rawid",
    "rpc_hit": "rpc_hit_rawid",
    "gem_hit": "gem_hit_rawid",
    "track_muon_match": "track_muon_match_trk_idx",
    "tp": "tp_pt",
}


def canonical_name(raw_key: str) -> str | None:
    if raw_key in DROP_ROOT_BRANCHES:
        return None
    if raw_key in EXACT_RENAME:
        return EXACT_RENAME[raw_key]
    if raw_key.startswith("prop_"):
        return "track_" + raw_key
    if raw_key.startswith("match_"):
        return "track_muon_" + raw_key
    return raw_key


def open_ntuple_tree(rf: uproot.ReadOnlyDirectory):
    for key in TREE_CANDIDATES:
        if key in rf:
            return rf[key]
    raise KeyError(f"None of {TREE_CANDIDATES} found in ROOT file (keys={list(rf.keys())[:10]})")


def _check_one_chunk(job: dict, chunks_dir: Path) -> tuple[str, Path | None, str | None, str | None]:
    sp = job["split"]
    p = chunks_dir / job["output_file"]
    if not p.is_file():
        return sp, None, p.name, None
    try:
        with uproot.open(p) as rf:
            n = open_ntuple_tree(rf).num_entries
        if n != int(job["events"]):
            return sp, None, None, f"{p.name}: entries={n} != {job['events']}"
    except Exception as exc:
        return sp, None, None, f"{p.name}: {exc}"
    return sp, p, None, None


def verify_chunks(manifest: dict, chunks_dir: Path, splits: list[str], workers: int = 8) -> dict[str, list[Path]]:
    by_split: dict[str, list[Path]] = {s: [] for s in splits}
    missing, bad = [], []
    wanted = [j for j in manifest["jobs"] if j["split"] in by_split]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sp, p, miss, err in pool.map(lambda j: _check_one_chunk(j, chunks_dir), wanted):
            if miss is not None:
                missing.append(miss)
            elif err is not None:
                bad.append(err)
            elif p is not None:
                by_split[sp].append(p)

    for sp in splits:
        expected = sum(1 for j in manifest["jobs"] if j["split"] == sp)
        print(f"  split={sp:5s}: {len(by_split[sp]):3d}/{expected:3d} verified chunks", flush=True)
    if missing:
        print(f"MISSING {len(missing)} chunks (first 10): {missing[:10]}", file=sys.stderr)
    if bad:
        print(f"INVALID {len(bad)} chunks (first 10): {bad[:10]}", file=sys.stderr)
    if missing or bad:
        raise SystemExit(1)
    return by_split


def read_chunk_canonical(cpath: Path) -> dict[str, np.ndarray]:
    with uproot.open(cpath) as rf:
        raw_arrs = open_ntuple_tree(rf).arrays(library="np")
    arrs: dict[str, np.ndarray] = {}
    for rk, rv in raw_arrs.items():
        ck = canonical_name(rk)
        if ck is not None:
            arrs[ck] = rv
    return arrs


def _append_1d(dset: h5py.Dataset, arr: np.ndarray) -> None:
    if arr.shape[0] == 0:
        return
    old = dset.shape[0]
    dset.resize(old + arr.shape[0], axis=0)
    dset[old:] = arr


def build_split_h5(
    split_name: str,
    chunk_paths: list[Path],
    out_path: Path,
    work_dir: Path | None,
    compression: str | None,
    compression_opts: int | None,
    prefetch: int = 6,
) -> dict:
    t0 = time.perf_counter()
    target = (work_dir / out_path.name) if work_dir else out_path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_target = target.with_suffix(".h5.tmp")
    tmp_target.unlink(missing_ok=True)

    comp_kw: dict = {}
    if compression is not None:
        comp_kw["compression"] = compression
        if compression_opts is not None:
            comp_kw["compression_opts"] = compression_opts
        comp_kw["shuffle"] = True

    total_events = 0
    total_tracks = 0
    cum_offsets: dict[str, int] = {g: 0 for g in COLLECTION_REF_KEYS}

    with h5py.File(tmp_target, "w") as hf:
        hf.attrs["format"] = "flat_csr_v2"
        hf.attrs["split"] = split_name
        hf.attrs["n_surfaces"] = N_SURFACES
        hf.attrs["surface_names"] = json.dumps(SURFACE_NAMES)
        hf.attrs["compression"] = compression or "none"

        initialized = False
        dsets: dict[str, h5py.Dataset] = {}
        offset_dsets: dict[str, h5py.Dataset] = {}

        with ThreadPoolExecutor(max_workers=prefetch) as pool:
            pending = deque()
            next_submit = 0
            while next_submit < min(prefetch, len(chunk_paths)):
                pending.append(pool.submit(read_chunk_canonical, chunk_paths[next_submit]))
                next_submit += 1

            for idx in range(1, len(chunk_paths) + 1):
                arrs = pending.popleft().result()
                if next_submit < len(chunk_paths):
                    pending.append(pool.submit(read_chunk_canonical, chunk_paths[next_submit]))
                    next_submit += 1

                n_evt = len(arrs["event_number"])
                total_events += n_evt
                has_good_branch = "track_is_good_track" in arrs

                if not initialized:
                    for g, ref_key in COLLECTION_REF_KEYS.items():
                        if ref_key in arrs:
                            od = hf.create_dataset(
                                f"{g}_offsets", shape=(1,), maxshape=(None,), chunks=(4096,), dtype=np.int64
                            )
                            od[0] = 0
                            offset_dsets[g] = od

                    for k, v in arrs.items():
                        if k.startswith("event_"):
                            a = np.asarray(v)
                            dsets[k] = hf.create_dataset(
                                k, shape=(0,), maxshape=(None,), chunks=(4096,), dtype=a.dtype
                            )
                        else:
                            sample = next((np.asarray(x) for x in v if len(x) > 0), np.array([], dtype=np.float32))
                            if k.startswith("track_prop_"):
                                dsets[k] = hf.create_dataset(
                                    k,
                                    shape=(0, N_SURFACES),
                                    maxshape=(None, N_SURFACES),
                                    chunks=(16384, N_SURFACES),
                                    dtype=sample.dtype,
                                    **comp_kw,
                                )
                            else:
                                chunk_len = 65536 if (k.startswith("track_") and not k.startswith("track_muon_match_")) else 8192
                                dsets[k] = hf.create_dataset(
                                    k,
                                    shape=(0,),
                                    maxshape=(None,),
                                    chunks=(chunk_len,),
                                    dtype=sample.dtype,
                                    **comp_kw,
                                )

                    if not has_good_branch:
                        dsets["track_is_good_track"] = hf.create_dataset(
                            "track_is_good_track",
                            shape=(0,),
                            maxshape=(None,),
                            chunks=(65536,),
                            dtype=np.int32,
                            **comp_kw,
                        )
                    initialized = True

                chunk_n_trks = 0
                for g, ref_key in COLLECTION_REF_KEYS.items():
                    if g not in offset_dsets:
                        continue
                    lens = np.array([len(x) for x in arrs[ref_key]], dtype=np.int64)
                    offs = cum_offsets[g] + np.cumsum(lens, dtype=np.int64)
                    cum_offsets[g] = int(offs[-1])
                    _append_1d(offset_dsets[g], offs)
                    if g == "track":
                        chunk_n_trks = int(lens.sum())
                        total_tracks = cum_offsets[g]

                for k, v in arrs.items():
                    if k.startswith("event_"):
                        _append_1d(dsets[k], np.asarray(v))
                        continue
                    non_empty = [np.asarray(x) for x in v if len(x) > 0]
                    if not non_empty:
                        continue
                    flat = np.concatenate(non_empty)
                    if k.startswith("track_prop_"):
                        flat = flat.reshape(-1, N_SURFACES)
                    _append_1d(dsets[k], flat)

                if not has_good_branch and chunk_n_trks > 0:
                    _append_1d(dsets["track_is_good_track"], np.ones(chunk_n_trks, dtype=np.int32))

                if idx % 20 == 0 or idx == len(chunk_paths):
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  [{split_name}] {idx:3d}/{len(chunk_paths)} chunks | "
                        f"{total_events:,} evts | {total_tracks:,} tracks | {elapsed:.1f}s",
                        flush=True,
                    )

    tmp_target.rename(target)
    if target != out_path:
        upload_atomic(target, out_path)
        target.unlink()

    size_bytes = out_path.stat().st_size
    elapsed = time.perf_counter() - t0
    print(
        f"DONE {out_path}: {total_events:,} evts, {total_tracks:,} tracks, "
        f"{size_bytes / 1024**3:.2f} GB in {elapsed:.1f}s",
        flush=True,
    )
    return {
        "file": out_path.name,
        "events": total_events,
        "tracks": total_tracks,
        "size_bytes": size_bytes,
        "chunks": len(chunk_paths),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # Direct ROOT -> single HDF5 mode
    ap.add_argument("--inputs", nargs="+", type=Path, default=None, help="Direct input ROOT file(s)")
    ap.add_argument("--output", type=Path, default=None, help="Output .h5 path (required with --inputs)")
    ap.add_argument("--split-name", default="custom", help="Split attribute for --inputs mode")
    # Manifest-based train/val/test split mode
    ap.add_argument("--dir", type=Path, default=None, help="Dataset dir containing chunks/ and manifest JSON")
    ap.add_argument("--manifest", type=Path, default=None, help="Explicit manifest JSON path")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output dir for train/val/test.h5 (default: --dir)")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    # Common options
    ap.add_argument("--compression", choices=("none", "lzf", "gzip"), default="lzf")
    ap.add_argument("--gzip-level", type=int, default=4)
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/dmr_csr_h5_build"))
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    comp = None if args.compression == "none" else args.compression
    comp_opts = args.gzip_level if comp == "gzip" else None

    if args.inputs:
        if args.output is None:
            ap.error("--output is required when using --inputs")
        if args.output.is_file() and not args.force:
            print(f"SKIP {args.output} (already exists; pass --force to overwrite)")
            return 0
        build_split_h5(args.split_name, args.inputs, args.output, args.work_dir, comp, comp_opts)
        return 0

    if args.dir is None:
        ap.error("Specify either --inputs ... --output ... OR --dir <dataset_dir>")

    manifest_path = args.manifest or (args.dir / "manifest_249k.json")
    manifest = json.loads(manifest_path.read_text())
    chunks_dir = args.dir / "chunks"

    print(f"Verifying chunks in {chunks_dir}...", flush=True)
    by_split = verify_chunks(manifest, chunks_dir, args.splits)
    if args.verify_only:
        print("All requested splits verified OK.")
        return 0

    out_dir = args.out_dir or args.dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp in args.splits:
        out_path = out_dir / f"{sp}.h5"
        if out_path.is_file() and not args.force:
            print(f"SKIP {out_path} (already exists; pass --force to overwrite)")
            continue
        build_split_h5(sp, by_split[sp], out_path, args.work_dir, comp, comp_opts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
