"""HDF5 streaming helpers for Flat CSR (and legacy vlen) evaluation & EOS staging."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import h5py
import numpy as np


BRANCHES = {
    "target": "track_is_trk_muon",
    "truth": "track_is_matched_muon",
    "pt": "track_pt",
    "eta": "track_eta",
}

_EOS_PATH_RE = re.compile(r"^/eos/(?:home-|user/)([a-z0-9])/(.+)$")


def is_csr_h5(handle: h5py.File) -> bool:
    """Return True if an open HDF5 file uses Flat CSR layout (`track_offsets`)."""
    return "track_offsets" in handle


def h5_num_events(handle: h5py.File) -> int:
    """Return total number of events in either Flat CSR or legacy vlen HDF5."""
    if is_csr_h5(handle):
        return int(len(handle["track_offsets"]) - 1)
    if "track_is_good_track" in handle:
        return int(len(handle["track_is_good_track"]))
    return int(len(next(iter(handle.values()))))


def iter_scored_chunks(data_path: str | Path, score_path: str | Path, chunk_events: int = 64):
    """Yield flat selected-track arrays plus per-event lengths (supports Flat CSR & legacy vlen)."""
    with h5py.File(data_path, "r") as data, h5py.File(score_path, "r") as prediction:
        branches = {name: data[key] for name, key in BRANCHES.items()}
        csr_data = is_csr_h5(data)
        csr_score = "score_offsets" in prediction
        total = int(len(prediction["score_offsets"]) - 1) if csr_score else len(prediction["score"])
        step = max(chunk_events, 512) if csr_data else chunk_events

        for start in range(0, total, step):
            stop = min(start + step, total)
            if csr_score:
                so = np.asarray(prediction["score_offsets"][start : stop + 1], dtype=np.int64)
                s0, s1 = int(so[0]), int(so[-1])
                flat_scores = np.asarray(prediction["score"][s0:s1], dtype=np.float32)
                lengths = np.diff(so)
            else:
                scores = prediction["score"][start:stop]
                lengths = np.array([len(s) for s in scores], dtype=np.int64)
                flat_scores = np.concatenate(scores) if len(scores) else np.empty(0, dtype=np.float32)

            if csr_data:
                offs = np.asarray(data["track_offsets"][start : stop + 1], dtype=np.int64)
                t0, t1 = int(offs[0]), int(offs[-1])
                if "track_is_good_track" in data:
                    mask = np.asarray(data["track_is_good_track"][t0:t1], dtype=bool)
                else:
                    mask = np.ones(t1 - t0, dtype=bool)
                all_good = bool(mask.all())
                if all_good:
                    expected_lens = np.diff(offs)
                else:
                    csum = np.empty(mask.size + 1, dtype=np.int64)
                    csum[0] = 0
                    np.cumsum(mask, dtype=np.int64, out=csum[1:])
                    expected_lens = np.diff(csum[offs - t0])
                if not np.array_equal(lengths, expected_lens):
                    bad = int(np.flatnonzero(lengths != expected_lens)[0])
                    raise ValueError(
                        f"Event {start + bad}: score count ({lengths[bad]}) differs from good tracks ({expected_lens[bad]})"
                    )
                chunk: dict = {}
                for name, branch in branches.items():
                    arr = np.asarray(branch[t0:t1])
                    chunk[name] = arr if all_good else arr[mask]
                chunk["score"] = flat_scores
                chunk["lengths"] = lengths
            else:
                masks = data["track_is_good_track"][start:stop]
                values = {name: branch[start:stop] for name, branch in branches.items()}
                selected = {name: [] for name in BRANCHES}
                for i, raw_mask in enumerate(masks):
                    mask = np.asarray(raw_mask, dtype=bool)
                    if lengths[i] != mask.sum():
                        raise ValueError(f"Event {start + i}: score count differs from good tracks")
                    for name, block in values.items():
                        selected[name].append(block[i][mask])
                chunk = {name: np.concatenate(parts) for name, parts in selected.items()}
                chunk["score"] = flat_scores
                chunk["lengths"] = lengths

            chunk["target"] = chunk["target"].astype(bool)
            chunk["truth"] = None if np.all(chunk["truth"] == -1) else chunk["truth"].astype(bool)
            yield chunk


def to_eos_spec(path: Path) -> tuple[str, str] | None:
    """Map an EOS FUSE path (`/eos/user/<x>/...` or `/eos/home-<x>/...`) to `(mgm_url, canonical_path)`."""
    resolved = path.parent.resolve() / path.name
    match = _EOS_PATH_RE.match(str(resolved))
    if not match:
        return None
    initial, rest = match.group(1), match.group(2)
    return f"root://eoshome-{initial}.cern.ch", f"/eos/user/{initial}/{rest}"


def copy_large(src: Path, dst: Path, buf_bytes: int = 16 * 1024 * 1024) -> None:
    """Copy a large file via XRootD (`xrdcp -f -s`) across EOS boundaries, else buffered I/O."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    xrdcp = shutil.which("xrdcp")
    src_eos = to_eos_spec(src)
    dst_eos = to_eos_spec(dst)
    if xrdcp and (src_eos is not None) != (dst_eos is not None):
        src_arg = f"{src_eos[0]}/{src_eos[1]}" if src_eos else str(src)
        dst_arg = f"{dst_eos[0]}/{dst_eos[1]}" if dst_eos else str(dst)
        result = subprocess.run([xrdcp, "-f", "-s", src_arg, dst_arg], capture_output=True, text=True)
        if result.returncode == 0:
            return
        raise RuntimeError(f"xrdcp failed ({result.returncode}): {result.stderr.strip()}")
    with src.open("rb") as f_in, dst.open("wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=buf_bytes)


def atomic_replace(src: Path, dst: Path) -> None:
    """Atomically replace `dst` with `src`, using direct EOS MGM `mv` when on EOS."""
    src_eos = to_eos_spec(src)
    dst_eos = to_eos_spec(dst)
    eos_bin = shutil.which("eos")
    if eos_bin and src_eos and dst_eos and src_eos[0] == dst_eos[0]:
        env = {**os.environ, "EOS_MGM_URL": src_eos[0]}
        res = subprocess.run([eos_bin, "mv", src_eos[1], dst_eos[1]], env=env, capture_output=True, text=True)
        if res.returncode == 0:
            return
        subprocess.run([eos_bin, "rm", dst_eos[1]], env=env, capture_output=True, text=True, check=False)
        res = subprocess.run([eos_bin, "mv", src_eos[1], dst_eos[1]], env=env, capture_output=True, text=True)
        if res.returncode == 0:
            return
    src.replace(dst)


def upload_atomic(local_src: Path, dst: Path) -> None:
    """Upload a local file to `dst` via a hidden partial file, then atomically replace `dst`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.with_name(f".{dst.name}.uploading")
    partial.unlink(missing_ok=True)
    copy_large(local_src, partial)
    atomic_replace(partial, dst)


def stage_h5_to_local(path: str | Path, cache_dir: Path | None, verbose: bool = True) -> Path:
    """Copy an EOS H5 file into local NVMe cache (reusing when size and mtime match)."""
    src = Path(path).resolve()
    if cache_dir is None:
        return src
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"{src.parent.name}__{src.name}"
    src_stat = src.stat()
    if dst.is_file():
        dst_stat = dst.stat()
        if dst_stat.st_size == src_stat.st_size and int(dst_stat.st_mtime) == int(src_stat.st_mtime):
            if verbose:
                print(f"Using cached local H5: {dst}", flush=True)
            return dst
    tmp = dst.with_suffix(".partial.h5")
    tmp.unlink(missing_ok=True)
    t0 = time.monotonic()
    if verbose:
        print(f"Staging {src} ({src_stat.st_size / 1e9:.2f} GB) -> {dst} ...", flush=True)
    copy_large(src, tmp)
    tmp.replace(dst)
    os.utime(dst, (src_stat.st_atime, src_stat.st_mtime))
    if verbose:
        dt = time.monotonic() - t0
        print(f"Staged in {dt:.1f}s ({(src_stat.st_size / 1e6) / max(dt, 1e-3):.0f} MB/s)", flush=True)
    return dst
