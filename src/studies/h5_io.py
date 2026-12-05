"""HDF5 streaming helpers for scored evaluation and chunk validation/merging."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Iterable

import h5py
import numpy as np


BRANCHES = {
    "target": "track_is_trk_muon",
    "truth": "track_is_matched_muon",
    "pt": "track_pt",
    "eta": "track_eta",
}


def iter_scored_chunks(data_path: str | Path, score_path: str | Path, chunk_events: int = 64):
    """Yield flat selected-track arrays plus their per-event lengths."""
    with h5py.File(data_path, "r") as data, h5py.File(score_path, "r") as prediction:
        branches = {name: data[key] for name, key in BRANCHES.items()}
        total = len(prediction["score"])
        for start in range(0, total, chunk_events):
            stop = min(start + chunk_events, total)
            masks = data["track_is_good_track"][start:stop]
            scores = prediction["score"][start:stop]
            values = {name: branch[start:stop] for name, branch in branches.items()}
            selected = {name: [] for name in BRANCHES}
            for i, (raw_mask, score) in enumerate(zip(masks, scores)):
                mask = np.asarray(raw_mask, dtype=bool)
                if len(score) != mask.sum():
                    raise ValueError(f"Event {start + i}: score count differs from good tracks")
                for name, block in values.items():
                    selected[name].append(block[i][mask])

            chunk = {name: np.concatenate(parts) for name, parts in selected.items()}
            chunk["score"] = np.concatenate(scores)
            chunk["lengths"] = np.array([len(score) for score in scores])
            chunk["target"] = chunk["target"].astype(bool)
            chunk["truth"] = (
                None if np.all(chunk["truth"] == -1) else chunk["truth"].astype(bool)
            )
            yield chunk


@dataclass(frozen=True)
class H5Summary:
    path: Path
    size_bytes: int
    events: int
    schema: dict[str, tuple[str, tuple[int, ...]]]


def inspect_h5(path: str | Path) -> H5Summary:
    """Validate that an HDF5 file opens cleanly and all datasets share one event count."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing HDF5 file: {file_path}")
    size = file_path.stat().st_size
    if size == 0:
        raise ValueError(f"Empty HDF5 file: {file_path}")

    with h5py.File(file_path, "r") as handle:
        keys = sorted(handle.keys())
        if not keys:
            raise ValueError(f"No datasets found in {file_path}")
        schema: dict[str, tuple[str, tuple[int, ...]]] = {}
        event_count: int | None = None
        for key in keys:
            ds = handle[key]
            if not isinstance(ds, h5py.Dataset):
                raise ValueError(f"Unsupported non-dataset entry '{key}' in {file_path}")
            if ds.ndim < 1:
                raise ValueError(f"Scalar dataset '{key}' cannot be concatenated in {file_path}")
            n = int(ds.shape[0])
            if event_count is None:
                event_count = n
            elif n != event_count:
                raise ValueError(
                    f"Inconsistent length in {file_path}: '{key}' has {n}, expected {event_count}"
                )
            schema[key] = (str(ds.dtype), tuple(ds.shape[1:]))
    assert event_count is not None
    return H5Summary(path=file_path, size_bytes=size, events=event_count, schema=schema)


def verify_compatible(summaries: Iterable[H5Summary]) -> list[H5Summary]:
    """Ensure all chunk summaries share identical dataset keys, dtypes, and trailing shapes."""
    items = list(summaries)
    if not items:
        raise ValueError("No input HDF5 files provided")
    ref = items[0]
    for item in items[1:]:
        if item.schema != ref.schema:
            missing = set(ref.schema) - set(item.schema)
            extra = set(item.schema) - set(ref.schema)
            diff_types = {
                k: (ref.schema[k], item.schema[k])
                for k in set(ref.schema) & set(item.schema)
                if ref.schema[k] != item.schema[k]
            }
            raise ValueError(
                f"Schema mismatch between {ref.path.name} and {item.path.name}: "
                f"missing={sorted(missing)}, extra={sorted(extra)}, diff={diff_types}"
            )
    return items


_EOS_PATH_RE = re.compile(r"^/eos/(?:home-|user/)([a-z0-9])/(.+)$")


def _to_eos_spec(path: Path) -> tuple[str, str] | None:
    """Map an EOS FUSE path (/eos/user/<x>/... or /eos/home-<x>/...) to (mgm_url, canonical_path)."""
    resolved = path.parent.resolve() / path.name
    match = _EOS_PATH_RE.match(str(resolved))
    if not match:
        return None
    initial, rest = match.group(1), match.group(2)
    return f"root://eoshome-{initial}.cern.ch", f"/eos/user/{initial}/{rest}"


def _copy_large(src: Path, dst: Path, buf_bytes: int = 16 * 1024 * 1024) -> None:
    """Copy a large file using XRootD (xrdcp) across EOS boundaries, else buffered I/O."""
    xrdcp = shutil.which("xrdcp")
    src_eos = _to_eos_spec(src)
    dst_eos = _to_eos_spec(dst)
    if xrdcp and (src_eos is not None) != (dst_eos is not None):
        src_arg = f"{src_eos[0]}/{src_eos[1]}" if src_eos else str(src)
        dst_arg = f"{dst_eos[0]}/{dst_eos[1]}" if dst_eos else str(dst)
        cmd = [xrdcp, "-f", "-s", src_arg, dst_arg]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            return
        raise RuntimeError(f"xrdcp failed ({result.returncode}): {result.stderr.strip()}")
    with src.open("rb") as f_in, dst.open("wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=buf_bytes)


def _atomic_replace(src: Path, dst: Path) -> None:
    """Atomically replace dst with src, using direct EOS MGM mv when on EOS."""
    src_eos = _to_eos_spec(src)
    dst_eos = _to_eos_spec(dst)
    eos_bin = shutil.which("eos")
    if eos_bin and src_eos and dst_eos and src_eos[0] == dst_eos[0]:
        env = {**os.environ, "EOS_MGM_URL": src_eos[0]}
        subprocess.run([eos_bin, "rm", dst_eos[1]], env=env, capture_output=True, text=True, check=False)
        res = subprocess.run([eos_bin, "mv", src_eos[1], dst_eos[1]], env=env, capture_output=True, text=True)
        if res.returncode == 0:
            return
    src.replace(dst)


def _inspect_h5_retry(path: Path, retries: int = 6, delay: float = 1.5) -> H5Summary:
    """Inspect an HDF5 file, retrying briefly in case EOS FUSE metadata lags behind xrdcp/eos mv."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            try:
                os.listdir(path.parent)
            except OSError:
                pass
            return inspect_h5(path)
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _stage_chunk_file(src: Path, dst: Path) -> tuple[Path, float]:
    dst.unlink(missing_ok=True)
    t_stage = time.monotonic()
    _copy_large(src, dst)
    return dst, time.monotonic() - t_stage


def merge_h5_files(
    inputs: list[Path],
    output: Path,
    batch_size: int = 1563,
    force: bool = False,
    work_dir: Path | None = None,
    verbose: bool = True,
) -> tuple[H5Summary, list[H5Summary]]:
    """Stream-merge compatible HDF5 chunks into one file atomically.

    When ``work_dir`` is provided (e.g. local NVMe ``/tmp``), input chunks are
    staged via XRootD (``xrdcp`` on EOS) with 1-chunk background prefetch so
    chunk downloads overlap with local NVMe merging, then uploaded back via
    ``xrdcp`` and atomically renamed into place.
    """
    if output.exists() and not force:
        raise FileExistsError(f"Output already exists (pass --force to overwrite): {output}")

    summaries = verify_compatible(inspect_h5(p) for p in inputs)
    total_events = sum(item.events for item in summaries)
    keys = sorted(summaries[0].schema.keys())

    output.parent.mkdir(parents=True, exist_ok=True)
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        local_partial = work_dir / f"{output.stem}.partial{output.suffix}"
    else:
        local_partial = output.with_name(f"{output.stem}.partial{output.suffix}")
    dest_partial = output.with_name(f"{output.stem}.partial{output.suffix}")
    local_partial.unlink(missing_ok=True)
    if dest_partial != local_partial:
        dest_partial.unlink(missing_ok=True)

    staged_files: set[Path] = set()
    t0 = time.monotonic()
    try:
        with h5py.File(local_partial, "w", rdcc_nbytes=64 * 1024 * 1024) as out_f:
            with h5py.File(summaries[0].path, "r") as first_f:
                for attr_k, attr_v in first_f.attrs.items():
                    out_f.attrs[attr_k] = attr_v
                out_f.attrs["merged_from"] = [p.name for p in inputs]
                for key in keys:
                    src = first_f[key]
                    out_f.create_dataset(
                        name=key,
                        shape=(total_events, *src.shape[1:]),
                        maxshape=(None, *src.shape[1:]),
                        dtype=src.dtype,
                        chunks=src.chunks or True,
                        compression=src.compression,
                        compression_opts=src.compression_opts,
                    )

            offset = 0
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending: Future[tuple[Path, float]] | None = None
                if work_dir is not None:
                    first_dst = work_dir / f".stage_{summaries[0].path.name}"
                    staged_files.add(first_dst)
                    pending = pool.submit(_stage_chunk_file, summaries[0].path, first_dst)

                for idx, item in enumerate(summaries, 1):
                    t_chunk = time.monotonic()
                    staged_input: Path | None = None
                    if work_dir is not None:
                        assert pending is not None
                        staged_input, dt_s = pending.result()
                        if verbose:
                            print(
                                f"  [{idx}/{len(summaries)}] staged {item.path.name} "
                                f"({item.size_bytes / 1e9:.2f} GB) in {dt_s:.1f}s "
                                f"({(item.size_bytes / 1e6) / max(dt_s, 1e-3):.0f} MB/s)",
                                flush=True,
                            )
                        # Prefetch the next chunk in the background while merging this one locally.
                        if idx < len(summaries):
                            nxt = summaries[idx]
                            nxt_dst = work_dir / f".stage_{nxt.path.name}"
                            staged_files.add(nxt_dst)
                            pending = pool.submit(_stage_chunk_file, nxt.path, nxt_dst)
                        else:
                            pending = None
                        src_path = staged_input
                    else:
                        src_path = item.path

                    try:
                        t_merge = time.monotonic()
                        with h5py.File(src_path, "r", rdcc_nbytes=64 * 1024 * 1024) as src_f:
                            n = item.events
                            # Copy one dataset (branch) at a time for sequential I/O within each chunk.
                            for key in keys:
                                src_ds = src_f[key]
                                dst_ds = out_f[key]
                                for start in range(0, n, batch_size):
                                    stop = min(start + batch_size, n)
                                    dst_slice = slice(offset + start, offset + stop)
                                    block = src_ds[start:stop]
                                    try:
                                        dst_ds[dst_slice] = block
                                    except TypeError:
                                        for i in range(stop - start):
                                            dst_ds[offset + start + i] = block[i]
                    finally:
                        if staged_input is not None:
                            staged_input.unlink(missing_ok=True)
                            staged_files.discard(staged_input)

                    offset += item.events
                    if verbose:
                        dt_m = time.monotonic() - t_merge
                        dt_tot = time.monotonic() - t_chunk
                        rate = (item.size_bytes / 1e6) / max(dt_m, 1e-3)
                        print(
                            f"  [{idx}/{len(summaries)}] merged {item.path.name} "
                            f"({item.events:,} events) in {dt_m:.1f}s ({rate:.0f} MB/s local; {dt_tot:.1f}s wait+merge)",
                            flush=True,
                        )

        merged_summary = inspect_h5(local_partial)
        if merged_summary.events != total_events:
            raise RuntimeError(
                f"Merged event count mismatch: got {merged_summary.events}, expected {total_events}"
            )

        if local_partial != dest_partial:
            t_cp = time.monotonic()
            if verbose:
                print(
                    f"  Uploading {local_partial.stat().st_size / 1e9:.2f} GB "
                    f"from {local_partial.parent} -> {output} ...",
                    flush=True,
                )
            _copy_large(local_partial, dest_partial)
            _atomic_replace(dest_partial, output)
            local_partial.unlink(missing_ok=True)
            if verbose:
                dt_cp = time.monotonic() - t_cp
                rate = (merged_summary.size_bytes / 1e6) / max(dt_cp, 1e-3)
                print(f"  Upload complete in {dt_cp:.1f}s ({rate:.0f} MB/s)", flush=True)
        else:
            _atomic_replace(local_partial, output)
    except Exception:
        for f in list(staged_files):
            f.unlink(missing_ok=True)
        local_partial.unlink(missing_ok=True)
        if dest_partial != local_partial:
            dest_partial.unlink(missing_ok=True)
        raise

    final_summary = _inspect_h5_retry(output)
    if verbose:
        print(f"  Verified {output.name}: {final_summary.events:,} events in {time.monotonic() - t0:.1f}s total", flush=True)
    return final_summary, summaries


def stage_h5_to_local(path: str | Path, cache_dir: Path | None, verbose: bool = True) -> Path:
    """Sequentially copy an EOS H5 file into local NVMe cache to avoid slow FUSE vlen seeks.

    Reuses an existing cached copy when file size and mtime match. Returns ``path``
    unchanged if ``cache_dir`` is None.
    """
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
    _copy_large(src, tmp)
    tmp.replace(dst)
    os.utime(dst, (src_stat.st_atime, src_stat.st_mtime))
    if verbose:
        dt = time.monotonic() - t0
        print(f"Staged in {dt:.1f}s ({(src_stat.st_size / 1e6) / max(dt, 1e-3):.0f} MB/s)", flush=True)
    return dst
