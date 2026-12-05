#!/usr/bin/env python3
"""Verify and stream-merge HDF5 dataset chunks into train.h5 / val.h5 / test.h5.

Examples:
    # Verify all split chunks in a directory (checks both <dir>/chunks/ and <dir>/)
    uv run python scripts/02_dataset/merge_h5.py --dir output/02_dataset/phase2-mc --verify-only

    # Merge via fast local /tmp staging (xrdcp + prefetch on EOS) and upload to EOS
    uv run python scripts/02_dataset/merge_h5.py --dir output/02_dataset/phase2-mc --work-dir /tmp/$USER/h5_merge
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

from studies.h5_io import inspect_h5, merge_h5_files, verify_compatible


NATURAL_TOKEN = re.compile(r"(\d+)")


def natural_key(path: Path) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok for tok in NATURAL_TOKEN.split(path.name)]


def find_split_chunks(directory: Path, split: str) -> list[Path]:
    pattern = re.compile(rf"^{re.escape(split)}[_-]\d+\.h5$")
    search_dirs = [directory / "chunks", directory] if (directory / "chunks").is_dir() else [directory]
    for search_dir in search_dirs:
        found = sorted(
            (p for p in search_dir.iterdir() if p.is_file() and pattern.match(p.name)),
            key=natural_key,
        )
        if found:
            return found
    return []


def check_inflight_eos(directory: Path) -> list[str]:
    markers = []
    search_dirs = [directory / "chunks", directory] if (directory / "chunks").is_dir() else [directory]
    for d in search_dirs:
        for p in d.iterdir():
            if p.name.startswith(".sys.a#.v#") or p.name.endswith(".part"):
                markers.append(str(p.relative_to(directory)))
    return sorted(markers)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dir", type=Path, help="Dataset directory containing chunks/<split>_*.h5 or <split>_*.h5")
    mode.add_argument("--inputs", type=Path, nargs="+", help="Explicit HDF5 chunk files to merge")
    parser.add_argument("--output", type=Path, help="Output merged HDF5 path (required with --inputs)")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                        help="Split prefixes to process when using --dir")
    parser.add_argument("--batch-size", type=int, default=1563,
                        help="Events per streaming batch (matches 1563-event HDF5 chunk size by default)")
    parser.add_argument("--work-dir", type=Path, default=None,
                        help="Local scratch directory (e.g. /tmp/$USER/h5_merge) to build merged file before copying")
    parser.add_argument("--verify-only", action="store_true",
                        help="Validate chunks only without writing merged files")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing merged outputs and ignore in-flight EOS marker files")
    args = parser.parse_args()

    if args.inputs is not None:
        if not args.verify_only and args.output is None:
            parser.error("--output is required when using --inputs without --verify-only")
        if args.verify_only:
            items = verify_compatible(inspect_h5(p) for p in args.inputs)
            total = sum(x.events for x in items)
            for x in items:
                print(f"OK  {x.path.name}: {x.events:,} events ({x.size_bytes / 1e9:.2f} GB, {len(x.schema)} branches)")
            print(f"VERIFIED: {len(items)} files, {total:,} total events")
            return 0
        merged, items = merge_h5_files(
            args.inputs, args.output, batch_size=args.batch_size,
            force=args.force, work_dir=args.work_dir,
        )
        print(f"MERGED {len(items)} files -> {merged.path} ({merged.events:,} events, {merged.size_bytes / 1e9:.2f} GB)")
        return 0

    dataset_dir = args.dir.resolve()
    if not dataset_dir.is_dir():
        parser.error(f"Directory not found: {dataset_dir}")

    inflight = check_inflight_eos(dataset_dir)
    if inflight:
        print(f"WARNING: Found {len(inflight)} in-flight/EOS temp files in {dataset_dir}:", file=sys.stderr)
        for name in inflight[:10]:
            print(f"  - {name}", file=sys.stderr)
        if not args.verify_only and not args.force:
            print("Aborting merge because transfers may still be running (pass --force to override).", file=sys.stderr)
            return 2

    manifest_path = dataset_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {"dataset_dir": str(dataset_dir), "splits": {}}
    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
    had_error = False

    for split in args.splits:
        chunks = find_split_chunks(dataset_dir, split)
        if not chunks:
            merged_path = dataset_dir / f"{split}.h5"
            if merged_path.is_file():
                try:
                    summary = inspect_h5(merged_path)
                    print(f"OK  {split}.h5 (already merged): {summary.events:,} events ({summary.size_bytes / 1e9:.2f} GB)")
                except Exception as exc:
                    print(f"ERR {split}.h5: {exc}", file=sys.stderr)
                    had_error = True
            else:
                print(f"SKIP {split}: no {split}_*.h5 chunks found")
            continue

        print(f"=== Split '{split}': {len(chunks)} chunks ===", flush=True)
        if args.verify_only:
            valid = []
            for p in chunks:
                try:
                    s = inspect_h5(p)
                    valid.append(s)
                    print(f"  OK  {p.name}: {s.events:,} events ({s.size_bytes / 1e9:.2f} GB)")
                except Exception as exc:
                    print(f"  ERR {p.name}: {exc}", file=sys.stderr)
                    had_error = True
            if valid and len(valid) == len(chunks):
                try:
                    verify_compatible(valid)
                    print(f"  -> Split '{split}' schema OK, total {sum(x.events for x in valid):,} events")
                except Exception as exc:
                    print(f"  ERR schema check: {exc}", file=sys.stderr)
                    had_error = True
            continue

        out_path = dataset_dir / f"{split}.h5"
        if out_path.is_file() and not args.force:
            summary = inspect_h5(out_path)
            print(f"  SKIP {out_path.name} (already exists: {summary.events:,} events, pass --force to overwrite)", flush=True)
            continue

        merged, items = merge_h5_files(
            chunks, out_path, batch_size=args.batch_size,
            force=args.force, work_dir=args.work_dir,
        )
        print(f"  -> Wrote {out_path.name}: {merged.events:,} events ({merged.size_bytes / 1e9:.2f} GB)", flush=True)
        manifest["splits"][split] = {
            "file": out_path.name,
            "events": merged.events,
            "size_bytes": merged.size_bytes,
            "branches": sorted(merged.schema.keys()),
            "chunks": [
                {"file": x.path.name, "events": x.events, "size_bytes": x.size_bytes}
                for x in items
            ],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    if not args.verify_only and manifest.get("splits"):
        print(f"Updated {manifest_path}", flush=True)

    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
