#!/usr/bin/env python3
"""Merge chunked Stage 08 CMSSW benchmark outputs into standard runs/<mode>/ folders.

Reads ``chunks/<mode>/chunk_XX/{settings.txt,resources.json,run.log}``, verifies
chunk completeness, unique event identities, and FastTimerService consistency,
writes merged ``runs/<mode>/`` directories compatible with ``studies.benchmark``
and ``scripts/06_eval_model/plot_summary.py``, optionally shares a single merged
``baseline`` across all runs, and regenerates all Stage 08 + Pareto plots.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from studies.benchmark import (
    EVENT_REPORT,
    EVENT_TRACKS,
    plot_benchmark_suite,
    read_event_tracks,
    read_runs,
    read_timing,
)
from studies.config import load_yaml_config
from studies.paths import CONFIGS, STAGE_DIRS, stage_run_dir
from studies.plot_style import format_cms_llabel

ADDITIVE_FIELDS = ("events", "mem_alloc", "mem_free", "time_real", "time_thread")
EVENT_SUMMARY_RE = re.compile(r"FastReport\s+-+ Event Summary -+")


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _read_settings(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _list_chunks(chunk_root: Path, expected_chunks: int | None) -> list[Path]:
    if not chunk_root.is_dir():
        return []
    dirs = sorted(p for p in chunk_root.iterdir() if p.is_dir() and p.name.startswith("chunk_"))
    if expected_chunks is not None:
        return [chunk_root / f"chunk_{i:02d}" for i in range(expected_chunks)]
    return dirs


def _chunk_status(chunk_dirs: list[Path], expected_per_chunk: int | None) -> tuple[int, list[str]]:
    done = 0
    missing: list[str] = []
    for d in chunk_dirs:
        res_p = d / "resources.json"
        log_p = d / "run.log"
        set_p = d / "settings.txt"
        if not (res_p.is_file() and log_p.is_file() and set_p.is_file()):
            missing.append(d.name)
            continue
        try:
            r = json.loads(res_p.read_text())
            ev = int(r["total"]["events"])
            if expected_per_chunk is not None and ev != expected_per_chunk:
                missing.append(f"{d.name}({ev}/{expected_per_chunk})")
                continue
            done += 1
        except (OSError, ValueError, KeyError, TypeError):
            missing.append(d.name)
    return done, missing


def merge_mode_chunks(chunk_dirs: list[Path], dest_dir: Path, mode: str) -> int:
    """Merge ordered chunk directories into dest_dir/{settings.txt,resources.json,run.log}."""
    merged_total: dict | None = None
    merged_modules: dict[tuple[str, str], dict] = {}
    module_order: list[tuple[str, str]] = []
    resources_meta = None
    common_settings: dict[str, str] | None = None

    merged_log_lines: list[str] = []
    seen_events: set[tuple[int, int, int]] = set()
    event_ordinal = 0

    for cdir in chunk_dirs:
        settings = _read_settings(cdir / "settings.txt")
        if settings.get("mode") != mode:
            raise ValueError(f"{cdir}: mode mismatch ({settings.get('mode')} != {mode})")
        if common_settings is None:
            common_settings = dict(settings)
        else:
            check_keys = ["mode", "input", "backend"]
            if mode != "baseline":
                check_keys += ["threshold", "modelSHA256", "useOuterState"]
            for k in check_keys:
                if settings.get(k) != common_settings.get(k):
                    raise ValueError(f"{cdir}: setting {k} differs ({settings.get(k)} != {common_settings.get(k)})")

        # Validate individual chunk log before merging.
        chunk_events = read_timing(cdir / "run.log", mode)
        for key in chunk_events:
            if key in seen_events:
                raise ValueError(f"{cdir}: duplicate event identity {key}")
            seen_events.add(key)

        # Merge resources.json additively.
        res = json.loads((cdir / "resources.json").read_text())
        if resources_meta is None:
            resources_meta = res.get("resources", [])
        tot = res["total"]
        if merged_total is None:
            merged_total = dict(tot)
        else:
            for f in ADDITIVE_FIELDS:
                if f in tot:
                    merged_total[f] = merged_total.get(f, 0) + tot[f]

        for mod in res["modules"]:
            mkey = (mod["type"], mod["label"])
            if mkey not in merged_modules:
                merged_modules[mkey] = dict(mod)
                module_order.append(mkey)
            else:
                acc = merged_modules[mkey]
                for f in ADDITIVE_FIELDS:
                    if f in mod:
                        acc[f] = acc.get(f, 0) + mod[f]

        # Extract event headers, track-count lines, and FastReport event summary blocks.
        in_summary = False
        for line in (cdir / "run.log").read_text(errors="replace").splitlines():
            m_rep = EVENT_REPORT.search(line)
            if m_rep:
                event_ordinal += 1
                old_ord = m_rep.group(1)
                # Replace "<N>(st|nd|rd|th)" with new sequential ordinal.
                new_line = re.sub(
                    r"Begin processing the \d+(?:st|nd|rd|th) record\.",
                    f"Begin processing the {_ordinal(event_ordinal)} record.",
                    line,
                    count=1,
                )
                merged_log_lines.append(new_line)
                continue
            if EVENT_TRACKS.search(line):
                merged_log_lines.append(line)
                continue
            if EVENT_SUMMARY_RE.match(line):
                in_summary = True
                merged_log_lines.append(line)
                continue
            if in_summary:
                merged_log_lines.append(line)
                if line.rstrip().endswith("Processes and Paths"):
                    in_summary = False

    assert merged_total is not None and common_settings is not None
    total_events = int(merged_total["events"])
    if event_ordinal != total_events or len(seen_events) != total_events:
        raise ValueError(
            f"{mode}: event count mismatch (resources={total_events}, headers={event_ordinal}, unique={len(seen_events)})"
        )

    tmp_dir = dest_dir.parent / f".{dest_dir.name}.merging"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    merged_resources = {
        "modules": [merged_modules[k] for k in module_order],
        "resources": resources_meta,
        "total": merged_total,
    }
    (tmp_dir / "resources.json").write_text(json.dumps(merged_resources, indent=2) + "\n")
    (tmp_dir / "run.log").write_text("\n".join(merged_log_lines) + "\n")

    out_settings = [
        f"mode={mode}",
        f"input={common_settings['input']}",
        f"maxEvents={total_events}",
        f"threshold={common_settings['threshold']}",
        f"backend={common_settings['backend']}",
    ]
    if mode != "baseline":
        out_settings.append(f"modelSHA256={common_settings['modelSHA256']}")
        if "useOuterState" in common_settings:
            out_settings.append(f"useOuterState={common_settings['useOuterState']}")
    out_settings.append(f"chunks={len(chunk_dirs)}")
    (tmp_dir / "settings.txt").write_text("\n".join(out_settings) + "\n")

    # Self-verify merged files parse cleanly.
    parsed = read_timing(tmp_dir / "run.log", mode)
    if len(parsed) != total_events:
        raise ValueError(f"{mode}: merged log parsed {len(parsed)} != {total_events} events")
    if mode != "baseline":
        _, ev_trks = read_event_tracks(tmp_dir / "run.log")
        if len(ev_trks) != total_events:
            raise ValueError(f"{mode}: merged log has {len(ev_trks)} != {total_events} MuonIdONNX event lines")

    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    tmp_dir.rename(dest_dir)
    return total_events


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Run keys under output/08_eval_cmssw/ (e.g. phase2-mc/lca phase2-mc/prop-...)",
    )
    ap.add_argument("--dataset", default="phase2-mc", help="Evaluation dataset tag (default: phase2-mc)")
    ap.add_argument("--modes", nargs="+", default=["baseline", "cpu_filter"])
    ap.add_argument("--expected-chunks", type=int, default=40, help="Expected number of chunks (default: 40)")
    ap.add_argument("--expected-per-chunk", type=int, default=25, help="Expected events per chunk (default: 25)")
    ap.add_argument("--share-baseline-from", default=None, help="Run key owning shared baseline chunks (default: auto-detect)")
    ap.add_argument("--status", action="store_true", help="Only report chunk completion status without merging")
    ap.add_argument("--plot", action="store_true", help="Run Stage 08 plots + Pareto summary after merging")
    ap.add_argument("--cms-label", default="Private Work")
    args = ap.parse_args()

    # Auto-detect shared baseline donor run if not specified.
    baseline_donor = args.share_baseline_from
    if baseline_donor is None and "baseline" in args.modes:
        for rk in args.runs:
            bdir = stage_run_dir("08_eval_cmssw", rk, args.dataset) / "chunks" / "baseline"
            if bdir.is_dir():
                baseline_donor = rk
                break

    all_ready = True
    plan: list[tuple[str, str, list[Path]]] = []
    for rk in args.runs:
        base_dir = stage_run_dir("08_eval_cmssw", rk, args.dataset)
        for mode in args.modes:
            if mode == "baseline" and baseline_donor and rk != baseline_donor and not (base_dir / "chunks" / "baseline").is_dir():
                continue
            cdirs = _list_chunks(base_dir / "chunks" / mode, args.expected_chunks)
            done, missing = _chunk_status(cdirs, args.expected_per_chunk)
            state = "READY" if (done == args.expected_chunks and not missing) else f"INCOMPLETE ({done}/{args.expected_chunks})"
            extra = f" missing: {', '.join(missing[:6])}{'...' if len(missing) > 6 else ''}" if missing else ""
            print(f"  {rk:48s} {mode:14s}: {state}{extra}")
            if missing or done != args.expected_chunks:
                all_ready = False
            else:
                plan.append((rk, mode, cdirs))

    if args.status:
        return 0 if all_ready else 1
    if not all_ready:
        print("Cannot merge: some chunks are still incomplete. Re-run with --status to monitor.", file=sys.stderr)
        return 1

    merged_baseline_dir: Path | None = None
    for rk, mode, cdirs in plan:
        dest = stage_run_dir("08_eval_cmssw", rk, args.dataset) / "runs" / mode
        n = merge_mode_chunks(cdirs, dest, mode)
        print(f"Merged {rk} [{mode}] -> {dest} ({n} events)")
        if mode == "baseline" and rk == baseline_donor:
            merged_baseline_dir = dest

    if merged_baseline_dir is not None:
        for rk in args.runs:
            if rk == baseline_donor:
                continue
            target = stage_run_dir("08_eval_cmssw", rk, args.dataset) / "runs" / "baseline"
            if not (stage_run_dir("08_eval_cmssw", rk, args.dataset) / "chunks" / "baseline").is_dir():
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(merged_baseline_dir, target)
                print(f"Shared baseline -> {target}")

    # Validate merged runs with read_runs() and optionally plot.
    com, is_data = 14.0, False
    if (CONFIGS / "datasets" / f"{args.dataset}.yaml").is_file():
        ds_cfg = load_yaml_config(dataset=args.dataset)["dataset"]
        com = float(ds_cfg.get("com_energy", 14.0))
        is_data = bool(ds_cfg.get("is_data", False))

    for rk in args.runs:
        base_dir = stage_run_dir("08_eval_cmssw", rk, args.dataset)
        runs, thr = read_runs(base_dir / "runs")
        n_ev = len(runs["baseline"]["muon_ms"])
        b_ms = sum(runs["baseline"]["muon_ms"].values()) / n_ev
        f_ms = sum(runs["cpu_filter"]["chain_ms"].values()) / n_ev
        print(f"Verified {rk}: {n_ev} evts | baseline={b_ms:.1f} ms | cpu_filter={f_ms:.1f} ms ({b_ms/f_ms:.2f}x) | thr={thr:.5f}")
        if args.plot:
            resolved_cms = format_cms_llabel(args.cms_label, data=is_data, phase2=args.dataset.startswith("phase2"))
            plot_benchmark_suite(
                base_dir / "runs",
                base_dir / "plots",
                cms_label=resolved_cms,
                com=com,
                is_data=is_data,
            )

    if args.plot:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/06_eval_model/plot_summary.py"),
                "--dataset",
                args.dataset,
                "--eval-tag",
                args.dataset,
            ],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
