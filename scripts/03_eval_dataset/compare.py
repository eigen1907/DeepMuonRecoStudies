#!/usr/bin/env python3
"""Stage 03: Multi-dataset CMS count comparison plots (e.g., Run 3 vs Phase 2).

Reads Stage 02 Flat CSR HDF5 test splits for 2+ datasets and produces standardized
1200x1200 CMS comparison histograms matching `scripts/06_eval_model/compare.py`
under `output/03_eval_dataset/compare/<name>/`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from studies.config import load_yaml_config
from studies.eval_dataset import PRIMITIVES, read_sample
from studies.h5_io import stage_h5_to_local
from studies.paths import CONFIGS, STAGE_DIRS
from studies.plot_style import new_figure, save_figure

plt.style.use(hep.style.CMS)

SERIES_COLORS = (
    "#4c8bf5",  # cornflower blue (Run 3)
    "#ff9219",  # warm orange (Phase 2)
    "#2ca089",  # teal
    "#9b59b6",  # purple
    "#e43d42",  # crimson
)

# (count_key, filename, x_axis_label, subtitle, discrete_bins)
COUNT_SPECS: tuple[tuple[str, str, str, str, tuple[int, float, float] | None], ...] = (
    ("tracks", "tracks.png", "Number of Good Tracks", "Tracker Tracks", None),
    ("tracker_muons", "tracker_muons.png", "Number of Tracker Muons", "Tracker Muons", None),
    ("matched_muons", "matched_muons.png", "Number of Matched Muons", "Truth-Matched Muons", (3, -0.5, 2.5)),
    ("segments", "segments.png", "Number of Segments", "All Muon Segments (DT + CSC + GEM)", None),
    ("dt", "dt_segments.png", "Number of DT Segments", "DT Segments", None),
    ("csc", "csc_segments.png", "Number of CSC Segments", "CSC Segments", None),
    ("gem_seg", "gem_segments.png", "Number of GEM Segments", "GEM (ME0) Segments", None),
    ("hits", "hits.png", "Number of Hits", "Muon Hits (RPC + GEM)", None),
    ("primitives", "primitives.png", "Number of Muon Primitives", "All Muon Detector Primitives", None),
)


def _default_label(ds: str) -> str:
    return {
        "run3-mc": "Run 3 (PU45)",
        "phase2-mc": "Phase 2 (PU200)",
        "run3-data": "Run 3 Data",
    }.get(ds, ds)


def _read_counts_fast(h5_path: Path) -> dict[str, np.ndarray]:
    """Read per-event object counts from Flat CSR HDF5 in ~2s (falls back to read_sample for vlen)."""
    with h5py.File(h5_path, "r") as f:
        if "track_offsets" not in f:
            counts, _, _ = read_sample(h5_path)
            return counts

        trk_offs = np.asarray(f["track_offsets"][:], dtype=np.int64)
        total = len(trk_offs) - 1
        out: dict[str, np.ndarray] = {
            "tracks": np.empty(total, dtype=np.int64),
            "tracker_muons": np.empty(total, dtype=np.int64),
        }
        for name, branch in PRIMITIVES.items():
            off_k = branch.rsplit("_pos_x", 1)[0] + "_offsets"
            if off_k in f:
                out[name] = np.diff(np.asarray(f[off_k][:], dtype=np.int64))
            else:
                out[name] = np.zeros(total, dtype=np.int64)

        has_good = "track_is_good_track" in f
        has_matched = "track_is_matched_muon" in f
        if has_matched:
            probe_end = int(trk_offs[min(total, 16)])
            has_matched = bool(np.any(np.asarray(f["track_is_matched_muon"][:probe_end]) >= 0))
        if has_matched:
            out["matched_muons"] = np.empty(total, dtype=np.int64)

        step = 4096
        for s in range(0, total, step):
            e = min(total, s + step)
            o = trk_offs[s : e + 1]
            t0, t1 = int(o[0]), int(o[-1])
            rel = o - t0
            muon = np.asarray(f["track_is_trk_muon"][t0:t1]) == 1
            sel = (np.asarray(f["track_is_good_track"][t0:t1]) == 1) if has_good else np.ones(t1 - t0, dtype=bool)
            muon &= sel

            def _per_ev(mask: np.ndarray) -> np.ndarray:
                csum = np.empty(mask.size + 1, dtype=np.int64)
                csum[0] = 0
                np.cumsum(mask, dtype=np.int64, out=csum[1:])
                return np.diff(csum[rel])

            out["tracks"][s:e] = _per_ev(sel)
            out["tracker_muons"][s:e] = _per_ev(muon)
            if has_matched:
                matched = (np.asarray(f["track_is_matched_muon"][t0:t1]) == 1) & sel
                out["matched_muons"][s:e] = _per_ev(matched)

    out["dt_csc"] = out["dt"] + out["csc"]
    out["segments"] = out["dt_csc"] + out["gem_seg"]
    out["hits"] = out["rpc"] + out["gem_hit"]
    out["primitives"] = out["dt_csc"] + out["hits"]
    return out


def _integer_bin_edges(arrays: list[np.ndarray], target_bins: int = 45) -> np.ndarray:
    """Choose clean integer bin width so every bin covers the exact same count of integers (zero aliasing)."""
    hi = max(float(np.percentile(a, 99.5)) for a in arrays if len(a)) * 1.08
    if hi <= 0:
        return np.arange(0, 11, 1, dtype=np.float64) - 0.5
    raw_bw = max(1.0, hi / float(target_bins))
    scale = 10.0 ** np.floor(np.log10(raw_bw))
    bw = int(round(10.0 * scale))
    for mult in (1, 2, 2.5, 4, 5, 10):
        cand = mult * scale
        if cand >= raw_bw and abs(cand - round(cand)) < 1e-6:
            bw = max(1, int(round(cand)))
            break
    n_bins = int(np.ceil(hi / bw))
    # Round n_bins slightly up to a clean axis upper bound (e.g. multiple of 5*bw when large)
    upper = n_bins * bw
    if upper >= 20:
        step = bw * 5
        upper = int(np.ceil(hi / step)) * step
    return np.arange(0, upper + bw, bw, dtype=np.float64) - (0.5 if bw == 1 else 0.0)


def _apply_cms_label(ax, cms_label: str, com: float | None) -> None:
    if com is None:
        hep.cms.label(cms_label, ax=ax, data=False, rlabel="", fontsize=20)
    else:
        hep.cms.label(cms_label, ax=ax, data=False, com=com, fontsize=20)


def _plot_count_comparison(
    entries: list[dict],
    key: str,
    out_file: Path,
    *,
    xlabel: str,
    subtitle: str,
    title: str,
    discrete_bins: tuple[int, float, float] | None,
    cms_label: str,
    com: float | None,
) -> None:
    arrays = [e["counts"][key] for e in entries if key in e["counts"]]
    if len(arrays) != len(entries) or not any(np.any(a > 0) for a in arrays):
        return

    if discrete_bins is not None:
        nb, lo, hi = discrete_bins
        edges = np.linspace(lo, hi, nb + 1)
    else:
        edges = _integer_bin_edges(arrays, target_bins=45)

    fig, ax = new_figure("square")
    ymax = 0.0
    left_peak = 0.0
    right_peak = 0.0
    mid = 0.5 * (edges[0] + edges[-1])
    centers = 0.5 * (edges[:-1] + edges[1:])

    for idx, item in enumerate(entries):
        vals = item["counts"][key]
        color = SERIES_COLORS[idx % len(SERIES_COLORS)]
        h, _ = np.histogram(vals, bins=edges)
        n_ev = max(len(vals), 1)
        frac = h.astype(np.float64) / n_ev
        err = np.sqrt(h.astype(np.float64)) / n_ev
        ymax = max(ymax, float((frac + err).max()))
        if np.any(centers < mid):
            left_peak = max(left_peak, float(frac[centers < mid].max()))
        if np.any(centers >= mid):
            right_peak = max(right_peak, float(frac[centers >= mid].max()))

        mean_v = float(np.mean(vals))
        lbl = f"{item['label']} ($\\langle N \\rangle = {mean_v:.1f}$)"
        ax.stairs(frac, edges, fill=True, color=color, alpha=0.14, zorder=2)
        ax.stairs(frac, edges, color=color, lw=2.5, label=lbl, zorder=4)
        ax.errorbar(
            centers, frac, yerr=err, fmt="none", ecolor=color, elinewidth=1.2, capsize=0, alpha=0.85, zorder=3
        )

    ax.set(
        xlim=(edges[0], edges[-1]),
        ylim=(0.0, max(ymax, 1e-3) * 1.42),
        xlabel=xlabel,
        ylabel="Fraction of Events",
    )
    if discrete_bins is not None:
        ax.set_xticks(np.arange(int(round(edges[0] + 0.5)), int(round(edges[-1] - 0.5)) + 1))
    ax.tick_params(axis="both", which="major", labelsize=17)
    ax.grid(alpha=0.15)

    # Pick upper-right vs upper-left automatically to sit in the lower-occupancy half
    loc = "upper left" if right_peak > left_peak * 1.15 else "upper right"
    anchor = (0.03, 0.97) if loc == "upper left" else (0.97, 0.97)
    full_title = f"{title}\n{subtitle}" if subtitle else title
    leg = ax.legend(
        loc=loc,
        bbox_to_anchor=anchor,
        frameon=False,
        fontsize=15.0,
        title=full_title,
        title_fontsize=16.5,
        handlelength=1.8,
    )
    leg._legend_box.align = "left" if loc == "upper left" else "right"
    _apply_cms_label(ax, cms_label, com)

    save_figure(fig, out_file)
    print(f"Saved {out_file}")


def main() -> int:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["run3-mc", "phase2-mc"],
                    help="Dataset tags under output/02_dataset/ (default: run3-mc phase2-mc)")
    ap.add_argument("--labels", nargs="+", default=None, help="Display labels matching --datasets")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--name", default=None, help="Subdirectory under output/03_eval_dataset/compare/")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--title", default="Muon Gun Simulation", help="Top legend title")
    ap.add_argument("--cms-label", default="Private Work")
    ap.add_argument("--com", type=float, default=None)
    ap.add_argument("--no-com", action="store_true")
    ap.add_argument("--local-cache", type=Path, default=None)
    args = ap.parse_args()

    if args.labels is not None and len(args.labels) != len(args.datasets):
        raise SystemExit("--labels must have the same length as --datasets")
    labels = args.labels or [_default_label(d) for d in args.datasets]

    entries: list[dict] = []
    for ds, lbl in zip(args.datasets, labels):
        src = (STAGE_DIRS["02_dataset"] / ds / f"{args.split}.h5").resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Missing dataset split: {src}")
        staged = stage_h5_to_local(src, args.local_cache)
        print(f"[{ds}] Reading {args.split}.h5 counts ...", flush=True)
        counts = _read_counts_fast(staged)
        entries.append({"dataset": ds, "label": lbl, "counts": counts})

    com = args.com
    if args.no_com:
        com = None
    elif com is None:
        coms = set()
        for ds in args.datasets:
            ds_yaml = CONFIGS / "datasets" / f"{ds}.yaml"
            if ds_yaml.is_file():
                coms.add(float(load_yaml_config(dataset=ds)["dataset"].get("com_energy", 14.0)))
        if len(coms) == 1:
            com = next(iter(coms))

    default_name = "_vs_".join(d.replace("-mc", "") for d in args.datasets)
    out_dir = args.output or (STAGE_DIRS["03_eval_dataset"] / "compare" / (args.name or default_name))
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {}
    for key, fname, xlabel, subtitle, disc in COUNT_SPECS:
        _plot_count_comparison(
            entries,
            key,
            out_dir / fname,
            xlabel=xlabel,
            subtitle=subtitle,
            title=args.title,
            discrete_bins=disc,
            cms_label=args.cms_label,
            com=com,
        )
        row = {}
        for e in entries:
            if key in e["counts"]:
                a = e["counts"][key]
                row[e["dataset"]] = {
                    "label": e["label"],
                    "mean": round(float(np.mean(a)), 3),
                    "std": round(float(np.std(a)), 3),
                    "median": round(float(np.median(a)), 1),
                    "p95": round(float(np.percentile(a, 95)), 1),
                }
        if row:
            summary[key] = row

    (out_dir / "compare_counts.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_dir / 'compare_counts.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
