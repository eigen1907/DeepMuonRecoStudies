#!/usr/bin/env python3
"""Stage 06: Multi-run / multi-dataset CMS comparison plots (zoomed ROC + Rejection vs pT).

Reads Stage 05 val/test predictions and Stage 02 val/test HDF5 datasets for 2+ runs and
produces publication-style comparison plots under `output/06_eval_model/compare/<name>/`:
  - roc_comparison.png    (Zoomed Signal Efficiency vs Background Rejection Rate with WP markers)
  - rejection_vs_pt.png   (Background Rejection Rate vs Tracker Track pT at 99.00% / 99.90% / 99.99%)
  - compare_metrics.json  (AUC and calibrated WP table for all compared runs)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from studies.config import load_yaml_config
from studies.eval_model import binomial_rate, calibrate_working_points
from studies.h5_io import iter_scored_chunks, stage_h5_to_local
from studies.paths import CONFIGS, STAGE_DIRS, stage_run_dir
from studies.plot_style import apply_cms_label, format_cms_llabel, new_figure, save_figure

plt.style.use(hep.style.CMS)

SERIES_STYLES = (
    ("#4c8bf5", "o"),  # cornflower blue, circle
    ("#ff9219", "s"),  # warm orange, square
    ("#2ca089", "D"),  # teal, diamond
    ("#9b59b6", "^"),  # purple, triangle
    ("#e43d42", "v"),  # crimson, inverted triangle
)
WP_TARGETS = (0.99, 0.999, 0.9999)
WP_STYLES = (
    (0.99, ":", "99.00%"),
    (0.999, "--", "99.90%"),
    (0.9999, "-", "99.99%"),
)
ROC_BINS = np.linspace(0.0, 1.0, 100_001, dtype=np.float64)
PT_EDGES = np.linspace(0.0, 100.0, 21, dtype=np.float64)


def _format_model_label(model: str) -> str:
    """Format canonical pre/post matcher run names into compact legend labels."""
    m = re.fullmatch(r"pre-match-(\d+)-prop-(.+)", model)
    if m:
        prop = "CMSSW" if m.group(2).lower() == "cmssw" else m.group(2)
        return f"pre-m{m.group(1)}-p{prop}"
    m = re.fullmatch(r"post-match-(\d+)-prop-(.+)", model)
    if m:
        return f"post-m{m.group(1)}-p{m.group(2)}"
    m = re.fullmatch(r"prop-oracle-match-arb-mlp-(\d+)", model)
    if m:
        return f"pre-m{m.group(1)}-pCMSSW"
    m = re.fullmatch(r"prop-resmlp-(.+)-match-arb-mlp-(\d+)", model)
    if m:
        return f"post-m{m.group(2)}-p{m.group(1)}"
    if model.lower() == "lca":
        return "LCA"
    return model


def _default_label(run_key: str, *, include_dataset: bool = True) -> str:
    ds, model = run_key.split("/", 1) if "/" in run_key else ("phase2-mc", run_key)
    short = _format_model_label(model)
    if not include_dataset:
        return short
    ds_map = {
        "phase2-mc": "Phase 2 MC",
        "run3-mc": "Run 3 MC",
        "run3-data": "Run 3 Data",
    }
    return f"{ds_map.get(ds, ds)} ({short})"


def _resolve_run_data(run_key: str, eval_dataset: str | None = None) -> tuple[str, Path, Path, Path, Path]:
    ds = eval_dataset or (run_key.split("/", 1)[0] if "/" in run_key else "phase2-mc")
    pred_dir = stage_run_dir("05_predict", run_key, ds)
    data_dir = STAGE_DIRS["02_dataset"] / ds
    val_h5, test_h5 = data_dir / "val.h5", data_dir / "test.h5"
    val_sc, test_sc = pred_dir / "val.h5", pred_dir / "test.h5"
    for p in (val_h5, test_h5, val_sc, test_sc):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required HDF5 for {run_key}: {p}")
    return ds, val_h5, test_h5, val_sc, test_sc


def _evaluate_run(
    run_key: str,
    label: str,
    eval_dataset: str | None = None,
    local_cache: Path | None = None,
) -> dict:
    ds, val_h5, test_h5, val_sc, test_sc = _resolve_run_data(run_key, eval_dataset)
    if local_cache is not None:
        val_h5 = stage_h5_to_local(val_h5, local_cache)
        test_h5 = stage_h5_to_local(test_h5, local_cache)
        val_sc = stage_h5_to_local(val_sc, local_cache / "pred" / run_key.replace("/", "__"))
        test_sc = stage_h5_to_local(test_sc, local_cache / "pred" / run_key.replace("/", "__"))
    print(f"[{run_key}] Calibrating WPs on {ds}/val.h5 ...", flush=True)
    wps = calibrate_working_points(val_h5, val_sc, targets=WP_TARGETS)

    roc_sig = np.zeros(len(ROC_BINS) - 1, dtype=np.int64)
    roc_bg = np.zeros(len(ROC_BINS) - 1, dtype=np.int64)
    pt_bg_den = np.zeros(len(PT_EDGES) - 1, dtype=np.int64)
    pt_bg_pass = {w["tpr_requested"]: np.zeros(len(PT_EDGES) - 1, dtype=np.int64) for w in wps}
    tot_sig = 0
    tot_bg = 0
    pass_sig = {w["tpr_requested"]: 0 for w in wps}
    pass_bg = {w["tpr_requested"]: 0 for w in wps}

    print(f"[{run_key}] Streaming test metrics from {ds}/test.h5 ...", flush=True)
    for chunk in iter_scored_chunks(test_h5, test_sc):
        score = chunk["score"]
        target = chunk["target"]
        pt = chunk["pt"]
        bg = ~target

        roc_sig += np.histogram(score[target], ROC_BINS)[0]
        roc_bg += np.histogram(score[bg], ROC_BINS)[0]
        tot_sig += int(target.sum())
        tot_bg += int(bg.sum())

        pt_bg = pt[bg]
        sc_bg = score[bg]
        pt_bg_den += np.histogram(pt_bg, PT_EDGES)[0]

        for w in wps:
            tpr_req = w["tpr_requested"]
            thr = w["threshold"]
            pass_sig[tpr_req] += int(np.count_nonzero(score[target] > thr))
            cut_bg = sc_bg > thr
            pass_bg[tpr_req] += int(np.count_nonzero(cut_bg))
            pt_bg_pass[tpr_req] += np.histogram(pt_bg[cut_bg], PT_EDGES)[0]

    # Cumulative ROC from high threshold -> low threshold (TPR ascending 0 -> 1, TNR descending 1 -> 0)
    tpr_curve = np.r_[0.0, np.cumsum(roc_sig[::-1]) / max(tot_sig, 1)]
    fpr_curve = np.r_[0.0, np.cumsum(roc_bg[::-1]) / max(tot_bg, 1)]
    tnr_curve = 1.0 - fpr_curve
    auroc = float(np.trapezoid(tpr_curve, fpr_curve))

    wp_summary = []
    for w in wps:
        tpr_req = w["tpr_requested"]
        wp_summary.append({
            "tpr_requested": tpr_req,
            "threshold": w["threshold"],
            "test_efficiency": pass_sig[tpr_req] / max(tot_sig, 1),
            "test_rejection": 1.0 - pass_bg[tpr_req] / max(tot_bg, 1),
            "roc_rejection_at_exact_tpr": float(np.interp(tpr_req, tpr_curve, tnr_curve)),
        })

    return {
        "run_key": run_key,
        "dataset": ds,
        "label": label,
        "auroc": auroc,
        "n_signal": tot_sig,
        "n_background": tot_bg,
        "tpr_curve": tpr_curve,
        "tnr_curve": tnr_curve,
        "pt_bg_den": pt_bg_den,
        "pt_bg_pass": pt_bg_pass,
        "working_points": wp_summary,
    }


def _apply_cms_label(ax, cms_label: str, com: float | None) -> None:
    if com is None:
        apply_cms_label(ax, cms_label, data=False, rlabel="", fontsize=20)
    else:
        apply_cms_label(ax, cms_label, data=False, com=com, fontsize=20)


def _format_roc_label(label: str, auroc: float) -> str:
    return f"{label} (AUC={auroc:.3f})"


def plot_roc_comparison(
    entries: list[dict],
    output: Path,
    *,
    cms_label: str = "Private Work",
    com: float | None = None,
    legend_title: str = "Muon Gun Simulation",
    model_name: str | None = None,
    xmin: float = 0.970,
    ymin: float | None = None,
    roc_wps: tuple[float, ...] = (0.99, 0.999),
) -> None:
    fig, ax = new_figure("square")

    # Plot curves + horizontal WP dotted guides + black square WP markers
    r_vals_for_ylim: list[float] = []
    for idx, item in enumerate(entries):
        color, _ = SERIES_STYLES[idx % len(SERIES_STYLES)]
        tpr, tnr = item["tpr_curve"], item["tnr_curve"]
        mask = tpr >= xmin - 0.005
        ax.plot(
            tpr[mask], tnr[mask],
            color=color, lw=2.6, zorder=4,
            label=_format_roc_label(item["label"], item["auroc"]),
        )
        for wp in roc_wps:
            r_wp = float(np.interp(wp, tpr, tnr))
            r_vals_for_ylim.append(r_wp)
            ax.plot([xmin, wp], [r_wp, r_wp], color=color, ls=":", lw=1.8, zorder=3)
            ax.plot(wp, r_wp, marker="s", color="black", markersize=8.5, linestyle="none", zorder=6)

    for wp in roc_wps:
        ax.axvline(wp, color="0.35", ls=":", lw=1.6, zorder=2)

    if ymin is None:
        lowest = min(r_vals_for_ylim) if r_vals_for_ylim else 0.70
        # Leave clean space below the lowest horizontal dotted guide for the lower-left legend
        ymin = max(0.0, np.floor((lowest - 0.20) * 20.0) / 20.0)

    ax.set(
        xlim=(xmin, 1.000),
        ylim=(ymin, 1.000),
        xlabel="Signal Efficiency",
        ylabel="Background Rejection Rate",
    )
    ax.tick_params(axis="both", which="major", labelsize=17)
    full_title = f"{legend_title}\n{model_name}" if model_name else legend_title
    leg = ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.02, 0.025),
        frameon=False,
        alignment="center",
        fontsize=15.5,
        title=full_title,
        title_fontsize=17,
        handlelength=1.8,
    )
    leg._legend_box.align = "center"
    leg.get_title().set_multialignment("center")
    _apply_cms_label(ax, cms_label, com)

    out_file = save_figure(fig, output / "roc_comparison.png")
    print(f"Saved {out_file}")


def plot_rejection_vs_pt(
    entries: list[dict],
    output: Path,
    *,
    cms_label: str = "Private Work",
    com: float | None = None,
    legend_title: str = "Muon Gun Simulation",
    model_name: str | None = None,
    legend_pos: str = "auto",
) -> None:
    fig, ax = new_figure("square")
    centers = 0.5 * (PT_EDGES[:-1] + PT_EDGES[1:])

    model_handles: list[Line2D] = []
    high_pt_vals: list[float] = []
    low_pt_vals: list[float] = []
    for idx, item in enumerate(entries):
        color, marker = SERIES_STYLES[idx % len(SERIES_STYLES)]
        den = item["pt_bg_den"]
        for tpr_req, ls, _ in WP_STYLES:
            valid, rate, err = binomial_rate(item["pt_bg_pass"][tpr_req], den, complement=True)
            cx = centers[valid]
            if np.any(cx >= 25.0):
                high_pt_vals.append(float(np.max(rate[cx >= 25.0])))
            if np.any((cx >= 5.0) & (cx <= 30.0)):
                low_pt_vals.append(float(np.min(rate[(cx >= 5.0) & (cx <= 30.0)])))
            ax.errorbar(
                cx,
                rate,
                yerr=err,
                color=color,
                marker=marker,
                linestyle=ls,
                lw=1.8,
                markersize=6.5,
                elinewidth=1.4,
                capsize=0,
                zorder=4,
            )
        model_handles.append(
            Line2D([0], [0], color=color, marker=marker, linestyle="-", lw=2.0, markersize=8.5, label=item["label"])
        )

    wp_handles = [
        Line2D([0], [0], color="black", linestyle=ls, lw=2.0, label=lbl)
        for _, ls, lbl in WP_STYLES
    ]

    ax.set(
        xlim=(0.0, 100.0),
        ylim=(0.0, 1.0),
        xlabel=r"Tracker Track $p_{\mathrm{T}}$ [GeV]",
        ylabel="Background Rejection Rate",
    )
    ax.tick_params(axis="both", which="major", labelsize=17)

    # Choose top vs bottom legend band to guarantee zero overlap with data curves
    use_top = (
        legend_pos == "top"
        or (legend_pos == "auto" and bool(high_pt_vals) and max(high_pt_vals) < 0.72 and bool(low_pt_vals) and min(low_pt_vals) < 0.25)
    )
    if use_top:
        m_loc, m_anchor = "upper left", (0.14, 0.98)
        w_loc, w_anchor = "upper right", (0.98, 0.98)
    else:
        m_loc, m_anchor = "lower left", (0.02, 0.03)
        w_loc, w_anchor = "lower right", (0.98, 0.03)

    full_title = f"{legend_title}\n{model_name}" if model_name else legend_title
    leg_models = ax.legend(
        handles=model_handles,
        loc=m_loc,
        bbox_to_anchor=m_anchor,
        frameon=False,
        alignment="center",
        fontsize=15.5,
        title=full_title,
        title_fontsize=16.5,
        handlelength=2.0,
    )
    leg_models._legend_box.align = "center"
    leg_models.get_title().set_multialignment("center")
    ax.add_artist(leg_models)

    leg_wps = ax.legend(
        handles=wp_handles,
        loc=w_loc,
        bbox_to_anchor=w_anchor,
        frameon=False,
        alignment="center",
        fontsize=15.5,
        title=r"Working Point, $\varepsilon_{\mathrm{S}}$",
        title_fontsize=16.5,
        handlelength=2.1,
    )
    leg_wps._legend_box.align = "center"
    leg_wps.get_title().set_multialignment("center")

    _apply_cms_label(ax, cms_label, com)

    out_file = save_figure(fig, output / "rejection_vs_pt.png")
    print(f"Saved {out_file}")


def main() -> int:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Run keys under output/05_predict/ (e.g. phase2-mc/lca run3-mc/lca)",
    )
    ap.add_argument("--labels", nargs="+", default=None, help="Display labels matching --runs")
    ap.add_argument("--datasets", nargs="+", default=None, help="Optional per-run eval dataset overrides")
    ap.add_argument("--name", default=None, help="Subdirectory name under output/06_eval_model/compare/")
    ap.add_argument("--output", type=Path, default=None, help="Explicit output directory override")
    ap.add_argument("--cms-label", default="Private Work")
    ap.add_argument("--roc-title", default="Muon Gun Simulation", help="Legend title for roc_comparison.png")
    ap.add_argument("--pt-title", default="Muon Gun Simulation", help="Model/dataset legend title for rejection_vs_pt.png")
    ap.add_argument("--model-name", default=None, help="Optional model name subtitle shown under legend title")
    ap.add_argument("--roc-xmin", type=float, default=0.970)
    ap.add_argument("--roc-ymin", type=float, default=None)
    ap.add_argument("--pt-legend-pos", choices=("auto", "bottom", "top"), default="auto")
    ap.add_argument("--com", type=float, default=None, help="Optional center-of-mass energy [TeV] (omit to hide)")
    ap.add_argument("--no-com", action="store_true", help="Explicitly omit center-of-mass energy label")
    ap.add_argument("--local-cache", type=Path, default=None, help="Optional local NVMe dir to xrdcp-stage H5 files")
    args = ap.parse_args()

    if args.labels is not None and len(args.labels) != len(args.runs):
        raise SystemExit("--labels must have the same length as --runs")
    if args.datasets is not None and len(args.datasets) != len(args.runs):
        raise SystemExit("--datasets must have the same length as --runs")

    eval_datasets = args.datasets or [None] * len(args.runs)
    resolved_ds = {
        ds or (rk.split("/", 1)[0] if "/" in rk else "phase2-mc")
        for rk, ds in zip(args.runs, eval_datasets)
    }
    include_ds = len(resolved_ds) > 1
    labels = args.labels or [_default_label(rk, include_dataset=include_ds) for rk in args.runs]

    entries = [
        _evaluate_run(rk, lbl, ds, local_cache=args.local_cache)
        for rk, lbl, ds in zip(args.runs, labels, eval_datasets)
    ]

    # Resolve COM: omit automatically when multiple distinct datasets/energies are compared or --no-com is set
    com = args.com
    if args.no_com:
        com = None
    elif com is None:
        coms = set()
        for item in entries:
            ds_yaml = CONFIGS / "datasets" / f"{item['dataset']}.yaml"
            if ds_yaml.is_file():
                coms.add(float(load_yaml_config(dataset=item["dataset"])["dataset"].get("com_energy", 14.0)))
        if len(coms) == 1:
            com = next(iter(coms))

    default_name = "_vs_".join(rk.replace("/", "_") for rk in args.runs)
    out_dir = args.output or (STAGE_DIRS["06_eval_model"] / "compare" / (args.name or default_name))
    out_dir.mkdir(parents=True, exist_ok=True)

    all_phase2 = all(item["dataset"].startswith("phase2") for item in entries)
    resolved_cms = format_cms_llabel(args.cms_label, data=False, phase2=all_phase2)

    plot_roc_comparison(
        entries,
        out_dir,
        cms_label=resolved_cms,
        com=com,
        legend_title=args.roc_title,
        model_name=args.model_name,
        xmin=args.roc_xmin,
        ymin=args.roc_ymin,
    )
    plot_rejection_vs_pt(
        entries,
        out_dir,
        cms_label=resolved_cms,
        com=com,
        legend_title=args.pt_title,
        model_name=args.model_name,
        legend_pos=args.pt_legend_pos,
    )

    summary = {
        "runs": [
            {
                "run_key": e["run_key"],
                "dataset": e["dataset"],
                "label": e["label"],
                "auroc": round(e["auroc"], 6),
                "n_signal": e["n_signal"],
                "n_background": e["n_background"],
                "working_points": e["working_points"],
            }
            for e in entries
        ]
    }
    (out_dir / "compare_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_dir / 'compare_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
