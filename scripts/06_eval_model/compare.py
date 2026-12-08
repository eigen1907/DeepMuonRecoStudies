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
from matplotlib.ticker import FixedFormatter, FixedLocator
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
    ("#e42536", "D"),  # CMS crimson red, diamond
    ("#2ca089", "^"),  # teal, triangle
    ("#9b59b6", "v"),  # purple, inverted triangle
    ("#333333", "P"),  # charcoal, filled plus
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
    filename: str = "roc_comparison.png",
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
    # If a visible low WP horizontal guide (e.g. Zero-Shot R@99.9 ~ 0.15) crosses the lower-left corner,
    # shift the legend into the clean middle-left band so it never collides with dotted guides.
    low_guides = [r for r in r_vals_for_ylim if ymin <= r < ymin + 0.26 * (1.0 - ymin)]
    leg_loc, leg_anchor = ("center left", (0.02, 0.48)) if low_guides else ("lower left", (0.02, 0.025))
    leg = ax.legend(
        loc=leg_loc,
        bbox_to_anchor=leg_anchor,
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

    out_file = save_figure(fig, output / filename)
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
    all_rates: list[float] = []
    for idx, item in enumerate(entries):
        color, marker = SERIES_STYLES[idx % len(SERIES_STYLES)]
        den = item["pt_bg_den"]
        for tpr_req, ls, _ in WP_STYLES:
            valid, rate, err = binomial_rate(item["pt_bg_pass"][tpr_req], den, complement=True)
            cx = centers[valid]
            if rate.size:
                all_rates.extend(rate.tolist())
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

    # Choose bottom / middle / top legend band to guarantee zero overlap with data curves
    if legend_pos == "top":
        band = "top"
    elif legend_pos == "middle":
        band = "middle"
    elif legend_pos == "bottom":
        band = "bottom"
    else:
        bottom_busy = bool(all_rates) and min(all_rates) < 0.25
        top_busy = bool(high_pt_vals) and max(high_pt_vals) >= 0.72
        mid_clear = not any(0.26 <= r <= 0.64 for r in all_rates)
        if bottom_busy and not top_busy:
            band = "top"
        elif bottom_busy and top_busy and mid_clear:
            band = "middle"
        else:
            band = "bottom"

    if band == "top":
        m_loc, m_anchor = "upper left", (0.14, 0.98)
        w_loc, w_anchor = "upper right", (0.98, 0.98)
    elif band == "middle":
        m_loc, m_anchor = "center left", (0.02, 0.45)
        w_loc, w_anchor = "center right", (0.98, 0.45)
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


def _load_model_loss_history(
    run_key: str,
    dataset: str,
    log_dir: Path | None = None,
) -> dict | None:
    """Parse per-epoch loss (and val TNR@99.9% when available) from matcher stdout logs or LCA hydra.log."""
    model = run_key.split("/", 1)[1] if "/" in run_key else run_key
    eos_logs = STAGE_DIRS["04_model"].resolve().parent.parent / "logs"
    search_dirs: list[Path] = []
    if log_dir is not None:
        search_dirs.append(log_dir)
    for base in (eos_logs, ROOT / "logs"):
        for sub in (
            f"pre_match_grid_{dataset}",
            f"post_match_grid_{dataset}",
            f"e2e_128x8_grid_{dataset}",
            f"e2e_128x4_grid_{dataset}",
            f"oracle_matcher_grid_{dataset}",
        ):
            search_dirs.append(base / sub)
        search_dirs.append(base)

    candidates: list[Path] = []
    for d in search_dirs:
        if d.is_dir():
            candidates.extend(sorted(d.glob(f"{model}_*.out")))
    for log_path in reversed(candidates):
        txt = log_path.read_text(errors="replace")
        matches = re.findall(
            r"\[matcher\s+\S+\s+ep\s+(\d+)/(\d+)\].*?loss=([0-9.]+).*?"
            r"TNR@99\.5%=([0-9.]+)%.*?TNR@99\.9%=([0-9.]+)%",
            txt,
        )
        if matches:
            epochs = [int(m[0]) for m in matches]
            loss = [float(m[2]) for m in matches]
            tnr995 = [float(m[3]) for m in matches]
            tnr999 = [float(m[4]) for m in matches]
            return {
                "kind": "matcher",
                "log_file": str(log_path),
                "epochs": epochs,
                "loss": loss,
                "val_tnr995": tnr995,
                "val_tnr999": tnr999,
                "min_loss": min(loss),
                "best_tnr999": max(tnr999),
            }

    # Fallback: LCA training log (hydra.log inside Stage 04 model dir)
    hydra_log = STAGE_DIRS["04_model"] / dataset / model / "hydra.log"
    if hydra_log.is_file():
        txt = hydra_log.read_text(errors="replace")
        matches = re.findall(r"GlobalState\(step=\d+,\s*epoch=(\d+)\):\s*\{'loss':\s*([0-9.eE+-]+)", txt)
        parsed = [(int(ep), float(lv)) for ep, lv in matches if int(ep) >= 1]
        if parsed:
            epochs = [p[0] for p in parsed]
            loss = [p[1] for p in parsed]
            return {
                "kind": "lca",
                "log_file": str(hydra_log),
                "epochs": epochs,
                "loss": loss,
                "min_loss": min(loss),
            }
    return None


def _nice_log_ticks(ymin: float, ymax: float) -> list[float]:
    pool = (
        0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.08,
        0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0,
    )
    ticks = [t for t in pool if ymin <= t <= ymax]
    while len(ticks) > 7:
        ticks = ticks[::2]
    return ticks


def plot_loss_curve(
    run_keys: list[str],
    labels: list[str],
    datasets: list[str],
    output: Path,
    *,
    cms_label: str = "Private Work",
    com: float | None = None,
    legend_title: str = "Muon Gun Simulation",
    model_name: str | None = None,
    log_dir: Path | None = None,
    loss_runs: set[str] | None = None,
) -> dict | None:
    """Render CMS-style multi-model training/validation loss curve (and val TNR@99.9% curve for matchers)."""
    histories = [
        _load_model_loss_history(rk, ds, log_dir=log_dir)
        if (loss_runs is None or rk in loss_runs or Path(rk).name in loss_runs)
        else None
        for rk, ds in zip(run_keys, datasets)
    ]
    if not any(h is not None for h in histories):
        print("No training loss logs found; skipping loss_curve.png")
        return None

    fig, ax = new_figure("square")
    n_models = len(run_keys)
    max_ep = 1
    ymin = float("inf")
    ymax = 0.0
    kinds: set[str] = set()
    loss_summary: dict[str, dict] = {}
    handles: list[Line2D] = []

    all_mins = [h["min_loss"] for h in histories if h is not None]
    fmt = ".4f" if (all_mins and min(all_mins) < 0.1) else ".3f"
    for idx, (rk, lbl, hist) in enumerate(zip(run_keys, labels, histories)):
        if hist is None:
            continue
        col, _ = SERIES_STYLES[idx % len(SERIES_STYLES)]
        lw = 2.6 if idx == n_models - 1 else 2.2
        ep = np.asarray(hist["epochs"], dtype=np.int32)
        lv = np.asarray(hist["loss"], dtype=np.float64)
        max_ep = max(max_ep, int(ep.max()))
        ymin = min(ymin, float(lv.min()))
        ymax = max(ymax, float(lv.max()))
        kinds.add(hist["kind"])

        show_markers = len(ep) <= 32
        ax.plot(
            ep, lv,
            color=col, lw=lw, ls="-",
            marker="o" if show_markers else None,
            ms=4.5 if show_markers else 0,
            zorder=4 + idx,
        )
        handles.append(
            Line2D(
                [0], [0], color=col, lw=lw, ls="-",
                marker="o" if show_markers else None,
                ms=5 if show_markers else 0,
                label=f"{lbl}  (min = {hist['min_loss']:{fmt}})",
            )
        )
        loss_summary[rk] = hist

    ax.set_yscale("log")
    if max_ep <= 32:
        ax.set_xlim(0.6, max_ep + 0.4)
        step = 2 if max_ep >= 10 else 1
        ax.set_xticks(list(range(step, max_ep + 1, step)))
    else:
        ax.set_xlim(0, max_ep + 2)
    ylo = ymin * 0.90
    yhi = ymax * 1.45
    ax.set_ylim(ylo, yhi)

    ticks = _nice_log_ticks(ylo, yhi)
    if ticks:
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
        ax.yaxis.set_minor_formatter(FixedFormatter([]))

    if kinds == {"matcher"}:
        ylabel = "Focal BCE Train Loss"
    elif kinds == {"lca"}:
        ylabel = "Validation Focal BCE Loss"
    else:
        ylabel = "Focal BCE Loss"
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", which="major", labelsize=17)
    ax.grid(True, which="both", alpha=0.16)

    full_title = f"{legend_title}\n{model_name}" if model_name else legend_title
    leg = ax.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.985),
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

    out_file = save_figure(fig, output / "loss_curve.png")
    print(f"Saved {out_file}")

    # Also render per-epoch Validation TNR@99.9% convergence curve when matcher histories exist
    if any(h is not None and "val_tnr999" in h for h in histories):
        fig2, ax2 = new_figure("square")
        handles2: list[Line2D] = []
        v_min, v_max = 100.0, 0.0
        for idx, (lbl, hist) in enumerate(zip(labels, histories)):
            if hist is None or "val_tnr999" not in hist:
                continue
            col, _ = SERIES_STYLES[idx % len(SERIES_STYLES)]
            lw = 2.6 if idx == n_models - 1 else 2.2
            ep = np.asarray(hist["epochs"], dtype=np.int32)
            tnr = np.asarray(hist["val_tnr999"], dtype=np.float64)
            v_min = min(v_min, float(tnr.min()))
            v_max = max(v_max, float(tnr.max()))
            ax2.plot(ep, tnr, color=col, lw=lw, ls="-", marker="o", ms=4.5, zorder=4 + idx)
            handles2.append(
                Line2D([0], [0], color=col, lw=lw, ls="-", marker="o", ms=5, label=f"{lbl}  (best = {hist['best_tnr999']:.2f}%)")
            )
        ax2.set_xlim(0.6, max_ep + 0.4)
        step = 2 if max_ep >= 10 else 1
        ax2.set_xticks(list(range(step, max_ep + 1, step)))
        span = max(v_max - v_min, 3.0)
        ax2.set_ylim(max(0.0, np.floor((v_min - 0.35 * span) / 2.0) * 2.0), min(100.0, np.ceil((v_max + 0.15 * span) / 1.0) * 1.0))
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel(r"Val Background Rejection @ $\varepsilon_{\mathrm{S}}=99.9\%$ [%]")
        ax2.tick_params(axis="both", which="major", labelsize=17)
        ax2.grid(True, which="both", alpha=0.16)
        leg2 = ax2.legend(
            handles=handles2,
            loc="lower right",
            bbox_to_anchor=(0.98, 0.025),
            frameon=False,
            alignment="center",
            fontsize=15.5,
            title=full_title,
            title_fontsize=17,
            handlelength=1.8,
        )
        leg2._legend_box.align = "center"
        leg2.get_title().set_multialignment("center")
        _apply_cms_label(ax2, cms_label, com)
        out_tnr = save_figure(fig2, output / "val_tnr_curve.png")
        print(f"Saved {out_tnr}")

    return loss_summary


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
    ap.add_argument(
        "--roc-zoom-ymin",
        type=float,
        default=None,
        help="Optional second zoomed ROC plot (roc_comparison_zoom.png) with this y-axis minimum",
    )
    ap.add_argument("--pt-legend-pos", choices=("auto", "bottom", "middle", "top"), default="auto")
    ap.add_argument("--com", type=float, default=None, help="Optional center-of-mass energy [TeV] (omit to hide)")
    ap.add_argument("--no-com", action="store_true", help="Explicitly omit center-of-mass energy label")
    ap.add_argument("--log-dir", type=Path, default=None, help="Optional directory containing matcher stdout logs for loss_curve.png")
    ap.add_argument(
        "--loss-runs",
        nargs="+",
        default=None,
        help="Optional subset of --runs to include in loss_curve.png (preserves each run's color index)",
    )
    ap.add_argument("--loss-only", action="store_true", help="Only render loss_curve.png (and val_tnr_curve.png) without streaming H5 evaluation")
    ap.add_argument("--local-cache", type=Path, default=None, help="Optional local NVMe dir to xrdcp-stage H5 files")
    args = ap.parse_args()

    if args.labels is not None and len(args.labels) != len(args.runs):
        raise SystemExit("--labels must have the same length as --runs")
    if args.datasets is not None and len(args.datasets) != len(args.runs):
        raise SystemExit("--datasets must have the same length as --runs")

    eval_datasets = args.datasets or [None] * len(args.runs)
    resolved_ds_list = [
        ds or (rk.split("/", 1)[0] if "/" in rk else "phase2-mc")
        for rk, ds in zip(args.runs, eval_datasets)
    ]
    resolved_ds = set(resolved_ds_list)
    include_ds = len(resolved_ds) > 1
    labels = args.labels or [_default_label(rk, include_dataset=include_ds) for rk in args.runs]

    # Resolve COM: omit automatically when multiple distinct datasets/energies are compared or --no-com is set
    com = args.com
    if args.no_com:
        com = None
    elif com is None:
        coms = set()
        for ds_tag in resolved_ds_list:
            ds_yaml = CONFIGS / "datasets" / f"{ds_tag}.yaml"
            if ds_yaml.is_file():
                coms.add(float(load_yaml_config(dataset=ds_tag)["dataset"].get("com_energy", 14.0)))
        if len(coms) == 1:
            com = next(iter(coms))

    default_name = "_vs_".join(rk.replace("/", "_") for rk in args.runs)
    out_dir = args.output or (STAGE_DIRS["06_eval_model"] / "compare" / (args.name or default_name))
    out_dir.mkdir(parents=True, exist_ok=True)

    all_phase2 = all(ds_tag.startswith("phase2") for ds_tag in resolved_ds_list)
    resolved_cms = format_cms_llabel(args.cms_label, data=False, phase2=all_phase2)

    loss_run_set = set(args.loss_runs) if args.loss_runs else None

    if args.loss_only:
        loss_summary = plot_loss_curve(
            args.runs,
            labels,
            resolved_ds_list,
            out_dir,
            cms_label=resolved_cms,
            com=com,
            legend_title=args.roc_title,
            model_name=args.model_name,
            log_dir=args.log_dir,
            loss_runs=loss_run_set,
        )
        mj = out_dir / "compare_metrics.json"
        if loss_summary and mj.is_file():
            existing = json.loads(mj.read_text())
            existing["loss_history"] = loss_summary
            mj.write_text(json.dumps(existing, indent=2) + "\n")
        return 0

    entries = [
        _evaluate_run(rk, lbl, ds, local_cache=args.local_cache)
        for rk, lbl, ds in zip(args.runs, labels, eval_datasets)
    ]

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
    if args.roc_zoom_ymin is not None:
        plot_roc_comparison(
            entries,
            out_dir,
            cms_label=resolved_cms,
            com=com,
            legend_title=args.roc_title,
            model_name=args.model_name,
            xmin=args.roc_xmin,
            ymin=args.roc_zoom_ymin,
            filename="roc_comparison_zoom.png",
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
    loss_summary = plot_loss_curve(
        args.runs,
        labels,
        resolved_ds_list,
        out_dir,
        cms_label=resolved_cms,
        com=com,
        legend_title=args.roc_title,
        model_name=args.model_name,
        log_dir=args.log_dir,
        loss_runs=loss_run_set,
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
    if loss_summary:
        summary["loss_history"] = loss_summary
    (out_dir / "compare_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_dir / 'compare_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
