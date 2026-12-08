#!/usr/bin/env python3
"""Multi-model summary plot: CMSSW CPU Speed-Accuracy Pareto Frontier & timing breakdown.

Reads Stage 06 metrics.json, Stage 07 model.onnx sizes, and Stage 09 resources.json
for all evaluated models under a dataset (default: phase2-mc) and generates:
  - summary_pareto.png (Left: Speed vs TNR@99.9% Pareto; Right: CMSSW CPU breakdown)
  - summary_table.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

from studies.paths import STAGE_DIRS, stage_run_dir
from studies.plot_style import new_figure, save_figure

plt.style.use(hep.style.CMS)


def _short_label(name: str) -> str:
    m = re.fullmatch(r"pre-match-(\d+)-prop-(.+)", name)
    if m:
        prop = "CMSSW" if m.group(2).lower() == "cmssw" else m.group(2)
        return f"pre-m{m.group(1)}-p{prop}"
    m = re.fullmatch(r"post-match-(\d+)-prop-(.+)", name)
    if m:
        return f"post-m{m.group(1)}-p{m.group(2)}"
    m = re.fullmatch(r"prop-oracle-match-arb-mlp-(\d+)", name)
    if m:
        return f"pre-m{m.group(1)}-pCMSSW"
    m = re.fullmatch(r"prop-resmlp-(.+)-match-arb-mlp-(\d+)", name)
    if m:
        return f"post-m{m.group(2)}-p{m.group(1)}"
    if name.lower() == "lca":
        return "LCA"
    return name


def _mod_ms(res_path: Path, label: str) -> float | None:
    if not res_path.is_file():
        return None
    r = json.loads(res_path.read_text())
    for m in r.get("modules", []):
        if m.get("label") == label and m.get("events", 0) > 0:
            return float(m["time_real"]) / float(m["events"])
    return None


def _tnr_at(metrics_path: Path, tpr: float = 0.999) -> float | None:
    if not metrics_path.is_file():
        return None
    d = json.loads(metrics_path.read_text())
    for w in d.get("working_points", []):
        if abs(float(w["tpr_requested"]) - tpr) < 1e-6:
            return 100.0 * float(w["test_rejection"])
    return None


def collect_rows(dataset: str, eval_tag: str) -> tuple[float | None, list[dict]]:
    eval_root = STAGE_DIRS["06_eval_model"] / dataset
    onnx_root = STAGE_DIRS["07_onnx"] / dataset
    cmssw_root = STAGE_DIRS["08_eval_cmssw"] / dataset

    baseline_ms: float | None = None
    rows: list[dict] = []

    if not cmssw_root.is_dir():
        return None, rows

    for run_dir in sorted(p for p in cmssw_root.iterdir() if p.is_dir()):
        name = run_dir.name
        rk = f"{dataset}/{name}"
        runs = stage_run_dir("08_eval_cmssw", rk, eval_tag) / "runs"
        if baseline_ms is None:
            baseline_ms = _mod_ms(runs / "baseline" / "resources.json", "muons1stStep")

        filt_res = runs / "cpu_filter" / "resources.json"
        if not filt_res.is_file():
            continue
        mu_ms = _mod_ms(filt_res, "muons1stStep")
        onnx_ms = _mod_ms(filt_res, "muonIdONNX")
        if mu_ms is None or onnx_ms is None:
            continue

        m_path = stage_run_dir("06_eval_model", rk, eval_tag) / "metrics.json"
        tnr999 = _tnr_at(m_path, 0.999)
        auroc = json.loads(m_path.read_text()).get("auroc") if m_path.is_file() else None
        onnx_file = onnx_root / name / "model.onnx"
        size_kb = onnx_file.stat().st_size / 1024.0 if onnx_file.is_file() else None

        rows.append(
            {
                "model": name,
                "label": _short_label(name),
                "auroc": round(float(auroc), 5) if auroc is not None else None,
                "tnr999_pct": round(float(tnr999), 2) if tnr999 is not None else None,
                "onnx_kb": round(float(size_kb), 1) if size_kb is not None else None,
                "cmssw_muons1stStep_ms": round(mu_ms, 2),
                "cmssw_muonIdONNX_ms": round(onnx_ms, 2),
                "cmssw_total_ms": round(mu_ms + onnx_ms, 2),
            }
        )

    for r in rows:
        if baseline_ms and baseline_ms > 0:
            r["speedup_vs_baseline"] = round(baseline_ms / r["cmssw_total_ms"], 3)
            r["reduction_pct"] = round(100.0 * (1.0 - r["cmssw_total_ms"] / baseline_ms), 2)
    return baseline_ms, rows


def make_summary_plot(baseline_ms: float | None, rows: list[dict], out_dir: Path, dataset: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("No completed Stage 09 cpu_filter runs found yet.")
        return

    fig, (ax1, ax2) = new_figure("wide", 1, 2)
    fig.subplots_adjust(left=0.075, right=0.97, bottom=0.13, top=0.86, wspace=0.52)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(rows), 1)))

    # Left: Speed-Accuracy Pareto (CMSSW total ms/evt vs TNR@99.9%)
    for c, r in zip(colors, rows):
        if r["tnr999_pct"] is None:
            continue
        sz = max(80.0, min(650.0, (r["onnx_kb"] or 1000.0) * 0.14))
        ax1.scatter(r["cmssw_total_ms"], r["tnr999_pct"], s=sz, color=c, alpha=0.85, edgecolors="k", lw=1.0)
        ax1.annotate(
            r.get("label", r["model"]),
            (r["cmssw_total_ms"], r["tnr999_pct"]),
            textcoords="offset points",
            xytext=(7, 5),
            fontsize=11,
        )
    if baseline_ms is not None:
        ax1.axvline(baseline_ms, color="#e53e3e", ls="--", lw=1.6, label=f"CMSSW baseline ({baseline_ms:.0f} ms/evt)")
        ax1.legend(fontsize=11.5, loc="center right")
    ax1.set_xlabel("CMSSW Total CPU Time [ms / evt]", fontsize=15)
    ax1.set_ylabel("Background Rejection @ TPR=99.9% [%]", fontsize=15)
    ax1.set_title("Speed–Accuracy Pareto Frontier (bubble = ONNX KB)", fontsize=14)
    ax1.tick_params(labelsize=13)
    ax1.grid(True, alpha=0.3)

    # Right: Stacked CMSSW CPU breakdown sorted by total ms
    ordered = sorted(rows, key=lambda x: x["cmssw_total_ms"], reverse=True)
    y_labels = [r.get("label", r["model"]) for r in ordered]
    mu_vals = [r["cmssw_muons1stStep_ms"] for r in ordered]
    ox_vals = [r["cmssw_muonIdONNX_ms"] for r in ordered]
    if baseline_ms is not None:
        y_labels.append("CMSSW baseline (no ML)")
        mu_vals.append(baseline_ms)
        ox_vals.append(0.0)

    y = np.arange(len(y_labels))
    ax2.barh(y, mu_vals, color="#3182ce", label="muons1stStep")
    ax2.barh(y, ox_vals, left=mu_vals, color="#ed8936", label="muonIdONNX (CPU)")
    for yi, m, o in zip(y, mu_vals, ox_vals):
        tot = m + o
        suffix = f" ({baseline_ms / tot:.2f}×)" if (baseline_ms and tot > 0 and o > 0) else ""
        ax2.text(tot + 18, yi, f"{tot:.0f} ms{suffix}", va="center", fontsize=11)
    ax2.set_yticks(y)
    ax2.set_yticklabels(y_labels, fontsize=11)
    ax2.set_xlim(0, max(m + o for m, o in zip(mu_vals, ox_vals)) * 1.28)
    ax2.set_xlabel("Real Time per Event [ms / evt]", fontsize=15)
    ax2.set_title("CMSSW CPU Timing Breakdown", fontsize=14)
    ax2.tick_params(axis="x", labelsize=13)
    ax2.grid(True, axis="x", alpha=0.3)
    ax2.legend(fontsize=11.5, loc="lower right")

    fig.suptitle(f"DeepMuonReco Model Comparison — {dataset}", fontsize=18, y=0.96)
    save_figure(fig, out_dir / "summary_pareto.png")

    payload = {"dataset": dataset, "baseline_muons1stStep_ms": baseline_ms, "models": rows}
    (out_dir / "summary_table.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved summary_pareto.png + summary_table.json -> {out_dir}")


def main() -> int:
    p = argparse.ArgumentParser(description="Multi-model CMSSW Speed-Accuracy Pareto summary plot.")
    p.add_argument("--dataset", default="phase2-mc")
    p.add_argument("--eval-tag", default="phase2-mc")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    out_dir = args.output or (STAGE_DIRS["08_eval_cmssw"] / args.dataset)
    baseline_ms, rows = collect_rows(args.dataset, args.eval_tag)
    make_summary_plot(baseline_ms, rows, out_dir, args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
