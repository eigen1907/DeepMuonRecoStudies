"""CMSSW FastTimerService log parsing and Muon ID timing comparison plots."""

from __future__ import annotations

from fnmatch import fnmatchcase
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Ellipse, Patch
from matplotlib.ticker import MaxNLocator
import mplhep as hep
import numpy as np

from studies.paths import METADATA, STAGE_DIRS
from studies.plot_style import apply_cms_label, new_figure, save_figure


plt.style.use(hep.style.CMS)

MODES = ("baseline", "cpu_filter", "gpu_filter")
COLORS = {"cpu": "#f49a38", "gpu": "#55aaff"}
EVENT_REPORT = re.compile(
    r"Begin processing the (\d+)(?:st|nd|rd|th) record\. Run (\d+), Event (\d+), "
    r"LumiSection (\d+) on stream (\d+)"
)
TIMING_LINE = re.compile(
    r"FastReport\s+(\S+) ms\s+(\S+) ms\s+[+-]?\d+ kB\s+[+-]?\d+ kB\s+(.+?)\s*$"
)
EVENT_TRACKS = re.compile(
    r"MuonIdONNX event:\s+run=(\d+)\s+lumi=(\d+)\s+event=(\d+)\s+"
    r"totalTracks=(\d+)\s+evaluatedTracks=(\d+)(?:\s+outerStateTracks=(\d+))?"
)
GROUPS = {
    "Tracking": ("#55aaff", ("RecoTracker", "RecoLocalTracker", "RecoPixelVertexing", "TrackingTools")),
    "Calorimetry": ("#f49a38", ("RecoLocalCalo", "RecoHGCal", "RecoEcal")),
    "Muons": ("#e43d42", ("RecoMuon", "RecoLocalMuon")),
    "Particle flow": ("#2ca089", ("RecoParticleFlow", "ParticleFlow")),
    "Egamma": ("#d6bc36", ("RecoEgamma",)),
    "Vertices / timing": ("#8c6bb1", ("RecoVertex", "RecoMTD", "RecoLocalFastTime")),
    "I/O": ("#808080", ("I/O",)),
    "Other reco": ("#b8b8b8", ()),
    "Unclassified": ("#a48061", ()),
}


def read_timing(path: Path, mode: str) -> dict:
    """Pair each FwkReport event ID with its following single-stream timer block."""
    events, pending, current = {}, None, None
    for line in path.read_text(errors="replace").splitlines():
        report = EVENT_REPORT.search(line)
        if report:
            ordinal, run, event, lumi, stream = map(int, report.groups())
            if stream != 0 or ordinal != len(events) + 1 or pending is not None:
                raise ValueError(f"{mode}: require every-event FwkReport and one stream")
            pending = (run, lumi, event)
            if pending in events:
                raise ValueError(f"{mode}: duplicate event identity {pending}")
        elif re.match(r"FastReport\s+-+ Event Summary -+", line):
            if pending is None or current is not None:
                raise ValueError(f"{mode}: event timing has no unique preceding FwkReport")
            current = {}
        elif current is not None and line.rstrip().endswith("Processes and Paths"):
            required = {"total", "muons1stStep"}
            if mode != "baseline":
                required.add("muonIdONNX")
            if set(current) != required:
                raise ValueError(f"{mode}: missing or unexpected timed modules: {current}")
            if not all(np.isfinite(value) and value >= 0 for value in current.values()) or current["total"] <= 0:
                raise ValueError(f"{mode}: invalid event timing")
            events[pending] = current
            pending, current = None, None
        elif current is not None:
            match = TIMING_LINE.fullmatch(line)
            if match and match[3] in ("total", "muons1stStep", "muonIdONNX"):
                if match[3] in current:
                    raise ValueError(f"{mode}: duplicate module in an event timing block")
                current[match[3]] = float(match[2])
    if pending is not None or current is not None or not events:
        raise ValueError(f"{mode}: incomplete or missing native event reports")
    return events


def read_event_tracks(path: Path) -> tuple[dict[tuple[int, int, int], int], dict[tuple[int, int, int], int]]:
    """Parse per-event (totalTracks, evaluatedTracks) logged by MuonIdONNXProducer."""
    total_tracks: dict[tuple[int, int, int], int] = {}
    eval_tracks: dict[tuple[int, int, int], int] = {}
    if not path.is_file():
        return total_tracks, eval_tracks
    for line in path.read_text(errors="replace").splitlines():
        match = EVENT_TRACKS.search(line)
        if match:
            key = (int(match[1]), int(match[2]), int(match[3]))
            total_tracks[key] = int(match[4])
            eval_tracks[key] = int(match[5])
    return total_tracks, eval_tracks


def read_runs(directory: Path) -> tuple[dict, float]:
    """Load baseline + cpu_filter (and gpu_filter when present with matching input) on the same events."""
    active_modes = ["baseline", "cpu_filter"]
    gpu_settings_path = directory / "gpu_filter" / "settings.txt"
    base_settings_path = directory / "baseline" / "settings.txt"
    if gpu_settings_path.is_file() and base_settings_path.is_file():
        b_s = dict(line.split("=", 1) for line in base_settings_path.read_text().splitlines())
        g_s = dict(line.split("=", 1) for line in gpu_settings_path.read_text().splitlines())
        if b_s.get("input") == g_s.get("input") and b_s.get("maxEvents") == g_s.get("maxEvents"):
            active_modes.append("gpu_filter")
    runs, settings = {}, {}
    for mode in active_modes:
        folder = directory / mode
        settings[mode] = dict(
            line.split("=", 1) for line in (folder / "settings.txt").read_text().splitlines()
        )
        expected_backend = "none" if mode == "baseline" else ("cuda" if mode.startswith("gpu_") else "cpu")
        if settings[mode].get("mode") != mode or settings[mode].get("backend") != expected_backend:
            raise ValueError(f"{mode}: recorded case or backend does not match its directory")
        events = read_timing(folder / "run.log", mode)
        summary = json.loads((folder / "resources.json").read_text())
        completed = summary["total"]["events"]
        requested = int(settings[mode]["maxEvents"])
        if len(events) != completed or (requested > 0 and completed != requested):
            raise ValueError(f"{mode}: requested, native and completed event counts disagree")
        modules = {module["label"]: module for module in summary["modules"]}
        if modules.get("recoProducts", {}).get("events") != completed:
            raise ValueError(f"{mode}: full reconstruction products were not consumed on all events")
        labels = ["muons1stStep"] + ([] if mode == "baseline" else ["muonIdONNX"])
        for label in labels:
            module = modules.get(label)
            if module is None or module["events"] != completed:
                raise ValueError(f"{mode}: {label} did not run on all events")
            reported = sum(event[label] for event in events.values())
            if abs(reported - module["time_real"]) > 0.051 * completed:
                raise ValueError(f"{mode}: native and JSON module times disagree for {label}")
        reported = sum(event["total"] for event in events.values())
        processing = sum(
            module["time_real"]
            for module in summary["modules"]
            if module["type"] not in ("eventsetup", "other", "idle")
        )
        if abs(reported - processing) > 0.051 * completed:
            raise ValueError(f"{mode}: native and JSON event totals disagree")
        total_trks, eval_trks = read_event_tracks(folder / "run.log")
        runs[mode] = {
            "modules": summary["modules"],
            "event_ms": {key: row["total"] for key, row in events.items()},
            "muon_ms": {key: row["muons1stStep"] for key, row in events.items()},
            "onnx_ms": {key: row.get("muonIdONNX", 0.0) for key, row in events.items()},
            "chain_ms": {
                key: row["muons1stStep"] + row.get("muonIdONNX", 0.0) for key, row in events.items()
            },
            "total_tracks": total_trks,
            "eval_tracks": eval_trks,
        }
    for name in ("input", "maxEvents"):
        values = {setting.get(name) for setting in settings.values()}
        if len(values) != 1 or None in values or "" in values:
            raise ValueError(f"Run settings differ or are missing: {name}")
    onnx_modes = [m for m in active_modes if m != "baseline"]
    thrs = {settings[m].get("threshold") for m in onnx_modes}
    if len(thrs) != 1 or None in thrs or "" in thrs:
        raise ValueError("Run settings differ or are missing: threshold")
    hashes = {settings[mode].get("modelSHA256") for mode in onnx_modes}
    if len(hashes) != 1 or None in hashes or "" in hashes:
        raise ValueError("All ONNX runs must use the same recorded model")
    keys = set(runs["baseline"]["event_ms"])
    if any(set(run["event_ms"]) != keys for run in runs.values()):
        raise ValueError("Event identities differ between cases")
    # Share per-event track counts from any ONNX log (identical input events) onto baseline/other modes.
    shared_tot: dict[tuple[int, int, int], int] = {}
    shared_eval: dict[tuple[int, int, int], int] = {}
    for candidate_mode in (*onnx_modes, "cpu_nonfilter", "gpu_nonfilter"):
        if candidate_mode in runs and keys.issubset(runs[candidate_mode]["eval_tracks"]):
            shared_tot = runs[candidate_mode]["total_tracks"]
            shared_eval = runs[candidate_mode]["eval_tracks"]
            break
        cand_log = directory / candidate_mode / "run.log"
        if cand_log.is_file():
            ct, ce = read_event_tracks(cand_log)
            if keys.issubset(ce):
                shared_tot, shared_eval = ct, ce
                break
    if shared_eval:
        for run in runs.values():
            if not keys.issubset(run["eval_tracks"]):
                run["total_tracks"] = {k: shared_tot[k] for k in keys}
                run["eval_tracks"] = {k: shared_eval[k] for k in keys}
    threshold = float(settings["cpu_filter"]["threshold"])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("The threshold must be a probability between 0 and 1")
    return runs, threshold


def resolve_working_point_tpr(input_dir: Path, threshold: float) -> float | None:
    """Resolve requested signal-efficiency working point matching ``threshold`` from Stage 06/07 metadata."""
    # Expected layout: .../08_eval_cmssw/<train_ds>/<model>[/on_<eval_ds>]/runs
    candidates: list[Path] = []
    parts = input_dir.resolve().parts
    if "08_eval_cmssw" in parts:
        idx = parts.index("08_eval_cmssw")
        rel = parts[idx + 1 :]
        if len(rel) >= 2:
            run_key = Path(rel[0]) / rel[1]
            candidates.extend([
                STAGE_DIRS["07_onnx"] / run_key / "working_points.json",
                STAGE_DIRS["06_eval_model"] / run_key / "metrics.json",
                STAGE_DIRS["07_onnx"] / run_key / "onnx_meta.json",
            ])
            if len(rel) >= 3 and rel[2].startswith("on_"):
                candidates.insert(1, STAGE_DIRS["06_eval_model"] / run_key / rel[2] / "metrics.json")
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        wps = data.get("working_points")
        if isinstance(wps, list):
            for wp in wps:
                if "threshold" in wp and "tpr_requested" in wp:
                    if np.isclose(float(wp["threshold"]), threshold, rtol=0.0, atol=1e-4):
                        return float(wp["tpr_requested"])
    if np.isclose(threshold, 0.38735, rtol=0, atol=1e-8):
        return 0.999
    return None


def working_point_label(threshold: float, tpr: float | None = None) -> str:
    if tpr is not None:
        return rf"$\epsilon_{{\mathrm{{sig}}}} = {100.0 * tpr:g}\%$"
    if np.isclose(threshold, 0.38735, rtol=0, atol=1e-8):
        return r"$\epsilon_{\mathrm{sig}} = 99.9\%$"
    return f"Threshold = {threshold:g}"


def _save(ax, output: Path, name: str, cms_label: str, right_ax=None, com: float = 14, is_data: bool = False) -> None:
    com_txt = f"({com:g} TeV)"
    is_long = cms_label.startswith("Phase 2")
    base_fs = 20 if right_ax is not None else (21 if is_long else 24)
    apply_cms_label(
        ax,
        cms_label,
        data=is_data,
        com=com,
        rlabel="" if right_ax is not None else None,
        fontsize=base_fs,
    )
    if right_ax is not None:
        if hasattr(hep.label, "lumitext"):
            hep.label.lumitext(com_txt, ax=right_ax, fontsize=20)
        else:
            right_ax.set_title(com_txt, loc="right", fontsize=20)
    filename = save_figure(ax.figure, output / f"{name}.png")
    print(filename)


def timing_plot(runs: dict, threshold: float, output: Path, cms_label: str = "Private Work", com: float = 14, is_data: bool = False, wp_tpr: float | None = None) -> None:
    keys = sorted(runs["baseline"]["muon_ms"])
    baseline = np.array([runs["baseline"]["muon_ms"][key] for key in keys])
    if np.any(baseline <= 0):
        raise ValueError("Baseline Muon ID time must be positive for event-paired ratios")
    _, ax = new_figure("single")
    ratios = []
    ax.axhline(1, color="0.6", ls="--", lw=1)
    for device, marker in (("cpu", "o"), ("gpu", "s")):
        if f"{device}_filter" not in runs:
            continue
        values = np.array([runs[device + "_filter"]["chain_ms"][key] for key in keys]) / baseline
        ratios.extend(values)
        ax.scatter(baseline, values, s=18, marker=marker, color=COLORS[device],
                   edgecolors="none", alpha=0.65, label=device.upper())
    ax.set(xlim=(baseline.min() * 0.9, baseline.max() * 1.05), ylim=(0, max(1, max(ratios)) * 1.2),
           xlabel="Baseline [ms]", ylabel="Filtered / Baseline")
    ax.text(0.04, 0.95, f"Events: {len(keys):,}\n{working_point_label(threshold, wp_tpr)}",
            transform=ax.transAxes, va="top", fontsize=19)
    ax.legend(loc="lower right", fontsize=21, markerscale=1.7,
              title="Filtered = MuonIdProducer + ONNX", title_fontsize=12)
    ax.grid(alpha=0.2, ls=":")
    _save(ax, output, "paired_timing", cms_label, com=com, is_data=is_data)


def distribution_plot(runs: dict, threshold: float, output: Path, cms_label: str = "Private Work", com: float = 14, is_data: bool = False, wp_tpr: float | None = None) -> None:
    keys = sorted(runs["baseline"]["muon_ms"])
    devices = [d for d in ("cpu", "gpu") if f"{d}_filter" in runs]
    active_modes = ["baseline"] + [f"{d}_filter" for d in devices]
    times = {mode: np.array([runs[mode]["chain_ms"][key] for key in keys], dtype=float) for mode in active_modes}
    baseline = times["baseline"]
    b_mean = float(baseline.mean())
    hi = max(float(np.percentile(values, 99.8)) if len(values) >= 50 else float(values.max()) for values in times.values())
    bins = np.linspace(0.0, hi * 1.08, 29)

    _, ax = new_figure("single")
    curves: list[tuple[str, np.ndarray, str]] = [
        (f"MuonIdProducer ({b_mean:.1f} ms)", baseline, "#4c8bf5"),
    ]
    dev_colors = {"cpu": "#f49a38", "gpu": "#2ca089"}
    for device in devices:
        run = runs[f"{device}_filter"]
        vals = times[f"{device}_filter"]
        muon_mean = float(np.mean([run["muon_ms"][key] for key in keys]))
        onnx_mean = float(np.mean([run["onnx_ms"][key] for key in keys]))
        lbl = f"MuonIdProducer + ONNX ({device})\n({muon_mean:.1f} + {onnx_mean:.1f} ms)"
        curves.append((lbl, vals, dev_colors[device]))

    peak = 0.0
    for label, values, color in curves:
        weights = np.full(len(values), 1.0 / max(len(values), 1), dtype=float)
        ax.hist(values, bins=bins, weights=weights, histtype="stepfilled", alpha=0.12, color=color)
        counts, _, _ = ax.hist(values, bins=bins, weights=weights, histtype="step", lw=2.4, color=color, label=label)
        peak = max(peak, float(counts.max()))

    ax.set(
        xlabel="Time [ms]",
        ylabel="Normalized",
        xlim=(bins[0], bins[-1]),
        ylim=(0.0, max(peak, 1e-3) * 1.32),
    )
    wp_txt = working_point_label(threshold, wp_tpr)
    leg = ax.legend(
        loc="upper right",
        fontsize=14.5,
        frameon=True,
        framealpha=0.92,
        title=f"Working Point: {wp_txt}",
        title_fontsize=15.5,
    )
    leg._legend_box.align = "left"
    ax.grid(alpha=0.25, ls=":")
    _save(ax, output, "timing_distribution", cms_label, com=com, is_data=is_data)


def group_modules(modules: list[dict]) -> dict[str, list[tuple[str, float]]]:
    """Use the pinned CMS Circles Phase-II label-to-package table; retain unknowns."""
    packages = json.loads((METADATA / "benchmark_groups.json").read_text())
    packages["muonIdONNX"] = "RecoMuon|MuonIdentification"
    wildcards = [(pattern, package) for pattern, package in packages.items() if "*" in pattern]
    grouped: dict[str, list[tuple[str, float]]] = {}
    for module in modules:
        if not module["label"] or module["time_real"] <= 0 or module["type"] in (
            "eventsetup", "other", "idle", "PathStatusInserter", "TriggerResultInserter",
            "AsciiOutputModule", "PoolOutputModule",
        ):
            continue
        label = module["label"].split("@", 1)[0]
        package = packages.get(label)
        if package is None:
            package = next((value for pattern, value in wildcards if fnmatchcase(label, pattern)), None)
        group = "Unclassified" if package is None else "Other reco"
        for name, (_, prefixes) in GROUPS.items():
            if package is not None and package.split("|", 1)[0] in prefixes:
                group = name
                break
        grouped.setdefault(group, []).append((module["label"], module["time_real"]))
    return grouped


def _wrap_module_label(label: str, max_chars: int = 13) -> str:
    """Wrap camelCase CMSSW module labels into compact lines that fit cleanly inside the outer sunburst ring."""
    tokens = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z]|\b)", label)
    if not tokens:
        return label
    lines: list[str] = []
    cur = ""
    for tok in tokens:
        if cur and len(cur) + len(tok) > max_chars:
            lines.append(cur)
            cur = tok
        else:
            cur += tok
    if cur:
        lines.append(cur)
    if len(lines) > 3:
        lines = lines[:2] + ["".join(lines[2:])]
    return "\n".join(lines)


def _draw_single_sunburst(
    run: dict,
    *,
    title: str,
    subtitle: str,
    out_path: Path,
    targets: set[str],
) -> None:
    """Draw a clean non-CMS-style 2-ring module-time sunburst for a single benchmark mode."""
    groups = sorted(group_modules(run["modules"]).items(), key=lambda item: -sum(v for _, v in item[1]))
    totals = [sum(value for _, value in members) for _, members in groups]
    total = sum(totals)
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"No valid module resources for sunburst ({title})")

    n_events = max(len(run["event_ms"]), 1)
    leaves, values, colors, leaf_groups = [], [], [], []
    target_palette = {
        "muons1stStep": np.array(matplotlib.colors.to_rgb("#b81d24")),
        "muonIdONNX": np.array(matplotlib.colors.to_rgb("#ff7b54")),
    }
    for group, members in groups:
        selected = [(label, value) for label, value in members if value >= 0.03 * total or label in targets]
        selected.sort(key=lambda item: -item[1])
        remainder = sum(value for _, value in members) - sum(value for _, value in selected)
        if remainder > 1e-8:
            selected.append(("Other", remainder))
        for index, (label, value) in enumerate(selected):
            leaves.append(label)
            values.append(value)
            leaf_groups.append(group)
            if label in target_palette:
                colors.append(target_palette[label])
            else:
                base = np.array(matplotlib.colors.to_rgb(GROUPS[group][0]))
                tint = 0.38 if (group == "Muons" and label == "Other") else 0.16 * (index % 3)
                colors.append(base + (1.0 - base) * tint)

    with plt.style.context("default"):
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.facecolor": "white",
            "figure.facecolor": "white",
        })
        fig, ax = new_figure("wide")
        fig.subplots_adjust(left=0.04, right=0.64, bottom=0.09, top=0.86)
        ax.set_aspect("equal")

        inner, _ = ax.pie(
            totals,
            radius=0.76,
            colors=[GROUPS[name][0] for name, _ in groups],
            startangle=90,
            counterclock=False,
            wedgeprops=dict(width=0.34, edgecolor="white", linewidth=1.6),
        )
        outer, _ = ax.pie(
            values,
            radius=1.12,
            colors=colors,
            startangle=90,
            counterclock=False,
            wedgeprops=dict(width=0.35, edgecolor="white", linewidth=1.2),
        )

        # Inner ring subsystem labels
        for wedge, (name, _), value in zip(inner, groups, totals):
            if value < 0.092 * total:
                continue
            angle = np.deg2rad(0.5 * (wedge.theta1 + wedge.theta2))
            ax.text(
                0.59 * np.cos(angle),
                0.59 * np.sin(angle),
                name.replace(" / ", "/\n").replace(" ", "\n"),
                ha="center",
                va="center",
                fontsize=11.5 if value >= 0.11 * total else 10.0,
                fontweight="semibold",
                color="#1a1a1a",
            )

        # Outer ring module labels (strictly inside ring for non-target wide wedges) + callouts for targets
        target_callouts: list[tuple[float, str, float]] = []
        for wedge, label, value in zip(outer, leaves, values):
            mid_deg = 0.5 * (wedge.theta1 + wedge.theta2)
            if label in targets:
                target_callouts.append((mid_deg, label, value))
                continue
            if label == "Other" or value < 0.03 * total:
                continue
            rad = np.deg2rad(mid_deg)
            rotation = mid_deg + (180.0 if 90.0 < mid_deg % 360.0 < 270.0 else 0.0)
            ax.text(
                0.945 * np.cos(rad),
                0.945 * np.sin(rad),
                _wrap_module_label(label, max_chars=12),
                ha="center",
                va="center",
                rotation=rotation,
                rotation_mode="anchor",
                fontsize=7.8,
                linespacing=0.95,
                color="#1a1a1a",
            )

        # Clean external leader callouts for highlighted muon modules (muons1stStep, muonIdONNX)
        if target_callouts:
            # Order from top to bottom along the left side so stacked callouts never cross or collide
            target_callouts.sort(key=lambda item: -np.sin(np.deg2rad(item[0])))
            placed_y: list[float] = []
            for mid_deg, label, value in target_callouts:
                rad = np.deg2rad(mid_deg)
                wx, wy = 1.11 * np.cos(rad), 1.11 * np.sin(rad)
                on_left = np.cos(rad) <= 0.15
                tx = -1.24 if on_left else 1.24
                ty = max(-1.12, min(1.24, 1.24 * np.sin(rad)))
                for py in placed_y:
                    if abs(ty - py) < 0.24:
                        ty = py - 0.24 if ty <= py else py + 0.24
                placed_y.append(ty)
                ms = value / n_events
                pct = 100.0 * value / total
                edge_col = "#8f141a" if label == "muons1stStep" else "#c94c1a"
                ax.annotate(
                    f"{label}\n{ms:.1f} ms ({pct:.2f}%)",
                    xy=(wx, wy),
                    xytext=(tx, ty),
                    ha="right" if on_left else "left",
                    va="center",
                    fontsize=10.5,
                    fontweight="semibold",
                    color=edge_col,
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=edge_col, lw=1.2, alpha=0.96),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", color=edge_col, lw=1.3,
                                    connectionstyle="arc3,rad=0.08"),
                    zorder=10,
                )

        mean_seconds = total / n_events / 1000.0
        ax.text(
            0.0,
            0.06,
            f"{mean_seconds:.2f} s/event",
            ha="center",
            va="center",
            fontsize=14.0,
            fontweight="bold",
            color="#1a1a1a",
        )
        ax.text(
            0.0,
            -0.08,
            "Module-time sum",
            ha="center",
            va="center",
            fontsize=11.0,
            color="#555555",
        )
        ax.set_xlim(-1.95, 1.32)
        ax.set_ylim(-1.26, 1.36)
        ax.axis("off")

        handles = [
            Patch(
                facecolor=GROUPS[name][0],
                edgecolor="white",
                label=f"{name}: {100.0 * value / total:.1f}% ({value / n_events / 1000.0:.2f} s)",
            )
            for (name, _), value in zip(groups, totals)
        ]
        leg = ax.legend(
            handles=handles,
            loc="center left",
            bbox_to_anchor=(0.94, 0.50),
            frameon=False,
            fontsize=13.5,
            title="Subsystems",
            title_fontsize=14.5,
            labelspacing=0.65,
        )
        leg._legend_box.align = "left"
        leg.get_title().set_fontweight("bold")
        for text_obj, (name, _) in zip(leg.get_texts(), groups):
            if name == "Muons":
                text_obj.set_fontweight("bold")
                text_obj.set_color("#b81d24")

        fig.suptitle(title, x=0.50, y=0.965, fontsize=20, fontweight="bold", color="#1a1a1a")
        fig.text(0.50, 0.915, subtitle, ha="center", va="top", fontsize=13, color="#444444")
        fig.text(
            0.50,
            0.03,
            "Σ module wall times incl. I/O  |  inner ring = subsystem, outer ring = module",
            ha="center",
            va="bottom",
            fontsize=11.5,
            color="#555555",
        )
        filename = save_figure(fig, out_path)
        print(filename)


def sunburst_plot(runs: dict, threshold: float, output: Path, cms_label: str = "Private Work", com: float = 14, is_data: bool = False, wp_tpr: float | None = None) -> None:
    """Render separate non-CMS-style module-time sunbursts for baseline and each ONNX filter mode."""
    n_events = len(runs["baseline"]["event_ms"])
    wp_txt = working_point_label(threshold, wp_tpr)

    _draw_single_sunburst(
        runs["baseline"],
        title="MuonIdProducer",
        subtitle=f"CMSSW Full Reconstruction Module-Time Breakdown  |  Events: {n_events:,}",
        out_path=output / "timing_sunburst_baseline.png",
        targets={"muons1stStep"},
    )

    for mode_key, tag, suffix in (
        ("cpu_filter", "CPU", "onnx_cpu"),
        ("gpu_filter", "GPU", "onnx_gpu"),
    ):
        if mode_key not in runs:
            continue
        _draw_single_sunburst(
            runs[mode_key],
            title=f"MuonIdProducer + ONNX ({tag})",
            subtitle=f"CMSSW Full Reconstruction Module-Time Breakdown  |  Events: {n_events:,}  |  {wp_txt}",
            out_path=output / f"timing_sunburst_{suffix}.png",
            targets={"muons1stStep", "muonIdONNX"},
        )


def _cov_ellipse_params(x: np.ndarray, y: np.ndarray, confidence: float = 0.95) -> tuple[float, float, float, float, float, float, float] | None:
    """Return (mx, my, width, height, angle_deg, rx_bound, ry_bound) for a robust 2D confidence ellipse.

    Trims extreme single-event OS/cold-start timing outliers (> 99.5th percentile in y when N >= 50)
    before fitting the covariance ellipse so a stray jitter spike cannot distort the contour.
    """
    if len(x) < 3 or np.std(x) <= 0 or np.std(y) <= 0:
        return None
    if len(x) >= 50:
        y_cap = float(np.percentile(y, 99.5))
        keep = y <= y_cap
        if int(np.count_nonzero(keep)) >= 10:
            x, y = x[keep], y[keep]
    cov = np.cov(x, y)
    if not np.all(np.isfinite(cov)):
        return None
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 0.0)
    chi2_val = float(-2.0 * np.log(1.0 - confidence))
    a = float(np.sqrt(chi2_val * vals[1]))
    b = float(np.sqrt(chi2_val * vals[0]))
    theta = float(np.arctan2(vecs[1, 1], vecs[0, 1]))
    rx = float(np.hypot(a * np.cos(theta), b * np.sin(theta)))
    ry = float(np.hypot(a * np.sin(theta), b * np.cos(theta)))
    return float(np.mean(x)), float(np.mean(y)), 2.0 * a, 2.0 * b, float(np.degrees(theta)), rx, ry


def _add_scatter_with_ellipse(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    *,
    dot_color: str,
    fill_color: str,
    edge_color: str,
    label: str | None = None,
    confidence: float = 0.95,
    zorder_base: int = 2,
) -> tuple[float, float, float, float]:
    """Draw scatter points + shaded 2D covariance confidence ellipse; return robust (xmin, xmax, ymin, ymax)."""
    if len(x) >= 50:
        xmin, xmax = float(np.percentile(x, 0.5)), float(np.percentile(x, 99.5))
        ymin, ymax = float(np.percentile(y, 0.5)), float(np.percentile(y, 99.5))
    else:
        xmin, xmax = float(np.min(x)), float(np.max(x))
        ymin, ymax = float(np.min(y)), float(np.max(y))
    params = _cov_ellipse_params(x, y, confidence=confidence)
    if params is not None:
        mx, my, w, h, ang, rx, ry = params
        ax.add_patch(
            Ellipse(
                (mx, my), width=w, height=h, angle=ang,
                facecolor=to_rgba(fill_color, 0.26), edgecolor="none", zorder=zorder_base,
            )
        )
        ax.add_patch(
            Ellipse(
                (mx, my), width=w, height=h, angle=ang,
                facecolor="none", edgecolor=edge_color, lw=3.0, zorder=zorder_base + 2,
            )
        )
        xmin, xmax = min(xmin, mx - rx), max(xmax, mx + rx)
        ymin, ymax = min(ymin, my - ry), max(ymax, my + ry)
    ax.scatter(
        x, y, s=24, color=dot_color, edgecolors="none", alpha=0.85,
        label=label, zorder=zorder_base + 1,
    )
    return xmin, xmax, ymin, ymax


def _plot_time_vs_count(
    runs: dict,
    threshold: float,
    output: Path,
    *,
    track_key: str,
    xlabel: str,
    prefix: str,
    cms_label: str = "Private Work",
    com: float = 14,
    is_data: bool = False,
    wp_tpr: float | None = None,
) -> None:
    """Plot per-event Time Usage [ms] vs a track-multiplicity key with 95% confidence ellipses."""
    keys = sorted(runs["baseline"]["muon_ms"])
    if not keys or not all(k in runs["baseline"].get(track_key, {}) for k in keys):
        return

    x_base = np.array([runs["baseline"][track_key][k] for k in keys], dtype=float)
    y_base = np.array([runs["baseline"]["muon_ms"][k] for k in keys], dtype=float)

    # 1. Baseline-only Time Usage vs Track Count (matches reference CMS style)
    b_mean = float(np.mean(y_base))
    _, ax = new_figure("single")
    xmin, xmax, ymin, ymax = _add_scatter_with_ellipse(
        ax, x_base, y_base,
        dot_color="#648eff", fill_color="#d88ec4", edge_color="#6e145b",
        label=f"MuonIdProducer ({b_mean:.1f} ms)",
        confidence=0.95, zorder_base=2,
    )
    dx = max(xmax - xmin, 1.0)
    dy = max(ymax - ymin, 1.0)
    ax.set(
        xlim=(max(0.0, xmin - 0.10 * dx), xmax + 0.12 * dx),
        ylim=(max(0.0, ymin - 0.10 * dy), ymax + 0.18 * dy),
        xlabel=xlabel,
        ylabel="Time Usage [ms]",
    )
    ax.legend(
        loc="upper left", fontsize=16, markerscale=1.6, frameon=True, framealpha=0.9,
    )
    ax.grid(True, alpha=0.45, ls="--", zorder=0)
    _save(ax, output, f"{prefix}_baseline", cms_label, com=com, is_data=is_data)

    # 2. Baseline vs Filtered (MuonIdProducer + ONNX) overlay comparison
    _, ax = new_figure("single")
    bounds = [
        _add_scatter_with_ellipse(
            ax, x_base, y_base,
            dot_color="#648eff", fill_color="#d88ec4", edge_color="#6e145b",
            label=f"MuonIdProducer ({b_mean:.1f} ms)",
            confidence=0.95, zorder_base=2,
        )
    ]
    styles = (
        ("cpu_filter", "CPU", "#f49a38", "#f6be7a", "#b84a00"),
        ("gpu_filter", "GPU", "#2ca089", "#7ed4c2", "#0d5c4d"),
    )
    for mode, tag, dcol, fcol, ecol in styles:
        if mode not in runs:
            continue
        y_f = np.array([runs[mode]["chain_ms"][k] for k in keys], dtype=float)
        f_mean = float(np.mean(y_f))
        speedup = b_mean / f_mean if f_mean > 0 else float("nan")
        bounds.append(
            _add_scatter_with_ellipse(
                ax, x_base, y_f,
                dot_color=dcol, fill_color=fcol, edge_color=ecol,
                label=f"MuonIdProducer + ONNX {tag} ({f_mean:.1f} ms, {speedup:.2f}x)",
                confidence=0.95, zorder_base=6,
            )
        )
    xmin = min(b[0] for b in bounds)
    xmax = max(b[1] for b in bounds)
    ymin = min(b[2] for b in bounds)
    ymax = max(b[3] for b in bounds)
    dx = max(xmax - xmin, 1.0)
    dy = max(ymax - ymin, 1.0)
    ax.set(
        xlim=(max(0.0, xmin - 0.10 * dx), xmax + 0.12 * dx),
        ylim=(max(0.0, ymin - 0.06 * dy), ymax + 0.24 * dy),
        xlabel=xlabel,
        ylabel="Time Usage [ms]",
    )
    ax.legend(
        loc="upper left", fontsize=16, markerscale=1.6, frameon=True, framealpha=0.9,
    )
    ax.grid(True, alpha=0.45, ls="--", zorder=0)
    _save(ax, output, prefix, cms_label, com=com, is_data=is_data)


def time_vs_ntracks_plot(
    runs: dict,
    threshold: float,
    output: Path,
    cms_label: str = "Private Work",
    com: float = 14,
    is_data: bool = False,
    wp_tpr: float | None = None,
) -> None:
    """Plot Time Usage [ms] vs both Number of Tracks (total) and Number of Good Tracks."""
    keys = sorted(runs["baseline"]["muon_ms"])
    if not keys or not all(k in runs["baseline"].get("eval_tracks", {}) for k in keys):
        print("Skipping time_vs_ntracks plots: no per-event MuonIdONNX track logs found.")
        return
    _plot_time_vs_count(
        runs, threshold, output,
        track_key="total_tracks", xlabel="Number of Tracks", prefix="time_vs_ntracks",
        cms_label=cms_label, com=com, is_data=is_data, wp_tpr=wp_tpr,
    )
    _plot_time_vs_count(
        runs, threshold, output,
        track_key="eval_tracks", xlabel="Number of Good Tracks", prefix="time_vs_ngoodtracks",
        cms_label=cms_label, com=com, is_data=is_data, wp_tpr=wp_tpr,
    )


def plot_benchmark_suite(
    input_dir: Path,
    output_dir: Path,
    cms_label: str = "Private Work",
    com: float = 14,
    is_data: bool = False,
) -> None:
    runs, threshold = read_runs(input_dir)
    wp_tpr = resolve_working_point_tpr(input_dir, threshold)
    output_dir.mkdir(parents=True, exist_ok=True)
    timing_plot(runs, threshold, output_dir, cms_label=cms_label, com=com, is_data=is_data, wp_tpr=wp_tpr)
    distribution_plot(runs, threshold, output_dir, cms_label=cms_label, com=com, is_data=is_data, wp_tpr=wp_tpr)
    sunburst_plot(runs, threshold, output_dir, cms_label=cms_label, com=com, is_data=is_data, wp_tpr=wp_tpr)
    time_vs_ntracks_plot(runs, threshold, output_dir, cms_label=cms_label, com=com, is_data=is_data, wp_tpr=wp_tpr)
    for obsolete in ("onnx_timing.png", "muon_retention_pt.png", "timing_sunburst.png"):
        (output_dir / obsolete).unlink(missing_ok=True)
