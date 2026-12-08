"""Model evaluation metrics, working-point calibration, and slide-style plots."""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess

import h5py
import hist
from hist.intervals import ratio_uncertainty
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

from studies.config import infer_dataset_name, load_config
from studies.h5_io import h5_num_events, is_csr_h5, iter_scored_chunks, stage_h5_to_local
from studies.paths import CONFIGS, MODEL_REPO, ROOT, STAGE_DIRS, run_key, stage_run_dir
from studies.plot_style import apply_cms_label, color_scale, format_cms_llabel, new_figure, save_figure


plt.style.use(hep.style.CMS)

PURPLE = "#7625df"
WP_COLORS = ("#55aaff", "#f49a38", "#e43d42")
THRESHOLDS = np.linspace(0, 1, 101, dtype=np.float32)


def wp_label(target: float) -> str:
    return f"{100 * target:.1f}%"


def event_counts(mask: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    ends = np.r_[0, lengths.cumsum()]
    return np.array([np.count_nonzero(mask[a:b]) for a, b in zip(ends[:-1], ends[1:])])


def binomial_rate(num: np.ndarray, den: np.ndarray, complement: bool):
    """One-sigma Clopper-Pearson interval for unweighted bin counts."""
    valid = den > 0
    n, d = num[valid], den[valid]
    if complement:
        n = d - n
    return valid, n / d, ratio_uncertainty(n, d, uncertainty_type="efficiency")


def collect(data_h5: Path, score_h5: Path, records: list[dict]):
    """Keep only bin counts and per-event multiplicities in memory."""
    h, events = defaultdict(int), defaultdict(list)
    map_label = wp_label(0.999)
    for chunk in iter_scored_chunks(data_h5, score_h5):
        score, target, pt, eta, truth, lengths = (
            chunk[key] for key in ("score", "target", "pt", "eta", "truth", "lengths")
        )
        ml = {wp_label(r["tpr_requested"]): score > r["threshold"] for r in records}
        bases = {"signal": target, "background": ~target}
        if truth is not None:
            bases.update(truth=truth, nontruth=~truth)
        for name, base in bases.items():
            h["total", name] += int(base.sum())
            curves = ml if name in ("signal", "background") else {"CMS": target, **ml}
            for xmax in (10, 100):
                edges = np.linspace(0, xmax, 21)
                h["pt", name, "den", xmax] += np.histogram(pt[base], edges)[0]
                for label, cut in curves.items():
                    h["pt", name, label, xmax] += np.histogram(pt[base & cut], edges)[0]
            map_xmax = 10 if name in ("signal", "truth") else 20
            map_edges = (np.linspace(0, map_xmax, 81), np.linspace(-3, 3, 61))
            h["map", name, "den"] += np.histogram2d(pt[base], eta[base], map_edges)[0]
            for label in ((map_label,) if name in ("signal", "background") else ("CMS", map_label)):
                h["map", name, label] += np.histogram2d(
                    pt[base & curves[label]], eta[base & curves[label]], map_edges
                )[0]
        for name, mask in (("signal", target), ("background", ~target)):
            h["roc", name] += np.histogram(score[mask], np.linspace(0, 1, 10_001))[0]
            h["score", name] += np.histogram(score[mask], np.linspace(0, 1, 21))[0]
            values = np.sort(score[mask])
            h["threshold", name] += len(values) - np.searchsorted(values, THRESHOLDS, side="right")
            for label, cut in ml.items():
                h["pass", name, label] += int(np.count_nonzero(mask & cut))
        events["tracks"].append(lengths)
        events["signal"].append(event_counts(target, lengths))
        for label, cut in ml.items():
            events[label].append(event_counts(cut, lengths))
    return h, {name: np.concatenate(parts) for name, parts in events.items()}, map_label


def calibrate_working_points(
    val_h5: Path,
    val_score_h5: Path,
    targets: tuple[float, ...] = (0.95, 0.99, 0.999),
) -> list[dict]:
    """Calibrate signal-efficiency thresholds on validation scores."""
    selected = []
    with h5py.File(val_h5, "r") as data, h5py.File(val_score_h5, "r") as prediction:
        csr_score = "score_offsets" in prediction
        n_scores = int(len(prediction["score_offsets"]) - 1) if csr_score else len(prediction["score"])
        n_data = h5_num_events(data)
        if n_scores != n_data:
            raise ValueError("Predictions cover only part of val.h5")

        if is_csr_h5(data):
            offs = np.asarray(data["track_offsets"][:], dtype=np.int64)
            step = 2048
            for start in range(0, n_scores, step):
                stop = min(start + step, n_scores)
                t0, t1 = int(offs[start]), int(offs[stop])
                target = np.asarray(data["track_is_trk_muon"][t0:t1], dtype=bool)
                if "track_is_good_track" in data:
                    mask = np.asarray(data["track_is_good_track"][t0:t1], dtype=bool)
                    if not mask.all():
                        target = target[mask]
                if csr_score:
                    so = np.asarray(prediction["score_offsets"][start : stop + 1], dtype=np.int64)
                    flat_scores = np.asarray(prediction["score"][int(so[0]) : int(so[-1])], dtype=np.float32)
                else:
                    block = prediction["score"][start:stop]
                    flat_scores = np.concatenate(block) if len(block) else np.empty(0, dtype=np.float32)
                selected.append(flat_scores[target])
        else:
            scores = prediction["score"]
            for start in range(0, n_scores, 256):
                stop = min(start + 256, n_scores)
                masks = data["track_is_good_track"][start:stop]
                targets = data["track_is_trk_muon"][start:stop]
                if csr_score:
                    so = np.asarray(prediction["score_offsets"][start : stop + 1], dtype=np.int64)
                    flat = np.asarray(prediction["score"][int(so[0]) : int(so[-1])], dtype=np.float32)
                    rel = so - so[0]
                    block = [flat[rel[i] : rel[i + 1]] for i in range(stop - start)]
                else:
                    block = scores[start:stop]
                selected.extend(
                    score[target[np.asarray(mask, bool)].astype(bool)]
                    for mask, target, score in zip(masks, targets, block)
                )
    signal = np.concatenate(selected)
    return [
        {"tpr_requested": target, "threshold": float(np.quantile(signal, 1 - target))}
        for target in targets
    ]


def ensure_predictions(model: Path, test_h5: Path, need_val: bool = True) -> tuple[Path, Path]:
    """Reuse scores for this H5 and checkpoint, or stream new predictions via Stage 05."""
    model = model.resolve()
    checkpoint = model if model.is_file() else model / "checkpoints/best.pt"
    run = checkpoint.parents[1]
    eval_tag = test_h5.parent.name
    predictions = stage_run_dir("05_predict", run_key(run), eval_tag)
    splits = (("val", test_h5.with_name("val.h5")), ("test", test_h5)) if need_val else (("test", test_h5),)
    for split, source in splits:
        output = predictions / f"{split}.h5"
        ready = False
        if output.exists():
            with h5py.File(output, "r") as scores, h5py.File(source, "r") as data:
                n_scores = int(len(scores["score_offsets"]) - 1) if "score_offsets" in scores else len(scores["score"])
                ready = (
                    Path(scores.attrs.get("source_h5", "")).resolve() == source.resolve()
                    and Path(scores.attrs.get("checkpoint", "")).resolve() == checkpoint.resolve()
                    and scores.attrs.get("precision") == "float32"
                    and n_scores == h5_num_events(data)
                    and output.stat().st_mtime_ns >= max(source.stat().st_mtime_ns, checkpoint.stat().st_mtime_ns)
                )
        if not ready:
            subprocess.run(
                [
                    str(MODEL_REPO / ".venv/bin/python"),
                    str(ROOT / "scripts/05_predict/predict.py"),
                    "-c", str(checkpoint),
                    "-s", split,
                    f"paths.{split}_file={source.resolve()}",
                    f"paths.prediction_dir={predictions}",
                    "torch.precision=float32",
                ],
                cwd=MODEL_REPO,
                env={**os.environ, "PYTHONPATH": f"src:{ROOT / 'src'}"},
                check=True,
            )
    return run, predictions


def _save(ax, name: str, output: Path, com: float, cms_label: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    apply_cms_label(ax, cms_label, data=False, com=com)
    save_figure(ax.figure, output / name)
    print(output / name)


def _roc_plots(h, labels, output: Path, com: float, sample: str, cms_label: str) -> float:
    s = h["roc", "signal"][::-1].cumsum()
    b = h["roc", "background"][::-1].cumsum()
    tpr = np.r_[0, s / s[-1]]
    fpr = np.r_[0, b / b[-1]]
    tnr = 1 - fpr
    auc = float(np.trapezoid(tpr, fpr))
    points = [
        (label, h["pass", "signal", label] / s[-1], 1 - h["pass", "background", label] / b[-1])
        for label in labels
    ]

    _, ax = new_figure("single")
    ax.plot(fpr, tpr, color=PURPLE, lw=2.5, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Background Acceptance", ylabel="Signal Efficiency")
    ax.legend(loc="lower right", title=sample)
    ax.grid(alpha=0.15)
    _save(ax, "roc.png", output, com, cms_label)

    _, ax = new_figure("single")
    ax.plot(tpr, tnr, color=PURPLE, lw=2.5, label=f"AUC = {auc:.3f}")
    for label, efficiency, rejection in points:
        ax.plot(efficiency, rejection, "ko", ms=6, label=label)
        ax.axvline(efficiency, color="0.6", ls=":", lw=1)
    lower = min(0.4, min(rejection for _, _, rejection in points) - 0.05)
    ax.set(xlim=(0.945, 1.001), ylim=(lower, 1), xlabel="Signal Efficiency", ylabel="Background Rejection")
    ax.legend(loc="lower left" if lower == 0.4 else "upper right", title="Working points")
    ax.grid(alpha=0.15)
    _save(ax, "roc_zoom.png", output, com, cms_label)

    _, ax = new_figure("single")
    x = 1 - tpr
    ax.plot(x[x > 0], tnr[x > 0], color=PURPLE, lw=2.5)
    for label, efficiency, rejection in points:
        if efficiency < 1:
            ax.plot(1 - efficiency, rejection, "ko", ms=6, label=label)
            ax.axvline(1 - efficiency, color="0.6", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set(xlim=(1, 1e-6), ylim=(0, 1), xlabel="Signal Rejection", ylabel="Background Rejection")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower left", title=sample)
    ax.grid(alpha=0.15)
    _save(ax, "roc_log.png", output, com, cms_label)
    return auc


def _score_plot(h, output: Path, com: float, sample: str, cms_label: str) -> None:
    _, ax = new_figure("single")
    for name, label, color in (("signal", "Signal", "#e43d42"), ("background", "Background", "#55aaff")):
        counts = hist.Hist(hist.axis.Regular(20, 0, 1))
        counts.view()[:] = h["score", name]
        counts.plot(ax=ax, density=True, yerr=True, histtype="step", color=color, linewidth=2, label=label)
    ax.set(xlim=(0, 1), ylim=(0, 14.5), xlabel="Score", ylabel="Normalized")
    ax.legend(loc="upper center", title=sample)
    ax.grid(alpha=0.15)
    _save(ax, "score.png", output, com, cms_label)


def _threshold_plot(h, records, output: Path, com: float, sample: str, cms_label: str) -> None:
    _, ax = new_figure("single")
    for base, label, color, invert in (
        ("signal", "TrackerMuon efficiency", "#e43d42", False),
        ("background", "Background rejection", "#55aaff", True),
    ):
        num = h["threshold", base]
        den = np.full_like(num, h["total", base])
        valid, rate, errors = binomial_rate(num, den, invert)
        ax.plot(THRESHOLDS[valid], rate, color=color, lw=2, label=label)
        ax.fill_between(THRESHOLDS[valid], rate - errors[0], rate + errors[1], color=color, alpha=0.2)
    wp = records[-1]
    ax.axvline(
        wp["threshold"], color="0.5", ls=":", lw=1.5,
        label=f"Val. {wp_label(wp['tpr_requested'])}: threshold = {wp['threshold']:.3f}",
    )
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Score threshold", ylabel="Efficiency / Rejection")
    ax.legend(loc="lower left", title=sample, fontsize=16, frameon=True, framealpha=1)
    ax.grid(alpha=0.15)
    _save(ax, "eff_threshold.png", output, com, cms_label)


def _pt_plot(h, base, curves, xmax, ylabel, invert, output: Path, name: str,
             com: float, cms_label: str, ymin: float = 0) -> None:
    edges = np.linspace(0, xmax, 21)
    centres = (edges[1:] + edges[:-1]) / 2
    den = h["pt", base, "den", xmax]
    _, ax = new_figure("single")
    for label, color, marker in curves:
        num = h["pt", base, label, xmax]
        valid, rate, errors = binomial_rate(num, den, invert)
        ax.errorbar(
            centres[valid], rate, xerr=(edges[1] - edges[0]) / 2, yerr=errors,
            fmt=marker, color=color, ms=5, lw=1, capsize=1,
            label="TrackerMuon" if label == "CMS" else rf"$\epsilon_{{\mathrm{{sig}}}}$={label}",
        )
    ax.set(xlim=(0, xmax), ylim=(ymin, 1.02), xlabel=r"Tracker Track $p_T$ [GeV]", ylabel=ylabel)
    ax.legend(loc="upper right" if invert else "lower right")
    ax.grid(alpha=0.15)
    _save(ax, name, output, com, cms_label)


def _map_plot(h, base, selected, xmax, label, output: Path, name: str,
              com: float, cms_label: str, invert: bool = False) -> None:
    pt_edges = np.linspace(0, xmax, 81)
    eta_edges = np.linspace(-3, 3, 61)
    den = h["map", base, "den"]
    num = h["map", base, selected]
    rate = np.divide(num, den, out=np.full_like(den, np.nan), where=den > 0)
    if invert:
        rate = 1 - rate
    cmap = plt.get_cmap("plasma" if invert or label == "Fake Rate" else "viridis").copy()
    cmap.set_bad("white")
    fig, ax = new_figure("single_cbar")
    # rate has shape (n_pt, n_eta) -> x = eta (eta_edges), y = pT (pt_edges)
    image = ax.pcolormesh(eta_edges, pt_edges, np.ma.masked_invalid(rate),
                          cmap=cmap, vmin=0, vmax=1, shading="auto")
    ax.set(xlim=(-3, 3), ylim=(0, xmax), xlabel=r"Tracker Track $\eta$", ylabel=r"Tracker Track $p_T$ [GeV]")
    color_scale(ax, image, label, np.linspace(0, 1, 6))
    _save(ax, name, output, com, cms_label)


def _event_plot(events, labels, output: Path, com: float, sample: str,
                phase2: bool, cms_label: str) -> None:
    items = [("Tracker Tracks (S+B)", events["tracks"], "#55aaff")]
    items += [
        (f"ML {label}", events[label], color)
        for label, color in zip(labels[::-1], ("0.55", "#a83ca8", "#f49a38"))
    ]
    items += [("Tracker Muons (S)", events["signal"], "#e43d42")]
    xmax = 2500 if phase2 else 600
    _, ax = new_figure("single")
    for label, counts, color in items:
        ax.hist(counts, bins=20, range=(0, xmax), histtype="step", density=True,
                color=color, lw=2, label=rf"{label}; $\langle N\rangle$={counts.mean():.1f}")
    ax.set(xlim=(0, xmax), ylim=(0, 0.01 if phase2 else 0.04), xlabel="Number of Objects", ylabel="Normalized")
    ax.legend(loc="upper right", title=sample, fontsize=14)
    ax.grid(alpha=0.15)
    _save(ax, "event_summary.png", output, com, cms_label)


def evaluate_predictions(
    run_tag: str,
    pred_dir: Path,
    test_h5: Path,
    *,
    val_h5: Path | None = None,
    dataset_name: str | None = None,
    wp_file: Path | None = None,
    output_dir: Path,
    cms_label: str = "Private Work",
    local_cache: Path | None = None,
) -> dict:
    """Evaluate precomputed val/test score files against dataset H5, write CMS plots and metrics.json."""
    test_h5 = test_h5.resolve()
    pred_dir = pred_dir.resolve()
    score_h5 = pred_dir / "test.h5"

    staged_test = stage_h5_to_local(test_h5, local_cache)
    with h5py.File(staged_test, "r") as data, h5py.File(score_h5, "r") as scores:
        n_scores = int(len(scores["score_offsets"]) - 1) if "score_offsets" in scores else len(scores["score"])
        if h5_num_events(data) != n_scores:
            raise ValueError("Predictions cover only part of test.h5; run scripts/05_predict/run.sh on the full split")

    output_dir.mkdir(parents=True, exist_ok=True)
    eval_tag = dataset_name or test_h5.parent.name
    ds_cfg_name = eval_tag if (CONFIGS / "datasets" / f"{eval_tag}.yaml").is_file() else infer_dataset_name(test_h5)
    cfg = load_config(dataset=ds_cfg_name)
    phase2 = cfg.get("DMR_SAMPLE_FAMILY", "phase2") == "phase2"
    com = float(cfg.get("DMR_COM_ENERGY", "14.0"))
    sample = cfg.get("DMR_SAMPLE_LABEL", r"$\mu^+\mu^- + 200\mathrm{PU}$")
    cms_label = format_cms_llabel(cms_label, data=False, phase2=phase2)

    if wp_file is not None:
        payload = json.loads(Path(wp_file).read_text())
        records = [
            {"tpr_requested": float(r["tpr_requested"]), "threshold": float(r["threshold"])}
            for r in payload["working_points"]
        ]
    else:
        val_src = (val_h5 or test_h5.with_name("val.h5")).resolve()
        staged_val = stage_h5_to_local(val_src, local_cache)
        records = calibrate_working_points(staged_val, pred_dir / "val.h5")

    h, events, map_label = collect(staged_test, score_h5, records)
    labels = [wp_label(r["tpr_requested"]) for r in records]
    ml_curves = [(label, color, "o") for label, color in zip(labels, WP_COLORS)]

    overview_dir = output_dir / "01_overview"
    presel_dir = output_dir / "02_preselection"
    truth_dir = output_dir / "03_mc_truth"

    auc = _roc_plots(h, labels, overview_dir, com, sample, cms_label)
    _score_plot(h, overview_dir, com, sample, cms_label)
    _threshold_plot(h, records, overview_dir, com, sample, cms_label)
    _event_plot(events, labels, overview_dir, com, sample, phase2, cms_label)

    for xmax, suffix in ((100, "full"), (10, "low")):
        _pt_plot(h, "signal", ml_curves, xmax, "Efficiency", False,
                 presel_dir, f"eff_pt_{suffix}.png", com, cms_label, ymin=0.8)
        _pt_plot(h, "background", ml_curves, xmax, "Background Rejection", True,
                 presel_dir, f"rej_pt_{suffix}.png", com, cms_label)
    _map_plot(h, "signal", map_label, 10, f"Signal Efficiency (ML {map_label})",
              presel_dir, "signal_eff_2d.png", com, cms_label)
    _map_plot(h, "background", map_label, 20, f"Background Rejection (ML {map_label})",
              presel_dir, "bkg_rej_2d.png", com, cms_label, invert=True)

    if ("total", "truth") in h:
        truth_curves = [("CMS", "#a83ca8", "s"), *ml_curves]
        for xmax, suffix in ((100, "full"), (10, "low")):
            _pt_plot(h, "truth", truth_curves, xmax, "Truth Muon Efficiency", False,
                     truth_dir, f"truth_eff_pt_{suffix}.png", com, cms_label)
            _pt_plot(h, "nontruth", truth_curves, xmax, "Fake Rate", False,
                     truth_dir, f"fake_rate_pt_{suffix}.png", com, cms_label)
        for base, title, xmax, stem in (("truth", "Truth Muon Efficiency", 10, "truth_eff"),
                                        ("nontruth", "Fake Rate", 20, "fake_rate")):
            _map_plot(h, base, "CMS", xmax, title, truth_dir, f"{stem}_cms_2d.png", com, cms_label)
            _map_plot(h, base, map_label, xmax, title, truth_dir, f"{stem}_ml_2d.png", com, cms_label)

    summary = {
        "run": run_tag,
        "test_h5": str(test_h5),
        "eval_dataset": eval_tag,
        "events": len(events["tracks"]),
        "good_tracks": int(h["total", "signal"] + h["total", "background"]),
        "tracker_muons": int(h["total", "signal"]),
        "auroc": auc,
        "working_points": [
            {
                **record,
                "test_efficiency": h["pass", "signal", label] / h["total", "signal"],
                "test_rejection": 1 - h["pass", "background", label] / h["total", "background"],
            }
            for record, label in zip(records, labels)
        ],
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(output_dir / "metrics.json")
    return summary


def evaluate_and_plot_model(
    model: Path,
    test_h5: Path,
    *,
    dataset_name: str | None = None,
    wp_file: Path | None = None,
    output_dir: Path | None = None,
    cms_label: str = "Private Work",
    local_cache: Path | None = None,
) -> dict:
    """Ensure Stage 05 predictions exist for `model`, then evaluate and write CMS plots + metrics.json."""
    test_h5 = test_h5.resolve()
    run, predictions = ensure_predictions(model, test_h5, need_val=(wp_file is None))
    eval_tag = test_h5.parent.name
    output = output_dir or stage_run_dir("06_eval_model", run_key(run), eval_tag)
    return evaluate_predictions(
        run_tag=str(run),
        pred_dir=predictions,
        test_h5=test_h5,
        dataset_name=dataset_name or eval_tag,
        wp_file=wp_file,
        output_dir=output,
        cms_label=cms_label,
        local_cache=local_cache,
    )
