#!/usr/bin/env python3
"""Stage 06 (Propagator): Multi-model direct cylindrical residual & Delta R comparison plots.

Evaluates 2+ trained Propagator checkpoints in a single streaming pass over Stage 02
test.h5 and overlays direct CMSSW - ML residuals for all 10 cylindrical outputs
{r, phi, z, d_r, d_phi, d_z, sigma_r, sigma_phi, sigma_z, p_reach} plus CMS angular
distances Delta R_pos and Delta R_dir across all tracks under:
    output/06_eval_prop_model/compare/<name>/
        ├── compare_metrics.json
        ├── compare_cache.npz
        ├── delta_R_pos.png       (CMS angular distance Delta R_pos(CMSSW, ML))
        ├── delta_R_dir.png       (CMS direction angular distance Delta R_dir(CMSSW, ML))
        ├── delta_r.png           (Endcap: r_CMSSW - r_ML [cm])
        ├── delta_phi.png         (All surfaces: phi_CMSSW - phi_ML [rad or mrad])
        ├── delta_z.png           (Barrel: z_CMSSW - z_ML [cm])
        ├── delta_dr.png          (d_{r,CMSSW} - d_{r,ML})
        ├── delta_dphi.png        (d_{phi,CMSSW} - d_{phi,ML})
        ├── delta_dz.png          (d_{z,CMSSW} - d_{z,ML})
        ├── delta_sigma_r.png     (Endcap: sigma_{r,CMSSW} - sigma_{r,ML} [cm])
        ├── delta_sigma_phi.png   (All surfaces: sigma_{phi,CMSSW} - sigma_{phi,ML} [cm])
        ├── delta_sigma_z.png     (Barrel: sigma_{z,CMSSW} - sigma_{z,ML} [cm])
        ├── reach_dist.png        (p_reach log scale: Reached solid vs Not reached dashed)
        ├── reach_dist_linear.png (p_reach linear scale: Reached solid vs Not reached dashed)
        └── reach_roc.png         (ROC: TPR vs FPR [log x] with AUROC)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
import mplhep as hep
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from studies.config import load_config
from studies.h5_io import stage_h5_to_local
from studies.paths import ROOT, STAGE_DIRS, stage_run_dir
from studies.plot_style import apply_cms_label, format_cms_llabel, new_figure, save_figure
from studies.propagator.models import build_propagator
from studies.propagator.physics import (
    N_BARREL,
    N_SURFACES,
    encode_prop_targets,
    load_track_outer_cyl_np,
    prop_h5_prefix,
    wrap_angle_safe,
)

plt.style.use(hep.style.CMS)

SERIES_COLORS = (
    "#4c8bf5",  # cornflower blue
    "#ff9219",  # warm orange
    "#e42536",  # CMS crimson red
    "#2ca089",  # teal
    "#9b59b6",  # purple
    "#333333",  # charcoal
)


def _var_specs(phi_unit: str) -> list[dict]:
    """Direct CMSSW - ML variable specifications across all tracks."""
    phi_is_mrad = phi_unit == "mrad"
    return [
        {
            "key": "delta_r",
            "fname": "delta_r.png",
            "region": "endcap",
            "region_tag": "Endcap",
            "xlabel": r"$r_{\mathrm{CMSSW}} - r_{\mathrm{ML}}$ [cm]",
            "unit": "cm",
            "range": (-10.0, 10.0),
            "fine_lim": 200.0,
        },
        {
            "key": "delta_phi",
            "fname": "delta_phi.png",
            "region": "all",
            "region_tag": "",
            "xlabel": (
                r"$\phi_{\mathrm{CMSSW}} - \phi_{\mathrm{ML}}$ [mrad]"
                if phi_is_mrad
                else r"$\phi_{\mathrm{CMSSW}} - \phi_{\mathrm{ML}}$ [rad]"
            ),
            "unit": "mrad" if phi_is_mrad else "rad",
            "range": (-50.0, 50.0) if phi_is_mrad else (-0.05, 0.05),
            "fine_lim": 500.0 if phi_is_mrad else 0.5,
        },
        {
            "key": "delta_z",
            "fname": "delta_z.png",
            "region": "barrel",
            "region_tag": "Barrel",
            "xlabel": r"$z_{\mathrm{CMSSW}} - z_{\mathrm{ML}}$ [cm]",
            "unit": "cm",
            "range": (-15.0, 15.0),
            "fine_lim": 200.0,
        },
        {
            "key": "delta_dr",
            "fname": "delta_dr.png",
            "region": "all",
            "region_tag": "",
            "xlabel": r"$d_{r,\mathrm{CMSSW}} - d_{r,\mathrm{ML}}$",
            "unit": "",
            "range": (-0.20, 0.20),
            "fine_lim": 2.0,
        },
        {
            "key": "delta_dphi",
            "fname": "delta_dphi.png",
            "region": "all",
            "region_tag": "",
            "xlabel": r"$d_{\phi,\mathrm{CMSSW}} - d_{\phi,\mathrm{ML}}$",
            "unit": "",
            "range": (-0.20, 0.20),
            "fine_lim": 2.0,
        },
        {
            "key": "delta_dz",
            "fname": "delta_dz.png",
            "region": "all",
            "region_tag": "",
            "xlabel": r"$d_{z,\mathrm{CMSSW}} - d_{z,\mathrm{ML}}$",
            "unit": "",
            "range": (-0.06, 0.06),
            "fine_lim": 2.0,
        },
        {
            "key": "delta_sigma_r",
            "fname": "delta_sigma_r.png",
            "region": "endcap",
            "region_tag": "Endcap",
            "xlabel": r"$\sigma_{r,\mathrm{CMSSW}} - \sigma_{r,\mathrm{ML}}$ [cm]",
            "unit": "cm",
            "range": (-4.0, 4.0),
            "fine_lim": 50.0,
        },
        {
            "key": "delta_sigma_phi",
            "fname": "delta_sigma_phi.png",
            "region": "all",
            "region_tag": "",
            "xlabel": r"$\sigma_{\phi,\mathrm{CMSSW}} - \sigma_{\phi,\mathrm{ML}}$ [cm]",
            "unit": "cm",
            "range": (-5.0, 5.0),
            "fine_lim": 50.0,
        },
        {
            "key": "delta_sigma_z",
            "fname": "delta_sigma_z.png",
            "region": "barrel",
            "region_tag": "Barrel",
            "xlabel": r"$\sigma_{z,\mathrm{CMSSW}} - \sigma_{z,\mathrm{ML}}$ [cm]",
            "unit": "cm",
            "range": (-15.0, 15.0),
            "fine_lim": 100.0,
        },
        {
            "key": "delta_R_pos",
            "fname": "delta_R_pos.png",
            "region": "all",
            "region_tag": "",
            "xlabel": r"$\Delta R_{\mathrm{pos}}(\mathrm{CMSSW},\ \mathrm{ML})$",
            "unit": "",
            "one_sided": True,
            "range": (0.0, 0.08),
            "fine_lim": 2.0,
        },
        {
            "key": "delta_R_dir",
            "fname": "delta_R_dir.png",
            "region": "all",
            "region_tag": "",
            "xlabel": r"$\Delta R_{\mathrm{dir}}(\mathrm{CMSSW},\ \mathrm{ML})$",
            "unit": "",
            "one_sided": True,
            "range": (0.0, 1.0),
            "fine_lim": 4.0,
        },
    ]


def _default_label(run_key: str) -> str:
    name = run_key.split("/", 1)[-1]
    m = re.search(r"(\d+)x(\d+)$", name)
    if m:
        return rf"$D={m.group(1)},\ N_{{\mathrm{{block}}}}={m.group(2)}$"
    return name


def _default_cms_llabel(dataset: str, cms_label: str) -> str:
    if dataset.startswith("phase2"):
        return f"Phase 2 Simulation {cms_label}".strip()
    return f"Simulation {cms_label}".strip()


def _resolve_prop_ckpt(run_key: str, default_dataset: str) -> Path:
    p = Path(run_key)
    if p.is_file():
        return p
    if p.is_dir() and (p / "propagator.pt").is_file():
        return p / "propagator.pt"
    candidates = [
        STAGE_DIRS["04_model"] / default_dataset / run_key / "propagator.pt",
        stage_run_dir("04_model", run_key, default_dataset) / "propagator.pt",
        STAGE_DIRS["04_model"] / run_key / "propagator.pt",
    ]
    for ckpt in candidates:
        if ckpt.is_file():
            return ckpt
    raise FileNotFoundError(f"Missing propagator checkpoint for {run_key!r}; checked {candidates}")


def _hist_uniform(vals: np.ndarray, lo: float, hi: float, nbins: int) -> tuple[np.ndarray, int, int]:
    """Exact O(N) uniform-bin histogram + underflow/overflow counts."""
    if vals.size == 0:
        return np.zeros(nbins, dtype=np.int64), 0, 0
    under = int(np.count_nonzero(vals < lo))
    over = int(np.count_nonzero(vals >= hi))
    inv_w = nbins / (hi - lo)
    idx = np.floor((vals - lo) * inv_w).astype(np.int64)
    in_range = (idx >= 0) & (idx < nbins)
    counts = np.bincount(idx[in_range], minlength=nbins).astype(np.int64, copy=False)
    return counts, under, over


def _hist_quantile(edges: np.ndarray, counts: np.ndarray, under: int, over: int, q: float) -> float:
    total = int(under + counts.sum() + over)
    if total == 0:
        return float("nan")
    target = q * total
    if target <= under:
        return float(edges[0])
    csum = under + np.cumsum(counts, dtype=np.float64)
    if target >= csum[-1]:
        return float(edges[-1])
    idx = int(np.searchsorted(csum, target, side="left"))
    prev = float(under if idx == 0 else csum[idx - 1])
    c = float(counts[idx])
    frac = 0.0 if c <= 0 else (target - prev) / c
    return float(edges[idx] + frac * (edges[idx + 1] - edges[idx]))


def _hist_abs_quantile(edges: np.ndarray, counts: np.ndarray, under: int, over: int, q: float) -> float:
    n = len(counts)
    half = n // 2
    pos_counts = counts[half:] + counts[half - 1 :: -1]
    pos_edges = edges[half:]
    return _hist_quantile(pos_edges, pos_counts, 0, under + over, q)


def _reach_metrics_from_hists(hp: np.ndarray, hn: np.ndarray) -> dict[str, float]:
    tot_p = float(hp.sum())
    tot_n = float(hn.sum())
    if tot_p <= 0 or tot_n <= 0:
        return {"auroc": float("nan"), "tnr99_pct": float("nan"), "tnr999_pct": float("nan")}
    tpr = np.r_[1.0, 1.0 - np.cumsum(hp) / tot_p]
    fpr = np.r_[1.0, 1.0 - np.cumsum(hn) / tot_n]
    auroc = float(-np.trapezoid(tpr, fpr))

    def _tnr_at_tpr(target_tpr: float) -> float:
        ok = np.flatnonzero(tpr >= target_tpr)
        if len(ok) == 0:
            return 0.0
        idx = int(ok[-1])
        return float(100.0 * (1.0 - fpr[idx]))

    return {
        "auroc": round(auroc, 6),
        "tnr99_pct": round(_tnr_at_tpr(0.99), 3),
        "tnr999_pct": round(_tnr_at_tpr(0.999), 3),
    }


def _fmt_val(val: float, unit: str) -> str:
    if not np.isfinite(val):
        return "nan"
    av = abs(val)
    if av < 0.001:
        s = f"{val:.5f}"
    elif av < 0.01:
        s = f"{val:.4f}"
    elif av < 0.1:
        s = f"{val:.3f}"
    else:
        s = f"{val:.2f}"
    return rf"{s}\,\mathrm{{{unit}}}" if unit else s


def _fmt_auroc(val: float) -> str:
    if not np.isfinite(val):
        return "nan"
    return f"{val:.6f}" if val >= 0.999 else f"{val:.5f}"


def _save_cms(ax, path: Path, com: float, llabel: str) -> None:
    apply_cms_label(ax, llabel, data=False, com=com, fontsize=20)
    save_figure(ax.figure, path)


def _load_prop_loss_history(run_key: str, dataset: str, log_dir: Path | None = None) -> dict | None:
    """Parse per-epoch train/val loss history from Stage 04 Condor stdout logs."""
    name = Path(run_key).name
    if name == "propagator.pt":
        name = Path(run_key).parent.name
    eos_logs = STAGE_DIRS["04_model"].resolve().parent.parent / "logs"
    search_dirs = []
    if log_dir is not None:
        search_dirs.append(log_dir)
    search_dirs.extend([
        eos_logs / f"prop_grid_{dataset}",
        eos_logs,
        ROOT / "logs" / f"prop_grid_{dataset}",
        ROOT / "logs",
    ])
    candidates: list[Path] = []
    for d in search_dirs:
        if d.is_dir():
            candidates.extend(sorted(d.glob(f"{name}_*.out")))
    if not candidates:
        return None
    # Pick the newest log containing completed propagator epochs
    for log_path in reversed(candidates):
        txt = log_path.read_text(errors="replace")
        matches = re.findall(
            r"\[prop ep\s+(\d+)/(\d+)\].*?train=([0-9.]+).*?val=([0-9.]+)",
            txt,
        )
        if matches:
            epochs = [int(m[0]) for m in matches]
            train = [float(m[2]) for m in matches]
            val = [float(m[3]) for m in matches]
            return {
                "log_file": str(log_path),
                "epochs": epochs,
                "train": train,
                "val": val,
                "best_val": min(val),
            }
    return None


def render_loss_curve(
    run_keys: list[str],
    labels: list[str],
    dataset: str,
    out_dir: Path,
    *,
    com: float,
    legend_title: str,
    cms_llabel: str,
    log_dir: Path | None = None,
) -> dict | None:
    """Render CMS-style multi-model Train/Validation loss curve vs epoch."""
    histories = [_load_prop_loss_history(rk, dataset, log_dir=log_dir) for rk in run_keys]
    if not any(h is not None for h in histories):
        print("No training loss logs found; skipping loss_curve.png")
        return None

    fig, ax = new_figure("square")
    n_models = len(run_keys)
    max_ep = 1
    ymin = 1.0
    ymax = 0.0
    model_handles = []
    loss_summary = {}

    for mi, (rk, lbl, hist) in enumerate(zip(run_keys, labels, histories)):
        if hist is None:
            continue
        col = SERIES_COLORS[mi % len(SERIES_COLORS)]
        lw = 2.6 if mi == n_models - 1 else 2.2
        ep = np.asarray(hist["epochs"], dtype=np.int32)
        tr = np.asarray(hist["train"], dtype=np.float64)
        va = np.asarray(hist["val"], dtype=np.float64)
        max_ep = max(max_ep, int(ep.max()))
        ymin = min(ymin, float(tr.min()), float(va.min()))
        ymax = max(ymax, float(tr.max()), float(va.max()))

        ax.plot(ep, va, color=col, lw=lw, ls="-", marker="o", ms=4.5, zorder=4 + mi)
        ax.plot(ep, tr, color=col, lw=lw * 0.85, ls="--", alpha=0.78, zorder=2 + mi)
        model_handles.append(
            Line2D(
                [0], [0], color=col, lw=lw, ls="-", marker="o", ms=5,
                label=f"{lbl}  (best val = {hist['best_val']:.3f})",
            )
        )
        loss_summary[rk] = hist

    style_handles = [
        Line2D([0], [0], color="0.2", lw=2.3, ls="-", marker="o", ms=5, label="Validation"),
        Line2D([0], [0], color="0.2", lw=2.0, ls="--", alpha=0.85, label="Train"),
    ]

    ax.set_yscale("log")
    ax.set_xlim(0.6, max_ep + 0.4)
    ax.set_xticks(list(range(2, max_ep + 1, 2)) if max_ep >= 10 else list(range(1, max_ep + 1)))
    ax.set_ylim(max(0.14, ymin * 0.78), max(3.2, ymax * 2.2))

    ticks = [t for t in (0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0) if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.yaxis.set_minor_formatter(FixedFormatter([]))

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Multi-Task Propagation Loss")
    ax.tick_params(axis="both", which="major", labelsize=17)
    ax.grid(True, which="both", alpha=0.16)

    leg_models = ax.legend(
        handles=model_handles,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.985),
        frameon=False,
        alignment="center",
        fontsize=15.5,
        title=legend_title,
        title_fontsize=17,
        handlelength=1.8,
    )
    leg_models._legend_box.align = "center"
    leg_models.get_title().set_multialignment("center")
    ax.add_artist(leg_models)
    style_y = max(0.50, 0.905 - 0.072 * len(model_handles))
    ax.legend(
        handles=style_handles,
        loc="upper right",
        bbox_to_anchor=(0.98, style_y),
        ncol=2,
        frameon=False,
        fontsize=15.5,
        handlelength=1.8,
    )
    _save_cms(ax, out_dir / "loss_curve.png", com, cms_llabel)
    return loss_summary


@torch.no_grad()
def evaluate_models(
    ckpts: list[Path],
    run_keys: list[str],
    labels: list[str],
    h5_path: Path,
    specs: list[dict],
    *,
    phi_unit: str,
    max_events: int,
    nbins: int,
    device: torch.device,
) -> dict:
    """Single-pass GPU evaluation of all models across all tracks on test.h5."""
    models = []
    n_params_list = []
    for ckpt_p in ckpts:
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        arch = ckpt.get("arch", "resmlp")
        m = build_propagator(arch, **ckpt["model_kwargs"]).to(device).eval()
        m.load_state_dict(ckpt["state_dict"])
        models.append(m)
        n_params_list.append(int(sum(p.numel() for p in m.parameters())))

    n_models = len(models)
    fine_nbins = 20_000
    reach_plot_edges = np.linspace(0.0, 1.0, 51, dtype=np.float64)
    reach_roc_edges = np.linspace(0.0, 1.0, 10_001, dtype=np.float64)

    plot_edges: dict[str, np.ndarray] = {}
    fine_edges: dict[str, np.ndarray] = {}
    for sp in specs:
        k = sp["key"]
        lo, hi = sp["range"]
        plot_edges[k] = np.linspace(lo, hi, nbins + 1, dtype=np.float64)
        flim = float(sp["fine_lim"])
        fine_edges[k] = (
            np.linspace(0.0, flim, fine_nbins + 1, dtype=np.float64)
            if sp.get("one_sided")
            else np.linspace(-flim, flim, fine_nbins + 1, dtype=np.float64)
        )

    state: list[dict] = []
    for _ in range(n_models):
        state.append(
            {
                "plot_counts": {sp["key"]: np.zeros(nbins, dtype=np.int64) for sp in specs},
                "fine_counts": {sp["key"]: np.zeros(fine_nbins, dtype=np.int64) for sp in specs},
                "under": {sp["key"]: 0 for sp in specs},
                "over": {sp["key"]: 0 for sp in specs},
                "n": {sp["key"]: 0 for sp in specs},
                "sum": {sp["key"]: 0.0 for sp in specs},
                "reach_pos_plot": np.zeros(len(reach_plot_edges) - 1, dtype=np.int64),
                "reach_neg_plot": np.zeros(len(reach_plot_edges) - 1, dtype=np.int64),
                "reach_pos_roc": np.zeros(len(reach_roc_edges) - 1, dtype=np.int64),
                "reach_neg_roc": np.zeros(len(reach_roc_edges) - 1, dtype=np.int64),
            }
        )

    phi_scale = 1000.0 if phi_unit == "mrad" else 1.0
    total_tracks = 0

    with h5py.File(h5_path, "r") as f:
        p_pref, pos_s = prop_h5_prefix(f)
        to = np.asarray(f["track_offsets"][:], dtype=np.int64)
        n_total = len(to) - 1
        n_ev = n_total if max_events <= 0 else min(max_events, n_total)
        print(f"Streaming {n_ev}/{n_total} events from {h5_path} across {n_models} models...", flush=True)

        chunk_ev = 500
        for ev0 in range(0, n_ev, chunk_ev):
            ev1 = min(ev0 + chunk_ev, n_ev)
            t0, t1 = int(to[ev0]), int(to[ev1])
            if t1 <= t0:
                continue

            ocyl7_np = load_track_outer_cyl_np(f, t0, t1)
            valid_np = np.asarray(f[f"{p_pref}valid"][t0:t1], dtype=bool)
            n_c = t1 - t0
            total_tracks += n_c

            ocyl7_g = torch.from_numpy(ocyl7_np).to(device)
            valid_g = torch.from_numpy(valid_np).to(device)
            ppx_g = torch.from_numpy(np.asarray(f[f"{p_pref}px"][t0:t1], dtype=np.float32)).to(device)
            ppy_g = torch.from_numpy(np.asarray(f[f"{p_pref}py"][t0:t1], dtype=np.float32)).to(device)
            ppz_g = torch.from_numpy(np.asarray(f[f"{p_pref}pz"][t0:t1], dtype=np.float32)).to(device)
            tgt_g = encode_prop_targets(
                ocyl7_g,
                valid_g,
                torch.from_numpy(np.asarray(f[f"{p_pref}{pos_s}x"][t0:t1], dtype=np.float32)).to(device),
                torch.from_numpy(np.asarray(f[f"{p_pref}{pos_s}y"][t0:t1], dtype=np.float32)).to(device),
                torch.from_numpy(np.asarray(f[f"{p_pref}{pos_s}z"][t0:t1], dtype=np.float32)).to(device),
                ppx_g,
                ppy_g,
                ppz_g,
                torch.from_numpy(np.asarray(f[f"{p_pref}err_x"][t0:t1], dtype=np.float32)).to(device),
                torch.from_numpy(np.asarray(f[f"{p_pref}err_y"][t0:t1], dtype=np.float32)).to(device),
                torch.from_numpy(np.asarray(f[f"{p_pref}cov_xy"][t0:t1], dtype=np.float32)).to(device),
            )
            eta_pos_t = torch.asinh(tgt_g["z"] / tgt_g["r"].clamp(min=1e-4))
            p_norm_t = torch.sqrt(ppx_g * ppx_g + ppy_g * ppy_g + ppz_g * ppz_g + 1e-8)
            dir_xt, dir_yt, dir_zt = ppx_g / p_norm_t, ppy_g / p_norm_t, ppz_g / p_norm_t
            eta_dir_t = torch.asinh(dir_zt / torch.sqrt(dir_xt * dir_xt + dir_yt * dir_yt + 1e-8))
            phi_dir_t = torch.atan2(dir_yt, dir_xt)

            mb = np.zeros_like(valid_np)
            mb[:, :N_BARREL] = valid_np[:, :N_BARREL]
            me = np.zeros_like(valid_np)
            me[:, N_BARREL:] = valid_np[:, N_BARREL:]
            masks = {"all": valid_np, "barrel": mb, "endcap": me, "pos": valid_np, "neg": ~valid_np}

            p_keys = (
                "r", "phi", "z", "d_r", "d_phi", "d_z",
                "err_r", "err_phi", "err_z", "p_reach",
                "dir_x", "dir_y", "dir_z",
            )
            for mi, model in enumerate(models):
                pred_g = {k: torch.empty((n_c, N_SURFACES), device=device, dtype=torch.float32) for k in p_keys}
                for bs in range(0, n_c, 32768):
                    be = min(bs + 32768, n_c)
                    pout = model(ocyl7_g[bs:be])
                    for k in p_keys:
                        pred_g[k][bs:be] = pout[k]

                dphi_rad = wrap_angle_safe(tgt_g["phi"] - pred_g["phi"])
                eta_pos_p = torch.asinh(pred_g["z"] / pred_g["r"].clamp(min=1e-4))
                delta_R_pos_g = torch.sqrt((eta_pos_t - eta_pos_p) ** 2 + dphi_rad ** 2 + 1e-12)

                eta_dir_p = torch.asinh(
                    pred_g["dir_z"] / torch.sqrt(pred_g["dir_x"] ** 2 + pred_g["dir_y"] ** 2 + 1e-8)
                )
                dphi_dir = wrap_angle_safe(phi_dir_t - torch.atan2(pred_g["dir_y"], pred_g["dir_x"]))
                delta_R_dir_g = torch.sqrt((eta_dir_t - eta_dir_p) ** 2 + dphi_dir ** 2 + 1e-12)

                diffs_np = {
                    "delta_r": (tgt_g["r"] - pred_g["r"]).cpu().numpy(),
                    "delta_phi": (dphi_rad * phi_scale).cpu().numpy(),
                    "delta_z": (tgt_g["z"] - pred_g["z"]).cpu().numpy(),
                    "delta_dr": (tgt_g["d_r"] - pred_g["d_r"]).cpu().numpy(),
                    "delta_dphi": (tgt_g["d_phi"] - pred_g["d_phi"]).cpu().numpy(),
                    "delta_dz": (tgt_g["d_z"] - pred_g["d_z"]).cpu().numpy(),
                    "delta_sigma_r": (tgt_g["err_r"] - pred_g["err_r"]).cpu().numpy(),
                    "delta_sigma_phi": (tgt_g["err_phi"] - pred_g["err_phi"]).cpu().numpy(),
                    "delta_sigma_z": (tgt_g["err_z"] - pred_g["err_z"]).cpu().numpy(),
                    "delta_R_pos": delta_R_pos_g.cpu().numpy(),
                    "delta_R_dir": delta_R_dir_g.cpu().numpy(),
                }
                p_reach_np = pred_g["p_reach"].cpu().numpy()

                st = state[mi]
                for sp in specs:
                    k = sp["key"]
                    mk = masks[sp["region"]]
                    if not np.any(mk):
                        continue
                    vals = diffs_np[k][mk]
                    st["n"][k] += int(vals.size)
                    st["sum"][k] += float(np.sum(vals, dtype=np.float64))
                    pe = plot_edges[k]
                    pc, _, _ = _hist_uniform(vals, float(pe[0]), float(pe[-1]), nbins)
                    st["plot_counts"][k] += pc
                    flim = float(sp["fine_lim"])
                    lo_f = 0.0 if sp.get("one_sided") else -flim
                    fc, u, o = _hist_uniform(vals, lo_f, flim, fine_nbins)
                    st["fine_counts"][k] += fc
                    st["under"][k] += u
                    st["over"][k] += o

                p_pos = p_reach_np[masks["pos"]]
                p_neg = p_reach_np[masks["neg"]]
                if p_pos.size:
                    c_pp, _, o_pp = _hist_uniform(p_pos, 0.0, 1.0, len(reach_plot_edges) - 1)
                    c_pp[-1] += o_pp
                    st["reach_pos_plot"] += c_pp
                    c_pr, _, o_pr = _hist_uniform(p_pos, 0.0, 1.0, len(reach_roc_edges) - 1)
                    c_pr[-1] += o_pr
                    st["reach_pos_roc"] += c_pr
                if p_neg.size:
                    c_np, _, o_np = _hist_uniform(p_neg, 0.0, 1.0, len(reach_plot_edges) - 1)
                    c_np[-1] += o_np
                    st["reach_neg_plot"] += c_np
                    c_nr, _, o_nr = _hist_uniform(p_neg, 0.0, 1.0, len(reach_roc_edges) - 1)
                    c_nr[-1] += o_nr
                    st["reach_neg_roc"] += c_nr

            print(f"  processed events {ev0}..{ev1}/{n_ev}", flush=True)

    summary: dict = {
        "events_evaluated": int(n_ev),
        "tracks_evaluated": int(total_tracks),
        "phi_unit": phi_unit,
        "models": [],
    }
    stats_out: list[dict] = []
    for mi in range(n_models):
        st = state[mi]
        m_metrics: dict[str, dict] = {}
        for sp in specs:
            k = sp["key"]
            n_val = st["n"][k]
            if n_val == 0:
                m_metrics[k] = {"n": 0, "mean": None}
                continue
            mean_v = st["sum"][k] / n_val
            fe = fine_edges[k]
            fc = st["fine_counts"][k]
            u, o = st["under"][k], st["over"][k]
            if sp.get("one_sided"):
                m_metrics[k] = {
                    "n": int(n_val),
                    "mean": round(mean_v, 6),
                    "median": round(_hist_quantile(fe, fc, u, o, 0.50), 6),
                    "p68": round(_hist_quantile(fe, fc, u, o, 0.68), 6),
                    "p95": round(_hist_quantile(fe, fc, u, o, 0.95), 6),
                    "p99": round(_hist_quantile(fe, fc, u, o, 0.99), 6),
                }
            else:
                q84 = _hist_quantile(fe, fc, u, o, 0.8413)
                q16 = _hist_quantile(fe, fc, u, o, 0.1587)
                m_metrics[k] = {
                    "n": int(n_val),
                    "mean": round(mean_v, 6),
                    "sigma68": round((q84 - q16) / 2.0, 6),
                    "abs_p95": round(_hist_abs_quantile(fe, fc, u, o, 0.95), 6),
                    "abs_p99": round(_hist_abs_quantile(fe, fc, u, o, 0.99), 6),
                }
        m_metrics["p_reach"] = _reach_metrics_from_hists(st["reach_pos_roc"], st["reach_neg_roc"])
        summary["models"].append(
            {
                "run_key": run_keys[mi],
                "label": labels[mi],
                "params": n_params_list[mi],
                "metrics": m_metrics,
            }
        )
        stats_out.append(m_metrics)

    return {
        "summary": summary,
        "state": state,
        "stats": stats_out,
        "plot_edges": plot_edges,
        "reach_plot_edges": reach_plot_edges,
        "reach_roc_edges": reach_roc_edges,
    }


def render_comparison_plots(
    res: dict,
    labels: list[str],
    specs: list[dict],
    out_dir: Path,
    *,
    com: float,
    legend_title: str,
    cms_llabel: str,
    delta_r_stat: str = "none",
) -> None:
    """Render clean CMS single-panel multi-model comparison histograms directly into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_models = len(labels)

    # 1..11. Nine direct residuals (CMSSW - ML) + 2 CMS Delta R angular distances
    for sp in specs:
        k = sp["key"]
        edges = res["plot_edges"][k]
        lo, hi = float(edges[0]), float(edges[-1])
        one_sided = bool(sp.get("one_sided"))

        fig, ax = new_figure("square")
        ymax = 1e-4

        for mi in range(n_models):
            st = res["state"][mi]
            n_tot = max(st["n"][k], 1)
            frac = st["plot_counts"][k].astype(np.float64) / float(n_tot)
            pos_f = frac[frac > 0]
            if pos_f.size:
                ymax = max(ymax, float(pos_f.max()))
            col = SERIES_COLORS[mi % len(SERIES_COLORS)]
            lw = 2.6 if mi == n_models - 1 else 2.2
            if one_sided:
                p99 = res["stats"][mi][k]["p99"]
                if delta_r_stat in ("median", "mean"):
                    c_val = res["stats"][mi][k][delta_r_stat]
                    c_tag = "mean" if delta_r_stat == "mean" else "med"
                    lbl = rf"{labels[mi]}  ({c_tag} = ${_fmt_val(c_val, sp['unit'])}$, p99 = ${_fmt_val(p99, sp['unit'])}$)"
                else:
                    lbl = rf"{labels[mi]}  (p99 = ${_fmt_val(p99, sp['unit'])}$)"
            else:
                s68 = res["stats"][mi][k]["sigma68"]
                lbl = rf"{labels[mi]}  ($\sigma_{{68}} = {_fmt_val(s68, sp['unit'])}$)"
            ax.stairs(frac, edges, color=col, lw=lw, label=lbl, zorder=3 + mi)

        if not one_sided:
            ax.axvline(0.0, color="0.35", ls=":", lw=1.4, zorder=1)
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        top_mult = (60.0 if one_sided else 120.0) * (2.6 ** max(0, n_models - 2))
        ax.set_ylim(1e-5, ymax * top_mult)
        ax.set_xlabel(sp["xlabel"])
        ax.set_ylabel("Normalized")
        ax.tick_params(axis="both", which="major", labelsize=17)
        ax.grid(alpha=0.15)

        leg_title = f"{legend_title} ({sp['region_tag']})" if sp["region_tag"] else legend_title
        leg = ax.legend(
            loc="upper right" if one_sided else "upper center",
            bbox_to_anchor=(0.98, 0.985) if one_sided else (0.5, 0.985),
            frameon=False,
            alignment="center",
            fontsize=15.5,
            title=leg_title,
            title_fontsize=17,
            handlelength=1.8,
        )
        leg._legend_box.align = "center"
        leg.get_title().set_multialignment("center")
        _save_cms(ax, out_dir / sp["fname"], com, cms_llabel)

    # 12 & 13. Reachability p_reach distribution (both log and linear y-scales)
    r_edges = res["reach_plot_edges"]
    style_handles = [
        Line2D([0], [0], color="0.2", lw=2.4, ls="-", label="Reached"),
        Line2D([0], [0], color="0.2", lw=2.4, ls="--", label="Not reached"),
    ]
    for is_log, fname in ((True, "reach_dist.png"), (False, "reach_dist_linear.png")):
        fig, ax = new_figure("square")
        ymax = 1e-3
        model_handles = []
        for mi in range(n_models):
            st = res["state"][mi]
            col = SERIES_COLORS[mi % len(SERIES_COLORS)]
            lw = 2.6 if mi == n_models - 1 else 2.2
            hp = st["reach_pos_plot"].astype(np.float64)
            hn = st["reach_neg_plot"].astype(np.float64)
            if hp.sum() > 0:
                fp = hp / hp.sum()
                ymax = max(ymax, float(fp.max()))
                ax.stairs(fp, r_edges, color=col, lw=lw, ls="-", zorder=3 + mi)
            if hn.sum() > 0:
                fn = hn / hn.sum()
                ymax = max(ymax, float(fn.max()))
                ax.stairs(fn, r_edges, color=col, lw=lw, ls="--", alpha=0.85, zorder=3 + mi)
            auroc = res["stats"][mi]["p_reach"]["auroc"]
            model_handles.append(
                Line2D([0], [0], color=col, lw=lw, label=f"{labels[mi]}  (AUROC = {_fmt_auroc(auroc)})")
            )

        ax.set_xlim(0.0, 1.0)
        if is_log:
            ax.set_yscale("log")
            ax.set_ylim(1e-5, ymax * (450.0 * (3.0 ** max(0, n_models - 3))))
        else:
            ax.set_ylim(0.0, ymax * (1.45 + 0.14 * max(0, n_models - 3)))
        ax.set_xlabel(r"Predicted Reachability $p_{\mathrm{reach}}$")
        ax.set_ylabel("Normalized")
        ax.tick_params(axis="both", which="major", labelsize=17)
        ax.grid(alpha=0.15)
        leg_models = ax.legend(
            handles=model_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.985),
            frameon=False,
            alignment="center",
            fontsize=15.5,
            title=legend_title,
            title_fontsize=17,
            handlelength=1.8,
        )
        leg_models._legend_box.align = "center"
        leg_models.get_title().set_multialignment("center")
        ax.add_artist(leg_models)
        style_y = max(0.48, 0.895 - 0.072 * n_models)
        leg_style = ax.legend(
            handles=style_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, style_y),
            ncol=2,
            frameon=False,
            alignment="center",
            fontsize=15.5,
            title="CMSSW Target",
            title_fontsize=16.5,
            handlelength=1.8,
        )
        leg_style._legend_box.align = "center"
        leg_style.get_title().set_multialignment("center")
        _save_cms(ax, out_dir / fname, com, cms_llabel)

    # 14. Reachability ROC: standard TPR vs FPR (log x-axis)
    fig, ax = new_figure("square")
    fpr_min = 1e-4
    ymin_roc = 0.95
    for mi in range(n_models):
        st = res["state"][mi]
        hp = st["reach_pos_roc"].astype(np.float64)
        hn = st["reach_neg_roc"].astype(np.float64)
        if hp.sum() <= 0 or hn.sum() <= 0:
            continue
        tpr = np.r_[1.0, 1.0 - np.cumsum(hp) / hp.sum()]
        fpr = np.r_[1.0, 1.0 - np.cumsum(hn) / hn.sum()]
        auroc = res["stats"][mi]["p_reach"]["auroc"]
        col = SERIES_COLORS[mi % len(SERIES_COLORS)]
        lw = 2.6 if mi == n_models - 1 else 2.2
        pos_m = fpr > 0
        ax.plot(
            fpr[pos_m],
            tpr[pos_m],
            color=col,
            lw=lw,
            label=f"{labels[mi]}  (AUROC = {_fmt_auroc(auroc)})",
            zorder=3 + mi,
        )
        in_view = fpr >= fpr_min
        if np.any(in_view):
            ymin_roc = min(ymin_roc, float(np.min(tpr[in_view])))
    ax.set_xscale("log")
    ax.set_xlim(fpr_min, 1.0)
    ax.set_ylim(max(0.80, min(0.95, ymin_roc - 0.03)), 1.003)
    ax.set_xlabel("False Positive Rate (Not reached)")
    ax.set_ylabel("True Positive Rate (Reached)")
    ax.tick_params(axis="both", which="major", labelsize=17)
    ax.grid(True, which="both", alpha=0.18)
    leg = ax.legend(
        loc="lower right",
        bbox_to_anchor=(0.98, 0.025),
        frameon=False,
        alignment="center",
        fontsize=15.5,
        title=legend_title,
        title_fontsize=17,
        handlelength=1.8,
    )
    leg._legend_box.align = "center"
    leg.get_title().set_multialignment("center")
    _save_cms(ax, out_dir / "reach_roc.png", com, cms_llabel)


def _save_cache(cache_path: Path, res: dict, specs: list[dict]) -> None:
    payload: dict[str, np.ndarray] = {
        "reach_plot_edges": res["reach_plot_edges"],
        "reach_roc_edges": res["reach_roc_edges"],
    }
    for sp in specs:
        k = sp["key"]
        payload[f"edges__{k}"] = res["plot_edges"][k]
    for mi, st in enumerate(res["state"]):
        payload[f"rp__{mi}"] = st["reach_pos_plot"]
        payload[f"rn__{mi}"] = st["reach_neg_plot"]
        payload[f"rrp__{mi}"] = st["reach_pos_roc"]
        payload[f"rrn__{mi}"] = st["reach_neg_roc"]
        for sp in specs:
            k = sp["key"]
            payload[f"cnt__{mi}__{k}"] = st["plot_counts"][k]
            payload[f"n__{mi}__{k}"] = np.array([st["n"][k]], dtype=np.int64)
    np.savez_compressed(cache_path, **payload)


def _load_cache(cache_path: Path, metrics_path: Path, specs: list[dict]) -> dict:
    raw_summary = json.loads(metrics_path.read_text())
    z = np.load(cache_path)
    n_models = len(raw_summary["models"])
    legacy = f"edges__all_tracks__{specs[0]['key']}" in z.files

    plot_edges = {
        sp["key"]: z[f"edges__all_tracks__{sp['key']}" if legacy else f"edges__{sp['key']}"]
        for sp in specs
    }
    state: list[dict] = []
    stats_out: list[dict] = []
    new_models: list[dict] = []
    for mi in range(n_models):
        m_raw = raw_summary["models"][mi]
        m_metrics = m_raw["all_tracks"] if "all_tracks" in m_raw else m_raw["metrics"]
        pref = "all_tracks__" if legacy else ""
        state.append(
            {
                "plot_counts": {sp["key"]: z[f"cnt__{pref}{mi}__{sp['key']}"] for sp in specs},
                "n": {sp["key"]: int(z[f"n__{pref}{mi}__{sp['key']}"][0]) for sp in specs},
                "reach_pos_plot": z[f"rp__{pref}{mi}"],
                "reach_neg_plot": z[f"rn__{pref}{mi}"],
                "reach_pos_roc": z[f"rrp__{pref}{mi}"],
                "reach_neg_roc": z[f"rrn__{pref}{mi}"],
            }
        )
        stats_out.append(m_metrics)
        new_models.append(
            {
                "run_key": m_raw["run_key"],
                "label": m_raw["label"],
                "params": m_raw["params"],
                "metrics": m_metrics,
            }
        )
    summary = {
        "events_evaluated": raw_summary["events_evaluated"],
        "tracks_evaluated": raw_summary["tracks_evaluated"],
        "phi_unit": raw_summary["phi_unit"],
        "models": new_models,
    }
    return {
        "summary": summary,
        "state": state,
        "stats": stats_out,
        "plot_edges": plot_edges,
        "reach_plot_edges": z["reach_plot_edges"],
        "reach_roc_edges": z["reach_roc_edges"],
    }


def main() -> int:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="2+ propagator run names (e.g. prop-resmlp-16x4 prop-resmlp-64x4 prop-resmlp-128x4) or checkpoint paths",
    )
    ap.add_argument("--labels", nargs="+", default=None, help="Optional custom legend labels (same length as --runs)")
    ap.add_argument("--dataset", default="phase2-mc")
    ap.add_argument("--name", default=None, help="Comparison output folder name under output/06_eval_prop_model/compare/")
    ap.add_argument("--output", type=Path, default=None, help="Explicit output directory override")
    ap.add_argument("--h5", type=Path, default=None, help="Explicit test.h5 override")
    ap.add_argument("--local-cache", type=Path, default=None, help="Optional local NVMe dir for H5 caching")
    ap.add_argument("--max-events", type=int, default=5000, help="Max test events to evaluate (<=0 for all)")
    ap.add_argument("--nbins", type=int, default=80, help="Histogram bins for residual overlays")
    ap.add_argument("--phi-unit", choices=("rad", "mrad"), default="rad", help="Unit for delta_phi x-axis")
    ap.add_argument("--delta-r-stat", choices=("none", "median", "mean"), default="none", help="Optional central stat shown alongside p99 on Delta R plots (default: none)")
    ap.add_argument("--title", default="Muon Gun Simulation", help="Legend title (matches 06_eval_model/compare.py)")
    ap.add_argument("--cms-label", default="Private Work", help="CMS suffix (auto-prefixed with Phase 2 Simulation for phase2 datasets)")
    ap.add_argument("--cms-llabel", default=None, help="Explicit full CMS llabel override")
    ap.add_argument("--log-dir", type=Path, default=None, help="Optional directory containing Stage 04 .out training logs")
    ap.add_argument("--replot", action="store_true", help="Re-render plots instantly from cached compare_cache.npz")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if len(args.runs) < 2:
        raise SystemExit("Provide at least 2 runs to --runs for comparison.")
    if args.labels is not None and len(args.labels) != len(args.runs):
        raise SystemExit("--labels must have the same length as --runs.")

    cfg = load_config(dataset=args.dataset)
    com = float(cfg.get("DMR_COM_ENERGY", "14.0"))
    cms_llabel = args.cms_llabel or _default_cms_llabel(args.dataset, args.cms_label)
    labels = args.labels or [_default_label(rk) for rk in args.runs]

    default_name = "_vs_".join(rk.replace("/", "_") for rk in args.runs)
    out_dir = args.output or (STAGE_DIRS["06_eval_prop_model"] / "compare" / (args.name or default_name))
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "compare_metrics.json"
    cache_path = out_dir / "compare_cache.npz"

    specs = _var_specs(args.phi_unit)
    if args.replot and cache_path.is_file() and metrics_path.is_file():
        print(f"Re-rendering plots from cache: {cache_path}", flush=True)
        res = _load_cache(cache_path, metrics_path, specs)
        metrics_path.write_text(json.dumps(res["summary"], indent=2) + "\n")
        _save_cache(cache_path, res, specs)
    else:
        ckpts = [_resolve_prop_ckpt(rk, args.dataset) for rk in args.runs]
        h5_src = (args.h5 or (STAGE_DIRS["02_dataset"] / args.dataset / "test.h5")).resolve()
        h5_local = stage_h5_to_local(h5_src, args.local_cache)
        res = evaluate_models(
            ckpts,
            args.runs,
            labels,
            h5_local,
            specs,
            phi_unit=args.phi_unit,
            max_events=args.max_events,
            nbins=args.nbins,
            device=torch.device(args.device),
        )
        metrics_path.write_text(json.dumps(res["summary"], indent=2) + "\n")
        _save_cache(cache_path, res, specs)

    render_comparison_plots(
        res,
        labels,
        specs,
        out_dir,
        com=com,
        legend_title=args.title,
        cms_llabel=cms_llabel,
        delta_r_stat=args.delta_r_stat,
    )
    render_loss_curve(
        args.runs,
        labels,
        args.dataset,
        out_dir,
        com=com,
        legend_title=args.title,
        cms_llabel=cms_llabel,
        log_dir=args.log_dir,
    )
    print(f"Saved comparison plots & metrics -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
