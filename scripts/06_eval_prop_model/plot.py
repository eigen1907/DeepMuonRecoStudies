#!/usr/bin/env python3
"""CMS-style single-panel physics evaluation plots for standalone Neural Propagators and 3x3 grids.

Single-model layout under 06_eval_prop_model/<dataset>/<model>/ (all single-panel 10x8 CMS style, no titles):
  ├── prop_metrics.json
  ├── 01_residuals/                    (10 cylindrical residuals + d_3D & CMS Delta R)
  │   ├── reach.png                  (p_reach score dist: CMSSW valid=1 vs valid=0)
  │   ├── pos_dist.png               (3D position error d_3D [cm])
  │   ├── delta_r_pos.png            (CMS position angular distance Delta R(eta, phi))
  │   ├── delta_r_dir.png            (CMS direction angular distance Delta R_dir(eta, phi))
  │   ├── pos_r.png                  (Endcap radial residual Delta r [cm])
  │   ├── pos_phi.png                (Bending residual r*Delta phi [cm])
  │   ├── pos_z.png                  (Barrel longitudinal residual Delta z [cm])
  │   ├── dir_dr.png / dir_dphi.png / dir_dz.png  (Cylindrical unit-direction residuals)
  │   └── err_r.png / err_phi.png / err_z.png     (log(err_pred / err_true))
  ├── 02_pred_vs_true/
  │   ├── dphi.png / barrel_z.png / endcap_r.png
  │   └── err_r.png / err_phi.png / err_z.png
  └── 03_detector_view/
      ├── station_position.png       (MB1..ME4 bending & non-bending median / p95)
      ├── station_direction.png      (MB1..ME4 angular error Delta theta [mrad])
      ├── err_2d_pt_eta.png          (2D pT-eta median 3D error map)
      ├── err_vs_pt.png              (pT median / p90 / p95 / p99 curves)
      └── event_xy.png / event_zr.png (Real event transverse & longitudinal views)

Grid summary layout under 06_eval_prop_model/<dataset>/prop_grid_summary/:
  ├── prop_grid_summary.json
  ├── pareto_error.png / pareto_topk.png
  ├── heatmap_med_cm.png / heatmap_p95_cm.png / heatmap_cpu_ms.png
  ├── overlay_pos_bend.png / overlay_pos_nonbend.png / overlay_ang.png
  └── overlay_stations.png
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import re
import time
import warnings

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import mplhep as hep
import numpy as np
import torch

from studies.config import load_config
from studies.h5_io import stage_h5_to_local
from studies.paths import STAGE_DIRS
from studies.propagator.matchers import compute_pair_geometry, score_topk_matcher
from studies.propagator.models import build_propagator
from studies.propagator.physics import (
    BARREL_RADII,
    ENDCAP_ABS_Z,
    N_BARREL,
    N_SURFACES,
    SURFACE_NAMES,
    encode_prop_targets,
    load_track_outer_cyl_np,
    prop_h5_prefix,
    wrap_angle_safe,
)

plt.style.use(hep.style.CMS)

# Official CMS-friendly palette matching eval_dataset.py & eval_model.py
CMS_BLUE = "#5790fc"
CMS_RED = "#e42536"
CMS_ORANGE = "#f89c20"
CMS_PURPLE = "#964a8b"
CMS_GREEN = "#2f855a"
CMS_GRAY = "#9c9ca1"

# (key, x-axis label, filename, (lo, hi)) — 9 continuous cylindrical targets + reach.png = 10 total
RES_SPECS: list[tuple[str, str, str, tuple[float, float]]] = [
    ("pos_r", r"Endcap Radial Residual $\Delta r$ [cm]", "pos_r.png", (-6.0, 6.0)),
    ("pos_phi", r"Azimuthal Residual $r\,\Delta\phi$ [cm]", "pos_phi.png", (-5.0, 5.0)),
    ("pos_z", r"Barrel Residual $\Delta z$ [cm]", "pos_z.png", (-6.0, 6.0)),
    ("dir_dr", r"Direction Residual $\Delta d_r$", "dir_dr.png", (-0.06, 0.06)),
    ("dir_dphi", r"Direction Residual $\Delta d_\phi$", "dir_dphi.png", (-0.06, 0.06)),
    ("dir_dz", r"Direction Residual $\Delta d_z$", "dir_dz.png", (-0.03, 0.03)),
    ("err_r", r"Endcap $\log(\mathrm{err}_{r,\mathrm{pred}}/\mathrm{err}_{r,\mathrm{true}})$", "err_r.png", (-0.30, 0.30)),
    ("err_phi", r"Azimuthal $\log(\mathrm{err}_{\phi,\mathrm{pred}}/\mathrm{err}_{\phi,\mathrm{true}})$", "err_phi.png", (-0.35, 0.35)),
    ("err_z", r"Barrel $\log(\mathrm{err}_{z,\mathrm{pred}}/\mathrm{err}_{z,\mathrm{true}})$", "err_z.png", (-0.30, 0.30)),
]


# Non-negative distance / CMS Delta R magnitude histograms (0..hi, right-aligned legend, med/p68/p95)
MAG_SPECS: list[tuple[str, str, str, tuple[float, float]]] = [
    ("pos_dist", r"3D Position Error $d_{3\mathrm{D}}$ [cm]", "pos_dist.png", (0.0, 10.0)),
    ("delta_r_pos", r"Position $\Delta R(\eta, \phi)$", "delta_r_pos.png", (0.0, 0.04)),
    ("delta_r_dir", r"Direction $\Delta R_{\mathrm{dir}}(\eta, \phi)$", "delta_r_dir.png", (0.0, 0.08)),
]
def _save_cms(ax, path: Path, com: float, cms_label: str, data: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hep.cms.label(cms_label, ax=ax, data=data, com=com, fontsize=24)
    ax.figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def _benchmark_cpu_1thread(model: torch.nn.Module, n_tracks: int = 1350) -> float:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cpu_m = copy.deepcopy(model).cpu().eval()
        dummy = torch.randn(n_tracks, 7)
        dummy[:, 0] = dummy[:, 0].abs() * 30.0 + 40.0
        dummy[:, 3] = dummy[:, 3].abs() * 10.0 + 2.0
        dummy[:, 6] = 1.0
        with torch.no_grad():
            for _ in range(3):
                cpu_m(dummy)
            t0 = time.perf_counter()
            for _ in range(20):
                cpu_m(dummy)
            return (time.perf_counter() - t0) * 1000.0 / 20.0
    finally:
        torch.set_num_threads(prev_threads)


def _iqr_sigma(arr: np.ndarray) -> float:
    if len(arr) < 20:
        return float("nan")
    return float((np.quantile(arr, 0.8413) - np.quantile(arr, 0.1587)) / 2.0)


def _fast_auroc_and_tnr(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    pos = scores[y_true]
    neg = scores[~y_true]
    if len(pos) == 0 or len(neg) == 0:
        return {"auroc": float("nan"), "tnr999_pct": float("nan"), "tnr9999_pct": float("nan")}
    edges = np.linspace(0.0, 1.0, 10_001, dtype=np.float64)
    hp, _ = np.histogram(pos, bins=edges)
    hn, _ = np.histogram(neg, bins=edges)
    tpr_c = np.r_[1.0, 1.0 - np.cumsum(hp) / max(hp.sum(), 1)]
    fpr_c = np.r_[1.0, 1.0 - np.cumsum(hn) / max(hn.sum(), 1)]
    auroc = float(-np.trapezoid(tpr_c, fpr_c))
    thr999 = float(np.quantile(pos, 0.001))
    thr9999 = float(np.quantile(pos, 0.0001))
    return {
        "auroc": round(auroc, 5),
        "tnr999_pct": round(100.0 * float(np.mean(neg < thr999)), 3),
        "tnr9999_pct": round(100.0 * float(np.mean(neg < thr9999)), 3),
    }


@torch.no_grad()
def evaluate_single_propagator(
    prop_ckpt: Path,
    h5_path: Path,
    *,
    max_events: int = 5000,
    device: torch.device,
    eval_topk: bool = True,
) -> tuple[dict, dict]:
    """Collect 10-variable residuals, Pred-vs-True pairs, detector views, event display & TopK proxy."""
    ckpt = torch.load(prop_ckpt, map_location="cpu", weights_only=True)
    arch = ckpt.get("arch", "resmlp")
    model_kwargs = ckpt["model_kwargs"]
    model = build_propagator(arch, **model_kwargs).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    n_params = int(sum(p.numel() for p in model.parameters()))
    cpu_ms = _benchmark_cpu_1thread(model)

    rng = np.random.default_rng(42)

    res_mu: dict[str, list[np.ndarray]] = {k: [] for k, _, _, _ in (*RES_SPECS, *MAG_SPECS)}
    res_all: dict[str, list[np.ndarray]] = {k: [] for k, _, _, _ in (*RES_SPECS, *MAG_SPECS)}
    reach_valid_all: list[np.ndarray] = []
    reach_invalid_all: list[np.ndarray] = []

    pvt_keys = ("dphi", "barrel_z", "endcap_r", "log10_err_r", "log10_err_phi", "log10_err_z")
    pvt_true: dict[str, list[np.ndarray]] = {k: [] for k in pvt_keys}
    pvt_pred: dict[str, list[np.ndarray]] = {k: [] for k in pvt_keys}

    bend_st_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    nonb_st_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    dist_st_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    ang_st_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    ang_mu_all_list: list[np.ndarray] = []

    gate_valid_mu = 0
    gate_cut_mu = 0
    mono_viol_b = 0
    mono_viol_e = 0
    total_tracks = 0

    pt_edges_2d = np.array([0.5, 1.5, 3.0, 5.0, 10.0, 20.0, 50.0, 200.0])
    eta_edges_2d = np.array([0.0, 0.4, 0.8, 1.0, 1.25, 1.6, 2.0, 2.4, 2.8, 3.0])
    err_2d_lists: list[list[list[float]]] = [
        [[] for _ in range(len(pt_edges_2d) - 1)] for _ in range(len(eta_edges_2d) - 1)
    ]
    pt_edges_1d = np.array([0.5, 1.5, 3.0, 5.0, 8.0, 15.0, 30.0, 100.0])
    pt_err_mu: list[list[np.ndarray]] = [[] for _ in range(len(pt_edges_1d) - 1)]
    overlap_errs: list[np.ndarray] = []

    topk_y: list[np.ndarray] = []
    topk_s: list[np.ndarray] = []
    best_event_display: dict | None = None
    best_event_score = -1

    with h5py.File(h5_path, "r") as f:
        p_pref, pos_s = prop_h5_prefix(f)
        to = np.asarray(f["track_offsets"][:], dtype=np.int64)
        do = np.asarray(f["dt_seg_offsets"][:], dtype=np.int64)
        co = np.asarray(f["csc_seg_offsets"][:], dtype=np.int64)
        go = np.asarray(f["gem_seg_offsets"][:], dtype=np.int64)
        n_total = len(to) - 1
        n_ev = n_total if max_events <= 0 else min(max_events, n_total)

        chunk_ev = 500
        for ev0 in range(0, n_ev, chunk_ev):
            ev1 = min(ev0 + chunk_ev, n_ev)
            t0, t1 = int(to[ev0]), int(to[ev1])
            if t1 <= t0:
                continue

            ocyl7_np = load_track_outer_cyl_np(f, t0, t1)
            y_mu = np.asarray(f["track_is_trk_muon"][t0:t1], dtype=bool)
            y_truth = np.asarray(f["track_is_matched_muon"][t0:t1], dtype=np.int8) == 1

            raw_np = {
                "prop_valid": np.asarray(f[f"{p_pref}valid"][t0:t1], dtype=bool),
                "prop_x": np.asarray(f[f"{p_pref}{pos_s}x"][t0:t1], dtype=np.float32),
                "prop_y": np.asarray(f[f"{p_pref}{pos_s}y"][t0:t1], dtype=np.float32),
                "prop_z": np.asarray(f[f"{p_pref}{pos_s}z"][t0:t1], dtype=np.float32),
                "prop_px": np.asarray(f[f"{p_pref}px"][t0:t1], dtype=np.float32),
                "prop_py": np.asarray(f[f"{p_pref}py"][t0:t1], dtype=np.float32),
                "prop_pz": np.asarray(f[f"{p_pref}pz"][t0:t1], dtype=np.float32),
                "prop_err_x": np.asarray(f[f"{p_pref}err_x"][t0:t1], dtype=np.float32),
                "prop_err_y": np.asarray(f[f"{p_pref}err_y"][t0:t1], dtype=np.float32),
                "prop_cov_xy": np.asarray(f[f"{p_pref}cov_xy"][t0:t1], dtype=np.float32),
            }

            n_c = t1 - t0
            total_tracks += n_c

            ocyl7_g = torch.from_numpy(ocyl7_np).to(device)
            p_keys = (
                "p_reach", "r", "phi", "z", "dphi",
                "d_r", "d_phi", "d_z", "log_err_phi", "log_err_rz",
                "x", "y", "dir_x", "dir_y", "dir_z", "err1", "err2",
            )
            pred_g = {k: torch.empty((n_c, N_SURFACES), device=device, dtype=torch.float32) for k in p_keys}
            for bs in range(0, n_c, 32768):
                be = min(bs + 32768, n_c)
                pout = model(ocyl7_g[bs:be])
                for k in p_keys:
                    pred_g[k][bs:be] = pout[k]

            tgt_g = encode_prop_targets(
                ocyl7_g,
                torch.from_numpy(raw_np["prop_valid"]).to(device),
                torch.from_numpy(raw_np["prop_x"]).to(device),
                torch.from_numpy(raw_np["prop_y"]).to(device),
                torch.from_numpy(raw_np["prop_z"]).to(device),
                torch.from_numpy(raw_np["prop_px"]).to(device),
                torch.from_numpy(raw_np["prop_py"]).to(device),
                torch.from_numpy(raw_np["prop_pz"]).to(device),
                torch.from_numpy(raw_np["prop_err_x"]).to(device),
                torch.from_numpy(raw_np["prop_err_y"]).to(device),
                torch.from_numpy(raw_np["prop_cov_xy"]).to(device),
            )

            px_t = torch.from_numpy(raw_np["prop_x"]).to(device)
            py_t = torch.from_numpy(raw_np["prop_y"]).to(device)
            pz_t = torch.from_numpy(raw_np["prop_z"]).to(device)
            ppx_t = torch.from_numpy(raw_np["prop_px"]).to(device)
            ppy_t = torch.from_numpy(raw_np["prop_py"]).to(device)
            ppz_t = torch.from_numpy(raw_np["prop_pz"]).to(device)

            dist_3d = torch.sqrt(
                (pred_g["x"] - px_t) ** 2 + (pred_g["y"] - py_t) ** 2 + (pred_g["z"] - pz_t) ** 2 + 1e-12
            ).cpu().numpy()

            dphi_res = wrap_angle_safe(pred_g["phi"] - tgt_g["phi"])
            pos_phi_np = (tgt_g["r_eff"] * dphi_res).cpu().numpy()
            pos_r_np = (pred_g["r"] - tgt_g["r"]).cpu().numpy()
            pos_z_np = (pred_g["z"] - tgt_g["z"]).cpu().numpy()
            pos_nonb_np = np.concatenate([pos_z_np[:, :N_BARREL], pos_r_np[:, N_BARREL:]], axis=-1)
            log_erz_diff = (pred_g["log_err_rz"] - tgt_g["log_err_rz"]).cpu().numpy()
            res_map = {
                "pos_r": pos_r_np,
                "pos_phi": pos_phi_np,
                "pos_z": pos_z_np,
                "dir_dr": (pred_g["d_r"] - tgt_g["d_r"]).cpu().numpy(),
                "dir_dphi": (pred_g["d_phi"] - tgt_g["d_phi"]).cpu().numpy(),
                "dir_dz": (pred_g["d_z"] - tgt_g["d_z"]).cpu().numpy(),
                "err_r": log_erz_diff,
                "err_phi": (pred_g["log_err_phi"] - tgt_g["log_err_phi"]).cpu().numpy(),
                "err_z": log_erz_diff,
            }

            p_norm = torch.sqrt(ppx_t * ppx_t + ppy_t * ppy_t + ppz_t * ppz_t + 1e-8)
            dir_xt, dir_yt, dir_zt = ppx_t / p_norm, ppy_t / p_norm, ppz_t / p_norm
            cos_ang = (pred_g["dir_x"] * dir_xt + pred_g["dir_y"] * dir_yt + pred_g["dir_z"] * dir_zt).clamp(-1.0, 1.0)
            ang_mrad = (torch.acos(cos_ang) * 1000.0).cpu().numpy()

            # CMS Delta R(eta, phi) for position and direction
            eta_pos_p = torch.asinh(pred_g["z"] / pred_g["r"].clamp(min=1e-4))
            eta_pos_t = torch.asinh(tgt_g["z"] / tgt_g["r"].clamp(min=1e-4))
            delta_r_pos_np = torch.sqrt((eta_pos_p - eta_pos_t) ** 2 + dphi_res ** 2 + 1e-12).cpu().numpy()

            pt_dir_p = torch.sqrt(pred_g["dir_x"] ** 2 + pred_g["dir_y"] ** 2 + 1e-8)
            pt_dir_t = torch.sqrt(dir_xt ** 2 + dir_yt ** 2 + 1e-8)
            eta_dir_p = torch.asinh(pred_g["dir_z"] / pt_dir_p)
            eta_dir_t = torch.asinh(dir_zt / pt_dir_t)
            dphi_dir = wrap_angle_safe(torch.atan2(pred_g["dir_y"], pred_g["dir_x"]) - torch.atan2(dir_yt, dir_xt))
            delta_r_dir_np = torch.sqrt((eta_dir_p - eta_dir_t) ** 2 + dphi_dir ** 2 + 1e-12).cpu().numpy()

            res_map["pos_dist"] = dist_3d
            res_map["delta_r_pos"] = delta_r_pos_np
            res_map["delta_r_dir"] = delta_r_dir_np

            p_reach_np = pred_g["p_reach"].cpu().numpy()
            valid_np = raw_np["prop_valid"]
            valid_b = np.zeros_like(valid_np)
            valid_b[:, :N_BARREL] = valid_np[:, :N_BARREL]
            valid_e = np.zeros_like(valid_np)
            valid_e[:, N_BARREL:] = valid_np[:, N_BARREL:]

            def _mask_for(key: str, base: np.ndarray) -> np.ndarray:
                if key in ("pos_z", "err_z"):
                    return base & valid_b
                if key in ("pos_r", "err_r"):
                    return base & valid_e
                return base

            vm_surf = valid_np & y_truth[:, None]
            if np.any(vm_surf):
                for k in res_map:
                    mk = _mask_for(k, vm_surf)
                    if np.any(mk):
                        res_mu[k].append(res_map[k][mk])
                ang_mu_all_list.append(ang_mrad[vm_surf])

            valid_flat = np.flatnonzero(valid_np.ravel())
            if len(valid_flat):
                take = valid_flat if len(valid_flat) <= 50000 else rng.choice(valid_flat, size=50000, replace=False)
                reach_valid_all.append(p_reach_np.ravel()[take])
                for k in res_map:
                    mk_flat = np.flatnonzero(_mask_for(k, valid_np).ravel())
                    if len(mk_flat):
                        tk = mk_flat if len(mk_flat) <= 50000 else rng.choice(mk_flat, size=50000, replace=False)
                        res_all[k].append(res_map[k].ravel()[tk])
            inv_flat = np.flatnonzero((~valid_np).ravel())
            if len(inv_flat):
                take_i = inv_flat if len(inv_flat) <= 50000 else rng.choice(inv_flat, size=50000, replace=False)
                reach_invalid_all.append(p_reach_np.ravel()[take_i])

            # Pred-vs-True 2D samples (clean cylindrical quantities)
            if ev0 < 1500 and len(valid_flat):
                take_p = valid_flat if len(valid_flat) <= 40000 else rng.choice(valid_flat, size=40000, replace=False)
                ln10 = math.log(10.0)
                pvt_true["dphi"].append(tgt_g["dphi"].cpu().numpy().ravel()[take_p])
                pvt_pred["dphi"].append(pred_g["dphi"].cpu().numpy().ravel()[take_p])
                pvt_true["log10_err_phi"].append((tgt_g["log_err_phi"].cpu().numpy() / ln10).ravel()[take_p])
                pvt_pred["log10_err_phi"].append((pred_g["log_err_phi"].cpu().numpy() / ln10).ravel()[take_p])

                vb = valid_np[:, :N_BARREL]
                if np.any(vb):
                    pvt_true["barrel_z"].append(tgt_g["z"][:, :N_BARREL].cpu().numpy()[vb])
                    pvt_pred["barrel_z"].append(pred_g["z"][:, :N_BARREL].cpu().numpy()[vb])
                    pvt_true["log10_err_z"].append((tgt_g["log_err_rz"][:, :N_BARREL].cpu().numpy() / ln10)[vb])
                    pvt_pred["log10_err_z"].append((pred_g["log_err_rz"][:, :N_BARREL].cpu().numpy() / ln10)[vb])
                ve = valid_np[:, N_BARREL:]
                if np.any(ve):
                    r_e_t = tgt_g["r"][:, N_BARREL:].cpu().numpy()[ve]
                    r_e_p = pred_g["r"][:, N_BARREL:].cpu().numpy()[ve]
                    er_t = (tgt_g["log_err_rz"][:, N_BARREL:].cpu().numpy() / ln10)[ve]
                    er_p = (pred_g["log_err_rz"][:, N_BARREL:].cpu().numpy() / ln10)[ve]
                    if len(r_e_t) > 40000:
                        sel_e = rng.choice(len(r_e_t), size=40000, replace=False)
                        r_e_t, r_e_p, er_t, er_p = r_e_t[sel_e], r_e_p[sel_e], er_t[sel_e], er_p[sel_e]
                    pvt_true["endcap_r"].append(r_e_t)
                    pvt_pred["endcap_r"].append(r_e_p)
                    pvt_true["log10_err_r"].append(er_t)
                    pvt_pred["log10_err_r"].append(er_p)

            for s in range(N_SURFACES):
                vm = valid_np[:, s] & y_truth
                if np.any(vm):
                    bend_st_mu[s].append(np.abs(pos_phi_np[vm, s]))
                    nonb_st_mu[s].append(np.abs(pos_nonb_np[vm, s]))
                    dist_st_mu[s].append(dist_3d[vm, s])
                    ang_st_mu[s].append(ang_mrad[vm, s])

            gate_valid_mu += int(np.count_nonzero(vm_surf))
            gate_cut_mu += int(np.count_nonzero(vm_surf & (p_reach_np <= 0.005)))
            mono_viol_b += int(np.count_nonzero((np.diff(p_reach_np[:, :N_BARREL], axis=1) > 1e-4).any(axis=1)))
            mono_viol_e += int(np.count_nonzero((np.diff(p_reach_np[:, N_BARREL:], axis=1) > 1e-4).any(axis=1)))

            pt_np = np.hypot(ocyl7_np[:, 3], ocyl7_np[:, 4])
            abs_eta_np = np.abs(np.arcsinh(ocyl7_np[:, 5] / np.maximum(pt_np, 1e-6)))
            ov_mask = valid_np & ((abs_eta_np >= 0.8) & (abs_eta_np <= 1.6))[:, None]
            if np.any(ov_mask):
                ov_vals = dist_3d[ov_mask]
                if len(ov_vals) > 20000:
                    ov_vals = rng.choice(ov_vals, size=20000, replace=False)
                overlap_errs.append(ov_vals)

            masked_d = np.where(valid_np, dist_3d, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                trk_med = np.nanmedian(masked_d, axis=1).astype(np.float32)

            mu_ok = y_mu & np.isfinite(trk_med)
            if np.any(mu_ok):
                eb = np.digitize(abs_eta_np[mu_ok], eta_edges_2d) - 1
                pb = np.digitize(pt_np[mu_ok], pt_edges_2d) - 1
                for ei, pi, val in zip(eb, pb, trk_med[mu_ok]):
                    if 0 <= ei < len(eta_edges_2d) - 1 and 0 <= pi < len(pt_edges_2d) - 1:
                        err_2d_lists[ei][pi].append(float(val))
                pb1 = np.digitize(pt_np[mu_ok], pt_edges_1d) - 1
                for bi in range(len(pt_edges_1d) - 1):
                    m = pb1 == bi
                    if np.any(m):
                        pt_err_mu[bi].append(trk_med[mu_ok][m])

            def _load_seg_np(pref: str, offs: np.ndarray):
                a, b = int(offs[ev0]), int(offs[ev1])
                if b <= a:
                    return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
                pos = np.stack([f[f"{pref}_pos_x"][a:b], f[f"{pref}_pos_y"][a:b], f[f"{pref}_pos_z"][a:b]], -1).astype(np.float32)
                dr = np.stack([f[f"{pref}_dir_x"][a:b], f[f"{pref}_dir_y"][a:b], f[f"{pref}_dir_z"][a:b]], -1).astype(np.float32)
                return pos, dr

            dt_p_np, dt_d_np = _load_seg_np("dt_seg", do)
            csc_p_np, csc_d_np = _load_seg_np("csc_seg", co)
            gem_p_np, gem_d_np = _load_seg_np("gem_seg", go)

            if ev0 == 0:
                pred_x_np = pred_g["x"].cpu().numpy()
                pred_y_np = pred_g["y"].cpu().numpy()
                pred_z_np = pred_g["z"].cpu().numpy()
                for ei in range(ev0, min(ev1, 80)):
                    ta, tb = int(to[ei] - t0), int(to[ei + 1] - t0)
                    mt = np.flatnonzero(y_truth[ta:tb])
                    if len(mt) == 0:
                        continue
                    v_mt = valid_np[ta:tb][mt]
                    n_b_hits = int(v_mt[:, :N_BARREL].sum())
                    n_e_hits = int(v_mt[:, N_BARREL:].sum())
                    score_ev = (10 if (n_b_hits > 0 and n_e_hits > 0) else 0) + min(n_b_hits, 8) + min(n_e_hits, 8)
                    if score_ev > best_event_score:
                        best_event_score = score_ev
                        da, db = int(do[ei] - do[ev0]), int(do[ei + 1] - do[ev0])
                        ca, cb = int(co[ei] - co[ev0]), int(co[ei + 1] - co[ev0])
                        ga, gb = int(go[ei] - go[ev0]), int(go[ei + 1] - go[ev0])
                        best_event_display = {
                            "event_idx": ei,
                            "pt": pt_np[ta:tb][mt],
                            "eta": np.arcsinh(ocyl7_np[ta:tb][mt, 5] / np.maximum(pt_np[ta:tb][mt], 1e-4)),
                            "valid": v_mt,
                            "true_xyz": np.stack([raw_np["prop_x"][ta:tb][mt], raw_np["prop_y"][ta:tb][mt], raw_np["prop_z"][ta:tb][mt]], axis=-1),
                            "pred_xyz": np.stack([pred_x_np[ta:tb][mt], pred_y_np[ta:tb][mt], pred_z_np[ta:tb][mt]], axis=-1),
                            "dt_pos": dt_p_np[da:db],
                            "csc_pos": csc_p_np[ca:cb],
                            "gem_pos": gem_p_np[ga:gb],
                        }

            if eval_topk:
                dt_p = torch.from_numpy(dt_p_np).to(device)
                dt_d = torch.from_numpy(dt_d_np).to(device)
                csc_p = torch.from_numpy(csc_p_np).to(device)
                csc_d = torch.from_numpy(csc_d_np).to(device)
                gem_p = torch.from_numpy(gem_p_np).to(device)
                gem_d = torch.from_numpy(gem_d_np).to(device)
                sc_chunk = torch.empty((n_c,), device=device, dtype=torch.float32)
                for ei in range(ev0, ev1):
                    ta, tb = int(to[ei] - t0), int(to[ei + 1] - t0)
                    if tb <= ta:
                        continue
                    da, db = int(do[ei] - do[ev0]), int(do[ei + 1] - do[ev0])
                    ca, cb = int(co[ei] - co[ev0]), int(co[ei + 1] - co[ev0])
                    ga, gb = int(go[ei] - go[ev0]), int(go[ei + 1] - go[ev0])
                    pos_t = torch.cat([dt_p[da:db], csc_p[ca:cb], gem_p[ga:gb]], dim=0)
                    dir_t = torch.cat([dt_d[da:db], csc_d[ca:cb], gem_d[ga:gb]], dim=0)
                    sub_t = torch.cat([
                        torch.zeros(db - da, device=device, dtype=torch.long),
                        torch.ones(cb - ca, device=device, dtype=torch.long),
                        torch.full((gb - ga,), 2, device=device, dtype=torch.long),
                    ])
                    sub_p = {k: pred_g[k][ta:tb] for k in ("p_reach", "x", "y", "z", "dir_x", "dir_y", "dir_z", "err1", "err2")}
                    pair = compute_pair_geometry(sub_p, pos_t, dir_t, sub_t)
                    sc_chunk[ta:tb] = score_topk_matcher(pair)
                topk_y.append(y_mu)
                topk_s.append(sc_chunk.cpu().numpy())

    def _cat(lst: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(lst) if lst else np.empty(0, dtype=np.float32)

    res_mu_c = {k: _cat(v) for k, v in res_mu.items()}
    res_all_c = {k: _cat(v) for k, v in res_all.items()}
    pvt_t_c = {k: _cat(v) for k, v in pvt_true.items()}
    pvt_p_c = {k: _cat(v) for k, v in pvt_pred.items()}
    bend_st_c = [_cat(x) for x in bend_st_mu]
    nonb_st_c = [_cat(x) for x in nonb_st_mu]
    dist_st_c = [_cat(x) for x in dist_st_mu]
    ang_st_c = [_cat(x) for x in ang_st_mu]
    ang_mu_all = _cat(ang_mu_all_list)
    pt_err_c = [_cat(x) for x in pt_err_mu]

    err_2d = np.full((len(eta_edges_2d) - 1, len(pt_edges_2d) - 1), np.nan, dtype=np.float32)
    for ei in range(len(eta_edges_2d) - 1):
        for pi in range(len(pt_edges_2d) - 1):
            if len(err_2d_lists[ei][pi]) >= 10:
                err_2d[ei, pi] = float(np.median(err_2d_lists[ei][pi]))

    all_dist_mu = _cat([a for a in dist_st_c if len(a)])
    all_ov = _cat(overlap_errs)
    topk_stats = _fast_auroc_and_tnr(np.concatenate(topk_y), np.concatenate(topk_s)) if topk_y else {}

    def _hist_payload(a: np.ndarray, lo: float, hi: float, nbins: int = 80) -> dict:
        in_rng = a[(a >= lo) & (a <= hi)]
        if len(in_rng) == 0:
            return {"lo": lo, "hi": hi, "density": []}
        h, _ = np.histogram(in_rng, bins=nbins, range=(lo, hi), density=True)
        return {"lo": lo, "hi": hi, "density": [round(float(v), 6) for v in h]}

    residual_summary = {}
    for k, _, _, _ in RES_SPECS:
        a = res_mu_c[k]
        residual_summary[k] = {
            "mean": round(float(np.mean(a)), 5) if len(a) else None,
            "sigma68": round(_iqr_sigma(a), 5) if len(a) else None,
            "abs_p95": round(float(np.quantile(np.abs(a), 0.95)), 5) if len(a) else None,
            "abs_p99": round(float(np.quantile(np.abs(a), 0.99)), 5) if len(a) else None,
        }

    for k, _, _, _ in MAG_SPECS:
        a = res_mu_c[k]
        residual_summary[k] = {
            "median": round(float(np.median(a)), 5) if len(a) else None,
            "p68": round(float(np.quantile(a, 0.68)), 5) if len(a) else None,
            "p95": round(float(np.quantile(a, 0.95)), 5) if len(a) else None,
            "p99": round(float(np.quantile(a, 0.99)), 5) if len(a) else None,
        }

    per_station = {}
    for s, name in enumerate(SURFACE_NAMES):
        dm, bm, nm, am = dist_st_c[s], bend_st_c[s], nonb_st_c[s], ang_st_c[s]
        per_station[name] = {
            "n_truth_mu": int(len(dm)),
            "dist3d_med_cm": round(float(np.median(dm)), 4) if len(dm) else None,
            "dist3d_p95_cm": round(float(np.quantile(dm, 0.95)), 4) if len(dm) else None,
            "bend_med_cm": round(float(np.median(bm)), 4) if len(bm) else None,
            "nonb_med_cm": round(float(np.median(nm)), 4) if len(nm) else None,
            "fail_gt10cm_pct": round(100.0 * float(np.mean(dm > 10.0)), 3) if len(dm) else None,
            "ang_med_mrad": round(float(np.median(am)), 3) if len(am) else None,
        }

    metrics = {
        "arch": arch,
        "model_kwargs": model_kwargs,
        "params": n_params,
        "prop_cpu_ms_1thread_1350trk": round(cpu_ms, 2),
        "events_evaluated": int(n_ev),
        "tracks_evaluated": int(total_tracks),
        "truth_muon_med_cm": round(float(np.median(all_dist_mu)), 4) if len(all_dist_mu) else None,
        "truth_muon_p90_cm": round(float(np.quantile(all_dist_mu, 0.90)), 4) if len(all_dist_mu) else None,
        "truth_muon_p95_cm": round(float(np.quantile(all_dist_mu, 0.95)), 4) if len(all_dist_mu) else None,
        "truth_muon_p99_cm": round(float(np.quantile(all_dist_mu, 0.99)), 4) if len(all_dist_mu) else None,
        "truth_muon_fail_gt10cm_pct": round(100.0 * float(np.mean(all_dist_mu > 10.0)), 3) if len(all_dist_mu) else None,
        "overlap_med_cm": round(float(np.median(all_ov)), 4) if len(all_ov) else None,
        "gate_p005_truth_mu_loss_pct": round(100.0 * gate_cut_mu / max(gate_valid_mu, 1), 5),
        "mono_violation_barrel_pct": round(100.0 * mono_viol_b / max(total_tracks, 1), 3),
        "mono_violation_endcap_pct": round(100.0 * mono_viol_e / max(total_tracks, 1), 3),
        "topk_2d": topk_stats,
        "residuals_truth_mu": residual_summary,
        "overlay_hists": {
            "pos_dist": _hist_payload(res_mu_c["pos_dist"], 0.0, 10.0, 80),
            "delta_r_pos": _hist_payload(res_mu_c["delta_r_pos"], 0.0, 0.04, 80),
            "pos_phi": _hist_payload(res_mu_c["pos_phi"], -5.0, 5.0, 80),
            "pos_r": _hist_payload(res_mu_c["pos_r"], -6.0, 6.0, 80),
            "pos_z": _hist_payload(res_mu_c["pos_z"], -6.0, 6.0, 80),
            "ang_mrad": _hist_payload(ang_mu_all, 0.0, 35.0, 70),
        },
        "per_station": per_station,
    }

    arrays = {
        "res_mu": res_mu_c,
        "res_all": res_all_c,
        "reach_v_all": _cat(reach_valid_all),
        "reach_i_all": _cat(reach_invalid_all),
        "pvt_true": pvt_t_c,
        "pvt_pred": pvt_p_c,
        "bend_st": bend_st_c,
        "nonb_st": nonb_st_c,
        "ang_st": ang_st_c,
        "eta_edges_2d": eta_edges_2d,
        "pt_edges_2d": pt_edges_2d,
        "err_2d": err_2d,
        "pt_edges_1d": pt_edges_1d,
        "pt_err_mu": pt_err_c,
        "event_display": best_event_display,
    }
    return metrics, arrays


def plot_single_propagator(
    metrics: dict,
    arr: dict,
    out_dir: Path,
    run_label: str,
    com: float = 14.0,
    sample_label: str = r"$\mu^+\mu^- + 200\,\mathrm{PU}$",
    cms_label: str = "Private Work",
) -> None:
    res_dir = out_dir / "01_residuals"
    pvt_dir = out_dir / "02_pred_vs_true"
    det_dir = out_dir / "03_detector_view"
    for d in (res_dir, pvt_dir, det_dir):
        d.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 01_residuals: 10 clean single-panel (10, 8) CMS histograms — ZERO titles
    # =========================================================================
    # 1. Reachability score distribution
    fig, ax = plt.subplots(figsize=(10, 8))
    bins_r = np.linspace(0.0, 1.0, 51)
    ymax = 1.0
    for vals, label, col in (
        (arr["reach_v_all"], "CMSSW reachable (valid = 1)", CMS_BLUE),
        (arr["reach_i_all"], "CMSSW unreachable (valid = 0)", CMS_RED),
    ):
        if len(vals):
            h, _ = np.histogram(vals, bins=bins_r, density=True)
            ymax = max(ymax, float(h.max()))
            ax.stairs(h, bins_r, color=col, lw=2.5, label=label)
    ax.axvline(0.005, color="0.3", ls="--", lw=1.6,
               label=rf"Gate $p > 0.005$ (Truth $\mu$ loss = {metrics['gate_p005_truth_mu_loss_pct']:.3f}%)")
    ax.set_yscale("log")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(1e-4, ymax * 60.0)
    ax.set_xlabel(r"Predicted Reachability $p_{\mathrm{reach}}$")
    ax.set_ylabel("Normalized")
    ax.grid(alpha=0.15)
    ax.legend(loc="upper center", frameon=False, fontsize=16, title=f"{sample_label}  ({run_label})", title_fontsize=16)
    _save_cms(ax, res_dir / "reach.png", com, cms_label)

    # 2..10. Nine continuous variable residuals (NO np.clip spikes, generous top headroom!)
    for k, xlabel, fname, (lo, hi) in RES_SPECS:
        fig, ax = plt.subplots(figsize=(10, 8))
        bins = np.linspace(lo, hi, 81)
        a_all, a_mu = arr["res_all"][k], arr["res_mu"][k]
        ymax = 1e-2
        ymin = 1e-4
        if len(a_all):
            h_all, _ = np.histogram(a_all, bins=bins, range=(lo, hi), density=True)
            if h_all.max() > 0:
                ymax = max(ymax, float(h_all.max()))
                pos_vals = h_all[h_all > 0]
                ymin = min(ymin, float(pos_vals.min()) * 0.5)
            ax.stairs(h_all, bins, fill=True, color=CMS_GRAY, alpha=0.28, edgecolor="0.45", lw=1.4,
                      label=rf"All tracks ($\sigma_{{68}} = {_iqr_sigma(a_all):.3g}$)")
        if len(a_mu):
            h_mu, _ = np.histogram(a_mu, bins=bins, range=(lo, hi), density=True)
            if h_mu.max() > 0:
                ymax = max(ymax, float(h_mu.max()))
            ax.stairs(
                h_mu, bins, color=CMS_RED, lw=2.5,
                label=(rf"Truth $\mu$ ($\mu={np.mean(a_mu):+.2g}$, $\sigma_{{68}}={_iqr_sigma(a_mu):.3g}$, "
                       rf"p95 = {np.quantile(np.abs(a_mu), 0.95):.3g})"),
            )
        ax.axvline(0.0, color="0.3", ls=":", lw=1.4)
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(max(ymin, ymax * 1e-4), ymax * 45.0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Normalized")
        ax.grid(alpha=0.15)
        ax.legend(loc="upper left", frameon=False, fontsize=15, title=f"{sample_label}  ({run_label})", title_fontsize=15)
        _save_cms(ax, res_dir / fname, com, cms_label)

    # 11..13. Non-negative magnitude histograms: 3D distance [cm] + CMS Delta R(eta, phi)
    for k, xlabel, fname, (lo, hi) in MAG_SPECS:
        fig, ax = plt.subplots(figsize=(10, 8))
        bins = np.linspace(lo, hi, 81)
        a_all, a_mu = arr["res_all"][k], arr["res_mu"][k]
        ymax = 1e-2
        ymin = 1e-4
        if len(a_all):
            h_all, _ = np.histogram(a_all, bins=bins, range=(lo, hi), density=True)
            if h_all.max() > 0:
                ymax = max(ymax, float(h_all.max()))
                pos_vals = h_all[h_all > 0]
                ymin = min(ymin, float(pos_vals.min()) * 0.5)
            ax.stairs(h_all, bins, fill=True, color=CMS_GRAY, alpha=0.28, edgecolor="0.45", lw=1.4,
                      label=f"All tracks (med = {np.median(a_all):.3g}, p95 = {np.quantile(a_all, 0.95):.3g})")
        if len(a_mu):
            h_mu, _ = np.histogram(a_mu, bins=bins, range=(lo, hi), density=True)
            if h_mu.max() > 0:
                ymax = max(ymax, float(h_mu.max()))
            ax.stairs(
                h_mu, bins, color=CMS_RED, lw=2.5,
                label=(rf"Truth $\mu$ (med = {np.median(a_mu):.3g}, "
                       rf"p68 = {np.quantile(a_mu, 0.68):.3g}, p95 = {np.quantile(a_mu, 0.95):.3g})"),
            )
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(max(ymin, ymax * 1e-4), ymax * 45.0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Normalized")
        ax.grid(alpha=0.15)
        ax.legend(loc="upper right", frameon=False, fontsize=15, title=f"{sample_label}  ({run_label})", title_fontsize=15)
        _save_cms(ax, res_dir / fname, com, cms_label)

    # =========================================================================
    # 02_pred_vs_true: Clean single-panel (10, 8) 2D correlation plots
    # =========================================================================
    pvt_specs = [
        ("dphi", r"$\Delta\phi$ [rad]", "dphi.png", (-1.6, 1.6)),
        ("barrel_z", r"Barrel $z$ [cm]", "barrel_z.png", (-720.0, 720.0)),
        ("endcap_r", r"Endcap $r$ [cm]", "endcap_r.png", (20.0, 500.0)),
        ("log10_err_r", r"Endcap $\log_{10}(\mathrm{err}_r\ [\mathrm{cm}])$", "err_r.png", (-0.4, 2.0)),
        ("log10_err_phi", r"Azimuthal $\log_{10}(\mathrm{err}_\phi\ [\mathrm{cm}])$", "err_phi.png", (-0.4, 2.0)),
        ("log10_err_z", r"Barrel $\log_{10}(\mathrm{err}_z\ [\mathrm{cm}])$", "err_z.png", (-0.4, 2.0)),
    ]
    for k, label, fname, (lo, hi) in pvt_specs:
        t_v, p_v = arr["pvt_true"][k], arr["pvt_pred"][k]
        if len(t_v) == 0:
            continue
        fig, ax = plt.subplots(figsize=(10, 8))
        _, _, _, im = ax.hist2d(t_v, p_v, bins=85, range=[[lo, hi], [lo, hi]], norm=LogNorm(), cmap="viridis")
        ax.plot([lo, hi], [lo, hi], color=CMS_RED, ls="--", lw=1.8, alpha=0.9, label="y = x")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"CMSSW True {label}")
        ax.set_ylabel(f"Neural Pred {label}")
        ax.grid(alpha=0.15)
        r_corr = float(np.corrcoef(t_v, p_v)[0, 1]) if len(t_v) > 10 else float("nan")
        ax.legend(loc="upper left", frameon=False, fontsize=17, title=f"{run_label}  (r = {r_corr:.4f})", title_fontsize=16)
        cbar = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.046)
        cbar.set_label("Tracks / bin", fontsize=20)
        cbar.ax.tick_params(labelsize=16)
        _save_cms(ax, pvt_dir / fname, com, cms_label)

    # =========================================================================
    # 03_detector_view: Clean single-panel (10, 8) station, kinematic & event views
    # =========================================================================
    x = np.arange(N_SURFACES)

    # 1. Per-station position accuracy
    fig, ax = plt.subplots(figsize=(10, 8))
    b_med = [float(np.median(a)) if len(a) else np.nan for a in arr["bend_st"]]
    b_p95 = [float(np.quantile(a, 0.95)) if len(a) else np.nan for a in arr["bend_st"]]
    n_med = [float(np.median(a)) if len(a) else np.nan for a in arr["nonb_st"]]
    ax.bar(x - 0.19, b_med, width=0.36, color=CMS_BLUE, label=r"Bending $|\Delta(r\phi)|$ (median)")
    ax.bar(x + 0.19, n_med, width=0.36, color=CMS_ORANGE, label=r"Non-bending $|\Delta z / \Delta r|$ (median)")
    ax.scatter(x - 0.19, b_p95, color=CMS_RED, marker="D", s=70, zorder=5, label=r"Bending $|\Delta(r\phi)|$ (95%)")
    ax.axvline(N_BARREL - 0.5, color="0.4", ls="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right")
    ax.set_yscale("log")
    vals_pos = [v for v in (*b_med, *n_med, *b_p95) if np.isfinite(v) and v > 0]
    if vals_pos:
        ax.set_ylim(min(vals_pos) * 0.5, max(vals_pos) * 18.0)
    ax.set_ylabel(r"Truth $\mu$ Position Error [cm]")
    ax.grid(True, axis="y", alpha=0.15)
    ax.legend(loc="upper right", frameon=False, fontsize=16, title=f"{sample_label}  ({run_label})", title_fontsize=16)
    _save_cms(ax, det_dir / "station_position.png", com, cms_label)

    # 2. Per-station angular accuracy
    fig, ax = plt.subplots(figsize=(10, 8))
    a_med = [float(np.median(a)) if len(a) else np.nan for a in arr["ang_st"]]
    a_p90 = [float(np.quantile(a, 0.90)) if len(a) else np.nan for a in arr["ang_st"]]
    ax.bar(x, a_med, width=0.55, color=CMS_BLUE, alpha=0.9, label=r"Truth $\mu$ $\Delta\theta$ (median)")
    ax.scatter(x, a_p90, color=CMS_RED, marker="D", s=75, zorder=5, label=r"Truth $\mu$ $\Delta\theta$ (90%)")
    ax.axvline(N_BARREL - 0.5, color="0.4", ls="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right")
    ax.set_yscale("log")
    vals_ang = [v for v in (*a_med, *a_p90) if np.isfinite(v) and v > 0]
    if vals_ang:
        ax.set_ylim(min(vals_ang) * 0.5, max(vals_ang) * 12.0)
    ax.set_ylabel(r"Direction Error $\Delta\theta$ [mrad]")
    ax.grid(True, axis="y", alpha=0.15)
    ax.legend(loc="upper right", frameon=False, fontsize=16, title=f"{sample_label}  ({run_label})", title_fontsize=16)
    _save_cms(ax, det_dir / "station_direction.png", com, cms_label)

    # 3. 2D (|eta|, pT) median 3D error map
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    im = ax.pcolormesh(
        arr["eta_edges_2d"], arr["pt_edges_2d"], np.ma.masked_invalid(arr["err_2d"].T),
        norm=LogNorm(vmin=0.1, vmax=10.0), cmap=cmap, shading="auto",
    )
    ax.set_yscale("log")
    ax.set_xlabel(r"Tracker Muon $|\eta|$")
    ax.set_ylabel(r"Tracker Muon $p_T$ [GeV]")
    cbar = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.046)
    cbar.set_label("Median 3D Propagation Error [cm]", fontsize=20)
    cbar.ax.tick_params(labelsize=16)
    _save_cms(ax, det_dir / "err_2d_pt_eta.png", com, cms_label)

    # 4. 1D pT quantiles (Median / 90% / 95% / 99%)
    fig, ax = plt.subplots(figsize=(10, 8))
    pe = arr["pt_edges_1d"]
    ctrs = np.sqrt(pe[:-1] * pe[1:])
    med_p = [float(np.median(a)) if len(a) >= 10 else np.nan for a in arr["pt_err_mu"]]
    p90_p = [float(np.quantile(a, 0.90)) if len(a) >= 10 else np.nan for a in arr["pt_err_mu"]]
    p95_p = [float(np.quantile(a, 0.95)) if len(a) >= 10 else np.nan for a in arr["pt_err_mu"]]
    p99_p = [float(np.quantile(a, 0.99)) if len(a) >= 10 else np.nan for a in arr["pt_err_mu"]]
    ax.plot(ctrs, med_p, "o-", color=CMS_BLUE, lw=2.5, ms=7, label="Median")
    ax.plot(ctrs, p90_p, "s--", color=CMS_ORANGE, lw=2.2, ms=7, label="90th percentile")
    ax.plot(ctrs, p95_p, "D-.", color=CMS_PURPLE, lw=2.2, ms=6, label="95th percentile")
    ax.plot(ctrs, p99_p, "^:", color=CMS_RED, lw=2.2, ms=7, label="99th percentile")
    ax.set_xscale("log")
    ax.set_yscale("log")
    vals_q = [v for v in (*med_p, *p99_p) if np.isfinite(v) and v > 0]
    if vals_q:
        ax.set_ylim(min(vals_q) * 0.6, max(vals_q) * 10.0)
    ax.set_xlabel(r"Tracker Muon $p_T$ [GeV]")
    ax.set_ylabel("3D Propagation Error [cm]")
    ax.grid(True, which="both", alpha=0.15)
    ax.legend(loc="upper right", frameon=False, fontsize=16, title=f"{sample_label}  ({run_label})", title_fontsize=16)
    _save_cms(ax, det_dir / "err_vs_pt.png", com, cms_label)

    # 5. Real Event Display — TWO separate clean (10, 8) plots (x-y and z-r)
    ed = arr.get("event_display")
    if ed is not None:
        # 5a. Transverse x-y view
        fig, ax = plt.subplots(figsize=(9, 9))
        theta = np.linspace(0, 2 * np.pi, 360)
        for rad in BARREL_RADII:
            ax.plot(rad * np.cos(theta), rad * np.sin(theta), color="0.80", lw=1.1, ls="--", zorder=1)
        ax.plot(120 * np.cos(theta), 120 * np.sin(theta), color="0.65", lw=1.1, ls=":", zorder=1)
        if len(ed["dt_pos"]):
            ax.scatter(ed["dt_pos"][:, 0], ed["dt_pos"][:, 1], c=CMS_RED, marker="*", s=95, alpha=0.85, zorder=3, label="DT segments")
        palette = [CMS_BLUE, CMS_ORANGE, CMS_PURPLE, CMS_GREEN]
        labeled_prop = False
        for ti in range(len(ed["pt"])):
            vb = ed["valid"][ti, :N_BARREL]
            if not np.any(vb):
                continue
            btx = ed["true_xyz"][ti, :N_BARREL, 0][vb]
            bty = ed["true_xyz"][ti, :N_BARREL, 1][vb]
            bpx = ed["pred_xyz"][ti, :N_BARREL, 0][vb]
            bpy = ed["pred_xyz"][ti, :N_BARREL, 1][vb]
            ax.plot(np.r_[0.0, btx], np.r_[0.0, bty], color=palette[ti % len(palette)], lw=1.8, alpha=0.75, zorder=2)
            ax.scatter(btx, bty, facecolors="none", edgecolors=CMS_GREEN, s=140, lw=2.3, zorder=4,
                       label="CMSSW True" if not labeled_prop else None)
            ax.scatter(bpx, bpy, c=CMS_BLUE, marker="x", s=100, lw=2.3, zorder=5,
                       label="Neural Pred" if not labeled_prop else None)
            labeled_prop = True
        ax.set_aspect("equal")
        ax.set_xlim(-820, 820)
        ax.set_ylim(-820, 820)
        ax.set_xlabel("x [cm]")
        ax.set_ylabel("y [cm]")
        ax.legend(loc="upper left", frameon=False, fontsize=16, title=f"Event #{ed['event_idx']} ({run_label})", title_fontsize=15)
        _save_cms(ax, det_dir / "event_xy.png", com, cms_label)

        # 5b. Longitudinal z-r view
        fig, ax = plt.subplots(figsize=(11, 8))
        for rad in BARREL_RADII:
            ax.plot([-660, 660], [rad, rad], color="0.80", lw=1.1, ls="--", zorder=1)
        for z_abs in ENDCAP_ABS_Z:
            ax.plot([z_abs, z_abs], [50, 720], color="0.80", lw=1.1, ls="--", zorder=1)
            ax.plot([-z_abs, -z_abs], [50, 720], color="0.80", lw=1.1, ls="--", zorder=1)
        all_segs = np.concatenate([ed["dt_pos"], ed["csc_pos"], ed["gem_pos"]], axis=0)
        if len(all_segs):
            ax.scatter(all_segs[:, 2], np.hypot(all_segs[:, 0], all_segs[:, 1]),
                       c=CMS_RED, marker="*", s=75, alpha=0.7, zorder=3, label="DT/CSC/GEM segments")
        for ti in range(len(ed["pt"])):
            v = ed["valid"][ti]
            tx, ty, tz = ed["true_xyz"][ti, v, 0], ed["true_xyz"][ti, v, 1], ed["true_xyz"][ti, v, 2]
            px, py, pz = ed["pred_xyz"][ti, v, 0], ed["pred_xyz"][ti, v, 1], ed["pred_xyz"][ti, v, 2]
            tr, pr = np.hypot(tx, ty), np.hypot(px, py)
            order = np.argsort(np.hypot(tz, tr))
            ax.plot(np.r_[0.0, tz[order]], np.r_[0.0, tr[order]], color=palette[ti % len(palette)], lw=1.8, alpha=0.75, zorder=2,
                    label=rf"$\mu_{ti+1}$ ($p_T={ed['pt'][ti]:.1f}$ GeV, $\eta={ed['eta'][ti]:+.2f}$)")
            ax.scatter(tz, tr, facecolors="none", edgecolors=CMS_GREEN, s=140, lw=2.3, zorder=4,
                       label="CMSSW True" if ti == 0 else None)
            ax.scatter(pz, pr, c=CMS_BLUE, marker="x", s=100, lw=2.3, zorder=5,
                       label="Neural Pred" if ti == 0 else None)
        ax.set_xlim(-1120, 1120)
        ax.set_ylim(0, 880)
        ax.set_xlabel("z [cm]")
        ax.set_ylabel("r [cm]")
        ax.legend(loc="upper center", frameon=False, fontsize=14, ncol=2)
        _save_cms(ax, det_dir / "event_zr.png", com, cms_label)

    (out_dir / "prop_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved CMS-style propagator plots -> {out_dir}")


def plot_grid_summary(
    records: dict[str, dict],
    out_dir: Path,
    com: float = 14.0,
    cms_label: str = "Private Work",
) -> None:
    """Generate clean single-panel CMS comparison plots across a Propagator architecture grid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not records:
        raise SystemExit("No propagator metrics found for grid summary.")

    names = sorted(records.keys(), key=lambda n: (records[n]["params"], n))
    cpus = [records[n]["prop_cpu_ms_1thread_1350trk"] for n in names]
    meds = [records[n]["truth_muon_med_cm"] for n in names]
    p95s = [records[n]["truth_muon_p95_cm"] for n in names]
    tk_tnr = [records[n].get("topk_2d", {}).get("tnr999_pct", np.nan) for n in names]

    # 1. Pareto: CPU ms vs Truth mu error [cm]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(cpus, meds, s=110, color=CMS_BLUE, zorder=4, label=r"Truth $\mu$ median [cm]")
    ax.scatter(cpus, p95s, s=95, color=CMS_RED, marker="D", zorder=4, label=r"Truth $\mu$ 95% [cm]")
    for n, cx, my in zip(names, cpus, meds):
        ax.annotate(n.replace("prop-resmlp-", ""), (cx, my), textcoords="offset points", xytext=(6, 5), fontsize=13)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Propagator 1-Thread CPU Latency [ms / event]")
    ax.set_ylabel(r"Truth $\mu$ 3D Error [cm]")
    ax.grid(True, which="both", alpha=0.15)
    ax.legend(loc="upper right", frameon=False, fontsize=17)
    _save_cms(ax, out_dir / "pareto_error.png", com, cms_label)

    # 2. Pareto: CPU ms vs zero-param TopK-2D TNR@99.9%
    valid_tk = [(n, cx, ty) for n, cx, ty in zip(names, cpus, tk_tnr) if np.isfinite(ty)]
    if valid_tk:
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter([v[1] for v in valid_tk], [v[2] for v in valid_tk], s=120, color=CMS_GREEN, zorder=4)
        for n, cx, ty in valid_tk:
            ax.annotate(n.replace("prop-resmlp-", ""), (cx, ty), textcoords="offset points", xytext=(6, 5), fontsize=13)
        ax.set_xscale("log")
        ax.set_xlabel("Propagator 1-Thread CPU Latency [ms / event]")
        ax.set_ylabel("Zero-Param TopK-2D TNR @ WP 99.9% [%]")
        ax.grid(True, which="both", alpha=0.15)
        _save_cms(ax, out_dir / "pareto_topk.png", com, cms_label)

    # 3. Width x Depth heatmaps (individual crisp plots)
    parsed = [(int(m.group(1)), int(m.group(2)), n) for n in names if (m := re.search(r"(\d+)x(\d+)$", n))]
    widths = sorted({w for w, _, _ in parsed})
    depths = sorted({d for _, d, _ in parsed})
    if widths and depths:
        hm_specs = [
            ("truth_muon_med_cm", r"Truth $\mu$ Median 3D Error [cm]", "heatmap_med_cm.png", "viridis_r", "{:.3f}"),
            ("truth_muon_p95_cm", r"Truth $\mu$ 95% 3D Error [cm]", "heatmap_p95_cm.png", "viridis_r", "{:.2f}"),
            ("prop_cpu_ms_1thread_1350trk", "1-Thread CPU Latency [ms / event]", "heatmap_cpu_ms.png", "magma_r", "{:.1f}"),
        ]
        for key, clabel, fname, cmap, fmt in hm_specs:
            grid = np.full((len(widths), len(depths)), np.nan)
            for w, d, n in parsed:
                val = records[n].get(key)
                if val is not None:
                    grid[widths.index(w), depths.index(d)] = float(val)
            fig, ax = plt.subplots(figsize=(9.5, 8))
            im = ax.imshow(grid, cmap=cmap, aspect="auto")
            ax.set_xticks(range(len(depths)))
            ax.set_xticklabels([str(d) for d in depths])
            ax.set_yticks(range(len(widths)))
            ax.set_yticklabels([str(w) for w in widths])
            ax.set_xlabel("Depth (ResMLP Blocks)")
            ax.set_ylabel("Width (Hidden Dimension)")
            for wi in range(len(widths)):
                for di in range(len(depths)):
                    v = grid[wi, di]
                    if np.isfinite(v):
                        ax.text(di, wi, fmt.format(v), ha="center", va="center", color="white",
                                fontsize=18, fontweight="bold",
                                bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.35, lw=0))
            cbar = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.046)
            cbar.set_label(clabel, fontsize=20)
            cbar.ax.tick_params(labelsize=16)
            _save_cms(ax, out_dir / fname, com, cms_label)

    # 4. Individual residual overlays across grid models
    cmap_l = plt.get_cmap("tab10")
    for okey, xlabel, fname in (
        ("pos_dist", r"3D Position Error $d_{3\mathrm{D}}$ [cm]", "overlay_pos_dist.png"),
        ("delta_r_pos", r"Position $\Delta R(\eta, \phi)$", "overlay_delta_r.png"),
        ("pos_phi", r"Azimuthal Residual $r\,\Delta\phi$ [cm]", "overlay_pos_phi.png"),
        ("pos_r", r"Endcap Radial Residual $\Delta r$ [cm]", "overlay_pos_r.png"),
        ("pos_z", r"Barrel Longitudinal Residual $\Delta z$ [cm]", "overlay_pos_z.png"),
        ("ang_mrad", r"Direction Error $\Delta\theta$ [mrad]", "overlay_ang.png"),
    ):
        fig, ax = plt.subplots(figsize=(10, 8))
        ymax = 1e-2
        for idx, n in enumerate(names):
            hp = records[n].get("overlay_hists", {}).get(okey)
            if not hp or not hp.get("density"):
                continue
            dens = np.asarray(hp["density"])
            edges = np.linspace(hp["lo"], hp["hi"], len(dens) + 1)
            ymax = max(ymax, float(dens.max()))
            ax.stairs(dens, edges, lw=2.2, color=cmap_l(idx % 10), label=n.replace("prop-resmlp-", ""))
        ax.set_yscale("log")
        ax.set_ylim(ymax * 1e-4, ymax * 40.0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Normalized")
        ax.grid(alpha=0.15)
        ax.legend(loc="upper right", frameon=False, fontsize=14, ncol=2)
        _save_cms(ax, out_dir / fname, com, cms_label)

    # 5. Station-by-station median comparison across grid models
    fig, ax = plt.subplots(figsize=(10, 8))
    x = np.arange(N_SURFACES)
    vals_all = []
    for idx, n in enumerate(names):
        st = records[n].get("per_station", {})
        med_s = [st.get(s, {}).get("dist3d_med_cm", np.nan) for s in SURFACE_NAMES]
        vals_all.extend(v for v in med_s if np.isfinite(v) and v > 0)
        ax.plot(x, med_s, "o-", color=cmap_l(idx % 10), lw=2.2, ms=6, label=n.replace("prop-resmlp-", ""))
    ax.axvline(N_BARREL - 0.5, color="0.4", ls="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right")
    ax.set_yscale("log")
    if vals_all:
        ax.set_ylim(min(vals_all) * 0.5, max(vals_all) * 12.0)
    ax.set_ylabel(r"Truth $\mu$ Median 3D Error [cm]")
    ax.grid(True, axis="y", alpha=0.15)
    ax.legend(loc="upper right", frameon=False, fontsize=14, ncol=2)
    _save_cms(ax, out_dir / "overlay_stations.png", com, cms_label)

    (out_dir / "prop_grid_summary.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Saved CMS-style grid summary plots -> {out_dir}")


def main() -> int:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="phase2-mc")
    ap.add_argument("--prop-ckpt", type=Path, default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--h5", type=Path, default=None)
    ap.add_argument("--local-cache", type=Path, default=None)
    ap.add_argument("--max-events", type=int, default=5000)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--cms-label", default="Private Work")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(dataset=args.dataset)
    com = float(cfg.get("DMR_COM_ENERGY", "14.0"))
    sample_label = cfg.get("DMR_SAMPLE_LABEL", r"$\mu^+\mu^- + 200\,\mathrm{PU}$")
    h5_src = (args.h5 or (STAGE_DIRS["02_dataset"] / args.dataset / "test.h5")).resolve()
    device = torch.device(args.device)

    if args.prop_ckpt is not None:
        h5_local = stage_h5_to_local(h5_src, args.local_cache)
        rname = args.run_name or args.prop_ckpt.parent.name
        out_dir = args.output or (STAGE_DIRS["06_eval_prop_model"] / args.dataset / rname)
        metrics, arr = evaluate_single_propagator(args.prop_ckpt, h5_local, max_events=args.max_events, device=device)
        plot_single_propagator(metrics, arr, out_dir, rname, com=com, sample_label=sample_label, cms_label=args.cms_label)
        return 0

    if args.grid:
        model_root = STAGE_DIRS["04_model"] / args.dataset
        eval_root = STAGE_DIRS["06_eval_prop_model"] / args.dataset
        ckpts = sorted(p for p in model_root.glob("prop-resmlp-*/propagator.pt") if "-match-" not in p.parent.name)
        if not ckpts:
            raise SystemExit(f"No propagator.pt found under {model_root}/prop-resmlp-*/")
        h5_local: Path | None = None
        records: dict[str, dict] = {}
        for ckpt in ckpts:
            rname = ckpt.parent.name
            m_out = eval_root / rname
            m_json = m_out / "prop_metrics.json"
            if m_json.is_file() and not args.force:
                records[rname] = json.loads(m_json.read_text())
                print(f"Loaded cached {m_json}")
            else:
                if h5_local is None:
                    h5_local = stage_h5_to_local(h5_src, args.local_cache)
                print(f"Evaluating {rname} ({ckpt})...", flush=True)
                metrics, arr = evaluate_single_propagator(ckpt, h5_local, max_events=args.max_events, device=device)
                plot_single_propagator(metrics, arr, m_out, rname, com=com, sample_label=sample_label, cms_label=args.cms_label)
                records[rname] = metrics
        grid_out = args.output or (eval_root / "prop_grid_summary")
        plot_grid_summary(records, grid_out, com=com, cms_label=args.cms_label)
        return 0

    ap.error("Specify either --prop-ckpt PATH or --grid.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
