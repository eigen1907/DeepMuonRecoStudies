#!/usr/bin/env python3
"""Intuitive physics evaluation plots for standalone Neural Propagator models and 3x3 grids.

Single-model layout under 06_eval_model/<dataset>/<model>/:
  ├── prop_metrics.json
  ├── 01_residuals/
  │   ├── 00_residuals_grid.png      (2x5 dashboard of all 10 target variables)
  │   ├── res_reach.png              (p_reach score hist: valid=1 vs valid=0)
  │   ├── res_pos_bend.png           (Delta r*dphi [cm])
  │   ├── res_pos_nonbend.png        (Delta z [Barrel] / Delta r [Endcap] [cm])
  │   ├── res_dir_{ur,uphi,uz}.png   (local unit-direction residuals)
  │   ├── res_eloss.png              (Delta log(p_surf/p0))
  │   ├── res_err1.png / res_err2.png (log(pred_err / true_err))
  │   └── res_corr12.png             (Delta corr12)
  ├── 02_pred_vs_true/
  │   └── pred_vs_true_grid.png      (2x3 2D Pred-vs-True heatmaps with y=x line)
  └── 03_detector_view/
      ├── station_summary.png        (MB1..ME4 bending, non-bending & angular error)
      ├── err_vs_pt_eta.png          (2D |eta|-pT error map + pT tail & >10cm fail rate)
      └── event_display.png          (Real event x-y & z-r display: True vs Pred vs Segments)

Grid summary layout under 06_eval_model/<dataset>/prop_grid_summary/:
  ├── prop_grid_summary.json
  ├── prop_grid_pareto.png
  ├── prop_grid_heatmap.png
  ├── prop_grid_residuals.png        (Overlay of key residuals across models)
  └── prop_grid_station_overlay.png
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
    BARREL_Z_SCALE,
    ENDCAP_ABS_Z,
    ENDCAP_R_SCALE,
    N_BARREL,
    N_SURFACES,
    SURFACE_NAMES,
    encode_prop_targets,
    prop_h5_prefix,
)

plt.style.use(hep.style.CMS)


RES_SPECS: list[tuple[str, str, str, tuple[float, float]]] = [
    ("pos_bend", r"Bending $\Delta(r\phi)$ [cm]", "res_pos_bend.png", (-15.0, 15.0)),
    ("pos_nonbend", r"Non-bend $\Delta z$(B) / $\Delta r$(E) [cm]", "res_pos_nonbend.png", (-15.0, 15.0)),
    ("dir_ur", r"Direction $\Delta u_r$", "res_dir_ur.png", (-0.15, 0.15)),
    ("dir_uphi", r"Direction $\Delta u_\phi$", "res_dir_uphi.png", (-0.15, 0.15)),
    ("dir_uz", r"Direction $\Delta u_z$", "res_dir_uz.png", (-0.15, 0.15)),
    ("eloss", r"Energy Loss $\Delta \log(p_{\mathrm{surf}}/p_0)$", "res_eloss.png", (-0.4, 0.4)),
    ("err1", r"Bending Error $\log(\sigma_{1,\mathrm{pred}}/\sigma_{1,\mathrm{true}})$", "res_err1.png", (-0.5, 0.5)),
    ("err2", r"Non-bend Error $\log(\sigma_{2,\mathrm{pred}}/\sigma_{2,\mathrm{true}})$", "res_err2.png", (-0.5, 0.5)),
    ("corr12", r"Correlation $\Delta \rho_{12}$", "res_corr12.png", (-0.5, 0.5)),
]


def _benchmark_cpu_1thread(model: torch.nn.Module, n_tracks: int = 1350) -> float:
    """Measure 1-thread PyTorch CPU latency [ms/evt] for a typical PU200 event."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cpu_m = copy.deepcopy(model).cpu().eval()
        dummy = torch.randn(n_tracks, 7)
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

    # 10-variable residual accumulators (full Truth mu + subsampled All tracks)
    res_mu: dict[str, list[np.ndarray]] = {k: [] for k, _, _, _ in RES_SPECS}
    res_all: dict[str, list[np.ndarray]] = {k: [] for k, _, _, _ in RES_SPECS}
    reach_valid_mu: list[np.ndarray] = []
    reach_invalid_mu: list[np.ndarray] = []
    reach_valid_all: list[np.ndarray] = []
    reach_invalid_all: list[np.ndarray] = []

    # Pred-vs-True 2D sample accumulators (subsampled up to ~300k surface points)
    pvt_keys = ("dphi", "coord2_cm", "eloss", "log10_err1", "log10_err2", "corr12")
    pvt_true: dict[str, list[np.ndarray]] = {k: [] for k in pvt_keys}
    pvt_pred: dict[str, list[np.ndarray]] = {k: [] for k in pvt_keys}

    # Per-station accumulators
    bend_st_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    nonb_st_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    dist_st_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    ang_st_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    ang_all_list: list[np.ndarray] = []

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

            trk7_np = np.stack(
                [
                    f["track_px"][t0:t1],
                    f["track_py"][t0:t1],
                    f["track_pz"][t0:t1],
                    f["track_vx"][t0:t1],
                    f["track_vy"][t0:t1],
                    f["track_vz"][t0:t1],
                    np.asarray(f["track_charge"][t0:t1], dtype=np.float32),
                ],
                axis=-1,
            ).astype(np.float32)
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

            trk7_g = torch.from_numpy(trk7_np).to(device)
            p_keys = (
                "p_reach", "cos_dphi", "sin_dphi", "coord2",
                "u_r", "u_phi", "u_z", "log_p_ratio", "log_err1", "log_err2", "corr12",
                "x", "y", "z", "dir_x", "dir_y", "dir_z", "err1", "err2",
            )
            pred_g = {k: torch.empty((n_c, N_SURFACES), device=device, dtype=torch.float32) for k in p_keys}
            for bs in range(0, n_c, 32768):
                be = min(bs + 32768, n_c)
                pout = model(trk7_g[bs:be])
                for k in p_keys:
                    pred_g[k][bs:be] = pout[k]

            tgt_g = encode_prop_targets(
                trk7_g,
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

            r_t = torch.sqrt(px_t * px_t + py_t * py_t + 1e-8)
            r_p = torch.sqrt(pred_g["x"] ** 2 + pred_g["y"] ** 2 + 1e-8)
            dphi_res = torch.remainder(
                torch.atan2(pred_g["y"], pred_g["x"]) - torch.atan2(py_t, px_t) + math.pi, 2.0 * math.pi
            ) - math.pi
            res_map = {
                "pos_bend": (r_t * dphi_res).cpu().numpy(),
                "pos_nonbend": torch.cat(
                    [pred_g["z"][:, :N_BARREL] - pz_t[:, :N_BARREL], r_p[:, N_BARREL:] - r_t[:, N_BARREL:]], dim=-1
                ).cpu().numpy(),
                "dir_ur": (pred_g["u_r"] - tgt_g["u_r"]).cpu().numpy(),
                "dir_uphi": (pred_g["u_phi"] - tgt_g["u_phi"]).cpu().numpy(),
                "dir_uz": (pred_g["u_z"] - tgt_g["u_z"]).cpu().numpy(),
                "eloss": (pred_g["log_p_ratio"] - tgt_g["log_p_ratio"]).cpu().numpy(),
                "err1": (pred_g["log_err1"] - tgt_g["log_err1"]).cpu().numpy(),
                "err2": (pred_g["log_err2"] - tgt_g["log_err2"]).cpu().numpy(),
                "corr12": (pred_g["corr12"] - tgt_g["corr12"]).cpu().numpy(),
            }

            p_norm = torch.sqrt(ppx_t * ppx_t + ppy_t * ppy_t + ppz_t * ppz_t + 1e-8)
            cos_ang = (
                pred_g["dir_x"] * (ppx_t / p_norm)
                + pred_g["dir_y"] * (ppy_t / p_norm)
                + pred_g["dir_z"] * (ppz_t / p_norm)
            ).clamp(-1.0, 1.0)
            ang_mrad = (torch.acos(cos_ang) * 1000.0).cpu().numpy()

            p_reach_np = pred_g["p_reach"].cpu().numpy()
            valid_np = raw_np["prop_valid"]

            # Collect 10-variable residuals (Truth mu full; All tracks subsampled to ~40k/chunk)
            vm_surf = valid_np & y_truth[:, None]
            if np.any(vm_surf):
                for k in res_map:
                    res_mu[k].append(res_map[k][vm_surf])
                ang_all_list.append(ang_mrad[vm_surf])
            reach_valid_mu.append(p_reach_np[valid_np & y_truth[:, None]])
            reach_invalid_mu.append(p_reach_np[(~valid_np) & y_truth[:, None]])

            valid_flat_idx = np.flatnonzero(valid_np.ravel())
            if len(valid_flat_idx) > 0:
                take = valid_flat_idx if len(valid_flat_idx) <= 40000 else rng.choice(valid_flat_idx, size=40000, replace=False)
                for k in res_map:
                    res_all[k].append(res_map[k].ravel()[take])
                reach_valid_all.append(p_reach_np.ravel()[take])
            inv_flat_idx = np.flatnonzero((~valid_np).ravel())
            if len(inv_flat_idx) > 0:
                take_i = inv_flat_idx if len(inv_flat_idx) <= 40000 else rng.choice(inv_flat_idx, size=40000, replace=False)
                reach_invalid_all.append(p_reach_np.ravel()[take_i])

            # Pred-vs-True 2D samples (first ~3 chunks, ~30k valid points/chunk)
            if ev0 < 1500 and len(valid_flat_idx) > 0:
                take_p = valid_flat_idx if len(valid_flat_idx) <= 30000 else rng.choice(valid_flat_idx, size=30000, replace=False)
                dphi_t = torch.atan2(tgt_g["sin_dphi"], tgt_g["cos_dphi"]).cpu().numpy().ravel()[take_p]
                dphi_p = torch.atan2(pred_g["sin_dphi"], pred_g["cos_dphi"]).cpu().numpy().ravel()[take_p]
                c2_scale = np.concatenate([np.full((1, N_BARREL), BARREL_Z_SCALE), np.full((1, N_SURFACES - N_BARREL), ENDCAP_R_SCALE)], axis=-1)
                c2_t = (tgt_g["coord2"].cpu().numpy() * c2_scale).ravel()[take_p]
                c2_p = (pred_g["coord2"].cpu().numpy() * c2_scale).ravel()[take_p]
                pvt_true["dphi"].append(dphi_t)
                pvt_pred["dphi"].append(dphi_p)
                pvt_true["coord2_cm"].append(c2_t)
                pvt_pred["coord2_cm"].append(c2_p)
                pvt_true["eloss"].append(tgt_g["log_p_ratio"].cpu().numpy().ravel()[take_p])
                pvt_pred["eloss"].append(pred_g["log_p_ratio"].cpu().numpy().ravel()[take_p])
                ln10 = math.log(10.0)
                pvt_true["log10_err1"].append((tgt_g["log_err1"].cpu().numpy() / ln10).ravel()[take_p])
                pvt_pred["log10_err1"].append((pred_g["log_err1"].cpu().numpy() / ln10).ravel()[take_p])
                pvt_true["log10_err2"].append((tgt_g["log_err2"].cpu().numpy() / ln10).ravel()[take_p])
                pvt_pred["log10_err2"].append((pred_g["log_err2"].cpu().numpy() / ln10).ravel()[take_p])
                pvt_true["corr12"].append(tgt_g["corr12"].cpu().numpy().ravel()[take_p])
                pvt_pred["corr12"].append(pred_g["corr12"].cpu().numpy().ravel()[take_p])

            # Per-station Truth mu breakdown
            for s in range(N_SURFACES):
                vm = valid_np[:, s] & y_truth
                if np.any(vm):
                    bend_st_mu[s].append(np.abs(res_map["pos_bend"][vm, s]))
                    nonb_st_mu[s].append(np.abs(res_map["pos_nonbend"][vm, s]))
                    dist_st_mu[s].append(dist_3d[vm, s])
                    ang_st_mu[s].append(ang_mrad[vm, s])

            gate_valid_mu += int(np.count_nonzero(vm_surf))
            gate_cut_mu += int(np.count_nonzero(vm_surf & (p_reach_np <= 0.005)))
            mono_viol_b += int(np.count_nonzero((np.diff(p_reach_np[:, :N_BARREL], axis=1) > 1e-4).any(axis=1)))
            mono_viol_e += int(np.count_nonzero((np.diff(p_reach_np[:, N_BARREL:], axis=1) > 1e-4).any(axis=1)))

            # Kinematics 2D & pT tails
            pt_np = np.hypot(trk7_np[:, 0], trk7_np[:, 1])
            abs_eta_np = np.abs(np.arcsinh(trk7_np[:, 2] / np.maximum(pt_np, 1e-6)))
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

            # Load segments for chunk (used for event display + TopK-2D proxy)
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

            # Pick 1 visually informative event (both Barrel & Endcap truth muons + DT/CSC segments)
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
                            "eta": np.arcsinh(trk7_np[ta:tb][mt, 2] / np.maximum(pt_np[ta:tb][mt], 1e-4)),
                            "valid": v_mt,
                            "true_xyz": np.stack([raw_np["prop_x"][ta:tb][mt], raw_np["prop_y"][ta:tb][mt], raw_np["prop_z"][ta:tb][mt]], axis=-1),
                            "pred_xyz": np.stack([pred_x_np[ta:tb][mt], pred_y_np[ta:tb][mt], pred_z_np[ta:tb][mt]], axis=-1),
                            "p_reach": p_reach_np[ta:tb][mt],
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
    ang_mu_all = _cat(ang_all_list)
    pt_err_c = [_cat(x) for x in pt_err_mu]

    err_2d = np.full((len(eta_edges_2d) - 1, len(pt_edges_2d) - 1), np.nan, dtype=np.float32)
    for ei in range(len(eta_edges_2d) - 1):
        for pi in range(len(pt_edges_2d) - 1):
            if len(err_2d_lists[ei][pi]) >= 10:
                err_2d[ei, pi] = float(np.median(err_2d_lists[ei][pi]))

    all_dist_mu = _cat([a for a in dist_st_c if len(a)])
    all_ov = _cat(overlap_errs)
    topk_stats = _fast_auroc_and_tnr(np.concatenate(topk_y), np.concatenate(topk_s)) if topk_y else {}

    # Compact residual histograms saved in prop_metrics.json for instant grid overlays
    def _hist_payload(a: np.ndarray, lo: float, hi: float, nbins: int = 80) -> dict:
        if len(a) == 0:
            return {"lo": lo, "hi": hi, "density": []}
        h, _ = np.histogram(np.clip(a, lo, hi), bins=nbins, range=(lo, hi), density=True)
        return {"lo": lo, "hi": hi, "density": [round(float(v), 6) for v in h]}

    residual_summary = {}
    for k, _, _, (lo, hi) in RES_SPECS:
        a = res_mu_c[k]
        residual_summary[k] = {
            "mean": round(float(np.mean(a)), 5) if len(a) else None,
            "sigma68": round(_iqr_sigma(a), 5) if len(a) else None,
            "abs_p95": round(float(np.quantile(np.abs(a), 0.95)), 5) if len(a) else None,
            "abs_p99": round(float(np.quantile(np.abs(a), 0.99)), 5) if len(a) else None,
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
            "pos_bend": _hist_payload(res_mu_c["pos_bend"], -10.0, 10.0, 80),
            "pos_nonbend": _hist_payload(res_mu_c["pos_nonbend"], -10.0, 10.0, 80),
            "ang_mrad": _hist_payload(ang_mu_all, 0.0, 40.0, 80),
        },
        "per_station": per_station,
    }

    arrays = {
        "res_mu": res_mu_c,
        "res_all": res_all_c,
        "reach_v_mu": _cat(reach_valid_mu),
        "reach_i_mu": _cat(reach_invalid_mu),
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


def _draw_residual_panel(ax, a_all: np.ndarray, a_mu: np.ndarray, xlabel: str, lo: float, hi: float, compact: bool = False) -> None:
    bins = np.linspace(lo, hi, 81)
    if len(a_all):
        ax.hist(np.clip(a_all, lo, hi), bins=bins, density=True, histtype="stepfilled",
                color="#cbd5e0", alpha=0.65, edgecolor="#718096", lw=1.0,
                label=rf"All ($\sigma_{{68}}={_iqr_sigma(a_all):.3g}$)")
    if len(a_mu):
        ax.hist(np.clip(a_mu, lo, hi), bins=bins, density=True, histtype="step",
                color="#2b6cb0", lw=2.0,
                label=(rf"Truth $\mu$ ($\mu={np.mean(a_mu):+.2g}$, $\sigma_{{68}}={_iqr_sigma(a_mu):.3g}$, "
                       rf"p95={np.quantile(np.abs(a_mu), 0.95):.3g})"))
    ax.axvline(0.0, color="k", ls="--", lw=1.0, alpha=0.7)
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xlabel(xlabel, fontsize=10 if compact else 13)
    ax.set_ylabel("Density", fontsize=10 if compact else 13)
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=7.5 if compact else 11, loc="upper right", frameon=True, framealpha=0.9)


def _draw_reach_panel(ax, v_all: np.ndarray, i_all: np.ndarray, gate_loss_pct: float, compact: bool = False) -> None:
    bins = np.linspace(0.0, 1.0, 51)
    if len(v_all):
        ax.hist(v_all, bins=bins, density=True, histtype="step", color="#2b6cb0", lw=2.0, label="CMSSW valid = 1")
    if len(i_all):
        ax.hist(i_all, bins=bins, density=True, histtype="step", color="#e53e3e", lw=2.0, label="CMSSW valid = 0")
    ax.axvline(0.005, color="k", ls=":", lw=1.4, label=rf"Gate 0.005 ($\mu$ loss={gate_loss_pct:.3f}%)")
    ax.set_yscale("log")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel(r"Predicted $p_{\mathrm{reach}}$", fontsize=10 if compact else 13)
    ax.set_ylabel("Density", fontsize=10 if compact else 13)
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=7.5 if compact else 11, loc="upper center", frameon=True, framealpha=0.9)


def plot_single_propagator(
    metrics: dict,
    arr: dict,
    out_dir: Path,
    run_label: str,
    com: float = 14.0,
    cms_label: str = "Private Work",
) -> None:
    res_dir = out_dir / "01_residuals"
    pvt_dir = out_dir / "02_pred_vs_true"
    det_dir = out_dir / "03_detector_view"
    for d in (res_dir, pvt_dir, det_dir):
        d.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 01_residuals: 10-variable overview grid (2x5) + 10 individual histograms
    # =========================================================================
    fig, axes = plt.subplots(2, 5, figsize=(23, 8.8))
    _draw_reach_panel(axes[0, 0], arr["reach_v_all"], arr["reach_i_all"], metrics["gate_p005_truth_mu_loss_pct"], compact=True)
    axes[0, 0].set_title(r"1. Reachability ($p_{\mathrm{reach}}$)", fontsize=11)
    for idx, (k, xlabel, _, (lo, hi)) in enumerate(RES_SPECS, start=1):
        ax = axes[idx // 5, idx % 5]
        _draw_residual_panel(ax, arr["res_all"][k], arr["res_mu"][k], xlabel, lo, hi, compact=True)
        ax.set_title(f"{idx + 1}. {k}", fontsize=11)
    fig.suptitle(f"10 Target Variable Residuals (Pred - CMSSW True) — {run_label}", fontsize=16, y=1.01)
    fig.tight_layout()
    fig.savefig(res_dir / "00_residuals_grid.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Individual reachability score plot
    fig, ax = plt.subplots(figsize=(9, 6.5))
    _draw_reach_panel(ax, arr["reach_v_all"], arr["reach_i_all"], metrics["gate_p005_truth_mu_loss_pct"], compact=False)
    hep.cms.label(cms_label, ax=ax, data=False, com=com, fontsize=14)
    fig.suptitle(f"Reachability Score Distribution — {run_label}", fontsize=14, y=1.03)
    fig.tight_layout()
    fig.savefig(res_dir / "res_reach.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 9 continuous variable residual histograms
    for k, xlabel, fname, (lo, hi) in RES_SPECS:
        fig, ax = plt.subplots(figsize=(9, 6.5))
        _draw_residual_panel(ax, arr["res_all"][k], arr["res_mu"][k], xlabel, lo, hi, compact=False)
        hep.cms.label(cms_label, ax=ax, data=False, com=com, fontsize=14)
        fig.suptitle(f"Residual (Pred - True): {k} — {run_label}", fontsize=14, y=1.03)
        fig.tight_layout()
        fig.savefig(res_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)

    # =========================================================================
    # 02_pred_vs_true: 2x3 Pred vs True 2D density heatmaps (with y=x diagonal)
    # =========================================================================
    pvt_panels = [
        ("dphi", r"Bending Angle $\Delta\phi$ [rad]", (-1.8, 1.8)),
        ("coord2_cm", r"Non-bend $z$ (B) / $r$ (E) [cm]", (-700.0, 700.0)),
        ("eloss", r"Energy Loss $\log(p_{\mathrm{surf}}/p_0)$", (-2.5, 0.2)),
        ("log10_err1", r"Bending $\log_{10}(\sigma_1\ [\mathrm{cm}])$", (-0.5, 2.0)),
        ("log10_err2", r"Non-bend $\log_{10}(\sigma_2\ [\mathrm{cm}])$", (-0.5, 2.0)),
        ("corr12", r"Covariance Correlation $\rho_{12}$", (-1.0, 1.0)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5))
    for ax, (k, label, (lo, hi)) in zip(axes.flat, pvt_panels):
        t_v, p_v = arr["pvt_true"][k], arr["pvt_pred"][k]
        if len(t_v):
            ax.hist2d(t_v, p_v, bins=80, range=[[lo, hi], [lo, hi]], norm=LogNorm(), cmap="viridis")
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.4, alpha=0.85, label="y = x")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"CMSSW True — {label}", fontsize=11)
        ax.set_ylabel("Neural Pred", fontsize=11)
        ax.set_title(label, fontsize=12)
        ax.grid(True, alpha=0.25)
    fig.suptitle(f"Pred vs CMSSW True Correlation — {run_label}", fontsize=15, y=1.01)
    fig.tight_layout()
    fig.savefig(pvt_dir / "pred_vs_true_grid.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # 03_detector_view: station summary + kinematics/tails + real event display
    # =========================================================================
    x = np.arange(N_SURFACES)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
    b_med = [float(np.median(a)) if len(a) else np.nan for a in arr["bend_st"]]
    b_p95 = [float(np.quantile(a, 0.95)) if len(a) else np.nan for a in arr["bend_st"]]
    n_med = [float(np.median(a)) if len(a) else np.nan for a in arr["nonb_st"]]
    ax1.bar(x - 0.18, b_med, width=0.35, color="#2b6cb0", label=r"Bending $|\Delta r\phi|$ (median)")
    ax1.bar(x + 0.18, n_med, width=0.35, color="#dd6b20", label=r"Non-bend $|\Delta z/\Delta r|$ (median)")
    ax1.scatter(x - 0.18, b_p95, color="#e53e3e", marker="D", s=42, zorder=5, label=r"Bending $|\Delta r\phi|$ (95%)")
    ax1.axvline(N_BARREL - 0.5, color="0.4", ls="--", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right", fontsize=11)
    ax1.set_yscale("log")
    ax1.set_ylabel(r"Truth $\mu$ Position Error [cm]", fontsize=12)
    ax1.set_title("Per-Station Position Accuracy (MB1–ME4)", fontsize=13, pad=26)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=10, loc="upper left")
    hep.cms.label(cms_label, ax=ax1, data=False, com=com, fontsize=13)

    a_med = [float(np.median(a)) if len(a) else np.nan for a in arr["ang_st"]]
    a_p90 = [float(np.quantile(a, 0.90)) if len(a) else np.nan for a in arr["ang_st"]]
    ax2.bar(x, a_med, width=0.55, color="#2f855a", alpha=0.85, label=r"Truth $\mu$ $\Delta\theta$ (median)")
    ax2.scatter(x, a_p90, color="#e53e3e", marker="D", s=45, zorder=5, label=r"Truth $\mu$ $\Delta\theta$ (90%)")
    ax2.axvline(N_BARREL - 0.5, color="0.4", ls="--", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right", fontsize=11)
    ax2.set_yscale("log")
    ax2.set_ylabel(r"Direction Error $\Delta\theta$ [mrad]", fontsize=12)
    ax2.set_title("Per-Station Direction Accuracy", fontsize=13, pad=26)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=10, loc="upper left")
    fig.suptitle(f"Detector Station Summary — {run_label}", fontsize=15, y=1.04)
    fig.tight_layout()
    fig.savefig(det_dir / "station_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # err_vs_pt_eta.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
    im = ax1.pcolormesh(
        arr["eta_edges_2d"], arr["pt_edges_2d"], arr["err_2d"].T,
        norm=LogNorm(vmin=0.1, vmax=15.0), cmap="viridis",
    )
    ax1.set_yscale("log")
    ax1.set_xlabel(r"$|\eta|$", fontsize=13)
    ax1.set_ylabel(r"Track $p_T$ [GeV]", fontsize=13)
    ax1.set_title("Tracker Muon Median 3D Error [cm]", fontsize=13, pad=26)
    fig.colorbar(im, ax=ax1, label="Median 3D error [cm]")
    hep.cms.label(cms_label, ax=ax1, data=False, com=com, fontsize=13)

    pe = arr["pt_edges_1d"]
    ctrs = np.sqrt(pe[:-1] * pe[1:])
    med_p = [float(np.median(a)) if len(a) >= 10 else np.nan for a in arr["pt_err_mu"]]
    p90_p = [float(np.quantile(a, 0.90)) if len(a) >= 10 else np.nan for a in arr["pt_err_mu"]]
    p99_p = [float(np.quantile(a, 0.99)) if len(a) >= 10 else np.nan for a in arr["pt_err_mu"]]
    fail_p = [100.0 * float(np.mean(a > 10.0)) if len(a) >= 10 else np.nan for a in arr["pt_err_mu"]]
    ax2.plot(ctrs, med_p, "o-", color="#2b6cb0", lw=2, label="Median [cm]")
    ax2.plot(ctrs, p90_p, "s--", color="#dd6b20", lw=2, label="90th pct [cm]")
    ax2.plot(ctrs, p99_p, "^:", color="#e53e3e", lw=2, label="99th pct [cm]")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Tracker Muon $p_T$ [GeV]", fontsize=13)
    ax2.set_ylabel("3D Propagation Error [cm]", fontsize=13)
    ax2.grid(True, which="both", alpha=0.25)
    ax2_r = ax2.twinx()
    ax2_r.plot(ctrs, fail_p, "D-", color="#805ad5", lw=1.8, alpha=0.85, label="Fail (>10 cm) [%]")
    ax2_r.set_ylabel("Failure Rate (err > 10 cm) [%]", color="#805ad5", fontsize=12)
    ax2_r.tick_params(axis="y", labelcolor="#805ad5")
    ax2_r.set_ylim(0, max(5.0, float(np.nanmax(fail_p)) * 1.3 if np.any(np.isfinite(fail_p)) else 5.0))
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, fontsize=10, loc="upper right")
    ax2.set_title(r"Tail Error & Failure Rate vs $p_T$", fontsize=13, pad=26)
    fig.suptitle(f"Kinematics & Tail Robustness — {run_label}", fontsize=15, y=1.04)
    fig.tight_layout()
    fig.savefig(det_dir / "err_vs_pt_eta.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # event_display.png: Real event x-y (transverse) and z-r (longitudinal) views
    ed = arr.get("event_display")
    if ed is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.2))
        theta = np.linspace(0, 2 * np.pi, 300)
        for rad in BARREL_RADII:
            ax1.plot(rad * np.cos(theta), rad * np.sin(theta), color="0.82", lw=1.0, ls="--", zorder=1)
        ax1.plot(120 * np.cos(theta), 120 * np.sin(theta), color="0.65", lw=1.0, ls=":", zorder=1)

        # Draw CMS reference cylinders & disks on z-r view
        for rad in BARREL_RADII:
            ax2.plot([-660, 660], [rad, rad], color="0.82", lw=1.0, ls="--", zorder=1)
        for z_abs in ENDCAP_ABS_Z:
            ax2.plot([z_abs, z_abs], [50, 720], color="0.82", lw=1.0, ls="--", zorder=1)
            ax2.plot([-z_abs, -z_abs], [50, 720], color="0.82", lw=1.0, ls="--", zorder=1)

        # Plot reconstructed segments
        all_segs = np.concatenate([ed["dt_pos"], ed["csc_pos"], ed["gem_pos"]], axis=0)
        if len(ed["dt_pos"]):
            ax1.scatter(ed["dt_pos"][:, 0], ed["dt_pos"][:, 1], c="#e53e3e", marker="*", s=65, alpha=0.75, zorder=3, label="DT segments")
        if len(all_segs):
            seg_r = np.hypot(all_segs[:, 0], all_segs[:, 1])
            ax2.scatter(all_segs[:, 2], seg_r, c="#e53e3e", marker="*", s=55, alpha=0.65, zorder=3, label="DT/CSC/GEM segments")

        # Plot Truth mu propagation trajectories (CMSSW True vs Neural Pred)
        colors = plt.get_cmap("tab10")
        for ti in range(len(ed["pt"])):
            v = ed["valid"][ti]
            tx, ty, tz = ed["true_xyz"][ti, v, 0], ed["true_xyz"][ti, v, 1], ed["true_xyz"][ti, v, 2]
            px, py, pz = ed["pred_xyz"][ti, v, 0], ed["pred_xyz"][ti, v, 1], ed["pred_xyz"][ti, v, 2]
            tr = np.hypot(tx, ty)
            pr = np.hypot(px, py)
            col = colors(ti % 10)
            vb = v[:N_BARREL]
            if np.any(vb):
                btx, bty = ed["true_xyz"][ti, :N_BARREL, 0][vb], ed["true_xyz"][ti, :N_BARREL, 1][vb]
                bpx, bpy = ed["pred_xyz"][ti, :N_BARREL, 0][vb], ed["pred_xyz"][ti, :N_BARREL, 1][vb]
                ax1.plot(np.r_[0.0, btx], np.r_[0.0, bty], color=col, lw=1.2, alpha=0.6, zorder=2)
                ax1.scatter(btx, bty, facecolors="none", edgecolors="#2f855a", s=95, lw=2.0, zorder=4,
                            label="CMSSW True prop" if ti == 0 else None)
                ax1.scatter(bpx, bpy, c="#2b6cb0", marker="x", s=70, lw=2.0, zorder=5,
                            label="Neural Pred prop" if ti == 0 else None)
            order = np.argsort(np.hypot(tz, tr))
            ax2.plot(np.r_[0.0, tz[order]], np.r_[0.0, tr[order]], color=col, lw=1.2, alpha=0.65, zorder=2,
                     label=rf"$\mu_{ti+1}$ ($p_T={ed['pt'][ti]:.1f}$, $\eta={ed['eta'][ti]:+.2f}$)")
            ax2.scatter(tz, tr, facecolors="none", edgecolors="#2f855a", s=95, lw=2.0, zorder=4,
                        label="CMSSW True prop" if ti == 0 else None)
            ax2.scatter(pz, pr, c="#2b6cb0", marker="x", s=70, lw=2.0, zorder=5,
                        label="Neural Pred prop" if ti == 0 else None)

        ax1.set_aspect("equal")
        ax1.set_xlim(-780, 780)
        ax1.set_ylim(-780, 780)
        ax1.set_xlabel("x [cm]", fontsize=12)
        ax1.set_ylabel("y [cm]", fontsize=12)
        ax1.set_title(f"Transverse (x–y) View — Event #{ed['event_idx']}", fontsize=13, pad=26)
        ax1.legend(fontsize=9, loc="upper right")
        hep.cms.label(cms_label, ax=ax1, data=False, com=com, fontsize=13)

        ax2.set_xlim(-1100, 1100)
        ax2.set_ylim(0, 780)
        ax2.set_xlabel("z [cm]", fontsize=12)
        ax2.set_ylabel("r [cm]", fontsize=12)
        ax2.set_title(f"Longitudinal (z–r) View — Event #{ed['event_idx']}", fontsize=13, pad=26)
        ax2.legend(fontsize=8.5, loc="upper center", ncol=1, frameon=True, framealpha=0.92)

        fig.suptitle(f"Real Event Display (True vs Neural Propagator vs Segments) — {run_label}", fontsize=15, y=1.04)
        fig.tight_layout()
        fig.savefig(det_dir / "event_display.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    (out_dir / "prop_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved intuitive propagator plots (01_residuals / 02_pred_vs_true / 03_detector_view) + prop_metrics.json -> {out_dir}")


def plot_grid_summary(
    records: dict[str, dict],
    out_dir: Path,
    com: float = 14.0,
    cms_label: str = "Private Work",
) -> None:
    """Generate 4 decision plots comparing all Propagator architectures in a grid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not records:
        raise SystemExit("No propagator metrics found for grid summary.")

    names = sorted(records.keys(), key=lambda n: (records[n]["params"], n))
    cpus = [records[n]["prop_cpu_ms_1thread_1350trk"] for n in names]
    meds = [records[n]["truth_muon_med_cm"] for n in names]
    p95s = [records[n]["truth_muon_p95_cm"] for n in names]
    tk_tnr = [records[n].get("topk_2d", {}).get("tnr999_pct", np.nan) for n in names]

    # 1. Pareto frontier
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2))
    ax1.scatter(cpus, meds, s=90, color="#2b6cb0", zorder=4, label=r"Truth $\mu$ median [cm]")
    ax1.scatter(cpus, p95s, s=75, color="#e53e3e", marker="D", zorder=4, label=r"Truth $\mu$ 95% [cm]")
    for n, cx, my in zip(names, cpus, meds):
        ax1.annotate(n.replace("prop-resmlp-", ""), (cx, my), textcoords="offset points", xytext=(5, 4), fontsize=9)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Propagator 1-Thread CPU Latency [ms / 1350 tracks]", fontsize=12)
    ax1.set_ylabel(r"Truth $\mu$ 3D Error [cm] (lower is better)", fontsize=12)
    ax1.set_title("Propagator Accuracy vs CPU Latency", fontsize=13, pad=26)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=10)
    hep.cms.label(cms_label, ax=ax1, data=False, com=com, fontsize=13)

    valid_tk = [(n, cx, ty) for n, cx, ty in zip(names, cpus, tk_tnr) if np.isfinite(ty)]
    if valid_tk:
        ax2.scatter([v[1] for v in valid_tk], [v[2] for v in valid_tk], s=100, color="#2f855a", zorder=4)
        for n, cx, ty in valid_tk:
            ax2.annotate(n.replace("prop-resmlp-", ""), (cx, ty), textcoords="offset points", xytext=(5, 4), fontsize=9)
    ax2.set_xscale("log")
    ax2.set_xlabel("Propagator 1-Thread CPU Latency [ms / 1350 tracks]", fontsize=12)
    ax2.set_ylabel("Zero-Param TopK-2D TNR @ WP 99.9% [%]", fontsize=12)
    ax2.set_title("Downstream Matching Proxy (No Learned Matcher)", fontsize=13, pad=26)
    ax2.grid(True, which="both", alpha=0.25)
    fig.suptitle("Propagator Architecture Scaling — Pareto Frontier", fontsize=15, y=1.04)
    fig.tight_layout()
    fig.savefig(out_dir / "prop_grid_pareto.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Width x Depth heatmaps
    parsed = [(int(m.group(1)), int(m.group(2)), n) for n in names if (m := re.search(r"(\d+)x(\d+)$", n))]
    widths = sorted({w for w, _, _ in parsed})
    depths = sorted({d for _, d, _ in parsed})
    if widths and depths:
        fig, axes = plt.subplots(2, 2, figsize=(13, 10))
        panels = [
            ("truth_muon_med_cm", r"Truth $\mu$ Median Error [cm]", "viridis_r", "{:.3f}"),
            ("truth_muon_p95_cm", r"Truth $\mu$ 95% Error [cm]", "viridis_r", "{:.2f}"),
            ("overlap_med_cm", r"Overlap ($0.8<|\eta|<1.6$) Median [cm]", "viridis_r", "{:.3f}"),
            ("prop_cpu_ms_1thread_1350trk", "1-Thread CPU Latency [ms/evt]", "magma_r", "{:.1f}"),
        ]
        for ax, (key, title, cmap, fmt) in zip(axes.flat, panels):
            grid = np.full((len(widths), len(depths)), np.nan)
            for w, d, n in parsed:
                val = records[n].get(key)
                if val is not None:
                    grid[widths.index(w), depths.index(d)] = float(val)
            im = ax.imshow(grid, cmap=cmap, aspect="auto")
            ax.set_xticks(range(len(depths)))
            ax.set_xticklabels([str(d) for d in depths], fontsize=11)
            ax.set_yticks(range(len(widths)))
            ax.set_yticklabels([str(w) for w in widths], fontsize=11)
            ax.set_xlabel("Depth (ResMLP Blocks)", fontsize=11)
            ax.set_ylabel("Width (Hidden Dim)", fontsize=11)
            ax.set_title(title, fontsize=13)
            for wi in range(len(widths)):
                for di in range(len(depths)):
                    v = grid[wi, di]
                    if np.isfinite(v):
                        ax.text(di, wi, fmt.format(v), ha="center", va="center", color="white",
                                fontsize=11, fontweight="bold",
                                bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.35, lw=0))
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle("Propagator Width x Depth Scaling Heatmaps", fontsize=15, y=1.01)
        fig.tight_layout()
        fig.savefig(out_dir / "prop_grid_heatmap.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 3. Residual overlay across models (from cached overlay_hists)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    cmap_l = plt.get_cmap("tab10")
    ov_specs = [
        ("pos_bend", r"Bending $\Delta(r\phi)$ [cm]"),
        ("pos_nonbend", r"Non-bend $\Delta z/\Delta r$ [cm]"),
        ("ang_mrad", r"Direction Error $\Delta\theta$ [mrad]"),
    ]
    for ax, (okey, xlabel) in zip(axes, ov_specs):
        for idx, n in enumerate(names):
            hp = records[n].get("overlay_hists", {}).get(okey)
            if not hp or not hp.get("density"):
                continue
            dens = np.asarray(hp["density"])
            edges = np.linspace(hp["lo"], hp["hi"], len(dens) + 1)
            ctrs = 0.5 * (edges[:-1] + edges[1:])
            ax.plot(ctrs, dens, lw=1.8, color=cmap_l(idx % 10), label=n.replace("prop-resmlp-", ""))
        ax.set_yscale("log")
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8.5, ncol=2)
    hep.cms.label(cms_label, ax=axes[0], data=False, com=com, fontsize=14)
    fig.suptitle(r"Truth $\mu$ Residual Distribution Overlay Across Grid Models", fontsize=15, y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "prop_grid_residuals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Station overlay
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
    x = np.arange(N_SURFACES)
    for idx, n in enumerate(names):
        st = records[n].get("per_station", {})
        med_s = [st.get(s, {}).get("dist3d_med_cm", np.nan) for s in SURFACE_NAMES]
        fail_s = [st.get(s, {}).get("fail_gt10cm_pct", np.nan) for s in SURFACE_NAMES]
        col = cmap_l(idx % 10)
        short = n.replace("prop-resmlp-", "")
        ax1.plot(x, med_s, "o-", color=col, lw=1.8, ms=5, label=short)
        ax2.plot(x, fail_s, "s-", color=col, lw=1.8, ms=5, label=short)
    for ax in (ax1, ax2):
        ax.axvline(N_BARREL - 0.5, color="0.4", ls="--", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, ncol=2)
    ax1.set_yscale("log")
    ax1.set_ylabel(r"Truth $\mu$ Median 3D Error [cm]", fontsize=12)
    ax1.set_title("Per-Station Accuracy Comparison", fontsize=13, pad=26)
    ax2.set_ylabel(r"Truth $\mu$ Failure Rate (>10 cm) [%]", fontsize=12)
    ax2.set_title("Per-Station Outlier Failure Rate (>10 cm)", fontsize=13, pad=26)
    hep.cms.label(cms_label, ax=ax1, data=False, com=com, fontsize=13)
    fig.suptitle("Propagator Station-by-Station Breakdown Across Grid", fontsize=15, y=1.04)
    fig.tight_layout()
    fig.savefig(out_dir / "prop_grid_station_overlay.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    (out_dir / "prop_grid_summary.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Saved 4 grid summary plots + prop_grid_summary.json -> {out_dir}")


def main() -> int:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="phase2-mc", help="Dataset tag under output/{02_dataset,04_model,06_eval_model}/")
    ap.add_argument("--prop-ckpt", type=Path, default=None, help="Single propagator.pt to evaluate")
    ap.add_argument("--run-name", default=None, help="Run name (default: parent dir of --prop-ckpt)")
    ap.add_argument("--grid", action="store_true", help="Evaluate all prop-resmlp-* models under 04_model/<dataset>/ and draw grid summary")
    ap.add_argument("--force", action="store_true", help="Re-evaluate even if prop_metrics.json exists (in --grid mode)")
    ap.add_argument("--h5", type=Path, default=None, help="Explicit test.h5 path")
    ap.add_argument("--local-cache", type=Path, default=None, help="Optional local NVMe cache dir for staging EOS HDF5")
    ap.add_argument("--max-events", type=int, default=5000, help="Events to evaluate (0 = full test.h5)")
    ap.add_argument("--output", type=Path, default=None, help="Override output directory")
    ap.add_argument("--cms-label", default="Private Work")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(dataset=args.dataset)
    com = float(cfg.get("DMR_COM_ENERGY", "14.0"))
    h5_src = (args.h5 or (STAGE_DIRS["02_dataset"] / args.dataset / "test.h5")).resolve()
    device = torch.device(args.device)

    if args.prop_ckpt is not None:
        h5_local = stage_h5_to_local(h5_src, args.local_cache)
        rname = args.run_name or args.prop_ckpt.parent.name
        out_dir = args.output or (STAGE_DIRS["06_eval_model"] / args.dataset / rname)
        metrics, arr = evaluate_single_propagator(args.prop_ckpt, h5_local, max_events=args.max_events, device=device)
        plot_single_propagator(metrics, arr, out_dir, rname, com=com, cms_label=args.cms_label)
        return 0

    if args.grid:
        model_root = STAGE_DIRS["04_model"] / args.dataset
        eval_root = STAGE_DIRS["06_eval_model"] / args.dataset
        ckpts = sorted(model_root.glob("prop-resmlp-*/propagator.pt"))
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
                plot_single_propagator(metrics, arr, m_out, rname, com=com, cms_label=args.cms_label)
                records[rname] = metrics
        grid_out = args.output or (eval_root / "prop_grid_summary")
        plot_grid_summary(records, grid_out, com=com, cms_label=args.cms_label)
        return 0

    ap.error("Specify either --prop-ckpt PATH or --grid.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
