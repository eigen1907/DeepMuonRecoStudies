#!/usr/bin/env python3
"""Physics-first evaluation plots for standalone Neural Propagator models and 3x3 architecture grids.

Single-model mode (5 plots + prop_metrics.json under 06_eval_model/<dataset>/<model>/):
  1. 01_position_resolution.png      : Per-station Bending |r*dphi| vs Non-bending |dz/dr| error
  2. 02_kinematics_and_tails.png     : 2D (|eta|, pT) median error map + pT tail (p90/p99, >10cm fail rate)
  3. 03_direction_and_eloss.png      : Per-station angular error [mrad] + energy loss log(p_surf/p0) check
  4. 04_uncertainty_pulls.png        : Covariance Pull distributions vs N(0,1) + predicted vs true/empirical sigma
  5. 05_reachability_and_boundary.png: p_reach calibration, gate loss, monotonicity & boundary extrapolation

Grid summary mode (--grid, 3 plots + prop_grid_summary.json under 06_eval_model/<dataset>/prop_grid_summary/):
  1. prop_grid_pareto.png            : 1-thread CPU ms/evt vs Truth mu error [cm] & zero-param TopK-2D TNR@99.9%
  2. prop_grid_heatmap.png           : 3x3 Width x Depth heatmaps (median, p95, overlap, CPU ms)
  3. prop_grid_station_overlay.png   : Per-station Truth mu median error & >10cm fail rate overlay across models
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
    N_BARREL,
    N_SURFACES,
    SURFACE_NAMES,
    encode_prop_targets,
    prop_h5_prefix,
)

plt.style.use(hep.style.CMS)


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
    """Collect detailed per-station, kinematic, angular, eloss, covariance, reachability & TopK metrics."""
    ckpt = torch.load(prop_ckpt, map_location="cpu", weights_only=True)
    arch = ckpt.get("arch", "resmlp")
    model_kwargs = ckpt["model_kwargs"]
    model = build_propagator(arch, **model_kwargs).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    n_params = int(sum(p.numel() for p in model.parameters()))
    cpu_ms = _benchmark_cpu_1thread(model)

    # Accumulators (subsampled for all-tracks to stay compact in RAM, full for truth muons)
    rng = np.random.default_rng(42)
    bend_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    nonb_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    dist_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    bend_all: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    nonb_all: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    ang_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    ang_all: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    eloss_res_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    pred_sig1_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    true_sig1_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    signed_bend_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]

    pull1_list: list[np.ndarray] = []
    pull2_list: list[np.ndarray] = []

    reach_edges = np.linspace(0.0, 1.0, 21)
    reach_tot = np.zeros(20, dtype=np.int64)
    reach_hit = np.zeros(20, dtype=np.int64)
    gate_valid_mu = 0
    gate_cut_mu = 0
    inv_total = np.zeros(N_SURFACES, dtype=np.int64)
    inv_extrap = np.zeros(N_SURFACES, dtype=np.int64)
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

            # Batched forward on device
            trk7_g = torch.from_numpy(trk7_np).to(device)
            p_keys = ("p_reach", "x", "y", "z", "dir_x", "dir_y", "dir_z", "err1", "err2", "log_p_ratio")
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

            # Signed residuals: bending r*dphi, non-bending dz (barrel) / dr (endcap)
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
            dphi = torch.remainder(
                torch.atan2(pred_g["y"], pred_g["x"]) - torch.atan2(py_t, px_t) + math.pi, 2.0 * math.pi
            ) - math.pi
            res_bend = (r_t * dphi).cpu().numpy()
            res_nonb = torch.cat(
                [pred_g["z"][:, :N_BARREL] - pz_t[:, :N_BARREL], r_p[:, N_BARREL:] - r_t[:, N_BARREL:]], dim=-1
            ).cpu().numpy()

            p_norm = torch.sqrt(ppx_t * ppx_t + ppy_t * ppy_t + ppz_t * ppz_t + 1e-8)
            cos_ang = (
                pred_g["dir_x"] * (ppx_t / p_norm)
                + pred_g["dir_y"] * (ppy_t / p_norm)
                + pred_g["dir_z"] * (ppz_t / p_norm)
            ).clamp(-1.0, 1.0)
            ang_mrad = (torch.acos(cos_ang) * 1000.0).cpu().numpy()

            eloss_res = (pred_g["log_p_ratio"] - tgt_g["log_p_ratio"]).cpu().numpy()
            pred_e1 = pred_g["err1"].clamp(min=0.1).cpu().numpy()
            pred_e2 = pred_g["err2"].clamp(min=0.1).cpu().numpy()
            true_e1 = torch.exp(tgt_g["log_err1"]).cpu().numpy()
            p_reach_np = pred_g["p_reach"].cpu().numpy()
            valid_np = raw_np["prop_valid"]

            # Per-station accumulators
            for s in range(N_SURFACES):
                vm = valid_np[:, s] & y_truth
                if np.any(vm):
                    bend_mu[s].append(np.abs(res_bend[vm, s]))
                    nonb_mu[s].append(np.abs(res_nonb[vm, s]))
                    dist_mu[s].append(dist_3d[vm, s])
                    ang_mu[s].append(ang_mrad[vm, s])
                    eloss_res_mu[s].append(eloss_res[vm, s])
                    pred_sig1_mu[s].append(pred_e1[vm, s])
                    true_sig1_mu[s].append(true_e1[vm, s])
                    signed_bend_mu[s].append(res_bend[vm, s])
                va = valid_np[:, s]
                if np.any(va):
                    idx_a = np.flatnonzero(va)
                    if len(idx_a) > 8000:
                        idx_a = rng.choice(idx_a, size=8000, replace=False)
                    bend_all[s].append(np.abs(res_bend[idx_a, s]))
                    nonb_all[s].append(np.abs(res_nonb[idx_a, s]))
                    ang_all[s].append(ang_mrad[idx_a, s])

                inv_mask = ~valid_np[:, s]
                inv_total[s] += int(np.count_nonzero(inv_mask))
                inv_extrap[s] += int(np.count_nonzero(inv_mask & (p_reach_np[:, s] > 0.005)))

            # Pulls on valid Tracker Muon surfaces
            vm_all = valid_np & y_mu[:, None]
            if np.any(vm_all):
                p1 = res_bend[vm_all] / pred_e1[vm_all]
                p2 = res_nonb[vm_all] / pred_e2[vm_all]
                pull1_list.append(p1[np.isfinite(p1)])
                pull2_list.append(p2[np.isfinite(p2)])

            # Reachability calibration & monotonicity
            bins = np.clip(np.digitize(p_reach_np.ravel(), reach_edges) - 1, 0, 19)
            reach_tot += np.bincount(bins, minlength=20)
            reach_hit += np.bincount(bins, weights=valid_np.ravel().astype(np.int64), minlength=20).astype(np.int64)
            gate_valid_mu += int(np.count_nonzero(valid_np & y_truth[:, None]))
            gate_cut_mu += int(np.count_nonzero(valid_np & y_truth[:, None] & (p_reach_np <= 0.005)))
            mono_viol_b += int(np.count_nonzero((np.diff(p_reach_np[:, :N_BARREL], axis=1) > 1e-4).any(axis=1)))
            mono_viol_e += int(np.count_nonzero((np.diff(p_reach_np[:, N_BARREL:], axis=1) > 1e-4).any(axis=1)))

            # Kinematics 2D map & 1D pT tail error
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

            mu_ok = y_truth & np.isfinite(trk_med)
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

            # Zero-parameter TopK-2D downstream geometry quality proxy
            if eval_topk:
                def _seg_gpu(pref: str, offs: np.ndarray):
                    a, b = int(offs[ev0]), int(offs[ev1])
                    if b <= a:
                        e = torch.empty((0, 3), device=device, dtype=torch.float32)
                        return e, e
                    pos = np.stack([f[f"{pref}_pos_x"][a:b], f[f"{pref}_pos_y"][a:b], f[f"{pref}_pos_z"][a:b]], -1).astype(np.float32)
                    dr = np.stack([f[f"{pref}_dir_x"][a:b], f[f"{pref}_dir_y"][a:b], f[f"{pref}_dir_z"][a:b]], -1).astype(np.float32)
                    return torch.from_numpy(pos).to(device), torch.from_numpy(dr).to(device)

                dt_p, dt_d = _seg_gpu("dt_seg", do)
                csc_p, csc_d = _seg_gpu("csc_seg", co)
                gem_p, gem_d = _seg_gpu("gem_seg", go)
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

    bend_mu_c = [_cat(x) for x in bend_mu]
    nonb_mu_c = [_cat(x) for x in nonb_mu]
    dist_mu_c = [_cat(x) for x in dist_mu]
    bend_all_c = [_cat(x) for x in bend_all]
    nonb_all_c = [_cat(x) for x in nonb_all]
    ang_mu_c = [_cat(x) for x in ang_mu]
    ang_all_c = [_cat(x) for x in ang_all]
    eloss_mu_c = [_cat(x) for x in eloss_res_mu]
    pred_sig1_c = [_cat(x) for x in pred_sig1_mu]
    true_sig1_c = [_cat(x) for x in true_sig1_mu]
    signed_bend_c = [_cat(x) for x in signed_bend_mu]
    pt_err_c = [_cat(x) for x in pt_err_mu]
    pull1 = _cat(pull1_list)
    pull2 = _cat(pull2_list)

    err_2d = np.full((len(eta_edges_2d) - 1, len(pt_edges_2d) - 1), np.nan, dtype=np.float32)
    for ei in range(len(eta_edges_2d) - 1):
        for pi in range(len(pt_edges_2d) - 1):
            if len(err_2d_lists[ei][pi]) >= 10:
                err_2d[ei, pi] = float(np.median(err_2d_lists[ei][pi]))

    all_dist_mu = _cat([a for a in dist_mu_c if len(a)])
    all_ov = _cat(overlap_errs)
    topk_stats = _fast_auroc_and_tnr(np.concatenate(topk_y), np.concatenate(topk_s)) if topk_y else {}

    per_station = {}
    for s, name in enumerate(SURFACE_NAMES):
        dm = dist_mu_c[s]
        bm = bend_mu_c[s]
        nm = nonb_mu_c[s]
        am = ang_mu_c[s]
        per_station[name] = {
            "n_truth_mu": int(len(dm)),
            "dist3d_med_cm": round(float(np.median(dm)), 4) if len(dm) else None,
            "dist3d_p95_cm": round(float(np.quantile(dm, 0.95)), 4) if len(dm) else None,
            "bend_med_cm": round(float(np.median(bm)), 4) if len(bm) else None,
            "nonb_med_cm": round(float(np.median(nm)), 4) if len(nm) else None,
            "fail_gt10cm_pct": round(100.0 * float(np.mean(dm > 10.0)), 3) if len(dm) else None,
            "ang_med_mrad": round(float(np.median(am)), 3) if len(am) else None,
            "extrap_invalid_pct": round(100.0 * float(inv_extrap[s]) / max(int(inv_total[s]), 1), 3),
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
        "pull1_sigma68": round(_iqr_sigma(pull1), 3),
        "pull2_sigma68": round(_iqr_sigma(pull2), 3),
        "gate_p005_truth_mu_loss_pct": round(100.0 * gate_cut_mu / max(gate_valid_mu, 1), 5),
        "mono_violation_barrel_pct": round(100.0 * mono_viol_b / max(total_tracks, 1), 3),
        "mono_violation_endcap_pct": round(100.0 * mono_viol_e / max(total_tracks, 1), 3),
        "topk_2d": topk_stats,
        "per_station": per_station,
    }

    arrays = {
        "bend_mu": bend_mu_c,
        "nonb_mu": nonb_mu_c,
        "dist_mu": dist_mu_c,
        "bend_all": bend_all_c,
        "nonb_all": nonb_all_c,
        "ang_mu": ang_mu_c,
        "ang_all": ang_all_c,
        "eloss_mu": eloss_mu_c,
        "pred_sig1": pred_sig1_c,
        "true_sig1": true_sig1_c,
        "signed_bend": signed_bend_c,
        "pull1": pull1,
        "pull2": pull2,
        "reach_edges": reach_edges,
        "reach_tot": reach_tot,
        "reach_hit": reach_hit,
        "inv_total": inv_total,
        "inv_extrap": inv_extrap,
        "eta_edges_2d": eta_edges_2d,
        "pt_edges_2d": pt_edges_2d,
        "err_2d": err_2d,
        "pt_edges_1d": pt_edges_1d,
        "pt_err_mu": pt_err_c,
    }
    return metrics, arrays


def plot_single_propagator(
    metrics: dict,
    arr: dict,
    out_dir: Path,
    run_label: str,
    com: float = 14.0,
    cms_label: str = "Private Work",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(N_SURFACES)

    # --- 1. 01_position_resolution.png ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
    for ax, mu_list, all_list, title, ylabel in (
        (ax1, arr["bend_mu"], arr["bend_all"], r"Bending Coordinate $|\Delta(r\phi)|$", r"$|\Delta(r\phi)|$ [cm]"),
        (ax2, arr["nonb_mu"], arr["nonb_all"], r"Non-bending Coordinate $|\Delta z|$ (B) / $|\Delta r|$ (E)", r"$|\Delta z|$ or $|\Delta r|$ [cm]"),
    ):
        med_m = [float(np.median(a)) if len(a) else np.nan for a in mu_list]
        p95_m = [float(np.quantile(a, 0.95)) if len(a) else np.nan for a in mu_list]
        med_a = [float(np.median(a)) if len(a) else np.nan for a in all_list]
        ax.bar(x - 0.18, med_m, width=0.35, color="#2b6cb0", label=r"Truth $\mu$ (median)")
        ax.bar(x + 0.18, med_a, width=0.35, color="#a0aec0", label="All tracks (median)")
        ax.scatter(x - 0.18, p95_m, color="#e53e3e", marker="D", s=45, zorder=5, label=r"Truth $\mu$ (95%)")
        ax.axvline(N_BARREL - 0.5, color="0.4", ls="--", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right", fontsize=11)
        ax.set_yscale("log")
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_title(title, fontsize=14)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=10, loc="upper left")
    hep.cms.label(cms_label, ax=ax1, data=False, com=com, fontsize=14)
    fig.suptitle(f"Propagator Position Resolution — {run_label}", fontsize=15, y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "01_position_resolution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- 2. 02_kinematics_and_tails.png ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
    im = ax1.pcolormesh(
        arr["eta_edges_2d"], arr["pt_edges_2d"], arr["err_2d"].T,
        norm=LogNorm(vmin=0.1, vmax=15.0), cmap="viridis",
    )
    ax1.set_yscale("log")
    ax1.set_xlabel(r"$|\eta|$", fontsize=13)
    ax1.set_ylabel(r"Track $p_T$ [GeV]", fontsize=13)
    ax1.set_title(r"Truth $\mu$ Median 3D Error [cm]", fontsize=14)
    fig.colorbar(im, ax=ax1, label="Median 3D error [cm]")
    hep.cms.label(cms_label, ax=ax1, data=False, com=com, fontsize=14)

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
    ax2.set_xlabel(r"Truth $\mu$ $p_T$ [GeV]", fontsize=13)
    ax2.set_ylabel("3D Propagation Error [cm]", fontsize=13)
    ax2.grid(True, which="both", alpha=0.25)
    ax2_r = ax2.twinx()
    ax2_r.plot(ctrs, fail_p, "D-", color="#805ad5", lw=1.8, alpha=0.85, label="Fail (>10 cm) [%]")
    ax2_r.set_ylabel("Failure Rate (err > 10 cm) [%]", color="#805ad5", fontsize=12)
    ax2_r.tick_params(axis="y", labelcolor="#805ad5")
    ax2_r.set_ylim(0, max(5.0, float(np.nanmax(fail_p)) * 1.3 if np.any(np.isfinite(fail_p)) else 5.0))
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc="upper right")
    ax2.set_title(r"Tail Error & Failure Rate vs $p_T$", fontsize=14)
    fig.suptitle(f"Kinematics Map & Tail Robustness — {run_label}", fontsize=15, y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "02_kinematics_and_tails.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- 3. 03_direction_and_eloss.png ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
    ang_med_m = [float(np.median(a)) if len(a) else np.nan for a in arr["ang_mu"]]
    ang_p90_m = [float(np.quantile(a, 0.90)) if len(a) else np.nan for a in arr["ang_mu"]]
    ang_med_a = [float(np.median(a)) if len(a) else np.nan for a in arr["ang_all"]]
    ax1.bar(x - 0.18, ang_med_m, width=0.35, color="#2b6cb0", label=r"Truth $\mu$ (median)")
    ax1.bar(x + 0.18, ang_med_a, width=0.35, color="#a0aec0", label="All tracks (median)")
    ax1.scatter(x - 0.18, ang_p90_m, color="#e53e3e", marker="D", s=45, zorder=5, label=r"Truth $\mu$ (90%)")
    ax1.axvline(N_BARREL - 0.5, color="0.4", ls="--", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right", fontsize=11)
    ax1.set_yscale("log")
    ax1.set_ylabel(r"Direction Error $\Delta\theta$ [mrad]", fontsize=13)
    ax1.set_title("Per-Station Momentum Direction Accuracy", fontsize=14)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=10, loc="upper left")
    hep.cms.label(cms_label, ax=ax1, data=False, com=com, fontsize=14)

    el_med = [float(np.median(a)) if len(a) else np.nan for a in arr["eloss_mu"]]
    el_iqr = [_iqr_sigma(a) if len(a) else np.nan for a in arr["eloss_mu"]]
    ax2.errorbar(x, el_med, yerr=el_iqr, fmt="o-", color="#2b6cb0", lw=2, capsize=4, label=r"Median $\pm\ \sigma_{68}$")
    ax2.axhline(0.0, color="k", ls="--", lw=1.2)
    ax2.axvline(N_BARREL - 0.5, color="0.4", ls="--", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right", fontsize=11)
    ax2.set_ylabel(r"$\Delta \log(p_{\mathrm{surf}} / p_0)$ (Pred - True)", fontsize=13)
    ax2.set_title("Energy Loss Residual Across Muon Yoke", fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=11)
    fig.suptitle(f"Direction & Energy Loss Physics Check — {run_label}", fontsize=15, y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "03_direction_and_eloss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- 4. 04_uncertainty_pulls.png ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
    bins = np.linspace(-2.0, 2.0, 81)
    p1 = arr["pull1"][np.abs(arr["pull1"]) < 2.0]
    p2 = arr["pull2"][np.abs(arr["pull2"]) < 2.0]
    ax1.hist(p1, bins=bins, density=True, histtype="step", lw=2.0, color="#2b6cb0",
             label=rf"Bend $\Delta(r\phi)/\sigma_1$ ($\sigma_{{68}}={metrics['pull1_sigma68']:.3f}$)")
    ax1.hist(p2, bins=bins, density=True, histtype="step", lw=2.0, color="#dd6b20",
             label=rf"Non-bend $\Delta(z,r)/\sigma_2$ ($\sigma_{{68}}={metrics['pull2_sigma68']:.3f}$)")
    ax1.axvline(-1.0, color="k", ls="--", lw=1.2, label=r"CMS MCS $\pm 1\sigma$ (target: $\ll 1$)")
    ax1.axvline(1.0, color="k", ls="--", lw=1.2)
    ax1.set_xlabel(r"Surrogate Residual / CMS Uncertainty ($\Delta / \sigma_{\mathrm{CMS}}$)", fontsize=12)
    ax1.set_ylabel("Density", fontsize=13)
    ax1.set_title("Surrogate Error Relative to CMS MCS Uncertainty", fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    hep.cms.label(cms_label, ax=ax1, data=False, com=com, fontsize=14)

    pred_s1 = [float(np.median(a)) if len(a) else np.nan for a in arr["pred_sig1"]]
    true_s1 = [float(np.median(a)) if len(a) else np.nan for a in arr["true_sig1"]]
    emp_nn = [_iqr_sigma(a) if len(a) else np.nan for a in arr["signed_bend"]]
    ax2.plot(x, true_s1, "s--", color="#2f855a", lw=2, label=r"CMS True $\sigma_1$ (MCS)")
    ax2.plot(x, pred_s1, "o-", color="#2b6cb0", lw=2, label=r"Predicted $\sigma_1$")
    ax2.plot(x, emp_nn, "^:", color="#e53e3e", lw=2, label=r"Empirical NN $\sigma_{68}(\Delta r\phi)$")
    ax2.axvline(N_BARREL - 0.5, color="0.4", ls="--", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right", fontsize=11)
    ax2.set_yscale("log")
    ax2.set_ylabel("Bending Uncertainty [cm]", fontsize=13)
    ax2.set_title(r"Predicted $\sigma_1$ vs CMSSW True & NN Error", fontsize=14)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=10, loc="upper left")
    fig.suptitle(f"Uncertainty Calibration & Pulls — {run_label}", fontsize=15, y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "04_uncertainty_pulls.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- 5. 05_reachability_and_boundary.png ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
    centers = 0.5 * (arr["reach_edges"][:-1] + arr["reach_edges"][1:])
    mask = arr["reach_tot"] > 50
    obs = np.divide(arr["reach_hit"], np.maximum(arr["reach_tot"], 1))
    ax1.plot([0, 1], [0, 1], "k--", lw=1.2, label="Ideal calibration")
    ax1.plot(centers[mask], obs[mask], "o-", color="#2b6cb0", lw=2, label="Neural propagator")
    ax1.axvline(
        0.005, color="#e53e3e", ls=":", lw=1.6,
        label=rf"Gate $p>0.005$ (Truth $\mu$ loss={metrics['gate_p005_truth_mu_loss_pct']:.3f}%)",
    )
    ax1.set_xlabel(r"Predicted Reach Probability ($p_{\mathrm{reach}}$)", fontsize=13)
    ax1.set_ylabel("Observed CMSSW Reach Fraction", fontsize=13)
    ax1.set_title("Reachability Reliability Curve", fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10, loc="upper left")
    hep.cms.label(cms_label, ax=ax1, data=False, com=com, fontsize=14)

    extrap_pct = 100.0 * arr["inv_extrap"] / np.maximum(arr["inv_total"], 1)
    ax2.bar(x, extrap_pct, width=0.6, color="#dd6b20", alpha=0.85, label=r"Invalid CMSSW ($v=0$) with $p_{\mathrm{reach}}>0.005$")
    ax2.axvline(N_BARREL - 0.5, color="0.4", ls="--", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right", fontsize=11)
    ax2.set_ylabel("Boundary Extrapolation Rate [%]", fontsize=13)
    ax2.set_title(
        f"Boundary Extrapolation (Mono viol: B={metrics['mono_violation_barrel_pct']:.2f}%, E={metrics['mono_violation_endcap_pct']:.2f}%)",
        fontsize=12,
    )
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=10, loc="upper right")
    fig.suptitle(f"Reachability Calibration & Boundary Behavior — {run_label}", fontsize=15, y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "05_reachability_and_boundary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    (out_dir / "prop_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved 5 propagator plots + prop_metrics.json -> {out_dir}")


def plot_grid_summary(
    records: dict[str, dict],
    out_dir: Path,
    com: float = 14.0,
    cms_label: str = "Private Work",
) -> None:
    """Generate 3 decision plots comparing all Propagator architectures in a grid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not records:
        raise SystemExit("No propagator metrics found for grid summary.")

    names = sorted(records.keys(), key=lambda n: (records[n]["params"], n))
    cpus = [records[n]["prop_cpu_ms_1thread_1350trk"] for n in names]
    meds = [records[n]["truth_muon_med_cm"] for n in names]
    p95s = [records[n]["truth_muon_p95_cm"] for n in names]
    tk_tnr = [records[n].get("topk_2d", {}).get("tnr999_pct", np.nan) for n in names]

    # --- 1. prop_grid_pareto.png ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2))
    ax1.scatter(cpus, meds, s=90, color="#2b6cb0", zorder=4, label=r"Truth $\mu$ median [cm]")
    ax1.scatter(cpus, p95s, s=75, color="#e53e3e", marker="D", zorder=4, label=r"Truth $\mu$ 95% [cm]")
    for n, cx, my in zip(names, cpus, meds):
        short = n.replace("prop-resmlp-", "")
        ax1.annotate(short, (cx, my), textcoords="offset points", xytext=(5, 4), fontsize=9)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Propagator 1-Thread CPU Latency [ms / 1350 tracks]", fontsize=12)
    ax1.set_ylabel(r"Truth $\mu$ 3D Error [cm] (lower is better)", fontsize=12)
    ax1.set_title("Propagator Accuracy vs CPU Latency", fontsize=14)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=10)
    hep.cms.label(cms_label, ax=ax1, data=False, com=com, fontsize=14)

    valid_tk = [(n, cx, ty) for n, cx, ty in zip(names, cpus, tk_tnr) if np.isfinite(ty)]
    if valid_tk:
        ax2.scatter([v[1] for v in valid_tk], [v[2] for v in valid_tk], s=100, color="#2f855a", zorder=4)
        for n, cx, ty in valid_tk:
            short = n.replace("prop-resmlp-", "")
            ax2.annotate(short, (cx, ty), textcoords="offset points", xytext=(5, 4), fontsize=9)
    ax2.set_xscale("log")
    ax2.set_xlabel("Propagator 1-Thread CPU Latency [ms / 1350 tracks]", fontsize=12)
    ax2.set_ylabel("Zero-Param TopK-2D TNR @ WP 99.9% [%]", fontsize=12)
    ax2.set_title("Downstream Matching Proxy (No Learned Matcher)", fontsize=14)
    ax2.grid(True, which="both", alpha=0.25)
    fig.suptitle("Propagator Architecture Scaling — Pareto Frontier", fontsize=15, y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "prop_grid_pareto.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- 2. prop_grid_heatmap.png (Width x Depth) ---
    parsed: list[tuple[int, int, str]] = []
    for n in names:
        m = re.search(r"(\d+)x(\d+)$", n)
        if m:
            parsed.append((int(m.group(1)), int(m.group(2)), n))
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

    # --- 3. prop_grid_station_overlay.png ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
    x = np.arange(N_SURFACES)
    cmap_l = plt.get_cmap("tab10")
    for idx, n in enumerate(names):
        st = records[n].get("per_station", {})
        med_s = [st.get(s, {}).get("dist3d_med_cm", np.nan) for s in SURFACE_NAMES]
        fail_s = [st.get(s, {}).get("fail_gt10cm_pct", np.nan) for s in SURFACE_NAMES]
        short = n.replace("prop-resmlp-", "")
        col = cmap_l(idx % 10)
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
    ax1.set_title("Per-Station Accuracy Comparison", fontsize=14)
    ax2.set_ylabel("Truth $\\mu$ Failure Rate (>10 cm) [%]", fontsize=12)
    ax2.set_title("Per-Station Outlier Failure Rate (>10 cm)", fontsize=14)
    hep.cms.label(cms_label, ax=ax1, data=False, com=com, fontsize=14)
    fig.suptitle("Propagator Station-by-Station Breakdown Across Grid", fontsize=15, y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "prop_grid_station_overlay.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    (out_dir / "prop_grid_summary.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Saved 3 grid summary plots + prop_grid_summary.json -> {out_dir}")


def main() -> int:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="phase2-mc", help="Dataset tag under output/{02_dataset,04_model,06_eval_model}/")
    ap.add_argument("--prop-ckpt", type=Path, default=None, help="Single propagator.pt to evaluate")
    ap.add_argument("--run-name", default=None, help="Run name (default: parent dir of --prop-ckpt)")
    ap.add_argument("--grid", action="store_true", help="Evaluate all prop-resmlp-* models under 04_model/<dataset>/ and draw 3x3 grid summary")
    ap.add_argument("--force", action="store_true", help="Re-evaluate even if prop_metrics.json already exists (in --grid mode)")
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
        print(json.dumps({k: v for k, v in metrics.items() if k != "per_station"}, indent=2))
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
