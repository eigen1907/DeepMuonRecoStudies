#!/usr/bin/env python3
"""Essential 4-plot physics diagnostics for Neural Propagator + Segment Matcher models.

Generates 4 focused, CMS-styled figures (+ prop_diag.json) directly from Flat CSR test.h5:
  1. prop_station_err.png        : Per-station (MB1..ME4) position error & p_reach calibration
  2. prop_err_2d.png             : 2D (|eta|, pT) median prop error map & covariance pull check
  3. matcher_oracle_and_pu.png   : Neural vs Oracle-CMSSW propagator ROC gap & PU density stability
  4. matcher_failure_and_imp.png : WP 99.9% FN breakdown, FP dR-to-muon, & Top-10 feature importance
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import mplhep as hep
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import torch

from studies.propagator.matchers import (
    CompetitionMLPMatcher,
    compute_pair_geometry,
    extract_competition_features,
    score_topk_matcher,
)
from studies.propagator.models import build_propagator
from studies.propagator.physics import (
    N_BARREL,
    N_SURFACES,
    SURFACE_NAMES,
    build_oracle_prop_outputs,
    prop_h5_prefix,
)

plt.style.use(hep.style.CMS)

FEATURE_NAMES: tuple[str, ...] = (
    "log(1+best_rank)",
    "log(1+br_d2d)",
    "log(1+br_dx)",
    "log(1+br_dy)",
    "log(1+br_pull_x)",
    "log(1+br_pull_2d)",
    "br_ang",
    "br_p_reach",
    "log(1+br_gap)",
    "log(br_ratio)",
    "log(1+br_seg_min)",
    "br_surface",
    "log(1+comp_15cm)",
    "log(1+min_d2d)",
    "log(1+min_pull_x)",
    "log(1+min_gap_pull)",
    "log(1+n_seg<5cm)",
    "log(1+n_seg<15cm)",
    "log(1+n_seg_r<=3)",
    "log(1+n_seg_p<3)",
    "log(1+soft_hits)",
    "in_chamber",
    "log(pT)",
    "|eta|",
    "max_p_reach",
)


def _build_oracle_prop(trk7: torch.Tensor, raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Build exact CMSSW ground-truth propagator dict matching decode_prop_outputs() schema."""
    return build_oracle_prop_outputs(
        trk7,
        raw["prop_valid"],
        raw["prop_x"],
        raw["prop_y"],
        raw["prop_z"],
        raw["prop_px"],
        raw["prop_py"],
        raw["prop_pz"],
        raw["prop_err_x"],
        raw["prop_err_y"],
        raw["prop_cov_xy"],
    )


def _compute_signed_residuals(
    pred: dict[str, torch.Tensor],
    raw: dict[str, torch.Tensor],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pos_err_3d [N,10], pull_bend [N,10], pull_nonbend [N,10]) in numpy float32."""
    dx = pred["x"] - raw["prop_x"]
    dy = pred["y"] - raw["prop_y"]
    dz = pred["z"] - raw["prop_z"]
    pos_err = torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-12)

    r_t = torch.sqrt(raw["prop_x"] ** 2 + raw["prop_y"] ** 2 + 1e-8)
    r_p = torch.sqrt(pred["x"] ** 2 + pred["y"] ** 2 + 1e-8)
    phi_t = torch.atan2(raw["prop_y"], raw["prop_x"])
    phi_p = torch.atan2(pred["y"], pred["x"])
    dphi = torch.remainder(phi_p - phi_t + math.pi, 2.0 * math.pi) - math.pi

    res_bend = r_t * dphi
    res_nonbend = torch.cat(
        [pred["z"][:, :N_BARREL] - raw["prop_z"][:, :N_BARREL], r_p[:, N_BARREL:] - r_t[:, N_BARREL:]],
        dim=-1,
    )
    pull_1 = res_bend / pred["err1"].clamp(min=0.1)
    pull_2 = res_nonbend / pred["err2"].clamp(min=0.1)
    return pos_err.cpu().numpy(), pull_1.cpu().numpy(), pull_2.cpu().numpy()


def _nearest_muon_dr(eta: np.ndarray, phi: np.ndarray, mu_mask: np.ndarray, fp_mask: np.ndarray) -> np.ndarray:
    """For each FP track in one event, compute dR to the nearest Tracker Muon."""
    if not np.any(fp_mask):
        return np.empty(0, dtype=np.float32)
    if not np.any(mu_mask):
        return np.full(int(np.count_nonzero(fp_mask)), 9.9, dtype=np.float32)
    d_eta = eta[fp_mask, None] - eta[None, mu_mask]
    d_phi = np.remainder(phi[fp_mask, None] - phi[None, mu_mask] + np.pi, 2.0 * np.pi) - np.pi
    return np.hypot(d_eta, d_phi).min(axis=1).astype(np.float32)


def _tnr_at_tpr(y_true: np.ndarray, scores: np.ndarray, target_tpr: float) -> tuple[float, float, float]:
    pos = scores[y_true]
    thr = float(np.quantile(pos, max(0.0, 1.0 - target_tpr)))
    pred = scores >= thr
    tnr = float(np.count_nonzero(~pred & ~y_true) / max(np.count_nonzero(~y_true), 1))
    tpr = float(np.count_nonzero(pred & y_true) / max(np.count_nonzero(y_true), 1))
    return thr, tpr, tnr


@torch.no_grad()
def collect_diagnostics(
    h5_path: Path,
    prop_ckpt_path: Path,
    matcher_ckpt_path: Path | None,
    max_events: int,
    device: torch.device,
) -> dict:
    p_ckpt = torch.load(prop_ckpt_path, map_location="cpu", weights_only=False)
    prop_model = build_propagator(p_ckpt["arch"], **p_ckpt["model_kwargs"]).to(device).eval()
    prop_model.load_state_dict(p_ckpt["state_dict"])

    matcher: CompetitionMLPMatcher | None = None
    if matcher_ckpt_path is not None:
        m_ckpt = torch.load(matcher_ckpt_path, map_location="cpu", weights_only=False)
        matcher = CompetitionMLPMatcher(**m_ckpt["model_kwargs"]).to(device).eval()
        matcher.load_state_dict(m_ckpt["state_dict"])

    # Accumulators
    st_err_mu: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    st_err_all: list[list[np.ndarray]] = [[] for _ in range(N_SURFACES)]
    pull1_samples: list[np.ndarray] = []
    pull2_samples: list[np.ndarray] = []

    reach_edges = np.linspace(0.0, 1.0, 21)
    reach_tot = np.zeros(20, dtype=np.int64)
    reach_hit = np.zeros(20, dtype=np.int64)
    gate_valid_mu = 0
    gate_cut_mu = 0

    pt_edges = np.array([0.5, 1.5, 3.0, 5.0, 10.0, 20.0, 50.0, 200.0])
    eta_edges = np.array([0.0, 0.4, 0.8, 1.0, 1.25, 1.6, 2.0, 2.4, 2.8, 3.0])
    err_2d_lists: list[list[list[float]]] = [[[] for _ in range(len(pt_edges) - 1)] for _ in range(len(eta_edges) - 1)]

    # Event-level & track-level arrays for Matcher diagnostics
    all_y: list[np.ndarray] = []
    all_score_nn: list[np.ndarray] = []
    all_score_ora: list[np.ndarray] = []
    all_evt_ntrk: list[np.ndarray] = []
    all_trk_med_err: list[np.ndarray] = []
    all_feats_sample: list[np.ndarray] = []
    all_y_sample: list[np.ndarray] = []
    ev_eta_phi_y_s: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    rng = np.random.default_rng(42)

    with h5py.File(h5_path, "r") as f:
        p_pref, pos_s = prop_h5_prefix(f)
        to = np.asarray(f["track_offsets"][:], dtype=np.int64)
        do = np.asarray(f["dt_seg_offsets"][:], dtype=np.int64)
        co = np.asarray(f["csc_seg_offsets"][:], dtype=np.int64)
        go = np.asarray(f["gem_seg_offsets"][:], dtype=np.int64)
        n_total = len(to) - 1
        n_ev = n_total if max_events <= 0 else min(max_events, n_total)

        chunk_ev = 250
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

            trk7_t = torch.from_numpy(trk7_np).to(device)
            raw_t = {k: torch.from_numpy(v).to(device) for k, v in raw_np.items()}
            pred_t = prop_model(trk7_t)
            ora_t = _build_oracle_prop(trk7_t, raw_t)

            # --- Stage 1 Propagator diagnostics ---
            pos_err, pull1, pull2 = _compute_signed_residuals(pred_t, raw_t)
            valid_np = raw_np["prop_valid"]
            p_reach_np = pred_t["p_reach"].cpu().numpy()

            # Per-station error
            for s in range(N_SURFACES):
                vm = valid_np[:, s] & y_truth
                if np.any(vm):
                    st_err_mu[s].append(pos_err[vm, s])
                va = valid_np[:, s]
                if np.any(va):
                    idx_a = np.flatnonzero(va)
                    if len(idx_a) > 8000:
                        idx_a = rng.choice(idx_a, size=8000, replace=False)
                    st_err_all[s].append(pos_err[idx_a, s])

            # Pull distribution (valid muon surfaces)
            vm_all = valid_np & y_mu[:, None]
            if np.any(vm_all):
                p1v = pull1[vm_all]
                p2v = pull2[vm_all]
                pull1_samples.append(p1v[np.isfinite(p1v)])
                pull2_samples.append(p2v[np.isfinite(p2v)])

            # Reachability calibration (subsampled to keep histogram balanced & fast)
            flat_pr = p_reach_np.ravel()
            flat_vl = valid_np.ravel()
            bins = np.clip(np.digitize(flat_pr, reach_edges) - 1, 0, 19)
            reach_tot += np.bincount(bins, minlength=20)
            reach_hit += np.bincount(bins, weights=flat_vl.astype(np.int64), minlength=20).astype(np.int64)

            gate_valid_mu += int(np.count_nonzero(vm_all))
            gate_cut_mu += int(np.count_nonzero(vm_all & (p_reach_np <= 0.005)))

            # Per-track median valid propagation error (for 2D map & FN diagnosis)
            masked_err = np.where(valid_np, pos_err, np.nan)
            with np.errstate(all="ignore"):
                trk_err = np.nanmedian(masked_err, axis=1).astype(np.float32)

            pt_np = np.hypot(trk7_np[:, 0], trk7_np[:, 1])
            eta_np = np.arcsinh(trk7_np[:, 2] / np.maximum(pt_np, 1e-6))
            abs_eta_np = np.abs(eta_np)
            phi_np = np.arctan2(trk7_np[:, 1], trk7_np[:, 0])

            mu_ok = y_mu & np.isfinite(trk_err)
            if np.any(mu_ok):
                eb = np.digitize(abs_eta_np[mu_ok], eta_edges) - 1
                pb = np.digitize(pt_np[mu_ok], pt_edges) - 1
                ev_vals = trk_err[mu_ok]
                for ei, pi, val in zip(eb, pb, ev_vals):
                    if 0 <= ei < len(eta_edges) - 1 and 0 <= pi < len(pt_edges) - 1:
                        err_2d_lists[ei][pi].append(float(val))

            # --- Load segments for chunk ---
            def _load_seg(pref: str, offs: np.ndarray):
                a, b = int(offs[ev0]), int(offs[ev1])
                if b <= a:
                    return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
                pos = np.stack([f[f"{pref}_pos_x"][a:b], f[f"{pref}_pos_y"][a:b], f[f"{pref}_pos_z"][a:b]], axis=-1).astype(np.float32)
                dr = np.stack([f[f"{pref}_dir_x"][a:b], f[f"{pref}_dir_y"][a:b], f[f"{pref}_dir_z"][a:b]], axis=-1).astype(np.float32)
                return pos, dr

            dt_p, dt_d = _load_seg("dt_seg", do)
            csc_p, csc_d = _load_seg("csc_seg", co)
            gem_p, gem_d = _load_seg("gem_seg", go)

            # Per-event Stage 2 scoring (Neural vs Oracle)
            for ei in range(ev0, ev1):
                ta, tb = int(to[ei] - t0), int(to[ei + 1] - t0)
                if tb <= ta:
                    continue
                da, db = int(do[ei] - do[ev0]), int(do[ei + 1] - do[ev0])
                ca, cb = int(co[ei] - co[ev0]), int(co[ei + 1] - co[ev0])
                ga, gb = int(go[ei] - go[ev0]), int(go[ei + 1] - go[ev0])

                seg_pos = np.concatenate([dt_p[da:db], csc_p[ca:cb], gem_p[ga:gb]], axis=0)
                seg_dir = np.concatenate([dt_d[da:db], csc_d[ca:cb], gem_d[ga:gb]], axis=0)
                seg_sub = np.concatenate(
                    [
                        np.zeros(db - da, dtype=np.int64),
                        np.ones(cb - ca, dtype=np.int64),
                        np.full(gb - ga, 2, dtype=np.int64),
                    ]
                )
                sp_t = torch.from_numpy(seg_pos).to(device)
                sd_t = torch.from_numpy(seg_dir).to(device)
                ss_t = torch.from_numpy(seg_sub).to(device)

                n_chunk = trk7_t.shape[0]
                sub_pred = {
                    k: (v[ta:tb] if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == n_chunk else v)
                    for k, v in pred_t.items()
                }
                sub_ora = {k: v[ta:tb] for k, v in ora_t.items()}
                pair_nn = compute_pair_geometry(sub_pred, sp_t, sd_t, ss_t)
                pair_ora = compute_pair_geometry(sub_ora, sp_t, sd_t, ss_t)

                feats_nn = extract_competition_features(trk7_t[ta:tb], sub_pred, pair_nn)
                feats_ora = extract_competition_features(trk7_t[ta:tb], sub_ora, pair_ora)

                if matcher is not None:
                    s_nn = torch.sigmoid(matcher(feats_nn)).cpu().numpy()
                    s_ora = torch.sigmoid(matcher(feats_ora)).cpu().numpy()
                else:
                    s_nn = score_topk_matcher(pair_nn).cpu().numpy()
                    s_ora = score_topk_matcher(pair_ora).cpu().numpy()

                y_ev = y_mu[ta:tb]
                all_y.append(y_ev)
                all_score_nn.append(s_nn)
                all_score_ora.append(s_ora)
                all_evt_ntrk.append(np.full(tb - ta, tb - ta, dtype=np.int32))
                all_trk_med_err.append(trk_err[ta:tb])

                # Keep first 1,500 events for fast FP dR + FN breakdown + permutation importance
                if ei < min(1500, n_ev):
                    f_np = feats_nn.cpu().numpy()
                    # Keep all muons + 15% of background for permutation importance (fast & exact)
                    keep = y_ev | (rng.random(len(y_ev)) < 0.15)
                    all_feats_sample.append(f_np[keep])
                    all_y_sample.append(y_ev[keep])
                    ev_eta_phi_y_s.append(
                        (
                            eta_np[ta:tb],
                            phi_np[ta:tb],
                            y_ev,
                            s_nn,
                            f_np[:, 0],  # log1p(best_rank)
                            f_np[:, 13],  # log1p(min_d2d)
                        )
                    )

    y_all = np.concatenate(all_y)
    s_nn_all = np.concatenate(all_score_nn)
    s_ora_all = np.concatenate(all_score_ora)
    ntrk_all = np.concatenate(all_evt_ntrk)
    med_err_all = np.concatenate(all_trk_med_err)

    thr999_nn, tpr999_nn, tnr999_nn = _tnr_at_tpr(y_all, s_nn_all, 0.999)
    _, _, tnr9999_nn = _tnr_at_tpr(y_all, s_nn_all, 0.9999)
    _, _, tnr999_ora = _tnr_at_tpr(y_all, s_ora_all, 0.999)
    _, _, tnr9999_ora = _tnr_at_tpr(y_all, s_ora_all, 0.9999)

    # FN breakdown & FP dR-to-nearest-muon at WP 99.9%
    fn_counts = {"No seg <50cm": 0, "Prop err >15cm": 0, "Lost rank (r>1)": 0, "Other": 0}
    fp_drs: list[np.ndarray] = []
    offset_idx = 0
    for eta_e, phi_e, y_e, s_e, log_br, log_min_d2d in ev_eta_phi_y_s:
        n_e = len(y_e)
        err_e = med_err_all[offset_idx : offset_idx + n_e]
        offset_idx += n_e
        pred_e = s_e >= thr999_nn
        fn = y_e & (~pred_e)
        if np.any(fn):
            min_d = np.expm1(log_min_d2d[fn])
            rank = np.expm1(log_br[fn])
            e_fn = err_e[fn]
            for d_v, r_v, pe_v in zip(min_d, rank, e_fn):
                if d_v > 50.0:
                    fn_counts["No seg <50cm"] += 1
                elif np.isfinite(pe_v) and pe_v > 15.0:
                    fn_counts["Prop err >15cm"] += 1
                elif r_v > 1.5:
                    fn_counts["Lost rank (r>1)"] += 1
                else:
                    fn_counts["Other"] += 1
        fp = (~y_e) & pred_e
        if np.any(fp):
            fp_drs.append(_nearest_muon_dr(eta_e, phi_e, y_e, fp))

    # Permutation importance on sampled tracks (delta TNR@99.9%)
    perm_imp: list[tuple[str, float]] = []
    if matcher is not None and all_feats_sample:
        X_s = np.concatenate(all_feats_sample, axis=0)
        y_s = np.concatenate(all_y_sample, axis=0)
        base_logits = torch.sigmoid(matcher(torch.from_numpy(X_s).to(device))).cpu().numpy()
        _, _, base_tnr = _tnr_at_tpr(y_s, base_logits, 0.999)
        for fi, fname in enumerate(FEATURE_NAMES):
            Xp = X_s.copy()
            Xp[:, fi] = rng.permutation(Xp[:, fi])
            sc = torch.sigmoid(matcher(torch.from_numpy(Xp).to(device))).cpu().numpy()
            _, _, tnr_p = _tnr_at_tpr(y_s, sc, 0.999)
            perm_imp.append((fname, 100.0 * (base_tnr - tnr_p)))
        perm_imp.sort(key=lambda x: x[1], reverse=True)

    # 2D median error grid
    err_2d = np.full((len(eta_edges) - 1, len(pt_edges) - 1), np.nan, dtype=np.float32)
    for ei in range(len(eta_edges) - 1):
        for pi in range(len(pt_edges) - 1):
            if len(err_2d_lists[ei][pi]) >= 10:
                err_2d[ei, pi] = float(np.median(err_2d_lists[ei][pi]))

    return {
        "n_events": n_ev,
        "st_err_mu": [np.concatenate(x) if x else np.empty(0) for x in st_err_mu],
        "st_err_all": [np.concatenate(x) if x else np.empty(0) for x in st_err_all],
        "reach_edges": reach_edges,
        "reach_tot": reach_tot,
        "reach_hit": reach_hit,
        "gate_loss_pct": 100.0 * gate_cut_mu / max(gate_valid_mu, 1),
        "pt_edges": pt_edges,
        "eta_edges": eta_edges,
        "err_2d": err_2d,
        "pull1": np.concatenate(pull1_samples) if pull1_samples else np.empty(0),
        "pull2": np.concatenate(pull2_samples) if pull2_samples else np.empty(0),
        "y_all": y_all,
        "s_nn_all": s_nn_all,
        "s_ora_all": s_ora_all,
        "ntrk_all": ntrk_all,
        "thr999_nn": thr999_nn,
        "tnr999_nn": tnr999_nn,
        "tnr9999_nn": tnr9999_nn,
        "tnr999_ora": tnr999_ora,
        "tnr9999_ora": tnr9999_ora,
        "fn_counts": fn_counts,
        "fp_dr": np.concatenate(fp_drs) if fp_drs else np.empty(0),
        "perm_imp": perm_imp,
    }


def make_plots(d: dict, out_dir: Path, run_label: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. prop_station_err.png (Per-station position error + p_reach calibration)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    x = np.arange(N_SURFACES)
    med_mu = [float(np.median(a)) if len(a) else np.nan for a in d["st_err_mu"]]
    q95_mu = [float(np.quantile(a, 0.95)) if len(a) else np.nan for a in d["st_err_mu"]]
    med_all = [float(np.median(a)) if len(a) else np.nan for a in d["st_err_all"]]

    ax1.bar(x - 0.18, med_mu, width=0.35, color="#2b6cb0", label="Truth μ (median)")
    ax1.bar(x + 0.18, med_all, width=0.35, color="#a0aec0", label="All tracks (median)")
    ax1.scatter(x - 0.18, q95_mu, color="#e53e3e", marker="D", s=45, zorder=5, label="Truth μ (95%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(SURFACE_NAMES, rotation=35, ha="right", fontsize=11)
    ax1.set_yscale("log")
    ax1.set_ylabel("3D Propagation Error [cm]")
    ax1.set_title("Per-Station Propagation Error", fontsize=14)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=11, loc="upper left")

    centers = 0.5 * (d["reach_edges"][:-1] + d["reach_edges"][1:])
    mask = d["reach_tot"] > 50
    obs = np.divide(d["reach_hit"], np.maximum(d["reach_tot"], 1))
    ax2.plot([0, 1], [0, 1], "k--", lw=1.2, label="Ideal calibration")
    ax2.plot(centers[mask], obs[mask], "o-", color="#2b6cb0", lw=2, label="Neural propagator")
    ax2.axvline(0.005, color="#e53e3e", ls=":", lw=1.5, label=f"Gate p>0.005 (μ loss={d['gate_loss_pct']:.3f}%)")
    ax2.set_xlabel("Predicted Reach Probability (p_reach)")
    ax2.set_ylabel("Observed CMSSW Reach Fraction")
    ax2.set_title("Reachability Calibration", fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=11, loc="upper left")

    fig.suptitle(f"Stage 1 Propagator Diagnostics — {run_label}", fontsize=15, y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "prop_station_err.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. prop_err_2d.png (2D |eta|-pT error map + Pull distributions)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    im = ax1.pcolormesh(
        d["eta_edges"],
        d["pt_edges"],
        d["err_2d"].T,
        norm=LogNorm(vmin=0.1, vmax=20.0),
        cmap="viridis",
    )
    ax1.set_yscale("log")
    ax1.set_xlabel("|η|")
    ax1.set_ylabel("Track pT [GeV]")
    ax1.set_title("Tracker Muon Median Prop Error [cm]", fontsize=14)
    cbar = fig.colorbar(im, ax=ax1)
    cbar.set_label("Median 3D error [cm]")

    bins = np.linspace(-5.0, 5.0, 81)
    p1 = d["pull1"][np.abs(d["pull1"]) < 5.0]
    p2 = d["pull2"][np.abs(d["pull2"]) < 5.0]
    def _iqr_sig(a):
        return float((np.quantile(a, 0.8413) - np.quantile(a, 0.1587)) / 2.0) if len(a) > 10 else np.nan
    ax2.hist(p1, bins=bins, density=True, histtype="step", lw=2.0, color="#2b6cb0",
             label=rf"Bend $\Delta(r\phi)/\sigma_1$ ($\sigma_{{68}}={_iqr_sig(d['pull1']):.2f}$)")
    ax2.hist(p2, bins=bins, density=True, histtype="step", lw=2.0, color="#dd6b20",
             label=rf"Non-bend $\Delta(z,r)/\sigma_2$ ($\sigma_{{68}}={_iqr_sig(d['pull2']):.2f}$)")
    xs = np.linspace(-5, 5, 200)
    ax2.plot(xs, np.exp(-0.5 * xs * xs) / np.sqrt(2 * np.pi), "k--", lw=1.4, label="Unit Normal N(0, 1)")
    ax2.set_xlabel("Normalized Residual (Pull)")
    ax2.set_ylabel("Density")
    ax2.set_title("Propagator Covariance Pull Check", fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=11)

    fig.suptitle(f"Propagator Spatial Map & Uncertainty — {run_label}", fontsize=15, y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "prop_err_2d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. matcher_oracle_and_pu.png (Neural vs Oracle ROC + PU density stability)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    fpr_nn, tpr_nn, _ = roc_curve(d["y_all"], d["s_nn_all"])
    fpr_or, tpr_or, _ = roc_curve(d["y_all"], d["s_ora_all"])
    auc_nn = roc_auc_score(d["y_all"], d["s_nn_all"])
    auc_or = roc_auc_score(d["y_all"], d["s_ora_all"])

    ax1.plot(tpr_nn, 1.0 - fpr_nn, lw=2.2, color="#2b6cb0",
             label=f"Neural Prop (AUC={auc_nn:.5f}, @99.9={100*d['tnr999_nn']:.2f}%, @99.99={100*d['tnr9999_nn']:.2f}%)")
    ax1.plot(tpr_or, 1.0 - fpr_or, lw=2.2, ls="--", color="#e53e3e",
             label=f"Oracle CMSSW (AUC={auc_or:.5f}, @99.9={100*d['tnr999_ora']:.2f}%, @99.99={100*d['tnr9999_ora']:.2f}%)")
    ax1.axvline(0.999, color="gray", ls=":", lw=1.2)
    ax1.set_xlim(0.95, 1.0005)
    ax1.set_ylim(0.50, 1.005)
    ax1.set_xlabel("Signal Efficiency (TPR)")
    ax1.set_ylabel("Background Rejection (TNR)")
    ax1.set_title("Neural vs Oracle CMSSW Propagator Ceiling", fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10, loc="lower left")

    # PU density stability across 6 N_tracks quantiles
    qs = np.quantile(d["ntrk_all"], np.linspace(0.0, 1.0, 7))
    qs = np.unique(qs)
    pred_nn = d["s_nn_all"] >= d["thr999_nn"]
    ctrs, tprs, tnrs = [], [], []
    for a, b in zip(qs[:-1], qs[1:]):
        m = (d["ntrk_all"] >= a) & (d["ntrk_all"] < b)
        y_m = d["y_all"][m]
        p_m = pred_nn[m]
        if np.any(y_m) and np.any(~y_m):
            ctrs.append(0.5 * (a + b))
            tprs.append(100.0 * np.count_nonzero(p_m & y_m) / np.count_nonzero(y_m))
            tnrs.append(100.0 * np.count_nonzero(~p_m & ~y_m) / np.count_nonzero(~y_m))

    ax2.plot(ctrs, tnrs, "o-", color="#2b6cb0", lw=2, label="Background Rejection TNR [%]")
    ax2.set_xlabel("Event Track Multiplicity (N_tracks / event)")
    ax2.set_ylabel("Background Rejection @ WP 99.9% [%]", color="#2b6cb0")
    ax2.tick_params(axis="y", labelcolor="#2b6cb0")
    ax2.grid(True, alpha=0.3)
    ax2_r = ax2.twinx()
    ax2_r.plot(ctrs, tprs, "s--", color="#e53e3e", lw=2, label="Signal Eff TPR [%]")
    ax2_r.set_ylabel("Signal Efficiency TPR [%]", color="#e53e3e")
    ax2_r.tick_params(axis="y", labelcolor="#e53e3e")
    ax2_r.set_ylim(99.5, 100.05)
    ax2.set_title("Pileup Density Stability (WP 99.9%)", fontsize=14)

    fig.suptitle(f"Stage 2 Matcher Headroom & PU Stability — {run_label}", fontsize=15, y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "matcher_oracle_and_pu.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. matcher_failure_and_imp.png (FN breakdown | FP dR-to-muon | Top-10 feature importance)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.2))
    labels = list(d["fn_counts"].keys())
    vals = [d["fn_counts"][k] for k in labels]
    tot_fn = max(sum(vals), 1)
    pcts = [100.0 * v / tot_fn for v in vals]
    ax1.barh(labels[::-1], pcts[::-1], color="#e53e3e", alpha=0.85)
    for idx_b, p in enumerate(pcts[::-1]):
        ax1.text(p + 1.0, idx_b, f"{p:.1f}%", va="center", fontsize=11)
    ax1.set_xlim(0, max(pcts + [10]) * 1.25)
    ax1.set_xlabel("Share of Missed Muons [%]")
    ax1.set_title(f"FN Breakdown @ WP 99.9% (n={sum(vals)})", fontsize=13)
    ax1.grid(True, axis="x", alpha=0.3)

    if len(d["fp_dr"]) > 0:
        dr_clip = np.clip(d["fp_dr"], 0.0, 2.0)
        frac_near = 100.0 * np.count_nonzero(d["fp_dr"] < 0.15) / len(d["fp_dr"])
        ax2.hist(dr_clip, bins=50, range=(0.0, 2.0), color="#dd6b20", alpha=0.8)
        ax2.axvline(0.15, color="k", ls="--", lw=1.4, label=f"ΔR < 0.15: {frac_near:.1f}% of FPs")
        ax2.set_xlabel("ΔR(FP track, nearest Tracker μ)")
        ax2.set_ylabel("Surviving Background Tracks")
        ax2.set_title("FP Proximity to True Muons", fontsize=13)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)

    if d["perm_imp"]:
        top10 = d["perm_imp"][:10][::-1]
        ax3.barh([t[0] for t in top10], [t[1] for t in top10], color="#2b6cb0", alpha=0.85)
        ax3.set_xlabel("ΔTNR@99.9% Drop when Permuted [%p]")
        ax3.set_title("Top-10 Feature Importance", fontsize=13)
        ax3.grid(True, axis="x", alpha=0.3)
    else:
        ax3.text(0.5, 0.5, "Non-ML TopK Matcher\n(No learned feature weights)", ha="center", va="center", fontsize=12)
        ax3.set_axis_off()

    fig.suptitle(f"Matcher Failure Modes & Feature Importance — {run_label}", fontsize=15, y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "matcher_failure_and_imp.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "run": run_label,
        "events_evaluated": int(d["n_events"]),
        "station_median_cm_truth_muon": {
            SURFACE_NAMES[s]: round(float(np.median(d["st_err_mu"][s])), 4) if len(d["st_err_mu"][s]) else None
            for s in range(N_SURFACES)
        },
        "gate_p005_muon_loss_pct": round(float(d["gate_loss_pct"]), 5),
        "neural_tnr999_pct": round(100.0 * d["tnr999_nn"], 3),
        "oracle_tnr999_pct": round(100.0 * d["tnr999_ora"], 3),
        "neural_tnr9999_pct": round(100.0 * d["tnr9999_nn"], 3),
        "oracle_tnr9999_pct": round(100.0 * d["tnr9999_ora"], 3),
        "fn_breakdown_wp999": d["fn_counts"],
        "fp_frac_dr_lt_015_pct": round(100.0 * float(np.count_nonzero(d["fp_dr"] < 0.15)) / max(len(d["fp_dr"]), 1), 2),
        "top10_feature_importance_dtnr999": [
            {"feature": f, "delta_tnr999_pp": round(float(v), 3)} for f, v in d["perm_imp"][:10]
        ],
    }
    (out_dir / "prop_diag.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> int:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    p = argparse.ArgumentParser(description="Essential 4-plot Propagator + Matcher diagnostics.")
    p.add_argument("--h5", type=Path, required=True, help="Flat CSR test.h5 path (local NVMe recommended).")
    p.add_argument("--prop-ckpt", type=Path, required=True, help="Stage 1 propagator.pt path.")
    p.add_argument("--matcher-ckpt", type=Path, default=None, help="Stage 2 matcher_*.pt path (omit for TopK-2D).")
    p.add_argument("--output", type=Path, required=True, help="Output directory for the 4 diagnostic PNGs + JSON.")
    p.add_argument("--run-label", type=str, default="prop-model")
    p.add_argument("--max-events", type=int, default=5000, help="Events to evaluate (0 = all 50k).")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    diag = collect_diagnostics(args.h5, args.prop_ckpt, args.matcher_ckpt, args.max_events, device)
    make_plots(diag, args.output, args.run_label)
    print(f"Saved 4 diagnostic plots + prop_diag.json -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
