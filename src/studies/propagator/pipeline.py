#!/usr/bin/env python3
"""Full-scale (249k-ready) streaming Stage 1 Propagator + Stage 2 DeepSets Arbitration Matcher,
Stage 05 prediction export, and Stage 07 CMSSW ONNX export.

Memory- and disk-safe for 150k train events (~210M tracks) on a Condor GPU worker:
  - Stage 1 streams train.h5 in event chunks (default 8,000 events) with background HDF5 prefetch.
  - Stage 2 streams event chunks (default 2,000 events) with zero extra disk cache: builds
    per-segment Top-K cylindrical candidate tensors on GPU (~150-680 MB VRAM) and trains
    `DeepSetsStationMatcher` end-to-end with per-epoch val subset calibration.
  - Exports Stage 05 Flat CSR val/test predictions and Stage 07 CMSSW-ready model.onnx (opset 17, IR<=8).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.propagator.export_onnx import export_and_verify
from studies.propagator.matchers import (
    PAIR_FEAT_DIM,
    DeepSetsStationMatcher,
    build_seg_topk_candidates,
    compute_pair_geometry,
    compute_track_ctx,
    score_topk_matcher,
)
from studies.propagator.models import build_propagator
from studies.propagator.physics import (
    N_BARREL,
    N_SURFACES,
    build_oracle_prop_outputs,
    encode_prop_targets,
    load_track_outer_cyl_np,
    prop_h5_prefix,
    wrap_angle_safe,
)

CYL_PROP_KEYS = ("r", "phi", "z", "d_r", "d_phi", "d_z", "err_r", "err_phi", "err_z", "p_reach")
TOPK_PROP_KEYS = ("p_reach", "x", "y", "z", "dir_x", "dir_y", "dir_z", "err1", "err2")


# ---------------------------------------------------------------------------
# Stage 2 DeepSets Arbitration Matcher Presets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MatcherPreset:
    name: str
    k_cand: int
    emb_dim: int
    hidden_dim: int
    dropout: float = 0.0
    pos_weight: float = 50.0
    focal_gamma: float = 2.0
    lr: float = 2.0e-3
    epochs: int = 8
    batch_evs: int = 32
    weight_decay: float = 1e-4
    use_station_mlp: bool = False


DEFAULT_MATCHER_PRESETS: list[MatcherPreset] = [
    MatcherPreset("arb-mlp-64", 64, 64, 64, 0.0, 50.0, 2.0, 2.0e-3, 8, 32),
]


# ---------------------------------------------------------------------------
# Helpers: HDF5 layout inspection & stratified weights
# ---------------------------------------------------------------------------
def compute_global_strat_table(h5_path: Path, power: float = 0.5) -> np.ndarray:
    """Compute 36-bin (pT, |eta|) inverse-frequency^power weight lookup table with tiny RAM."""
    if power <= 0.0:
        return np.ones(36, dtype=np.float32)
    counts = np.zeros(36, dtype=np.float64)
    with h5py.File(h5_path, "r") as f:
        n_trk = int(f["track_offsets"][-1])
        step = 2_000_000
        for s in range(0, n_trk, step):
            e = min(s + step, n_trk)
            ocyl = load_track_outer_cyl_np(f, s, e)
            pt = np.hypot(ocyl[:, 3], ocyl[:, 4])
            abs_eta = np.abs(np.arcsinh(ocyl[:, 5] / np.maximum(pt, 1e-4)))
            pt_bin = np.digitize(pt, [1.0, 2.0, 4.0, 10.0, 30.0])
            eta_bin = np.digitize(abs_eta, [0.8, 1.2, 1.6, 2.0, 2.4])
            cell = pt_bin * 6 + eta_bin
            counts += np.bincount(cell, minlength=36)
    raw = np.where(counts > 0, np.power(np.maximum(counts, 1.0), -power), 0.0)
    mean_w = float(np.sum(raw * counts) / max(np.sum(counts), 1.0))
    table = np.clip(raw / max(mean_w, 1e-12), 0.3, 12.0).astype(np.float32)
    return table


def lookup_strat_weights(ocyl7: np.ndarray, table: np.ndarray) -> np.ndarray:
    if np.allclose(table, 1.0):
        return np.ones(len(ocyl7), dtype=np.float32)
    pt = np.hypot(ocyl7[:, 3], ocyl7[:, 4])
    abs_eta = np.abs(np.arcsinh(ocyl7[:, 5] / np.maximum(pt, 1e-4)))
    cell = np.digitize(pt, [1.0, 2.0, 4.0, 10.0, 30.0]) * 6 + np.digitize(abs_eta, [0.8, 1.2, 1.6, 2.0, 2.4])
    return table[cell]


def read_prop_chunk(f: h5py.File, t0: int, t1: int, *, include_labels: bool = True) -> dict[str, np.ndarray]:
    p_pref, pos_s = prop_h5_prefix(f)
    ocyl7 = load_track_outer_cyl_np(f, t0, t1)
    out = {
        "ocyl7": ocyl7,
        "prop_valid": np.asarray(f[f"{p_pref}valid"][t0:t1]),
        "prop_x": np.asarray(f[f"{p_pref}{pos_s}x"][t0:t1]),
        "prop_y": np.asarray(f[f"{p_pref}{pos_s}y"][t0:t1]),
        "prop_z": np.asarray(f[f"{p_pref}{pos_s}z"][t0:t1]),
        "prop_px": np.asarray(f[f"{p_pref}px"][t0:t1]),
        "prop_py": np.asarray(f[f"{p_pref}py"][t0:t1]),
        "prop_pz": np.asarray(f[f"{p_pref}pz"][t0:t1]),
        "prop_err_x": np.asarray(f[f"{p_pref}err_x"][t0:t1]),
        "prop_err_y": np.asarray(f[f"{p_pref}err_y"][t0:t1]),
        "prop_cov_xy": np.asarray(f[f"{p_pref}cov_xy"][t0:t1]),
    }
    if include_labels:
        out["is_trk_muon"] = np.asarray(f["track_is_trk_muon"][t0:t1], dtype=np.uint8)
        out["is_matched_muon"] = np.asarray(f["track_is_matched_muon"][t0:t1], dtype=np.int8)
    return out


def propagator_loss(
    out: dict[str, torch.Tensor],
    tgt: dict[str, torch.Tensor],
    sample_w: torch.Tensor,
    w_reach: float = 2.0,
    w_pos: float = 0.15,
    w_dir: float = 15.0,
    w_err: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """4-term pure cylindrical physical loss with equal 1/10 per-station weighting across MB1..ME4."""
    valid = tgt["valid"]
    w_trk = sample_w.unsqueeze(-1)

    bce = F.binary_cross_entropy_with_logits(out["reach_raw"], valid, reduction="none")
    loss_reach = (bce * w_trk).mean()

    vw = valid * w_trk
    vw_s = vw.sum(dim=0)  # [10]
    has_s = (vw_s > 1e-6).float()
    n_active = has_s.sum().clamp(min=1.0)
    vw_s_safe = vw_s.clamp(min=1.0)

    def _station_mean(term: torch.Tensor) -> torch.Tensor:
        return (((term * vw).sum(dim=0) / vw_s_safe) * has_s).sum() / n_active

    err_phi_cm = tgt["r_eff"] * torch.abs(wrap_angle_safe(out["dphi"] - tgt["dphi"]))
    err_rz_cm = torch.abs(out["r"] - tgt["r"]) + torch.abs(out["z"] - tgt["z"])

    loss_pos = _station_mean(
        F.smooth_l1_loss(err_phi_cm, torch.zeros_like(err_phi_cm), beta=2.0, reduction="none")
        + F.smooth_l1_loss(err_rz_cm, torch.zeros_like(err_rz_cm), beta=2.0, reduction="none")
    )

    cos_dir = (out["d_r"] * tgt["d_r"] + out["d_phi"] * tgt["d_phi"] + out["d_z"] * tgt["d_z"]).clamp(-1.0, 1.0)
    loss_dir = _station_mean(1.0 - cos_dir)

    loss_err = _station_mean(
        F.smooth_l1_loss(out["log_err_phi"], tgt["log_err_phi"], beta=0.2, reduction="none")
        + F.smooth_l1_loss(out["log_err_rz"], tgt["log_err_rz"], beta=0.2, reduction="none")
    )

    total = w_reach * loss_reach + w_pos * loss_pos + w_dir * loss_dir + w_err * loss_err
    pos_cm = _station_mean(err_phi_cm + err_rz_cm).detach()
    return total, pos_cm


# ---------------------------------------------------------------------------
# Stage 1: Chunked Propagator Training & Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_propagator_chunked(
    model: nn.Module,
    h5_path: Path,
    device: torch.device,
    max_events: int = 5000,
    batch_size: int = 16384,
) -> dict:
    """Evaluate propagator metrics on up to max_events from test.h5."""
    model.eval()
    with h5py.File(h5_path, "r") as f:
        offs = np.asarray(f["track_offsets"][:], dtype=np.int64)
        n_evt = min(len(offs) - 1, max_events) if max_events > 0 else len(offs) - 1
        t_end = int(offs[n_evt])
        data = read_prop_chunk(f, 0, t_end)

    n = len(data["ocyl7"])
    dist_all = np.empty((n, N_SURFACES), dtype=np.float32)
    valid_all = (data["prop_valid"] == 1)
    preach_all = np.empty((n, N_SURFACES), dtype=np.float32)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        trk = torch.from_numpy(data["ocyl7"][s:e]).to(device)
        out = model(trk)
        dx = out["x"].cpu().numpy() - data["prop_x"][s:e]
        dy = out["y"].cpu().numpy() - data["prop_y"][s:e]
        dz = out["z"].cpu().numpy() - data["prop_z"][s:e]
        dist_all[s:e] = np.sqrt(dx * dx + dy * dy + dz * dz)
        preach_all[s:e] = out["p_reach"].cpu().numpy()

    pt = np.hypot(data["ocyl7"][:, 3], data["ocyl7"][:, 4])
    abs_eta = np.abs(np.arcsinh(data["ocyl7"][:, 5] / np.maximum(pt, 1e-4)))
    is_truth = data["is_matched_muon"] == 1

    def reg(mask_t: np.ndarray, surf_slice=slice(None)) -> dict:
        v = valid_all[mask_t, surf_slice]
        d = dist_all[mask_t, surf_slice][v]
        if len(d) == 0:
            return {"n": 0}
        return {
            "n": int(len(d)),
            "med_d2d_cm": float(np.median(d)),
            "p90_d2d_cm": float(np.percentile(d, 90)),
            "mean_d2d_cm": float(np.mean(d)),
        }

    regimes = {
        "all_valid": reg(np.ones(n, dtype=bool)),
        "barrel_MB1_4": reg(np.ones(n, dtype=bool), slice(0, N_BARREL)),
        "endcap_ME0_4": reg(np.ones(n, dtype=bool), slice(N_BARREL, N_SURFACES)),
        "overlap_eta08_16": reg((abs_eta >= 0.8) & (abs_eta <= 1.6)),
        "high_pt_gt10": reg(pt > 10.0),
        "truth_muons": reg(is_truth),
    }
    mono_b = float((np.diff(preach_all[:, :N_BARREL], axis=1) > 1e-4).any(axis=1).mean())
    mono_e = float((np.diff(preach_all[:, N_BARREL:], axis=1) > 1e-4).any(axis=1).mean())

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cpu_m = copy.deepcopy(model).cpu().eval()
        dummy = torch.randn(1350, 7)
        dummy[:, 0] = dummy[:, 0].abs() * 30.0 + 40.0
        dummy[:, 3] = dummy[:, 3].abs() * 10.0 + 2.0
        dummy[:, 6] = 1.0
        for _ in range(3):
            cpu_m(dummy)
        t_cpu = time.perf_counter()
        for _ in range(20):
            cpu_m(dummy)
        prop_cpu_ms = (time.perf_counter() - t_cpu) * 1000.0 / 20.0
    finally:
        torch.set_num_threads(prev_threads)

    return {
        "eval_events": int(n_evt),
        "eval_tracks": int(n),
        "params": int(sum(p.numel() for p in model.parameters())),
        "prop_cpu_ms_1thread_1350trk": round(prop_cpu_ms, 2),
        "mean_reach_acc": float(((preach_all >= 0.5) == valid_all).mean()),
        "mono_violation_barrel": mono_b,
        "mono_violation_endcap": mono_e,
        "regimes": regimes,
    }


def train_propagator_chunked(
    arch: str,
    model_kwargs: dict,
    train_h5: Path,
    val_h5: Path,
    test_h5: Path,
    ckpt_path: Path,
    epochs: int,
    batch_size: int,
    chunk_events: int,
    lr: float,
    weight_decay: float,
    stratify_power: float,
    loss_weights: dict[str, float],
    device: torch.device,
    seed: int = 42,
) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_propagator(arch, **model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Stage 1 Propagator: {arch} {model_kwargs} ({n_params:,} params) ===", flush=True)

    strat_table = compute_global_strat_table(train_h5, power=stratify_power)
    with h5py.File(train_h5, "r") as f:
        train_offs = np.asarray(f["track_offsets"][:], dtype=np.int64)
        n_train_evts = len(train_offs) - 1
    chunks = [(s, min(s + chunk_events, n_train_evts)) for s in range(0, n_train_evts, chunk_events)]
    print(
        f"  train={n_train_evts:,} evts ({int(train_offs[-1]):,} tracks) in {len(chunks)} chunks of {chunk_events} evts",
        flush=True,
    )

    with h5py.File(val_h5, "r") as vf:
        v_offs = np.asarray(vf["track_offsets"][:], dtype=np.int64)
        v_evts = min(len(v_offs) - 1, 4000)
        val_raw = read_prop_chunk(vf, 0, int(v_offs[v_evts]), include_labels=False)
    v_n = len(val_raw["ocyl7"])
    v_stride = max(1, v_n // 300_000)
    v_idx = np.arange(0, v_n, v_stride)
    val_sub = {k: np.ascontiguousarray(v[v_idx]) for k, v in val_raw.items()}
    del val_raw
    print(f"  val subset: {len(v_idx):,} tracks from {v_evts} events", flush=True)

    val_batches: list[tuple[torch.Tensor, dict[str, torch.Tensor]]] = []
    with torch.no_grad():
        for vs in range(0, len(val_sub["ocyl7"]), 16384):
            ve = min(vs + 16384, len(val_sub["ocyl7"]))
            v_trk = torch.from_numpy(val_sub["ocyl7"][vs:ve])
            v_tgt = encode_prop_targets(
                v_trk,
                torch.from_numpy(val_sub["prop_valid"][vs:ve]),
                torch.from_numpy(val_sub["prop_x"][vs:ve]),
                torch.from_numpy(val_sub["prop_y"][vs:ve]),
                torch.from_numpy(val_sub["prop_z"][vs:ve]),
                torch.from_numpy(val_sub["prop_px"][vs:ve]),
                torch.from_numpy(val_sub["prop_py"][vs:ve]),
                torch.from_numpy(val_sub["prop_pz"][vs:ve]),
                torch.from_numpy(val_sub["prop_err_x"][vs:ve]),
                torch.from_numpy(val_sub["prop_err_y"][vs:ve]),
                torch.from_numpy(val_sub["prop_cov_xy"][vs:ve]),
            )
            val_batches.append((v_trk, v_tgt))
    del val_sub

    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda")
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_val = float("inf")
    best_ep = 0
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    prop_keys = (
        "ocyl7", "prop_valid", "prop_x", "prop_y", "prop_z",
        "prop_px", "prop_py", "prop_pz", "prop_err_x", "prop_err_y", "prop_cov_xy",
    )
    block_sz = 1024
    blocks_per_sub = 512

    def _load_chunk(ci: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        ev0, ev1 = chunks[ci]
        t0, t1 = int(train_offs[ev0]), int(train_offs[ev1])
        with h5py.File(train_h5, "r") as tf:
            cd = read_prop_chunk(tf, t0, t1, include_labels=False)
        cw = lookup_strat_weights(cd["ocyl7"], strat_table)
        return cd, cw

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        ep_loss_t = torch.zeros((), device=device)
        ep_pos_t = torch.zeros((), device=device)
        n_steps = 0

        chunk_order = np.random.permutation(len(chunks))
        with ThreadPoolExecutor(max_workers=1) as io_pool:
            next_fut = io_pool.submit(_load_chunk, int(chunk_order[0]))
            for ci_pos in range(len(chunk_order)):
                cdata, cweights = next_fut.result()
                if ci_pos + 1 < len(chunk_order):
                    next_fut = io_pool.submit(_load_chunk, int(chunk_order[ci_pos + 1]))

                cdata["sw"] = cweights
                all_keys = (*prop_keys, "sw")
                n_c = len(cweights)

                if n_c >= block_sz:
                    n_blocks = n_c // block_sz
                    n_main = n_blocks * block_sz
                    rem = n_c - n_main
                    bperm = np.random.permutation(n_blocks)
                    sub_groups = [bperm[g : g + blocks_per_sub] for g in range(0, n_blocks, blocks_per_sub)]
                else:
                    n_main = 0
                    rem = n_c
                    sub_groups = [None]

                for gi, grp in enumerate(sub_groups):
                    is_last = gi == len(sub_groups) - 1
                    sub_g: dict[str, torch.Tensor] = {}
                    for k in all_keys:
                        arr = cdata[k]
                        if grp is None:
                            part = arr
                        else:
                            part = arr[:n_main].reshape(n_blocks, block_sz, *arr.shape[1:])[grp].reshape(-1, *arr.shape[1:])
                            if is_last and rem > 0:
                                part = np.concatenate([part, arr[n_main:]], axis=0)
                        sub_g[k] = torch.from_numpy(part).to(device, non_blocking=True)

                    n_sub = sub_g["sw"].shape[0]
                    perm_g = torch.randperm(n_sub, device=device)
                    for s in range(0, n_sub, batch_size):
                        idx = perm_g[s : s + batch_size]
                        if idx.shape[0] < 256:
                            continue
                        trk = sub_g["ocyl7"][idx]
                        sw = sub_g["sw"][idx]
                        tgt = encode_prop_targets(
                            trk,
                            sub_g["prop_valid"][idx],
                            sub_g["prop_x"][idx],
                            sub_g["prop_y"][idx],
                            sub_g["prop_z"][idx],
                            sub_g["prop_px"][idx],
                            sub_g["prop_py"][idx],
                            sub_g["prop_pz"][idx],
                            sub_g["prop_err_x"][idx],
                            sub_g["prop_err_y"][idx],
                            sub_g["prop_cov_xy"][idx],
                        )
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                            out = model(trk, include_cartesian=False)
                        out_fp32 = {k: (v.float() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
                        loss, pos_cm = propagator_loss(out_fp32, tgt, sw, **loss_weights)
                        if use_bf16 or device.type != "cuda":
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                            opt.step()
                        else:
                            scaler.scale(loss).backward()
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                            scaler.step(opt)
                            scaler.update()

                        ep_loss_t += loss.detach()
                        ep_pos_t += pos_cm
                        n_steps += 1
                    del sub_g
                del cdata, cweights

        sched.step()

        model.eval()
        v_loss_t = torch.zeros((), device=device)
        v_pos_t = torch.zeros((), device=device)
        with torch.no_grad():
            for v_trk_cpu, v_tgt_cpu in val_batches:
                trk = v_trk_cpu.to(device, non_blocking=True)
                sw = torch.ones(trk.shape[0], device=device)
                tgt = {k: v.to(device, non_blocking=True) for k, v in v_tgt_cpu.items()}
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    out = model(trk, include_cartesian=False)
                out_fp32 = {k: (v.float() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
                vl, vp = propagator_loss(out_fp32, tgt, sw, **loss_weights)
                v_loss_t += vl.detach()
                v_pos_t += vp
        v_steps = max(len(val_batches), 1)
        v_loss = float(v_loss_t.item()) / v_steps
        v_pos = float(v_pos_t.item()) / v_steps
        ep_loss = float(ep_loss_t.item()) / max(n_steps, 1)
        ep_pos = float(ep_pos_t.item()) / max(n_steps, 1)

        if v_loss < best_val:
            best_val = v_loss
            best_ep = ep
            torch.save(
                {
                    "arch": arch,
                    "input_repr": getattr(model, "input_repr", "outer_cyl_alpha"),
                    "model_kwargs": model_kwargs,
                    "state_dict": model.state_dict(),
                    "val_loss": best_val,
                    "epoch": ep,
                },
                ckpt_path,
            )

        print(
            f"  [prop ep {ep:2d}/{epochs}] ({time.perf_counter()-t_ep:5.1f}s) | "
            f"train={ep_loss:.4f} ({ep_pos:.2f}cm) | "
            f"val={v_loss:.4f} ({v_pos:.2f}cm) | best={best_val:.4f} (ep {best_ep})",
            flush=True,
        )

    best = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best["state_dict"])
    metrics = evaluate_propagator_chunked(model, test_h5, device, max_events=5000)
    metrics["train_seconds"] = round(time.perf_counter() - t_all, 1)
    metrics["best_val_loss"] = round(best_val, 5)
    metrics["best_epoch"] = best_ep
    return model, metrics


# ---------------------------------------------------------------------------
# Stage 2: Zero-Cache Streaming DeepSets Arbitration Matcher
# ---------------------------------------------------------------------------
def _read_matcher_raw_chunk(
    h5_path: Path,
    ev0: int,
    ev1: int,
    *,
    oracle_prop: bool,
    include_labels: bool = True,
) -> dict:
    """Read raw track + segment arrays for events [ev0, ev1) from Flat CSR HDF5."""
    with h5py.File(h5_path, "r") as hf:
        trk_off = np.asarray(hf["track_offsets"][ev0 : ev1 + 1], dtype=np.int64)
        dt_off = np.asarray(hf["dt_seg_offsets"][ev0 : ev1 + 1], dtype=np.int64)
        csc_off = np.asarray(hf["csc_seg_offsets"][ev0 : ev1 + 1], dtype=np.int64)
        gem_off = np.asarray(hf["gem_seg_offsets"][ev0 : ev1 + 1], dtype=np.int64)
        t0, t1 = int(trk_off[0]), int(trk_off[-1])

        if oracle_prop:
            out: dict = read_prop_chunk(hf, t0, t1, include_labels=include_labels)
        else:
            out = {"ocyl7": load_track_outer_cyl_np(hf, t0, t1)}
            if include_labels:
                out["is_trk_muon"] = np.asarray(hf["track_is_trk_muon"][t0:t1], dtype=np.uint8)
                out["is_matched_muon"] = np.asarray(hf["track_is_matched_muon"][t0:t1], dtype=np.int8)

        out["trk_off"] = trk_off - t0
        for pref, off in (("dt_seg", dt_off), ("csc_seg", csc_off), ("gem_seg", gem_off)):
            a, b = int(off[0]), int(off[-1])
            out[f"{pref}_off"] = off - a
            if b > a:
                out[f"{pref}_pos"] = np.stack(
                    [hf[f"{pref}_pos_x"][a:b], hf[f"{pref}_pos_y"][a:b], hf[f"{pref}_pos_z"][a:b]], axis=-1
                ).astype(np.float32)
                out[f"{pref}_dir"] = np.stack(
                    [hf[f"{pref}_dir_x"][a:b], hf[f"{pref}_dir_y"][a:b], hf[f"{pref}_dir_z"][a:b]], axis=-1
                ).astype(np.float32)
            else:
                out[f"{pref}_pos"] = np.empty((0, 3), dtype=np.float32)
                out[f"{pref}_dir"] = np.empty((0, 3), dtype=np.float32)
    return out


@torch.no_grad()
def _build_matcher_chunk_tensors(
    raw: dict,
    prop_model: nn.Module | None,
    k_cand: int,
    device: torch.device,
    *,
    to_cpu: bool = False,
    sub_events: int = 250,
    prop_batch: int = 65536,
    compute_topk: bool = False,
) -> dict:
    """Build contiguous flat per-segment Top-K candidate tensors for an event chunk on GPU.

    Processes sub-chunks of `sub_events` (~350k tracks) so peak extraction VRAM stays < 1.5 GB.
    """
    trk_off = raw["trk_off"]
    dt_off, csc_off, gem_off = raw["dt_seg_off"], raw["csc_seg_off"], raw["gem_seg_off"]
    n_ev = len(trk_off) - 1
    n_trk_total = int(trk_off[-1])

    cf_list: list[torch.Tensor] = []
    ct_list: list[torch.Tensor] = []
    cok_list: list[torch.Tensor] = []
    ss_list: list[torch.Tensor] = []
    pr_list: list[torch.Tensor] = []
    tc_list: list[torch.Tensor] = []
    tk_list: list[np.ndarray] = []
    seg_off = np.zeros(n_ev + 1, dtype=np.int64)
    seg_acc = 0

    sub_bufs = (
        torch.zeros(4096, device=device, dtype=torch.long),
        torch.ones(4096, device=device, dtype=torch.long),
        torch.full((4096,), 2, device=device, dtype=torch.long),
    )
    need_keys = tuple(dict.fromkeys((*CYL_PROP_KEYS, *(TOPK_PROP_KEYS if compute_topk else ()))))

    for ev_s in range(0, n_ev, sub_events):
        ev_e = min(ev_s + sub_events, n_ev)
        t_s, t_e = int(trk_off[ev_s]), int(trk_off[ev_e])
        n_c = t_e - t_s
        if n_c == 0:
            for ev in range(ev_s, ev_e):
                seg_off[ev + 1] = seg_acc
            continue

        ocyl7_g = torch.from_numpy(raw["ocyl7"][t_s:t_e]).to(device, non_blocking=True)
        p_cache = {k: torch.empty((n_c, N_SURFACES), device=device, dtype=torch.float32) for k in need_keys}
        for bs in range(0, n_c, prop_batch):
            be = min(bs + prop_batch, n_c)
            trk_b = ocyl7_g[bs:be]
            if prop_model is not None:
                pout = prop_model(trk_b, include_cartesian=compute_topk)
            else:
                gs, ge = t_s + bs, t_s + be
                pout = build_oracle_prop_outputs(
                    trk_b,
                    torch.from_numpy(raw["prop_valid"][gs:ge]).to(device, non_blocking=True),
                    torch.from_numpy(raw["prop_x"][gs:ge]).to(device, non_blocking=True),
                    torch.from_numpy(raw["prop_y"][gs:ge]).to(device, non_blocking=True),
                    torch.from_numpy(raw["prop_z"][gs:ge]).to(device, non_blocking=True),
                    torch.from_numpy(raw["prop_px"][gs:ge]).to(device, non_blocking=True),
                    torch.from_numpy(raw["prop_py"][gs:ge]).to(device, non_blocking=True),
                    torch.from_numpy(raw["prop_pz"][gs:ge]).to(device, non_blocking=True),
                    torch.from_numpy(raw["prop_err_x"][gs:ge]).to(device, non_blocking=True),
                    torch.from_numpy(raw["prop_err_y"][gs:ge]).to(device, non_blocking=True),
                    torch.from_numpy(raw["prop_cov_xy"][gs:ge]).to(device, non_blocking=True),
                )
            for k in need_keys:
                p_cache[k][bs:be] = pout[k]

        trk_ctx_sub = compute_track_ctx(ocyl7_g).half()
        pr_sub = p_cache["p_reach"].half()
        pr_list.append(pr_sub.cpu() if to_cpu else pr_sub)
        tc_list.append(trk_ctx_sub.cpu() if to_cpu else trk_ctx_sub)

        d0, d1 = int(dt_off[ev_s]), int(dt_off[ev_e])
        c0, c1 = int(csc_off[ev_s]), int(csc_off[ev_e])
        g0, g1 = int(gem_off[ev_s]), int(gem_off[ev_e])
        dt_p = torch.from_numpy(raw["dt_seg_pos"][d0:d1]).to(device, non_blocking=True)
        dt_d = torch.from_numpy(raw["dt_seg_dir"][d0:d1]).to(device, non_blocking=True)
        csc_p = torch.from_numpy(raw["csc_seg_pos"][c0:c1]).to(device, non_blocking=True)
        csc_d = torch.from_numpy(raw["csc_seg_dir"][c0:c1]).to(device, non_blocking=True)
        gem_p = torch.from_numpy(raw["gem_seg_pos"][g0:g1]).to(device, non_blocking=True)
        gem_d = torch.from_numpy(raw["gem_seg_dir"][g0:g1]).to(device, non_blocking=True)

        tk_sub = torch.empty((n_c,), device=device, dtype=torch.float32) if compute_topk else None

        for ev in range(ev_s, ev_e):
            lt0, lt1 = int(trk_off[ev]) - t_s, int(trk_off[ev + 1]) - t_s
            if lt1 <= lt0:
                seg_off[ev + 1] = seg_acc
                continue
            ld0, ld1 = int(dt_off[ev]) - d0, int(dt_off[ev + 1]) - d0
            lc0, lc1 = int(csc_off[ev]) - c0, int(csc_off[ev + 1]) - c0
            lg0, lg1 = int(gem_off[ev]) - g0, int(gem_off[ev + 1]) - g0
            n_d, n_c_s, n_g = ld1 - ld0, lc1 - lc0, lg1 - lg0
            n_seg_ev = n_d + n_c_s + n_g

            if n_seg_ev > 0:
                pos_t = torch.cat([dt_p[ld0:ld1], csc_p[lc0:lc1], gem_p[lg0:lg1]], dim=0)
                dir_t = torch.cat([dt_d[ld0:ld1], csc_d[lc0:lc1], gem_d[lg0:lg1]], dim=0)
                if max(n_d, n_c_s, n_g) <= sub_bufs[0].shape[0]:
                    sub_t = torch.cat([sub_bufs[0][:n_d], sub_bufs[1][:n_c_s], sub_bufs[2][:n_g]], dim=0)
                else:
                    sub_t = torch.cat([
                        torch.zeros(n_d, device=device, dtype=torch.long),
                        torch.ones(n_c_s, device=device, dtype=torch.long),
                        torch.full((n_g,), 2, device=device, dtype=torch.long),
                    ])
                p_ev = {k: p_cache[k][lt0:lt1] for k in CYL_PROP_KEYS}
                cf, ct, cok, ssurf = build_seg_topk_candidates(p_ev, pos_t, dir_t, sub_t, k_cand=k_cand, pad_to_k=True)
                if to_cpu:
                    cf_list.append(cf.half().cpu())
                    ct_list.append(ct.to(torch.int32).cpu())
                    cok_list.append(cok.cpu())
                    ss_list.append(ssurf.to(torch.uint8).cpu())
                else:
                    cf_list.append(cf.half())
                    ct_list.append(ct.to(torch.int32))
                    cok_list.append(cok)
                    ss_list.append(ssurf.to(torch.uint8))
                seg_acc += n_seg_ev
                if tk_sub is not None:
                    p_tk = {k: p_cache[k][lt0:lt1] for k in TOPK_PROP_KEYS}
                    tk_sub[lt0:lt1] = score_topk_matcher(compute_pair_geometry(p_tk, pos_t, dir_t, sub_t))
            elif tk_sub is not None:
                tk_sub[lt0:lt1] = 0.0
            seg_off[ev + 1] = seg_acc

        if tk_sub is not None:
            tk_list.append(tk_sub.cpu().numpy())
        del ocyl7_g, p_cache, dt_p, dt_d, csc_p, csc_d, gem_p, gem_d

    dst = torch.device("cpu") if to_cpu else device
    out_d: dict = {
        "cand_feats": torch.cat(cf_list, dim=0) if cf_list else torch.empty((0, k_cand, PAIR_FEAT_DIM), device=dst, dtype=torch.float16),
        "cand_trk": torch.cat(ct_list, dim=0) if ct_list else torch.empty((0, k_cand), device=dst, dtype=torch.int32),
        "cand_ok": torch.cat(cok_list, dim=0) if cok_list else torch.empty((0, k_cand), device=dst, dtype=torch.bool),
        "seg_surf": torch.cat(ss_list, dim=0) if ss_list else torch.empty((0,), device=dst, dtype=torch.uint8),
        "trk_preach": torch.cat(pr_list, dim=0) if pr_list else torch.empty((0, N_SURFACES), device=dst, dtype=torch.float16),
        "trk_ctx": torch.cat(tc_list, dim=0) if tc_list else torch.empty((0, 2), device=dst, dtype=torch.float16),
        "seg_off": seg_off,
        "trk_off": trk_off,
        "n_events": n_ev,
        "n_tracks": n_trk_total,
    }
    if "is_trk_muon" in raw:
        y_t = torch.from_numpy(raw["is_trk_muon"])
        out_d["y"] = y_t if to_cpu else y_t.to(device, non_blocking=True)
    if compute_topk:
        out_d["topk"] = np.concatenate(tk_list, axis=0) if tk_list else np.empty((0,), dtype=np.float32)
    return out_d


def _assemble_event_batch(
    chunk: dict,
    ev_ids: np.ndarray | range,
    k_cand: int,
    device: torch.device,
    *,
    need_y: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """Slice & concatenate a mini-batch of events into one contiguous super-event batch on `device`."""
    seg_off = chunk["seg_off"]
    trk_off = chunk["trk_off"]
    c_feats, c_trk, c_ok, c_surf = chunk["cand_feats"], chunk["cand_trk"], chunk["cand_ok"], chunk["seg_surf"]
    c_pr, c_tc = chunk["trk_preach"], chunk["trk_ctx"]
    c_y = chunk.get("y") if need_y else None

    cf_l, ct_l, cok_l, ss_l, pr_l, tc_l, y_l = [], [], [], [], [], [], []
    trk_acc = 0
    for ei in ev_ids:
        t0, t1 = int(trk_off[ei]), int(trk_off[ei + 1])
        if t1 <= t0:
            continue
        s0, s1 = int(seg_off[ei]), int(seg_off[ei + 1])
        if s1 > s0:
            cf_l.append(c_feats[s0:s1])
            ct_l.append(c_trk[s0:s1].to(torch.long) + trk_acc)
            cok_l.append(c_ok[s0:s1])
            ss_l.append(c_surf[s0:s1].to(torch.long))
        pr_l.append(c_pr[t0:t1])
        tc_l.append(c_tc[t0:t1])
        if c_y is not None:
            y_l.append(c_y[t0:t1])
        trk_acc += t1 - t0

    if trk_acc == 0:
        return None

    if cf_l:
        cf_b = torch.cat(cf_l, dim=0).to(device, dtype=torch.float32, non_blocking=True)
        ct_b = torch.cat(ct_l, dim=0).to(device, dtype=torch.long, non_blocking=True)
        cok_b = torch.cat(cok_l, dim=0).to(device, dtype=torch.bool, non_blocking=True)
        ss_b = torch.cat(ss_l, dim=0).to(device, dtype=torch.long, non_blocking=True)
    else:
        cf_b = torch.empty((0, k_cand, PAIR_FEAT_DIM), device=device, dtype=torch.float32)
        ct_b = torch.empty((0, k_cand), device=device, dtype=torch.long)
        cok_b = torch.empty((0, k_cand), device=device, dtype=torch.bool)
        ss_b = torch.empty((0,), device=device, dtype=torch.long)

    pr_b = torch.cat(pr_l, dim=0).to(device, dtype=torch.float32, non_blocking=True)
    tc_b = torch.cat(tc_l, dim=0).to(device, dtype=torch.float32, non_blocking=True)
    y_b = torch.cat(y_l, dim=0).to(device, dtype=torch.float32, non_blocking=True) if c_y is not None else None
    return cf_b, ct_b, cok_b, ss_b, pr_b, tc_b, y_b


@torch.no_grad()
def _score_cached_chunk(
    model: DeepSetsStationMatcher,
    chunk: dict,
    device: torch.device,
    batch_evs: int = 32,
) -> np.ndarray:
    """Predict sigmoid scores for all tracks in an extracted chunk dict (zero-copy contiguous slicing)."""
    model.eval()
    n_ev = chunk["n_events"]
    out = np.empty(chunk["n_tracks"], dtype=np.float32)
    trk_off = chunk["trk_off"]
    seg_off = chunk["seg_off"]
    c_feats, c_trk, c_ok, c_surf = chunk["cand_feats"], chunk["cand_trk"], chunk["cand_ok"], chunk["seg_surf"]
    c_pr, c_tc = chunk["trk_preach"], chunk["trk_ctx"]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    for s in range(0, n_ev, batch_evs):
        e = min(s + batch_evs, n_ev)
        t0, t1 = int(trk_off[s]), int(trk_off[e])
        if t1 <= t0:
            continue
        s0, s1 = int(seg_off[s]), int(seg_off[e])
        if s1 > s0:
            cf_b = c_feats[s0:s1].to(device, dtype=torch.float32, non_blocking=True)
            ct_b = c_trk[s0:s1].to(device, dtype=torch.long, non_blocking=True)
            ev_nseg = torch.from_numpy(np.diff(seg_off[s : e + 1])).to(device, non_blocking=True)
            ev_tbase = torch.from_numpy(trk_off[s:e] - t0).to(device, non_blocking=True)
            ct_b = ct_b + torch.repeat_interleave(ev_tbase, ev_nseg).unsqueeze(1)
            cok_b = c_ok[s0:s1].to(device, dtype=torch.bool, non_blocking=True)
            ss_b = c_surf[s0:s1].to(device, dtype=torch.long, non_blocking=True)
        else:
            cf_b = torch.empty((0, model.k_cand, PAIR_FEAT_DIM), device=device, dtype=torch.float32)
            ct_b = torch.empty((0, model.k_cand), device=device, dtype=torch.long)
            cok_b = torch.empty((0, model.k_cand), device=device, dtype=torch.bool)
            ss_b = torch.empty((0,), device=device, dtype=torch.long)
        pr_b = c_pr[t0:t1].to(device, dtype=torch.float32, non_blocking=True)
        tc_b = c_tc[t0:t1].to(device, dtype=torch.float32, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            logits = model(cf_b, ct_b, cok_b, ss_b, pr_b, tc_b, True)
        out[t0:t1] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


@torch.no_grad()
def predict_matcher_streaming(
    model: DeepSetsStationMatcher,
    prop_model: nn.Module | None,
    h5_path: Path,
    device: torch.device,
    *,
    chunk_events: int = 2000,
    batch_evs: int = 32,
    compute_topk: bool = False,
    split_name: str = "eval",
) -> dict[str, np.ndarray]:
    """Stream an entire split (val or test) through Propagator/Oracle + DeepSetsStationMatcher."""
    t0 = time.perf_counter()
    model.eval()
    if prop_model is not None:
        prop_model.eval()
    oracle_prop = prop_model is None

    with h5py.File(h5_path, "r") as hf:
        trk_off = np.asarray(hf["track_offsets"][:], dtype=np.int64)
    n_ev = len(trk_off) - 1
    n_trk = int(trk_off[-1])
    chunks = [(s, min(s + chunk_events, n_ev)) for s in range(0, n_ev, chunk_events)]

    scores = np.empty(n_trk, dtype=np.float32)
    targets = np.empty(n_trk, dtype=np.uint8)
    matched = np.empty(n_trk, dtype=np.int8)
    topk = np.empty(n_trk, dtype=np.float32) if compute_topk else None

    with ThreadPoolExecutor(max_workers=1) as io_pool:
        next_fut = io_pool.submit(
            _read_matcher_raw_chunk, h5_path, chunks[0][0], chunks[0][1],
            oracle_prop=oracle_prop, include_labels=True,
        )
        for ci, (ev0, ev1) in enumerate(chunks):
            raw = next_fut.result()
            if ci + 1 < len(chunks):
                next_fut = io_pool.submit(
                    _read_matcher_raw_chunk, h5_path, chunks[ci + 1][0], chunks[ci + 1][1],
                    oracle_prop=oracle_prop, include_labels=True,
                )
            t_s, t_e = int(trk_off[ev0]), int(trk_off[ev1])
            targets[t_s:t_e] = raw["is_trk_muon"]
            matched[t_s:t_e] = raw["is_matched_muon"]
            chunk_g = _build_matcher_chunk_tensors(
                raw, prop_model, model.k_cand, device, to_cpu=False, compute_topk=compute_topk,
            )
            scores[t_s:t_e] = _score_cached_chunk(model, chunk_g, device, batch_evs=batch_evs)
            if topk is not None:
                topk[t_s:t_e] = chunk_g["topk"]
            del raw, chunk_g
            if (ci + 1) % 10 == 0 or ci + 1 == len(chunks):
                print(
                    f"  [predict {split_name:4s}] {ev1:6,d}/{n_ev:,} evts ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    res = {"scores": scores, "target": targets, "matched": matched, "offsets": trk_off}
    if topk is not None:
        res["topk"] = topk
    return res


def compute_metrics_val_test(
    val_scores: np.ndarray,
    val_y: np.ndarray,
    test_scores: np.ndarray,
    test_y: np.ndarray,
    test_matched: np.ndarray,
) -> dict:
    """Calibrate thresholds strictly on val, evaluate AUROC + TNR@WP + TruthMu on test."""
    v_pos = val_scores[val_y == 1]
    t_pos = test_scores[test_y == 1]
    t_neg = test_scores[test_y == 0]
    t_truth_trk = test_scores[(test_matched == 1) & (test_y == 1)]

    edges = np.linspace(0.0, 1.0, 100_001, dtype=np.float64)
    hp, _ = np.histogram(t_pos, bins=edges)
    hn, _ = np.histogram(t_neg, bins=edges)
    tpr_c = np.r_[1.0, 1.0 - np.cumsum(hp) / max(hp.sum(), 1)]
    fpr_c = np.r_[1.0, 1.0 - np.cumsum(hn) / max(hn.sum(), 1)]
    auroc = float(-np.trapezoid(tpr_c, fpr_c))

    wps = {}
    for target_tpr, tag in [(0.95, "95"), (0.99, "99"), (0.995, "99.5"), (0.999, "99.9"), (0.9995, "99.95"), (0.9999, "99.99")]:
        thr = float(np.quantile(v_pos, 1.0 - target_tpr))
        wps[tag] = {
            "tpr_requested": target_tpr,
            "threshold": thr,
            "test_tpr": float(np.mean(t_pos >= thr)),
            "test_tnr": float(np.mean(t_neg < thr)),
            "test_truth_trk_eff": float(np.mean(t_truth_trk >= thr)) if len(t_truth_trk) else None,
        }
    return {
        "auroc": auroc,
        "n_test_pos": int(len(t_pos)),
        "n_test_neg": int(len(t_neg)),
        "working_points": wps,
    }


def train_one_matcher(
    preset: MatcherPreset,
    prop_model: nn.Module | None,
    train_h5: Path,
    val_h5: Path,
    test_h5: Path,
    out_ckpt: Path,
    device: torch.device,
    *,
    chunk_events: int = 2000,
    val_subset_events: int = 4000,
    compute_topk: bool = False,
    seed: int = 42,
) -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Train one `DeepSetsStationMatcher` via zero-cache GPU streaming + full val/test evaluation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    oracle_prop = prop_model is None
    if prop_model is not None:
        prop_model.eval()

    model_kwargs = {
        "k_cand": preset.k_cand,
        "emb_dim": preset.emb_dim,
        "hidden_dim": preset.hidden_dim,
        "dropout": preset.dropout,
        "use_station_mlp": preset.use_station_mlp,
    }
    matcher_type = "deepsets_station" if preset.use_station_mlp else "deepsets_max"
    model = DeepSetsStationMatcher(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n=== Stage 2 Matcher ({matcher_type}): {preset.name} (K={preset.k_cand}, D={preset.emb_dim}, "
        f"h={preset.hidden_dim}, {n_params:,} params, ep={preset.epochs}, batch_evs={preset.batch_evs}, lr={preset.lr}) ===",
        flush=True,
    )

    with h5py.File(train_h5, "r") as hf:
        n_train_ev = len(hf["track_offsets"]) - 1
    with h5py.File(val_h5, "r") as hf:
        n_val_ev = len(hf["track_offsets"]) - 1

    train_chunks = [(s, min(s + chunk_events, n_train_ev)) for s in range(0, n_train_ev, chunk_events)]
    v_ev_sub = min(n_val_ev, val_subset_events)
    print(
        f"  train={n_train_ev:,} evts in {len(train_chunks)} chunks of {chunk_events} evts | "
        f"per-epoch val subset={v_ev_sub:,} evts",
        flush=True,
    )

    # Pre-extract compact validation subset into CPU RAM once (~0.3-1.3 GB) for fast per-epoch checkpointing
    t_val_load = time.perf_counter()
    raw_vsub = _read_matcher_raw_chunk(val_h5, 0, v_ev_sub, oracle_prop=oracle_prop, include_labels=True)
    val_sub_y = raw_vsub["is_trk_muon"].copy()
    val_sub = _build_matcher_chunk_tensors(raw_vsub, prop_model, preset.k_cand, device, to_cpu=True)
    del raw_vsub
    print(
        f"  cached val subset: {val_sub['n_tracks']:,} tracks, {val_sub['cand_feats'].shape[0]:,} segs "
        f"({time.perf_counter() - t_val_load:.1f}s)",
        flush=True,
    )

    opt = torch.optim.AdamW(
        model.parameters(), lr=preset.lr, weight_decay=preset.weight_decay, fused=(device.type == "cuda")
    )
    steps_per_ep = sum((ev1 - ev0 + preset.batch_evs - 1) // preset.batch_evs for ev0, ev1 in train_chunks)
    total_steps = max(1, preset.epochs * steps_per_ep)
    warmup_steps = min(200, max(1, total_steps // 20))
    min_lr_ratio = 0.02

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_tnr999 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_ep = 0
    t0 = time.perf_counter()

    for ep in range(1, preset.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        ep_loss_t = torch.zeros((), device=device)
        n_steps = 0

        chunk_order = np.random.permutation(len(train_chunks))
        with ThreadPoolExecutor(max_workers=1) as io_pool:
            c0_ev0, c0_ev1 = train_chunks[int(chunk_order[0])]
            next_fut = io_pool.submit(
                _read_matcher_raw_chunk, train_h5, c0_ev0, c0_ev1,
                oracle_prop=oracle_prop, include_labels=True,
            )
            for ci_pos in range(len(chunk_order)):
                raw_c = next_fut.result()
                if ci_pos + 1 < len(chunk_order):
                    n_ev0, n_ev1 = train_chunks[int(chunk_order[ci_pos + 1])]
                    next_fut = io_pool.submit(
                        _read_matcher_raw_chunk, train_h5, n_ev0, n_ev1,
                        oracle_prop=oracle_prop, include_labels=True,
                    )

                chunk_g = _build_matcher_chunk_tensors(raw_c, prop_model, preset.k_cand, device, to_cpu=False)
                del raw_c

                ev_perm = np.random.permutation(chunk_g["n_events"])
                for s in range(0, len(ev_perm), preset.batch_evs):
                    batch = _assemble_event_batch(
                        chunk_g, ev_perm[s : s + preset.batch_evs], preset.k_cand, device, need_y=True
                    )
                    if batch is None:
                        continue
                    cf_b, ct_b, cok_b, ss_b, pr_b, tc_b, y_b = batch
                    assert y_b is not None

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                        logits = model(cf_b, ct_b, cok_b, ss_b, pr_b, tc_b, True)
                    bce = F.binary_cross_entropy_with_logits(logits.float(), y_b, reduction="none")
                    if preset.focal_gamma > 0.0:
                        p_t = torch.exp(-bce)
                        bce = ((1.0 - p_t) ** preset.focal_gamma) * bce
                    w = torch.where(y_b > 0.5, torch.full_like(y_b, preset.pos_weight), torch.ones_like(y_b))
                    loss = (bce * w).mean()

                    if use_bf16 or device.type != "cuda":
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    else:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        scaler.step(opt)
                        scaler.update()
                    sched.step()

                    ep_loss_t += loss.detach()
                    n_steps += 1
                del chunk_g

        # Fast per-epoch validation on cached val subset
        va_sub_sc = _score_cached_chunk(model, val_sub, device, batch_evs=preset.batch_evs)
        v_pos = va_sub_sc[val_sub_y == 1]
        v_neg = va_sub_sc[val_sub_y == 0]
        thr999 = float(np.quantile(v_pos, 0.001))
        tnr999 = float(np.mean(v_neg < thr999))
        thr995 = float(np.quantile(v_pos, 0.005))
        tnr995 = float(np.mean(v_neg < thr995))

        if tnr999 > best_tnr999:
            best_tnr999 = tnr999
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        ep_loss = float(ep_loss_t.item()) / max(n_steps, 1)
        print(
            f"  [matcher {preset.name} ep {ep:2d}/{preset.epochs}] ({time.perf_counter()-t_ep:5.1f}s) | "
            f"loss={ep_loss:.5f} | val_sub TNR@99.5%={100*tnr995:5.2f}% | "
            f"TNR@99.9%={100*tnr999:5.2f}% | best={100*best_tnr999:5.2f}% (ep {best_ep})",
            flush=True,
        )

    del val_sub, val_sub_y
    assert best_state is not None
    model.load_state_dict(best_state)
    train_seconds = round(time.perf_counter() - t0, 1)
    torch.save(
        {
            "matcher_type": matcher_type,
            "preset": asdict(preset),
            "model_kwargs": model_kwargs,
            "state_dict": best_state,
            "best_epoch": best_ep,
            "best_val_sub_tnr999": best_tnr999,
        },
        out_ckpt,
    )

    print(f"  [eval {preset.name}] Running full streaming inference on val & test...", flush=True)
    va_pred = predict_matcher_streaming(
        model, prop_model, val_h5, device,
        chunk_events=chunk_events, batch_evs=preset.batch_evs, compute_topk=compute_topk, split_name="val",
    )
    te_pred = predict_matcher_streaming(
        model, prop_model, test_h5, device,
        chunk_events=chunk_events, batch_evs=preset.batch_evs, compute_topk=compute_topk, split_name="test",
    )
    metrics = compute_metrics_val_test(
        va_pred["scores"], va_pred["target"], te_pred["scores"], te_pred["target"], te_pred["matched"]
    )
    metrics["matcher_type"] = matcher_type
    metrics["preset"] = asdict(preset)
    metrics["model_kwargs"] = model_kwargs
    metrics["params"] = n_params
    metrics["best_epoch"] = best_ep
    metrics["train_seconds"] = train_seconds

    wp995 = metrics["working_points"]["99.5"]
    wp999 = metrics["working_points"]["99.9"]
    wp9995 = metrics["working_points"]["99.95"]
    wp9999 = metrics["working_points"]["99.99"]
    print(
        f"  [DONE {preset.name}] ({train_seconds:5.1f}s) | AUROC={metrics['auroc']:.5f} | "
        f"TNR@99.5%={100*wp995['test_tnr']:5.2f}% | "
        f"TNR@99.9%={100*wp999['test_tnr']:5.2f}% (TPR={100*wp999['test_tpr']:.3f}%) | "
        f"TNR@99.95%={100*wp9995['test_tnr']:5.2f}% | TNR@99.99%={100*wp9999['test_tnr']:5.2f}%",
        flush=True,
    )
    return metrics, va_pred, te_pred


def write_csr_predictions(
    out_h5: Path,
    scores: np.ndarray,
    offsets: np.ndarray,
    source_h5: Path,
    model_tag: str,
) -> None:
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_h5.with_suffix(".partial.h5")
    with h5py.File(tmp, "w") as f:
        f.attrs["format"] = "flat_csr_scores_v1"
        f.attrs["source_h5"] = str(source_h5.resolve())
        f.attrs["precision"] = "float32"
        f.attrs["model_tag"] = model_tag
        chunk_len = max(1, min(65536, len(scores)))
        f.create_dataset("score", data=scores.astype(np.float32, copy=False), chunks=(chunk_len,), compression="lzf", shuffle=True)
        f.create_dataset("score_offsets", data=offsets.astype(np.int64, copy=False))
    tmp.replace(out_h5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-name", required=True, help="Unique run name (e.g. prop-oracle-match-arb-mlp-64)")
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory with train.h5, val.h5, test.h5 (Flat CSR)")
    ap.add_argument("--out-model-dir", type=Path, required=True, help="Stage 04 output root for this run")
    ap.add_argument("--out-pred-dir", type=Path, default=None, help="Stage 05 output root (if set, saves val/test scores)")
    ap.add_argument("--out-onnx-dir", type=Path, default=None, help="Stage 07 output root (if set, exports ONNX)")
    ap.add_argument("--eval-tag", default="phase2-mc", help="Subdir tag under Stage 05 predictions")
    ap.add_argument("--scratch-dir", type=Path, default=Path("/tmp/prop_sweep_cache"))

    # Stage 1 Propagator HPs
    ap.add_argument("--arch", default="resmlp", choices=("resmlp",))
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--num-blocks", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--prop-epochs", type=int, default=12)
    ap.add_argument("--prop-batch-size", type=int, default=16384)
    ap.add_argument("--prop-chunk-events", type=int, default=8000)
    ap.add_argument("--prop-lr", type=float, default=2e-3)
    ap.add_argument("--prop-wd", type=float, default=1e-4)
    ap.add_argument("--stratify-power", type=float, default=0.5)
    ap.add_argument("--w-pos", type=float, default=0.15)
    ap.add_argument("--w-dir", type=float, default=15.0)
    ap.add_argument("--w-err", type=float, default=1.5)
    ap.add_argument("--resume-prop", type=Path, default=None, help="Skip Stage 1 and load existing propagator.pt")
    ap.add_argument("--prop-only", action="store_true", help="Train & evaluate Stage 1 Propagator only (skip Stage 2/05/07)")
    ap.add_argument("--oracle-prop", action="store_true", help="Skip Stage 1 and use CMSSW true prop_* for Stage 2")

    # Stage 2 DeepSets Matcher HPs
    ap.add_argument("--matcher-config", type=Path, default=None, help="YAML file containing `matchers:` preset list")
    ap.add_argument("--matcher-presets", nargs="+", default=None, help="Subset of preset names")
    ap.add_argument("--matcher-chunk-events", type=int, default=2000, help="Events per streaming GPU chunk in Stage 2")
    ap.add_argument("--matcher-val-events", type=int, default=4000, help="Val events cached for per-epoch selection")
    ap.add_argument("--matcher-epochs-scale", type=float, default=1.0, help="Multiply preset epochs (e.g. 0.25 for smoke test)")
    ap.add_argument("--also-export", nargs="*", default=[], help="Extra matcher names to export to Stage 05/07 alongside winners")
    ap.add_argument("--export-topk", action="store_true", help="Also evaluate and export Top-K baseline")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.prop_only and args.oracle_prop:
        raise SystemExit("Cannot combine --prop-only with --oracle-prop.")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    train_h5 = args.data_dir / "train.h5"
    val_h5 = args.data_dir / "val.h5"
    test_h5 = args.data_dir / "test.h5"

    args.out_model_dir.mkdir(parents=True, exist_ok=True)
    prop_ckpt = args.out_model_dir / "propagator.pt"

    model_kwargs = {"hidden_dim": args.hidden_dim, "num_blocks": args.num_blocks, "dropout": args.dropout}

    # --- Stage 1 ---
    if args.oracle_prop:
        prop_model = None
        prop_metrics: dict = {"mode": "oracle_cmssw_true"}
        print(f"\n=== Stage 1 Skipped (Oracle CMSSW True Propagator) -> {args.run_name} ===", flush=True)
    elif args.resume_prop is not None:
        import shutil
        raw = torch.load(args.resume_prop, map_location=device, weights_only=True)
        model_kwargs = raw.get("model_kwargs", model_kwargs)
        prop_model = build_propagator(args.arch, **model_kwargs).to(device)
        prop_model.load_state_dict(raw["state_dict"])
        if args.resume_prop.resolve() != prop_ckpt.resolve():
            shutil.copy2(args.resume_prop, prop_ckpt)
        prop_metrics = evaluate_propagator_chunked(prop_model, test_h5, device, max_events=5000)
    else:
        loss_weights = {"w_reach": 2.0, "w_pos": args.w_pos, "w_dir": args.w_dir, "w_err": args.w_err}
        prop_model, prop_metrics = train_propagator_chunked(
            arch=args.arch,
            model_kwargs=model_kwargs,
            train_h5=train_h5,
            val_h5=val_h5,
            test_h5=test_h5,
            ckpt_path=prop_ckpt,
            epochs=args.prop_epochs,
            batch_size=args.prop_batch_size,
            chunk_events=args.prop_chunk_events,
            lr=args.prop_lr,
            weight_decay=args.prop_wd,
            stratify_power=args.stratify_power,
            loss_weights=loss_weights,
            device=device,
            seed=args.seed,
        )

    if args.prop_only:
        summary = {
            "run_name": args.run_name,
            "arch": args.arch,
            "model_kwargs": model_kwargs,
            "propagator": prop_metrics,
        }
        (args.out_model_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        tm_med = prop_metrics["regimes"]["truth_muons"].get("med_d2d_cm", float("nan"))
        all_med = prop_metrics["regimes"]["all_valid"].get("med_d2d_cm", float("nan"))
        print(
            f"\nDONE (prop-only) {args.run_name}! truth_muon_med={tm_med:.3f} cm, "
            f"all_valid_med={all_med:.3f} cm, reach_acc={100*prop_metrics['mean_reach_acc']:.3f}%",
            flush=True,
        )
        return 0

    # --- Stage 2: DeepSets Arbitration Matcher(s) ---
    if args.matcher_config is not None:
        import yaml
        raw_cfg = yaml.safe_load(args.matcher_config.read_text()) or {}
        presets = [
            MatcherPreset(
                name=str(m["name"]),
                k_cand=int(m.get("k_cand", m["hidden_dim"])),
                emb_dim=int(m.get("emb_dim", m["hidden_dim"])),
                hidden_dim=int(m["hidden_dim"]),
                dropout=float(m.get("dropout", 0.0)),
                pos_weight=float(m.get("pos_weight", 50.0)),
                focal_gamma=float(m.get("focal_gamma", 2.0)),
                lr=float(m.get("lr", 2.0e-3)),
                epochs=int(m.get("epochs", 8)),
                batch_evs=int(m.get("batch_evs", 32)),
                weight_decay=float(m.get("weight_decay", 1e-4)),
                use_station_mlp=bool(m.get("use_station_mlp", False)),
            )
            for m in raw_cfg["matchers"]
        ]
    else:
        presets = DEFAULT_MATCHER_PRESETS
    if args.matcher_presets:
        wanted = set(args.matcher_presets)
        presets = [p for p in presets if p.name in wanted]
    if not presets:
        raise SystemExit("No Stage 2 matcher presets selected.")
    if args.matcher_epochs_scale != 1.0:
        presets = [
            MatcherPreset(
                p.name, p.k_cand, p.emb_dim, p.hidden_dim, p.dropout,
                p.pos_weight, p.focal_gamma, p.lr,
                max(1, int(round(p.epochs * args.matcher_epochs_scale))),
                p.batch_evs, p.weight_decay, p.use_station_mlp,
            )
            for p in presets
        ]

    matcher_results: dict[str, dict] = {}
    best_name: str | None = None
    best_tnr999 = -1.0
    best_scores: tuple[np.ndarray, np.ndarray] | None = None
    best_tail_name: str | None = None
    best_tnr9999 = -1.0
    best_tail_scores: tuple[np.ndarray, np.ndarray] | None = None
    extra_wanted = set(args.also_export or [])
    extra_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    va_off: np.ndarray | None = None
    te_off: np.ndarray | None = None
    topk_bundle: tuple[np.ndarray, np.ndarray, dict] | None = None

    for pi, p in enumerate(presets):
        m_ckpt = args.out_model_dir / f"matcher_{p.name}.pt"
        want_tk = args.export_topk and (pi == 0)
        m_metrics, va_pred, te_pred = train_one_matcher(
            p, prop_model, train_h5, val_h5, test_h5, m_ckpt, device,
            chunk_events=args.matcher_chunk_events,
            val_subset_events=args.matcher_val_events,
            compute_topk=want_tk,
            seed=args.seed,
        )
        va_off, te_off = va_pred["offsets"], te_pred["offsets"]
        va_sc, te_sc = va_pred["scores"], te_pred["scores"]
        matcher_results[p.name] = m_metrics

        if want_tk:
            tk_metrics = compute_metrics_val_test(
                va_pred["topk"], va_pred["target"], te_pred["topk"], te_pred["target"], te_pred["matched"]
            )
            matcher_results["topk_2d"] = tk_metrics
            topk_bundle = (va_pred["topk"], te_pred["topk"], tk_metrics)

        if p.name in extra_wanted:
            extra_scores[p.name] = (va_sc, te_sc)
        t999 = m_metrics["working_points"]["99.9"]["test_tnr"]
        t9999 = m_metrics["working_points"]["99.99"]["test_tnr"]
        if t999 > best_tnr999:
            best_tnr999 = t999
            best_name = p.name
            best_scores = (va_sc, te_sc)
        if t9999 > best_tnr9999:
            best_tnr9999 = t9999
            best_tail_name = p.name
            best_tail_scores = (va_sc, te_sc)

    assert va_off is not None and te_off is not None

    # --- Stage 05 predictions + Stage 07 ONNX export ---
    exports: dict[str, dict] = {}
    to_export: list[tuple[str, Path | None, tuple[np.ndarray, np.ndarray], dict]] = []
    seen_export: set[str] = set()
    if best_name and best_scores is not None:
        to_export.append((best_name, args.out_model_dir / f"matcher_{best_name}.pt", best_scores, matcher_results[best_name]))
        seen_export.add(best_name)
    if best_tail_name and best_tail_name not in seen_export and best_tail_scores is not None:
        to_export.append((best_tail_name, args.out_model_dir / f"matcher_{best_tail_name}.pt", best_tail_scores, matcher_results[best_tail_name]))
        seen_export.add(best_tail_name)
    for ename in args.also_export or []:
        if ename not in seen_export and ename in extra_scores:
            to_export.append((ename, args.out_model_dir / f"matcher_{ename}.pt", extra_scores[ename], matcher_results[ename]))
            seen_export.add(ename)
    if topk_bundle is not None:
        to_export.append(("topk2d", None, (topk_bundle[0], topk_bundle[1]), topk_bundle[2]))

    for m_name, m_ckpt, (va_sc, te_sc), m_res in to_export:
        if m_name != "topk2d" and (
            args.run_name.endswith(f"-match-{m_name}")
            or args.run_name.startswith(("pre-match-", "post-match-"))
        ):
            tag = args.run_name
        else:
            tag = f"{args.run_name}-match-{m_name}"
        if args.out_pred_dir is not None:
            pdir = args.out_pred_dir / tag
            write_csr_predictions(pdir / "val.h5", va_sc, va_off, val_h5, tag)
            write_csr_predictions(pdir / "test.h5", te_sc, te_off, test_h5, tag)
            print(f"  [stage 05] Saved predictions -> {pdir}", flush=True)
        if args.out_onnx_dir is not None and not args.oracle_prop:
            odir = args.out_onnx_dir / tag
            onnx_meta = export_and_verify(args.arch, prop_ckpt, m_ckpt, odir / "model.onnx")
            wp_payload = {
                "model_tag": tag,
                "working_points": [
                    m_res["working_points"][k] for k in ("95", "99", "99.5", "99.9", "99.95", "99.99")
                ],
            }
            (odir / "working_points.json").write_text(json.dumps(wp_payload, indent=2) + "\n")
            exports[tag] = onnx_meta

    summary = {
        "run_name": args.run_name,
        "arch": "oracle" if args.oracle_prop else args.arch,
        "model_kwargs": {} if args.oracle_prop else model_kwargs,
        "propagator": prop_metrics,
        "matchers": matcher_results,
        "best_matcher_999": best_name,
        "best_matcher_9999": best_tail_name,
        "onnx_exports": exports,
    }
    (args.out_model_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDONE {args.run_name}! Best@99.9%={best_name} ({100*best_tnr999:.2f}%), Best@99.99%={best_tail_name} ({100*best_tnr9999:.2f}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
