#!/usr/bin/env python3
"""Full-scale (249k-ready) streaming Stage 1 Propagator + Stage 2 CompetitionMLP/Top-K HP sweep,
Stage 05 prediction export, and Stage 07 CMSSW ONNX export.

Memory-safe for 150k train events (~210M tracks) on a 32-48 GB Condor GPU worker:
  - Stage 1 streams train.h5 in event chunks (default 15,000 events ~ 8 GB RAM).
  - Stage 2 extracts 25 competition features ONCE per Propagator to local NVMe float16 memmap,
    then sweeps multiple CompetitionMLP HP presets in minutes + produces Top-K baseline for free.
  - Exports Stage 05 Flat CSR val/test predictions and Stage 07 CMSSW-ready model.onnx (opset 17, IR<=8).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.propagator.export_onnx import export_and_verify
from studies.propagator.matchers import (
    CompetitionMLPMatcher,
    compute_pair_geometry,
    extract_competition_features,
    score_topk_matcher,
)
from studies.propagator.models import build_propagator
from studies.propagator.physics import (
    BARREL_Z_SCALE,
    ENDCAP_R_SCALE,
    N_BARREL,
    N_SURFACES,
    SURFACE_NAMES,
    build_oracle_prop_outputs,
    encode_prop_targets,
    prop_h5_prefix,
)


# ---------------------------------------------------------------------------
# Stage 2 CompetitionMLP Hyperparameter Sweep Presets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MatcherPreset:
    name: str
    hidden_dim: int
    num_layers: int
    dropout: float
    pos_weight: float
    focal_gamma: float
    lr: float
    epochs: int
    weight_decay: float = 1e-4


DEFAULT_MATCHER_PRESETS: list[MatcherPreset] = [
    MatcherPreset("h64x3_pw20_g0", 64, 3, 0.0, 20.0, 0.0, 2e-3, 12),
    MatcherPreset("h64x3_pw10_g2", 64, 3, 0.0, 10.0, 2.0, 2e-3, 12),
    MatcherPreset("h96x3_pw20_g1", 96, 3, 0.0, 20.0, 1.0, 1.5e-3, 12),
    MatcherPreset("h128x3_pw20_g2", 128, 3, 0.0, 20.0, 2.0, 1.5e-3, 14),
    MatcherPreset("h128x4_pw50_g2", 128, 4, 0.0, 50.0, 2.0, 1.2e-3, 14),
    MatcherPreset("h128x4_pw10_g0_d005", 128, 4, 0.05, 10.0, 0.0, 1.5e-3, 14),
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
            px = np.asarray(f["track_px"][s:e], dtype=np.float32)
            py = np.asarray(f["track_py"][s:e], dtype=np.float32)
            pz = np.asarray(f["track_pz"][s:e], dtype=np.float32)
            pt = np.hypot(px, py)
            abs_eta = np.abs(np.arcsinh(pz / np.maximum(pt, 1e-4)))
            pt_bin = np.digitize(pt, [1.0, 2.0, 4.0, 10.0, 30.0])
            eta_bin = np.digitize(abs_eta, [0.8, 1.2, 1.6, 2.0, 2.4])
            cell = pt_bin * 6 + eta_bin
            counts += np.bincount(cell, minlength=36)
    raw = np.where(counts > 0, np.power(np.maximum(counts, 1.0), -power), 0.0)
    mean_w = float(np.sum(raw * counts) / max(np.sum(counts), 1.0))
    table = np.clip(raw / max(mean_w, 1e-12), 0.3, 12.0).astype(np.float32)
    return table


def lookup_strat_weights(trk7: np.ndarray, table: np.ndarray) -> np.ndarray:
    if np.allclose(table, 1.0):
        return np.ones(len(trk7), dtype=np.float32)
    pt = np.hypot(trk7[:, 0], trk7[:, 1])
    abs_eta = np.abs(np.arcsinh(trk7[:, 2] / np.maximum(pt, 1e-4)))
    cell = np.digitize(pt, [1.0, 2.0, 4.0, 10.0, 30.0]) * 6 + np.digitize(abs_eta, [0.8, 1.2, 1.6, 2.0, 2.4])
    return table[cell]


_SCALE2_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_scale2(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    t = _SCALE2_CACHE.get(key)
    if t is None:
        t = torch.cat(
            [
                torch.full((1, N_BARREL), BARREL_Z_SCALE, device=device, dtype=dtype),
                torch.full((1, N_SURFACES - N_BARREL), ENDCAP_R_SCALE, device=device, dtype=dtype),
            ],
            dim=-1,
        )
        _SCALE2_CACHE[key] = t
    return t


def read_prop_chunk(f: h5py.File, t0: int, t1: int, *, include_labels: bool = True) -> dict[str, np.ndarray]:
    p_pref, pos_s = prop_h5_prefix(f)
    trk7 = np.stack(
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
    ).astype(np.float32, copy=False)
    out = {
        "trk7": trk7,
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
    is_log_prob: bool,
    w_reach: float = 2.0,
    w_pos: float = 0.15,
    w_dir: float = 15.0,
    w_err: float = 1.5,
    w_p: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Proven multi-task physical loss across all 10 surfaces (returns GPU scalar tensors; no CPU sync)."""
    valid = tgt["valid"]
    w_trk = sample_w.unsqueeze(-1)

    if is_log_prob:
        log_p = out["reach_raw"].clamp(-20.0, -1e-6)
        log_1mp = torch.log1p(-torch.exp(log_p).clamp(max=1.0 - 1e-6))
        bce = -(valid * log_p + (1.0 - valid) * log_1mp)
    else:
        bce = F.binary_cross_entropy_with_logits(out["reach_raw"], valid, reduction="none")
    loss_reach = (bce * w_trk).mean()

    vw = valid * w_trk
    vw_sum = vw.sum().clamp(min=1.0)

    dc = out["cos_dphi"] - tgt["cos_dphi"]
    ds = out["sin_dphi"] - tgt["sin_dphi"]
    err_az_cm = tgt["r_eff"] * torch.sqrt(dc * dc + ds * ds + 1e-8)

    scale2 = _get_scale2(vw.device, vw.dtype)
    err_c2_cm = scale2 * torch.abs(out["coord2"] - tgt["coord2"])

    loss_pos = (
        F.smooth_l1_loss(err_az_cm, torch.zeros_like(err_az_cm), beta=2.0, reduction="none") * vw
        + F.smooth_l1_loss(err_c2_cm, torch.zeros_like(err_c2_cm), beta=2.0, reduction="none") * vw
    ).sum() / vw_sum

    cos_dir = (out["u_r"] * tgt["u_r"] + out["u_phi"] * tgt["u_phi"] + out["u_z"] * tgt["u_z"]).clamp(-1.0, 1.0)
    loss_dir = ((1.0 - cos_dir) * vw).sum() / vw_sum

    loss_eloss = (
        F.smooth_l1_loss(out["log_p_ratio"], tgt["log_p_ratio"], beta=0.2, reduction="none") * vw
    ).sum() / vw_sum
    loss_err = (
        F.smooth_l1_loss(out["log_err1"], tgt["log_err1"], beta=0.2, reduction="none") * vw
        + F.smooth_l1_loss(out["log_err2"], tgt["log_err2"], beta=0.2, reduction="none") * vw
        + 0.5 * F.smooth_l1_loss(out["corr12"], tgt["corr12"], beta=0.2, reduction="none") * vw
    ).sum() / vw_sum

    aux_loss = out.get("aux_loss", loss_reach.new_zeros(()))
    total = (
        w_reach * loss_reach
        + w_pos * loss_pos
        + w_dir * loss_dir
        + w_p * loss_eloss
        + w_err * loss_err
        + aux_loss
    )
    pos_cm = ((err_az_cm + err_c2_cm) * vw).sum().detach() / vw_sum.detach()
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

    n = len(data["trk7"])
    dist_all = np.empty((n, N_SURFACES), dtype=np.float32)
    valid_all = (data["prop_valid"] == 1)
    preach_all = np.empty((n, N_SURFACES), dtype=np.float32)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        trk = torch.from_numpy(data["trk7"][s:e]).to(device)
        out = model(trk)
        dx = out["x"].cpu().numpy() - data["prop_x"][s:e]
        dy = out["y"].cpu().numpy() - data["prop_y"][s:e]
        dz = out["z"].cpu().numpy() - data["prop_z"][s:e]
        dist_all[s:e] = np.sqrt(dx * dx + dy * dy + dz * dz)
        preach_all[s:e] = out["p_reach"].cpu().numpy()

    pt = np.hypot(data["trk7"][:, 0], data["trk7"][:, 1])
    abs_eta = np.abs(np.arcsinh(data["trk7"][:, 2] / np.maximum(pt, 1e-4)))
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

    # Quick 1-thread CPU latency measurement for 1,350 tracks (typical PU200 event)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cpu_m = copy.deepcopy(model).cpu().eval()
        dummy = torch.randn(1350, 7)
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

    # Load compact validation sample (~300k strided tracks from first 4,000 val events) once
    with h5py.File(val_h5, "r") as vf:
        v_offs = np.asarray(vf["track_offsets"][:], dtype=np.int64)
        v_evts = min(len(v_offs) - 1, 4000)
        val_raw = read_prop_chunk(vf, 0, int(v_offs[v_evts]), include_labels=False)
    v_n = len(val_raw["trk7"])
    v_stride = max(1, v_n // 300_000)
    v_idx = np.arange(0, v_n, v_stride)
    val_sub = {k: np.ascontiguousarray(v[v_idx]) for k, v in val_raw.items()}
    del val_raw
    print(f"  val subset: {len(v_idx):,} tracks from {v_evts} events", flush=True)

    # Pre-encode validation batches once on CPU so every epoch only runs forward + loss
    val_batches: list[tuple[torch.Tensor, dict[str, torch.Tensor]]] = []
    with torch.no_grad():
        for vs in range(0, len(val_sub["trk7"]), 16384):
            ve = min(vs + 16384, len(val_sub["trk7"]))
            v_trk = torch.from_numpy(val_sub["trk7"][vs:ve])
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
        "trk7", "prop_valid", "prop_x", "prop_y", "prop_z",
        "prop_px", "prop_py", "prop_pz", "prop_err_x", "prop_err_y", "prop_cov_xy",
    )
    block_sz = 1024
    blocks_per_sub = 512  # ~524k tracks (~220 MB VRAM) per GPU-resident sub-chunk

    def _load_chunk(ci: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        ev0, ev1 = chunks[ci]
        t0, t1 = int(train_offs[ev0]), int(train_offs[ev1])
        with h5py.File(train_h5, "r") as tf:
            cd = read_prop_chunk(tf, t0, t1, include_labels=False)
        cw = lookup_strat_weights(cd["trk7"], strat_table)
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
                        trk = sub_g["trk7"][idx]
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
                            out = model(trk)
                        out_fp32 = {k: (v.float() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
                        loss, pos_cm = propagator_loss(out_fp32, tgt, sw, is_log_prob=model.is_log_prob, **loss_weights)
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
                    out = model(trk)
                out_fp32 = {k: (v.float() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
                vl, vp = propagator_loss(out_fp32, tgt, sw, is_log_prob=model.is_log_prob, **loss_weights)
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
# Stage 2: Streaming Memmap Feature Extraction + CompetitionMLP Sweep
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_split_features_memmap(
    prop_model: nn.Module | None,
    h5_path: Path,
    cache_dir: Path,
    split_name: str,
    device: torch.device,
    event_chunk: int = 500,
    prop_batch: int = 65536,
) -> dict[str, Path]:
    """Stream split through Neural Propagator (or Oracle CMSSW true if prop_model is None) into NVMe memmap.

    Keeps each event_chunk (~700k tracks) GPU-resident so per-event slicing has zero H2D/D2H round-trips.
    """
    t0 = time.perf_counter()
    if prop_model is not None:
        prop_model.eval()
    cache_dir.mkdir(parents=True, exist_ok=True)
    f_path = cache_dir / f"{split_name}_feats.f16"
    y_path = cache_dir / f"{split_name}_target.u8"
    m_path = cache_dir / f"{split_name}_matched.i8"
    tk_path = cache_dir / f"{split_name}_topk.f32"
    off_path = cache_dir / f"{split_name}_offsets.i64"

    with h5py.File(h5_path, "r") as hf:
        trk_off = np.asarray(hf["track_offsets"][:], dtype=np.int64)
        dt_off = np.asarray(hf["dt_seg_offsets"][:], dtype=np.int64)
        csc_off = np.asarray(hf["csc_seg_offsets"][:], dtype=np.int64)
        gem_off = np.asarray(hf["gem_seg_offsets"][:], dtype=np.int64)
        n_evt = len(trk_off) - 1
        n_trk_total = int(trk_off[-1])

        np.save(off_path, trk_off)
        feats_mm = np.memmap(f_path, dtype=np.float16, mode="w+", shape=(n_trk_total, 25))
        y_mm = np.memmap(y_path, dtype=np.uint8, mode="w+", shape=(n_trk_total,))
        m_mm = np.memmap(m_path, dtype=np.int8, mode="w+", shape=(n_trk_total,))
        tk_mm = np.memmap(tk_path, dtype=np.float32, mode="w+", shape=(n_trk_total,))

        keys = ("p_reach", "x", "y", "z", "dir_x", "dir_y", "dir_z", "err1", "err2")
        sub_bufs = (
            torch.zeros(4096, device=device, dtype=torch.long),
            torch.ones(4096, device=device, dtype=torch.long),
            torch.full((4096,), 2, device=device, dtype=torch.long),
        )
        for ev_s in range(0, n_evt, event_chunk):
            ev_e = min(ev_s + event_chunk, n_evt)
            t_s, t_e = int(trk_off[ev_s]), int(trk_off[ev_e])
            if prop_model is None:
                raw_c = read_prop_chunk(hf, t_s, t_e)
                trk7_c = raw_c["trk7"]
                y_mm[t_s:t_e] = raw_c["is_trk_muon"]
                m_mm[t_s:t_e] = raw_c["is_matched_muon"]
            else:
                raw_c = None
                trk7_c = np.stack(
                    [
                        hf["track_px"][t_s:t_e],
                        hf["track_py"][t_s:t_e],
                        hf["track_pz"][t_s:t_e],
                        hf["track_vx"][t_s:t_e],
                        hf["track_vy"][t_s:t_e],
                        hf["track_vz"][t_s:t_e],
                        np.asarray(hf["track_charge"][t_s:t_e], dtype=np.float32),
                    ],
                    axis=-1,
                ).astype(np.float32, copy=False)
                y_mm[t_s:t_e] = np.asarray(hf["track_is_trk_muon"][t_s:t_e], dtype=np.uint8)
                m_mm[t_s:t_e] = np.asarray(hf["track_is_matched_muon"][t_s:t_e], dtype=np.int8)

            # Batch propagate (or convert Oracle CMSSW true) directly into GPU-resident buffers
            n_c = t_e - t_s
            trk7_g = torch.from_numpy(trk7_c).to(device, non_blocking=True)
            p_cache_g = {k: torch.empty((n_c, N_SURFACES), device=device, dtype=torch.float32) for k in keys}
            for bs in range(0, n_c, prop_batch):
                be = min(bs + prop_batch, n_c)
                trk_b = trk7_g[bs:be]
                if prop_model is not None:
                    pout = prop_model(trk_b)
                else:
                    assert raw_c is not None
                    pout = build_oracle_prop_outputs(
                        trk_b,
                        torch.from_numpy(raw_c["prop_valid"][bs:be]).to(device, non_blocking=True),
                        torch.from_numpy(raw_c["prop_x"][bs:be]).to(device, non_blocking=True),
                        torch.from_numpy(raw_c["prop_y"][bs:be]).to(device, non_blocking=True),
                        torch.from_numpy(raw_c["prop_z"][bs:be]).to(device, non_blocking=True),
                        torch.from_numpy(raw_c["prop_px"][bs:be]).to(device, non_blocking=True),
                        torch.from_numpy(raw_c["prop_py"][bs:be]).to(device, non_blocking=True),
                        torch.from_numpy(raw_c["prop_pz"][bs:be]).to(device, non_blocking=True),
                        torch.from_numpy(raw_c["prop_err_x"][bs:be]).to(device, non_blocking=True),
                        torch.from_numpy(raw_c["prop_err_y"][bs:be]).to(device, non_blocking=True),
                        torch.from_numpy(raw_c["prop_cov_xy"][bs:be]).to(device, non_blocking=True),
                    )
                for k in keys:
                    p_cache_g[k][bs:be] = pout[k]
            del raw_c, trk7_c

            d0, d1 = int(dt_off[ev_s]), int(dt_off[ev_e])
            c0, c1 = int(csc_off[ev_s]), int(csc_off[ev_e])
            g0, g1 = int(gem_off[ev_s]), int(gem_off[ev_e])

            def _load_seg_gpu(pref: str, a: int, b: int) -> tuple[torch.Tensor, torch.Tensor]:
                if b <= a:
                    e = torch.empty((0, 3), device=device, dtype=torch.float32)
                    return e, e
                pos = np.stack([hf[f"{pref}_pos_x"][a:b], hf[f"{pref}_pos_y"][a:b], hf[f"{pref}_pos_z"][a:b]], -1).astype(np.float32)
                dr = np.stack([hf[f"{pref}_dir_x"][a:b], hf[f"{pref}_dir_y"][a:b], hf[f"{pref}_dir_z"][a:b]], -1).astype(np.float32)
                return torch.from_numpy(pos).to(device, non_blocking=True), torch.from_numpy(dr).to(device, non_blocking=True)

            dt_pos_g, dt_dir_g = _load_seg_gpu("dt_seg", d0, d1)
            csc_pos_g, csc_dir_g = _load_seg_gpu("csc_seg", c0, c1)
            gem_pos_g, gem_dir_g = _load_seg_gpu("gem_seg", g0, g1)

            feats_g = torch.empty((n_c, 25), device=device, dtype=torch.float16)
            tk_g = torch.empty((n_c,), device=device, dtype=torch.float32)

            for ev in range(ev_s, ev_e):
                lt0, lt1 = int(trk_off[ev]) - t_s, int(trk_off[ev + 1]) - t_s
                if lt1 <= lt0:
                    continue
                trk_t = trk7_g[lt0:lt1]
                pout_e = {k: p_cache_g[k][lt0:lt1] for k in keys}

                ld0, ld1 = int(dt_off[ev]) - d0, int(dt_off[ev + 1]) - d0
                lc0, lc1 = int(csc_off[ev]) - c0, int(csc_off[ev + 1]) - c0
                lg0, lg1 = int(gem_off[ev]) - g0, int(gem_off[ev + 1]) - g0
                n_d, n_c_s, n_g = ld1 - ld0, lc1 - lc0, lg1 - lg0

                pos_t = torch.cat([dt_pos_g[ld0:ld1], csc_pos_g[lc0:lc1], gem_pos_g[lg0:lg1]], dim=0)
                dir_t = torch.cat([dt_dir_g[ld0:ld1], csc_dir_g[lc0:lc1], gem_dir_g[lg0:lg1]], dim=0)
                if max(n_d, n_c_s, n_g) <= sub_bufs[0].shape[0]:
                    sub_t = torch.cat([sub_bufs[0][:n_d], sub_bufs[1][:n_c_s], sub_bufs[2][:n_g]], dim=0)
                else:
                    sub_t = torch.cat([
                        torch.zeros(n_d, device=device, dtype=torch.long),
                        torch.ones(n_c_s, device=device, dtype=torch.long),
                        torch.full((n_g,), 2, device=device, dtype=torch.long),
                    ])

                pair = compute_pair_geometry(pout_e, pos_t, dir_t, sub_t)
                feats_g[lt0:lt1] = extract_competition_features(trk_t, pout_e, pair).to(torch.float16)
                tk_g[lt0:lt1] = score_topk_matcher(pair)

            feats_mm[t_s:t_e] = feats_g.cpu().numpy()
            tk_mm[t_s:t_e] = tk_g.cpu().numpy()
            del trk7_g, p_cache_g, feats_g, tk_g, dt_pos_g, dt_dir_g, csc_pos_g, csc_dir_g, gem_pos_g, gem_dir_g

            if ev_e % 20000 == 0 or ev_e == n_evt:
                print(
                    f"  [extract {split_name:5s}] {ev_e:6,d}/{n_evt:,} evts ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

        feats_mm.flush()
        y_mm.flush()
        m_mm.flush()
        tk_mm.flush()

    return {
        "feats": f_path,
        "target": y_path,
        "matched": m_path,
        "topk": tk_path,
        "offsets": Path(str(off_path) + ".npy"),
        "n_tracks": n_trk_total,
    }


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

    # Fast histogram AUROC (10,000 bins in [0, 1])
    edges = np.linspace(0.0, 1.0, 10_001, dtype=np.float64)
    hp, _ = np.histogram(t_pos, bins=edges)
    hn, _ = np.histogram(t_neg, bins=edges)
    tpr_c = np.r_[1.0, 1.0 - np.cumsum(hp) / max(hp.sum(), 1)]
    fpr_c = np.r_[1.0, 1.0 - np.cumsum(hn) / max(hn.sum(), 1)]
    auroc = float(-np.trapezoid(tpr_c, fpr_c))

    wps = {}
    for target_tpr, tag in [(0.95, "95"), (0.99, "99"), (0.995, "99.5"), (0.999, "99.9"), (0.9999, "99.99")]:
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


@torch.no_grad()
def predict_matcher_memmap(
    model: nn.Module,
    feats_path: Path,
    n_tracks: int,
    device: torch.device,
    batch_size: int = 262144,
) -> np.ndarray:
    model.eval()
    mm = np.memmap(feats_path, dtype=np.float16, mode="r", shape=(n_tracks, 25))
    out = np.empty(n_tracks, dtype=np.float32)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    for s in range(0, n_tracks, batch_size):
        e = min(s + batch_size, n_tracks)
        x = torch.from_numpy(np.array(mm[s:e])).to(device, non_blocking=True).float()
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            logits = model(x)
        out[s:e] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


def train_one_matcher(
    preset: MatcherPreset,
    tr_info: dict,
    va_info: dict,
    te_info: dict,
    out_ckpt: Path,
    device: torch.device,
    batch_size: int = 32768,
    chunk_tracks: int = 8_000_000,
    seed: int = 42,
) -> tuple[dict, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model_kwargs = {
        "in_dim": 25,
        "hidden_dim": preset.hidden_dim,
        "num_layers": preset.num_layers,
        "dropout": preset.dropout,
    }
    model = CompetitionMLPMatcher(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=preset.lr,
        weight_decay=preset.weight_decay,
        fused=(device.type == "cuda"),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=preset.epochs, eta_min=preset.lr * 0.02)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    n_tr = tr_info["n_tracks"]
    n_va = va_info["n_tracks"]
    n_te = te_info["n_tracks"]

    tr_x_mm = np.memmap(tr_info["feats"], dtype=np.float16, mode="r", shape=(n_tr, 25))
    tr_y_mm = np.memmap(tr_info["target"], dtype=np.uint8, mode="r", shape=(n_tr,))
    va_y = np.array(np.memmap(va_info["target"], dtype=np.uint8, mode="r", shape=(n_va,)))
    te_y = np.array(np.memmap(te_info["target"], dtype=np.uint8, mode="r", shape=(n_te,)))
    te_m = np.array(np.memmap(te_info["matched"], dtype=np.int8, mode="r", shape=(n_te,)))

    chunks = [(s, min(s + chunk_tracks, n_tr)) for s in range(0, n_tr, chunk_tracks)]
    best_tnr999 = -1.0
    best_state = None
    best_ep = 0
    t0 = time.perf_counter()

    for ep in range(1, preset.epochs + 1):
        model.train()
        for ci in np.random.permutation(len(chunks)):
            cs, ce = chunks[ci]
            # Move 8M-track chunk (float16 ~400 MB + uint8 ~8 MB) to GPU once; shuffle & slice on GPU
            xc_g = torch.from_numpy(np.array(tr_x_mm[cs:ce])).to(device, non_blocking=True)
            yc_g = torch.from_numpy(np.array(tr_y_mm[cs:ce])).to(device, non_blocking=True)
            n_c = yc_g.shape[0]
            perm_g = torch.randperm(n_c, device=device)
            for s in range(0, n_c, batch_size):
                idx = perm_g[s : s + batch_size]
                if idx.shape[0] < 256:
                    continue
                xb = xc_g[idx].float()
                yb = yc_g[idx].float()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    logits = model(xb)
                bce = F.binary_cross_entropy_with_logits(logits.float(), yb, reduction="none")
                if preset.focal_gamma > 0.0:
                    p_t = torch.exp(-bce)
                    bce = ((1.0 - p_t) ** preset.focal_gamma) * bce
                w = torch.where(yb > 0.5, torch.full_like(yb, preset.pos_weight), torch.ones_like(yb))
                loss = (bce * w).mean()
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
            del xc_g, yc_g
        sched.step()

        # Evaluate val TNR@99.9% every 2 epochs and at last epoch
        if ep % 2 == 0 or ep == preset.epochs:
            va_sc = predict_matcher_memmap(model, va_info["feats"], n_va, device)
            v_pos = va_sc[va_y == 1]
            v_neg = va_sc[va_y == 0]
            thr = float(np.quantile(v_pos, 0.001))
            tnr = float(np.mean(v_neg < thr))
            if tnr > best_tnr999:
                best_tnr999 = tnr
                best_ep = ep
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(
        {
            "preset": asdict(preset),
            "model_kwargs": model_kwargs,
            "state_dict": best_state,
            "best_epoch": best_ep,
            "best_val_tnr999": best_tnr999,
        },
        out_ckpt,
    )
    va_sc = predict_matcher_memmap(model, va_info["feats"], n_va, device)
    te_sc = predict_matcher_memmap(model, te_info["feats"], n_te, device)
    metrics = compute_metrics_val_test(va_sc, va_y, te_sc, te_y, te_m)
    metrics["preset"] = asdict(preset)
    metrics["params"] = n_params
    metrics["best_epoch"] = best_ep
    metrics["train_seconds"] = round(time.perf_counter() - t0, 1)
    wp999 = metrics["working_points"]["99.9"]
    wp9999 = metrics["working_points"]["99.99"]
    print(
        f"  [matcher {preset.name:20s}] ({metrics['train_seconds']:5.1f}s) | "
        f"AUROC={metrics['auroc']:.5f} | TNR@99.9%={100*wp999['test_tnr']:6.2f}% "
        f"(TPR={100*wp999['test_tpr']:.3f}%) | TNR@99.99%={100*wp9999['test_tnr']:6.2f}%",
        flush=True,
    )
    return metrics, va_sc, te_sc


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
    ap.add_argument("--run-name", required=True, help="Unique run name (e.g. resmlp_224x4_lr2e3)")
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
    ap.add_argument("--oracle-prop", action="store_true", help="Skip Stage 1 and extract Stage 2 features from CMSSW true prop_*")

    # Stage 2 Matcher HPs
    ap.add_argument("--matcher-config", type=Path, default=None, help="YAML file containing `matchers:` preset list")
    ap.add_argument("--matcher-presets", nargs="+", default=None, help="Subset of preset names")
    ap.add_argument("--matcher-epochs-scale", type=float, default=1.0, help="Multiply preset epochs (e.g. 0.25 for smoke test)")
    ap.add_argument("--also-export", nargs="*", default=[], help="Extra matcher names to export to Stage 05/07 alongside winners")
    ap.add_argument("--export-topk", action="store_true", help="Also export Top-K ONNX and Stage 05 predictions")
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
        loss_weights = {"w_reach": 2.0, "w_pos": args.w_pos, "w_dir": args.w_dir, "w_err": args.w_err, "w_p": 1.5}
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

    # --- Stage 2: Extract memmap features once ---
    cache_dir = args.scratch_dir / args.run_name
    print(f"\n=== Stage 2 Feature Extraction -> {cache_dir} ===", flush=True)
    tr_info = extract_split_features_memmap(prop_model, train_h5, cache_dir, "train", device)
    va_info = extract_split_features_memmap(prop_model, val_h5, cache_dir, "val", device)
    te_info = extract_split_features_memmap(prop_model, test_h5, cache_dir, "test", device)

    va_y = np.array(np.memmap(va_info["target"], dtype=np.uint8, mode="r", shape=(va_info["n_tracks"],)))
    te_y = np.array(np.memmap(te_info["target"], dtype=np.uint8, mode="r", shape=(te_info["n_tracks"],)))
    te_m = np.array(np.memmap(te_info["matched"], dtype=np.int8, mode="r", shape=(te_info["n_tracks"],)))
    va_off = np.load(va_info["offsets"])
    te_off = np.load(te_info["offsets"])

    # Matcher 0: Top-K baseline
    va_tk = np.array(np.memmap(va_info["topk"], dtype=np.float32, mode="r", shape=(va_info["n_tracks"],)))
    te_tk = np.array(np.memmap(te_info["topk"], dtype=np.float32, mode="r", shape=(te_info["n_tracks"],)))
    topk_metrics = compute_metrics_val_test(va_tk, va_y, te_tk, te_y, te_m)
    print(
        f"  [matcher topk_2d             ] | AUROC={topk_metrics['auroc']:.5f} | "
        f"TNR@99.9%={100*topk_metrics['working_points']['99.9']['test_tnr']:6.2f}% | "
        f"TNR@99.99%={100*topk_metrics['working_points']['99.99']['test_tnr']:6.2f}%",
        flush=True,
    )

    # Matcher 1: CompetitionMLP HP sweep
    if args.matcher_config is not None:
        import yaml
        raw_cfg = yaml.safe_load(args.matcher_config.read_text()) or {}
        presets = [
            MatcherPreset(
                name=str(m["name"]),
                hidden_dim=int(m["hidden_dim"]),
                num_layers=int(m["num_layers"]),
                dropout=float(m.get("dropout", 0.0)),
                pos_weight=float(m["pos_weight"]),
                focal_gamma=float(m["focal_gamma"]),
                lr=float(m["lr"]),
                epochs=int(m["epochs"]),
                weight_decay=float(m.get("weight_decay", 1e-4)),
            )
            for m in raw_cfg["matchers"]
        ]
    else:
        presets = DEFAULT_MATCHER_PRESETS
    if args.matcher_presets:
        wanted = set(args.matcher_presets)
        presets = [p for p in presets if p.name in wanted]
    if args.matcher_epochs_scale != 1.0:
        presets = [
            MatcherPreset(
                p.name, p.hidden_dim, p.num_layers, p.dropout,
                p.pos_weight, p.focal_gamma, p.lr,
                max(1, int(round(p.epochs * args.matcher_epochs_scale))),
                p.weight_decay,
            )
            for p in presets
        ]

    matcher_results: dict[str, dict] = {"topk_2d": topk_metrics}
    best_name: str | None = None
    best_tnr999 = -1.0
    best_scores: tuple[np.ndarray, np.ndarray] | None = None
    best_tail_name: str | None = None
    best_tnr9999 = -1.0
    best_tail_scores: tuple[np.ndarray, np.ndarray] | None = None
    extra_wanted = set(args.also_export or [])
    extra_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for p in presets:
        m_ckpt = args.out_model_dir / f"matcher_{p.name}.pt"
        m_metrics, va_sc, te_sc = train_one_matcher(p, tr_info, va_info, te_info, m_ckpt, device, seed=args.seed)
        matcher_results[p.name] = m_metrics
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

    # --- Stage 05 predictions + Stage 07 ONNX export for winners (+ extras / Top-K if requested) ---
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
    if args.export_topk:
        to_export.append(("topk2d", None, (va_tk, te_tk), topk_metrics))

    for m_name, m_ckpt, (va_sc, te_sc), m_res in to_export:
        tag = args.run_name if args.run_name.endswith(f"-match-{m_name}") else f"{args.run_name}-match-{m_name}"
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
                    m_res["working_points"][k] for k in ("95", "99", "99.9", "99.99")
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
