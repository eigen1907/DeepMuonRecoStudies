"""Stage-2 Segment Matchers on top of the All-Station Neural Surrogate Propagator.

Single source of truth for BOTH PyTorch training/evaluation and ONNX opset-17 export:
- All pair geometry & 25 competition features use contiguous [N_seg, N_trk] layout and pure
  ONNX-safe tensor ops (exact half-chord dphi without atan2, topk+scatter rank, asinh_safe).
- Matcher 0 (Baseline): Per-segment 2D distance Top-K (zero extra parameters).
- Matcher 1 (Fast ML):  CompetitionMLPMatcher over 25 competition + multi-station features.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.propagator.physics import N_BARREL, asinh_safe, assign_segment_surface


def compute_pair_geometry(
    prop_out: dict[str, torch.Tensor],
    seg_pos: torch.Tensor,
    seg_dir: torch.Tensor,
    seg_subdet: torch.Tensor,
    trk_mask: torch.Tensor | None = None,
    seg_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute exact 1-step stagger-projected residuals in contiguous [N_seg, N_trk] layout.

    Pure tensor ops (ONNX opset 17 safe, zero atan2). Valid mask `ok` respects optional
    track/segment data masks so padded placeholders never compete.
    """
    n_trk = prop_out["x"].shape[0]
    n_seg = seg_pos.shape[0]
    device, dtype = prop_out["x"].device, prop_out["x"].dtype

    if not torch.jit.is_tracing() and n_seg == 0:
        empty = torch.empty((0, n_trk), device=device, dtype=dtype)
        return {
            "d_x": empty, "d_y": empty, "d_2d": empty,
            "pull_x": empty, "pull_y": empty, "ang": empty,
            "dphi": empty, "p_reach": empty, "in_ch": empty.bool(),
            "same_hemi": empty.bool(), "ok": empty.bool(),
            "surf": torch.empty((0,), device=device, dtype=torch.long),
            "err1": empty, "err2": empty,
        }

    surf = assign_segment_surface(seg_pos, seg_subdet)  # [N_seg]
    is_barrel = (surf < N_BARREL).unsqueeze(1)          # [N_seg, 1]

    # Transposing [N_trk, 10] -> [10, N_trk] makes Gather(axis=0) a contiguous memcpy
    x0 = prop_out["x"].transpose(0, 1)[surf]
    y0 = prop_out["y"].transpose(0, 1)[surf]
    z0 = prop_out["z"].transpose(0, 1)[surf]
    dx0 = prop_out["dir_x"].transpose(0, 1)[surf]
    dy0 = prop_out["dir_y"].transpose(0, 1)[surf]
    dz0 = prop_out["dir_z"].transpose(0, 1)[surf]
    err1 = prop_out["err1"].transpose(0, 1)[surf].clamp(min=0.5)
    err2 = prop_out["err2"].transpose(0, 1)[surf].clamp(min=0.5)
    p_reach = prop_out["p_reach"].transpose(0, 1)[surf]

    sx = seg_pos[:, 0].unsqueeze(1)
    sy = seg_pos[:, 1].unsqueeze(1)
    sz = seg_pos[:, 2].unsqueeze(1)
    sd = F.normalize(seg_dir, dim=-1, eps=1e-6)
    sdx, sdy, sdz = sd[:, 0].unsqueeze(1), sd[:, 1].unsqueeze(1), sd[:, 2].unsqueeze(1)

    r0 = torch.sqrt(x0 * x0 + y0 * y0 + 1e-6)
    rs = torch.sqrt(sx * sx + sy * sy + 1e-6)

    vr = (dx0 * x0 + dy0 * y0) / r0
    vr_safe = torch.where(torch.abs(vr) > 0.05, vr, torch.where(vr >= 0.0, torch.full_like(vr, 0.05), torch.full_like(vr, -0.05)))
    dt_b = ((rs - r0) / vr_safe).clamp(-50.0, 50.0)

    dz_safe = torch.where(torch.abs(dz0) > 0.05, dz0, torch.where(dz0 >= 0.0, torch.full_like(dz0, 0.05), torch.full_like(dz0, -0.05)))
    dt_e = ((sz - z0) / dz_safe).clamp(-50.0, 50.0)

    dt = torch.where(is_barrel, dt_b, dt_e)
    px_s = x0 + dx0 * dt
    py_s = y0 + dy0 * dt
    pz_s = z0 + dz0 * dt
    rt = torch.sqrt(px_s * px_s + py_s * py_s + 1e-6)

    # Exact half-chord azimuthal angle dphi in [0, pi] without atan2 (full fp32 precision near 0)
    utx, uty = px_s / rt, py_s / rt
    usx, usy = sx / rs, sy / rs
    chord = torch.sqrt((utx - usx) ** 2 + (uty - usy) ** 2 + 1e-12)
    dphi = 2.0 * torch.asin((0.5 * chord).clamp(0.0, 1.0 - 1e-6))

    r_ref = torch.where(is_barrel, rs, torch.minimum(rs, rt))
    d_x = r_ref * dphi
    d_y = torch.where(is_barrel, torch.abs(sz - pz_s), torch.abs(rs - rt))

    surf_col = surf.unsqueeze(1)
    is_mb4 = surf_col == 3
    d_2d = torch.where(is_mb4, d_x, torch.sqrt(d_x * d_x + d_y * d_y + 1e-6))

    pull_x = d_x / err1
    pull_y = torch.where(is_mb4, torch.zeros_like(d_y), d_y / err2)

    cos_a = torch.abs(dx0 * sdx + dy0 * sdy + dz0 * sdz).clamp(0.0, 1.0)
    ang = torch.acos(cos_a.clamp(0.0, 0.99999))

    same_side = (z0 * sz) > 0.0
    same_hemi = is_barrel | same_side

    in_b = is_barrel & (d_y < 150.0) & (dphi < (math.pi / 6.0 + 0.12))
    in_me0 = (surf_col == 4) & same_side & (rt > 50.0) & (rt < 165.0) & (dphi < (math.pi / 9.0 + 0.12))
    in_me11 = (surf_col == 5) & same_side & (rt > 80.0) & (rt < 290.0) & (dphi < (math.pi / 18.0 + 0.12))
    in_csc_out = (surf_col >= 6) & same_side & (d_y < 185.0) & (dphi < (math.pi / 9.0 + 0.12))
    in_ch = in_b | in_me0 | in_me11 | in_csc_out

    ok = same_hemi & (p_reach > 0.005)
    if seg_mask is not None:
        ok = ok & seg_mask.unsqueeze(1)
    if trk_mask is not None:
        ok = ok & trk_mask.unsqueeze(0)

    return {
        "d_x": d_x, "d_y": d_y, "d_2d": d_2d,
        "pull_x": pull_x, "pull_y": pull_y, "ang": ang,
        "dphi": dphi, "p_reach": p_reach, "in_ch": in_ch,
        "same_hemi": same_hemi, "ok": ok, "surf": surf,
        "err1": err1, "err2": err2,
    }


def _row_ranks(cost_masked: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """Exact 1-based per-segment rank along dim=1 using ONNX-safe TopK + ScatterElements."""
    n_seg, n_trk = cost_masked.shape
    _, order = torch.topk(cost_masked, k=n_trk, dim=1, largest=False, sorted=True)
    rvals = torch.arange(1, n_trk + 1, device=cost_masked.device, dtype=cost_masked.dtype).unsqueeze(0).expand(n_seg, n_trk)
    ranks = torch.zeros_like(cost_masked).scatter(1, order, rvals)
    return torch.where(ok, ranks, torch.full_like(ranks, n_trk + 1.0))


def score_topk_matcher(
    pair: dict[str, torch.Tensor],
    metric: str = "d_2d",
    as_logit: bool = False,
) -> torch.Tensor:
    """Matcher 0 (Zero-Parameter Baseline): per-segment closest-track rank."""
    n_seg, n_trk = pair["d_2d"].shape
    device, dtype = pair["d_2d"].device, pair["d_2d"].dtype
    if not torch.jit.is_tracing() and n_seg == 0:
        out = torch.zeros(n_trk, device=device, dtype=dtype)
        return torch.full_like(out, -13.81551) if as_logit else out

    ok = pair["ok"]
    if metric == "d_2d":
        cost = pair["d_2d"]
    elif metric == "mahalanobis":
        cost = torch.sqrt(pair["pull_x"] ** 2 + pair["pull_y"] ** 2 + 1e-6)
    elif metric == "d2d_ang":
        cost = pair["d_2d"] + 15.0 * pair["ang"]
    else:
        raise ValueError(f"Unknown metric: {metric}")

    BIG = 1e4
    cost_masked = torch.where(ok, cost, torch.full_like(cost, BIG))
    ranks = _row_ranks(cost_masked, ok)
    min_rank = ranks.min(dim=0).values
    min_cost = cost_masked.min(dim=0).values
    score = torch.where(
        min_rank <= n_trk,
        1.0 / (min_rank + 0.01 * torch.tanh(min_cost / 50.0)),
        torch.zeros_like(min_rank),
    )
    if as_logit:
        p = score.clamp(1e-6, 1.0 - 1e-6)
        return torch.log(p / (1.0 - p))
    return score


def extract_competition_features(
    trk7: torch.Tensor,
    prop_out: dict[str, torch.Tensor],
    pair: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Build 25 ONNX-safe track-level + per-segment competition features for CompetitionMLPMatcher."""
    n_seg, n_trk = pair["d_2d"].shape
    device, dtype = trk7.device, trk7.dtype

    pt = torch.sqrt(trk7[:, 0] ** 2 + trk7[:, 1] ** 2 + 1e-8)
    abs_eta = torch.abs(asinh_safe(trk7[:, 2] / pt))
    log_pt = torch.log(pt.clamp(min=0.2))
    max_reach = prop_out["p_reach"].max(dim=-1).values

    if not torch.jit.is_tracing() and n_seg == 0:
        out = torch.zeros((n_trk, 25), device=device, dtype=dtype)
        out[:, 22] = log_pt
        out[:, 23] = abs_eta
        out[:, 24] = max_reach
        return out

    BIG = 1e4
    ok = pair["ok"]
    d2d = torch.where(ok, pair["d_2d"], torch.full_like(pair["d_2d"], BIG))
    dx = torch.where(ok, pair["d_x"], torch.full_like(pair["d_x"], BIG))
    dy = torch.where(ok, pair["d_y"], torch.full_like(pair["d_y"], BIG))
    pull_x = torch.where(ok, torch.minimum(pair["d_x"], pair["pull_x"]), torch.full_like(pair["pull_x"], BIG))
    pull_2d = torch.where(ok, torch.sqrt(pair["pull_x"] ** 2 + pair["pull_y"] ** 2 + 1e-6), torch.full_like(pair["pull_x"], BIG))
    ang = torch.where(ok, pair["ang"], torch.full_like(pair["ang"], 1.57))

    rank_d2d = _row_ranks(d2d, ok)
    seg_min_d2d = d2d.min(dim=1, keepdim=True).values
    seg_min_pull = pull_x.min(dim=1, keepdim=True).values
    gap_d2d = (d2d - seg_min_d2d).clamp(0.0, 200.0)
    ratio_d2d = ((d2d + 0.5) / (seg_min_d2d + 0.5)).clamp(1.0, 100.0)

    sel_score = rank_d2d + 0.01 * d2d.clamp(max=200.0)
    j_best = sel_score.argmin(dim=0, keepdim=True)  # [1, N_trk]

    def pick(t: torch.Tensor) -> torch.Tensor:
        return torch.gather(t, 0, j_best).squeeze(0)

    best_rank = pick(rank_d2d)
    br_d2d = pick(d2d).clamp(max=200.0)
    br_dx = pick(dx).clamp(max=200.0)
    br_dy = pick(dy).clamp(max=200.0)
    br_pull_x = pick(pull_x).clamp(max=50.0)
    br_pull_2d = pick(pull_2d).clamp(max=50.0)
    br_ang = pick(ang)
    br_reach = pick(pair["p_reach"])
    br_gap = pick(gap_d2d)
    br_ratio = pick(ratio_d2d)
    br_seg_min = torch.gather(seg_min_d2d.expand(n_seg, n_trk), 0, j_best).squeeze(0).clamp(max=200.0)
    br_surf = torch.gather(pair["surf"].unsqueeze(1).expand(n_seg, n_trk).float(), 0, j_best).squeeze(0) / 9.0
    br_inch = pick(pair["in_ch"].float())

    comp_15_seg = ((d2d < 15.0) & ok).float().sum(dim=1, keepdim=True).expand(n_seg, n_trk)
    comp_15 = torch.gather(comp_15_seg, 0, j_best).squeeze(0)

    min_d2d = d2d.min(dim=0).values.clamp(max=200.0)
    min_pull_x = pull_x.min(dim=0).values.clamp(max=50.0)
    min_gap_pull = (pull_x - seg_min_pull).clamp(0.0, 50.0).min(dim=0).values

    n_seg_d5 = ((d2d < 5.0) & ok).float().sum(dim=0)
    n_seg_d15 = ((d2d < 15.0) & ok).float().sum(dim=0)
    n_seg_r3 = ((rank_d2d <= 3.0) & ok).float().sum(dim=0)
    n_seg_p3 = ((pull_x < 3.0) & ok).float().sum(dim=0)
    soft_hits = torch.where(ok, torch.exp(-d2d / 8.0), torch.zeros_like(d2d)).sum(dim=0)

    return torch.stack(
        [
            torch.log1p(best_rank),
            torch.log1p(br_d2d),
            torch.log1p(br_dx),
            torch.log1p(br_dy),
            torch.log1p(br_pull_x),
            torch.log1p(br_pull_2d),
            br_ang,
            br_reach,
            torch.log1p(br_gap),
            torch.log(br_ratio),
            torch.log1p(br_seg_min),
            br_surf,
            torch.log1p(comp_15),
            torch.log1p(min_d2d),
            torch.log1p(min_pull_x),
            torch.log1p(min_gap_pull),
            torch.log1p(n_seg_d5),
            torch.log1p(n_seg_d15),
            torch.log1p(n_seg_r3),
            torch.log1p(n_seg_p3),
            torch.log1p(soft_hits),
            br_inch,
            log_pt,
            abs_eta,
            max_reach,
        ],
        dim=-1,
    )


class CompetitionMLPMatcher(nn.Module):
    """Matcher 1 (Fast ML): Lightweight MLP over 25 competition + multi-station features."""

    def __init__(self, in_dim: int = 25, hidden_dim: int = 128, num_layers: int = 4, dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(in_dim)]
        d_prev = in_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(d_prev, hidden_dim))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            d_prev = hidden_dim
        layers.append(nn.Linear(d_prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats).squeeze(-1)
