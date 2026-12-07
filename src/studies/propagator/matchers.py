"""Stage-2 Segment Matchers on top of the All-Station Cylindrical Surrogate Propagator.

Single source of truth for BOTH PyTorch training/evaluation and ONNX opset-17 export:
- Matcher 0 (Baseline):  Per-segment 2D distance Top-K (`compute_pair_geometry` + `score_topk_matcher`).
- Matcher 1 (Canonical): `DeepSetsStationMatcher` — per-segment Top-K cylindrical candidate extraction
  (`build_seg_topk_candidates`) -> 3-layer MatchMLP (`15 -> h -> h -> h -> D`) -> DeepSets pooling
  (`[h, c_max, c_mean]`) -> 3-layer ArbitrateMLP (`3D -> h -> h -> h -> 1`) -> Global Max (`max_j a_{j,i}`),
  with optional legacy 10-station scatter-max + `StationMLP` (`use_station_mlp=True`).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.propagator.physics import (
    N_BARREL,
    N_SURFACES,
    asinh_safe,
    assign_segment_surface,
    atan2_safe,
    wrap_angle_safe,
)

PAIR_FEAT_DIM = 11
TRK_CTX_DIM = 2


# ---------------------------------------------------------------------------
# Baseline Geometry & Zero-Parameter Top-K Matcher (used by plot_prop & eval_dataset)
# ---------------------------------------------------------------------------
def compute_pair_geometry(
    prop_out: dict[str, torch.Tensor],
    seg_pos: torch.Tensor,
    seg_dir: torch.Tensor,
    seg_subdet: torch.Tensor,
    trk_mask: torch.Tensor | None = None,
    seg_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute 1-step stagger-projected residuals in contiguous [N_seg, N_trk] layout (ONNX opset-17 safe)."""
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


# ---------------------------------------------------------------------------
# Canonical Stage-2 Matcher: Cylindrical Top-K Candidates + DeepSets Arbitration
# ---------------------------------------------------------------------------
def compute_track_ctx(ocyl7: torch.Tensor) -> torch.Tensor:
    """Build [N_trk, 2] track kinematics context `(log(pT), |eta|)` from cylindrical outer track (ONNX-safe)."""
    pt = torch.sqrt(ocyl7[:, 3] ** 2 + ocyl7[:, 4] ** 2 + 1e-8)
    abs_eta = torch.abs(asinh_safe(ocyl7[:, 5] / pt))
    return torch.stack([torch.log(pt.clamp(min=0.2)), abs_eta], dim=-1)


def build_seg_topk_candidates(
    prop_out: dict[str, torch.Tensor],
    seg_pos: torch.Tensor,
    seg_dir: torch.Tensor,
    seg_subdet: torch.Tensor,
    k_cand: int = 64,
    trk_mask: torch.Tensor | None = None,
    seg_mask: torch.Tensor | None = None,
    pad_to_k: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract per-segment Top-K closest candidate tracks and 11 cylindrical pair features.

    Pure ONNX opset-17 tensor ops (zero atan2, zero full-row rank sort, zero magic distance thresholds).
    Returns:
        cand_feats: [N_seg, K_eff, 11]  (res_r, res_phi, res_z, d_2d, d_dr, d_dphi, d_dz, err_r, err_phi, err_z, p_reach)
        cand_trk:   [N_seg, K_eff]      int64 track indices in [0, N_trk)
        cand_ok:    [N_seg, K_eff]      bool valid candidate mask
        seg_surf:   [N_seg]             int64 station surface index in [0, 10)
    """
    n_trk, n_seg = prop_out["r"].shape[0], seg_pos.shape[0]
    device, dtype = prop_out["r"].device, prop_out["r"].dtype
    if not torch.jit.is_tracing() and n_seg == 0:
        return (
            torch.zeros((0, k_cand, PAIR_FEAT_DIM), device=device, dtype=dtype),
            torch.zeros((0, k_cand), device=device, dtype=torch.long),
            torch.zeros((0, k_cand), device=device, dtype=torch.bool),
            torch.zeros((0,), device=device, dtype=torch.long),
        )

    surf = assign_segment_surface(seg_pos, seg_subdet)  # [N_seg]
    is_b = (surf < N_BARREL).unsqueeze(1)
    is_mb4 = (surf == 3).unsqueeze(1)

    sx, sy, sz = seg_pos[:, 0:1], seg_pos[:, 1:2], seg_pos[:, 2:3]
    rs = torch.sqrt(sx * sx + sy * sy + 1e-6)
    phis = atan2_safe(sy, sx)
    cs, ss = sx / rs, sy / rs
    sd = F.normalize(seg_dir, dim=-1, eps=1e-6)
    sd_r = sd[:, 0:1] * cs + sd[:, 1:2] * ss
    sd_phi = -sd[:, 0:1] * ss + sd[:, 1:2] * cs
    sd_z = sd[:, 2:3]

    rt0 = prop_out["r"].transpose(0, 1)[surf]
    phit0 = prop_out["phi"].transpose(0, 1)[surf]
    zt0 = prop_out["z"].transpose(0, 1)[surf]
    dr0 = prop_out["d_r"].transpose(0, 1)[surf]
    dphi0 = prop_out["d_phi"].transpose(0, 1)[surf]
    dz0 = prop_out["d_z"].transpose(0, 1)[surf]
    er = prop_out["err_r"].transpose(0, 1)[surf]
    ephi = prop_out["err_phi"].transpose(0, 1)[surf]
    ez = prop_out["err_z"].transpose(0, 1)[surf]
    pr = prop_out["p_reach"].transpose(0, 1)[surf]

    dr_s = torch.where(dr0.abs() > 0.05, dr0, torch.where(dr0 >= 0, torch.full_like(dr0, 0.05), torch.full_like(dr0, -0.05)))
    dz_s = torch.where(dz0.abs() > 0.05, dz0, torch.where(dz0 >= 0, torch.full_like(dz0, 0.05), torch.full_like(dz0, -0.05)))
    dt = torch.where(is_b, ((rs - rt0) / dr_s).clamp(-50.0, 50.0), ((sz - zt0) / dz_s).clamp(-50.0, 50.0))

    rt = (rt0 + dr0 * dt).clamp(min=10.0)
    phit = wrap_angle_safe(phit0 + (dphi0 / rt0.clamp(min=30.0)) * dt)
    zt = zt0 + dz0 * dt

    dphi_raw = wrap_angle_safe(phit - phis)
    r_ref = torch.where(is_b, rs, torch.minimum(rs, rt))
    res_phi = r_ref * torch.abs(dphi_raw)
    res_r = torch.where(is_b, torch.zeros_like(rt), torch.abs(rt - rs))
    res_z = torch.where(is_b & (~is_mb4), torch.abs(zt - sz), torch.zeros_like(zt))
    d_2d = torch.sqrt(res_phi ** 2 + res_r ** 2 + res_z ** 2 + 1e-6)

    same_hemi = is_b | ((zt0 * sz) > 0.0)
    ok = same_hemi & (pr > 0.005)
    if seg_mask is not None:
        ok = ok & seg_mask.unsqueeze(1)
    if trk_mask is not None:
        ok = ok & trk_mask.unsqueeze(0)

    d_masked = torch.where(ok, d_2d, torch.full_like(d_2d, 1e4))

    if torch.jit.is_tracing():
        k_t = torch.clamp(torch.tensor(k_cand, device=device, dtype=torch.long), max=d_masked.shape[1])
        _, cand_trk = torch.topk(d_masked, k=k_t, dim=1, largest=False, sorted=True)
    else:
        k_eff = min(k_cand, n_trk)
        _, cand_trk = torch.topk(d_masked, k=k_eff, dim=1, largest=False, sorted=True)

    def g(t: torch.Tensor) -> torch.Tensor:
        return torch.gather(t, 1, cand_trk)

    c_ok = g(ok)
    c_r = g(res_r).clamp(max=200.0)
    c_phi = g(res_phi).clamp(max=200.0)
    c_z = g(res_z).clamp(max=200.0)
    c_d2 = g(d_2d).clamp(max=200.0)

    c_dphi_raw = g(dphi_raw)
    cd, sd_ang = torch.cos(c_dphi_raw), torch.sin(c_dphi_raw)
    g_dr0, g_dp0, g_dz0 = g(dr0), g(dphi0), g(dz0)
    tr_in_seg = g_dr0 * cd - g_dp0 * sd_ang
    tp_in_seg = g_dr0 * sd_ang + g_dp0 * cd
    dot_dir = tr_in_seg * sd_r + tp_in_seg * sd_phi + g_dz0 * sd_z
    sgn = torch.where(dot_dir >= 0.0, torch.ones_like(dot_dir), -torch.ones_like(dot_dir))
    c_ddr = torch.abs(tr_in_seg - sgn * sd_r)
    c_ddp = torch.abs(tp_in_seg - sgn * sd_phi)
    c_ddz = torch.abs(g_dz0 - sgn * sd_z)

    feats = torch.stack(
        [
            torch.log1p(c_r), torch.log1p(c_phi), torch.log1p(c_z), torch.log1p(c_d2),
            c_ddr, c_ddp, c_ddz,
            torch.log1p(g(er)), torch.log1p(g(ephi)), torch.log1p(g(ez)), g(pr),
        ],
        dim=-1,
    )
    feats = torch.where(c_ok.unsqueeze(-1), feats, torch.zeros_like(feats))

    if pad_to_k and not torch.jit.is_tracing() and cand_trk.shape[1] < k_cand:
        pad = k_cand - cand_trk.shape[1]
        feats = F.pad(feats, (0, 0, 0, pad))
        cand_trk = F.pad(cand_trk, (0, pad))
        c_ok = F.pad(c_ok, (0, pad), value=False)
    return feats, cand_trk, c_ok, surf


class DeepSetsStationMatcher(nn.Module):
    """Depth-3 Diet DeepSets Arbitration Matcher (ONNX opset-17 native).

    Default architecture (`use_station_mlp=False`):
      - MatchMLP:     15 (11 pair feats + 4 station emb) -> h -> h -> h -> D
      - DeepSets:     [h, c_max, c_mean] (3D, masked over valid candidates per segment)
      - ArbitrateMLP: 3D -> h -> h -> h -> 1  (per-pair arbitrated logit a_{j,k})
      - Global Max:   max_j a_{j,i} across matched segments (or learnable empty_logit when no hits).

    Optional legacy head (`use_station_mlp=True`):
      - Station pool: [N_seg, K] -> [N_trk, 10] per-station max logit & hit flag
      - StationMLP:   32 (10 logits + 10 has_hit + 10 p_reach + 2 trk_ctx) -> 2h -> h -> h/2 -> 1
                      added as residual over max_s a_{i,s}.
    """

    def __init__(
        self,
        k_cand: int = 64,
        emb_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.0,
        use_station_mlp: bool = False,
    ):
        super().__init__()
        self.k_cand = int(k_cand)
        self.emb_dim = int(emb_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.use_station_mlp = bool(use_station_mlp)
        self.station_emb = nn.Embedding(N_SURFACES, 4)

        def _mlp(in_d: int, dims: tuple[int, ...], out_d: int) -> nn.Sequential:
            layers: list[nn.Module] = [nn.LayerNorm(in_d)]
            prev = in_d
            for d in dims:
                layers.append(nn.Linear(prev, d))
                layers.append(nn.SiLU())
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
                prev = d
            layers.append(nn.Linear(prev, out_d))
            return nn.Sequential(*layers)

        self.match_mlp = _mlp(PAIR_FEAT_DIM + 4, (hidden_dim, hidden_dim, hidden_dim), emb_dim)
        self.arb_mlp = _mlp(emb_dim * 3, (hidden_dim, hidden_dim, hidden_dim), 1)
        self.empty_logit = nn.Parameter(torch.tensor(-10.0))

        if self.use_station_mlp:
            s1 = hidden_dim * 2
            s2 = max(16, hidden_dim)
            s3 = max(16, hidden_dim // 2)
            self.station_mlp: nn.Sequential | None = _mlp(N_SURFACES * 3 + TRK_CTX_DIM, (s1, s2, s3), 1)
            nn.init.zeros_(self.station_mlp[-1].weight)
            nn.init.zeros_(self.station_mlp[-1].bias)
        else:
            self.station_mlp = None

    def _pool_to_tracks_onnx_safe(
        self,
        a_pair: torch.Tensor,
        cand_trk: torch.Tensor,
        cand_ok: torch.Tensor,
        n_trk: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact [N_seg, K] -> [N_trk] global scatter-max using only ScatterElements + ReduceMax (ONNX op17)."""
        n_seg = cand_trk.shape[0]
        device, dtype = a_pair.device, a_pair.dtype
        NEG = -20.0
        a_dense = torch.full((n_seg, n_trk), NEG, device=device, dtype=dtype).scatter(1, cand_trk, a_pair)
        ok_dense = torch.zeros((n_seg, n_trk), device=device, dtype=torch.bool).scatter(1, cand_trk, cand_ok)
        return a_dense.max(dim=0).values, ok_dense.any(dim=0)

    def _pool_to_stations_onnx_safe(
        self,
        a_pair: torch.Tensor,
        cand_trk: torch.Tensor,
        cand_ok: torch.Tensor,
        seg_surf: torch.Tensor,
        n_trk: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact [N_seg, K] -> [N_trk, 10] scatter-max using only ScatterElements + ReduceMax (ONNX op17)."""
        n_seg = cand_trk.shape[0]
        device, dtype = a_pair.device, a_pair.dtype
        NEG = -20.0
        a_dense = torch.full((n_seg, n_trk), NEG, device=device, dtype=dtype).scatter(1, cand_trk, a_pair)
        ok_dense = torch.zeros((n_seg, n_trk), device=device, dtype=torch.bool).scatter(1, cand_trk, cand_ok)
        a_cols: list[torch.Tensor] = []
        ok_cols: list[torch.Tensor] = []
        for s in range(N_SURFACES):
            m_s = (seg_surf == s).unsqueeze(1)
            a_cols.append(torch.where(m_s, a_dense, torch.full_like(a_dense, NEG)).max(dim=0).values)
            ok_cols.append((m_s & ok_dense).any(dim=0))
        return torch.stack(a_cols, dim=1), torch.stack(ok_cols, dim=1)

    def forward(
        self,
        cand_feats: torch.Tensor,
        cand_trk: torch.Tensor,
        cand_ok: torch.Tensor,
        seg_surf: torch.Tensor,
        trk_preach: torch.Tensor,
        trk_ctx: torch.Tensor | None = None,
        use_fast_train_scatter: bool = False,
    ) -> torch.Tensor:
        ref_t = trk_ctx if trk_ctx is not None else trk_preach
        n_trk = ref_t.shape[0]
        n_seg, k_eff = cand_trk.shape
        device, dtype = ref_t.device, ref_t.dtype
        NEG = -20.0

        if not torch.jit.is_tracing() and n_seg == 0:
            if not self.use_station_mlp:
                return self.empty_logit.to(dtype).expand(n_trk)
            assert self.station_mlp is not None and trk_ctx is not None
            a_st = torch.full((n_trk, N_SURFACES), -12.0, device=device, dtype=dtype)
            hs_st = torch.zeros((n_trk, N_SURFACES), device=device, dtype=dtype)
            return self.empty_logit.to(dtype).expand(n_trk) + self.station_mlp(
                torch.cat([a_st, hs_st, trk_preach, trk_ctx], dim=-1)
            ).squeeze(-1)

        s_emb = self.station_emb(seg_surf).unsqueeze(1).expand(-1, k_eff, -1)
        ok_f = cand_ok.unsqueeze(-1).to(dtype)

        h = self.match_mlp(torch.cat([cand_feats, s_emb], dim=-1)) * ok_f
        h_for_max = torch.where(cand_ok.unsqueeze(-1), h, torch.full_like(h, -1e4))
        c_max = h_for_max.max(dim=1, keepdim=True).values
        has_any = cand_ok.any(dim=1, keepdim=True).unsqueeze(-1)
        c_max = torch.where(has_any, c_max, torch.zeros_like(c_max)).expand(-1, k_eff, -1)
        cnt = ok_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        c_mean = (h.sum(dim=1, keepdim=True) / cnt).expand(-1, k_eff, -1)

        a_pair = self.arb_mlp(torch.cat([h, c_max, c_mean], dim=-1)).squeeze(-1)
        a_pair = torch.where(cand_ok, a_pair, torch.full_like(a_pair, NEG))

        if not self.use_station_mlp:
            if use_fast_train_scatter and not torch.jit.is_tracing():
                flat_trk = cand_trk.reshape(-1)
                max_l = torch.full((n_trk,), NEG, device=device, dtype=dtype)
                max_l.scatter_reduce_(0, flat_trk, a_pair.reshape(-1).to(dtype), reduce="amax", include_self=True)
                has_cnt = torch.zeros((n_trk,), device=device, dtype=torch.int32)
                has_cnt.scatter_add_(0, flat_trk, cand_ok.reshape(-1).to(torch.int32))
                any_hit = has_cnt > 0
            else:
                max_l, any_hit = self._pool_to_tracks_onnx_safe(a_pair.to(dtype), cand_trk, cand_ok, n_trk)
            return torch.where(any_hit, max_l, self.empty_logit.to(dtype).expand(n_trk))

        assert self.station_mlp is not None and trk_ctx is not None
        if use_fast_train_scatter and not torch.jit.is_tracing():
            flat_slot = (cand_trk * N_SURFACES + seg_surf.unsqueeze(1)).reshape(-1)
            a_st_flat = torch.full((n_trk * N_SURFACES,), NEG, device=device, dtype=dtype)
            a_st_flat.scatter_reduce_(0, flat_slot, a_pair.reshape(-1).to(dtype), reduce="amax", include_self=True)
            has_cnt = torch.zeros((n_trk * N_SURFACES,), device=device, dtype=torch.int32)
            has_cnt.scatter_add_(0, flat_slot, cand_ok.reshape(-1).to(torch.int32))
            a_st, has_st = a_st_flat.view(n_trk, N_SURFACES), (has_cnt > 0).view(n_trk, N_SURFACES)
        else:
            a_st, has_st = self._pool_to_stations_onnx_safe(a_pair.to(dtype), cand_trk, cand_ok, seg_surf, n_trk)

        any_st = has_st.any(dim=1)
        base = torch.where(any_st, a_st.max(dim=1).values, self.empty_logit.to(dtype).expand(n_trk))
        a_feat = torch.where(has_st, a_st.clamp(-12.0, 12.0), torch.full_like(a_st, -12.0))
        return base + self.station_mlp(torch.cat([a_feat, has_st.to(dtype), trk_preach, trk_ctx], dim=-1)).squeeze(-1)
