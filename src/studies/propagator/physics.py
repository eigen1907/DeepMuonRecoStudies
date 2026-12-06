"""Physics coordinate transforms, 10-surface geometry, and target encoding/decoding for Neural Surrogate Propagator."""

from __future__ import annotations

import math
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F

N_BARREL = 4
N_ENDCAP = 6
N_SURFACES = N_BARREL + N_ENDCAP  # 10

SURFACE_NAMES = [
    "MB1", "MB2", "MB3", "MB4",
    "ME0", "ME1/1", "ME1/2-3", "ME2", "ME3", "ME4",
]

BARREL_RADII = (433.6, 515.6, 623.5, 727.3)          # cm
ENDCAP_ABS_Z = (538.8, 602.0, 695.2, 828.0, 935.0, 1025.0)  # cm

BARREL_Z_SCALE = 650.0
ENDCAP_R_SCALE = 400.0
OUT_DIM = 11  # [reach, cos_dphi, sin_dphi, coord2, u_r, u_phi, u_z, log_p_ratio, log_err1, log_err2, corr12]


def prop_h5_prefix(f: h5py.File) -> tuple[str, str]:
    """Return (prefix, pos_suffix) for Flat CSR propagation branches ('track_prop_' or 'prop_')."""
    p_pref = "track_prop_" if "track_prop_valid" in f else "prop_"
    pos_s = "v" if f"{p_pref}vx" in f else ""
    return p_pref, pos_s


def cos_sin_12phi(cos_phi: torch.Tensor, sin_phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact (cos(12*phi), sin(12*phi)) via angle doubling/tripling — zero atan2, ONNX opset 17 safe."""
    c2 = cos_phi * cos_phi - sin_phi * sin_phi
    s2 = 2.0 * sin_phi * cos_phi
    c4 = c2 * c2 - s2 * s2
    s4 = 2.0 * s2 * c2
    c12 = c4 * (4.0 * c4 * c4 - 3.0)
    s12 = s4 * (3.0 - 4.0 * s4 * s4)
    return c12, s12


def asinh_safe(x: torch.Tensor) -> torch.Tensor:
    """Exact asinh(x) = sign(x) * log(|x| + sqrt(x^2 + 1)) — ONNX opset 17 safe & numerically stable."""
    ax = torch.abs(x)
    mag = torch.log(ax + torch.sqrt(ax * ax + 1.0))
    return torch.where(x >= 0.0, mag, -mag)


_CONST_CACHE: dict[tuple[str, torch.device, torch.dtype], torch.Tensor] = {}


def _cached_const(name: str, values: tuple[float, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if torch.jit.is_tracing():
        return torch.tensor(values, device=device, dtype=dtype)
    key = (name, device, dtype)
    t = _CONST_CACHE.get(key)
    if t is None:
        t = torch.tensor(values, device=device, dtype=dtype)
        _CONST_CACHE[key] = t
    return t


class TrackPhysicsFrontend(nn.Module):
    """Pure-PyTorch (ONNX opset 17 safe) conversion of raw 7D track (px,py,pz,vx,vy,vz,q) into physics + Fourier features."""

    def __init__(self, fourier_freqs: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)):
        super().__init__()
        self.register_buffer("freqs", torch.tensor(fourier_freqs, dtype=torch.float32))
        # Base 15 physics features + 3 * 2 * len(freqs) Fourier features
        self.out_dim = 15 + 6 * len(fourier_freqs)
        self.router_dim = 6

    def forward(self, trk7: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Args: trk7 [..., 7] = (px, py, pz, vx, vy, vz, q).
        Returns: (full_feats [..., out_dim], router_feats [..., 6], aux dict).
        """
        px = trk7[..., 0]
        py = trk7[..., 1]
        pz = trk7[..., 2]
        vx = trk7[..., 3]
        vy = trk7[..., 4]
        vz = trk7[..., 5]
        q = trk7[..., 6]

        pt2 = px * px + py * py
        pt = torch.sqrt(pt2 + 1e-8)
        p = torch.sqrt(pt2 + pz * pz + 1e-8)

        cos_phi0 = px / pt
        sin_phi0 = py / pt

        eta = asinh_safe(pz / pt)
        abs_eta = torch.abs(eta)
        cos_theta = pz / p
        sin_theta = pt / p

        kappa = torch.clamp(q / pt, -2.5, 2.5)  # curvature [1/GeV], linear in bending
        log_pt = torch.log(torch.clamp(pt, min=0.2))
        log_p = torch.log(torch.clamp(p, min=0.5))

        # Vertex in track-aligned frame
        v_par = (vx * cos_phi0 + vy * sin_phi0) / 10.0
        dxy = (-vx * sin_phi0 + vy * cos_phi0) / 10.0
        vz_s = vz / 15.0

        # 12-sector iron yoke azimuthal modulation (exact without atan2)
        cos_12phi, sin_12phi = cos_sin_12phi(cos_phi0, sin_phi0)

        base = torch.stack(
            [
                kappa,
                log_pt,
                log_p,
                eta,
                abs_eta,
                cos_theta,
                sin_theta,
                q,
                v_par,
                dxy,
                vz_s,
                cos_phi0,
                sin_phi0,
                cos_12phi,
                sin_12phi,
            ],
            dim=-1,
        )

        # Log-spaced Fourier encoding on the 3 key regime coordinates: (eta, kappa, log_pt)
        f_in = torch.stack([eta / 3.0, kappa, log_pt / 3.0], dim=-1)  # [..., 3]
        angles = f_in.unsqueeze(-1) * (self.freqs * math.pi)          # [..., 3, F]
        angles = angles.reshape(*trk7.shape[:-1], -1)                 # [..., 3*F]
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

        full_feats = torch.cat([base, fourier], dim=-1)
        router_feats = torch.stack([eta, abs_eta, log_pt, kappa, vz_s, q], dim=-1)

        pz_sign = torch.where(pz >= 0.0, torch.ones_like(pz), -torch.ones_like(pz))
        aux = {
            "pt": pt,
            "p": p,
            "eta": eta,
            "cos_phi0": cos_phi0,
            "sin_phi0": sin_phi0,
            "pz_sign": pz_sign,
        }
        return full_feats, router_feats, aux


def encode_prop_targets(
    trk7: torch.Tensor,
    prop_valid: torch.Tensor,
    prop_x: torch.Tensor,
    prop_y: torch.Tensor,
    prop_z: torch.Tensor,
    prop_px: torch.Tensor,
    prop_py: torch.Tensor,
    prop_pz: torch.Tensor,
    prop_err_x: torch.Tensor,
    prop_err_y: torch.Tensor,
    prop_cov_xy: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Convert raw global CMSSW prop_* [N, 10] arrays into phi-relative cylindrical targets."""
    px0, py0, pz0 = trk7[:, 0:1], trk7[:, 1:2], trk7[:, 2:3]
    pt0 = torch.sqrt(px0 * px0 + py0 * py0 + 1e-8)
    p0 = torch.sqrt(px0 * px0 + py0 * py0 + pz0 * pz0 + 1e-8)
    cos_phi0 = px0 / pt0
    sin_phi0 = py0 / pt0

    r_hit = torch.sqrt(prop_x * prop_x + prop_y * prop_y + 1e-8)
    cos_phi = prop_x / r_hit
    sin_phi = prop_y / r_hit

    # Relative bending angle: phi - phi0
    cos_dphi = cos_phi * cos_phi0 + sin_phi * sin_phi0
    sin_dphi = sin_phi * cos_phi0 - cos_phi * sin_phi0

    # Coordinate 2: z/650 for barrel [0..3], r/400 for endcap [4..9]
    coord2 = torch.cat(
        [prop_z[:, :N_BARREL] / BARREL_Z_SCALE, r_hit[:, N_BARREL:] / ENDCAP_R_SCALE],
        dim=-1,
    )

    # Momentum direction at surface rotated by -phi_hit -> (u_r, u_phi, u_z)
    p_surf = torch.sqrt(prop_px * prop_px + prop_py * prop_py + prop_pz * prop_pz + 1e-8)
    ux = prop_px / p_surf
    uy = prop_py / p_surf
    uz = prop_pz / p_surf
    u_r = ux * cos_phi + uy * sin_phi
    u_phi = -ux * sin_phi + uy * cos_phi
    u_z = uz

    log_p_ratio = torch.log((p_surf + 0.05) / (p0 + 0.05)).clamp(-6.0, 0.5)

    # Rotate endcap global (x, y) covariance into local chamber (r*dphi, r) frame!
    # Barrel [0..3] is ALREADY in tangent-plane (r*dphi, z) frame!
    ex_b = prop_err_x[:, :N_BARREL]
    ey_b = prop_err_y[:, :N_BARREL]
    cxy_b = prop_cov_xy[:, :N_BARREL]

    cxx_e = prop_err_x[:, N_BARREL:] ** 2
    cyy_e = prop_err_y[:, N_BARREL:] ** 2
    cxy_e = prop_cov_xy[:, N_BARREL:]
    c_e = cos_phi[:, N_BARREL:]
    s_e = sin_phi[:, N_BARREL:]
    # u_phi = (-sin, cos), u_r = (cos, sin)
    var_rphi_e = s_e * s_e * cxx_e + c_e * c_e * cyy_e - 2.0 * s_e * c_e * cxy_e
    var_r_e = c_e * c_e * cxx_e + s_e * s_e * cyy_e + 2.0 * s_e * c_e * cxy_e
    cov_rphi_r_e = -s_e * c_e * (cxx_e - cyy_e) + (c_e * c_e - s_e * s_e) * cxy_e

    err1 = torch.cat([ex_b, torch.sqrt(torch.clamp(var_rphi_e, min=1e-4))], dim=-1).clamp(0.1, 200.0)
    err2 = torch.cat([ey_b, torch.sqrt(torch.clamp(var_r_e, min=1e-4))], dim=-1).clamp(0.1, 200.0)
    cov12 = torch.cat([cxy_b, cov_rphi_r_e], dim=-1)
    corr12 = (cov12 / (err1 * err2 + 1e-4)).clamp(-0.95, 0.95)

    # Effective radius for cm-weighted azimuthal loss
    r_eff = torch.cat(
        [
            _cached_const("barrel_r", BARREL_RADII, trk7.device, trk7.dtype).view(1, N_BARREL).expand(trk7.shape[0], -1),
            r_hit[:, N_BARREL:].clamp(30.0, 800.0),
        ],
        dim=-1,
    )

    return {
        "valid": prop_valid.float(),
        "cos_dphi": cos_dphi,
        "sin_dphi": sin_dphi,
        "coord2": coord2,
        "u_r": u_r,
        "u_phi": u_phi,
        "u_z": u_z,
        "log_p_ratio": log_p_ratio,
        "log_err1": torch.log(err1),
        "log_err2": torch.log(err2),
        "corr12": corr12,
        "r_eff": r_eff,
        "x": prop_x,
        "y": prop_y,
        "z": prop_z,
    }


def build_oracle_prop_outputs(
    trk7: torch.Tensor,
    prop_valid: torch.Tensor,
    prop_x: torch.Tensor,
    prop_y: torch.Tensor,
    prop_z: torch.Tensor,
    prop_px: torch.Tensor,
    prop_py: torch.Tensor,
    prop_pz: torch.Tensor,
    prop_err_x: torch.Tensor,
    prop_err_y: torch.Tensor,
    prop_cov_xy: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Convert raw CMSSW SteppingHelix prop_* [N, 10] arrays into decode_prop_outputs() schema."""
    tgt = encode_prop_targets(
        trk7, prop_valid, prop_x, prop_y, prop_z, prop_px, prop_py, prop_pz, prop_err_x, prop_err_y, prop_cov_xy
    )
    p_surf = torch.sqrt(prop_px * prop_px + prop_py * prop_py + prop_pz * prop_pz + 1e-8)
    return {
        "x": prop_x,
        "y": prop_y,
        "z": prop_z,
        "dir_x": prop_px / p_surf,
        "dir_y": prop_py / p_surf,
        "dir_z": prop_pz / p_surf,
        "err1": torch.exp(tgt["log_err1"]),
        "err2": torch.exp(tgt["log_err2"]),
        "p_reach": prop_valid.float(),
    }


def decode_prop_outputs(raw: torch.Tensor, aux: dict[str, torch.Tensor], is_log_prob: bool = False) -> dict[str, torch.Tensor]:
    """Decode model output [..., 10, 11] into global 3D positions, directions, local errors, and reach prob.

    100% pure tensor ops (ONNX opset 17 safe).
    """
    device, dtype = raw.device, raw.dtype
    reach_raw = raw[..., 0]
    p_reach = torch.exp(reach_raw.clamp(-20.0, 0.0)) if is_log_prob else torch.sigmoid(reach_raw)

    # Unit-normalize (cos_dphi, sin_dphi)
    c_raw = raw[..., 1]
    s_raw = raw[..., 2]
    norm_cs = torch.sqrt(c_raw * c_raw + s_raw * s_raw + 1e-6)
    cos_dphi = c_raw / norm_cs
    sin_dphi = s_raw / norm_cs

    cos_phi0 = aux["cos_phi0"].unsqueeze(-1)
    sin_phi0 = aux["sin_phi0"].unsqueeze(-1)
    cos_phi = cos_phi0 * cos_dphi - sin_phi0 * sin_dphi
    sin_phi = sin_phi0 * cos_dphi + cos_phi0 * sin_dphi

    coord2 = raw[..., 3]
    barrel_r = _cached_const("barrel_r", BARREL_RADII, device, dtype).view(*([1] * (raw.ndim - 2)), N_BARREL)
    endcap_z_abs = _cached_const("endcap_z", ENDCAP_ABS_Z, device, dtype).view(*([1] * (raw.ndim - 2)), N_ENDCAP)

    r_endcap = (coord2[..., N_BARREL:] * ENDCAP_R_SCALE).clamp(10.0, 850.0)
    r_all = torch.cat([barrel_r.expand_as(coord2[..., :N_BARREL]), r_endcap], dim=-1)

    z_barrel = coord2[..., :N_BARREL] * BARREL_Z_SCALE
    z_endcap = aux["pz_sign"].unsqueeze(-1) * endcap_z_abs
    z_all = torch.cat([z_barrel, z_endcap], dim=-1)

    x_all = r_all * cos_phi
    y_all = r_all * sin_phi

    # Unit-normalize local direction (u_r, u_phi, u_z) and rotate back to global (dx, dy, dz)
    u_raw = raw[..., 4:7]
    u_local = F.normalize(u_raw, dim=-1, eps=1e-6)
    u_r, u_phi, u_z = u_local[..., 0], u_local[..., 1], u_local[..., 2]
    dir_x = u_r * cos_phi - u_phi * sin_phi
    dir_y = u_r * sin_phi + u_phi * cos_phi
    dir_z = u_z

    log_p_ratio = raw[..., 7].clamp(-6.0, 0.5)
    log_err1 = raw[..., 8].clamp(-2.3, 5.3)
    log_err2 = raw[..., 9].clamp(-2.3, 5.3)
    corr12 = 0.95 * torch.tanh(raw[..., 10])

    return {
        "reach_raw": reach_raw,
        "p_reach": p_reach,
        "cos_dphi": cos_dphi,
        "sin_dphi": sin_dphi,
        "coord2": coord2,
        "u_r": u_r,
        "u_phi": u_phi,
        "u_z": u_z,
        "log_p_ratio": log_p_ratio,
        "log_err1": log_err1,
        "log_err2": log_err2,
        "corr12": corr12,
        "err1": torch.exp(log_err1),
        "err2": torch.exp(log_err2),
        "x": x_all,
        "y": y_all,
        "z": z_all,
        "r": r_all,
        "dir_x": dir_x,
        "dir_y": dir_y,
        "dir_z": dir_z,
    }


def assign_segment_surface(seg_pos: torch.Tensor, seg_subdet: torch.Tensor) -> torch.Tensor:
    """Assign each segment (x, y, z) + subdet (0=DT, 1=CSC, 2=GEM/ME0) to canonical surface index 0..9."""
    r = torch.sqrt(seg_pos[..., 0] ** 2 + seg_pos[..., 1] ** 2 + 1e-8)
    az = torch.abs(seg_pos[..., 2])

    # DT: 0..3 by radius
    dt_s = (r >= 475.0).long() + (r >= 570.0).long() + (r >= 675.0).long()
    # CSC: 5..9 by |z|
    csc_s = 5 + (az >= 650.0).long() + (az >= 760.0).long() + (az >= 880.0).long() + (az >= 980.0).long()
    # GEM (ME0): 4
    gem_s = torch.full_like(dt_s, 4)

    s = torch.where(seg_subdet == 0, dt_s, torch.where(seg_subdet == 1, csc_s, gem_s))
    return s
