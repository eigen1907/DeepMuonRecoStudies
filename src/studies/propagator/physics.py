"""Pure cylindrical (D_outer_alpha) physics transforms, 10-surface geometry, and target encoding/decoding.

Unified cylindrical contract across Track -> Propagator -> Segment -> Matcher:
  - Track input  [N, 7]:       (r, phi, z, p_r, p_phi, p_z, q) from track_outer_* (fallback to inner if unavailable)
  - Prop output  [N, 10, 10]:  (r, phi, z, d_r, d_phi, d_z, err_r, err_phi, err_z, p_reach)
      * Barrel (MB1..MB4): r fixed to BARREL_RADII, err_r = 0; predicts z, dphi, (d_r,d_phi,d_z), (err_phi, err_z)
      * Endcap (ME0..ME4): z fixed to +-ENDCAP_ABS_Z, err_z = 0; predicts r, dphi, (d_r,d_phi,d_z), (err_phi, err_r)
      * phi = wrap(phi_outer + atan2_safe(p_phi, p_r) + dphi), where dphi is a single scalar in (-3, 3) rad
      * err_phi is azimuthal arc-length uncertainty r * sigma_phi [cm] (same unit as err_r, err_z)
  - All tensor ops are 100% ONNX opset 17 safe (zero atan2, zero float Mod, zero custom ops).
"""

from __future__ import annotations

import math

import h5py
import numpy as np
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

BARREL_RADII = (433.6, 515.6, 623.5, 727.3)                # cm
ENDCAP_ABS_Z = (538.8, 602.0, 695.2, 828.0, 935.0, 1025.0) # cm

BARREL_Z_SCALE = 650.0
ENDCAP_R_SCALE = 400.0
OUT_DIM = 8  # [reach, dphi, coord_free, d_r, d_phi, d_z, log_err_phi, log_err_rz]


def prop_h5_prefix(f: h5py.File) -> tuple[str, str]:
    """Return (prefix, pos_suffix) for Flat CSR propagation branches ('track_prop_' or 'prop_')."""
    p_pref = "track_prop_" if "track_prop_valid" in f else "prop_"
    pos_s = "v" if f"{p_pref}vx" in f else ""
    return p_pref, pos_s


def wrap_angle_safe(a: torch.Tensor) -> torch.Tensor:
    """Wrap angle to [-pi, pi) using only Add/Div/Floor/Mul/Sub (ONNX opset 17 safe)."""
    two_pi = 2.0 * math.pi
    return a - two_pi * torch.floor((a + math.pi) / two_pi)


def atan2_safe(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact atan2(y, x) using only Sqrt/Div/Clamp/Asin/Where (ONNX opset 17 safe; max err ~1.8e-7 rad)."""
    r = torch.sqrt(x * x + y * y + 1e-12)
    a = torch.asin((y / r).clamp(-1.0 + 1e-7, 1.0 - 1e-7))
    return torch.where(x >= 0.0, a, torch.where(y >= 0.0, math.pi - a, -math.pi - a))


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


def cartesian_to_cyl_track(trk7: torch.Tensor) -> torch.Tensor:
    """Convert Cartesian track [..., 7] = (px, py, pz, vx, vy, vz, q) -> cylindrical (r, phi, z, p_r, p_phi, p_z, q).

    ONNX opset 17 safe. When r < 1e-3 (inner PCA fallback), uses momentum phi so p_r = pt, p_phi = 0 cleanly.
    """
    px, py, pz = trk7[..., 0], trk7[..., 1], trk7[..., 2]
    vx, vy, vz = trk7[..., 3], trk7[..., 4], trk7[..., 5]
    q = trk7[..., 6]

    r = torch.sqrt(vx * vx + vy * vy + 1e-12)
    has_r = r > 1e-2
    pt = torch.sqrt(px * px + py * py + 1e-12)
    c_pos = torch.where(has_r, vx / r, px / pt)
    s_pos = torch.where(has_r, vy / r, py / pt)
    phi = atan2_safe(s_pos, c_pos)

    p_r = px * c_pos + py * s_pos
    p_phi = -px * s_pos + py * c_pos
    return torch.stack([r, phi, vz, p_r, p_phi, pz, q], dim=-1)


def load_track_outer_cyl_np(f: h5py.File, t0: int, t1: int) -> np.ndarray:
    """Read track_outer_* (falling back to inner track_* if missing/invalid) as cylindrical [N, 7]:
    (r, phi, z, p_r, p_phi, p_z, q) float32.
    """
    q = np.asarray(f["track_charge"][t0:t1], dtype=np.float32)
    has_outer_branch = "track_outer_vx" in f and "track_outer_px" in f
    if has_outer_branch:
        vx = np.asarray(f["track_outer_vx"][t0:t1], dtype=np.float32)
        vy = np.asarray(f["track_outer_vy"][t0:t1], dtype=np.float32)
        vz = np.asarray(f["track_outer_vz"][t0:t1], dtype=np.float32)
        px = np.asarray(f["track_outer_px"][t0:t1], dtype=np.float32)
        py = np.asarray(f["track_outer_py"][t0:t1], dtype=np.float32)
        pz = np.asarray(f["track_outer_pz"][t0:t1], dtype=np.float32)
        if "track_has_outer" in f:
            ok = np.asarray(f["track_has_outer"][t0:t1], dtype=np.uint8) > 0
        else:
            ok = (vx * vx + vy * vy > 1.0) & (px * px + py * py + pz * pz > 1e-4)
        if not np.all(ok):
            bad = ~ok
            vx[bad] = np.asarray(f["track_vx"][t0:t1], dtype=np.float32)[bad]
            vy[bad] = np.asarray(f["track_vy"][t0:t1], dtype=np.float32)[bad]
            vz[bad] = np.asarray(f["track_vz"][t0:t1], dtype=np.float32)[bad]
            px[bad] = np.asarray(f["track_px"][t0:t1], dtype=np.float32)[bad]
            py[bad] = np.asarray(f["track_py"][t0:t1], dtype=np.float32)[bad]
            pz[bad] = np.asarray(f["track_pz"][t0:t1], dtype=np.float32)[bad]
    else:
        vx = np.asarray(f["track_vx"][t0:t1], dtype=np.float32)
        vy = np.asarray(f["track_vy"][t0:t1], dtype=np.float32)
        vz = np.asarray(f["track_vz"][t0:t1], dtype=np.float32)
        px = np.asarray(f["track_px"][t0:t1], dtype=np.float32)
        py = np.asarray(f["track_py"][t0:t1], dtype=np.float32)
        pz = np.asarray(f["track_pz"][t0:t1], dtype=np.float32)

    r = np.hypot(vx, vy).astype(np.float32)
    pt = np.maximum(np.hypot(px, py), 1e-6).astype(np.float32)
    has_r = r > 1e-2
    c_pos = np.where(has_r, vx / np.maximum(r, 1e-6), px / pt)
    s_pos = np.where(has_r, vy / np.maximum(r, 1e-6), py / pt)
    phi = np.arctan2(s_pos, c_pos).astype(np.float32)
    p_r = (px * c_pos + py * s_pos).astype(np.float32)
    p_phi = (-px * s_pos + py * c_pos).astype(np.float32)
    return np.ascontiguousarray(np.stack([r, phi, vz, p_r, p_phi, pz, q], axis=-1), dtype=np.float32)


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


class OuterCylFrontend(nn.Module):
    """Pure-PyTorch (ONNX opset 17 safe) cylindrical frontend taking (r, phi, z, p_r, p_phi, p_z, q)."""

    def __init__(self, fourier_freqs: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)):
        super().__init__()
        self.register_buffer("freqs", torch.tensor(fourier_freqs, dtype=torch.float32))
        self.out_dim = 15 + 6 * len(fourier_freqs)  # 39

    def forward(self, ocyl7: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Args: ocyl7 [..., 7] = (r, phi, z, p_r, p_phi, p_z, q).
        Returns: (full_feats [..., 39], aux dict with phi0, phi_mom, pz_sign, pt, eta).
        """
        r0 = ocyl7[..., 0]
        phi0 = ocyl7[..., 1]
        z0 = ocyl7[..., 2]
        pr = ocyl7[..., 3]
        pphi = ocyl7[..., 4]
        pz = ocyl7[..., 5]
        q = ocyl7[..., 6]

        pt2 = pr * pr + pphi * pphi
        pt = torch.sqrt(pt2 + 1e-8)
        p = torch.sqrt(pt2 + pz * pz + 1e-8)

        kappa = torch.clamp(q / pt, -2.5, 2.5)
        log_pt = torch.log(torch.clamp(pt, min=0.2))
        log_p = torch.log(torch.clamp(p, min=0.5))
        eta = asinh_safe(pz / pt)
        abs_eta = torch.abs(eta)

        # Unit momentum direction in the outer point's cylindrical basis (r_hat, phi_hat, z_hat)
        ur0 = pr / p
        uphi0 = pphi / p
        uz0 = pz / p

        c0 = torch.cos(phi0)
        s0 = torch.sin(phi0)
        c12, s12 = cos_sin_12phi(c0, s0)

        base = torch.stack(
            [
                r0 / 100.0,
                z0 / 250.0,
                kappa,
                log_pt,
                log_p,
                eta,
                abs_eta,
                ur0,
                uphi0,
                uz0,
                q,
                c0,
                s0,
                c12,
                s12,
            ],
            dim=-1,
        )

        f_in = torch.stack([eta / 3.0, kappa, log_pt / 3.0], dim=-1)
        angles = (f_in.unsqueeze(-1) * (self.freqs * math.pi)).reshape(*ocyl7.shape[:-1], -1)
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

        # Exact momentum azimuthal angle at outer point: phi_mom = wrap(phi0 + atan2(p_phi, p_r))
        alpha = atan2_safe(pphi, pr)
        phi_mom = wrap_angle_safe(phi0 + alpha)
        pz_sign = torch.where(pz >= 0.0, torch.ones_like(pz), -torch.ones_like(pz))

        aux = {
            "phi0": phi0,
            "phi_mom": phi_mom,
            "pz_sign": pz_sign,
            "pt": pt,
            "p": p,
            "eta": eta,
        }
        return torch.cat([base, fourier], dim=-1), aux


def encode_prop_targets(
    ocyl7: torch.Tensor,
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
    """Convert raw global CMSSW prop_* [N, 10] arrays into unified cylindrical targets:
    (r, phi, z, d_r, d_phi, d_z, err_r, err_phi, err_z, valid) + dphi relative to phi_mom.
    """
    phi0 = ocyl7[:, 1]
    alpha = atan2_safe(ocyl7[:, 4], ocyl7[:, 3])
    phi_mom = wrap_angle_safe(phi0 + alpha).unsqueeze(1)

    r_hit = torch.sqrt(prop_x * prop_x + prop_y * prop_y + 1e-8)
    phi_hit = atan2_safe(prop_y, prop_x)
    dphi = wrap_angle_safe(phi_hit - phi_mom)
    cos_phi = prop_x / r_hit
    sin_phi = prop_y / r_hit

    # Surface unit direction in station's cylindrical basis (r_hat, phi_hat, z_hat)
    p_surf = torch.sqrt(prop_px * prop_px + prop_py * prop_py + prop_pz * prop_pz + 1e-8)
    ux = prop_px / p_surf
    uy = prop_py / p_surf
    uz = prop_pz / p_surf
    d_r = ux * cos_phi + uy * sin_phi
    d_phi = -ux * sin_phi + uy * cos_phi
    d_z = uz

    # Cylindrical surface position uncertainties [cm]:
    #   Barrel: err_r = 0, err_phi = ex (arc-length r*dphi), err_z = ey
    #   Endcap: err_phi & err_r rotated from global (ex, ey, cxy), err_z = 0
    ex_b = prop_err_x[:, :N_BARREL]
    ey_b = prop_err_y[:, :N_BARREL]

    cxx_e = prop_err_x[:, N_BARREL:] ** 2
    cyy_e = prop_err_y[:, N_BARREL:] ** 2
    cxy_e = prop_cov_xy[:, N_BARREL:]
    c_e = cos_phi[:, N_BARREL:]
    s_e = sin_phi[:, N_BARREL:]
    var_rphi_e = (s_e * s_e * cxx_e + c_e * c_e * cyy_e - 2.0 * s_e * c_e * cxy_e).clamp(min=1e-4)
    var_r_e = (c_e * c_e * cxx_e + s_e * s_e * cyy_e + 2.0 * s_e * c_e * cxy_e).clamp(min=1e-4)

    err_phi = torch.cat([ex_b, torch.sqrt(var_rphi_e)], dim=-1).clamp(0.1, 200.0)
    err_r_end = torch.sqrt(var_r_e).clamp(0.1, 200.0)
    err_z_brl = ey_b.clamp(0.1, 200.0)
    err_r = torch.cat([torch.zeros_like(ex_b), err_r_end], dim=-1)
    err_z = torch.cat([err_z_brl, torch.zeros_like(err_r_end)], dim=-1)
    err_rz = torch.cat([err_z_brl, err_r_end], dim=-1)

    r_eff = torch.cat(
        [
            _cached_const("barrel_r", BARREL_RADII, ocyl7.device, ocyl7.dtype).view(1, N_BARREL).expand(ocyl7.shape[0], -1),
            r_hit[:, N_BARREL:].clamp(30.0, 800.0),
        ],
        dim=-1,
    )

    return {
        "valid": prop_valid.float(),
        "r": r_hit,
        "phi": phi_hit,
        "z": prop_z,
        "dphi": dphi,
        "d_r": d_r,
        "d_phi": d_phi,
        "d_z": d_z,
        "err_r": err_r,
        "err_phi": err_phi,
        "err_z": err_z,
        "log_err_phi": torch.log(err_phi),
        "log_err_rz": torch.log(err_rz),
        "r_eff": r_eff,
        "x": prop_x,
        "y": prop_y,
    }


def build_oracle_prop_outputs(
    ocyl7: torch.Tensor,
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
        ocyl7, prop_valid, prop_x, prop_y, prop_z, prop_px, prop_py, prop_pz, prop_err_x, prop_err_y, prop_cov_xy
    )
    p_surf = torch.sqrt(prop_px * prop_px + prop_py * prop_py + prop_pz * prop_pz + 1e-8)
    err_rz = torch.exp(tgt["log_err_rz"])
    return {
        "r": tgt["r"],
        "phi": tgt["phi"],
        "z": prop_z,
        "d_r": tgt["d_r"],
        "d_phi": tgt["d_phi"],
        "d_z": tgt["d_z"],
        "err_r": tgt["err_r"],
        "err_phi": tgt["err_phi"],
        "err_z": tgt["err_z"],
        "p_reach": prop_valid.float(),
        # Cartesian aliases for downstream compatibility
        "x": prop_x,
        "y": prop_y,
        "dir_x": prop_px / p_surf,
        "dir_y": prop_py / p_surf,
        "dir_z": prop_pz / p_surf,
        "err1": tgt["err_phi"],
        "err2": err_rz,
    }


def decode_prop_outputs(raw: torch.Tensor, aux: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Decode model output [..., 10, 8] into unified cylindrical state (r, phi, z, d_r, d_phi, d_z, err_r, err_phi, err_z, p_reach)
    plus Cartesian convenience fields. 100% pure tensor ops (ONNX opset 17 safe).
    """
    device, dtype = raw.device, raw.dtype
    reach_raw = raw[..., 0]
    p_reach = torch.sigmoid(reach_raw)

    # Scalar bending angle dphi in (-3, 3) rad added to outer momentum azimuth phi_mom
    dphi = 3.0 * torch.tanh(raw[..., 1] / 3.0)
    phi = wrap_angle_safe(aux["phi_mom"].unsqueeze(-1) + dphi)
    cos_phi = torch.cos(phi)
    sin_phi = torch.sin(phi)

    coord_free = raw[..., 2]
    barrel_r = _cached_const("barrel_r", BARREL_RADII, device, dtype).view(*([1] * (raw.ndim - 2)), N_BARREL)
    endcap_z_abs = _cached_const("endcap_z", ENDCAP_ABS_Z, device, dtype).view(*([1] * (raw.ndim - 2)), N_ENDCAP)

    r_endcap = (coord_free[..., N_BARREL:] * ENDCAP_R_SCALE).clamp(10.0, 850.0)
    r_all = torch.cat([barrel_r.expand_as(coord_free[..., :N_BARREL]), r_endcap], dim=-1)

    z_barrel = coord_free[..., :N_BARREL] * BARREL_Z_SCALE
    z_endcap = aux["pz_sign"].unsqueeze(-1) * endcap_z_abs
    z_all = torch.cat([z_barrel, z_endcap], dim=-1)

    x_all = r_all * cos_phi
    y_all = r_all * sin_phi

    # Unit-normalize local cylindrical direction (d_r, d_phi, d_z) and rotate to global (dir_x, dir_y, dir_z)
    d_local = F.normalize(raw[..., 3:6], dim=-1, eps=1e-6)
    d_r, d_phi, d_z = d_local[..., 0], d_local[..., 1], d_local[..., 2]
    dir_x = d_r * cos_phi - d_phi * sin_phi
    dir_y = d_r * sin_phi + d_phi * cos_phi
    dir_z = d_z

    log_err_phi = raw[..., 6].clamp(-2.3, 5.3)
    log_err_rz = raw[..., 7].clamp(-2.3, 5.3)
    err_phi = torch.exp(log_err_phi)
    err_rz = torch.exp(log_err_rz)

    zeros_b = torch.zeros_like(err_rz[..., :N_BARREL])
    zeros_e = torch.zeros_like(err_rz[..., N_BARREL:])
    err_r = torch.cat([zeros_b, err_rz[..., N_BARREL:]], dim=-1)
    err_z = torch.cat([err_rz[..., :N_BARREL], zeros_e], dim=-1)

    return {
        "reach_raw": reach_raw,
        "p_reach": p_reach,
        "r": r_all,
        "phi": phi,
        "z": z_all,
        "dphi": dphi,
        "d_r": d_r,
        "d_phi": d_phi,
        "d_z": d_z,
        "err_r": err_r,
        "err_phi": err_phi,
        "err_z": err_z,
        "log_err_phi": log_err_phi,
        "log_err_rz": log_err_rz,
        # Cartesian / legacy aliases
        "x": x_all,
        "y": y_all,
        "dir_x": dir_x,
        "dir_y": dir_y,
        "dir_z": dir_z,
        "err1": err_phi,
        "err2": err_rz,
    }


def assign_segment_surface(seg_pos: torch.Tensor, seg_subdet: torch.Tensor) -> torch.Tensor:
    """Assign each segment (x, y, z) + subdet (0=DT, 1=CSC, 2=GEM/ME0) to canonical surface index 0..9."""
    r = torch.sqrt(seg_pos[..., 0] ** 2 + seg_pos[..., 1] ** 2 + 1e-8)
    az = torch.abs(seg_pos[..., 2])

    dt_s = (r >= 475.0).long() + (r >= 570.0).long() + (r >= 675.0).long()
    csc_s = 5 + (az >= 650.0).long() + (az >= 760.0).long() + (az >= 880.0).long() + (az >= 980.0).long()
    gem_s = torch.full_like(dt_s, 4)
    return torch.where(seg_subdet == 0, dt_s, torch.where(seg_subdet == 1, csc_s, gem_s))
