"""All-Station Cylindrical Neural Surrogate Propagator (ResMLPPropagator, 22-dim eta-Fourier + Split 2-Head)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.propagator.physics import (
    N_BARREL,
    N_ENDCAP,
    OUT_DIM,
    OuterCylFrontend,
    decode_prop_outputs,
)


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        h = self.fc2(self.drop(h))
        return x + h


class ResMLPPropagator(nn.Module):
    """Pre-LN Residual MLP surrogate with 22-dim eta-Fourier frontend and explicit Barrel/Endcap heads.

    Input:  ocyl7 [..., 7] = (r, phi, z, p_r, p_phi, p_z, q) from track_outer_*
    Heads:
      - barrel_head [..., 4, 8]: (reach, dphi, z, dir_r, dir_phi, dir_z, log_err_phi, log_err_z)
      - endcap_head [..., 6, 8]: (reach, dphi, r, dir_r, dir_phi, dir_z, log_err_phi, log_err_r)
    Output: dict of [..., 10] cylindrical + Cartesian tensors.
    """

    is_log_prob = False
    input_repr = "outer_cyl_eta16_split2head"

    def __init__(self, hidden_dim: int = 128, num_blocks: int = 4, dropout: float = 0.0):
        super().__init__()
        self.frontend = OuterCylFrontend()
        self.in_proj = nn.Linear(self.frontend.out_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.barrel_head = nn.Linear(hidden_dim, N_BARREL * OUT_DIM)
        self.endcap_head = nn.Linear(hidden_dim, N_ENDCAP * OUT_DIM)

        # Initialize primary outward direction component near 1 (dir_r for barrel, dir_z for endcap)
        nn.init.zeros_(self.barrel_head.bias)
        nn.init.zeros_(self.endcap_head.bias)
        with torch.no_grad():
            self.barrel_head.bias.view(N_BARREL, OUT_DIM)[:, 3] = 1.0  # dir_r ~ 1
            self.endcap_head.bias.view(N_ENDCAP, OUT_DIM)[:, 5] = 1.0  # dir_z ~ 1

    def forward(self, ocyl7: torch.Tensor) -> dict[str, torch.Tensor]:
        feats, aux = self.frontend(ocyl7)
        h = self.in_proj(feats)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        barrel_raw = self.barrel_head(h).view(*ocyl7.shape[:-1], N_BARREL, OUT_DIM)
        endcap_raw = self.endcap_head(h).view(*ocyl7.shape[:-1], N_ENDCAP, OUT_DIM)
        out = decode_prop_outputs(barrel_raw, endcap_raw, aux)
        out["aux_loss"] = ocyl7.new_zeros(())
        return out


def build_propagator(arch: str = "resmlp", **kwargs) -> nn.Module:
    if arch == "resmlp":
        cfg = {"hidden_dim": 128, "num_blocks": 4, **kwargs}
        return ResMLPPropagator(**cfg)
    raise ValueError(f"Unknown propagator architecture: {arch!r} (supported: 'resmlp')")
