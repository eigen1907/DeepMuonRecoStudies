"""All-Station Cylindrical Neural Surrogate Propagator (ResMLPPropagator, D_outer_alpha)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.propagator.physics import (
    N_BARREL,
    N_SURFACES,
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
    """Parallel 10-surface Pre-LN Residual MLP surrogate (D_outer_alpha cylindrical representation).

    Input:  ocyl7 [..., 7] = (r, phi, z, p_r, p_phi, p_z, q) from track_outer_*
    Output: dict of [..., 10] tensors: (r, phi, z, d_r, d_phi, d_z, err_r, err_phi, err_z, p_reach) + Cartesian aliases.
    """

    is_log_prob = False
    input_repr = "outer_cyl_alpha"

    def __init__(self, hidden_dim: int = 128, num_blocks: int = 4, dropout: float = 0.0):
        super().__init__()
        self.frontend = OuterCylFrontend()
        self.in_proj = nn.Linear(self.frontend.out_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, N_SURFACES * OUT_DIM)

        # Initialize primary outward direction component near 1 (d_r for barrel, d_z for endcap)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            b = self.head.bias.view(N_SURFACES, OUT_DIM)
            b[:N_BARREL, 3] = 1.0  # d_r ~ 1
            b[N_BARREL:, 5] = 1.0  # d_z ~ 1

    def forward(self, ocyl7: torch.Tensor) -> dict[str, torch.Tensor]:
        feats, aux = self.frontend(ocyl7)
        h = self.in_proj(feats)
        for blk in self.blocks:
            h = blk(h)
        raw = self.head(self.out_norm(h)).view(*ocyl7.shape[:-1], N_SURFACES, OUT_DIM)
        out = decode_prop_outputs(raw, aux)
        out["aux_loss"] = ocyl7.new_zeros(())
        return out


def build_propagator(arch: str = "resmlp", **kwargs) -> nn.Module:
    if arch == "resmlp":
        cfg = {"hidden_dim": 128, "num_blocks": 4, **kwargs}
        return ResMLPPropagator(**cfg)
    raise ValueError(f"Unknown propagator architecture: {arch!r} (supported: 'resmlp')")
