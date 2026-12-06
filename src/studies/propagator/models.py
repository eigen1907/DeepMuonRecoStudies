"""All-Station Neural Surrogate Propagator (ResMLPPropagator)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.propagator.physics import (
    N_BARREL,
    N_SURFACES,
    OUT_DIM,
    TrackPhysicsFrontend,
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
    """Parallel 10-surface Pre-LN Residual MLP surrogate for SteppingHelixPropagator."""

    is_log_prob = False

    def __init__(self, hidden_dim: int = 128, num_blocks: int = 4, dropout: float = 0.0):
        super().__init__()
        self.frontend = TrackPhysicsFrontend()
        self.in_proj = nn.Linear(self.frontend.out_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, N_SURFACES * OUT_DIM)

        # Initialize (cos_dphi, sin_dphi) bias near (1, 0) and main surface direction near 1
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            b = self.head.bias.view(N_SURFACES, OUT_DIM)
            b[:, 1] = 1.0  # cos_dphi ~ 1
            b[:N_BARREL, 4] = 1.0  # u_r ~ 1
            b[N_BARREL:, 6] = 1.0  # u_z ~ 1

    def forward(self, trk7: torch.Tensor) -> dict[str, torch.Tensor]:
        feats, _, aux = self.frontend(trk7)
        h = self.in_proj(feats)
        for blk in self.blocks:
            h = blk(h)
        raw = self.head(self.out_norm(h)).view(*trk7.shape[:-1], N_SURFACES, OUT_DIM)
        out = decode_prop_outputs(raw, aux, is_log_prob=False)
        out["aux_loss"] = trk7.new_zeros(())
        return out


def build_propagator(arch: str = "resmlp", **kwargs) -> nn.Module:
    if arch == "resmlp":
        cfg = {"hidden_dim": 128, "num_blocks": 4, **kwargs}
        return ResMLPPropagator(**cfg)
    raise ValueError(f"Unknown propagator architecture: {arch!r} (supported: 'resmlp')")
