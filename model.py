"""WattScan: event-selective state space scanning with window attention
for non-intrusive load monitoring (NILM) in smart homes.

Reference implementation accompanying the manuscript draft
"Event-Selective State Space Scanning With Window Attention for
Non-Intrusive Load Monitoring in Smart Homes"
(IEEE Transactions on Consumer Electronics draft, 2026-12-13).

Core components, following the paper:
  * Event router: per time token, a soft assignment over K event bands from
    power-derivative and harmonic features; the expected band coordinate
    s_t conditions the causal selective scan.
  * Causal selective state space scan (diagonal A, zero-order-hold
    discretization): steady-state tokens get a smaller step size Delta
    (long memory for appliance-state context), switching-event tokens a
    larger Delta (state reset, edge localization). Causal, so it can run
    always-on streaming on a smart-home gateway.
  * Causal window attention localizing switching edges inside short windows.
  * Learned gate fusing scan and attention outputs.
  * Cross-scale state exchange: minute/hour-scale compressed states are
    projected into second-scale event features through zero-initialized
    scalars gamma.
  * Per-appliance state (on/off) and power heads.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BandRouter(nn.Module):
    """Soft assignment over K bands -> expected band coordinate s in [0, 1]."""

    def __init__(self, dim: int, cond_dim: int, num_bands: int = 8):
        super().__init__()
        self.num_bands = num_bands
        self.net = nn.Sequential(
            nn.Linear(dim + cond_dim, dim), nn.SiLU(), nn.Linear(dim, num_bands)
        )
        self.register_buffer("centers", torch.linspace(0.0, 1.0, num_bands))

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        """x: (B, L, D), cond: (B, L, cond_dim) -> pi (B, L, K), s (B, L)."""
        pi = F.softmax(self.net(torch.cat([x, cond], dim=-1)), dim=-1)
        s = pi @ self.centers
        return pi, s


class SelectiveScan1D(nn.Module):
    """Input-dependent (Mamba-style) selective scan over one sequence.

    Delta_t, B_t, C_t are functions of the token and of the router
    coordinate s_t: larger s (foveal / high texture) -> larger Delta.
    """

    def __init__(self, dim: int, state_dim: int = 16, delta_scale: float = 2.0):
        super().__init__()
        self.dim = dim
        self.state_dim = state_dim
        self.delta_scale = delta_scale
        # Diagonal A with negative entries, parameterized in log space.
        a = torch.arange(1, state_dim + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(a).repeat(dim, 1))
        self.D = nn.Parameter(torch.ones(dim))
        self.in_proj = nn.Linear(dim, dim)
        self.dt_proj = nn.Linear(dim, dim)
        self.B_proj = nn.Linear(dim, state_dim)
        self.C_proj = nn.Linear(dim, state_dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, s: torch.Tensor):
        """x: (B, L, D), s: (B, L) in [0, 1]. Returns y (B, L, D), state (B, D, N)."""
        bsz, length, dim = x.shape
        u = F.silu(self.in_proj(x))
        # Step size: base term from token, warped by router coordinate.
        delta = F.softplus(self.dt_proj(x) + self.delta_scale * (s.unsqueeze(-1) - 0.5))
        delta = delta.clamp(max=2.0)  # numerical safety for the recurrence
        B = self.B_proj(x)  # (B, L, N)
        C = self.C_proj(x)  # (B, L, N)
        A = -torch.exp(self.A_log)  # (D, N), negative
        h = torch.zeros(bsz, dim, self.state_dim, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(length):
            dt = delta[:, t]  # (B, D)
            dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0))  # (B, D, N)
            dB_u = (dt * u[:, t]).unsqueeze(-1) * B[:, t].unsqueeze(1)  # (B, D, N)
            h = dA * h + dB_u
            y = (h * C[:, t].unsqueeze(1)).sum(dim=-1) + self.D * u[:, t]
            ys.append(y)
        return self.out_proj(torch.stack(ys, dim=1)), h




class CausalWindowAttention(nn.Module):
    """Multi-head self-attention inside non-overlapping causal windows."""

    def __init__(self, dim: int, window: int = 16, num_heads: int = 4):
        super().__init__()
        self.window = window
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor):
        """x: (B, T, D); T must be divisible by the window size."""
        bsz, length, dim = x.shape
        w = self.window
        assert length % w == 0, "sequence length must be divisible by window"
        tiles = x.reshape(bsz, length // w, w, dim).reshape(-1, w, dim)
        mask = torch.triu(torch.ones(w, w, device=x.device, dtype=torch.bool),
                          diagonal=1)
        out, _ = self.attn(tiles, tiles, tiles, attn_mask=mask,
                           need_weights=False)
        return out.reshape(bsz, length, dim)


class WattScanBlock(nn.Module):
    """One causal stage: event router + selective scan + window attention."""

    def __init__(self, dim: int, state_dim: int = 16, window: int = 16,
                 num_bands: int = 8, cond_dim: int = 3):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.router = BandRouter(dim, cond_dim, num_bands)
        self.scan = SelectiveScan1D(dim, state_dim)
        self.window_attn = CausalWindowAttention(dim, window)
        self.gate = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(),
                                 nn.Linear(4 * dim, dim))
        # Cross-scale state exchange: zero-init gamma, as in the paper.
        self.gamma = nn.Parameter(torch.zeros(1))
        self.state_proj = nn.Linear(dim, dim)

    def forward(self, x, cond, coarse_state=None):
        """x: (B, T, D), cond: (B, T, cond_dim), coarse_state: (B, D)."""
        if coarse_state is not None:
            x = x + self.gamma * self.state_proj(coarse_state).unsqueeze(1)
        xn = self.norm1(x)
        _, s = self.router(xn, cond)
        y_ssm, state = self.scan(xn, s)
        y_att = self.window_attn(xn)
        g = torch.sigmoid(self.gate(xn))
        x = x + g * y_ssm + (1.0 - g) * y_att
        x = x + self.ffn(self.norm2(x))
        return x, s, state.mean(dim=-1)  # compressed state summary (B, D)


class WattScan(nn.Module):
    """Aggregate-power NILM network with second/minute/hour scales.

    Input : aggregate features (B, T, in_dim) -- e.g. active power, reactive
            power, and harmonic magnitudes, normalized; T divisible by
            window * coarse_factor**2 for the default three scales.
    Output: dict with state_logits (B, T, A), power (B, T, A) >= 0,
            band coordinate s (B, T) from the finest scale.
    """

    def __init__(self, in_dim: int = 4, dim: int = 64, num_appliances: int = 5,
                 state_dim: int = 16, window: int = 16, coarse_factor: int = 4):
        super().__init__()
        self.coarse_factor = coarse_factor
        self.stem = nn.Conv1d(in_dim, dim, kernel_size=5, padding=4)
        self.fine = WattScanBlock(dim, state_dim, window)
        self.minute = WattScanBlock(dim, state_dim, window)
        self.hour = WattScanBlock(dim, state_dim, window)
        self.state_head = nn.Linear(dim, num_appliances)
        self.power_head = nn.Linear(dim, num_appliances)

    @staticmethod
    def _conditioning(feats):
        """Per-token conditioning: derivative, level, local variability."""
        power = feats[:, :, 0]
        deriv = torch.cat([torch.zeros_like(power[:, :1]),
                           power[:, 1:] - power[:, :-1]], dim=1)
        deriv = deriv / (deriv.abs().amax(dim=1, keepdim=True) + 1e-6)
        level = power / (power.abs().amax(dim=1, keepdim=True) + 1e-6)
        var = F.avg_pool1d((power - level).pow(2).unsqueeze(1), 5,
                           stride=1, padding=2).squeeze(1)
        return torch.stack([deriv, level, var], dim=-1)

    def _downsample(self, x, cond):
        f = self.coarse_factor
        bsz, length, dim = x.shape
        x = x.reshape(bsz, length // f, f, dim).mean(dim=2)
        cond = cond.reshape(bsz, length // f, f, -1).mean(dim=2)
        return x, cond

    def forward(self, feats):
        cond = self._conditioning(feats)
        # Causal depthwise-style stem: left padding only, trimmed to length.
        x = self.stem(feats.transpose(1, 2))[:, :, :feats.shape[1]]
        x = x.transpose(1, 2)
        # Coarse scales first so their states can be exchanged downward.
        x_min, cond_min = self._downsample(x, cond)
        x_hr, cond_hr = self._downsample(x_min, cond_min)
        _, _, hour_state = self.hour(x_hr, cond_hr)
        _, _, minute_state = self.minute(x_min, cond_min, hour_state)
        x, s, _ = self.fine(x, cond, minute_state)
        return {
            "state_logits": self.state_head(x),
            "power": F.softplus(self.power_head(x)),
            "s": s,
        }


def wattscan_loss(out, gt_state, gt_power, event_score=None,
                  aux_weight: float = 0.1):
    """State BCE + power L1 + router event auxiliary loss.

    gt_state: (B, T, A) in {0, 1}; gt_power: (B, T, A) >= 0 (normalized).
    event_score: (B, T) in [0, 1] from labeled switching instants; defaults
    to any-appliance state change.
    """
    state_loss = F.binary_cross_entropy_with_logits(out["state_logits"], gt_state)
    power_loss = F.l1_loss(out["power"], gt_power)
    if event_score is None:
        change = (gt_state[:, 1:] != gt_state[:, :-1]).any(dim=-1).float()
        event_score = torch.cat([torch.zeros_like(change[:, :1]), change], dim=1)
    aux = F.mse_loss(out["s"], event_score)
    total = state_loss + power_loss + aux_weight * aux
    parts = {"state": state_loss.detach(), "power": power_loss.detach(),
             "aux": aux.detach()}
    return total, parts


if __name__ == "__main__":
    model = WattScan(in_dim=4, dim=32, num_appliances=5)
    feats = torch.rand(2, 256, 4)
    out = model(feats)
    print({k: tuple(v.shape) for k, v in out.items()})
