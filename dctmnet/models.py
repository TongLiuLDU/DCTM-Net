from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

N_CLASSES = 8
RECORD_LENGTH = 2500
EXPECTED_PARAMETERS = {"DCTM-Net": 670760}


class DCTMResidualBlock(nn.Module):
    """1D Residual Block with 7x1 kernels."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 7, stride=stride, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 7, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
            if in_channels != out_channels or stride != 1
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + res, inplace=True)


class CBTM_Standard(nn.Module):
    """Cross-Branch Temporal Mixing: Short (k=5) + Long (k=17) depthwise convolutions.

    Exchanges multi-scale temporal context via point-wise residual projection.
    The final 1x1 projection is zero-initialized to guarantee identity at step 0.
    """

    def __init__(self, channels: int = 128, short_kernel: int = 5, long_kernel: int = 17) -> None:
        super().__init__()
        if short_kernel % 2 == 0 or long_kernel % 2 == 0:
            raise ValueError(f"Kernel sizes must be odd numbers, got short={short_kernel}, long={long_kernel}")
        paired = 2 * channels
        self.short = nn.Conv1d(paired, paired, short_kernel, padding=short_kernel // 2, groups=paired, bias=False)
        self.long = nn.Conv1d(paired, paired, long_kernel, padding=long_kernel // 2, groups=paired, bias=False)
        self.exchange = nn.Sequential(
            nn.Conv1d(2 * paired, channels, 1, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, paired, 1),
        )
        nn.init.zeros_(self.exchange[-1].weight)
        nn.init.zeros_(self.exchange[-1].bias)

    def forward(self, morphology: torch.Tensor, dynamics: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        joined = torch.cat((morphology, dynamics), dim=1)
        context = torch.cat((self.short(joined), self.long(joined)), dim=1)
        delta_m, delta_d = self.exchange(context).chunk(2, dim=1)
        return (morphology + delta_m, dynamics + delta_d)


class DCTMNet(nn.Module):
    """Differential Cross-Branch Temporal Mixing Network (DCTM-Net)."""

    def __init__(
        self,
        num_classes: int = N_CLASSES,
        tau: int = 8,
        *,
        dual_pool: bool = True,
        head_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.tau = int(tau)
        self.dual_pool = bool(dual_pool)

        kv = torch.zeros(1, 1, 2 * tau + 1)
        kv[0, 0, 0] = -1.0 / (2.0 * tau)
        kv[0, 0, -1] = 1.0 / (2.0 * tau)
        ka = torch.zeros(1, 1, 2 * tau + 1)
        ka[0, 0, 0] = 1.0 / tau ** 2
        ka[0, 0, tau] = -2.0 / tau ** 2
        ka[0, 0, -1] = 1.0 / tau ** 2
        self.register_buffer("kv", kv, persistent=False)
        self.register_buffer("ka", ka, persistent=False)

        self.pm = nn.Sequential(
            nn.Conv1d(1, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )
        self.pd = nn.Sequential(
            nn.Conv1d(2, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )
        self.m1 = DCTMResidualBlock(32, 32)
        self.m2 = DCTMResidualBlock(32, 64, stride=2)
        self.m3 = DCTMResidualBlock(64, 128, stride=2)
        self.d1 = DCTMResidualBlock(32, 32)
        self.d2 = DCTMResidualBlock(32, 64, stride=2)
        self.d3 = DCTMResidualBlock(64, 128, stride=2)
        self.cbtm = CBTM_Standard(128)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fm = nn.Sequential(nn.Linear(128, 128, bias=False), nn.BatchNorm1d(128), nn.ReLU(inplace=True))
        dyn_width = 256 if self.dual_pool else 128
        self.fd = nn.Sequential(nn.Linear(dyn_width, 128, bias=False), nn.BatchNorm1d(128), nn.ReLU(inplace=True))
        self.head = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(head_dropout),
            nn.Linear(128, num_classes),
        )

    def extract_differential_state(self, x: torch.Tensor) -> torch.Tensor:
        padded = F.pad(x, (self.tau, self.tau), mode="replicate")
        first = F.conv1d(padded, self.kv)
        second = F.conv1d(padded, self.ka)
        first = first / (first.std(dim=-1, keepdim=True) + 1e-05)
        second = second / (second.std(dim=-1, keepdim=True) + 1e-05)
        return torch.cat((first, second), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dynamics_input = self.extract_differential_state(x)
        m = self.m3(self.m2(self.m1(self.pm(x))))
        d = self.d3(self.d2(self.d1(self.pd(dynamics_input))))
        m, d = self.cbtm(m, d)
        fm = self.fm(self.avg_pool(m).squeeze(-1))
        d_feat = self.avg_pool(d).squeeze(-1)
        if self.dual_pool:
            d_feat = torch.cat((d_feat, torch.amax(d, dim=-1)), dim=1)
        fd = self.fd(d_feat)
        return self.head(torch.cat((fm, fd), dim=1))


def make_dctm(num_classes: int = N_CLASSES, tau: int = 8) -> DCTMNet:
    if tau < 1:
        raise ValueError("tau must be positive")
    return DCTMNet(num_classes, tau=tau, dual_pool=True, head_dropout=0.3)
