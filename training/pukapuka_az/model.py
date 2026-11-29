"""Policy + value residual network."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import core
from .config import ModelConfig


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class PVNet(nn.Module):
    """Input [B, 19, rows, cols] (canonical frame, see docs/encoding.md).

    Outputs policy logits [B, 11 * rows * cols] and WDL logits [B, 3] (win, draw, loss
    from the side to move's point of view)."""

    def __init__(self, cols: int, rows: int, cfg: ModelConfig):
        super().__init__()
        self.cols, self.rows = cols, rows
        n = cols * rows
        ch = cfg.channels
        self.stem = nn.Sequential(nn.Conv2d(core.NUM_PLANES, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(ch) for _ in range(cfg.blocks)])
        self.p_conv = nn.Sequential(nn.Conv2d(ch, cfg.policy_channels, 1, bias=False), nn.BatchNorm2d(cfg.policy_channels), nn.ReLU())
        self.p_fc = nn.Linear(cfg.policy_channels * n, core.num_actions(cols, rows))
        self.v_conv = nn.Sequential(nn.Conv2d(ch, cfg.value_channels, 1, bias=False), nn.BatchNorm2d(cfg.value_channels), nn.ReLU())
        self.v_fc = nn.Sequential(nn.Linear(cfg.value_channels * n, cfg.value_hidden), nn.ReLU(), nn.Linear(cfg.value_hidden, 3))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks(self.stem(x))
        p = self.p_fc(self.p_conv(h).flatten(1))
        v = self.v_fc(self.v_conv(h).flatten(1))
        return p, v

    @staticmethod
    def scalar_value(wdl_logits: torch.Tensor) -> torch.Tensor:
        pr = torch.softmax(wdl_logits.float(), dim=1)
        return pr[:, 0] - pr[:, 2]


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
