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


ML_SCALE = 20.0  # the moves-left head predicts plies / ML_SCALE


class PVNet(nn.Module):
    """Input [B, 19, rows, cols] (canonical frame, see docs/encoding.md).

    Outputs policy logits [B, 11 * rows * cols], WDL logits [B, 3] (win, draw, loss from
    the side to move's point of view) and moves left [B] (expected plies to the end)."""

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
        self.ml_fc = nn.Sequential(nn.Linear(cfg.value_channels * n, cfg.value_hidden), nn.ReLU(), nn.Linear(cfg.value_hidden, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.blocks(self.stem(x))
        p = self.p_fc(self.p_conv(h).flatten(1))
        vh = self.v_conv(h).flatten(1)
        v = self.v_fc(vh)
        ml = F.softplus(self.ml_fc(vh).squeeze(1)) * ML_SCALE
        return p, v, ml

    @staticmethod
    def scalar_value(wdl_logits: torch.Tensor) -> torch.Tensor:
        pr = torch.softmax(wdl_logits.float(), dim=1)
        return pr[:, 0] - pr[:, 2]


def load_weights(model: PVNet, state: dict) -> list[str]:
    """Loads a state dict; checkpoints from before the moves-left head are accepted (the
    head then starts from its random initialisation).  Returns the missing keys."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if not k.startswith("ml_fc.")] + list(unexpected)
    if bad:
        raise RuntimeError(f"checkpoint does not match the model: {bad[:5]}")
    return list(missing)


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
