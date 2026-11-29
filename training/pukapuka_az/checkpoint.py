"""Checkpoint save/load helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import Config, from_dict
from .model import PVNet, load_weights


def save_checkpoint(path: Path, model: PVNet, cfg: Config, iteration: int, optimizer: Any = None, extra: dict | None = None) -> None:
    state = {
        "model": model.state_dict(),
        "config": cfg.to_dict(),
        "iteration": iteration,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "extra": extra or {},
        "format": 1,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def load_model(path: str | Path, device: torch.device | str = "cpu") -> tuple[PVNet, Config]:
    st = load_checkpoint(path, device)
    cfg = from_dict(st["config"])
    model = PVNet(cfg.cols, cfg.rows, cfg.model)
    load_weights(model, st["model"])
    model.to(device).eval()
    return model, cfg
