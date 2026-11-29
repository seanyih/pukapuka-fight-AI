"""Replay buffer (in memory, persisted as .npz so that training can be resumed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

KEYS = ("planes", "policy", "value", "moves_left", "moves_left_mask")


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return 0 if not self.data else len(self.data["value"])

    @staticmethod
    def _complete(samples: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        n = len(samples["value"])
        out = {k: samples[k] for k in KEYS if k in samples}
        if "moves_left" not in out:  # e.g. replay files written before the moves-left head
            out["moves_left"] = np.zeros(n, np.float32)
            out["moves_left_mask"] = np.zeros(n, np.float32)
        elif "moves_left_mask" not in out:
            out["moves_left_mask"] = np.ones(n, np.float32)
        return out

    def add(self, samples: dict[str, np.ndarray]) -> None:
        if not samples or len(samples["value"]) == 0:
            return
        samples = self._complete(samples)
        if not self.data:
            self.data = {k: samples[k].copy() for k in KEYS}
        else:
            self.data = {k: np.concatenate([self.data[k], samples[k]]) for k in KEYS}
        if len(self) > self.capacity:
            cut = len(self) - self.capacity
            self.data = {k: v[cut:] for k, v in self.data.items()}

    def sample(self, batch: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = rng.integers(0, len(self), size=batch)
        return {k: v[idx] for k, v in self.data.items()}

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **self.data)  # uncompressed: compressing ~1 GB every iteration is too slow
        tmp.replace(path)

    def load(self, path: Path) -> None:
        if path.exists():
            with np.load(path) as z:
                self.data = self._complete({k: z[k] for k in z.files})
