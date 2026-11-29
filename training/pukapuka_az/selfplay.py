"""Drives the C++ batched MCTS with a PyTorch network."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

from . import core
from .config import Config, SelfPlayConfig
from .model import PVNet


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class NetEvaluator:
    """Runs a PVNet on numpy batches; submit() is asynchronous on CUDA."""

    def __init__(self, model: PVNet, device: torch.device | str, amp: bool = True):
        device = torch.device(device)
        self.model = model.to(device).eval()
        self.device = device
        self.amp = amp and device.type == "cuda"

    @torch.inference_mode()
    def submit(self, x: np.ndarray):
        t = torch.from_numpy(x).to(self.device, non_blocking=True)
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
            logits, wdl = self.model(t)
        return logits.float(), PVNet.scalar_value(wdl)

    @staticmethod
    def fetch(handle) -> tuple[np.ndarray, np.ndarray]:
        logits, v = handle
        return np.ascontiguousarray(logits.cpu().numpy()), np.ascontiguousarray(v.cpu().numpy())

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.fetch(self.submit(x))


def make_mcts_config(sp: SelfPlayConfig, selfplay: bool = True) -> "core.MctsConfig":
    c = core.MctsConfig()
    c.simulations = sp.simulations
    c.cpuct_init = sp.cpuct_init
    c.cpuct_base = sp.cpuct_base
    c.fpu_reduction = sp.fpu_reduction
    c.dirichlet_alpha = sp.dirichlet_alpha
    c.dirichlet_frac = sp.dirichlet_frac
    c.add_noise = selfplay
    c.temperature_plies = sp.temperature_plies if selfplay else 0
    c.temperature = sp.temperature
    c.full_search_prob = sp.full_search_prob if selfplay else 1.0
    c.fast_simulations = sp.fast_simulations
    c.max_plies = sp.max_plies
    c.repetition_draw = sp.repetition_draw
    c.random_opening_plies = sp.random_opening_plies if selfplay else 0
    c.reuse_tree = sp.reuse_tree
    return c


class _Engine:
    def __init__(self, cols, rows, slots, mcfg, seed):
        self.b = core.BatchMcts(cols, rows, slots, mcfg, seed)
        self.feats = np.zeros((slots, core.NUM_PLANES, rows, cols), np.float32)
        self.slot_ids = np.zeros(slots, np.int32)
        self.sides = np.zeros(slots, np.int32)


EvalFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def run_engines(engines: Sequence[_Engine], evaluator: NetEvaluator | None,
                route: Callable[[int, np.ndarray, np.ndarray], list[tuple[np.ndarray, NetEvaluator]]] | None = None,
                on_progress: Callable[[], None] | None = None) -> None:
    """Runs gather/evaluate/scatter until all engines are finished.

    With one evaluator and several engines the GPU work of one engine overlaps the CPU
    tree search of the next.  `route(engine_index, slot_ids, root_sides)` may split a
    batch between several evaluators (arena games between two networks)."""
    pending: list = [None] * len(engines)
    active = True
    while active:
        active = False
        for i, e in enumerate(engines):
            if pending[i] is not None:
                n, parts = pending[i]
                logits = np.empty((n, e.b.num_actions), np.float32)
                values = np.empty(n, np.float32)
                for idx, ev, h in parts:
                    lg, v = NetEvaluator.fetch(h) if h is not None else (None, None)
                    logits[idx], values[idx] = lg, v
                e.b.scatter(logits, values, n)
                pending[i] = None
            if e.b.finished():
                continue
            active = True
            n = e.b.gather(e.feats, e.slot_ids, e.sides)
            if n == 0:
                continue
            x = e.feats[:n]
            if route is None:
                parts = [(np.arange(n), evaluator, evaluator.submit(x))]
            else:
                parts = [(idx, ev, ev.submit(np.ascontiguousarray(x[idx]))) for idx, ev in route(i, e.slot_ids[:n], e.sides[:n]) if len(idx)]
            pending[i] = (n, parts)
        if on_progress:
            on_progress()


@dataclass
class SelfPlayResult:
    samples: dict[str, np.ndarray]
    games: list[dict]
    seconds: float
    simulations: int


def selfplay(model: PVNet, cfg: Config, num_games: int, device: torch.device, seed: int = 1,
             verbose: bool = True) -> SelfPlayResult:
    sp = cfg.selfplay
    ev = NetEvaluator(model, device, cfg.train.amp)
    mcfg = make_mcts_config(sp, selfplay=True)
    k = max(1, sp.pipelines)
    engines = []
    for i in range(k):
        e = _Engine(cfg.cols, cfg.rows, max(1, sp.slots // k), mcfg, seed * 1000 + i)
        e.b.set_game_limit(num_games // k + (1 if i < num_games % k else 0))
        e.b.start_selfplay()
        engines.append(e)
    t0 = time.time()
    chunks: list[dict[str, np.ndarray]] = []
    games: list[dict] = []
    last = [t0]

    def progress():
        for e in engines:
            s = e.b.pop_samples()
            if len(s["value"]):
                chunks.append(s)
            games.extend(e.b.pop_games())
        if verbose and time.time() - last[0] > 30:
            last[0] = time.time()
            print(f"  self-play: {len(games)}/{num_games} games, {sum(len(c['value']) for c in chunks)} samples, "
                  f"{sum(e.b.simulations for e in engines) / (time.time() - t0):.0f} sims/s", flush=True)

    run_engines(engines, ev, on_progress=progress)
    progress()
    samples = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]} if chunks else {}
    return SelfPlayResult(samples, games, time.time() - t0, sum(e.b.simulations for e in engines))
