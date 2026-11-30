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
            logits, wdl, ml = self.model(t)
        return logits.float(), PVNet.scalar_value(wdl), ml.float()

    @staticmethod
    def fetch(handle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return tuple(np.ascontiguousarray(h.cpu().numpy()) for h in handle)

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    if selfplay:
        c.reduced_start_prob = sp.reduced_start_prob
        c.reduced_start_max_remove = sp.reduced_start_max_remove
    c.moves_left_weight = sp.moves_left_weight
    c.moves_left_threshold = sp.moves_left_threshold
    c.moves_left_scale = sp.moves_left_scale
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
                on_progress: Callable[[], None] | None = None,
                should_stop: Callable[[], bool] | None = None) -> None:
    """Runs gather/evaluate/scatter until all engines are finished (or `should_stop()`).

    With one evaluator and several engines the GPU work of one engine overlaps the CPU
    tree search of the next.  `route(engine_index, slot_ids, root_sides)` may split a
    batch between several evaluators (arena games between two networks).  When
    `should_stop()` becomes true, outstanding evaluations are delivered and the function
    returns; games in progress are kept and continue on the next call."""
    pending: list = [None] * len(engines)
    while True:
        stopping = bool(should_stop and should_stop())
        busy = False
        for i, e in enumerate(engines):
            if pending[i] is not None:
                n, parts = pending[i]
                logits = np.empty((n, e.b.num_actions), np.float32)
                values = np.empty(n, np.float32)
                ml = np.empty(n, np.float32)
                for idx, ev, h in parts:
                    lg, v, m = NetEvaluator.fetch(h)
                    logits[idx], values[idx], ml[idx] = lg, v, m
                e.b.scatter(logits, values, n, ml)
                pending[i] = None
            if stopping or e.b.finished():
                continue
            busy = True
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
        if not busy and all(p is None for p in pending):
            return


@dataclass
class SelfPlayResult:
    samples: dict[str, np.ndarray]
    games: list[dict]
    seconds: float
    simulations: int


def default_threads(pipelines: int) -> int:
    import os
    return max(1, (os.cpu_count() or 2) - 1)


class SelfPlayRunner:
    """Continuous self-play: the engines keep running across training iterations, so an
    iteration never waits for its last few games (games in progress simply continue with
    the updated network in the next iteration)."""

    def __init__(self, model: PVNet, cfg: Config, device: torch.device, seed: int = 1):
        sp = cfg.selfplay
        self.ev = NetEvaluator(model, device, cfg.train.amp)
        mcfg = make_mcts_config(sp, selfplay=True)
        mcfg.threads = sp.threads if sp.threads > 0 else default_threads(sp.pipelines)
        k = max(1, sp.pipelines)
        self.engines = []
        for i in range(k):
            e = _Engine(cfg.cols, cfg.rows, max(1, sp.slots // k), mcfg, seed * 1000 + i)
            if sp.start_positions:
                e.b.set_start_positions(list(sp.start_positions))
            e.b.start_selfplay()  # no game limit
            self.engines.append(e)
        self.threads = self.engines[0].b.threads

    def finished_games(self) -> int:
        return sum(e.b.games_finished for e in self.engines)

    def simulations(self) -> int:
        return sum(e.b.simulations for e in self.engines)

    def run(self, num_games: int, verbose: bool = True) -> "SelfPlayResult":
        t0 = time.time()
        sims0 = self.simulations()
        target = self.finished_games() + num_games
        chunks: list[dict[str, np.ndarray]] = []
        games: list[dict] = []
        last = [t0]

        def progress():
            for e in self.engines:
                s = e.b.pop_samples()
                if len(s["value"]):
                    chunks.append(s)
                games.extend(e.b.pop_games())
            if verbose and time.time() - last[0] > 30:
                last[0] = time.time()
                print(f"  self-play: {len(games)}/{num_games} games, {sum(len(c['value']) for c in chunks)} samples, "
                      f"{(self.simulations() - sims0) / (time.time() - t0):.0f} sims/s", flush=True)

        run_engines(self.engines, self.ev, on_progress=progress, should_stop=lambda: self.finished_games() >= target)
        progress()
        samples = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]} if chunks else {}
        return SelfPlayResult(samples, games, time.time() - t0, self.simulations() - sims0)


def selfplay(model: PVNet, cfg: Config, num_games: int, device: torch.device, seed: int = 1,
             verbose: bool = True) -> SelfPlayResult:
    """One-shot self-play of `num_games` games (see SelfPlayRunner for continuous play)."""
    return SelfPlayRunner(model, cfg, device, seed).run(num_games, verbose)
