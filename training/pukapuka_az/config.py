"""Configuration (TOML files in training/configs/, overridable from the command line)."""
from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    blocks: int = 4          # residual blocks
    channels: int = 64       # filters per conv
    policy_channels: int = 32
    value_channels: int = 8
    value_hidden: int = 64


@dataclass
class SelfPlayConfig:
    slots: int = 2048                # games played in parallel (NN batch = slots / pipelines)
    pipelines: int = 2               # 2 = overlap CPU tree search with GPU inference
    threads: int = 0                 # CPU threads for the tree search (0 = all cores but one)
    simulations: int = 200
    cpuct_init: float = 1.25
    cpuct_base: float = 19652.0
    fpu_reduction: float = 0.25
    dirichlet_alpha: float = 0.3
    dirichlet_frac: float = 0.25
    temperature_plies: int = 12
    temperature: float = 1.0
    full_search_prob: float = 1.0    # <1 enables playout-cap randomisation
    fast_simulations: int = 50
    max_plies: int = 300
    repetition_draw: int = 3
    random_opening_plies: int = 2
    reuse_tree: bool = True
    # start positions: [] = the standard set-up.  List position strings (docs/rules.md) to
    # train on challenge set-ups, e.g. ["4x4 D..d/LTtw/WTtl/D..d - S", "4x4 ...."]
    start_positions: list = field(default_factory=list)
    reduced_start_prob: float = 0.0  # share of games with random pieces removed (unknown challenges)
    reduced_start_max_remove: int = 2  # up to this many non-Leader pieces removed per side
    # moves-left utility in the search (prefer fast wins / long resistance), see docs/encoding.md
    moves_left_weight: float = 0.1   # 0 = off
    moves_left_threshold: float = 0.5
    moves_left_scale: float = 20.0


@dataclass
class TrainConfig:
    iterations: int = 200
    games_per_iteration: int = 2048
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    sample_reuse: float = 4.0        # each new sample is used ~this many times
    replay_window: int = 400_000     # samples kept in the replay buffer
    min_replay: int = 20_000         # do not train before this many samples
    value_loss_weight: float = 1.0
    moves_left_loss_weight: float = 0.1
    mirror_augmentation: bool = True
    amp: bool = True                 # fp16 autocast on CUDA
    device: str = "auto"             # auto | cuda | cpu
    eval_every: int = 5              # iterations between evaluations (0 = never)
    eval_games: int = 64
    eval_simulations: int = 200
    eval_alphabeta_nodes: int = 20000
    export_every: int = 10           # iterations between ONNX exports (0 = never)
    # --- best model & automatic stopping (checked at every evaluation) ---
    gate_games: int = 100            # games vs the current best model (when no tablebase metric)
    gate_threshold: float = 0.55     # score needed to become the new best model
    eval_opening_plies: int = 4      # random opening plies in evaluation matches (each opening played with both colours)
    eval_start_positions: list = field(default_factory=list)  # set-ups for evaluation matches ([] = standard only)
    # final gate (no-tablebase runs): when training ends, best.pt plays `final_gate_games` games against the
    # strongest non-promoted candidate (runner_up.pt) and against latest.pt; a challenger scoring
    # >= final_gate_threshold replaces it.  0 games = off.  Also available as `pk-final`.
    final_gate_games: int = 400
    final_gate_threshold: float = 0.52
    patience: int = 8                # stop after this many evaluations without a new best (0 = never)
    target_tb_wdl_ok: float = 0.0    # 3x4 + tablebase: stop when MCTS wdl_ok reaches this (0 = off)
    tablebase: str = ""              # path to dobutsu.tb (3x4 only) for accuracy metrics
    tb_positions: int = 1000
    seed: int = 1


@dataclass
class Config:
    board: str = "4x3"               # "<cols>x<rows>": 4x3 (= 3x4 game) or 4x4
    out_dir: str = "runs/4x3"
    model: ModelConfig = field(default_factory=ModelConfig)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def cols(self) -> int:
        return int(self.board.lower().split("x")[0])

    @property
    def rows(self) -> int:
        return int(self.board.lower().split("x")[1])

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _merge(obj: Any, data: dict[str, Any]) -> None:
    for k, v in data.items():
        if not hasattr(obj, k):
            raise KeyError(f"unknown config key: {k}")
        cur = getattr(obj, k)
        if dataclasses.is_dataclass(cur):
            _merge(cur, v)
        else:
            setattr(obj, k, type(cur)(v) if cur is not None and not isinstance(cur, bool) else v)


def _parse_value(s: str) -> Any:
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    for t in (int, float):
        try:
            return t(s)
        except ValueError:
            pass
    return s


def load_config(path: str | None, overrides: list[str] | None = None) -> Config:
    cfg = Config()
    if path:
        with open(path, "rb") as f:
            _merge(cfg, tomllib.load(f))
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        parts = key.strip().split(".")
        target = cfg
        for p in parts[:-1]:
            target = getattr(target, p)
        if not hasattr(target, parts[-1]):
            raise KeyError(f"unknown config key: {key}")
        setattr(target, parts[-1], _parse_value(val.strip()))
    return cfg


def from_dict(d: dict[str, Any]) -> Config:
    cfg = Config()
    _merge(cfg, d)
    return cfg


def out_path(cfg: Config, *parts: str) -> Path:
    p = Path(cfg.out_dir).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
