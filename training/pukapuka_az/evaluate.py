"""Evaluation: arena games (vs alpha-beta / random / tablebase / another network) and,
on the 3x4 board, accuracy against the exact tablebase.

    pk-eval --checkpoint runs/4x3/checkpoints/latest.pt --vs alphabeta --games 100
    pk-eval --checkpoint runs/4x3/checkpoints/latest.pt --tb dobutsu.tb --tb-positions 2000
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import torch

from . import core
from .checkpoint import load_model
from .config import Config
from .model import PVNet
from .selfplay import NetEvaluator, _Engine, default_threads, make_mcts_config, pick_device, run_engines

CONTROLLERS = {
    "alphabeta": core.Controller.ALPHABETA,
    "random": core.Controller.RANDOM,
    "tablebase": core.Controller.TABLEBASE,
}


def arena(model: PVNet, cfg: Config, opponent: Any, games: int, device: torch.device, simulations: int | None = None,
          ab_nodes: int = 20000, tb: Any = None, seed: int = 7, start_positions: list | None = None) -> dict[str, Any]:
    """Plays `games` games (half with the model as SELF/先手, half as OPP/後手).

    Openings are paired: the i-th game of each half starts with the same random opening
    (`train.eval_opening_plies` plies), so every opening is played with both colours.

    `opponent` is "alphabeta", "random", "tablebase" or another PVNet."""
    ev = NetEvaluator(model, device, cfg.train.amp)
    ev_opp = NetEvaluator(opponent, device, cfg.train.amp) if isinstance(opponent, torch.nn.Module) else None
    sp = cfg.selfplay
    engines = []
    for model_side in (core.SELF, core.OPP):
        mc = make_mcts_config(sp, selfplay=False)
        if simulations:
            mc.simulations = simulations
        mc.random_opening_plies = cfg.train.eval_opening_plies
        mc.alphabeta_nodes = ab_nodes
        mc.threads = cfg.selfplay.threads or default_threads(1)
        if ev_opp is None:
            mc.set_controller(1 - model_side, CONTROLLERS[opponent])
        # same seed and one game per slot for both halves -> identical openings in both colours
        e = _Engine(cfg.cols, cfg.rows, max(1, games // 2), mc, seed)
        if start_positions:
            e.b.set_start_positions(list(start_positions))
        if tb is not None:
            e.b.set_tablebase(tb)
        e.b.set_game_limit(games // 2)
        e.b.start_selfplay()
        engines.append(e)

    def route(i, slot_ids, sides):
        model_side = (core.SELF, core.OPP)[i]
        mine = np.nonzero(sides == model_side)[0]
        theirs = np.nonzero(sides != model_side)[0]
        return [(mine, ev), (theirs, ev_opp)] if ev_opp is not None else [(np.arange(len(sides)), ev)]

    run_engines(engines, ev, route=route)
    out: dict[str, Any] = {}
    total = np.zeros(3, int)
    for i, name in enumerate(("as_self", "as_opp")):
        recs = engines[i].b.pop_games()
        sign = 1 if i == 0 else -1
        w = sum(1 for r in recs if r["result"] * sign > 0)
        l = sum(1 for r in recs if r["result"] * sign < 0)
        d = len(recs) - w - l
        out[name] = {"win": w, "draw": d, "loss": l, "avg_plies": float(np.mean([r["plies"] for r in recs])) if recs else 0}
        total += (w, d, l)
    n = max(1, total.sum())
    score = float((total[0] + 0.5 * total[1]) / n)
    out["score"] = score
    # rough 95% interval (games are paired, so this is slightly conservative)
    var = (total[0] * (1 - score) ** 2 + total[1] * (0.5 - score) ** 2 + total[2] * score ** 2) / n
    out["score_95"] = [max(0.0, score - 1.96 * (var / n) ** 0.5), min(1.0, score + 1.96 * (var / n) ** 0.5)]
    return out


def load_tables(spec: str | list) -> list:
    """Exact tables from a comma-separated string or list of paths (dobutsu.tb / *.pktb)."""
    paths = [p.strip() for p in (spec.split(",") if isinstance(spec, str) else spec) if p and p.strip()]
    return [core.load_exact_table(p) for p in paths]


def covered_starts(tables: list, starts: list[str], cols: int, rows: int) -> list[tuple[str, Any]]:
    """(start position, covering table) pairs; the standard 4x3 start if no starts are given."""
    if not starts:
        starts = [core.Position.initial(cols, rows).to_string()]
    out = []
    for s in starts:
        p = core.Position.from_string(s)
        t = next((t for t in tables if t.covers(p)), None)
        if t is not None:
            out.append((s, t))
    return out


def random_starts_for(starts: list[tuple[str, Any]], n: int, seed: int) -> list[tuple[str, Any]]:
    """`n` uniformly random positions with the material of the given (start, table) pairs, drawn
    like the random starts of pk-distill's training data, as (position string, table) pairs."""
    tables = list({id(t): t for _, t in starts}.values())
    out = []
    for s in core.random_start_positions(tables, [s for s, _ in starts], n, seed):
        p = core.Position.from_string(s)
        t = next((t for t in tables if t.covers(p)), None)
        if t is not None:
            out.append((s, t))
    return out


def sample_tb_positions(tb: Any, n: int, seed: int = 3, starts: list[tuple[str, Any]] | None = None,
                        random_start_prob: float = 0.0) -> list[tuple[Any, list[int], list[dict], Any, bool]]:
    """Decision positions from noisy near-optimal games (same procedure as crossval/bench_search).

    `starts`: (position string, table) pairs; default: the 4x3 start with table `tb`.
    `random_start_prob`: share of games that start from a uniformly random position with the
    material of one of the starts (as in pk-distill --random-starts) instead of a listed start.
    Each item is (position, history keys, table analysis, table, from_random_start)."""
    rng = np.random.default_rng(seed)
    if not starts:
        starts = [(core.Position.initial(4, 3).to_string(), tb)]
    random_pool: list[tuple[str, Any]] = []
    if random_start_prob > 0:
        random_pool = random_starts_for(starts, max(64, n), seed)
    out = []
    while len(out) < n:
        from_random = bool(random_pool) and rng.random() < random_start_prob
        if from_random:
            start, table = random_pool[int(rng.integers(len(random_pool)))]
        else:
            start, table = starts[int(rng.integers(len(starts)))]
        p = core.Position.from_string(start)
        keys = [p.key]
        for _ in range(120):
            an = table.analyze(p)
            if not an:
                break
            best = an[0]
            decision = (not p.has_immediate_win()) and (an[-1]["wdl"] != best["wdl"] or (best["wdl"] < 0 and an[-1]["plies"] != best["plies"]))
            if decision and rng.random() < 0.25:
                out.append((p.copy(), list(keys), an, table, from_random))
                if len(out) >= n:
                    break
            if rng.random() < 0.7:
                pool = [x["move"] for x in an if x["wdl"] == best["wdl"]]
            else:
                pool = []
                for x in an:
                    c = p.copy()
                    if c.play(x["move"]) == 0 and not c.has_immediate_win():
                        pool.append(x["move"])
                pool = pool or [best["move"]]
            m = pool[rng.integers(len(pool))]
            if p.play(m) != 0:
                break
            keys.append(p.key)
    return out


def _move_value(an: list[dict], move) -> dict:
    for x in an:
        if x["move"] == move:
            return x
    raise KeyError("move not found")


def tablebase_accuracy(model: PVNet, cfg: Config, tb: Any, positions: int, device: torch.device,
                       simulations: list[int] = (0, 200), seed: int = 3,
                       starts: list[tuple[str, Any]] | None = None, random_start_prob: float = 0.0) -> dict[str, Any]:
    """Metrics on tablebase "decision" positions:
    wdl_ok      chosen move keeps the theoretical result, counted only on positions where
                some move would change it (in lost positions every move "keeps" the loss);
    wdl_ok_all  the same over all positions;
    dtm_opt     chosen move is DTM-optimal (fastest win / longest resistance);
    resistance  lost positions: plies left after the chosen move / after the best move;
    value_ok    the value head's W/D/L class agrees with the tablebase (|v| < 1/3 = draw).

    With `random_start_prob` > 0 that share of the sampling games starts from a uniformly random
    position of the same material (see sample_tb_positions); the metrics cover all positions,
    and `random_positions` says how many came from random starts."""
    if not starts and (cfg.cols, cfg.rows) != (4, 3):
        raise ValueError("give start positions covered by the tables for boards other than 4x3")
    data = sample_tb_positions(tb, positions, seed, starts, random_start_prob)
    ev = NetEvaluator(model, device, cfg.train.amp)
    x = np.stack([core.encode(p, keys.count(p.key) - 1) for p, keys, *_ in data]).astype(np.float32)
    logits, values, _ = ev(x)
    res: dict[str, Any] = {"positions": len(data)}
    if random_start_prob > 0:
        res["random_positions"] = sum(1 for x in data if x[4])
    vok = 0
    for i, (p, keys, an, table, _) in enumerate(data):
        wdl = table.probe(p)[0]
        v = values[i]
        pred = 1 if v > 1 / 3 else (-1 if v < -1 / 3 else 0)
        vok += pred == wdl
    res["value_ok"] = vok / len(data)
    for sims in simulations:
        if sims == 0:
            chosen = []
            for i, (p, keys, *_) in enumerate(data):
                mask = core.legal_mask(p)
                a = int(np.argmax(np.where(mask > 0, logits[i], -np.inf)))
                chosen.append(core.action_to_move(p, a))
        else:
            mc = make_mcts_config(cfg.selfplay, selfplay=False)
            mc.simulations = sims
            mc.threads = cfg.selfplay.threads or default_threads(1)
            chosen = [None] * len(data)
            chunk = 256
            for start in range(0, len(data), chunk):
                part = data[start:start + chunk]
                e = _Engine(cfg.cols, cfg.rows, len(part), mc, seed)
                for j, (p, keys, *_) in enumerate(part):
                    e.b.set_root(j, p, keys)
                run_engines([e], ev)
                for j in range(len(part)):
                    st = e.b.root_stats(j)
                    chosen[start + j] = st["moves"][int(np.argmax(st["visits"]))]
        wok = wall = dtm = 0
        decisive = 0
        resist = []
        for (p, keys, an, *_), m in zip(data, chosen):
            mv = _move_value(an, m)
            keeps = mv["wdl"] == an[0]["wdl"]
            wall += keeps
            if an[-1]["wdl"] != an[0]["wdl"]:  # some move would change the result
                decisive += 1
                wok += keeps
            dtm += keeps and mv["plies"] == an[0]["plies"]
            if an[0]["wdl"] < 0:
                resist.append(mv["plies"] / an[0]["plies"])
        key = "policy" if sims == 0 else f"mcts{sims}"
        res[f"{key}_wdl_ok"] = wok / max(1, decisive)
        res[f"{key}_wdl_ok_all"] = wall / len(data)
        res[f"{key}_dtm_opt"] = dtm / len(data)
        if resist:
            res[f"{key}_resistance"] = float(np.mean(resist))
        res["decisive_positions"] = decisive
        res["lost_positions"] = len(resist)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--vs", default="", help="alphabeta | random | tablebase | <other checkpoint.pt>")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--ab-nodes", type=int, default=20000)
    ap.add_argument("--tb", default="", help="exact tables, comma-separated (dobutsu.tb for 4x3, *.pktb from pk-tbgen): "
                    "accuracy metrics / tablebase opponent")
    ap.add_argument("--starts", default="", help="start positions for the accuracy metric, separated by ';' "
                    "(default: train.eval_start_positions + selfplay.start_positions of the checkpoint)")
    ap.add_argument("--tb-positions", type=int, default=1000)
    ap.add_argument("--random-starts", type=float, default=0.0,
                    help="accuracy metric: share of sampling games starting from a uniformly random position with "
                         "the material of the starts instead of a listed start (pk-distill validates with 0.5)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    device = pick_device(args.device)
    model, cfg = load_model(args.checkpoint, device)
    tables = load_tables(args.tb) if args.tb else []
    tb = tables[0] if tables else None
    report: dict[str, Any] = {}
    if args.vs:
        opp: Any = args.vs
        if args.vs.endswith(".pt"):
            opp, _ = load_model(args.vs, device)
        report["arena"] = arena(model, cfg, opp, args.games, device, args.sims, args.ab_nodes, tb,
                                start_positions=list(cfg.train.eval_start_positions) or None)
    if tables:
        starts = [x for x in args.starts.split(";") if x.strip()] or \
            list(cfg.train.eval_start_positions) + list(cfg.selfplay.start_positions)
        cov = covered_starts(tables, starts, cfg.cols, cfg.rows)
        if cov:
            report["tablebase"] = tablebase_accuracy(model, cfg, None, args.tb_positions, device, [0, args.sims], starts=cov,
                                                     random_start_prob=args.random_starts)
            report["tablebase"]["starts"] = [s for s, _ in cov]
        else:
            report["tablebase"] = "no start position is covered by the given tables"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
