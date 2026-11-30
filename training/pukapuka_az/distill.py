"""Supervised training of a network from exact tables ("distillation").

    pk-distill --tb dobutsu.tb --config configs/4x3.toml --out runs/4x3-distill
    pk-distill --tb 4x4_W2D2T2.pktb,4x4_W2D4.pktb --config configs/4x4.toml --out runs/4x4-distill

The board size comes from the config; games start from selfplay.start_positions (default:
the 4x3 start), and every start position must be covered by one of the tables.  With
--random-starts 0.5 (default) half of the games instead start from a uniformly random
position with the same material (any arrangement of the pieces, on the board or in hand),
so the network also learns openings that are not listed.

Instead of self-play, fresh chunks of positions are generated from noisy games and
labelled with the tablebase:
  * positions   from noisy games: 50% start at a listed opening, 50% at a random position of
                the same material (--random-starts);
  * value       exact win / draw / loss;
  * policy      wins: fastest wins (soft); draws: the drawing moves; losses: the longest
                resistance, preferring moves after which the opponent has few correct replies;
  * moves left  exact distance to the end (not trained for draws).
Validation (the best-model metric) samples its positions the same way: by default 50% of the
sampling games start at train.eval_start_positions and 50% at random positions of the same
material (--eval-random-starts, default = --random-starts), so the chosen model is also good
on openings that are not listed.
The model, checkpoints, ONNX files and metrics have the same format as pk-train, so
pk-eval / pk-export work on the results.  Stops after `train.patience` evaluations
without a new best model, after --chunks chunks, or when <out>/STOP exists.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import core
from .checkpoint import save_checkpoint
from .config import load_config
from .evaluate import tablebase_accuracy
from .model import PVNet, count_parameters
from .replay import ReplayBuffer
from .selfplay import pick_device
from .train import TB_METRIC_VERSION, tb_metric, train_steps


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tb", required=True, help="exact tables, comma-separated: dobutsu.tb (4x3) and/or *.pktb from pk-tbgen")
    ap.add_argument("--config", default=None, help="TOML config (model size, batch size, lr, ...)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default="runs/4x3-distill")
    ap.add_argument("--chunks", type=int, default=60, help="maximum number of data chunks")
    ap.add_argument("--chunk-size", type=int, default=200_000, help="positions per chunk")
    ap.add_argument("--passes", type=float, default=2.0, help="training passes over each chunk")
    ap.add_argument("--keep-chunks", type=int, default=3, help="chunks kept in the training window")
    ap.add_argument("--random-starts", type=float, default=0.5,
                    help="share of games starting from a uniformly random position of the same material "
                         "(any arrangement) instead of a listed opening (default 0.5)")
    ap.add_argument("--eval-random-starts", type=float, default=None,
                    help="the same share for the validation positions behind the best-model metric "
                         "(default: --random-starts; 0 = only train.eval_start_positions)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    cfg.out_dir = args.out
    out = Path(args.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "onnx").mkdir(exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    device = pick_device(cfg.train.device)
    torch.manual_seed(cfg.train.seed)
    rng = np.random.default_rng(cfg.train.seed)
    from .evaluate import covered_starts, load_tables
    tables = load_tables(args.tb)
    starts = list(cfg.selfplay.start_positions)
    cov = covered_starts(tables, starts, cfg.cols, cfg.rows)
    missing = [s for s in starts if s not in [c for c, _ in cov]]
    if missing:
        print(f"note: no table covers {missing}; distilling only from the covered start positions")
    if not cov:
        raise SystemExit("none of the start positions is covered by the given tables")
    starts = [c for c, _ in cov]
    eval_starts = covered_starts(tables, list(cfg.train.eval_start_positions) or starts, cfg.cols, cfg.rows) or cov
    eval_random = args.random_starts if args.eval_random_starts is None else args.eval_random_starts
    model = PVNet(cfg.cols, cfg.rows, cfg.model).to(device)
    total_steps = math.ceil(args.chunks * args.chunk_size * args.passes / cfg.train.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.train.lr, total_steps=total_steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.train.amp and device.type == "cuda")
    buf = ReplayBuffer(args.chunk_size * args.keep_chunks)
    perm = core.mirror_permutation(cfg.cols, cfg.rows)
    sims = cfg.train.eval_simulations
    print(f"distilling {cfg.board} from {args.tb} ({len(cov)} start position(s)): model {count_parameters(model):,} parameters, "
          f"device {device}; validation: {len(eval_starts)} listed start(s), {eval_random:.0%} random starts")
    best: dict = {"evals_since_best": 0}
    log = open(out / "log.jsonl", "a")
    for chunk in range(args.chunks):
        t0 = time.time()
        data = core.tb_dataset(tables, args.chunk_size, seed=cfg.train.seed * 1000 + chunk, start_positions=starts,
                               random_start_prob=args.random_starts)
        buf.add(data)
        t1 = time.time()
        steps = math.ceil(args.chunk_size * args.passes / cfg.train.batch_size)
        rec = {"chunk": chunk, "positions": int(len(data["value"])), "generate_s": round(t1 - t0, 1),
               "lr": opt.param_groups[0]["lr"]}

        steps = min(steps, total_steps - sched.last_epoch - 1)
        rec.update(train_steps(model, opt, scaler, buf, max(0, steps), cfg, perm, rng, device, scheduler=sched))
        rec["train_s"] = round(time.time() - t1, 1)
        save_checkpoint(out / "checkpoints" / "latest.pt", model, cfg, chunk, opt)
        t = tablebase_accuracy(model, cfg, None, cfg.train.tb_positions, device, [0, sims], starts=eval_starts,
                               random_start_prob=eval_random)
        rec["tablebase"] = t
        metric = tb_metric(t, sims)
        rec["new_best"] = metric > best.get("metric", -1.0)
        if rec["new_best"]:
            shutil.copy(out / "checkpoints" / "latest.pt", out / "checkpoints" / "best.pt")
            best.update({"iteration": chunk, "metric": metric, "metric_version": TB_METRIC_VERSION, "evals_since_best": 0})
            try:
                from .export import export_onnx
                export_onnx(model, cfg, out / "onnx" / "best.onnx")
            except Exception as e:  # ONNX export is optional
                rec["export_error"] = str(e)
        else:
            best["evals_since_best"] += 1
        (out / "best.json").write_text(json.dumps(best, indent=2))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[chunk {chunk}] {rec['positions']} positions ({rec['generate_s']} s) | loss p {rec['policy_loss']:.3f} "
              f"v {rec['value_loss']:.3f} ml {rec['moves_left_loss']:.3f} | TB policy {t['policy_wdl_ok']:.3f} "
              f"mcts {t[f'mcts{sims}_wdl_ok']:.3f} dtm {t[f'mcts{sims}_dtm_opt']:.3f} "
              f"resist {t.get(f'mcts{sims}_resistance', 0):.3f} value {t['value_ok']:.3f}"
              + (" | NEW BEST" if rec["new_best"] else f" | no improvement ({best['evals_since_best']}/{cfg.train.patience})"),
              flush=True)
        stop = out / "STOP"
        if stop.exists():
            stop.unlink()
            print("stopped: STOP file found")
            break
        if cfg.train.patience and best["evals_since_best"] >= cfg.train.patience:
            print(f"stopped: no new best model in {cfg.train.patience} evaluations")
            break
    print(f"best model: {out / 'checkpoints' / 'best.pt'} (chunk {best.get('iteration')}), ONNX: {out / 'onnx' / 'best.onnx'}")


if __name__ == "__main__":
    main()
