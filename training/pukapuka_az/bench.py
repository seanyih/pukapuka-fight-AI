"""Hardware benchmark: how fast is the network on this GPU, and the tree search on this CPU?

    pk-bench --board 4x3
    pk-bench --board 4x4 --models 6x96,8x128,10x128 --batches 256,512,1024,2048,4096

Prints network evaluations per second for each (model, batch) and the MCTS CPU speed
with a dummy network, so you can choose model.blocks/channels and selfplay.slots.
Rule of thumb: self-play speed ~ min(GPU evals/s at batch = slots/pipelines, CPU sims/s).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from . import core
from .config import ModelConfig
from .model import PVNet, count_parameters
from .selfplay import NetEvaluator, _Engine, default_threads, pick_device


def bench_net(cols, rows, blocks, channels, batch, device, amp=True, seconds=2.0):
    model = PVNet(cols, rows, ModelConfig(blocks=blocks, channels=channels))
    ev = NetEvaluator(model, device, amp)
    x = np.random.rand(batch, core.NUM_PLANES, rows, cols).astype(np.float32)
    for _ in range(3):
        ev(x)
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        ev(x)  # includes host->device and device->host copies, as in self-play
        n += 1
    return n * batch / (time.time() - t0), count_parameters(model)


def bench_mcts(cols, rows, threads, slots=1024, seconds=4.0):
    cfg = core.MctsConfig()
    cfg.simulations = 200
    cfg.threads = threads
    e = _Engine(cols, rows, slots, cfg, 1)
    e.b.start_selfplay()
    A = e.b.num_actions
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(slots, A)).astype(np.float32)  # random priors: realistic tree shapes
    values = rng.uniform(-0.3, 0.3, size=slots).astype(np.float32)
    t0, s0 = time.time(), e.b.simulations
    while time.time() - t0 < seconds:
        n = e.b.gather(e.feats, e.slot_ids, e.sides)
        e.b.scatter(logits[:n], values[:n], n)
    return (e.b.simulations - s0) / (time.time() - t0), e.b.threads


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", default="4x3")
    ap.add_argument("--models", default="", help="comma list of BLOCKSxCHANNELS (default depends on board)")
    ap.add_argument("--batches", default="256,512,1024,2048,4096")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args(argv)
    cols, rows = (int(v) for v in args.board.lower().split("x"))
    device = pick_device(args.device)
    models = args.models or ("4x64,6x96,6x128,8x128" if (cols, rows) == (4, 3) else "6x96,8x128,10x128,10x192")
    batches = [int(b) for b in args.batches.split(",")]
    print(f"device {device}" + (f" ({torch.cuda.get_device_name()})" if device.type == "cuda" else ""))
    print("\nnetwork evaluations / s (fp16 autocast)" if device.type == "cuda" and not args.no_amp else "\nnetwork evaluations / s")
    print(f"{'model':>10} {'params':>10} " + " ".join(f"{'b=' + str(b):>10}" for b in batches))
    for m in models.split(","):
        blocks, ch = (int(v) for v in m.split("x"))
        row = []
        params = 0
        for b in batches:
            try:
                r, params = bench_net(cols, rows, blocks, ch, b, device, not args.no_amp)
                row.append(f"{r:10.0f}")
            except RuntimeError as e:  # out of memory
                row.append(f"{'OOM':>10}")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        print(f"{m:>10} {params:>10,} " + " ".join(row))
    print("\nMCTS tree search with a dummy network (CPU only), simulations / s")
    for th in sorted({1, default_threads(1)}):
        r, used = bench_mcts(cols, rows, th)
        print(f"  {used:>2} thread(s): {r:10.0f}")


if __name__ == "__main__":
    main()
