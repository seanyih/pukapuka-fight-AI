"""AlphaZero training loop: self-play -> replay buffer -> SGD -> checkpoint -> evaluation.

    pk-train --config configs/4x3.toml
    pk-train --config configs/4x4.toml --set train.iterations=300 --set selfplay.simulations=400

Re-running the same command resumes from <out_dir>/checkpoints/latest.pt.

Every `train.eval_every` iterations the model is evaluated and compared with the best
model so far (checkpoints/best.pt, onnx/best.onnx):
  * 4x3 with `train.tablebase`: exact metric on a fixed set of tablebase positions,
    MCTS wdl_ok + 0.2 * MCTS resistance + 0.1 * MCTS dtm_opt (higher is better; see tb_metric);
  * otherwise: an arena match against best.pt; the new model is promoted if it scores
    >= `train.gate_threshold` over `train.gate_games` games.
Training stops by itself when
  * `train.iterations` is reached, or
  * `train.patience` evaluations in a row did not produce a new best model, or
  * (4x3 + tablebase) MCTS wdl_ok >= `train.target_tb_wdl_ok` (if > 0), or
  * a file named STOP exists in out_dir (checked after every iteration; it is removed).
Ctrl+C is also safe: checkpoint and replay files are written atomically, so the run can be
resumed (only the unfinished iteration is lost).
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
import torch.nn.functional as F

from . import core
from .checkpoint import load_checkpoint, save_checkpoint
from .config import Config, load_config
from .model import ML_SCALE, PVNet, count_parameters, load_weights
from .replay import ReplayBuffer
from .selfplay import SelfPlayRunner, pick_device


def wdl_targets(z: np.ndarray) -> np.ndarray:
    t = np.ones(len(z), np.int64)  # draw
    t[z > 0.5] = 0
    t[z < -0.5] = 2
    return t


def train_steps(model: PVNet, opt: torch.optim.Optimizer, scaler, buf: ReplayBuffer, steps: int, cfg: Config,
                perm: np.ndarray, rng: np.random.Generator, device: torch.device, scheduler=None) -> dict[str, float]:
    model.train()
    tc = cfg.train
    amp = tc.amp and device.type == "cuda"
    tot_p = tot_v = tot_acc = tot_ml = 0.0
    for _ in range(steps):
        b = buf.sample(tc.batch_size, rng)
        x, pi, z = b["planes"], b["policy"], b["value"]
        mlt = torch.from_numpy(b["moves_left"].astype(np.float32) / ML_SCALE).to(device, non_blocking=True)
        mlm = torch.from_numpy(b["moves_left_mask"].astype(np.float32)).to(device, non_blocking=True)
        if tc.mirror_augmentation:
            flip = rng.random(len(z)) < 0.5
            if flip.any():
                x = x.copy()
                pi = pi.copy()
                x[flip] = x[flip][:, :, ::-1, :]
                mirrored = np.empty_like(pi[flip])
                mirrored[:, perm] = pi[flip]
                pi[flip] = mirrored
        xt = torch.from_numpy(np.ascontiguousarray(x)).to(device, non_blocking=True)
        pit = torch.from_numpy(pi).to(device, non_blocking=True)
        zt = torch.from_numpy(wdl_targets(z)).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits, wdl, ml = model(xt)
        p_loss = -(pit * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
        v_loss = F.cross_entropy(wdl.float(), zt)
        ml_err = F.huber_loss(ml.float() / ML_SCALE, mlt, reduction="none", delta=1.0)
        ml_loss = (ml_err * mlm).sum() / mlm.sum().clamp(min=1.0)
        loss = p_loss + tc.value_loss_weight * v_loss + tc.moves_left_loss_weight * ml_loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        tot_ml += ml_loss.item()
        tot_p += p_loss.item()
        tot_v += v_loss.item()
        tot_acc += (wdl.argmax(1) == zt).float().mean().item()
    model.eval()
    n = max(1, steps)
    return {"policy_loss": tot_p / n, "value_loss": tot_v / n, "value_acc": tot_acc / n, "moves_left_loss": tot_ml / n,
            "steps": steps}


TB_METRIC_VERSION = 2


def tb_metric(t: dict, sims: int) -> float:
    """Best-model score on the 4x3 tablebase positions: keeping the result where it can be
    lost matters most, then long resistance in lost positions, then DTM-optimal play."""
    k = f"mcts{sims}"
    return t[f"{k}_wdl_ok"] + 0.2 * t.get(f"{k}_resistance", 1.0) + 0.1 * t[f"{k}_dtm_opt"]


def evaluate_and_select(model: PVNet, cfg: Config, it: int, device: torch.device, tb, best: dict, out: Path,
                        tb_starts: list | None = None) -> dict:
    """Evaluates the current model, updates `best` (in place) and best.pt / best.onnx."""
    from .checkpoint import load_model
    from .evaluate import arena, tablebase_accuracy
    tc = cfg.train
    rec: dict = {}
    starts = list(tc.eval_start_positions) or None
    rec["vs_alphabeta"] = arena(model, cfg, "alphabeta", tc.eval_games, device, tc.eval_simulations, tc.eval_alphabeta_nodes,
                                start_positions=starts)
    best_pt = out / "checkpoints" / "best.pt"
    if tb is not None:
        t = tablebase_accuracy(model, cfg, tb, tc.tb_positions, device, [0, tc.eval_simulations], starts=tb_starts)
        rec["tablebase"] = t
        metric = tb_metric(t, tc.eval_simulations)
        if best_pt.exists() and best.get("metric_version") != TB_METRIC_VERSION:
            # best.pt was scored with an older formula: re-score it for a fair comparison
            old_model, _ = load_model(best_pt, device)
            best["metric"] = tb_metric(tablebase_accuracy(old_model, cfg, tb, tc.tb_positions, device, [tc.eval_simulations],
                                                          starts=tb_starts), tc.eval_simulations)
            best["metric_version"] = TB_METRIC_VERSION
            rec["best_rescored"] = best["metric"]
        improved = not best_pt.exists() or best.get("metric") is None or metric > best["metric"]
    else:
        metric = None
        if best_pt.exists():
            best_model, _ = load_model(best_pt, device)
            rec["vs_best"] = arena(model, cfg, best_model, tc.gate_games, device, tc.eval_simulations, start_positions=starts)
            improved = rec["vs_best"]["score"] >= tc.gate_threshold
            if not improved and rec["vs_best"]["score"] > best.get("runner_up_score", -1.0):
                # strongest candidate since the last promotion: kept for the final gate
                shutil.copy(out / "checkpoints" / "latest.pt", out / "checkpoints" / "runner_up.pt")
                best.update({"runner_up_iteration": it, "runner_up_score": rec["vs_best"]["score"]})
        else:
            improved = True
    rec["new_best"] = bool(improved)
    if improved:
        shutil.copy(out / "checkpoints" / "latest.pt", best_pt)
        best.update({"iteration": it, "metric": metric, "metric_version": TB_METRIC_VERSION if metric is not None else None,
                     "evals_since_best": 0})
        best.pop("runner_up_iteration", None)
        best.pop("runner_up_score", None)
        (out / "checkpoints" / "runner_up.pt").unlink(missing_ok=True)
        try:
            from .export import export_onnx
            (out / "onnx").mkdir(exist_ok=True)
            export_onnx(model, cfg, out / "onnx" / "best.onnx")
        except Exception as e:  # ONNX export is optional
            rec["export_error"] = str(e)
    else:
        best["evals_since_best"] = best.get("evals_since_best", 0) + 1
    return rec


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="TOML config file (training/configs/*.toml)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. train.lr=5e-4")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint in out_dir")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    out = Path(cfg.out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    device = pick_device(cfg.train.device)
    torch.manual_seed(cfg.train.seed)
    rng = np.random.default_rng(cfg.train.seed)

    model = PVNet(cfg.cols, cfg.rows, cfg.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.train.amp and device.type == "cuda")
    buf = ReplayBuffer(cfg.train.replay_window)
    start = 0
    latest = out / "checkpoints" / "latest.pt"
    if latest.exists() and not args.fresh:
        st = load_checkpoint(latest, device)
        missing = load_weights(model, st["model"])
        if st.get("optimizer") and not missing:
            opt.load_state_dict(st["optimizer"])
        elif missing:
            print("checkpoint has no moves-left head: it is added now (optimizer state restarted)")
        for g in opt.param_groups:
            g["lr"], g["weight_decay"] = cfg.train.lr, cfg.train.weight_decay
        start = st["iteration"] + 1
        buf.load(out / "replay.npz")
        print(f"resumed from {latest} (iteration {st['iteration']}, {len(buf)} samples in replay)")
    print(f"board {cfg.board}, model {count_parameters(model):,} parameters, device {device}")

    perm = core.mirror_permutation(cfg.cols, cfg.rows)
    # exact tables (train.tablebase: comma-separated dobutsu.tb / *.pktb) give the exact
    # best-model metric on the evaluation start positions they cover
    tb, tb_starts = None, None
    if cfg.train.tablebase:
        from .evaluate import covered_starts, load_tables
        tables = load_tables(cfg.train.tablebase)
        tb_starts = covered_starts(tables, list(cfg.train.eval_start_positions) or list(cfg.selfplay.start_positions),
                                   cfg.cols, cfg.rows)
        if tb_starts:
            tb = tables[0]
            print(f"exact metric on {len(tb_starts)} start position(s) covered by {cfg.train.tablebase}")
        else:
            print("warning: train.tablebase covers none of the start positions; using match gating instead")
    log = open(out / "log.jsonl", "a")
    best_file = out / "best.json"
    best = json.loads(best_file.read_text()) if best_file.exists() and not args.fresh else {}
    best.setdefault("evals_since_best", 0)
    stop_reason = ""
    runner = SelfPlayRunner(model, cfg, device, seed=cfg.train.seed * 100003 + start)
    print(f"self-play: {cfg.selfplay.slots} parallel games in {cfg.selfplay.pipelines} pipeline(s), "
          f"{runner.threads} CPU thread(s) for the tree search")
    for it in range(start, cfg.train.iterations):
        t0 = time.time()
        res = runner.run(cfg.train.games_per_iteration)
        buf.add(res.samples)
        games = res.games
        n_new = len(res.samples.get("value", []))
        rec = {
            "iteration": it,
            "games": len(games),
            "samples": n_new,
            "replay": len(buf),
            "avg_plies": float(np.mean([g["plies"] for g in games])) if games else 0.0,
            "self_wins": sum(g["result"] > 0 for g in games),
            "opp_wins": sum(g["result"] < 0 for g in games),
            "draws": sum(g["result"] == 0 for g in games),
            "selfplay_s": round(res.seconds, 1),
            "sims_per_s": round(res.simulations / max(res.seconds, 1e-9)),
        }
        if len(buf) >= cfg.train.min_replay:
            steps = math.ceil(n_new * cfg.train.sample_reuse / cfg.train.batch_size)
            t1 = time.time()
            rec.update(train_steps(model, opt, scaler, buf, steps, cfg, perm, rng, device))
            rec["train_s"] = round(time.time() - t1, 1)
        save_checkpoint(latest, model, cfg, it, opt)
        if (it + 1) % 10 == 0:
            shutil.copy(latest, out / "checkpoints" / f"iter_{it + 1:04d}.pt")
        buf.save(out / "replay.npz")

        if cfg.train.eval_every and (it + 1) % cfg.train.eval_every == 0:
            rec.update(evaluate_and_select(model, cfg, it, device, tb, best, out, tb_starts))
            best_file.write_text(json.dumps(best, indent=2))
            tc = cfg.train
            if tc.patience and best["evals_since_best"] >= tc.patience:
                stop_reason = f"no new best model in {tc.patience} evaluations (best: iteration {best.get('iteration')})"
            key = f"mcts{tc.eval_simulations}_wdl_ok"
            if tc.target_tb_wdl_ok > 0 and rec.get("tablebase", {}).get(key, 0) >= tc.target_tb_wdl_ok:
                stop_reason = f"target reached: {key} = {rec['tablebase'][key]:.3f} >= {tc.target_tb_wdl_ok}"
        if cfg.train.export_every and (it + 1) % cfg.train.export_every == 0:
            try:
                from .export import export_onnx
                (out / "onnx").mkdir(exist_ok=True)
                export_onnx(model, cfg, out / "onnx" / f"model_{it + 1:04d}.onnx")
                shutil.copy(out / "onnx" / f"model_{it + 1:04d}.onnx", out / "onnx" / "latest.onnx")
                shutil.copy(out / "onnx" / f"model_{it + 1:04d}.json", out / "onnx" / "latest.json")
            except Exception as e:  # ONNX export is optional
                rec["export_error"] = str(e)
        rec["iteration_s"] = round(time.time() - t0, 1)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        msg = (f"[it {it}] games {rec['games']} (S {rec['self_wins']} / O {rec['opp_wins']} / D {rec['draws']}, "
               f"{rec['avg_plies']:.1f} plies) samples {n_new} replay {len(buf)} {rec['sims_per_s']} sims/s")
        if "policy_loss" in rec:
            msg += f" | loss p {rec['policy_loss']:.3f} v {rec['value_loss']:.3f}"
        if "vs_alphabeta" in rec:
            msg += f" | vs AB score {rec['vs_alphabeta']['score']:.2f}"
        if "tablebase" in rec:
            t = rec["tablebase"]
            msg += f" | TB policy {t['policy_wdl_ok']:.3f} mcts {t.get(f'mcts{cfg.train.eval_simulations}_wdl_ok', 0):.3f}"
        if "vs_best" in rec:
            msg += f" | vs best {rec['vs_best']['score']:.2f}"
        if "new_best" in rec:
            msg += " | NEW BEST" if rec["new_best"] else f" | no improvement ({best['evals_since_best']}/{cfg.train.patience})"
        stop_file = out / "STOP"
        if stop_file.exists():
            stop_file.unlink()
            stop_reason = "STOP file found"
        print(msg, flush=True)
        if stop_reason:
            log.write(json.dumps({"iteration": it, "stopped": stop_reason}) + "\n")
            log.flush()
            print(f"training stopped: {stop_reason}.", flush=True)
            break
    else:
        print(f"training finished ({cfg.train.iterations} iterations).")
    if tb is None and cfg.train.final_gate_games > 0 and (out / "checkpoints" / "best.pt").exists():
        from .final import final_gate
        final_gate(out, device, cfg.train.final_gate_games, cfg.train.final_gate_threshold)
    print(f"Best model: {out / 'checkpoints' / 'best.pt'}  ONNX: {out / 'onnx' / 'best.onnx'}", flush=True)


if __name__ == "__main__":
    main()
