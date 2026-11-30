"""Final gate: a long match that decides which checkpoint becomes the delivered best model.

    pk-final --run runs/4x4 [--games 400] [--threshold 0.52]

Candidates are best.pt (the champion), runner_up.pt (the highest `vs_best` score among the
evaluations since the last promotion) and latest.pt.  Each challenger plays `--games`
paired-opening games against the current champion; a challenger scoring >= `--threshold`
becomes the champion.  The winner is written to checkpoints/best.pt and onnx/best.onnx;
the results go to final_gate.json and log.jsonl.  pk-train runs this automatically at the
end of a run without a tablebase (train.final_gate_games); pk-final runs it on demand,
e.g. after stopping a run with Ctrl+C.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from .checkpoint import load_checkpoint, load_model
from .evaluate import arena
from .selfplay import pick_device


def final_gate(out: Path, device: torch.device, games: int = 400, threshold: float = 0.52) -> dict:
    ck = out / "checkpoints"
    best_pt = ck / "best.pt"
    best_file = out / "best.json"
    best = json.loads(best_file.read_text()) if best_file.exists() else {}
    champ_path = best_pt
    champ_model, cfg = load_model(champ_path, device)
    champ_it = load_checkpoint(champ_path, "cpu")["iteration"]
    starts = list(cfg.train.eval_start_positions) or None
    seen = {champ_it}
    report: dict = {"games": games, "threshold": threshold, "start_iteration": champ_it, "matches": []}
    for name in ("runner_up.pt", "latest.pt"):
        path = ck / name
        if not path.exists():
            continue
        it = load_checkpoint(path, "cpu")["iteration"]
        if it in seen:
            continue
        seen.add(it)
        model, _ = load_model(path, device)
        print(f"final gate: {name} (iteration {it}) vs champion (iteration {champ_it}), {games} games ...", flush=True)
        res = arena(model, cfg, champ_model, games, device, cfg.train.eval_simulations, start_positions=starts, seed=11)
        won = res["score"] >= threshold
        report["matches"].append({"challenger": name, "iteration": it, "champion_iteration": champ_it, **res, "promoted": won})
        print(f"  score {res['score']:.3f} (95% {res['score_95'][0]:.3f}-{res['score_95'][1]:.3f}) -> "
              + ("challenger becomes champion" if won else "champion stays"), flush=True)
        if won:
            champ_path, champ_model, champ_it = path, model, it
    report["final_iteration"] = champ_it
    if champ_path != best_pt:
        shutil.copy(champ_path, best_pt)
        best.update({"iteration": champ_it, "final_gate": True, "evals_since_best": 0})
        # the runner-up was measured against the old champion: start tracking afresh
        best.pop("runner_up_iteration", None)
        best.pop("runner_up_score", None)
        (ck / "runner_up.pt").unlink(missing_ok=True)
        best_file.write_text(json.dumps(best, indent=2))
        try:
            from .export import export_onnx
            (out / "onnx").mkdir(exist_ok=True)
            export_onnx(champ_model, cfg, out / "onnx" / "best.onnx")
        except Exception as e:  # ONNX export is optional
            report["export_error"] = str(e)
    (out / "final_gate.json").write_text(json.dumps(report, indent=2))
    with open(out / "log.jsonl", "a") as log:
        log.write(json.dumps({"final_gate": report}) + "\n")
    print(f"final gate: best model is iteration {champ_it}", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory (out_dir), e.g. runs/4x4")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--threshold", type=float, default=0.52)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    final_gate(Path(args.run), pick_device(args.device), args.games, args.threshold)


if __name__ == "__main__":
    main()
