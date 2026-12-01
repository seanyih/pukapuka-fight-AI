# `training/`: model distillation (`pukapuka-az`)

The Python package `pukapuka-az`: the C++ engine (rules, MCTS, exact tables) is compiled into `pukapuka_az._core` with pybind11, and PyTorch handles the network.

The current models are all **distilled from the exact tables** (`pk-distill`): the network learns the exact win / draw / loss, best moves and moves left directly, with no self-play.
AlphaZero self-play (`pk-train`) remains in the package for positions without exact tables (e.g. 4x4 with more than 4 pieces per side).

```
exact tables (dobutsu.tb / *.pktb) → pk-distill → checkpoints/best.pt → onnx/best.onnx → web/tools/onnx2pkn.py → web/models/*.pkn
```

## 1. Installation

Needs Python 3.11+, a C++17 compiler, CMake 3.16+ and a CUDA build of PyTorch. Windows + WSL2 is recommended:

```bash
sudo apt install -y build-essential cmake python3-venv
```

```bash
python3 -m venv ~/pk-venv && source ~/pk-venv/bin/activate
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

```bash
pip install "./training[onnx]"
```

Tests:

```bash
python -m pytest training/tests -q
```

## 2. Exact tables

- 3x4: generate `dobutsu.tb` (about 40 s, see [tablebase/README.md](../tablebase/README.md))

```bash
python -c "from pukapuka_az import core; core.Tablebase.generate('dobutsu.tb', 8)"
```

- 4x4: download `4x4_W2D2T2.pktb` and `4x4_W2D4.pktb` from the Release (see [tbgen/README.md](../tbgen/README.md)).
  Loading a table reads the whole file into RAM (13.1 GiB for W2D2T2).

## 3. Distillation

```bash
pk-distill --tb dobutsu.tb --config training/configs/4x3.toml --out runs/4x3-distill
```

```bash
pk-distill --tb tables/4x4_W2D2T2.pktb,tables/4x4_W2D4.pktb --config training/configs/4x4.toml --out runs/4x4-distill
```

- Board and model size come from the config. Half of the games start from `selfplay.start_positions`, half from random positions with the same material (`--random-starts 0.5`, default).
- Labels: value = exact win / draw / loss; policy = fastest wins in won positions, all drawing moves in drawn positions, longest resistance in lost positions (preferring moves after which the opponent has few correct replies); moves left = exact distance.
- Stops after `train.patience` evaluations without improvement, after `--chunks` chunks, or when a file named `STOP` appears in the `--out` directory. After an interruption, run the same command again.
- Any setting can be overridden with `--set section.key=value`, e.g. `--set model.blocks=10 --set model.channels=128`.

Output (`runs/<name>/`):

| File | Content |
| --- | --- |
| `checkpoints/best.pt` | best model |
| `onnx/best.onnx` + `best.json` | ONNX of the best model (encoding: [docs/encoding.md](../docs/encoding.md)) |
| `log.jsonl` | losses and tablebase metrics per chunk |

## 4. Evaluation and deployment to the web app

```bash
pk-eval --checkpoint runs/4x4-distill/checkpoints/best.pt --tb tables/4x4_W2D2T2.pktb,tables/4x4_W2D4.pktb --tb-positions 2000 --random-starts 0.5
```

```bash
python3 web/tools/onnx2pkn.py runs/4x4-distill/onnx/best.onnx web/models/4x4.pkn
```

(3x4 works the same way with `dobutsu.tb` and `web/models/4x3.pkn`; to check the conversion, see [web/README.md](../web/README.md).)

## Appendix: AlphaZero self-play (`pk-train`)

```bash
pk-train --config training/configs/smoke.toml
```

```bash
pk-train --config training/configs/4x4.toml
```

Self-play training resumes automatically from `runs/<board>/checkpoints/latest.pt`; `--set train.tablebase=...` uses exact tables as the evaluation metric.
See `pukapuka_az/config.py` and the comments in `configs/*.toml` for the parameters; the old full write-up is in the git history.

## Layout

```
pukapuka_az/
  distill.py    pk-distill: distillation from exact tables
  evaluate.py   pk-eval: tablebase metrics, evaluation matches
  export.py     pk-export: ONNX export
  model.py      residual network with policy / value / moves-left heads
  config.py     config dataclasses + TOML loading
  train.py, selfplay.py, replay.py, final.py, bench.py   AlphaZero self-play
src/bindings.cpp  pybind11 bindings
configs/          4x3.toml, 4x4.toml, smoke.toml
tests/            pytest
```
