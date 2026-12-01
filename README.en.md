# pukapuka-fight-AI

[繁體中文](README.md) | **English** | [日本語](README.ja.md)

This repo solves "Pukapuka Fight" (ぷかぷかファイト), a mini game in Hololive Dreams. The game is a variant of Dobutsu shogi. We provide exact tables for three configurations, and a lightweight distilled AI that runs in the browser.

**Web app: <https://pukapuka-fight.sean9212.workers.dev/en/>**

> ⚠️ For solo missions, games against the CPU and practice only. **Do not use it in online matches.**

## Contributions

### 1. Pukapuka Fight is strongly solved
1. 3x4: solved by Tanaka 2009; with the standard set-up the first player loses in 78 plies. This repo uses clausecker/dobutsu's independent implementation: with symmetry reduction and a combinatorial index, each position takes 1 byte, about 160 MB in total.
2. 4x4: the game only uses 4 pieces per side, in two material sets, `W2D2T2` and `W2D4`.
   1. Our own solver `pk-tbgen` (CPU / CUDA).
   2. The exact solutions of both material sets are on the Release: the table layout (symmetry reduction, combinatorial index, 1 byte per position) follows clausecker's design; about 13.1 GB / 600 MB unpacked, 800 MB / 50 MB with xz.

### 2. Lightweight AI models
1. **AlphaZero models**: distilled from the exact tables; the web app runs inference directly in the browser.
2. **Alpha-beta search**: iterative-deepening PVS, used to prove forced wins / losses within a few plies.
3. **Distillation tool** (`pk-distill`): trains a network that imitates the exact solution for any material set that has an exact table. On 4x4 with more than 4 pieces per side, though, the exact tables grow explosively.
4. **AlphaZero training**: when a 4x4 board has more than 4 pieces per side, distillation is not possible; `pk-train` can train a model instead. On 3x4, a model of the same size reaches 98.8% agreement with the exact table through training (99.8% with distillation).

## Using the web app

![Web app screenshot](docs/images/web-en.webp)
- Play mode: click a piece, then a target square; blue arrow = your best move, orange = opponent
- Setup mode: place pieces and pieces in hand freely to build any position
- AlphaZero panel: best move, evaluation, plies left; "Play" makes the move
- Alpha-beta assist: forced wins / losses within the chosen depth (`W n` / `L n`) take priority
- The position is stored in the URL and can be shared
- UI languages: 日本語 / English / 繁體中文 / 简体中文

## Repository layout

```
web/         web app (static site)                                   → web/README.md
training/    model distillation pk-distill & pk-train                → training/README.md
tbgen/       exact solver for 4x4 challenge set-ups pk-tbgen (CPU/CUDA) → tbgen/README.md
tablebase/   3x4 tablebase (vendored clausecker/dobutsu, BSD)        → tablebase/README.md
engine/      C++ rules engine, alpha-beta, MCTS, CLI                 → engine/README.md
docs/        rules (rules.md), network encoding (encoding.md), validation data (validation.md)
```

The exact tables (14 GiB in total for 4x4) are on [GitHub Releases](https://github.com/seanyih/pukapuka-fight-AI/releases/tag/tables-4x4-v1), not in git.

## License

- Code: MIT ([LICENSE](LICENSE))
- `tablebase/third_party/dobutsu/`: © Robert Clausecker, BSD 2-clause. Binaries containing it (CLI, Python wheel) and `dobutsu.tb` must ship with [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The web app does not contain this code.
