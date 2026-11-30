# pukapuka-fight-AI

[繁體中文](README.md) | **English** | [日本語](README.ja.md)

<!-- TODO: one-line intro: AI and exact solutions for the CPU mini game (animal-shogi style, 3x4 / 4x4) in the mobile game "Pukapuka Fight" -->

👉 **Web app: <https://seanyih.github.io/pukapuka-fight-AI/>** <!-- TODO: confirm URL -->

> ⚠️ For solo missions, games against the CPU and practice only. **Do not use it in online matches.**

## Contributions

<!-- TODO -->
- **Exact solutions**
  - 3x4: full tablebase (matches Tanaka 2009 and clausecker/dobutsu; first player loses in 78 plies)
  - 4x4 challenge set-ups (4 pieces per side, materials `W2D2T2` / `W2D4`): our own solver `pk-tbgen` (CPU / CUDA), ~14.7 billion positions
  <!-- note: the standard 6-piece 4x4 opening is NOT solved; scope "solved game" claims accordingly -->
- **AlphaZero models** distilled from the exact tables (`pk-distill`), running in the browser
- **Alpha-beta search**: iterative-deepening PVS that proves short forced wins / losses
- **Distillation tool**: trains a network that imitates the exact solution for any material set with a table
- Validation: [docs/validation.md](docs/validation.md) (Chinese)

## Using the web app

<!-- TODO: screenshots -->
- Play mode: click a piece, then a target square; blue arrow = your best move, orange = opponent
- Setup mode: place pieces and hands freely to build any position (challenge stages)
- AlphaZero panel: best move, evaluation, plies left; "Play" makes the move
- Alpha-beta assist: forced wins / losses within the chosen depth (`W n` / `L n`) take priority
- The position is stored in the URL and can be shared
- UI languages: 日本語 / English / 繁體中文 / 简体中文

## Repository layout

```
web/         web app (static site, GitHub Pages)                       → web/README.md
training/    distillation pk-distill (AlphaZero self-play kept)         → training/README.md
tbgen/       exact solver for 4x4 challenge set-ups pk-tbgen (CPU/CUDA) → tbgen/README.md
tablebase/   3x4 tablebase (vendored clausecker/dobutsu, BSD)           → tablebase/README.md
engine/      C++ rules engine, alpha-beta, MCTS, CLI                    → engine/README.md
crossval/    cross-validation and benchmarks                            → crossval/README.md
docs/        rules.md, encoding.md (network I/O), validation.md
```

The exact tables (14 GiB for 4x4) are on [GitHub Releases](https://github.com/seanyih/pukapuka-fight-AI/releases/tag/tables-4x4-v1), not in git.
The directory READMEs and docs are written in Chinese.

## License

- Code: MIT ([LICENSE](LICENSE))
- `tablebase/third_party/dobutsu/`: © Robert Clausecker, BSD 2-clause. Binaries containing it (CLI, Python wheel) and `dobutsu.tb` must ship with [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The web app does not contain this code.
- The reference tool (holodori-tools/pukapuka-guide-tool) is not included; cross-validation scripts fetch it at run time.
