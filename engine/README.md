# `engine/`: C++ rules engine

Rules, evaluation, alpha-beta, neural network encoding and batched MCTS. Both the training package (`training/`) and the web app (`web/wasm/`) compile this code directly.

| File | Content |
| --- | --- |
| `core` | board, move generation, game end detection (rules: [docs/rules.md](../docs/rules.md)) |
| `search`, `eval` | iterative-deepening PVS + transposition table + quiescence search + MultiPV |
| `nn` | network input / output encoding ([docs/encoding.md](../docs/encoding.md)) |
| `mcts` | batched MCTS (shared by training and the web app) |
| `tools/cli.cpp` | command line tool `pukapuka` (exact table lookup + alpha-beta) |

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

```bash
ctest --test-dir build
```

## CLI

```bash
build/pukapuka analyze --start 4x3 --tb dobutsu.tb
```

```bash
build/pukapuka analyze --pos "4x4 W..d/L..d/D..l/D..w - S" --tb tables/4x4_W2D4.pktb
```

Positions not covered by a table fall back to alpha-beta (marked approximate). `L78` = lost after 78 plies with best play, `W13` = forced win within 13 plies, `D` = draw.
