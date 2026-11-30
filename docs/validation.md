# Validation and benchmarks

## 1. 3x4 tablebase

`build/test_tablebase dobutsu.tb 1000000`:

| Check | Result |
| --- | --- |
| File size | 167,527,962 bytes (27,730,596 bytes with xz `-4e`) |
| Generation time | 37.9 s (4-core x86 CPU, no GPU) |
| Starting position | first player **L78** (second player wins in 78 plies), as in Tanaka 2009 |
| Bellman consistency: `value(p) == max over moves(value(child))` | 1,000,000 positions (273,809 without an immediate win), **0 failures** |
| Mirror (vertical flip) invariance | same 1,000,000 positions, **0 failures** |
| 180° rotation + colour swap invariance | same, **0 failures** |
| Positions that cannot be resolved (None) | 29,718 / 1,000,000, all blunder positions from random games where a リーダー stays on the enemy back rank; the CLI falls back to alpha-beta |

## 2. Exact solutions of the 4x4 challenge set-ups (pk-tbgen)

| Check | Result |
| --- | --- |
| index ↔ position bijection, immediate-win detection, child positions vs the main rules engine (`test_tbgen`) | 20,000 random positions each for sets A, B and the standard 3x4 material: 0 mismatches |
| 7 small material sets solved completely vs an independent solver built on the rules engine (`test_tbgen`) | 0 differences, position by position |
| standard 3x4 material re-solved from scratch with pk-tbgen and compared with the 3x4 tablebase | **1,495,575,173 positions, 0 differences** (including plies); another 72,350,791 positions with a リーダー on the enemy back rank lie outside the 3x4 table's domain and are not compared |
| set B (`W2D4`) solve | 554 s (4-core x86 CPU, no GPU), 67 rounds, longest result 133 plies; Bellman spot check on 200,000 random positions: 0 mismatches |
| set A (`W2D2T2`) solve | 303 s (20-core x86 CPU, 4070 Ti), 69 rounds, longest result 138 plies; side to move wins 12,168,193,842 / draws 50,848,421 / loses 1,875,079,057 (total 14,094,121,320, equal to the index size); Bellman spot check (`--verify`) on 1,000,000 random positions: 0 mismatches |

## 3. Distilled models (`web/models/*.pkn` used by the web app)

<!-- TODO: fill in the final models' numbers (pk-eval tablebase metrics, random-starts 0.5) -->

| Model | Size | Training data | policy `wdl_ok` | MCTS `wdl_ok` | `dtm_opt` | resistance |
| --- | --- | --- | --- | --- | --- | --- |
| 3x4 (`4x3.pkn`) | 6x64 | `dobutsu.tb` | | | | |
| 4x4 (`4x4.pkn`) | 10x182 | `4x4_W2D2T2` + `4x4_W2D4` | | | | |

To reproduce:

```bash
pk-eval --checkpoint runs/4x3-distill/checkpoints/best.pt --tb dobutsu.tb --tb-positions 2000 --random-starts 0.5
```

## 4. Other tests

- `ctest --test-dir build`: rules engine, `pk-tbgen` indexing and complete solves of small material sets.
- `python -m pytest training/tests -q`: action encoding round trip, legal mask, mirror / rotation symmetry, MCTS / Searcher find immediate wins.
- `node web/tests/check_engine.mjs`: WebAssembly inference matches onnxruntime.
