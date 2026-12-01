# `tbgen/`: exact solutions of the 4x4 challenge set-ups (`pk-tbgen`)

Retrograde analysis of every position with a fixed material set, giving the exact win / draw / loss and distance to the end of each position.
The CPU (OpenMP) and GPU (CUDA) solvers share the same code.

## Solved tables

Pieces never leave the game (a captured piece goes to the hand), so a game stays within one material set from start to end.

| Set | Pieces (both sides together, plus the two リーダー) | Positions | Table |
| --- | --- | --- | --- |
| A `W2D2T2` | 2 クジラ, 2 イルカ, 2 カメ (incl. 金カメ) | 14,094,121,320 | 13.1 GiB (825 MB xz) |
| B `W2D4` | 2 クジラ, 4 イルカ | 661,653,000 | 0.62 GiB (52 MB xz) |

The tables are on GitHub Releases (not in git): <https://github.com/seanyih/pukapuka-fight-AI/releases/tag/tables-4x4-v1>

```bash
gh release download tables-4x4-v1 -D tables
```

```bash
cd tables && xz -dk *.pktb.xz && sha256sum -c *.sha256
```

Without `xz` (e.g. on Windows): `python unpack.py 4x4_W2D4.pktb.xz` (included in the Release; standard library only, checks the sha256 automatically).

Loading a table reads the whole file into RAM (13.1 GiB for set A).

## Building

The CPU version is built with the main project (`build/pk-tbgen`). GPU version: install the CUDA Toolkit and re-run configure until it prints
`pukapuka: CUDA found ..., GPU solver enabled`. On WSL2 with Ubuntu's CUDA 12.0 package, use g++-12 as the host compiler:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_HOST_COMPILER=g++-12
```

```bash
cmake --build build -j --target pk-tbgen
```

## Solving / verifying

```bash
build/pk-tbgen --board 4x4 --material W2D2T2 --out 4x4_W2D2T2.pktb --gpu --verify 1000000
```

```bash
build/pk-tbgen --board 4x4 --material W2D4 --load tables/4x4_W2D4.pktb --verify 1000000
```

Drop `--gpu` to solve on the CPU; `--estimate` only prints the memory and size estimate.

## Using the tables

- Distillation: `pk-distill --tb tables/4x4_W2D2T2.pktb,tables/4x4_W2D4.pktb ...` (see [training/README.md](../training/README.md))
- Python: `core.load_exact_table("tables/4x4_W2D4.pktb")`, same interface as the 3x4 `core.Tablebase` (`covers` / `probe` / `analyze`).
- CLI: `build/pukapuka analyze --pos "4x4 W..d/L..d/D..l/D..w - S" --tb tables/4x4_W2D4.pktb`

## Method and file format

- Only positions with the first player to move are stored (others are rotated by 180° with colours swapped); with an even number of rows the vertical mirror halves the table again.
- Index = leader placement × hand combination (cohort) × combination index of the squares occupied by each piece type × owner of each piece (plus promotion for カメ). It is a bijection with no wasted entries.
- Round r first marks "some move leaves the opponent lost → win within 2r−1 plies", then "every move leaves the opponent winning → loss after 2r plies"; when nothing new is found, the rest are draws.
  Results and distances stay valid under the threefold-repetition draw rule.
- `*.pktb` = 128-byte header (board, material, rules, position count) + 1 byte per position: `e > 0` win (2e−1 plies), `e < 0` loss (−2e plies), `0` draw.
- The rules are exactly those of the main engine (`TryRule::LeaderMove`); a position with no legal move counts as "lost in 2 plies" (clausecker's convention).

Validation results: [docs/validation.md](../docs/validation.md).
