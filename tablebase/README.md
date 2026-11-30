# `tablebase/`: complete 3x4 tablebase (clausecker/dobutsu wrapper)

## Source and files

- Uses the tablebase generator and access code of [clausecker/dobutsu](https://github.com/clausecker/dobutsu)
  (vendored in `tablebase/third_party/dobutsu/`, BSD 2-clause; `COPYING` must be kept when redistributing).
- **When distributing `dobutsu.tb`** (e.g. with a PC version), include `THIRD_PARTY_NOTICES.md`:
  the table is produced by clausecker's code, and the code that reads it is BSD-licensed.
- Generation (about 40 s; both ways give the same file):

```bash
python -c "from pukapuka_az import core; core.Tablebase.generate('dobutsu.tb', 8)"
```

```bash
build/pukapuka gentb --out dobutsu.tb --threads 8
```

  Native MSVC builds cannot generate it (needs pthread barriers); generate it in WSL or copy the file (it is platform independent).
- Size: `dobutsu.tb` = 167,527,962 bytes (about 160 MiB), 1 byte per position.

## Encoding (confirmed from `dobutsutable.h` / `poscode.c`)

- Only positions with Sente to move are stored: positions with Gote to move are rotated by 180° and the colours swapped first.
- Left-right mirror normalisation: mirrored when Sente's Lion is on the right half (or on the centre file with Gote's Lion in certain places).
- Index = `ownership × (255,280,704 / 64) + cohort.offset + cohort.size × lionpos + map`
  - `ownership`: the owner of each of the 6 exchangeable pieces (2 Chicks, 2 Giraffes, 2 Elephants) → 64 combinations, of which only
    42 are stored (the others are computed on the fly with a one-ply search).
  - `cohort`: which pieces are on the board and whether the Chicks are promoted → 63 cohorts.
  - `lionpos`: placement of the two Lions (21 after normalisation).
  - `map`: combination index of the other pieces on the remaining squares.
  - In total `POSITION_COUNT = 167,527,962` entries.
- Each entry is a `signed char`:
  - `> 0`: win; the value is the number of **move pairs** until the Lion capture / try (1 = this move wins).
  - `0`: draw (neither side can force a win).
  - `< 0`: loss; `-1` = whatever is played, the opponent wins next move.
  - In plies (including the deciding move): win `2e-1`, loss `-2e`. Starting position = first player **L78**
    (Lion captured or try after 78 plies), consistent with Tanaka 2009 ("second player wins").
- The table **ignores repetitions**: a draw = an endless game. Under the repetition-draw rule the values are the same (the winner's shortest
  winning line never repeats a position), so W/D/L and distances remain correct for this game.

## Game position → table index (`tablebase/src/tablebase.cpp`)

- Only applies to `4x3` positions whose material is exactly "1 リーダー per side + 2 クジラ, 2 イルカ, 2 カメ (incl. 金カメ and hands) in total"
  (true for every position reached from the starting position). Other positions return "not applicable" and are left to alpha-beta.
- Coordinates: our `(row r, col c)` ↔ clausecker square `c * 3 + r` (rank = column, file = row).
  No extra mirroring is needed (the table does it internally).
- Pieces: カメ/金カメ → Chick slots 0,1 (金カメ sets the promotion bit); イルカ → Giraffe slots 2,3;
  クジラ → Elephant slots 4,5; first player's リーダー → slot 6, second player's → slot 7. Pieces in hand = `IN_HAND | owner`.
- **Positions outside the table**: clausecker's position definition excludes positions with a Lion on the enemy back rank
  (`position_valid()` rejects them). Under this game's rule (`TryRule::LeaderMove`) such positions only arise after a mistake by the opponent:
  a リーダー moves onto the back rank while attacked and the opponent does not capture it. `probe()` then searches on with our own rules
  (recursively, at most 8 plies). If that cannot resolve it because the リーダー can keep standing on the back rank, it returns "not applicable"
  and the CLI falls back to alpha-beta, marked approximate.
  Measured: about 3% (29,718) of 1,000,000 positions from purely random games; such positions practically never occur when sampling from near-optimal games.

## Interface

C++ (`pukapuka/tablebase.hpp`):

```cpp
pk::Tablebase3x4 tb;  tb.load("dobutsu.tb");
std::optional<pk::TbValue> v = tb.probe(pos);    // {wdl: +1/0/-1, plies}
std::vector<pk::TbMoveInfo> a = tb.analyze(pos); // all legal moves, best first
```

Python (`pukapuka_az.core.Tablebase`): `probe(pos) -> (wdl, plies) | None`,
`analyze(pos, reply_stats=False) -> [ {move, wdl, plies, opp_replies, opp_good_replies}, ... ]`.

`analyze()` order: fast win > slow win > draw > slow loss (longest resistance) > fast loss; ties are broken by a lower share of good replies
for the opponent. `opp_good_replies / opp_replies` = how many of the opponent's replies after this move keep its best result class (win / draw / loss);
the lower the share, the more chances for the CPU to go wrong — useful when the side to move is lost and waits for a mistake.

CLI: `pukapuka analyze --start 4x3 --tb dobutsu.tb` (or set the environment variable `PUKAPUKA_TB`).
Without a table file it falls back to alpha-beta, marked "approximate".

## Validation

See [docs/validation.md](../docs/validation.md): Bellman consistency on 1,000,000 positions and mirror / rotation invariance, all with 0 mismatches.

## 4x4

The 4x4 challenge set-ups (4 pieces per side) are solved by this project's own solver `pk-tbgen`; see [tbgen/README.md](../tbgen/README.md).
