# Rules (as implemented by the engine)

This document describes the rules that the `engine/` rules engine actually implements.

## Board and coordinates

- The board is `cols × rows` (written `4x3` and `4x4` in the code, i.e. the game's "3x4" and "4x4").
- Square index `sq = row * cols + col` (same as the reference tool).
- The first player (SELF, blue) starts on column 0 and moves "forward" = towards higher columns; the enemy back rank is the last column.
- The second player (OPP, red) is the first player rotated by 180°.
- Text notation (CLI / API): `4x3 D..w/LTtl/W..d - S`
  - Rows are listed from row 0 (一) downwards; each row goes from column 1 (the first player's side) to column N.
  - Upper case = first player, lower case = second player; `L W D T G` = リーダー, クジラ, イルカ, カメ, 金カメ; `.` = empty.
  - The third field is the pieces in hand (e.g. `WWd`: first player 2 クジラ, second player 1 イルカ; `-` = none), the fourth the side to move, `S`/`O`.
- Move notation: `2b3b` (from column 2 row b to column 3 row b), `+` for promotion; drops `T*2b`.
  Japanese notation (UI) follows the reference tool: `3二カメ成`, `2一イルカ打`.

## Pieces (directions relative to "forward")

| Code | This game | Dobutsu shogi | Moves |
| --- | --- | --- | --- |
| `LEADER` (L) | リーダー | Lion | 1 square in all 8 directions |
| `WHALE` (W) | クジラ | Elephant | 1 square diagonally |
| `DOLPHIN` (D) | イルカ | Giraffe | 1 square orthogonally |
| `TURTLE` (T) | カメ | Chick | 1 square forward |
| `GOLDEN` (G) | 金カメ | Hen | 1 square in 6 directions (not diagonally backwards) |

## Starting positions (identical to the reference tool's `createInitialState`)

```
4x3 (the game's 3x4)        4x4
     1  2  3  4                1  2  3  4
  a  D  .  .  w             a  D  .  .  d
  b  L  T  t  l             b  L  T  t  w
  c  W  .  .  d             c  W  T  t  l
                            d  D  .  .  d
```

4x3 is isomorphic to the standard Dobutsu shogi set-up (clausecker notation `S/gle/-c-/-C-/ELG/-`).

## Rules

1. Every pseudo-legal move is legal: a リーダー may move onto an attacked square (it just loses). Passing is not allowed.
2. A captured piece goes to the capturer's hand; a captured 金カメ turns back into a カメ. Capturing the リーダー wins immediately (the リーダー never goes to a hand).
3. A カメ that *moves* onto the enemy back rank must promote to 金カメ; a カメ dropped onto the back rank does not promote (and can never move again).
4. Pieces in hand may be dropped on any empty square; there is no two-pawn rule and no limit on pieces in hand.
5. **Try** (confirmed against the mobile game): a リーダー that *moves* onto the enemy back rank (including moves within the back rank and captures onto it) wins immediately if the opponent cannot capture it on the next move.
   - Default `TryRule::LeaderMove` = the rule above (also the standard Dobutsu shogi / clausecker rule).
   - `TryRule::AnyMove`: after any move, a side whose リーダー stands on the enemy back rank and is not attacked wins.
     This is the reference tool's implementation and is not used.
   - The two only differ in positions where a リーダー already stands on the enemy back rank, which only happen after a mistake by the opponent (not capturing an attacked リーダー on the back rank).
6. No legal move → the side to move loses (the reference tool's behaviour; practically never happens).
7. A repeated position (same board, hands and side to move) occurring for the 3rd time → draw (`GameRules::repetitionDraw = 3`, confirmed).
   - Inside the search (alpha-beta), a position already seen on the search path or in the game history counts as a draw (standard practice).

## Confirmed / open

- ✅ Try: a リーダー moving onto the back rank that cannot be captured next move wins (`TryRule::LeaderMove`, default).
- ✅ Repetition: the 3rd occurrence of a position is a draw.
- ❓ Whether there is a move limit (currently none; training declares a draw after 300 / 400 plies to avoid endless games).
