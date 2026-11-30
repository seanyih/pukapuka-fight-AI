# Neural network input / output encoding (version `pukapuka-pvnet-2`)

Training (Python), the PC version and the web inference must all use the same encoding. Authoritative implementation: `engine/src/nn.cpp`.

## Canonical frame

The network always sees the board from the side to move: when the second player is to move, the board is rotated by 180° and the colours are swapped, so the side to move always looks like "the first player, moving towards higher columns". The network therefore needs no side-to-move plane.

`canonical(sq) = sq` (first player to move) or `rotate(sq) = (rows-1-r)*cols + (cols-1-c)` (second player to move).

## Input: `float32 [batch, 19, rows, cols]`

| Planes | Content |
| --- | --- |
| 0–4 | own リーダー, クジラ, イルカ, カメ, 金カメ (1/0) |
| 5–9 | opponent's リーダー, クジラ, イルカ, カメ, 金カメ (1/0) |
| 10–12 | own pieces in hand: number of クジラ, イルカ, カメ / 2 (constant plane) |
| 13–15 | opponent's pieces in hand, same |
| 16 | the current position occurred at least once before (all ones) |
| 17 | the current position occurred at least twice before (the next repetition is a draw) |
| 18 | constant 1 |

## Outputs

- `policy_logits [batch, 11·n]` (n = rows·cols; 4x3 = 132, 4x4 = 176)
  - board moves: `from_sq * 8 + dir`
  - drops: `8n + hand_type * n + to_sq` (hand_type: 0 クジラ, 1 イルカ, 2 カメ)
  - `dir` ((Δrow, Δcol) in the canonical frame):
    `0:(-1,-1) 1:(-1,0) 2:(-1,+1) 3:(0,-1) 4:(0,+1) 5:(+1,-1) 6:(+1,0) 7:(+1,+1)`;
    Δcol = +1 is forward.
  - Promotion is forced and needs no separate action. Illegal actions must be masked before the softmax (`legal_mask`).
- `wdl_logits [batch, 3]`: win / draw / loss for the side to move.
- `value [batch]` = P(win) − P(loss) (added in the ONNX export for convenience).
- `moves_left [batch]`: predicted plies until the end of the game, new in v2.
  (v1 models lack this output; inference should treat it as 0 and disable the bonus below.)

## Moves-left bonus in the search (MCTS)

When the result is clear (|Q| > `moves_left_threshold`, default 0.5), a small correction is added to the PUCT Q so that the search prefers short lines when winning and long lines when losing (longest resistance):

```
w     = min(1, (|Q| - threshold) / (1 - threshold))
bonus = -sign(Q) * w * moves_left_weight * tanh((M_child - M_ref) / moves_left_scale)
```

`M_child` is the child's mean predicted moves left, `M_ref` = the parent's mean − 1.
Defaults `moves_left_weight = 0.1`, `moves_left_scale = 20`. Measured on the 3x4 tablebase (small distilled model, MCTS 100):

| weight | 0 | 0.1 | 0.25 |
| --- | --- | --- | --- |
| DTM-optimal rate | 66.4% | 72.3% | 68.7% |
| resistance | 0.873 | 0.888 | 0.895 |

`wdl_ok` is 0.958 in all cases.

## Symmetry

The vertical mirror (row r ↔ rows-1-r) is a symmetry of the rules and is used for data augmentation: the input planes are flipped along the rows axis and the actions permuted with `mirror_permutation(cols, rows)` (Δrow negated). Test: `training/tests/test_core.py`.
