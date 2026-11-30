# Engine API guide (for GUI developers)

This document describes the three "solving machines" of pukapuka-fight-AI and how a
front end (PC app, web page, CLI wrapper) drives them:

| Machine | Boards | Result | Where |
| --- | --- | --- | --- |
| **Exact 3x4 tablebase** | 4x3 only (the game's "3x4") | exact win/draw/loss + distance to the end | `tablebase/` (C++), `pukapuka_az.core.Tablebase` (Python), `pukapuka analyze --tb` (CLI) |
| **Exact generic tables (`*.pktb`)** | 4x4 challenge set-ups with 4 pieces per side (material `W2D2T2`, `W2D4`) | same as above | `tbgen/` (C++ `pk::GenericTablebase`), `core.GenericTablebase` / `core.load_exact_table`, `pukapuka analyze --tb a.pktb,...`; made by `pk-tbgen` (tbgen/README.md) |
| **Alpha-beta search** | any (4x3, 4x4, ...) | approximate score; forced wins/losses it finds are reported as "WIN/LOSS in N plies" | `engine/` (C++), `pukapuka_az.core.Searcher`, `pukapuka analyze` |
| **AlphaZero network + MCTS** | 4x3, 4x4 (one model per board) | approximate policy / value / moves left | ONNX models from `training/`, MCTS in `engine/src/mcts.cpp` (`pukapuka_az.core.BatchMcts`) |

The model side (training, network architecture, the MCTS parameters) is maintained
separately. **The contracts in sections 2 and 6 (position/move encoding, ONNX inputs and
outputs) are the stable interface.** Anything that changes them bumps the model format
string (`pukapuka-pvnet-N`).

Product rules from the handoff that the GUI must respect:

- Label outputs: **"精確解" (exact)** only for tablebase results. Everything from alpha-beta
  or the network is **"近似" (approximate)**. The one exception is a forced win/loss
  found by alpha-beta (see 5.4): call it "読み切り" (proven by search), not "精確解".
- Show the notice that the tool is for games against the in-game CPU, not against people.
- Ship `THIRD_PARTY_NOTICES.md` with any binary that contains the C++ engine (BSD-2-Clause
  code from clausecker/dobutsu). `pukapuka licenses` / `pukapuka_az.licenses()` print it.
  An "About / Licenses" screen should show it.
- Piece images (imgur) have no confirmed license yet. Keep them swappable.

---

## 1. Building and artefacts

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build build -j
```

| Artefact | What it is |
| --- | --- |
| `build/libpk_engine.a` | rules, evaluation, alpha-beta, NN encoding (`engine/include/pukapuka/{core,eval,search,nn}.hpp`) |
| `build/libpk_dobutsu.a`, `build/libpk_tablebase.a` | tablebase access (`tablebase/include/pukapuka/tablebase.hpp`) |
| `build/libpk_mcts.a` | batched MCTS (`engine/include/pukapuka/mcts.hpp`), tablebase dataset generator |
| `build/pukapuka` | CLI (`engine/tools/cli.cpp`) |
| Python wheel `pukapuka-az` | `pip install ./training` → `pukapuka_az.core` (pybind11 module with the whole C++ API above) |
| `dobutsu.tb` | 167,527,962-byte tablebase file, made with `build/pukapuka gentb --out dobutsu.tb` (~40 s, not on MSVC) |
| `runs/<board>/onnx/best.onnx` + `best.json` | trained networks (delivered by the model side) |

Requirements: C++17, CMake ≥ 3.16. OpenMP is optional (multithreaded MCTS) and so is
liblzma (`.tb.xz`). Plain C++ with no other dependencies. The WebAssembly build for the
web GUI is in `web/wasm/` (see `web/README.md`).

---

## 2. Shared concepts

### 2.1 Board, sides, squares

- The board is `cols x rows`. **The game's "3x4" is `4x3` in code** (4 columns, 3 rows). "4x4" is `4x4`.
- Square index `sq = row * cols + col`, with `row` 0..rows-1 and `col` 0..cols-1 (same as the reference tool).
- `SELF` (= 0, 先手, blue) starts on col 0 and moves toward higher cols. Its try / promotion
  zone is col `cols-1`. `OPP` (= 1, 後手, red) is the 180° rotation.
- UI labels: column number `col + 1` (1 = SELF's home ... N = enemy back rank), row as
  kanji 一二三四 (`row 0 = 一`). ASCII square name: `"<col+1><'a'+row>"`, e.g. `2b` = col 2, row 二.

### 2.2 Pieces

| `PieceType` value | Code letter | Name | Moves (own frame, forward = +col) |
| --- | --- | --- | --- |
| 1 `LEADER` | `L` | リーダー | 8 directions |
| 2 `WHALE` | `W` | クジラ | 4 diagonals |
| 3 `DOLPHIN` | `D` | イルカ | 4 orthogonals |
| 4 `TURTLE` | `T` | カメ | forward |
| 5 `GOLDEN` | `G` | 金カメ | all but the two backward diagonals |

Board cell encoding in C++: `Piece = (side << 3) | type`, 0 = empty (`makePiece`,
`pieceSide`, `pieceType`). Hands hold only Whale, Dolphin and Turtle, with
`hand[side][type - 2]` = count. For movement dots, `Geometry::attacks[side][type][sq]`
is the bitboard of target squares, and `Geometry::dirMask[type]` gives the 8-direction
mask (direction table in 2.4).

### 2.3 Position string (the interchange format)

```
4x3 D..w/LTtl/W..d - S
│   │              │ └ side to move: S (SELF) or O (OPP)
│   │              └── hands: letters, uppercase SELF / lowercase OPP, e.g. "WWd"; "-" = none
│   └──────────────── rows from row 0 (一) down; each row from col 1 to col N;
│                     uppercase SELF, lowercase OPP, '.' empty (digits = runs of empties)
└──────────────────── <cols>x<rows>
```

Start positions: `4x3 D..w/LTtl/W..d - S` and `4x4 D..d/LTtw/WTtl/D..d - S`
(`Position::initial(Geometry::get(cols, rows))`). `toString()` / `fromString()`
round-trip exactly. `fromString` throws `std::invalid_argument` on bad input. Board setup
UIs can build any position with `put` / `remove` / `setHand` / `setSideToMove`.
`Position::valid()` checks that each side has exactly one Leader.

### 2.4 Moves

- C++ `struct Move { uint8_t from, to, type, flags; }`. `from == Move::DROP (255)` for drops.
  `type` is the moving piece *before* promotion. `promotes()` is true for a Turtle moving
  into the zone (promotion is forced). `captured()` gives the captured type.
  `pack()` / `unpack()` convert to and from a `uint32`; a null move packs to 0.
- ASCII notation: `1b2b` (from-to), with `+` appended on promotion (`3b4b+`); drops are `T*2b`,
  `W*3a`, `D*1c`. `Position::parseMove(str)` returns a fully completed legal move or a
  null move. `moveToString(m)` is the inverse.
- Japanese notation (reference-tool style): `Position::moveToJapanese(m)`, e.g. `3二カメ成`,
  `2一イルカ打`, `2三リーダー`. It names the destination square and piece, like the
  reference tool, so it is display-only and cannot be parsed back.
- For arrows: `m.from`, `m.to`, `m.isDrop()` + `m.type`.
- Direction index (also used by the NN encoding), as (Δrow, Δcol):
  `0:(-1,-1) 1:(-1,0) 2:(-1,+1) 3:(0,-1) 4:(0,+1) 5:(+1,-1) 6:(+1,0) 7:(+1,+1)`, in SELF's frame.

### 2.5 Rules (confirmed for the mobile game)

- Every pseudo-legal move is legal, including moves that hang the Leader (they just lose). There are no passes.
- Captured pieces go to the capturer's hand (a 金カメ goes back as カメ). Capturing the Leader wins at once.
- **Try:** a Leader *move* that ends on the enemy back rank wins at once if the opponent
  cannot capture the Leader with its next move (`TryRule::LeaderMove`, the default).
  `TryRule::AnyMove` is the reference tool's variant and is kept only for cross-validation.
- Drops go on any empty square, the back rank included. A dropped Turtle does not promote.
  There is no two-pawn rule and no hand limit.
- **Repetition:** the same position (board + hands + side to move) for the **3rd time** = draw.
- No legal move = loss for the side to move (practically unreachable).
- `Position::play(m)` returns `Outcome::{None, LeaderCaptured, Try}` from the mover's point
  of view. **Repetition is not visible to `Position`**: use `Game` (C++) or keep the list of
  `key`s yourself (Python).

### 2.6 Game (history, undo, repetition)

```cpp
pk::Game game(pk::Position::initial(pk::Geometry::get(4, 3)));   // GameRules{repetitionDraw=3, maxPlies=0}
game.play(game.position().parseMove("1a2a"));   // false if illegal or the game is over
game.undo();
game.over(); game.result();   // GameResult::{Ongoing, SelfWins, OppWins, Draw}
game.reason();                // EndReason::{None, LeaderCaptured, Try, NoMoves, Repetition, MaxPlies}
game.keys();                  // Zobrist keys of all positions so far (current one last): pass to the searchers
game.repetitionCount();       // how often the current position has occurred (1 = first time)
```

`Game` is not exposed to Python. There, keep `history = [p.key, ...]` yourself: append
`p.key` after every move and count occurrences for the 3-fold rule.

### 2.7 Value conventions (always from the side to move's point of view)

| Machine | Representation |
| --- | --- |
| Tablebase | `TbValue{wdl, plies}`: `wdl` +1 win / 0 draw / −1 loss; `plies` = plies until the game is decided with optimal play, the deciding move included (0 for draws). Text form `W13`, `L78`, `D`. |
| Alpha-beta | `score` in "centi-turtles" (a Turtle ≈ 110). `|score| ≥ 29000` means a forced result found: `plies = 30000 − |score|` (`isMateScore`, `matePlies`). |
| Network | `value` ∈ [−1, 1] = P(win) − P(loss); `wdl_logits` (win, draw, loss); `moves_left` ≈ plies to the end. |

Suggested 形勢判断 mapping for UI text: tablebase W/D/L directly. Alpha-beta: score
> +300 "優勢", < −300 "劣勢", in between "互角", or "N手で勝ち/負け" for mate scores. Network:
value thresholds ±1/3 for W/D/L.

---

## 3. Rules engine API (all machines build on it)

C++ header `engine/include/pukapuka/core.hpp` (namespace `pk`):

```cpp
const Geometry& g = Geometry::get(4, 4);              // cached; TryRule::LeaderMove by default
Position p = Position::initial(g);                    // or Position::fromString("4x4 ...")
std::vector<Move> ms = p.legalMoves();                // or p.generate(Move buf[MAX_MOVES])
bool ok = p.isLegal(m);
Position q = p; Outcome o = q.play(m);                // copy-make; o != Outcome::None => mover won
Move win; bool w = p.hasImmediateWin(&win);           // side to move can capture the Leader / try now
bool danger = p.threatened();                         // opponent could win at once if it were its move
p.attackersOf(sq, side); p.attackMap(side);           // bitboards (bit sq = 1ull << sq) for highlighting
p.leaderSq[SELF]; p.hand[OPP][handIndex(DOLPHIN)];    // raw state
p.pretty();                                           // multi-line text board
```

Python (`from pukapuka_az import core`):

```python
p = core.Position.initial(4, 3)                 # or core.Position.from_string("4x3 D..w/LTtl/W..d - S")
for m in p.legal_moves():
    print(p.move_to_string(m), p.move_to_japanese(m), m.from_sq, m.to_sq, m.piece, m.is_drop, m.promotes)
q = p.copy(); outcome = q.play(p.parse_move("1a2a"))   # 0 none, 1 leader captured, 2 try; raises on illegal
q.side_to_move, q.key, q.has_immediate_win(), q.threatened(), q.to_string(), q.pretty()
```

`Position` is a small value type (about 200 bytes) and copying is the intended way to explore.
`Geometry::get` is thread-safe. A `Position` is not shared between threads.

---

## 4. Exact 3x4 tablebase

### 4.1 What it is

`dobutsu.tb` (167,527,962 bytes, 1 byte per position) is generated by the vendored
clausecker/dobutsu code. Loading reads the whole file into RAM (≈160 MB, ~0.1–0.5 s).
A probe takes microseconds. Format and validation: `tablebase/README.md`, `docs/validation.md`.

### 4.2 Coverage

`Tablebase3x4::compatible(p)` is true for 4x3 positions with exactly 1 Leader per side and
2 Whales, 2 Dolphins and 2 Turtles (incl. golden) in total on the board and in hands. Every
position reachable from the start qualifies. **Not covered** (`probe` returns `nullopt` /
`None`, `analyze` returns empty):

- other piece sets (for example a custom board setup with pieces removed);
- rare post-blunder positions where a Leader already stands on the enemy back rank and a
  short search cannot resolve them.

In both cases the GUI must fall back to alpha-beta and label the result "近似". The CLI
already does this.

### 4.3 C++

```cpp
#include "pukapuka/tablebase.hpp"
pk::Tablebase3x4 tb;
std::string err;
if (!tb.load("dobutsu.tb", &err)) { /* show err, fall back to alpha-beta */ }   // ".tb.xz" needs liblzma
std::optional<pk::TbValue> v = tb.probe(p);          // value of p for the side to move
std::vector<pk::TbMoveInfo> a = tb.analyze(p);       // every legal move, best first
for (auto& x : a) {
  x.move;                 // the move
  x.value;                // TbValue for the mover after this move (W/D/L, plies)
  x.oppReplies;           // number of opponent replies after this move
  x.oppGoodReplies;       // replies that keep the opponent's best result class
}
tb.analyze(p, /*replyStats=*/false);                 // faster: no reply statistics
```

Order of `analyze()`: fastest win > slower win > draw > longest loss > shortest loss. Ties
are broken by a smaller `oppGoodReplies / oppReplies` first, i.e. moves where the CPU has
fewer correct answers. The best move is `a[0]`. "All best moves" are all entries with
`value == a[0].value`. For the user, who usually plays the theoretically lost side:

- **最長抵抗:** `a[0]` in a lost position.
- **等對手失誤:** among the losing moves, a low `oppGoodReplies / oppReplies`. Showing it as
  "CPU must find 1 of 12 replies" is very informative.

The expected opponent reply (red dashed arrow) is `tb.analyze(child)[0].move` for the
position after the user's move.

Thread safety: after `load()`, `probe` and `analyze` are const and safe to call from many
threads. Keep one instance per process; it is 160 MB.

### 4.4 Python

```python
tb = core.Tablebase("dobutsu.tb")                     # raises RuntimeError if missing/corrupt
core.Tablebase.compatible(p)
tb.probe(p)            # (wdl, plies) or None
tb.analyze(p, True)    # [{"move", "wdl", "plies", "opp_replies", "opp_good_replies"}, ...]
core.Tablebase.generate("dobutsu.tb", 4)              # build the file (Linux/macOS/WSL)
```

### 4.5 CLI

```bash
build/pukapuka analyze --start 4x3 --tb dobutsu.tb --json
```

```json
{"engine":"tablebase","exact":true,"value":"L78","moves":[
  {"move":"1a2a","ja":"2一イルカ","value":"L78","wdl":-1,"plies":78,"opp_replies":4,"opp_good_replies":1}, ...]}
```

The tablebase path can also be given via the environment variable `PUKAPUKA_TB`. If the
file is missing or the position is not covered, the same command prints the alpha-beta
JSON shown in 5.6.

---

### 4.6 Generic exact tables (`*.pktb`) and the common interface

`pk::ExactOracle` is implemented by both `Tablebase3x4` and `GenericTablebase`:
`covers(p)`, `probe(p)`, `analyze(p, replyStats)`, with the same value conventions and
ordering as 4.3. A GUI should load every table it finds and, for each position, use the
first one with `covers(p) == true`:

```cpp
std::vector<std::unique_ptr<pk::ExactOracle>> tables;   // dobutsu.tb, 4x4_W2D2T2.pktb, 4x4_W2D4.pktb
// load: Tablebase3x4::load(path) for *.tb, GenericTablebase::load(path) for *.pktb
for (auto& t : tables) if (t->covers(p)) { auto moves = t->analyze(p); /* exact */ break; }
```

```python
tables = [core.load_exact_table(p) for p in ("dobutsu.tb", "4x4_W2D2T2.pktb", "4x4_W2D4.pktb")]
t = next((t for t in tables if t.covers(p)), None)
```

`*.pktb` covers every position of its board size and material (both Leaders plus the
listed totals, on the board or in hand), with `TryRule::LeaderMove`. Loading reads the
whole file into RAM: 13.1 GiB for `W2D2T2`, 0.62 GiB for `W2D4`. The CLI accepts
`--tb dobutsu.tb,4x4_W2D2T2.pktb,...` and picks the covering table per position.

---

## 5. Alpha-beta search

### 5.1 What it is

Iterative-deepening PVS with a Zobrist transposition table, quiescence search
(captures, promotions, threat evasions), threat extensions, killer/history ordering,
late-move reductions and MultiPV. The evaluation is hand-written: material, advancement
and Leader safety (`engine/src/eval.cpp`).

The search treats any repetition of a position as a draw, using the game history plus
its own search path. Results that depend on such a repetition are not stored as scores
in the transposition table.

Speed is about 8M nodes/s per core. On 4x4 it reaches depth 13 in about 1 s.

Against the exact 3x4 answers, at ~60 ms/move:
- keeps the theoretical result in 98.8% of decision positions;
- plays the DTM-optimal move 93.0% of the time;
- resistance in lost positions 98.1%.

These numbers come from the (now removed) `crossval/bench_search`; see git history.

### 5.2 C++

```cpp
#include "pukapuka/search.hpp"
pk::Searcher s(64);                       // transposition table size in MB; keep one per analysis thread
pk::SearchLimits lim;
lim.timeMs = 1000;                        // <= 0: no time limit (depth 1 always completes)
lim.maxDepth = 64;
lim.maxNodes = 0;                         // 0 = unlimited
lim.multiPV = 5;                          // number of root moves with exact scores
lim.drawScore = 0;                        // score of a repetition draw for the root side
pk::SearchInfo info = s.search(p, game.keys(), lim, [&](const pk::SearchInfo& it) {
  // called after every completed depth: update the candidate list / arrows live
});
info.depth; info.seldepth; info.nodes; info.timeMs;
for (const pk::SearchLine& l : info.lines) {   // ALL root moves, best first
  l.move; l.score;
  l.bound;   // Bound::Exact for the first multiPV lines, Bound::Upper ("<= score") for the rest
  l.pv;      // principal variation starting with l.move (pv[1] = predicted reply)
}
s.stop();          // from another thread: ends the search soon, returns the last completed depth
s.clearTT();       // e.g. on "new game"
```

Notes:

- Pass the game history (`game.keys()`) so repetitions are handled. Passing `{}` is fine for
  a freshly set-up position.
- `info.lines[i].pv` contains legal moves from `p`. Validate them before drawing in case the
  position changed meanwhile. The PV may stop early, e.g. after an immediate win.
- The search stops by itself when a forced result is proven within the searched depth, or
  after ~55% of the time budget if the next depth would not finish.
- **Not thread-safe per instance:** one `Searcher` per thread. `stop()` may be called from any thread.
- `pk::searchPosition(p, lim, history)` is a one-shot helper with a thread-local searcher.

### 5.3 Python

```python
s = core.Searcher(64)
r = s.search(p, history=[...], time_ms=1000, max_depth=64, nodes=0, multipv=5)   # releases the GIL
r["depth"], r["nodes"], r["ms"]
for line in r["lines"]:
    line["move"], line["score"], line["exact"], line["mate"], line["pv"]   # pv: list of Move
plies = core.SCORE_MATE - abs(line["score"]) if line["mate"] else None
```

No live per-depth callback in Python yet. Call `search` with growing `max_depth` if you
need progress updates.

### 5.4 Interpreting mate scores

A mate score comes from an actual sequence that ends the game inside the searched tree, so
a reported **win** is reliable. A reported **loss** can occasionally be too pessimistic,
because late-move reductions may hide a defence. Label both "読み切り（探索）", not "精確解".
A proof mode without reductions is planned on the engine side.

### 5.5 Evaluation weights

`Searcher::setWeights(EvalWeights)` changes the hand-written evaluation (see `eval.hpp`).
`referenceWeights()` is the reference tool's evaluation. `setEvaluator(fn)` replaces the
leaf evaluation entirely: this is the hook for "network value at the leaves". Plugging the
network in is planned on the model side; the GUI should not depend on it yet.

### 5.6 CLI

```bash
build/pukapuka analyze --pos "4x4 D..d/LTtw/WTtl/D..d - S" --moves "2c3c 4b3c" --time 1500 --multipv 5 --json
```

```json
{"engine":"alphabeta","exact":false,"depth":13,"nodes":9399552,"ms":1162,"moves":[
  {"move":"2c3c","ja":"3三カメ","score":27,"exact_score":true,"mate":false,"pv":"2c3c 4b3c 2b3b ..."}, ...]}
```

`--moves` replays moves after `--pos`/`--start`, so repetition history is respected. If the
game is already over, the output is `{"game_over":true}`. Each call is a fresh process: it
reloads the tablebase and starts with an empty transposition table. For interactive use,
link the library or use the Python module (see 7.4).

---

## 6. AlphaZero network + MCTS

### 6.1 Model files (delivered by the model side)

`best.onnx` + `best.json`, one pair per board. `best.json`:

```json
{"format": "pukapuka-pvnet-2", "board": "4x3", "cols": 4, "rows": 3, "planes": 19, "actions": 132,
 "outputs": ["policy_logits", "wdl_logits", "value", "moves_left"], "parameters": 366871, ...}
```

Check `format`, `cols`, `rows` before use. Size: about 1.5 MB for 3x4 and a few MB for 4x4
(float32 weights). The model side may later deliver fp16 or larger models.

### 6.2 ONNX contract (`docs/encoding.md` is authoritative; reference implementation `engine/src/nn.cpp`)

- Input `planes`: float32 `[batch, 19, rows, cols]`, in the **canonical frame**: if OPP is to
  move, rotate the board 180° (`sq → (rows-1-r)*cols + (cols-1-c)`) and swap colours, so
  the side to move always looks like SELF.
  - Planes 0–4: own L, W, D, T, G.
  - Planes 5–9: enemy L, W, D, T, G.
  - Planes 10–12 / 13–15: own / enemy hand W, D, T as count/2 (constant planes).
  - Plane 16: the position occurred before at least once. Plane 17: at least twice.
  - Plane 18: constant 1.
- Outputs:
  - `policy_logits [batch, 11·n]`, with n = rows·cols. A board move is
    `canonical_from * 8 + dir`; a drop is `8n + hand_type*n + canonical_to` (hand_type
    0 W, 1 D, 2 T). **Mask illegal actions before softmax.**
  - `wdl_logits [batch, 3]`.
  - `value [batch]` = P(win) − P(loss).
  - `moves_left [batch]` (plies).
- In C++ / Python the encoding is a library call. Do not re-implement it unless you must,
  as in JS (see 7.2):

```cpp
#include "pukapuka/nn.hpp"
std::vector<float> x(pk::nn::numInputs(*p.g));
pk::nn::encode(p, game.repetitionCount() - 1, x.data());
int a = pk::nn::actionIndex(p, m);      // move -> action
pk::Move m2 = pk::nn::actionToMove(p, a);   // action -> move (null if illegal)
```

```python
x = core.encode(p, previous_occurrences)    # np.float32 [19, rows, cols]
core.action_index(p, m); core.action_to_move(p, a); core.legal_mask(p)
```

Raw policy alone (argmax of masked logits) is a weak but instant suggestion. The real
strength comes from MCTS on top.

### 6.3 MCTS: using the existing C++ implementation (PC, Python)

`BatchMcts` runs many independent searches and batches their leaf evaluations. The caller
owns the network. For a GUI, use **analysis mode** with one slot per position to analyse:

```python
import numpy as np, onnxruntime as ort
from pukapuka_az import core

sess = ort.InferenceSession("best.onnx", providers=["CPUExecutionProvider"])
cfg = core.MctsConfig()
cfg.simulations = 400          # 200-800; more = stronger and slower
cfg.add_noise = False          # analysis: no Dirichlet noise
cfg.threads = 1
mcts = core.BatchMcts(4, 3, 1, cfg, 1)       # cols, rows, slots, config, seed
mcts.set_root(0, p, history)                 # history: list of keys of the game so far
feats = np.zeros((1, core.NUM_PLANES, 3, 4), np.float32)
ids = np.zeros(1, np.int32); sides = np.zeros(1, np.int32)
while not mcts.analysis_done():
    n = mcts.gather(feats, ids, sides)
    if n == 0:
        break
    logits, wdl, value, moves_left = sess.run(None, {"planes": feats[:n]})
    mcts.scatter(logits, value, n, moves_left)
st = mcts.root_stats(0)
# st: moves, visits, q (value after each move for the side to move), prior, moves_left,
#     root_value, root_moves_left, total_visits
best = st["moves"][int(np.argmax(st["visits"]))]
```

- Candidate ranking: sort moves by `visits`. Show `q` as 形勢 and `prior` as the network's
  first impression.
- 400 simulations means 400 network calls of batch 1, which is slow on CPU. When several
  positions must be analysed (e.g. all candidate moves), put them in separate slots so
  they share batches.
- C++ use is identical: `pk::BatchMcts` in `engine/include/pukapuka/mcts.hpp`, with
  `gather(float* features, int* slotIds, int* rootSides, int maxBatch)` and
  `scatter(logits, values, n, movesLeft)`. The network runs in between, e.g. with ONNX
  Runtime's C++ API.
- `MctsConfig` fields that matter for analysis:
  - `simulations`;
  - `cpuctInit` 1.25 / `cpuctBase` 19652;
  - `fpuReduction` 0.25;
  - `movesLeftWeight` 0.1 / `movesLeftThreshold` 0.5 / `movesLeftScale` 20;
  - `repetitionDraw` 3, `maxPlies`;
  - `addNoise = false` and `temperaturePlies = 0` (deterministic).

  The model side may retune the defaults. Read them from the model's json if they appear
  there later.

### 6.4 MCTS algorithm (spec for a port, e.g. JavaScript for the web page)

If the engine is not compiled to WASM, the web page needs its own MCTS. Reproduce
`engine/src/mcts.cpp` exactly:

1. **Node data:**
   - `N`: visits.
   - `W`: sum of values from the view of the player who moved *into* the node.
   - `M`: sum of moves-left estimates.
   - `prior`, `children`, and terminal flag/value.
2. **Selection at node `x`** (side to move s), over children c:
   - `cpuct = cpuctInit + ln((N_x + cpuctBase + 1) / cpuctBase)`
   - `Q_c = W_c / N_c` if `N_c > 0`, else `FPU = −W_x/N_x − fpuReduction` (0 − fpuReduction at an unvisited x).
   - Moves-left adjustment (only if `N_c > 0` and `|Q_c| > threshold`):
     `Q_c += −sign(Q_c) · min(1, (|Q_c|−thr)/(1−thr)) · weight · tanh((M_c/N_c − (M_x/N_x − 1)) / scale)`.
   - `U_c = cpuct · prior_c · sqrt(max(1, N_x)) / (1 + N_c)`; pick the max of `Q_c + U_c`.
3. **Terminal check** when a child is first reached:
   - The move ended the game (Leader captured / try): the child value is −1 for the side
     to move at the child.
   - The child position occurs for the `repetitionDraw`-th time (game history + path) → 0.
   - The ply limit is reached → 0.
   - Terminal nodes return their value directly. Their moves-left estimate is 0.
4. **Expansion:** run the net on the leaf.
   - Priors = softmax of the logits over legal moves only.
   - Leaf value v = `value` output (side to move's view), ml = `moves_left` output.
   - A leaf without legal moves is terminal with value −1.
5. **Backup** from the leaf up: `N += 1; W += −v; M += ml`, then `v = −v; ml += 1` at each step up.
6. **Final move choice in analysis:** most visited child.

### 6.5 Combining with alpha-beta (planned design; the model side will provide it)

Per the handoff:
- The network handles strategy. A shallow alpha-beta catches tactics.
- Proven wins/losses from alpha-beta override the network's preference.
- On 3x4 the PC version uses the tablebase, which overrides everything.

Until the combined engine exists, a GUI can show them side by side: alpha-beta candidate
list plus the network's best move and value.

---

## 7. Recommended integration per product

### 7.1 PC version

- Link the C++ libraries, or embed Python with `pukapuka_az.core`.
- Startup: load `dobutsu.tb` once (try the configured path, then `PUKAPUKA_TB`). If it is
  missing, show "精確解不可用（找不到求解表）" and use alpha-beta.
- 3x4: `tb.analyze(game.position())` on every position change. It is instant, no worker thread needed.
- 4x4 (and the 3x4 fallback): run `Searcher::search` on a worker thread with an
  `onIteration` callback for live updates. Call `stop()` when the position changes.
- Later, the network: `BatchMcts` analysis mode with ONNX Runtime, on the same worker thread.

### 7.2 Web version

- The handoff plan: engine → WASM, ONNX Runtime Web for the model, alpha-beta "can be JS",
  everything in a Web Worker, no tablebase.
- Recommended: compile `engine/src/{core,eval,search,nn,mcts}.cpp` with Emscripten
  (no tablebase / OpenMP). They are plain C++17 without system dependencies. Expose a
  small C API: set position, legal moves, play, search with limits, gather/scatter. That
  keeps one implementation of the rules instead of a JS re-write.
- If you write JS instead, cross-validate it with random games compared
  move-for-move against the C++ engine. There are 0 mismatches today, so treat any
  mismatch as a bug.
- Label everything "近似". On 3x4, mention that the PC version has the exact solution.

### 7.3 Arrows and candidate list mapping

| UI element | Tablebase | Alpha-beta | MCTS |
| --- | --- | --- | --- |
| Best move (green solid) | `analyze()[0].move` | `lines[0].move` | most visited |
| Predicted reply (red dashed) | `analyze(child)[0].move` | `lines[0].pv[1]` | most visited child of the best move (needs tree access; or a second search) |
| Candidate ranking | `analyze()` order | `lines` order (exact ones first) | visits |
| Main line | follow `analyze()[0]` repeatedly | `lines[i].pv` | follow most visited |
| 形勢 | `TbValue` (W/D/L + plies) | `score` / mate plies | `root_value`, `q` |

### 7.4 Gaps the GUI side may need (tell the model side, or add them)

- No persistent JSON-lines server mode in the CLI yet. Each `pukapuka analyze` call is a
  new process.
- `Game` is not in the Python bindings.
- No live per-depth callback in Python for alpha-beta.
- CLI text output uses fixed-width padding that misaligns Japanese names. Use `--json`.

---

## 8. File map

| Path | Contents |
| --- | --- |
| `engine/include/pukapuka/core.hpp` | Geometry, Position, Move, Game, notation |
| `engine/include/pukapuka/search.hpp`, `eval.hpp` | alpha-beta, evaluation |
| `engine/include/pukapuka/nn.hpp` | NN input/action encoding |
| `engine/include/pukapuka/mcts.hpp` | batched MCTS (`BatchMcts`, `MctsConfig`, `RootStats`) |
| `tablebase/include/pukapuka/tablebase.hpp` | `Tablebase3x4`, `TbValue`, `TbMoveInfo` |
| `engine/tools/cli.cpp` | CLI (reference for how to call everything) |
| `training/src/bindings.cpp` | Python API (exact names and argument defaults) |
| `docs/rules.md`, `docs/encoding.md`, `tablebase/README.md`, `docs/validation.md` | details |
