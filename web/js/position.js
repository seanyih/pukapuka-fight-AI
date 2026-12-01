// Position model for the board UI, in the engine's text format (docs/rules.md):
//   "4x3 D..w/LTtl/W..d - S"   uppercase = SELF (0, blue), lowercase = OPP (1, orange)
// The engine (WebAssembly) is the single source of truth for the rules; this module only
// reads / writes the format so the board can be drawn and edited.

export const LEADER = 1, WHALE = 2, DOLPHIN = 3, TURTLE = 4, GOLDEN = 5;
export const LETTER = { 1: "L", 2: "W", 3: "D", 4: "T", 5: "G" };
export const TYPE_OF = { L: 1, W: 2, D: 3, T: 4, G: 5 };
export const HAND_TYPES = [WHALE, DOLPHIN, TURTLE];
// strongest first (board values in engine/include/pukapuka/eval.hpp)
export const STRENGTH = [LEADER, GOLDEN, DOLPHIN, WHALE, TURTLE];
// setup palette order (the Turtle is used more often than the Golden turtle)
export const PALETTE = [LEADER, TURTLE, DOLPHIN, WHALE, GOLDEN];

// Start positions as laid out in the game (Whale above the Leader for the blue side).
// 4x3: the engine's Position::initial is the row mirror of this, a symmetry of the rules.
// 4x4: the 4-piece challenge set-up of material set B (W2D4), column 1 = W-L-D-D; the
// 6-piece standard set-up does not occur in the game.
export const START = {
  "4x3": "4x3 W..d/LTtl/D..w - S",
  "4x4": "4x4 W..d/L..d/D..l/D..w - S",
};

// Movement directions (drow, dcol) in SELF's frame; forward = +col.
const ALL8 = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
export const DIRS = {
  [LEADER]: ALL8,
  [WHALE]: [[-1, -1], [-1, 1], [1, -1], [1, 1]],
  [DOLPHIN]: [[-1, 0], [1, 0], [0, -1], [0, 1]],
  [TURTLE]: [[0, 1]],
  [GOLDEN]: [[-1, 0], [1, 0], [0, -1], [0, 1], [-1, 1], [1, 1]],
};

export function parse(str) {
  const [dims, rowsStr, handStr = "-", side = "S"] = str.trim().split(/\s+/);
  const [cols, rows] = dims.split("x").map(Number);
  const board = new Array(cols * rows).fill(null);
  rowsStr.split("/").forEach((row, r) => {
    let c = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) { c += +ch; continue; }
      if (ch !== "." && ch !== "-") board[r * cols + c] = { side: ch === ch.toUpperCase() ? 0 : 1, type: TYPE_OF[ch.toUpperCase()] };
      c++;
    }
  });
  const hand = [{ 2: 0, 3: 0, 4: 0 }, { 2: 0, 3: 0, 4: 0 }];
  if (handStr !== "-")
    for (const ch of handStr) {
      let t = TYPE_OF[ch.toUpperCase()];
      if (t === GOLDEN) t = TURTLE;
      if (hand[0][t] !== undefined) hand[ch === ch.toUpperCase() ? 0 : 1][t]++;
    }
  return { cols, rows, board, hand, stm: side === "O" ? 1 : 0 };
}

export function format(p) {
  const rows = [];
  for (let r = 0; r < p.rows; r++) {
    let s = "";
    for (let c = 0; c < p.cols; c++) {
      const pc = p.board[r * p.cols + c];
      s += pc ? (pc.side === 0 ? LETTER[pc.type] : LETTER[pc.type].toLowerCase()) : ".";
    }
    rows.push(s);
  }
  let h = "";
  for (const side of [0, 1])
    for (const t of HAND_TYPES) h += (side === 0 ? LETTER[t] : LETTER[t].toLowerCase()).repeat(p.hand[side][t]);
  return `${p.cols}x${p.rows} ${rows.join("/")} ${h || "-"} ${p.stm === 1 ? "O" : "S"}`;
}

export function clone(p) {
  return { ...p, board: p.board.map((x) => (x ? { ...x } : null)), hand: p.hand.map((h) => ({ ...h })) };
}

export function squareName(p, sq) {
  return `${(sq % p.cols) + 1}${String.fromCharCode(97 + Math.floor(sq / p.cols))}`;
}
