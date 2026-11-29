// Cross-validation, part 1: dump random positions + legal moves + outcomes using the
// rules engine of the reference tool (https://holodori-tools.github.io/pukapuka-guide-tool/).
// The reference tool's source is NOT stored in this repository; it is fetched (or read
// from a local copy) at test time.
//
// usage: node ref_js_dump.mjs [--src index.html|URL] [--cols 4 --rows 3] [--games N] [--seed S] > dump.txt
import { loadReferenceEngine } from './ref_engine.mjs';

const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, arr) => {
  if (v.startsWith('--')) a.push([v.slice(2), arr[i + 1]]); return a; }, []));
const src = args.src || 'https://holodori-tools.github.io/pukapuka-guide-tool/';
const cols = +(args.cols || 4), rows = +(args.rows || 3);
const games = +(args.games || 1000);
let seed = +(args.seed || 12345);
const rand = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; };
const ri = (n) => Math.floor(rand() * n);

const fmtMove = (m) => (m.drop ? `d${m.piece}@${m.to}` : `${m.from}-${m.to}${m.promote ? '+' : ''}`);
const fmtState = (s) => `${s.turn} ${s.board.join(',')} ${s.handSelf[2]},${s.handSelf[3]},${s.handSelf[4]} ${s.handOpp[2]},${s.handOpp[3]},${s.handOpp[4]}`;

function randomState(R) {
  const s = R.createInitialState(cols, rows);
  s.board.fill(0);
  const n = cols * rows;
  const empty = () => { for (;;) { const k = ri(n); if (s.board[k] === 0) return k; } };
  s.board[empty()] = R.SELF * R.LEADER;
  s.board[empty()] = R.OPP * R.LEADER;
  const pool = rows === 4 ? [2, 2, 3, 3, 3, 3, 4, 4, 4, 4] : [2, 2, 3, 3, 4, 4];
  for (const t of pool) {
    const side = rand() < 0.5 ? R.SELF : R.OPP;
    if (rand() < 0.35) { (side === R.SELF ? s.handSelf : s.handOpp)[t]++; continue; }
    const k = empty();
    const tt = (t === 4 && rand() < 0.3) ? 5 : t;
    s.board[k] = side * tt;
  }
  s.turn = rand() < 0.5 ? R.SELF : R.OPP;
  return s;
}

const R = await loadReferenceEngine(src);
const out = [];
for (let g = 0; g < games; g++) {
  let s = rand() < 0.5 ? R.createInitialState(cols, rows) : randomState(R);
  for (let ply = 0; ply < 160; ply++) {
    const moves = R.generateMoves(s);
    const keys = moves.map(fmtMove).sort();
    if (moves.length === 0) { out.push(`${cols} ${rows} ${fmtState(s)} | ${keys.join(' ')} | none`); break; }
    const m = moves[ri(moves.length)];
    const next = R.applyMove(s, m);
    out.push(`${cols} ${rows} ${fmtState(s)} | ${keys.join(' ')} | ${fmtMove(m)} ${next.winner} ${fmtState(next)}`);
    if (next.winner !== 0) break;
    s = next;
  }
  if (out.length > 5000) { process.stdout.write(out.join('\n') + '\n'); out.length = 0; }
}
process.stdout.write(out.join('\n') + '\n');
