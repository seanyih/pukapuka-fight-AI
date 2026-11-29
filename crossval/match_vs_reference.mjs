// Head-to-head match: our alpha-beta (tools/pukapuka CLI) vs the reference tool's search.
// usage: node match_vs_reference.mjs --src <index.html|URL> --bin build/pukapuka
//            [--cols 4 --rows 4] [--games 20] [--ms 300] [--opening 2] [--maxplies 200]
import { execFileSync } from 'node:child_process';
import { loadReferenceEngine } from './ref_engine.mjs';

const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, arr) => {
  if (v.startsWith('--')) a.push([v.slice(2), arr[i + 1]]); return a; }, []));
const R = await loadReferenceEngine(args.src || 'https://holodori-tools.github.io/pukapuka-guide-tool/');
const cols = +(args.cols || 4), rows = +(args.rows || 4), games = +(args.games || 20), ms = +(args.ms || 300);
const opening = +(args.opening || 2), maxPlies = +(args.maxplies || 200), bin = args.bin || 'build/pukapuka';
R.setTimeLimit(ms);
let seed = +(args.seed || 5);
const rand = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; };

// our move notation: <col><row-letter><col><row-letter>[+] or T*2b ; squares: col = idx%cols+1, row = 'a'+idx/cols
const sq = (i) => `${i % cols + 1}${String.fromCharCode(97 + Math.floor(i / cols))}`;
const letter = { 2: 'W', 3: 'D', 4: 'T' };
const toOurs = (m) => (m.drop ? `${letter[m.piece]}*${sq(m.to)}` : `${sq(m.from)}${sq(m.to)}`);
const startStr = (s) => {
  const L = { 1: 'L', 2: 'W', 3: 'D', 4: 'T', 5: 'G' };
  const rowsS = [];
  for (let r = 0; r < rows; r++) {
    let t = '';
    for (let c = 0; c < cols; c++) { const v = s.board[r * cols + c]; t += v === 0 ? '.' : (v > 0 ? L[v] : L[-v].toLowerCase()); }
    rowsS.push(t);
  }
  let hand = '';
  for (const t of [2, 3, 4]) hand += letter[t].repeat(s.handSelf[t]) + letter[t].toLowerCase().repeat(s.handOpp[t]);
  return `${cols}x${rows} ${rowsS.join('/')} ${hand || '-'} ${s.turn === 1 ? 'S' : 'O'}`;
};
const key = (s) => `${s.board.join(',')}|${s.handSelf[2]}${s.handSelf[3]}${s.handSelf[4]}|${s.handOpp[2]}${s.handOpp[3]}${s.handOpp[4]}|${s.turn}`;

let ourScore = 0; const tally = { win: 0, draw: 0, loss: 0 };
for (let g = 0; g < games; g++) {
  const oursSide = g % 2 === 0 ? 1 : -1;
  let s = R.createInitialState(cols, rows);
  // shared random opening (same for each pair of games)
  if (g % 2 === 0) seed = 1000 + g;
  for (let i = 0; i < opening; i++) { const mv = R.generateMoves(s); s = R.applyMove(s, mv[Math.floor(rand() * mv.length)]); }
  const start = startStr(s); const played = []; const seen = new Map(); let result = 0, why = 'maxplies';
  for (let ply = 0; ply < maxPlies; ply++) {
    const k = key(s); seen.set(k, (seen.get(k) || 0) + 1);
    if (seen.get(k) >= 3) { why = 'repetition'; break; }
    const moves = R.generateMoves(s);
    if (moves.length === 0) { result = -s.turn; why = 'nomoves'; break; }
    let m;
    if (s.turn === oursSide) {
      const out = execFileSync(bin, ['analyze', '--pos', start, '--moves', played.join(' '), '--time', String(ms), '--multipv', '1', '--json']).toString();
      const best = JSON.parse(out).moves[0].move.replace('+', '');
      m = moves.find((x) => toOurs(x) === best);
      if (!m) throw new Error(`our move ${best} not found`);
    } else {
      R.clearTT();
      m = R.analyzePosition(s, 14).results[0].move;
    }
    played.push(toOurs(m));
    s = R.applyMove(s, m);
    if (s.winner !== 0) { result = s.winner; why = s.winReason; break; }
  }
  const r = result * oursSide;
  tally[r > 0 ? 'win' : r < 0 ? 'loss' : 'draw']++;
  ourScore += r > 0 ? 1 : r === 0 ? 0.5 : 0;
  console.log(`game ${g + 1}: ours as ${oursSide === 1 ? 'SELF' : 'OPP'} -> ${r > 0 ? 'win' : r < 0 ? 'loss' : 'draw'} (${why}, ${played.length} plies)`);
}
console.log(`ours vs reference (${cols}x${rows}, ${ms} ms/move): W ${tally.win} D ${tally.draw} L ${tally.loss}  score ${(ourScore / games * 100).toFixed(1)}%`);
