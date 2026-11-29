// Run the reference tool's own search (alpha-beta + hand-written evaluation) on positions
// produced by `bench_search --dump`, printing the chosen move per line (for --refmoves).
// usage: node ref_bench.mjs --src <index.html|URL> --in positions.txt [--time 1300] [--depth 14]
import fs from 'node:fs';
import { loadReferenceEngine } from './ref_engine.mjs';

const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, arr) => {
  if (v.startsWith('--')) a.push([v.slice(2), arr[i + 1]]); return a; }, []));
const R = await loadReferenceEngine(args.src || 'https://holodori-tools.github.io/pukapuka-guide-tool/');
R.setTimeLimit(+(args.time || 1300));
const depth = +(args.depth || 14);
const fmtMove = (m) => (m.drop ? `d${m.piece}@${m.to}` : `${m.from}-${m.to}${m.promote ? '+' : ''}`);
for (const line of fs.readFileSync(args.in, 'utf8').split('\n')) {
  if (!line.trim()) continue;
  const [cols, rows, turn, b, hs, ho] = line.split(' ');
  const s = R.createInitialState(+cols, +rows);
  s.board = b.split(',').map(Number);
  const h1 = hs.split(',').map(Number), h2 = ho.split(',').map(Number);
  s.handSelf = { 2: h1[0], 3: h1[1], 4: h1[2] };
  s.handOpp = { 2: h2[0], 3: h2[1], 4: h2[2] };
  s.turn = +turn;
  R.clearTT();
  const res = R.analyzePosition(s, depth);
  console.log(res.results.length ? fmtMove(res.results[0].move) : 'none');
}
