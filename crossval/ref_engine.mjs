// Loads the rules engine + AI of the reference tool (sections 1-3 of its inline script)
// into a sandbox. The reference tool's code is fetched at run time and is not part of this repo.
import fs from 'node:fs';
import vm from 'node:vm';

export async function loadReferenceEngine(srcPath) {
  let html;
  if (/^https?:/.test(srcPath)) html = await (await fetch(srcPath)).text();
  else html = fs.readFileSync(srcPath, 'utf8');
  const i = html.indexOf('<script>'), j = html.lastIndexOf('</script>');
  let js = html.slice(i + 8, j);
  // keep the rules engine and the AI (sections 1-3), drop the UI (section 4+)
  const cut = js.indexOf('// 4. UI');
  if (cut < 0) throw new Error('cannot locate engine section in reference tool');
  js = js.slice(js.indexOf('{') + 1, cut);
  js = js.replace(/^\s*\/\/ =+\s*$/m, '');
  const exportsCode = `\n;globalThis.__ref = { SELF, OPP, EMPTY, LEADER, WHALE, DOLPHIN, TURTLE_G, TURTLE_K, PIECE_INFO,
    createInitialState, cloneState, generateMoves, applyMove, isSquareAttacked, analyzePosition, evaluate,
    setTimeLimit: (ms) => { timeLimitMs = ms; }, clearTT: () => transpositionTable.clear() };`;
  const ctx = { performance, console, Math, Map, Set, Array, Object, Infinity };
  vm.createContext(ctx);
  vm.runInContext(js + exportsCode, ctx);
  return ctx.__ref;
}

