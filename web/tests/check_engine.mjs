// Node smoke test of the WebAssembly engine.
//   node web/tests/check_engine.mjs                       rules, alpha-beta, MCTS with web/models/*.pkn
//   node web/tests/check_engine.mjs model.pkn ref.json    + compare the network with onnxruntime
//                                                         (ref.json from onnx2pkn.py --dump-reference)
import { readFileSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import createEngine from "../engine/pk_engine.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const M = await createEngine();
const call = (name, types, args) => M.ccall(name, "string", types, args);
const J = (name, types, args) => JSON.parse(call(name, types, args));
let failures = 0;
const check = (cond, msg) => { if (!cond) { failures++; console.log("FAIL", msg); } else console.log("ok  ", msg); };

function loadNet(file) {
  const buf = readFileSync(file);
  const p = M._malloc(buf.length);
  M.HEAPU8.set(buf, p);
  const rc = M.ccall("pk_net_load", "number", ["number", "number"], [p, buf.length]);
  M._free(p);
  return rc;
}

// rules
const s0 = J("pk_state", ["string", "string"], ["4x3 D..w/LTtl/W..d - S", ""]);
check(s0.ok && s0.legal.length === 4, `4x3 start: ${s0.legal.length} legal moves`);
const s1 = J("pk_state", ["string", "string"], ["4x3 D..w/LTtl/W..d - S", "2b3b"]);
check(s1.ok && s1.pos === "4x3 D..w/L.Tl/W..d T O", `capture: ${s1.pos}`);
const bad = J("pk_state", ["string", "string"], ["4x3 D..w/LTtl/W..d - S", "1a1a"]);
check(!bad.ok, "illegal move rejected");
const rep = J("pk_state", ["string", "string"], ["4x3 D..w/LTtl/W..d - S", "1a2a 4c3c 2a1a 3c4c 1a2a 4c3c 2a1a 3c4c"]);
check(rep.over && rep.result === "draw" && rep.reason === "repetition", "third repetition = draw");

// alpha-beta
const mateIn1 = J("pk_ab", ["string", "string", "number", "number"], ["4x3 D..w/L.Tl/W..d t O", "", 6, 2000]);
check(mateIn1.ok && mateIn1.lines.length > 0, `alpha-beta depth ${mateIn1.depth}, best ${mateIn1.lines[0]?.move.m}`);
for (const d of [6, 8, 10, 12]) {
  const t = Date.now();
  const r = J("pk_ab", ["string", "string", "number", "number"], ["4x4 D..d/LTtw/WTtl/D..d - S", "", d, 20000]);
  console.log(`     4x4 start depth ${d}: ${r.lines[0].move.m} score ${r.lines[0].score} ${r.nodes} nodes ${Date.now() - t} ms`);
}

// network vs onnxruntime
const [pkn, refFile] = process.argv.slice(2);
if (pkn && refFile) {
  check(loadNet(pkn) === 0, `load ${pkn}`);
  const info = J("pk_net_info", [], []);
  const ref = JSON.parse(readFileSync(refFile, "utf8"));
  const ni = info.planes * info.cols * info.rows, na = info.actions;
  const inp = M._malloc(ref.count * ni * 4), out = M._malloc(ref.count * (na + 4) * 4);
  M.HEAPF32.set(Float32Array.from(ref.input), inp / 4);
  M.ccall("pk_net_raw", "number", ["number", "number", "number"], [inp, ref.count, out]);
  const o = M.HEAPF32.subarray(out / 4, out / 4 + ref.count * (na + 4));
  let err = 0;
  for (let i = 0; i < ref.count; i++) {
    for (let a = 0; a < na; a++) err = Math.max(err, Math.abs(o[i * (na + 4) + a] - ref.policy_logits[i * na + a]));
    for (let k = 0; k < 3; k++) err = Math.max(err, Math.abs(o[i * (na + 4) + na + k] - ref.wdl_logits[i * 3 + k]));
    if (ref.moves_left) err = Math.max(err, Math.abs(o[i * (na + 4) + na + 3] - ref.moves_left[i]) / 20);
  }
  check(err < 1e-3, `network matches onnxruntime (max abs error ${err.toExponential(2)})`);
  M._free(inp); M._free(out);
}

// MCTS with the bundled models
for (const [board, start] of [["4x3", "4x3 D..w/LTtl/W..d - S"], ["4x4", "4x4 D..d/LTtw/WTtl/D..d - S"]]) {
  const file = path.join(here, "..", "models", `${board}.pkn`);
  if (!existsSync(file)) { console.log(`skip MCTS ${board}: no model`); continue; }
  check(loadNet(file) === 0, `load models/${board}.pkn`);
  check(J("pk_mcts_begin", ["string", "string"], [start, ""]).ok, "mcts begin");
  const t = Date.now();
  let st;
  for (let i = 0; i < 8; i++) st = J("pk_mcts_step", ["number"], [50]);
  const ms = Date.now() - t;
  check(st.visits >= 400, `MCTS ${board}: ${st.visits} visits in ${ms} ms (${Math.round(st.visits / ms * 1000)}/s), best ${st.moves[0].move.m}, value ${st.value}, pv ${st.pv.map(m => m.m).join(" ")}`);
}
process.exit(failures ? 1 : 0);
