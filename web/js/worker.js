// Analysis worker: runs the WebAssembly engine off the main thread.
// Messages in:  {type: "model", url} | {type: "mcts", id, start, moves, sims, step}
//               {type: "ab", id, start, moves, depth} | {type: "cancel"}
// Messages out: {type, id, ok, data, done, error}
import createEngine from "../engine/pk_engine.js";

const ready = createEngine();
let M = null;
let current = 0;  // id of the job that may run; older loops stop at their next step
let modelUrl = null;
const modelCache = new Map();

const J = (name, types, args) => JSON.parse(M.ccall(name, "string", types, args));
const tick = () => new Promise((r) => {
  const ch = new MessageChannel();
  ch.port1.onmessage = r;
  ch.port2.postMessage(0);
});

async function loadModel(url) {
  if (modelUrl === url) return { ok: true };
  let buf = modelCache.get(url);
  if (!buf) {
    const res = await fetch(url);
    if (!res.ok) return { ok: false, error: `HTTP ${res.status}` };
    buf = new Uint8Array(await res.arrayBuffer());
    modelCache.set(url, buf);
  }
  const p = M._malloc(buf.length);
  M.HEAPU8.set(buf, p);
  const rc = M.ccall("pk_net_load", "number", ["number", "number"], [p, buf.length]);
  M._free(p);
  if (rc !== 0) return { ok: false, error: J("pk_net_info", [], []).error };
  modelUrl = url;
  return { ok: true };
}

async function mcts({ id, start, moves, sims, step }) {
  const r = J("pk_mcts_begin", ["string", "string"], [start, moves]);
  if (!r.ok) return postMessage({ type: "mcts", id, ok: false, error: r.error, done: true });
  while (current === id) {
    const st = J("pk_mcts_step", ["number"], [step]);
    const done = !st.ok || st.visits >= sims || st.moves.length === 0;
    postMessage({ type: "mcts", id, ok: st.ok, data: st, done, error: st.error });
    if (done) break;
    await tick();
  }
}

async function ab({ id, start, moves, depth }) {
  let last = null;
  for (let d = 2; d <= depth && current === id; d += 2) {
    last = J("pk_ab", ["string", "string", "number", "number"], [start, moves, d, 20000]);
    if (!last.ok || (last.lines[0] && last.lines[0].mate)) break;
    await tick();
  }
  if (current === id) postMessage({ type: "ab", id, ok: !!last?.ok, data: last, done: true, error: last?.error });
}

let modelLoad = Promise.resolve();

onmessage = async (e) => {
  const msg = e.data;
  if (!M) M = await ready;
  if (msg.type === "model") {
    current = 0;
    modelLoad = modelLoad.then(() => loadModel(msg.url)).catch((err) => ({ ok: false, error: String(err) }));
    const res = await modelLoad;
    postMessage({ type: "model", url: msg.url, ...res });
  } else if (msg.type === "cancel") {
    current = 0;
  } else if (msg.type === "mcts") {
    current = msg.id;
    await modelLoad;
    if (current === msg.id) await mcts(msg);
  } else if (msg.type === "ab") {
    current = msg.id;
    await ab(msg);
  }
};
