import createEngine from "../engine/pk_engine.js";
import { LANGS, setLang, getLang, t } from "./i18n.js";
import * as P from "./position.js";

const ICON = { 1: "leader", 2: "whale", 3: "dolphin", 4: "turtle", 5: "golden" };
const ICON_URL = Object.fromEntries(Object.entries(ICON).map(([k, n]) => [k, new URL(`../assets/pieces/${n}.svg`, import.meta.url).href]));
const SIMS = { "4x3": 1600, "4x4": 800 };  // MCTS budget per position
const STEP = { "4x3": 64, "4x4": 32 };     // simulations between UI updates
const LABEL = { "4x3": "3x4", "4x4": "4x4" }; // the game calls 4 columns x 3 rows "3x4"
// Per-language pages (web/<path>/index.html, made by web/tools/gen_lang_pages.py).  The root
// page uses the saved language; a language page always uses its own.
const LANG_PATH = { ja: "ja", en: "en", "zh-Hant": "zh-hant", "zh-Hans": "zh-hans" };
const SITE_ROOT = new URL("../", import.meta.url);
const PAGE_LANG = document.documentElement.dataset.pageLang || "";

const $ = (id) => document.getElementById(id);
const store = {
  get(k, d) { try { const v = localStorage.getItem("pk." + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("pk." + k, JSON.stringify(v)); } catch { /* private mode */ } },
};

// ---------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------
const S = {
  size: store.get("size", "4x3") === "4x4" ? "4x4" : "4x3",
  mode: "play",
  start: "",
  moves: [],
  info: null,        // engine state of the current position (legal moves, result)
  pos: null,         // parsed current position
  setupPos: null,    // position being edited in setup mode
  sel: null,         // {kind: "board", sq} | {kind: "hand", side, type}
  palette: null,     // setup: {side, type}
  notice: "",
  panelOpen: store.get("panel", true),
  abOn: store.get("ab", true),
  depth: [6, 8, 10, 12].includes(store.get("depth", 8)) ? store.get("depth", 8) : 8,
  nn: { id: 0, key: "", result: null, running: false, error: "" },
  ab: { id: 0, key: "", result: null, running: false, depth: 0 },
};
let jobId = 0;
let E = null;  // main-thread engine (rules)

const keyOf = (moves = S.moves) => `${S.start}|${moves.join(" ")}`;
const engineState = (start, moves) => JSON.parse(E.ccall("pk_state", "string", ["string", "string"], [start, moves]));

// ---------------------------------------------------------------------------
// workers
// ---------------------------------------------------------------------------
const nnW = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const abW = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

nnW.onmessage = ({ data: m }) => {
  if (m.type === "model") {
    if (!m.ok) S.nn.error = "model";
  } else if (m.type === "mcts" && m.id === S.nn.id) {
    if (m.ok) { S.nn.result = m.data; S.nn.error = ""; }
    else S.nn.error = m.error || "error";
    S.nn.running = !m.done;
    renderAnalysis();
  }
};
abW.onmessage = ({ data: m }) => {
  if (m.type === "ab" && m.id === S.ab.id) {
    S.ab.result = m.ok ? m.data : null;
    S.ab.running = false;
    renderAnalysis();
  }
};

function loadModel() {
  S.nn.error = "";
  nnW.postMessage({ type: "model", url: new URL(`../models/${S.size}.pkn`, import.meta.url).href });
}

function analyze() {
  const id = ++jobId;
  const live = S.mode === "play" && S.info && !S.info.over;
  S.nn = { id, key: keyOf(), result: null, running: live, error: S.nn.error === "model" ? "model" : "" };
  if (!live) {
    nnW.postMessage({ type: "cancel" });
    abW.postMessage({ type: "cancel" });
    S.ab.running = false;
    return;
  }
  const moves = S.moves.join(" ");
  nnW.postMessage({ type: "mcts", id, start: S.start, moves, sims: SIMS[S.size], step: STEP[S.size] });
  if (S.abOn && S.info.stm === 0) {
    S.ab = { id, key: keyOf(), result: null, running: true, depth: S.depth };
    abW.postMessage({ type: "ab", id, start: S.start, moves, depth: S.depth });
  } else if (S.ab.running) {
    abW.postMessage({ type: "cancel" });
    S.ab.running = false;
  }
}

// ---------------------------------------------------------------------------
// game flow
// ---------------------------------------------------------------------------
function refresh() {
  S.info = engineState(S.start, S.moves.join(" "));
  if (!S.info.ok) {  // should not happen: fall back to the start position
    S.moves = [];
    S.info = engineState(S.start, "");
  }
  S.pos = P.parse(S.info.pos);
  S.sel = null;
  writeHash();
  analyze();
  render();
}

// The game is kept in the URL (#p=<start>&m=<moves>) so a position can be shared or reloaded.
function writeHash() {
  const plain = S.start === P.START[S.size] && !S.moves.length;
  const q = new URLSearchParams();
  if (!plain) {
    q.set("p", S.start);
    if (S.moves.length) q.set("m", S.moves.join(" "));
  }
  const h = q.toString();
  if (location.hash.slice(1) !== h) history.replaceState(null, "", h ? "#" + h : location.pathname + location.search);
}

function readHash() {
  const q = new URLSearchParams(location.hash.slice(1));
  const start = q.get("p");
  if (!start) return false;
  const moves = (q.get("m") || "").trim();
  const st = engineState(start, moves);
  if (!st.ok) return false;
  S.size = st.pos.startsWith("4x4") ? "4x4" : "4x3";
  S.start = engineState(start, "").pos;
  S.moves = moves ? moves.split(/\s+/) : [];
  return true;
}

function newGame(start) {
  S.start = start;
  S.moves = [];
  S.notice = "";
  refresh();
}

function playMove(m) {
  S.moves.push(m);
  refresh();
}

function undo() {
  if (S.mode !== "play" || !S.moves.length) return;
  S.moves.pop();
  refresh();
}

function setMode(mode) {
  if (mode === S.mode) return;
  if (mode === "setup") {
    S.setupPos = P.clone(S.pos);
    S.mode = "setup";
    S.sel = null;
    S.palette = null;
    analyze();
    render();
    return;
  }
  const str = P.format(S.setupPos);
  const res = engineState(str, "");
  if (!res.ok) {
    S.notice = t("needLeaders");
    render();
    return;
  }
  S.mode = "play";
  S.palette = null;
  newGame(res.pos);
}

function setSize(size) {
  S.size = size;
  store.set("size", size);
  loadModel();
  if (S.mode === "setup") {
    S.setupPos = P.parse(P.START[size]);
    S.start = P.START[size];
    S.moves = [];
    S.info = engineState(S.start, "");
    S.pos = P.parse(S.info.pos);
    S.sel = null;
    S.notice = "";
    analyze();
    render();
  } else newGame(P.START[size]);
}

function reset() {
  if (S.mode === "setup") {
    S.setupPos = P.parse(P.START[S.size]);
    S.sel = null;
    S.notice = "";
    render();
  } else newGame(P.START[S.size]);
}

// Best line to show: the network's, unless alpha-beta proved a win/loss with another move.
function recommendation() {
  if (S.mode !== "play" || !S.info || S.info.over) return null;
  const key = keyOf();
  const nn = S.nn.key === key && S.nn.result && S.nn.result.moves.length ? S.nn.result : null;
  const ab = S.abOn && S.info.stm === 0 && S.ab.key === key && S.ab.result ? S.ab.result : null;
  const abLine = ab && ab.lines[0];
  const nnPv = nn ? (nn.pv.length ? nn.pv : [nn.moves[0].move]) : null;
  if (abLine && abLine.mate && (!nn || abLine.move.m !== nnPv[0].m))
    return { pv: abLine.pv.length ? abLine.pv : [abLine.move], override: !!nn, nn, abLine };
  return nn ? { pv: nnPv, override: false, nn, abLine } : (abLine && abLine.mate ? { pv: abLine.pv, override: false, nn, abLine } : null);
}

// ---------------------------------------------------------------------------
// rendering
// ---------------------------------------------------------------------------
function iconDiv(type, side) {
  return `<div class="piece-icon s${side}" style="--icon:url(${ICON_URL[type]})"></div>`;
}
const DEL = `<button class="del" type="button" tabindex="-1"><svg viewBox="0 0 10 10"><path d="M2 2l6 6M8 2L2 8"/></svg></button>`;

function ringSvg(type, side) {
  let segs = "";
  for (const [dr0, dc0] of P.DIRS[type]) {
    const dy = side === 0 ? dr0 : -dr0, dx = side === 0 ? dc0 : -dc0;
    let d;
    if (dy === 0) { const x = dx > 0 ? 96.5 : 3.5; d = `M${x} 36V64`; }
    else if (dx === 0) { const y = dy > 0 ? 96.5 : 3.5; d = `M36 ${y}H64`; }
    else {
      const cx = dx > 0 ? 96.5 : 3.5, cy = dy > 0 ? 96.5 : 3.5, sx = dx > 0 ? 1 : -1, sy = dy > 0 ? 1 : -1;
      d = `M${cx} ${cy - sy * 24}V${cy - sy * 13}Q${cx} ${cy} ${cx - sx * 13} ${cy}H${cx - sx * 24}`;
    }
    segs += `<path class="seg" d="${d}"/>`;
  }
  return `<svg class="ring" viewBox="0 0 100 100" preserveAspectRatio="none"><rect class="base" x="3.5" y="3.5" width="93" height="93" rx="12"/>${segs}</svg>`;
}

function render() {
  const setup = S.mode === "setup";
  const root = document.documentElement;
  if (setup && !root.classList.contains("setup-mode")) window.scrollTo(0, 0);
  root.classList.toggle("setup-mode", setup);
  document.title = t("pageTitle");
  $("title").textContent = t("title");

  // top bar
  $("size-btn").textContent = LABEL[S.size];
  $("reset-btn").title = t("reset");
  $("undo-btn").title = t("undo");
  $("gh-link").title = t("github");
  for (const b of $("mode-seg").children) {
    b.textContent = t(b.dataset.mode);
    b.classList.toggle("on", b.dataset.mode === S.mode);
  }
  $("lang-name").textContent = LANGS.find(([k]) => k === getLang())[1];
  $("lang-menu").innerHTML = LANGS.map(([k, n]) => `<li data-lang="${k}" class="${k === getLang() ? "on" : ""}">${n}</li>`).join("");
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  if (!$("notice-modal").hidden) $("notice-text").innerHTML = t("notice");
  $("panel-toggle").title = t("panel");

  const pos = setup ? S.setupPos : S.pos;
  document.documentElement.style.setProperty("--cols", pos.cols);

  // turn indicator
  for (const b of document.querySelectorAll(".chev-btn")) b.classList.toggle("on", +b.dataset.side === pos.stm && !(S.info?.over && !setup));
  const tt = $("turn-text");
  if (!setup && S.info?.over) {
    const r = S.info.result;
    tt.textContent = r === "self" ? t("selfWins") : r === "opp" ? t("oppWins") : t("draw");
    tt.className = "turn-text " + (r === "self" ? "c-self" : r === "opp" ? "c-opp" : "");
  } else { tt.textContent = ""; tt.className = "turn-text"; }
  $("undo-btn").disabled = setup || !S.moves.length;
  $("undo-btn").style.visibility = setup ? "hidden" : "";

  // coordinates
  $("coords-cols").innerHTML = Array.from({ length: pos.cols }, (_, c) => `<span>${c + 1}</span>`).join("");
  $("coords-rows").innerHTML = Array.from({ length: pos.rows }, (_, r) => `<span>${String.fromCharCode(97 + r)}</span>`).join("");

  // board
  const targets = new Set();
  let selSq = -1;
  if (!setup && S.sel && S.info && !S.info.over) {
    for (const m of S.info.legal) if (selMatches(m)) targets.add(m.to);
    if (S.sel.kind === "board") selSq = S.sel.sq;
  }
  if (setup && S.sel) selSq = S.sel.sq;
  const last = new Set();
  if (!setup && S.moves.length) {
    const prev = engineState(S.start, S.moves.slice(0, -1).join(" "));
    const m = prev.legal.find((x) => x.m === S.moves[S.moves.length - 1]);
    if (m) { if (!m.drop) last.add(m.from); last.add(m.to); }
  }
  let html = "";
  pos.board.forEach((pc, sq) => {
    const cls = ["cell"];
    if (pc) cls.push("s" + pc.side);
    if (targets.has(sq)) cls.push("target", "t" + pos.stm);
    if (sq === selSq) cls.push("selected");
    if (last.has(sq)) cls.push("last");
    html += `<div class="${cls.join(" ")}" data-sq="${sq}">${pc ? ringSvg(pc.type, pc.side) + iconDiv(pc.type, pc.side) + DEL : ""}</div>`;
  });
  $("board").innerHTML = html;

  // hands (strongest first; the opponent's hand is laid out from the right)
  for (const side of [0, 1]) {
    let h = "";
    for (const type of P.STRENGTH) {
      if (!P.HAND_TYPES.includes(type)) continue;
      for (let i = 0; i < pos.hand[side][type]; i++) {
        const sel = !setup && S.sel?.kind === "hand" && S.sel.side === side && S.sel.type === type && i === 0;
        h += `<div class="hand-piece${sel ? " selected" : ""}" data-side="${side}" data-type="${type}">${iconDiv(type, side)}${DEL}</div>`;
      }
    }
    const el = $("hand-" + side);
    el.innerHTML = h;
    el.classList.toggle("droppable", setup && !!S.palette);
  }

  // setup palettes
  for (const side of [0, 1]) {
    $("palette-" + side).innerHTML = P.PALETTE.map((type) => {
      const on = S.palette && S.palette.side === side && S.palette.type === type;
      return `<button type="button" class="pal-item${on ? " selected" : ""}" data-side="${side}" data-type="${type}">${iconDiv(type, side)}</button>`;
    }).join("");
  }

  const notice = $("notice");
  notice.hidden = !S.notice;
  notice.textContent = S.notice;

  // panel settings
  $("panel").classList.toggle("collapsed", !S.panelOpen);
  $("ab-check").checked = S.abOn;
  for (const b of $("depth-seg").children) b.classList.toggle("on", +b.dataset.depth === S.depth);
  $("depth-seg").classList.toggle("disabled", !S.abOn);

  renderAnalysis();
}

function fmtValue(v) {
  const a = Math.abs(v).toFixed(2);
  return a === "0.00" ? a : (v > 0 ? "+" : "−") + a;
}
const valueClass = (v) => (Math.abs(v) < 0.005 ? "" : v > 0 ? "c-self" : "c-opp");

function renderAnalysis() {
  const setup = S.mode === "setup";
  const live = !setup && S.info && !S.info.over;
  const rec = live ? recommendation() : null;
  const stm = S.info?.stm ?? 0;
  const key = keyOf();

  // --- main solver ---
  const nn = live && S.nn.key === key ? S.nn.result : null;
  const sec = $("main-sec");
  const prog = $("main-progress");
  prog.classList.toggle("on", live && S.nn.running);
  prog.firstElementChild.style.width = nn ? `${Math.min(100, (nn.visits / SIMS[S.size]) * 100)}%` : "0";
  let msg = "";
  if (live && S.nn.error) msg = t("noModel");
  sec.classList.toggle("empty", !nn || !!msg);
  $("main-msg").textContent = msg;
  if (nn && nn.moves.length) {
    const mv = $("main-move");
    mv.textContent = nn.moves[0].move.m;
    mv.className = "best mono " + (stm === 0 ? "c-self" : "c-opp");
    const vSelf = stm === 0 ? nn.value : -nn.value;
    const val = $("main-value");
    val.textContent = fmtValue(vSelf);
    val.className = "mono " + valueClass(vSelf);
    $("main-plies").textContent = Math.round(nn.ml);
  }
  sec.classList.toggle("masked", !!(rec && rec.override));
  $("confirm-btn").disabled = !nn || !nn.moves.length || !!(rec && rec.override);

  // --- alpha-beta ---
  const abVisible = S.abOn;
  $("ab-sec").hidden = !abVisible;
  $("ab-hr").hidden = !abVisible;
  const abBox = $("ab-result");
  let abShown = null;
  if (live) {
    // our turn: this position; opponent's turn: keep the result of our previous turn
    const parentKey = S.moves.length ? keyOf(S.moves.slice(0, -1)) : null;
    if (S.ab.key === key || (stm === 1 && S.ab.key === parentKey)) abShown = S.ab;
  }
  $("ab-progress").classList.toggle("on", !!(abShown && abShown.running));
  if (abShown && abShown.result && abShown.result.lines.length) {
    const l = abShown.result.lines[0];
    if (l.mate) {
      const win = l.score > 0;
      abBox.innerHTML = `<span class="wl ${win ? "c-self" : "c-opp"}">${win ? "W" : "L"}${l.plies}</span><span class="mv">${l.move.m}</span>`;
    } else abBox.textContent = t("noEnd", { n: abShown.depth });
  } else abBox.textContent = "";

  // --- evaluation bar ---
  const bar = $("evalbar");
  let frac = 0.5, text = "", cls = "";
  if (rec && rec.abLine && rec.abLine.mate && stm === 0) {
    const win = rec.abLine.score > 0;
    frac = win ? 1 : 0;
    text = `${win ? "W" : "L"}${rec.abLine.plies}`;
    cls = win ? "c-self" : "c-opp";
  } else if (nn) {
    const vSelf = stm === 0 ? nn.value : -nn.value;
    frac = (vSelf + 1) / 2;
    text = fmtValue(vSelf);
    cls = valueClass(vSelf);
  } else if (!setup && S.info?.over) {
    frac = S.info.result === "self" ? 1 : S.info.result === "opp" ? 0 : 0.5;
  }
  bar.classList.toggle("idle", !text && !(!setup && S.info?.over));
  $("evalbar-self").style.width = `${(frac * 100).toFixed(1)}%`;
  const sc = $("evalbar-score");
  sc.textContent = text;
  sc.className = "evalbar-score " + cls;

  renderArrows(rec);
}

function centerOf(el, base) {
  const r = el.getBoundingClientRect();
  return [r.left - base.left + r.width / 2, r.top - base.top + r.height / 2];
}

function renderArrows(rec) {
  const svg = $("arrows");
  if (!rec || !rec.pv.length || S.mode !== "play") { svg.innerHTML = ""; return; }
  const base = $("stage-inner").getBoundingClientRect();
  const cells = $("board").children;
  const cell = cells[0].getBoundingClientRect().width;
  const stm = S.info.stm;
  let out = "";
  rec.pv.slice(0, 2).forEach((m, i) => {
    const side = i === 0 ? stm : 1 - stm;
    let from;
    if (m.drop) {
      const hp = document.querySelector(`#hand-${side} .hand-piece[data-type="${m.type}"]`);
      if (!hp) return;
      from = centerOf(hp, base);
    } else from = centerOf(cells[m.from], base);
    const to = centerOf(cells[m.to], base);
    out += arrowPath(from, to, i === 0 ? cell * 0.15 : cell * 0.09, side === 0 ? "var(--self)" : "var(--opp)", i === 0 ? 0.55 : 0.4, cell);
  });
  svg.innerHTML = out;
}

function arrowPath([x1, y1], [x2, y2], w, color, opacity, cell) {
  const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy);
  if (len < 1) return "";
  const ux = dx / len, uy = dy / len, nx = -uy, ny = ux;
  const startOff = cell * 0.18, endOff = cell * 0.12;
  const head = w * 2.4, hw = w * 1.6;
  const sx = x1 + ux * startOff, sy = y1 + uy * startOff;
  const ex = x2 - ux * endOff, ey = y2 - uy * endOff;
  const bx = ex - ux * head, by = ey - uy * head;
  const pts = [
    [sx + nx * w / 2, sy + ny * w / 2], [bx + nx * w / 2, by + ny * w / 2], [bx + nx * hw, by + ny * hw], [ex, ey],
    [bx - nx * hw, by - ny * hw], [bx - nx * w / 2, by - ny * w / 2], [sx - nx * w / 2, sy - ny * w / 2],
  ];
  return `<polygon points="${pts.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ")}" style="fill:${color}" fill-opacity="${opacity}" stroke-linejoin="round"/>`;
}

// ---------------------------------------------------------------------------
// input
// ---------------------------------------------------------------------------
function selMatches(m) {
  if (!S.sel) return false;
  if (S.sel.kind === "board") return !m.drop && m.from === S.sel.sq;
  return m.drop && m.type === S.sel.type;
}

function clickCellPlay(sq) {
  if (!S.info || S.info.over) return;
  if (S.sel) {
    const mv = S.info.legal.find((m) => selMatches(m) && m.to === sq);
    if (mv) return playMove(mv.m);
  }
  const pc = S.pos.board[sq];
  const movable = pc && pc.side === S.info.stm && S.info.legal.some((m) => !m.drop && m.from === sq);
  S.sel = movable && !(S.sel?.kind === "board" && S.sel.sq === sq) ? { kind: "board", sq } : null;
  render();
}

function clickHandPlay(side, type) {
  if (!S.info || S.info.over || side !== S.info.stm) return;
  const same = S.sel?.kind === "hand" && S.sel.type === type;
  S.sel = same ? null : { kind: "hand", side, type };
  render();
}

function clickCellSetup(sq) {
  const p = S.setupPos;
  const pc = p.board[sq];
  S.notice = "";
  if (S.palette) {
    if (pc) return;
    const { side, type } = S.palette;
    if (type === P.LEADER) p.board.forEach((x, i) => { if (x && x.type === P.LEADER && x.side === side) p.board[i] = null; });
    p.board[sq] = { side, type };
  } else if (S.sel) {
    if (S.sel.sq === sq) S.sel = null;
    else if (!pc) { p.board[sq] = p.board[S.sel.sq]; p.board[S.sel.sq] = null; S.sel = null; }
    else S.sel = { kind: "board", sq };
  } else if (pc) S.sel = { kind: "board", sq };
  render();
}

function clearSetup() {
  if (S.mode !== "setup") return;
  S.setupPos.board.fill(null);
  for (const h of S.setupPos.hand) for (const k in h) h[k] = 0;
  S.sel = null;
  S.notice = "";
  render();
}

function addHandSetup() {
  if (!S.palette) return;
  let { side, type } = S.palette;
  if (type === P.GOLDEN) type = P.TURTLE;
  if (!P.HAND_TYPES.includes(type)) return;
  S.setupPos.hand[side][type]++;
  render();
}

function bindEvents() {
  $("size-btn").onclick = () => setSize(S.size === "4x3" ? "4x4" : "4x3");
  $("reset-btn").onclick = reset;
  $("clear-btn").onclick = clearSetup;
  $("tour-btn").onclick = startTour;
  $("tour-next").onclick = () => showTourStep(tour.i + 1);
  $("tour-skip").onclick = endTour;
  $("notice-ok").onclick = () => { $("notice-modal").hidden = true; document.body.classList.remove("notice-open"); };
  $("undo-btn").onclick = undo;
  $("mode-seg").onclick = (e) => { const b = e.target.closest("button"); if (b) setMode(b.dataset.mode); };
  $("lang-btn").onclick = (e) => { e.stopPropagation(); $("lang-menu").hidden = !$("lang-menu").hidden; };
  $("lang-menu").onclick = (e) => {
    const li = e.target.closest("li");
    if (!li) return;
    setLang(li.dataset.lang);
    store.set("lang", li.dataset.lang);
    // move to the language's own address in place (no reload); the hash keeps the game
    const url = new URL(LANG_PATH[li.dataset.lang] + "/", SITE_ROOT);
    history.replaceState(null, "", url.pathname + location.search + location.hash);
    $("lang-menu").hidden = true;
    if (S.notice) S.notice = t("needLeaders");
    render();
    if (tour) showTourStep(tour.i);
  };
  document.addEventListener("click", (e) => { if (!e.target.closest("#lang")) $("lang-menu").hidden = true; });

  $("panel-toggle").onclick = () => {
    S.panelOpen = !S.panelOpen;
    store.set("panel", S.panelOpen);
    render();
    setTimeout(() => renderAnalysis(), 220);
  };
  $("ab-check").onchange = (e) => {
    S.abOn = e.target.checked;
    store.set("ab", S.abOn);
    if (S.abOn) analyzeAbOnly(); else { abW.postMessage({ type: "cancel" }); S.ab = { id: 0, key: "", result: null, running: false, depth: 0 }; }
    render();
  };
  $("depth-seg").onclick = (e) => {
    const b = e.target.closest("button");
    if (!b || +b.dataset.depth === S.depth) return;
    S.depth = +b.dataset.depth;
    store.set("depth", S.depth);
    analyzeAbOnly();
    render();
  };
  $("confirm-btn").onclick = () => {
    const nn = S.nn.key === keyOf() ? S.nn.result : null;
    const rec = recommendation();
    if (nn && nn.moves.length && !(rec && rec.override)) playMove(nn.moves[0].move.m);
  };

  $("stage-inner").addEventListener("click", (e) => {
    const setup = S.mode === "setup";
    const del = e.target.closest(".del");
    if (del && setup) {
      const cell = del.closest(".cell"), hp = del.closest(".hand-piece");
      if (cell) { S.setupPos.board[+cell.dataset.sq] = null; if (S.sel?.sq === +cell.dataset.sq) S.sel = null; }
      if (hp) S.setupPos.hand[+hp.dataset.side][+hp.dataset.type]--;
      return render();
    }
    const pal = e.target.closest(".pal-item");
    if (pal) {
      const side = +pal.dataset.side, type = +pal.dataset.type;
      S.palette = S.palette && S.palette.side === side && S.palette.type === type ? null : { side, type };
      S.sel = null;
      return render();
    }
    const chev = e.target.closest(".chev-btn");
    if (chev && setup) { S.setupPos.stm = +chev.dataset.side; return render(); }
    const cell = e.target.closest(".cell");
    if (cell) return setup ? clickCellSetup(+cell.dataset.sq) : clickCellPlay(+cell.dataset.sq);
    const hp = e.target.closest(".hand-piece");
    if (hp && !setup) return clickHandPlay(+hp.dataset.side, +hp.dataset.type);
    if (e.target.closest(".hand") && setup) return addHandSetup();
    if (S.sel) { S.sel = null; render(); }
  });

  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input, select, textarea")) return;
    if (tour) {
      if (e.key === "Escape") endTour();
      else if (e.key === "ArrowRight") showTourStep(tour.i + 1);
      return;
    }
    if (!$("notice-modal").hidden) return;
    if ((e.key === "ArrowLeft" || e.key === "Backspace" || (e.key === "z" && (e.ctrlKey || e.metaKey))) && S.mode === "play") { e.preventDefault(); undo(); }
    else if (e.key === "Escape") { S.sel = null; S.palette = null; render(); }
  });
  window.addEventListener("resize", () => { renderAnalysis(); if (tour) showTourStep(tour.i); });
}

function analyzeAbOnly() {
  if (S.mode !== "play" || !S.info || S.info.over || S.info.stm !== 0 || !S.abOn) return;
  const id = ++jobId;
  S.ab = { id, key: keyOf(), result: null, running: true, depth: S.depth };
  abW.postMessage({ type: "ab", id, start: S.start, moves: S.moves.join(" "), depth: S.depth });
}

// ---------------------------------------------------------------------------
// tutorial: dims the page, highlights one element at a time with an explanation
// ---------------------------------------------------------------------------
const TOUR = [
  { el: ["size-btn"], text: "tourSize" },
  { el: ["reset-btn"], text: "tourReset" },
  { el: ["mode-seg"], text: "tourMode" },
  { el: ["clear-btn"], text: "tourClear", mode: "setup" },
  { el: ["palette-0", "palette-1"], text: "tourPalette", mode: "setup" },
  { el: ["board"], text: "tourBoard", mode: "play" },
  { el: ["turn"], text: "tourTurn" },
  { el: ["undo-btn"], text: "tourUndo", mode: "play" },
  { el: ["hands", "evalbar"], text: "tourHands" },
  { el: ["solver-settings"], text: "tourSettings" },
  { el: ["main-sec"], text: "tourMain", mode: "play" },
  { el: ["ab-sec"], text: "tourAb", mode: "play" },
];
let tour = null;

function startTour() {
  tour = { i: -1, panelOpen: S.panelOpen, steps: TOUR.filter((st) => !st.mode || st.mode === S.mode) };
  if (!S.panelOpen) { S.panelOpen = true; render(); }
  S.sel = null;
  $("tour").hidden = false;
  setTimeout(() => showTourStep(0), S.panelOpen === tour.panelOpen ? 0 : 230);
}

function endTour() {
  if (!tour) return;
  $("tour").hidden = true;
  if (S.panelOpen !== tour.panelOpen) { S.panelOpen = tour.panelOpen; render(); setTimeout(() => renderAnalysis(), 220); }
  tour = null;
}

function tourRect(ids) {
  let r = null;
  for (const id of ids) {
    const el = $(id);
    if (!el || el.closest("[hidden]")) continue;
    const b = el.getBoundingClientRect();
    if (!b.width || !b.height || getComputedStyle(el).visibility === "hidden") continue;
    r = r ? { left: Math.min(r.left, b.left), top: Math.min(r.top, b.top), right: Math.max(r.right, b.right), bottom: Math.max(r.bottom, b.bottom) }
      : { left: b.left, top: b.top, right: b.right, bottom: b.bottom };
  }
  return r;
}

function showTourStep(i) {
  if (!tour) return;
  let r = null;
  while (i < tour.steps.length && !(r = tourRect(tour.steps[i].el))) i++;
  if (i >= tour.steps.length) return endTour();
  tour.i = i;
  const step = tour.steps[i];
  $(step.el[0]).scrollIntoView({ block: "nearest" });
  r = tourRect(step.el);
  const pad = 6;
  Object.assign($("tour-spot").style, {
    left: `${r.left - pad}px`, top: `${r.top - pad}px`,
    width: `${r.right - r.left + 2 * pad}px`, height: `${r.bottom - r.top + 2 * pad}px`,
  });
  $("tour-text").textContent = t(step.text);
  $("tour-count").textContent = `${i + 1} / ${tour.steps.length}`;
  $("tour-next").textContent = i === tour.steps.length - 1 ? t("done") : t("next");
  $("tour-skip").textContent = t("skip");
  $("tour-skip").hidden = i === tour.steps.length - 1;
  // place the box beside the highlight: right, left, below or above, whichever fits
  const box = $("tour-box"), bw = box.offsetWidth, bh = box.offsetHeight, gap = 14, W = innerWidth, H = innerHeight;
  let x, y;
  if (r.right + gap + bw < W - 8) { x = r.right + gap; y = r.top; }
  else if (r.left - gap - bw > 8) { x = r.left - gap - bw; y = r.top; }
  else if (r.bottom + gap + bh < H - 8) { x = r.left; y = r.bottom + gap; }
  else { x = r.left; y = r.top - gap - bh; }
  box.style.left = `${Math.max(8, Math.min(x, W - bw - 8))}px`;
  box.style.top = `${Math.max(8, Math.min(y, H - bh - 8))}px`;
  $("tour-next").focus();
}

function showNotice() {
  $("notice-text").innerHTML = t("notice");
  $("notice-modal").hidden = false;
  document.body.classList.add("notice-open");
}

// ---------------------------------------------------------------------------
async function main() {
  setLang(PAGE_LANG || store.get("lang", "ja"));
  if (PAGE_LANG) store.set("lang", PAGE_LANG);
  E = await createEngine();
  bindEvents();
  showNotice();
  if (readHash()) {
    loadModel();
    refresh();
  } else {
    loadModel();
    newGame(P.START[S.size]);
  }
}

main();
