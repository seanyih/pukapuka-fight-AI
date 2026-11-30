// C API of the web engine (compiled to WebAssembly by web/wasm/build.sh).
//
// Every call is stateless with respect to the game: the caller passes the start position
// string and the moves played since (space separated, e.g. "1a2a 4c3c"), so repetition
// is always judged on the real game history.  Results are JSON strings that stay valid
// until the next call.
//
//   pk_state(pos, moves)              -> rules: current position, legal moves, game result
//   pk_net_load(ptr, len)             -> 0 on success (see pk_net_info for errors)
//   pk_mcts_begin(pos, moves)         -> starts an AlphaZero analysis ("" or an error JSON)
//   pk_mcts_step(sims)                -> runs `sims` more simulations, returns root stats
//   pk_ab(pos, moves, depth, timeMs)  -> alpha-beta search to `depth` plies
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "net.hpp"
#include "pukapuka/core.hpp"
#include "pukapuka/mcts.hpp"
#include "pukapuka/nn.hpp"
#include "pukapuka/search.hpp"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define PK_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define PK_EXPORT extern "C"
#endif

namespace {

std::string g_out;
pkw::Net g_net;
std::string g_netError = "no model loaded";
std::unique_ptr<pk::BatchMcts> g_mcts;
pk::Position g_mctsRoot;
std::unique_ptr<pk::Searcher> g_ab;
std::vector<float> g_feat, g_logits;

const char* ret(std::string s) {
  g_out = std::move(s);
  return g_out.c_str();
}

std::string esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o;
}

std::string err(const std::string& why) { return "{\"ok\":false,\"error\":\"" + esc(why) + "\"}"; }

std::string num(double v) {
  if (!std::isfinite(v)) v = 0;
  char b[32];
  std::snprintf(b, sizeof b, "%.4f", v);
  return b;
}

std::string moveJson(const pk::Position& p, const pk::Move& m) {
  std::ostringstream o;
  o << "{\"m\":\"" << p.moveToString(m) << "\",\"from\":" << (m.isDrop() ? -1 : int(m.from)) << ",\"to\":" << int(m.to)
    << ",\"type\":" << int(m.type) << ",\"drop\":" << (m.isDrop() ? "true" : "false")
    << ",\"promo\":" << (m.promotes() ? "true" : "false") << ",\"cap\":" << int(m.captured()) << "}";
  return o.str();
}

std::string pvJson(pk::Position p, const std::vector<pk::Move>& pv) {
  std::string o = "[";
  for (size_t i = 0; i < pv.size(); i++) {
    if (!p.isLegal(pv[i])) break;
    if (i) o += ',';
    o += moveJson(p, pv[i]);
    if (p.play(pv[i]) != pk::Outcome::None) break;
  }
  return o + "]";
}

// Replays `moves` from `pos`.  Returns false with an error message on bad input.
bool replay(const char* pos, const char* moves, std::unique_ptr<pk::Game>& game, std::string& error) {
  try {
    pk::Position p = pk::Position::fromString(pos ? pos : "");
    std::string why;
    if (!p.valid(&why)) {
      error = why.empty() ? "invalid position" : why;
      return false;
    }
    game = std::make_unique<pk::Game>(p);
    std::istringstream in(moves ? moves : "");
    std::string tok;
    while (in >> tok) {
      pk::Move m = game->position().parseMove(tok);
      if (m.isNull() || !game->play(m)) {
        error = "illegal move " + tok;
        return false;
      }
    }
    return true;
  } catch (const std::exception& e) {
    error = e.what();
    return false;
  }
}

const char* resultName(pk::GameResult r) {
  switch (r) {
    case pk::GameResult::SelfWins: return "self";
    case pk::GameResult::OppWins: return "opp";
    case pk::GameResult::Draw: return "draw";
    default: return "";
  }
}

const char* reasonName(pk::EndReason r) {
  switch (r) {
    case pk::EndReason::LeaderCaptured: return "capture";
    case pk::EndReason::Try: return "try";
    case pk::EndReason::NoMoves: return "nomoves";
    case pk::EndReason::Repetition: return "repetition";
    case pk::EndReason::MaxPlies: return "maxplies";
    default: return "";
  }
}

}  // namespace

PK_EXPORT const char* pk_state(const char* pos, const char* moves) {
  std::unique_ptr<pk::Game> game;
  std::string e;
  if (!replay(pos, moves, game, e)) return ret(err(e));
  const pk::Position& p = game->position();
  std::ostringstream o;
  o << "{\"ok\":true,\"pos\":\"" << p.toString() << "\",\"stm\":" << int(p.stm) << ",\"ply\":" << game->ply()
    << ",\"over\":" << (game->over() ? "true" : "false") << ",\"result\":\"" << resultName(game->result())
    << "\",\"reason\":\"" << reasonName(game->reason()) << "\",\"rep\":" << game->repetitionCount() << ",\"legal\":[";
  if (!game->over()) {
    auto ms = p.legalMoves();
    for (size_t i = 0; i < ms.size(); i++) o << (i ? "," : "") << moveJson(p, ms[i]);
  }
  o << "]}";
  return ret(o.str());
}

PK_EXPORT int pk_net_load(const uint8_t* data, int len) {
  std::string e;
  if (!g_net.load(data, size_t(len), &e)) {
    g_netError = e;
    return 1;
  }
  g_netError.clear();
  g_mcts.reset();
  return 0;
}

PK_EXPORT const char* pk_net_info() {
  if (!g_net.loaded()) return ret(err(g_netError));
  std::ostringstream o;
  o << "{\"ok\":true,\"cols\":" << g_net.cols() << ",\"rows\":" << g_net.rows() << ",\"planes\":" << g_net.planes()
    << ",\"actions\":" << g_net.actions() << "}";
  return ret(o.str());
}

// Raw network output for a position (tests and debugging).
PK_EXPORT const char* pk_net_eval(const char* pos) {
  if (!g_net.loaded()) return ret(err(g_netError));
  std::unique_ptr<pk::Game> game;
  std::string e;
  if (!replay(pos, "", game, e)) return ret(err(e));
  const pk::Position& p = game->position();
  if (p.g->cols != g_net.cols() || p.g->rows != g_net.rows()) return ret(err("model is for another board size"));
  std::vector<float> x(pk::nn::numInputs(*p.g)), logits(g_net.actions());
  float wdl[3], ml;
  pk::nn::encode(p, 0, x.data());
  g_net.forward(x.data(), logits.data(), wdl, &ml);
  std::ostringstream o;
  o << "{\"ok\":true,\"wdl\":[" << num(wdl[0]) << "," << num(wdl[1]) << "," << num(wdl[2]) << "],\"ml\":" << num(ml)
    << ",\"policy\":[";
  for (size_t i = 0; i < logits.size(); i++) o << (i ? "," : "") << num(logits[i]);
  o << "]}";
  return ret(o.str());
}

// Runs the network on `count` raw input tensors (float32 [count, planes, rows, cols]) and
// writes [actions + 4] floats per input to `out`: policy logits, wdl logits, moves left.
PK_EXPORT int pk_net_raw(const float* in, int count, float* out) {
  if (!g_net.loaded()) return 1;
  const int ni = g_net.planes() * g_net.cols() * g_net.rows(), na = g_net.actions();
  for (int i = 0; i < count; i++) {
    float* o = out + size_t(i) * (na + 4);
    g_net.forward(in + size_t(i) * ni, o, o + na, o + na + 3);
  }
  return 0;
}

PK_EXPORT const char* pk_mcts_begin(const char* pos, const char* moves) {
  if (!g_net.loaded()) return ret(err(g_netError));
  std::unique_ptr<pk::Game> game;
  std::string e;
  if (!replay(pos, moves, game, e)) return ret(err(e));
  const pk::Position& p = game->position();
  if (p.g->cols != g_net.cols() || p.g->rows != g_net.rows()) return ret(err("model is for another board size"));
  if (game->over()) return ret(err("game over"));
  if (!g_mcts || g_mcts->geometry().cols != p.g->cols || g_mcts->geometry().rows != p.g->rows) {
    pk::MctsConfig cfg;
    cfg.simulations = 1 << 30;  // stepped by pk_mcts_step
    cfg.addNoise = false;
    cfg.temperaturePlies = 0;
    cfg.threads = 1;
    cfg.maxPlies = 0;
    cfg.reuseTree = false;
    g_mcts = std::make_unique<pk::BatchMcts>(p.g->cols, p.g->rows, 1, cfg, 1);
    g_feat.assign(size_t(g_mcts->numInputs()), 0.0f);
    g_logits.assign(size_t(g_mcts->numActions()), 0.0f);
  }
  g_mcts->setRoot(0, p, game->keys());
  g_mctsRoot = p;
  return ret("{\"ok\":true}");
}

PK_EXPORT const char* pk_mcts_step(int sims) {
  if (!g_mcts || !g_net.loaded()) return ret(err("no analysis"));
  int target = g_mcts->rootStats(0).totalVisits + std::max(1, sims);
  int slot, side;
  float wdl[3], ml, value;
  for (int guard = 0; guard < 4 * sims + 64 && !g_mcts->analysisDone(); guard++) {
    if (g_mcts->rootStats(0).totalVisits >= target) break;
    int n = g_mcts->gather(g_feat.data(), &slot, &side, 1);
    if (n == 0) continue;  // the selection ended in terminal nodes only
    g_net.forward(g_feat.data(), g_logits.data(), wdl, &ml);
    const float mx = std::max(wdl[0], std::max(wdl[1], wdl[2]));
    const float e0 = std::exp(wdl[0] - mx), e1 = std::exp(wdl[1] - mx), e2 = std::exp(wdl[2] - mx);
    value = (e0 - e2) / (e0 + e1 + e2);
    g_mcts->scatter(g_logits.data(), &value, 1, &ml);
  }
  pk::RootStats st = g_mcts->rootStats(0);
  std::vector<int> order(st.moves.size());
  for (size_t i = 0; i < order.size(); i++) order[i] = int(i);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return st.visits[a] != st.visits[b] ? st.visits[a] > st.visits[b] : st.prior[a] > st.prior[b];
  });
  std::ostringstream o;
  o << "{\"ok\":true,\"visits\":" << st.totalVisits << ",\"value\":" << num(st.rootValue)
    << ",\"ml\":" << num(st.rootMovesLeft) << ",\"moves\":[";
  for (size_t k = 0; k < order.size() && k < 8; k++) {
    int i = order[k];
    o << (k ? "," : "") << "{\"move\":" << moveJson(g_mctsRoot, st.moves[i]) << ",\"n\":" << st.visits[i] << ",\"q\":" << num(st.q[i])
      << ",\"p\":" << num(st.prior[i]) << ",\"ml\":" << num(st.movesLeft[i]) << "}";
  }
  o << "],\"pv\":" << pvJson(g_mctsRoot, g_mcts->principalVariation(0, 12)) << "}";
  return ret(o.str());
}

PK_EXPORT const char* pk_ab(const char* pos, const char* moves, int depth, int timeMs) {
  std::unique_ptr<pk::Game> game;
  std::string e;
  if (!replay(pos, moves, game, e)) return ret(err(e));
  if (game->over()) return ret(err("game over"));
  if (!g_ab) g_ab = std::make_unique<pk::Searcher>(32);
  pk::SearchLimits lim;
  lim.maxDepth = std::max(1, std::min(64, depth));
  lim.timeMs = timeMs;
  lim.multiPV = 1;
  const pk::Position& p = game->position();
  pk::SearchInfo info = g_ab->search(p, game->keys(), lim);
  std::ostringstream o;
  o << "{\"ok\":true,\"depth\":" << info.depth << ",\"nodes\":" << info.nodes << ",\"ms\":" << info.timeMs
    << ",\"lines\":[";
  for (size_t i = 0; i < info.lines.size() && i < 3; i++) {
    const pk::SearchLine& l = info.lines[i];
    const bool mate = pk::isMateScore(l.score);
    o << (i ? "," : "") << "{\"move\":" << moveJson(p, l.move) << ",\"score\":" << l.score
      << ",\"exact\":" << (l.bound == pk::Bound::Exact ? "true" : "false") << ",\"mate\":" << (mate ? "true" : "false")
      << ",\"plies\":" << (mate ? pk::matePlies(l.score) : 0) << ",\"pv\":" << pvJson(p, l.pv) << "}";
  }
  o << "]}";
  return ret(o.str());
}

PK_EXPORT void pk_ab_clear() {
  if (g_ab) g_ab->clearTT();
}
