// Measure move quality on 4x3 against the exact tablebase.
//
//   bench_search <dobutsu.tb> [--n 400] [--time 200] [--nodes 0] [--seed 1]
//                [--dump positions.txt]      write the sample in the reference-JS format
//                [--refmoves moves.txt]      score moves chosen by another engine (one per line)
//                [--weights reference]       use the reference tool's evaluation weights
//                [--nolmr]
//
// Metrics (only "decision" positions: the side to move has no immediate win and not all
// moves have the same win/draw/loss class):
//   wdl_ok  = chosen move keeps the best game-theoretic result (W/D/L) of the position
//   dtm_opt = chosen move is DTM-optimal (fastest win / slowest loss)
//   resistance (lost positions) = DTM of the chosen move / DTM of the longest-resisting move
//   val_ok  = sign of the engine's score agrees with the tablebase result
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "pukapuka/search.hpp"
#include "pukapuka/tablebase.hpp"
using namespace pk;

static std::string refFormat(const Position& p) {
  std::ostringstream o;
  o << p.g->cols << ' ' << p.g->rows << ' ' << (p.stm == SELF ? 1 : -1) << ' ';
  for (int i = 0; i < p.g->n; i++) {
    Piece pc = p.board[i];
    int v = pc ? (pieceSide(pc) == SELF ? 1 : -1) * int(pieceType(pc)) : 0;
    o << (i ? "," : "") << v;
  }
  o << ' ' << int(p.hand[SELF][0]) << ',' << int(p.hand[SELF][1]) << ',' << int(p.hand[SELF][2]);
  o << ' ' << int(p.hand[OPP][0]) << ',' << int(p.hand[OPP][1]) << ',' << int(p.hand[OPP][2]);
  return o.str();
}
static std::string refMove(const Move& m) {
  if (m.isDrop()) return "d" + std::to_string(m.type) + "@" + std::to_string(m.to);
  return std::to_string(m.from) + "-" + std::to_string(m.to) + (m.promotes() ? "+" : "");
}

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s dobutsu.tb [options]\n", argv[0]); return 2; }
  std::map<std::string, std::string> a;
  for (int i = 2; i < argc; i++) {
    std::string k = argv[i];
    if (k.rfind("--", 0) == 0) a[k.substr(2)] = (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) ? argv[++i] : "1";
  }
  Tablebase3x4 tb;
  std::string err;
  if (!tb.load(argv[1], &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
  const int N = a.count("n") ? std::atoi(a["n"].c_str()) : 400;
  std::mt19937_64 rng(a.count("seed") ? std::atoll(a["seed"].c_str()) : 1);

  // --- sample decision positions from noisy near-optimal games -------------------------
  struct Sample { Position p; std::vector<uint64_t> hist; std::vector<TbMoveInfo> an; TbValue v; };
  std::vector<Sample> samples;
  const Geometry& g = Geometry::get(4, 3);
  while (int(samples.size()) < N) {
    Game game(Position::initial(g));
    for (int ply = 0; ply < 120 && !game.over(); ply++) {
      const Position& p = game.position();
      auto an = tb.analyze(p, false);
      if (an.empty()) break;
      // decision positions: the choice matters for the result class, or (in a lost
      // position) for how long the resistance lasts
      bool decision = !p.hasImmediateWin() &&
                      (an.front().value.wdl != an.back().value.wdl ||
                       (an.front().value.wdl < 0 && an.front().value.plies != an.back().value.plies));
      if (decision && rng() % 4 == 0 && int(samples.size()) < N) samples.push_back({p, game.keys(), an, *tb.probe(p)});
      std::vector<Move> pool;
      if (rng() % 10 < 7) {
        for (auto& x : an) if (x.value.wdl == an.front().value.wdl) pool.push_back(x.move);
      } else {
        for (auto& x : an) { Position c = p; if (c.play(x.move) == Outcome::None && !c.hasImmediateWin()) pool.push_back(x.move); }
      }
      if (pool.empty()) pool.push_back(an.front().move);
      game.play(pool[rng() % pool.size()]);
    }
  }
  if (a.count("dump")) {
    std::ofstream f(a["dump"]);
    for (auto& s : samples) f << refFormat(s.p) << "\n";
    std::printf("wrote %zu positions to %s\n", samples.size(), a["dump"].c_str());
    return 0;
  }

  std::vector<std::string> ext;
  if (a.count("refmoves")) {
    std::ifstream f(a["refmoves"]);
    std::string line;
    while (std::getline(f, line)) ext.push_back(line);
    if (ext.size() < samples.size()) { std::fprintf(stderr, "refmoves has %zu lines, need %zu\n", ext.size(), samples.size()); return 2; }
  }

  SearchLimits lim;
  lim.timeMs = a.count("time") ? std::atoll(a["time"].c_str()) : 200;
  lim.maxNodes = a.count("nodes") ? std::stoull(a["nodes"]) : 0;
  if (lim.maxNodes) lim.timeMs = 0;
  lim.useLMR = !a.count("nolmr");
  Searcher searcher(64);
  if (a.count("weights") && a["weights"] == "reference") searcher.setWeights(referenceWeights());

  int wdlOk = 0, dtmOpt = 0, valOk = 0, valN = 0;
  long long nodes = 0, ms = 0, depthSum = 0;
  int byClass[3][2] = {};
  int lossN = 0;
  double resist = 0;  // [L,D,W][total, ok]
  for (size_t i = 0; i < samples.size(); i++) {
    auto& s = samples[i];
    Move chosen;
    if (!ext.empty()) {
      for (auto& x : s.an) if (refMove(x.move) == ext[i]) chosen = x.move;
    } else {
      searcher.clearTT();
      SearchInfo info = searcher.search(s.p, s.hist, lim);
      chosen = info.best();
      nodes += info.nodes; ms += info.timeMs; depthSum += info.depth;
      int sc = info.score();
      int engineWdl = sc > 150 ? 1 : sc < -150 ? -1 : 0;
      if (isMateScore(sc)) engineWdl = sc > 0 ? 1 : -1;
      valN++;
      if (engineWdl == s.v.wdl) valOk++;
    }
    TbValue cv{-2, 0};
    for (auto& x : s.an) if (x.move == chosen) cv = x.value;
    bool ok = cv.wdl == s.an.front().value.wdl;
    wdlOk += ok;
    dtmOpt += cv == s.an.front().value;
    if (s.v.wdl < 0) { lossN++; resist += double(cv.plies) / s.an.front().value.plies; }
    byClass[s.v.wdl + 1][0]++;
    byClass[s.v.wdl + 1][1] += ok;
  }
  const double n = double(samples.size());
  std::printf("positions=%zu  wdl_ok=%.1f%%  dtm_opt=%.1f%%", samples.size(), 100 * wdlOk / n, 100 * dtmOpt / n);
  if (valN) std::printf("  val_ok=%.1f%%  avg_depth=%.1f  avg_nodes=%lld  avg_ms=%lld", 100.0 * valOk / valN, double(depthSum) / valN,
                        nodes / valN, ms / valN);
  std::printf("\n  by position class: win %d/%d  draw %d/%d  loss %d/%d (wdl_ok/total)\n", byClass[2][1], byClass[2][0], byClass[1][1],
              byClass[1][0], byClass[0][1], byClass[0][0]);
  if (lossN) std::printf("  lost positions: chosen-move resistance = %.1f%% of the longest possible (avg)\n", 100 * resist / lossN);
  return 0;
}
