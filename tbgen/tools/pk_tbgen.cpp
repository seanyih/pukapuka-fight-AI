// pk-tbgen — exact solver for small material sets (e.g. the 4x4 challenges with 4 pieces per side).
//
//   pk-tbgen --board 4x4 --material W2D2T2 --estimate
//   pk-tbgen --board 4x4 --material W2D2T2 --out 4x4_W2D2T2.pktb [--gpu [--device 0] | --threads 16]
//            [--verify 1000000]
//   pk-tbgen --board 4x3 --material W2D2T2 --out check.pktb --compare-dobutsu dobutsu.tb   (validation)
//   pk-tbgen --board 4x4 --material W2D2T2 --load 4x4_W2D2T2.pktb --verify 1000000        (check a table)
//
// Material: W = Whale (クジラ), D = Dolphin (イルカ), T = Turtle (カメ, golden included), totals for
// both sides together; the two Leaders are always present.  Rules: TryRule::LeaderMove.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>

#include "pukapuka/tbgen_io.hpp"

using namespace pk;
using namespace pk::tbgen;

static void logLine(const std::string& s) {
  std::printf("%s\n", s.c_str());
  std::fflush(stdout);
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) continue;
    a[k.substr(2)] = (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) ? argv[++i] : "1";
  }
  if (!a.count("material")) {
    std::fprintf(stderr,
                 "usage: %s --board 4x4 --material W2D2T2 (--estimate | --out FILE.pktb) [--gpu [--device N]] "
                 "[--threads N] [--verify N] [--compare-dobutsu dobutsu.tb]\n",
                 argv[0]);
    return 2;
  }
  std::string board = a.count("board") ? a["board"] : "4x4";
  int cols = std::atoi(board.c_str()), rows = std::atoi(board.substr(board.find('x') + 1).c_str());
  int w, d, t;
  if (!parseMaterial(a["material"], w, d, t)) {
    std::fprintf(stderr, "bad material %s\n", a["material"].c_str());
    return 2;
  }
  Tables T;
  if (!buildTables(T, cols, rows, w, d, t, !a.count("no-mirror"))) {
    std::fprintf(stderr, "unsupported board/material (at most 16 squares)\n");
    return 2;
  }
  const double gib = double(1ull << 30);
  std::printf("board %dx%d, material %s (+ 2 Leaders), mirror symmetry %s\n", cols, rows, materialName(T).c_str(),
              T.mirror ? "on" : "off");
  std::printf("positions: %llu\n", (unsigned long long)T.total);
  std::printf("memory: CPU solver %.2f GiB RAM; GPU solver %.2f GiB VRAM + %.2f GiB RAM; table file %.2f GiB\n",
              (T.total + T.total / 8) / gib, (T.total / 4 + T.total / 8) / gib, T.total / gib, T.total / gib);
  if (a.count("estimate")) return 0;
  if (!a.count("out") && !a.count("load")) {
    std::fprintf(stderr, "--out FILE.pktb is required\n");
    return 2;
  }

  std::vector<int8_t> values;
  std::string err;
  GenericTablebase tb;
  if (a.count("load")) {  // check an existing table instead of solving
    if (!tb.load(a["load"], &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
    a["out"] = a["load"];
  }
  auto t0 = std::chrono::steady_clock::now();
  int rounds = 0;
  if (a.count("load")) {
  } else if (a.count("gpu")) {
    if (!cudaAvailable()) {
      std::fprintf(stderr, "this build has no CUDA support (rebuild with the CUDA toolkit installed), or no GPU found\n");
      return 1;
    }
    rounds = solveCuda(T, values, a.count("device") ? std::atoi(a["device"].c_str()) : 0, logLine);
  } else {
    rounds = solveCpu(T, values, a.count("threads") ? std::atoi(a["threads"].c_str()) : 0, logLine);
  }
  if (a.count("load")) goto checks;
  {
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  uint64_t wins = 0, losses = 0, draws = 0;
  int longest = 0;
  for (int8_t v : values) {
    (v > 0 ? wins : v < 0 ? losses : draws)++;
    longest = std::max(longest, v > 0 ? 2 * v - 1 : v < 0 ? -2 * v : 0);
  }
  std::printf("solved in %.0f s, %d rounds: win %llu, draw %llu, loss %llu (side to move); longest result: %d plies\n", secs,
              rounds, (unsigned long long)wins, (unsigned long long)draws, (unsigned long long)losses, longest);
  if (rounds > 127)
    std::printf("note: more than 127 rounds; distances beyond 253 plies are stored as 253 (results stay exact)\n");
  if (!writeTable(a["out"], T, values, rounds, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  std::printf("wrote %s\n", a["out"].c_str());
  }

  // Optional checks on the result -------------------------------------------------------
checks:
  if (!a.count("load") && (a.count("verify") || a.count("compare-dobutsu"))) {
    if (!tb.load(a["out"], &err)) {
      std::fprintf(stderr, "reload failed: %s\n", err.c_str());
      return 1;
    }
  }
  int bad = 0;
  if (a.count("verify")) {
    // Bellman consistency with the main rules engine on random positions
    long n = std::atol(a["verify"].c_str());
    std::mt19937_64 rng(5);
    for (long i = 0; i < n; i++) {
      State s;
      unrank(T, rng() % T.total, s);
      Position p(Geometry::get(cols, rows, TryRule::LeaderMove));
      for (int q = 0; q < T.n; q++)
        if (s.sq[q]) p.put(q, s.sq[q]);
      for (int side = 0; side < 2; side++)
        for (int k = 0; k < KINDS; k++) p.setHand(Side(side), handType(k), s.hand[side][k]);
      TbValue v = *tb.probe(p), best{-1, 0};
      bool first = true;
      for (const Move& m : p.legalMoves()) {
        Position c = p;
        TbValue cv = c.play(m) != Outcome::None ? TbValue{1, 1} : tb.probe(c)->parent();
        if (first || cv.betterThan(best)) best = cv;
        first = false;
      }
      if (first) best = TbValue{-1, 2};  // no legal move: stored as a loss in 2 plies
      if (!(best == v) && ++bad <= 10) std::printf("verify mismatch: %s stored %s, best move gives %s\n", p.toString().c_str(), v.str().c_str(), best.str().c_str());
    }
    std::printf("verify: %ld random positions, %d inconsistent\n", n, bad);
  }
  if (a.count("compare-dobutsu")) {
    Tablebase3x4 ref;
    if (!ref.load(a["compare-dobutsu"], &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
    uint64_t compared = 0, diff = 0, skipped = 0;
    for (uint64_t i = 0; i < T.total; i++) {
      State s;
      unrank(T, i, s);
      Position p(Geometry::get(cols, rows, TryRule::LeaderMove));
      for (int q = 0; q < T.n; q++)
        if (s.sq[q]) p.put(q, s.sq[q]);
      for (int side = 0; side < 2; side++)
        for (int k = 0; k < KINDS; k++) p.setHand(Side(side), handType(k), s.hand[side][k]);
      auto rv = ref.probe(p);
      if (!rv) { skipped++; continue; }
      compared++;
      TbValue v = *tb.probe(p);
      if (!(v == *rv) && ++diff <= 10) std::printf("dobutsu mismatch: %s ours %s clausecker %s\n", p.toString().c_str(), v.str().c_str(), rv->str().c_str());
    }
    std::printf("compare with clausecker: %llu positions compared, %llu differ, %llu not covered by the 3x4 tablebase\n",
                (unsigned long long)compared, (unsigned long long)diff, (unsigned long long)skipped);
    bad += int(std::min<uint64_t>(diff, 1u << 30));
  }
  return bad ? 1 : 0;
}
