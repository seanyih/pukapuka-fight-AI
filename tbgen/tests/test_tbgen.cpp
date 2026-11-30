// Validation of the generic solver (tbgen) against the main rules engine (pk::Position).
//   test_tbgen            index bijection, rules/children agreement on sets A and B,
//                         full solves of small materials vs an independent explicit solver
#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "pukapuka/tbgen_io.hpp"
using namespace pk;
using namespace pk::tbgen;

static Position toPosition(const Tables& T, const State& s) {
  Position p(Geometry::get(T.cols, T.rows, TryRule::LeaderMove));
  for (int q = 0; q < T.n; q++)
    if (s.sq[q]) p.put(q, s.sq[q]);
  for (int side = 0; side < 2; side++)
    for (int k = 0; k < KINDS; k++) p.setHand(Side(side), handType(k), s.hand[side][k]);
  return p;
}

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { if (++fails <= 20) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// 1 + 2: bijection and rules agreement on random indices
static void randomChecks(const Tables& T, int samples, uint64_t seed) {
  std::mt19937_64 rng(seed);
  for (int i = 0; i < samples; i++) {
    uint64_t idx = rng() % T.total;
    State s;
    unrank(T, idx, s);
    uint64_t back = rank(T, s);
    CHECK(back == idx, "rank(unrank(%llu)) = %llu", (unsigned long long)idx, (unsigned long long)back);
    Position p = toPosition(T, s);
    CHECK(covers(T, p), "position does not match material: %s", p.toString().c_str());
    CHECK(indexOf(T, p) == idx, "indexOf mismatch for %s", p.toString().c_str());
    if (T.mirror) CHECK(indexOf(T, p.mirrored()) == idx, "mirror symmetry index mismatch for %s", p.toString().c_str());
    CHECK(immediateWin(T, s) == p.hasImmediateWin(), "immediate win mismatch for %s", p.toString().c_str());
    std::vector<uint64_t> a, b;
    forEachChild(T, s, [&](uint64_t ci) { a.push_back(ci); return false; });
    for (const Move& m : p.legalMoves()) {
      Position c = p;
      if (c.play(m) != Outcome::None) continue;  // winning moves are not reported
      b.push_back(indexOf(T, c));
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    CHECK(a == b, "children mismatch for %s (%zu vs %zu)", p.toString().c_str(), a.size(), b.size());
  }
}

// 3: independent explicit solver (engine move generation + plain value iteration)
static std::vector<int8_t> explicitSolve(const Tables& T) {
  const uint64_t N = T.total;
  std::vector<std::vector<uint64_t>> children(N);
  std::vector<char> immediate(N, 0);
  for (uint64_t i = 0; i < N; i++) {
    State s;
    unrank(T, i, s);
    Position p = toPosition(T, s);
    for (const Move& m : p.legalMoves()) {
      Position c = p;
      if (c.play(m) != Outcome::None) immediate[i] = 1;
      else children[i].push_back(indexOf(T, c));
    }
  }
  std::vector<int8_t> v(N, 0);
  for (int round = 1;; round++) {
    bool any = false;
    std::vector<uint64_t> nw;
    for (uint64_t i = 0; i < N; i++) {
      if (v[i]) continue;
      bool win = round == 1 ? immediate[i] != 0 : false;
      if (round > 1)
        for (uint64_t c : children[i]) win = win || v[c] < 0;
      if (win) nw.push_back(i);
    }
    for (uint64_t i : nw) v[i] = int8_t(round);
    any = any || !nw.empty();
    nw.clear();
    for (uint64_t i = 0; i < N; i++) {
      if (v[i] || immediate[i]) continue;
      bool all = true;
      for (uint64_t c : children[i]) all = all && v[c] > 0;
      if (all) nw.push_back(i);
    }
    for (uint64_t i : nw) v[i] = int8_t(-round);
    any = any || !nw.empty();
    if (!any) break;
  }
  return v;
}

int main() {
  struct Case { int cols, rows; const char* mat; bool full; };
  const Case cases[] = {
      {4, 4, "W2D2T2", false}, {4, 4, "W2D4", false}, {4, 3, "W2D2T2", false},
      {4, 4, "T1", true},  {4, 4, "W2", true},   {4, 4, "W1D1", true}, {4, 3, "W1T1", true},
      {3, 3, "D1T2", true}, {4, 3, "T2", true},  {3, 4, "W1T1", true},
  };
  for (const Case& c : cases) {
    int w, d, t;
    parseMaterial(c.mat, w, d, t);
    Tables T;
    bool ok = buildTables(T, c.cols, c.rows, w, d, t, true);
    CHECK(ok, "buildTables %s", c.mat);
    std::printf("%dx%d %-7s mirror=%d positions=%llu cohorts=%d\n", c.cols, c.rows, c.mat, T.mirror,
                (unsigned long long)T.total, T.ncohorts);
    randomChecks(T, c.full ? 3000 : 20000, 7);
    if (c.full) {
      std::vector<int8_t> v;
      int rounds = solveCpu(T, v, 0, nullptr);
      std::vector<int8_t> ref = explicitSolve(T);
      uint64_t diff = 0, w1 = 0, l1 = 0, dr = 0;
      for (uint64_t i = 0; i < T.total; i++) {
        diff += v[i] != ref[i];
        (v[i] > 0 ? w1 : v[i] < 0 ? l1 : dr)++;
      }
      CHECK(diff == 0, "%s: %llu values differ from the explicit solver", c.mat, (unsigned long long)diff);
      std::printf("   solved: %d rounds, win %llu / draw %llu / loss %llu, differences vs explicit solver: %llu\n", rounds,
                  (unsigned long long)w1, (unsigned long long)dr, (unsigned long long)l1, (unsigned long long)diff);
    }
  }
  std::printf(fails ? "tbgen tests FAILED (%d)\n" : "tbgen tests OK\n", fails);
  return fails ? 1 : 0;
}
