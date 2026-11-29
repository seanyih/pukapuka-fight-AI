#undef NDEBUG  // keep assert() active in Release builds
#include "pukapuka/core.hpp"
#include <cassert>
#include <cstdio>
#include <random>
using namespace pk;
static uint64_t perft(Position& p, int d) {
  if (d == 0) return 1;
  Move buf[MAX_MOVES]; int n = p.generate(buf); uint64_t t = 0;
  for (int i = 0; i < n; i++) { Position c = p; if (c.play(buf[i]) != Outcome::None) { t += (d == 1); continue; } t += perft(c, d - 1); }
  return t;
}
int main() {
  for (auto [c, r] : {std::pair{4, 3}, std::pair{4, 4}}) {
    const Geometry& g = Geometry::get(c, r);
    Position p = Position::initial(g);
    std::printf("%s\n%s", p.toString().c_str(), p.pretty().c_str());
    Position q = Position::fromString(p.toString());
    assert(q == p && q.key == p.key);
    assert(p.rotated().rotated() == p);
    for (int d = 1; d <= 5; d++) std::printf("perft(%d) = %llu\n", d, (unsigned long long)perft(p, d));
    std::mt19937_64 rng(1);
    for (int gi = 0; gi < 2000; gi++) {
      Position x = p;
      for (int ply = 0; ply < 200; ply++) {
        auto mv = x.legalMoves(); if (mv.empty()) break;
        Move m = mv[rng() % mv.size()];
        assert(x.isLegal(m));
        assert(x.parseMove(x.moveToString(m)) == m);
        Outcome o = x.play(m);
        assert(x.key == x.computeKey());
        assert(Position::fromString(x.toString()) == x);
        if (o != Outcome::None) break;
      }
    }
  }
  std::printf("core tests OK\n");
}
