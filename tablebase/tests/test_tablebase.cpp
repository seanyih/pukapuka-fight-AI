// Validation of the 3x4 tablebase wrapper.
//   test_tablebase <dobutsu.tb> [positions]           -> self-consistency checks
//   test_tablebase <dobutsu.tb> --dump N              -> "<clausecker setup>\t<our value>" lines
//                                                        (compare with crossval/compare_dobutsu_cli.py)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "pukapuka/tablebase.hpp"
using namespace pk;

static std::mt19937_64 rng(99);

static Position randomSetup() {
  const Geometry& g = Geometry::get(4, 3);
  for (;;) {
    Position p(g);
    auto empty = [&]() { for (;;) { int s = int(rng() % 12); if (!p.board[s]) return s; } };
    p.put(empty(), makePiece(SELF, LEADER));
    p.put(empty(), makePiece(OPP, LEADER));
    int hand[2][3] = {};
    for (PieceType t : {WHALE, WHALE, DOLPHIN, DOLPHIN, TURTLE, TURTLE}) {
      Side s = (rng() & 1) ? SELF : OPP;
      if (rng() % 3 == 0) { hand[s][handIndex(t)]++; continue; }
      p.put(empty(), makePiece(s, (t == TURTLE && rng() % 3 == 0) ? GOLDEN : t));
    }
    for (int s = 0; s < 2; s++) for (int i = 0; i < 3; i++) p.setHand(Side(s), handType(i), hand[s][i]);
    p.setSideToMove((rng() & 1) ? SELF : OPP);
    return p;
  }
}

// clausecker position string, e.g. "S/gle/-c-/-C-/ELG/-"
static std::string clauseckerString(const Position& p) {
  std::string s = std::string(1, p.stm == SELF ? 'S' : 'G') + "/---/---/---/---/";
  auto letter = [](Piece pc) {
    char c = "?LEGCR"[0];
    switch (pieceType(pc)) {
      case LEADER: c = 'L'; break; case WHALE: c = 'E'; break; case DOLPHIN: c = 'G'; break;
      case TURTLE: c = 'C'; break; case GOLDEN: c = 'R'; break; default: break;
    }
    return pieceSide(pc) == SELF ? c : char(c - 'A' + 'a');
  };
  for (int k = 0; k < 4; k++)
    for (int j = 0; j < 3; j++) {
      Piece pc = p.board[p.g->sq(2 - j, 3 - k)];
      if (pc) s[2 + k * 4 + j] = letter(pc);
    }
  std::string h;
  for (int side = 0; side < 2; side++)
    for (int i = 0; i < NUM_HAND_TYPES; i++)
      for (int n = 0; n < p.hand[side][i]; n++) h += letter(makePiece(Side(side), handType(i)));
  return s + (h.empty() ? "-" : h);
}

static Position samplePosition(int i) {
  // half: positions from random games started at the initial position; half: random setups
  Position p = (i % 2) ? randomSetup() : Position::initial(Geometry::get(4, 3));
  int plies = int(rng() % 60);
  const bool careful = (i % 3) == 2;  // avoid moves that allow an immediate win -> longer, sharper games
  if (careful) plies = int(rng() % 120);
  for (int k = 0; k < plies; k++) {
    auto mv = p.legalMoves();
    if (careful) {
      std::vector<Move> safe;
      for (auto& m : mv) { Position c = p; if (c.play(m) == Outcome::None && !c.hasImmediateWin()) safe.push_back(m); }
      if (!safe.empty()) mv = safe;
    }
    if (mv.empty()) break;
    Position c = p;
    if (c.play(mv[rng() % mv.size()]) != Outcome::None) break;
    p = c;
  }
  return p;
}

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s dobutsu.tb [N | --dump N]\n", argv[0]); return 2; }
  Tablebase3x4 tb;
  std::string err;
  if (!tb.load(argv[1], &err)) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 2; }
  if (argc > 3 && !std::strcmp(argv[2], "--dump")) {
    long n = std::atol(argv[3]);
    for (long i = 0; i < n;) {
      Position p = samplePosition(int(i));
      bool back = (p.g->zone[SELF] & bit(p.leaderSq[SELF])) || (p.g->zone[OPP] & bit(p.leaderSq[OPP]));
      if (back) continue;  // outside clausecker's domain
      auto v = tb.probe(p);
      if (!v) continue;
      std::printf("%s\t%s\t%s\n", clauseckerString(p).c_str(), v->str().c_str(), p.toString().c_str());
      i++;
    }
    return 0;
  }
  long n = argc > 2 ? std::atol(argv[2]) : 200000;
  int fails = 0;
  // 1. known value of the start position: Gote wins, Sente loses in 78 plies.
  Position start = Position::initial(Geometry::get(4, 3));
  auto v0 = tb.probe(start);
  std::printf("start position: %s (expected L78)\n", v0 ? v0->str().c_str() : "n/a");
  if (!v0 || !(*v0 == TbValue{-1, 78})) fails++;
  // 2. Bellman consistency: value(p) == best over moves of value(child).parent()
  long nontrivial = 0, checked = 0, uncovered = 0, w = 0, d = 0, l = 0;
  for (long i = 0; i < n; i++) {
    Position p = samplePosition(int(i));
    auto v = tb.probe(p);
    if (!v) { uncovered++; continue; }
    Move buf[MAX_MOVES];
    int m = p.generate(buf);
    TbValue best{-1, 2};  // no legal move: loss in 2 plies (clausecker convention)
    bool ok = true;
    for (int k = 0; k < m; k++) {
      Position c = p;
      TbValue cv{1, 1};
      if (c.play(buf[k]) == Outcome::None) {
        auto x = tb.probe(c);
        if (!x) { ok = false; break; }
        cv = x->parent();
      }
      if (k == 0 || cv.betterThan(best)) best = cv;
    }
    if (!ok) { uncovered++; continue; }
    checked++;
    if (!p.hasImmediateWin()) nontrivial++;
    (v->wdl > 0 ? w : v->wdl < 0 ? l : d)++;
    if (!(best == *v)) {
      if (++fails < 10) std::printf("Bellman mismatch: %s value %s best-child %s\n", p.toString().c_str(), v->str().c_str(), best.str().c_str());
    }
    // 3. symmetry: mirrored position has the same value
    auto vm = tb.probe(p.mirrored());
    if (!vm || !(*vm == *v)) { if (++fails < 10) std::printf("mirror mismatch: %s\n", p.toString().c_str()); }
    // 4. rotated (colour-swapped) position has the same value
    auto vr = tb.probe(p.rotated());
    if (!vr || !(*vr == *v)) { if (++fails < 10) std::printf("rotation mismatch: %s\n", p.toString().c_str()); }
  }
  std::printf("checked=%ld (W=%ld D=%ld L=%ld; without an immediate win: %ld) uncovered=%ld failures=%d\n", checked, w, d, l, nontrivial, uncovered, fails);
  return fails ? 1 : 0;
}
