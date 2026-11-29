// Cross-validation of our rules engine against clausecker/dobutsu's (vendored) engine on
// the 4x3 board.  Random positions (random games from the start position and random
// setups with the full piece set) are compared for:
//   * the set of legal moves,
//   * "side to move can win at once" (lion capture / ascension),
//   * whether each move ends the game, and the successor position.
// Our engine runs with TryRule::LeaderMove (= clausecker's rule).  With the default
// TryRule::AnyMove (the reference tool's rule) the only allowed differences are in
// positions where the side to move's Leader already stands on the enemy back rank.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>

#include "pukapuka/core.hpp"
#include "pukapuka/dobutsu_shim.h"
#include "pukapuka/tablebase.hpp"
using namespace pk;

static std::mt19937_64 rng(2024);

static Position randomSetup(TryRule tr) {
  const Geometry& g = Geometry::get(4, 3, tr);
  Position p(g);
  auto empty = [&]() { for (;;) { int s = int(rng() % 12); if (!p.board[s]) return s; } };
  p.put(empty(), makePiece(SELF, LEADER));
  p.put(empty(), makePiece(OPP, LEADER));
  int hand[2][3] = {};
  for (PieceType t : {WHALE, WHALE, DOLPHIN, DOLPHIN, TURTLE, TURTLE}) {
    Side s = (rng() & 1) ? SELF : OPP;
    if (rng() % 3 == 0) { hand[s][handIndex(t)]++; continue; }
    PieceType tt = (t == TURTLE && rng() % 3 == 0) ? GOLDEN : t;
    p.put(empty(), makePiece(s, tt));
  }
  for (int s = 0; s < 2; s++) for (int i = 0; i < 3; i++) p.setHand(Side(s), handType(i), hand[s][i]);
  p.setSideToMove((rng() & 1) ? SELF : OPP);
  return p;
}

static std::string key(const Move& m) {
  return m.isDrop() ? "d" + std::to_string(m.type) + "@" + std::to_string(m.to)
                    : std::to_string(m.from) + "-" + std::to_string(m.to);
}

static long skipped = 0, checked = 0, bad = 0, anyMoveDiff = 0, anyMoveDiffNonSpecial = 0;

static void compare(const Position& p) {
  cs_pos c;
  if (!toClausecker(p, &c)) { std::printf("conversion failed\n"); std::exit(2); }
  if (!(fromClausecker(c, TryRule::LeaderMove) == p)) { bad++; std::printf("roundtrip mismatch %s\n", p.toString().c_str()); }
  // AnyMove variant: count discrepancies
  Position pa = Position::fromString(p.toString(), TryRule::AnyMove);
  if (pa.hasImmediateWin() != p.hasImmediateWin()) {
    anyMoveDiff++;
    int ls = p.leaderSq[p.stm];
    if (!(p.g->zone[p.stm] & bit(ls))) anyMoveDiffNonSpecial++;
  }
  if (!cs_valid(&c)) {
    // clausecker's domain excludes positions with a Lion standing on the enemy back rank
    // (reachable only after a blunder).  Anything else would be a bug in our mapping.
    bool leaderOnBackRank = (p.g->zone[SELF] & bit(p.leaderSq[SELF])) || (p.g->zone[OPP] & bit(p.leaderSq[OPP]));
    if (leaderOnBackRank) { skipped++; return; }
    bad++; std::printf("clausecker says invalid: %s\n", p.toString().c_str()); return;
  }
  checked++;
  // legal moves
  int piece[CS_MAX_MOVES], to[CS_MAX_MOVES];
  int n = cs_generate(&c, piece, to);
  std::set<std::string> theirs, ours;
  std::vector<std::pair<int, int>> cmoves;
  static const PieceType kinds[8] = {TURTLE, TURTLE, DOLPHIN, DOLPHIN, WHALE, WHALE, LEADER, LEADER};
  for (int i = 0; i < n; i++) {
    int from = c.pieces[piece[i]] & ~CS_GOTE;
    int t = to[i] & ~CS_GOTE;
    int ourTo = (t % 3) * 4 + t / 3;
    std::string k = from == CS_HAND ? "d" + std::to_string(kinds[piece[i]]) + "@" + std::to_string(ourTo)
                                    : std::to_string((from % 3) * 4 + from / 3) + "-" + std::to_string(ourTo);
    theirs.insert(k);
    cmoves.push_back({piece[i], to[i]});
  }
  auto mv = p.legalMoves();
  for (auto& m : mv) ours.insert(key(m));
  if (theirs != ours || int(mv.size()) != n) { bad++; std::printf("move set mismatch %s\n", p.toString().c_str()); return; }
  // immediate win
  if (cs_stm_can_win_now(&c) != (p.hasImmediateWin() ? 1 : 0)) { bad++; std::printf("immediate-win mismatch %s\n", p.toString().c_str()); }
  // play every move
  for (int i = 0; i < n; i++) {
    cs_pos cc = c;
    int ends = cs_play(&cc, cmoves[i].first, cmoves[i].second);
    int from = c.pieces[cmoves[i].first] & ~CS_GOTE;
    int t = cmoves[i].second & ~CS_GOTE;
    int ourTo = (t % 3) * 4 + t / 3;
    Move m;
    for (auto& x : mv)
      if ((from == CS_HAND && x.isDrop() && x.type == kinds[cmoves[i].first] && x.to == ourTo) ||
          (from != CS_HAND && !x.isDrop() && x.from == (from % 3) * 4 + from / 3 && x.to == ourTo))
        m = x;
    Position q = p;
    Outcome o = q.play(m);
    if ((o != Outcome::None) != (ends != 0)) { bad++; std::printf("game-end mismatch %s move %s\n", p.toString().c_str(), p.moveToString(m).c_str()); continue; }
    if (!ends && !(fromClausecker(cc, TryRule::LeaderMove) == q)) { bad++; std::printf("successor mismatch %s move %s\n", p.toString().c_str(), p.moveToString(m).c_str()); }
  }
}

int main(int argc, char** argv) {
  long games = argc > 1 ? std::atol(argv[1]) : 20000;
  const Geometry& g = Geometry::get(4, 3, TryRule::LeaderMove);
  for (long gi = 0; gi < games; gi++) {
    Position p = (gi % 2 == 0) ? Position::initial(g) : randomSetup(TryRule::LeaderMove);
    for (int ply = 0; ply < 200; ply++) {
      compare(p);
      auto mv = p.legalMoves();
      if (mv.empty()) break;
      Move m = mv[rng() % mv.size()];
      if (p.play(m) != Outcome::None) break;
    }
  }
  std::printf("skipped(leader on back rank)=%ld ", skipped);
  std::printf("positions=%ld mismatches=%ld  (AnyMove-vs-LeaderMove immediate-win differences: %ld, of which outside 'leader already on back rank': %ld)\n",
              checked, bad, anyMoveDiff, anyMoveDiffNonSpecial);
  return bad ? 1 : 0;
}
