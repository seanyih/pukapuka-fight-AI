#include "pukapuka/eval.hpp"

namespace pk {

EvalWeights referenceWeights() {
  EvalWeights w;
  w.leaderEscapes = 0;
  w.attackedLeaderZone = 0;
  return w;
}

int evaluate(const Position& p, const EvalWeights& w) {
  const Geometry& g = *p.g;
  int score[2] = {0, 0};
  for (int s = 0; s < 2; s++) {
    Bitboard b = p.occ[s];
    while (b) {
      int sq = popLsb(b);
      PieceType t = pieceType(p.board[sq]);
      int r = g.rowOf(sq), c = g.colOf(sq);
      int adv = s == SELF ? c : g.cols - 1 - c;
      int v = w.board[t];
      if (t == LEADER) {
        v += adv * w.leaderAdvance;
        if (r > 0 && r < g.rows - 1) v += w.leaderInner;
      } else if (t == TURTLE) {
        v += adv * w.turtleAdvance;
      } else if (r > 0 && r < g.rows - 1 && c > 0 && c < g.cols - 1) {
        v += w.centre;
      }
      score[s] += v;
    }
    for (int i = 0; i < NUM_HAND_TYPES; i++) score[s] += p.hand[s][i] * w.hand[handType(i)];
  }
  if (w.leaderEscapes || w.attackedLeaderZone) {
    for (int s = 0; s < 2; s++) {
      if (p.leaderSq[s] < 0) continue;
      Bitboard around = g.attacks[s][LEADER][p.leaderSq[s]];
      Bitboard enemy = p.attackMap(other(Side(s)));
      score[s] += w.leaderEscapes * popcount(around & ~enemy & ~p.occ[s]);
      score[s] -= w.attackedLeaderZone * popcount(around & enemy);
    }
  }
  int v = score[SELF] - score[OPP];
  return p.stm == SELF ? v : -v;
}

int evaluate(const Position& p) {
  static const EvalWeights w;
  return evaluate(p, w);
}

}  // namespace pk
