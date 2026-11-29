#include "pukapuka/nn.hpp"

#include <cstring>

namespace pk::nn {

namespace {
int dirIndex(int dr, int dc) {
  for (int d = 0; d < NUM_DIRS; d++)
    if (DIR_DR[d] == dr && DIR_DC[d] == dc) return d;
  return -1;
}
}  // namespace

int canonicalSquare(const Position& p, int sq) { return p.stm == SELF ? sq : p.g->rotate[sq]; }

void encode(const Position& p, int prev, float* out) {
  const Geometry& g = *p.g;
  const int n = g.n;
  std::memset(out, 0, sizeof(float) * NUM_PLANES * n);
  const Side us = p.stm;
  for (int s = 0; s < n; s++) {
    Piece pc = p.board[s];
    if (!pc) continue;
    int plane = (pieceSide(pc) == us ? 0 : 5) + int(pieceType(pc)) - 1;
    out[plane * n + canonicalSquare(p, s)] = 1.0f;
  }
  for (int side = 0; side < 2; side++)
    for (int i = 0; i < NUM_HAND_TYPES; i++) {
      float v = p.hand[side][i] * 0.5f;
      if (v == 0) continue;
      int plane = (Side(side) == us ? 10 : 13) + i;
      for (int s = 0; s < n; s++) out[plane * n + s] = v;
    }
  for (int s = 0; s < n; s++) {
    if (prev >= 1) out[16 * n + s] = 1.0f;
    if (prev >= 2) out[17 * n + s] = 1.0f;
    out[18 * n + s] = 1.0f;
  }
}

int actionIndex(const Position& p, const Move& m) {
  const Geometry& g = *p.g;
  if (m.isDrop()) return 8 * g.n + handIndex(m.pieceType()) * g.n + canonicalSquare(p, m.to);
  int cf = canonicalSquare(p, m.from), ct = canonicalSquare(p, m.to);
  int d = dirIndex(g.rowOf(ct) - g.rowOf(cf), g.colOf(ct) - g.colOf(cf));
  return d < 0 ? -1 : cf * 8 + d;
}

Move actionToMove(const Position& p, int a) {
  const Geometry& g = *p.g;
  if (a < 0 || a >= numActions(g)) return Move();
  auto real = [&](int csq) { return p.stm == SELF ? csq : int(g.rotate[csq]); };
  Move m;
  if (a < 8 * g.n) {
    int cf = a / 8, d = a % 8;
    int ct = g.step[SELF][d][cf];
    if (ct < 0) return Move();
    m.from = uint8_t(real(cf));
    m.to = uint8_t(real(ct));
  } else {
    int h = (a - 8 * g.n) / g.n, ct = (a - 8 * g.n) % g.n;
    m = Move::drop(real(ct), handType(h));
  }
  if (!p.complete(m)) return Move();
  return m;
}

int legalMask(const Position& p, float* mask) {
  std::memset(mask, 0, sizeof(float) * numActions(*p.g));
  Move buf[MAX_MOVES];
  int n = p.generate(buf);
  for (int i = 0; i < n; i++) mask[actionIndex(p, buf[i])] = 1.0f;
  return n;
}

std::vector<int> mirrorPermutation(const Geometry& g) {
  std::vector<int> perm(numActions(g));
  for (int s = 0; s < g.n; s++) {
    int ms = g.mirror[s];
    for (int d = 0; d < NUM_DIRS; d++) perm[s * 8 + d] = ms * 8 + dirIndex(-DIR_DR[d], DIR_DC[d]);
    for (int h = 0; h < NUM_HAND_TYPES; h++) perm[8 * g.n + h * g.n + s] = 8 * g.n + h * g.n + ms;
  }
  return perm;
}

}  // namespace pk::nn
