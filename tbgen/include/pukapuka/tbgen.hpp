// Generic exact solver ("tablebase generator") for small material sets, e.g. the 4x4
// challenge set-ups with 4 pieces per side.  Shared by the CPU (OpenMP) and the CUDA
// solver: everything here is plain data + inline functions usable on host and device.
//
// Index: only positions with SELF (the side to move) are stored; a position with OPP to
// move is rotated by 180 degrees and the colours are swapped.  With an even number of rows
// the row-mirror symmetry halves the table: the SELF Leader is always in the upper half.
//   index = leaderPair * blockSize + cohortOffset[cohort] + withinCohort
//   leaderPair  = selfLeaderSq * (n - 1) + (oppLeaderSq adjusted)
//   cohort      = how many pieces of each kind each side holds in hand
//   within      = per kind: colex rank of the occupied squares among the still free squares,
//                 then the owner (and promotion) of each of those pieces
// Rules: identical to pk::Position with TryRule::LeaderMove (verified by tests/test_tbgen.cpp).
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define PK_HD __host__ __device__ __forceinline__
#else
#define PK_HD inline
#endif

namespace pk::tbgen {

constexpr int MAXN = 16;     // squares (masks are 16 bit)
constexpr int KINDS = 3;     // 0 Whale, 1 Dolphin, 2 Turtle (incl. Golden)
constexpr int MAX_COHORTS = 1024;
// piece codes as in pk::Piece: (side << 3) | type, type 1 L, 2 W, 3 D, 4 T, 5 G
enum : uint8_t { T_LEADER = 1, T_WHALE = 2, T_DOLPHIN = 3, T_TURTLE = 4, T_GOLDEN = 5 };

struct Tables {
  int cols = 0, rows = 0, n = 0;
  int mirror = 0;                 // 1: SELF Leader restricted to squares < n/2
  int count[KINDS] = {0, 0, 0};   // total pieces of each kind in the material
  int states[KINDS] = {2, 2, 4};  // owner (x promoted for turtles) per on-board piece
  uint16_t all = 0;
  uint16_t att[2][6][MAXN] = {};
  uint16_t zone[2] = {0, 0};
  uint8_t rot[MAXN] = {}, mir[MAXN] = {};
  uint64_t binom[MAXN + 1][MAXN + 1] = {};
  uint8_t pairCode[MAXN + 1][MAXN + 1] = {};  // (inHandSelf, inHandOpp) -> code
  int npairs[KINDS] = {1, 1, 1};
  int cohortMult[KINDS] = {1, 1, 1};
  int ncohorts = 0;
  uint64_t cohortOffset[MAX_COHORTS + 1] = {};
  uint8_t cohortB[MAX_COHORTS][KINDS] = {};
  uint8_t cohortHS[MAX_COHORTS][KINDS] = {};
  uint8_t cohortHO[MAX_COHORTS][KINDS] = {};
  uint64_t blockSize = 0;
  uint64_t selfLeaderSquares = 0;
  uint64_t total = 0;
};

struct State {
  uint8_t sq[MAXN];
  uint8_t hand[2][KINDS];
};

// Builds the tables (host).  Returns false for unsupported boards / materials.
bool buildTables(Tables& T, int cols, int rows, int whales, int dolphins, int turtles, bool mirror = true);

// popcount / count-trailing-zeros of a 32-bit word
PK_HD int popc16(uint32_t x) {
#if defined(__CUDA_ARCH__)
  return __popc(x);
#elif defined(_MSC_VER)
  int c = 0;
  while (x) { x &= x - 1; c++; }
  return c;
#else
  return __builtin_popcount(x);
#endif
}
PK_HD int ctz16(uint32_t x) {
#if defined(__CUDA_ARCH__)
  return __ffs(x) - 1;
#elif defined(_MSC_VER)
  int i = 0;
  while (!(x & 1u)) { x >>= 1; i++; }
  return i;
#else
  return __builtin_ctz(x);
#endif
}
PK_HD int kindOf(int type) { return type == T_WHALE ? 0 : type == T_DOLPHIN ? 1 : 2; }
PK_HD int kindType(int k) { return k == 0 ? T_WHALE : k == 1 ? T_DOLPHIN : T_TURTLE; }

PK_HD int selectBit(uint32_t mask, int k) {
  for (int i = 0; i < k; i++) mask &= mask - 1;
  return ctz16(mask);
}

// ---------------------------------------------------------------------------
// index <-> position
// ---------------------------------------------------------------------------
PK_HD uint64_t rank(const Tables& T, const State& s) {
  int ls = -1, lo = -1;
  uint32_t mask[KINDS] = {0, 0, 0};
  for (int q = 0; q < T.n; q++) {
    int c = s.sq[q];
    if (!c) continue;
    int type = c & 7;
    if (type == T_LEADER) {
      if (c >> 3) lo = q; else ls = q;
    } else {
      mask[kindOf(type)] |= 1u << q;
    }
  }
  const uint64_t leaderIdx = uint64_t(ls) * (T.n - 1) + uint64_t(lo - (lo > ls ? 1 : 0));
  int cohort = 0;
  for (int k = 0; k < KINDS; k++) cohort += T.pairCode[s.hand[0][k]][s.hand[1][k]] * T.cohortMult[k];
  uint32_t freeM = T.all & ~(1u << ls) & ~(1u << lo);
  uint64_t within = 0;
  for (int k = 0; k < KINDS; k++) {
    if (!T.count[k]) continue;
    const uint32_t m = mask[k];
    const int F = popc16(freeM), b = popc16(m);
    uint64_t r = 0, attr = 0, A = 1;
    int i = 0;
    for (uint32_t mm = m; mm; mm &= mm - 1, i++) {
      const int q = ctz16(mm);
      const int p = popc16(freeM & ((1u << q) - 1));
      r += T.binom[p][i + 1];
      const int c = s.sq[q];
      int a = c >> 3;
      if (k == 2) a += ((c & 7) == T_GOLDEN) ? 2 : 0;
      attr = attr * T.states[k] + a;
      A *= T.states[k];
    }
    within = (within * T.binom[F][b] + r) * A + attr;
    freeM &= ~m;
  }
  return leaderIdx * T.blockSize + T.cohortOffset[cohort] + within;
}

PK_HD void unrank(const Tables& T, uint64_t idx, State& s) {
  for (int q = 0; q < MAXN; q++) s.sq[q] = 0;
  const uint64_t leaderIdx = idx / T.blockSize;
  const uint64_t rem = idx - leaderIdx * T.blockSize;
  const int ls = int(leaderIdx / (T.n - 1));
  int lo = int(leaderIdx % (T.n - 1));
  if (lo >= ls) lo++;
  s.sq[ls] = T_LEADER;
  s.sq[lo] = 8 | T_LEADER;
  int lo_c = 0, hi_c = T.ncohorts - 1;  // largest cohort with offset <= rem
  while (lo_c < hi_c) {
    int mid = (lo_c + hi_c + 1) / 2;
    if (T.cohortOffset[mid] <= rem) lo_c = mid; else hi_c = mid - 1;
  }
  const int c = lo_c;
  uint64_t within = rem - T.cohortOffset[c];
  int F[KINDS], B[KINDS];
  uint64_t C[KINDS], A[KINDS], R[KINDS], AT[KINDS];
  int f = T.n - 2;
  for (int k = 0; k < KINDS; k++) {
    s.hand[0][k] = T.cohortHS[c][k];
    s.hand[1][k] = T.cohortHO[c][k];
    B[k] = T.cohortB[c][k];
    F[k] = f;
    C[k] = T.binom[f][B[k]];
    A[k] = 1;
    for (int i = 0; i < B[k]; i++) A[k] *= T.states[k];
    f -= B[k];
  }
  for (int k = KINDS - 1; k >= 0; k--) {
    if (!T.count[k]) { R[k] = AT[k] = 0; continue; }
    AT[k] = within % A[k];
    within /= A[k];
    R[k] = within % C[k];
    within /= C[k];
  }
  uint32_t freeM = T.all & ~(1u << ls) & ~(1u << lo);
  for (int k = 0; k < KINDS; k++) {
    if (!T.count[k] || !B[k]) continue;
    int pos[MAXN];
    uint64_t r = R[k];
    int p = F[k] - 1;
    for (int i = B[k] - 1; i >= 0; i--) {
      while (T.binom[p][i + 1] > r) p--;
      r -= T.binom[p][i + 1];
      pos[i] = p;
      p--;
    }
    uint64_t attr = AT[k];
    uint32_t chosen = 0;
    int sqs[MAXN];
    for (int i = 0; i < B[k]; i++) {
      sqs[i] = selectBit(freeM, pos[i]);
      chosen |= 1u << sqs[i];
    }
    for (int i = B[k] - 1; i >= 0; i--) {
      int a = int(attr % T.states[k]);
      attr /= T.states[k];
      int type = kindType(k);
      if (k == 2 && a >= 2) { type = T_GOLDEN; a -= 2; }
      s.sq[sqs[i]] = uint8_t((a << 3) | type);
    }
    freeM &= ~chosen;
  }
}

// ---------------------------------------------------------------------------
// rules (SELF to move)
// ---------------------------------------------------------------------------
PK_HD uint32_t occupancy(const Tables& T, const State& s, int side) {
  uint32_t m = 0;
  for (int q = 0; q < T.n; q++)
    if (s.sq[q] && (s.sq[q] >> 3) == side) m |= 1u << q;
  return m;
}

// Is square `target` attacked by `side`?  (`ignore` = a square whose piece is removed)
PK_HD bool attacked(const Tables& T, const State& s, int target, int side, int ignore = -1) {
  const int o = side ^ 1;
  for (int q = 0; q < T.n; q++) {
    int c = s.sq[q];
    if (!c || (c >> 3) != side || q == ignore) continue;
    if (T.att[o][c & 7][target] & (1u << q)) return true;  // reverse pattern of the other side
  }
  return false;
}

// SELF to move can win at once (capture the OPP Leader, or a Leader move onto an unattacked
// square of the enemy back rank).
PK_HD bool immediateWin(const Tables& T, const State& s) {
  int ls = -1, lo = -1;
  for (int q = 0; q < T.n; q++) {
    if ((s.sq[q] & 7) == T_LEADER) {
      if (s.sq[q] >> 3) lo = q; else ls = q;
    }
  }
  if (attacked(T, s, lo, 0)) return true;
  const uint32_t own = occupancy(T, s, 0);
  uint32_t tg = T.att[0][T_LEADER][ls] & ~own & T.zone[0];
  for (; tg; tg &= tg - 1) {
    const int t = ctz16(tg);
    // after Leader ls -> t (capturing whatever stands on t): is t attacked by OPP?
    // The Leader's old square is empty afterwards; pieces have no range, so only the
    // captured piece (on t) must be ignored.
    if (!attacked(T, s, t, 1, t)) return true;
  }
  return false;
}

// Canonical form of the position after SELF moved: rotate (OPP becomes SELF), then mirror
// if needed.  `in` is the position after the move, still from the old SELF's view.
PK_HD void canonicalAfterMove(const Tables& T, const State& in, State& out) {
  for (int q = 0; q < MAXN; q++) out.sq[q] = 0;
  int ls = 0;
  for (int q = 0; q < T.n; q++) {
    int c = in.sq[q];
    if (!c) continue;
    int nc = c ^ 8;  // swap colours
    out.sq[T.rot[q]] = uint8_t(nc);
    if ((nc & 7) == T_LEADER && !(nc >> 3)) ls = T.rot[q];
  }
  for (int k = 0; k < KINDS; k++) {
    out.hand[0][k] = in.hand[1][k];
    out.hand[1][k] = in.hand[0][k];
  }
  if (T.mirror && ls >= T.n / 2) {
    uint8_t tmp[MAXN];
    for (int q = 0; q < T.n; q++) tmp[q] = out.sq[q];
    for (int q = 0; q < T.n; q++) out.sq[T.mir[q]] = tmp[q];
  }
}

// Calls f(childIndex) for every move of SELF (children are canonical indices, OPP to move
// in the original orientation).  Moves that win at once are NOT reported: callers check
// immediateWin() first.  f returns true to stop early.  Returns the number of moves visited.
template <class F>
PK_HD int forEachChild(const Tables& T, const State& s, F&& f) {
  const uint32_t own = occupancy(T, s, 0);
  const uint32_t opp = occupancy(T, s, 1);
  int count = 0;
  State tmp, child;
  for (uint32_t pm = own; pm; pm &= pm - 1) {
    const int from = ctz16(pm);
    const int c = s.sq[from];
    const int type = c & 7;
    for (uint32_t tg = T.att[0][type][from] & ~own; tg; tg &= tg - 1) {
      const int to = ctz16(tg);
      tmp = s;
      const int cap = s.sq[to];
      if (cap) {
        if ((cap & 7) == T_LEADER) continue;  // immediate win, handled by the caller
        tmp.hand[0][kindOf(cap & 7)]++;
      }
      int nt = type;
      if (type == T_TURTLE && (T.zone[0] & (1u << to))) nt = T_GOLDEN;
      tmp.sq[from] = 0;
      tmp.sq[to] = uint8_t(nt);
      if (type == T_LEADER && (T.zone[0] & (1u << to)) && !attacked(T, tmp, to, 1)) continue;  // try = immediate win
      canonicalAfterMove(T, tmp, child);
      count++;
      if (f(rank(T, child))) return count;
    }
  }
  const uint32_t empty = T.all & ~own & ~opp;
  for (int k = 0; k < KINDS; k++) {
    if (!s.hand[0][k]) continue;
    for (uint32_t e = empty; e; e &= e - 1) {
      const int to = ctz16(e);
      tmp = s;
      tmp.hand[0][k]--;
      tmp.sq[to] = uint8_t(kindType(k));
      canonicalAfterMove(T, tmp, child);
      count++;
      if (f(rank(T, child))) return count;
    }
  }
  (void)opp;
  return count;
}

// ---------------------------------------------------------------------------
// solver step shared by CPU and GPU
// ---------------------------------------------------------------------------
// status: 0 unknown, 1 win (side to move), 2 loss
enum : int { ST_UNKNOWN = 0, ST_WIN = 1, ST_LOSS = 2 };

// Phase "win" of round r: an unknown position becomes a win in 2r-1 plies if (r == 1) it
// has an immediate win, or (r > 1) some move leads to a position lost for the opponent.
// Phase "loss" of round r: it becomes a loss in 2r plies if every move leads to a position
// won by the opponent (no moves at all also counts as lost).
template <class StatusFn>
PK_HD bool decide(const Tables& T, uint64_t idx, bool winPhase, int round, StatusFn&& status) {
  State s;
  unrank(T, idx, s);
  if (winPhase) {
    if (round == 1) return immediateWin(T, s);
    bool found = false;
    forEachChild(T, s, [&](uint64_t ci) {
      if (status(ci) == ST_LOSS) { found = true; return true; }
      return false;
    });
    return found;
  }
  bool allWin = true;
  forEachChild(T, s, [&](uint64_t ci) {
    if (status(ci) != ST_WIN) { allWin = false; return true; }
    return false;
  });
  return allWin;
}

}  // namespace pk::tbgen
