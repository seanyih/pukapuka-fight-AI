#include "pukapuka/tablebase.hpp"

#include <algorithm>
#include <cstring>

#include "pukapuka/dobutsu_shim.h"

namespace pk {

std::string TbValue::str() const {
  if (wdl == 0) return "D";
  return std::string(wdl > 0 ? "W" : "L") + std::to_string(plies);
}

static inline int csSquare(const Geometry& g, int sq) {
  // our square r*4+c  ->  clausecker rank*3+file with rank = c, file = r
  return g.colOf(sq) * 3 + g.rowOf(sq);
}

bool Tablebase3x4::compatible(const Position& p) {
  if (p.g->cols != 4 || p.g->rows != 3) return false;
  if (p.leaderSq[SELF] < 0 || p.leaderSq[OPP] < 0) return false;
  int whale = 0, dolphin = 0, turtle = 0;
  for (int s = 0; s < 2; s++) {
    if (popcount(p.typeBB[s][LEADER]) != 1) return false;
    whale += popcount(p.typeBB[s][WHALE]) + p.hand[s][handIndex(WHALE)];
    dolphin += popcount(p.typeBB[s][DOLPHIN]) + p.hand[s][handIndex(DOLPHIN)];
    turtle += popcount(p.typeBB[s][TURTLE]) + popcount(p.typeBB[s][GOLDEN]) + p.hand[s][handIndex(TURTLE)];
  }
  return whale == 2 && dolphin == 2 && turtle == 2;
}

bool toClausecker(const Position& p, cs_pos* out) {
  if (!Tablebase3x4::compatible(p)) return false;
  const Geometry& g = *p.g;
  int next[3] = {0, 2, 4};  // next free slot for chick, giraffe, elephant
  std::memset(out, 0, sizeof *out);
  auto kind = [](PieceType t) { return t == TURTLE || t == GOLDEN ? 0 : t == DOLPHIN ? 1 : 2; };
  for (int sq = 0; sq < g.n; sq++) {
    Piece pc = p.board[sq];
    if (!pc) continue;
    Side s = pieceSide(pc);
    PieceType t = pieceType(pc);
    unsigned char code = (unsigned char)(csSquare(g, sq) | (s == OPP ? CS_GOTE : 0));
    if (t == LEADER) {
      out->pieces[s == SELF ? 6 : 7] = code;
      continue;
    }
    int slot = next[kind(t)]++;
    out->pieces[slot] = code;
    if (t == GOLDEN) out->status |= 1u << slot;
  }
  for (int s = 0; s < 2; s++)
    for (int i = 0; i < NUM_HAND_TYPES; i++)
      for (int k = 0; k < p.hand[s][i]; k++) {
        int slot = next[kind(handType(i))]++;
        out->pieces[slot] = (unsigned char)(CS_HAND | (s == OPP ? CS_GOTE : 0));
      }
  if (p.stm == OPP) out->status |= CS_GOTE_MOVES;
  return true;
}

Position fromClausecker(const cs_pos& c, TryRule tr) {
  const Geometry& g = Geometry::get(4, 3, tr);
  Position p(g);
  static const PieceType kinds[8] = {TURTLE, TURTLE, DOLPHIN, DOLPHIN, WHALE, WHALE, LEADER, LEADER};
  int hand[2][NUM_HAND_TYPES] = {};
  for (int i = 0; i < 8; i++) {
    int code = c.pieces[i];
    Side s = (code & CS_GOTE) ? OPP : SELF;
    int sq = code & ~CS_GOTE;
    if (sq == CS_HAND) {
      hand[s][handIndex(kinds[i])]++;
      continue;
    }
    PieceType t = kinds[i];
    if (t == TURTLE && (c.status >> i & 1)) t = GOLDEN;
    int rank = sq / 3, file = sq % 3;
    p.put(g.sq(file, rank), makePiece(s, t));
  }
  for (int s = 0; s < 2; s++)
    for (int i = 0; i < NUM_HAND_TYPES; i++) p.setHand(Side(s), handType(i), hand[s][i]);
  p.setSideToMove((c.status & CS_GOTE_MOVES) ? OPP : SELF);
  return p;
}

Tablebase3x4::~Tablebase3x4() { cs_tb_free(tb_); }

long long Tablebase3x4::expectedFileSize() { return cs_tb_expected_size(); }

bool Tablebase3x4::generate(const std::string& path, int threads) { return cs_tb_generate(path.c_str(), threads) == 0; }

bool Tablebase3x4::load(const std::string& path, std::string* error) {
  char err[512] = {0};
  cs_tb* t = cs_tb_load(path.c_str(), err, sizeof err);
  if (!t) {
    if (error) *error = err;
    return false;
  }
  cs_tb_free(tb_);
  tb_ = t;
  return true;
}

int Tablebase3x4::rawEntry(const Position& p) const {
  cs_pos c;
  if (!tb_ || !toClausecker(p, &c)) return 0;
  return cs_tb_lookup(tb_, &c);
}

std::optional<TbValue> Tablebase3x4::probeRec(const Position& p, int depth) const {
  if (p.hasImmediateWin()) return TbValue{1, 1};
  auto onBackRank = [&](Side s) { return p.leaderSq[s] >= 0 && (p.g->zone[s] & bit(p.leaderSq[s])); };
  if (onBackRank(SELF) || onBackRank(OPP)) {
    // A Leader already stands on the enemy back rank.  Such positions only arise after a
    // blunder and are outside clausecker's tablebase domain (and the try rules differ
    // there), so resolve them by searching with our own rules.
    if (depth >= 8) return std::nullopt;
    Move buf[MAX_MOVES];
    int n = p.generate(buf);
    // no legal move: lost; counted as "loss in 2 plies" like clausecker's table and pk-tbgen
    TbValue best{-1, 2};
    for (int i = 0; i < n; i++) {
      Position c = p;
      Outcome o = c.play(buf[i]);
      TbValue v{1, 1};
      if (o == Outcome::None) {
        auto cv = probeRec(c, depth + 1);
        if (!cv) return std::nullopt;
        v = cv->parent();
      }
      if (i == 0 || v.betterThan(best)) best = v;
    }
    return best;
  }
  cs_pos c;
  toClausecker(p, &c);
  int e = cs_tb_lookup(tb_, &c);
  if (e > 0) return TbValue{1, 2 * e - 1};
  if (e < 0) return TbValue{-1, -2 * e};
  return TbValue{0, 0};
}

std::optional<TbValue> Tablebase3x4::probe(const Position& p) const {
  if (!tb_ || !compatible(p)) return std::nullopt;
  return probeRec(p, 0);
}

std::vector<TbMoveInfo> Tablebase3x4::analyze(const Position& p, bool replyStats) const {
  if (!covers(p)) return {};
  return analyzeByProbe(*this, p, replyStats);
}

std::vector<TbMoveInfo> analyzeByProbe(const ExactOracle& o, const Position& p, bool replyStats) {
  std::vector<TbMoveInfo> out;
  Move buf[MAX_MOVES];
  int n = p.generate(buf);
  for (int i = 0; i < n; i++) {
    TbMoveInfo info;
    info.move = buf[i];
    Position c = p;
    Outcome o1 = c.play(buf[i]);
    if (o1 != Outcome::None) {
      info.value = {1, 1};
    } else {
      auto cvo = o.probe(c);
      if (!cvo) return {};
      TbValue cv = *cvo;
      info.value = cv.parent();
      if (replyStats) {
        Move rb[MAX_MOVES];
        int rn = c.generate(rb);
        info.oppReplies = rn;
        for (int j = 0; j < rn; j++) {
          Position d = c;
          Outcome o2 = d.play(rb[j]);
          if (o2 != Outcome::None) { if (cv.wdl == 1) info.oppGoodReplies++; continue; }
          auto rv = o.probe(d);
          if (rv && rv->parent().wdl == cv.wdl) info.oppGoodReplies++;
        }
      }
    }
    out.push_back(info);
  }
  std::stable_sort(out.begin(), out.end(), [](const TbMoveInfo& a, const TbMoveInfo& b) {
    if (a.value.rank() != b.value.rank()) return a.value.rank() > b.value.rank();
    double fa = a.oppReplies ? double(a.oppGoodReplies) / a.oppReplies : 1.0;
    double fb = b.oppReplies ? double(b.oppGoodReplies) / b.oppReplies : 1.0;
    return fa < fb;
  });
  return out;
}

}  // namespace pk
