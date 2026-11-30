// Exact 3x4 (4 columns x 3 rows) tablebase probing, backed by the clausecker/dobutsu
// tablebase (dobutsu.tb, 167,527,962 bytes).  See tablebase/README.md.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "pukapuka/core.hpp"

struct cs_pos;
struct cs_tb;

namespace pk {

// Game-theoretic value from the point of view of the side to move.
struct TbValue {
  int wdl = 0;    // +1 win, 0 draw, -1 loss
  int plies = 0;  // plies until the game is decided with optimal play (the deciding move included); 0 for draws
  // Strict "better for the side to move" ordering: fast wins > slow wins > draw > slow losses > fast losses.
  bool betterThan(const TbValue& o) const { return rank() > o.rank(); }
  long rank() const { return wdl > 0 ? 100000 - plies : wdl < 0 ? -100000 + plies : 0; }
  // Value of the parent position reached by a move leading to this (child) value.
  TbValue parent() const { return wdl == 0 ? TbValue{0, 0} : TbValue{-wdl, plies + 1}; }
  bool operator==(const TbValue& o) const { return wdl == o.wdl && plies == o.plies; }
  std::string str() const;  // "W13" / "L78" / "D"
};

struct TbMoveInfo {
  Move move;
  TbValue value;           // value for the mover after playing this move
  // Opponent replies after this move: how many there are and how many of them keep the
  // opponent's best result class (W/D/L).  A losing move with few "good" replies is a
  // good practical try against an opponent that may err.
  int oppReplies = 0;
  int oppGoodReplies = 0;
};

// Anything that can give exact values: the 4x3 tablebase and generic *.pktb tables.
class ExactOracle {
 public:
  virtual ~ExactOracle() = default;
  // The oracle has a value for this position (board size, material, table loaded).
  virtual bool covers(const Position& p) const = 0;
  virtual std::optional<TbValue> probe(const Position& p) const = 0;
  // All moves with their exact values, best first (see analyzeByProbe).
  virtual std::vector<TbMoveInfo> analyze(const Position& p, bool replyStats = true) const = 0;
};

// Generic move analysis from probe(): every legal move with its value for the mover,
// sorted fast wins > slow wins > draws > long losses > short losses; ties: fewer good
// opponent replies first.  Empty if some successor cannot be probed.
std::vector<TbMoveInfo> analyzeByProbe(const ExactOracle& o, const Position& p, bool replyStats);

// Mapping between our Position (4 cols x 3 rows) and clausecker's struct position.
// Returns false if the position is not representable (wrong size, piece set other than
// 1 Leader + 2 Whale + 2 Dolphin + 2 Turtle per game in total, ...).
bool toClausecker(const Position& p, cs_pos* out);
Position fromClausecker(const cs_pos& c, TryRule tr = TryRule::LeaderMove);

class Tablebase3x4 : public ExactOracle {
 public:
  Tablebase3x4() = default;
  ~Tablebase3x4();
  Tablebase3x4(const Tablebase3x4&) = delete;
  Tablebase3x4& operator=(const Tablebase3x4&) = delete;

  bool load(const std::string& path, std::string* error = nullptr);
  bool loaded() const { return tb_ != nullptr; }
  static long long expectedFileSize();
  // Builds dobutsu.tb with clausecker's generator (about 40 s with 4 threads). Not on MSVC.
  static bool generate(const std::string& path, int threads);

  static bool compatible(const Position& p);
  bool covers(const Position& p) const override { return loaded() && compatible(p); }
  // Value of a (non-terminal) position; nullopt if not covered (wrong piece set, or a rare
  // post-blunder position with a Leader on the enemy back rank that a short search cannot resolve).
  std::optional<TbValue> probe(const Position& p) const override;
  // All moves with their exact values, best first (ties: more opponent mistakes possible first).
  std::vector<TbMoveInfo> analyze(const Position& p, bool replyStats = true) const override;
  // Raw clausecker entry (for validation).
  int rawEntry(const Position& p) const;

 private:
  std::optional<TbValue> probeRec(const Position& p, int depth) const;
  cs_tb* tb_ = nullptr;
};

}  // namespace pk
