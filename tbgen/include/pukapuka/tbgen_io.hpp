// Generic tablebase files (*.pktb), the CPU solver and probing of solved positions.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "pukapuka/core.hpp"
#include "pukapuka/tablebase.hpp"
#include "pukapuka/tbgen.hpp"

namespace pk::tbgen {

// File layout: 128-byte header, then one int8 per index (clausecker convention):
//   e > 0: win, decided in 2e-1 plies; e < 0: loss in -2e plies; 0: draw.
struct FileHeader {
  char magic[8];          // "PKTB4\0\0\0"
  uint64_t total;         // number of positions (= entries after the header)
  uint32_t version;       // 1
  uint32_t cols, rows, mirror;
  uint32_t count[KINDS];  // Whale, Dolphin, Turtle totals
  uint32_t tryRule;       // 1 = LeaderMove
  uint32_t maxRound;
  uint8_t reserved[128 - 8 - 8 - 4 * 9];
};
static_assert(sizeof(FileHeader) == 128, "header must be 128 bytes");

using Logger = std::function<void(const std::string&)>;

// Material spec such as "W2D2T2" or "W2D4".
bool parseMaterial(const std::string& s, int& whales, int& dolphins, int& turtles);
std::string materialName(const Tables& T);

// CPU solver (OpenMP).  values: resized to T.total, filled with the int8 values above.
// Returns the number of rounds.  Beyond 127 rounds (253 plies) the stored distance
// saturates at 127; win/draw/loss remain exact (the header's maxRound tells).
int solveCpu(const Tables& T, std::vector<int8_t>& values, int threads, const Logger& log);
// CUDA solver (only when built with CUDA; returns -1 otherwise).
int solveCuda(const Tables& T, std::vector<int8_t>& values, int device, const Logger& log);
bool cudaAvailable();
// values[32*(firstWord+w) + j] = val for every set bit j of fresh[w], w < words
// (multithreaded host helper).
void applyFresh(std::vector<int8_t>& values, const uint32_t* fresh, uint64_t words, int8_t val, uint64_t firstWord = 0);

bool writeTable(const std::string& path, const Tables& T, const std::vector<int8_t>& values, int maxRound, std::string* err);

// Index of a position (any side to move) in the table described by T.
uint64_t indexOf(const Tables& T, const Position& p);
// Material of a position matches the table (and the board size / try rule do too).
bool covers(const Tables& T, const Position& p);
// Position (SELF to move) of a solver state.
Position toPosition(const Tables& T, const State& s);
// Material totals (Whale, Dolphin, Turtle incl. golden) of a position.
void materialOf(const Position& p, int& whales, int& dolphins, int& turtles);
inline TbValue toTbValue(int8_t e) {
  if (e > 0) return {1, 2 * e - 1};
  if (e < 0) return {-1, -2 * e};
  return {0, 0};
}

}  // namespace pk::tbgen

namespace pk {

// A solved generic table loaded into memory, usable like Tablebase3x4.
class GenericTablebase : public ExactOracle {
 public:
  bool load(const std::string& path, std::string* err = nullptr);
  bool loaded() const { return !values_.empty(); }
  const tbgen::Tables& tables() const { return T_; }
  std::string material() const { return tbgen::materialName(T_); }

  bool covers(const Position& p) const override { return loaded() && tbgen::covers(T_, p); }
  std::optional<TbValue> probe(const Position& p) const override;
  std::vector<TbMoveInfo> analyze(const Position& p, bool replyStats = true) const override;

 private:
  tbgen::Tables T_;
  std::vector<int8_t> values_;
};

}  // namespace pk
