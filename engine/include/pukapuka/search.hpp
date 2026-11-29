// Alpha-beta search: iterative deepening PVS with a Zobrist transposition table,
// quiescence search (captures / promotions / threat evasions), killer + history move
// ordering, threat extensions, late-move reductions and MultiPV root analysis.
//
// Repetition handling: a position that already occurred in the game history or on the
// search path is scored as a draw (`drawScore`).  Results that depend on such a
// repetition are never stored in the transposition table as scores (only the best
// move is kept for ordering) to limit graph-history-interaction errors.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

#include "pukapuka/core.hpp"
#include "pukapuka/eval.hpp"

namespace pk {

constexpr int SCORE_INF = 32000;
constexpr int SCORE_MATE = 30000;        // "win now" from the root = MATE - 1
constexpr int SCORE_MATE_BOUND = 29000;  // |score| >= this: forced win/loss found

inline bool isMateScore(int s) { return s >= SCORE_MATE_BOUND || s <= -SCORE_MATE_BOUND; }
// Plies until the game ends (the deciding move included) for a mate score.
inline int matePlies(int s) { return s > 0 ? SCORE_MATE - s : SCORE_MATE + s; }

struct SearchLimits {
  int maxDepth = 64;
  int64_t timeMs = 1000;   // <= 0: no time limit
  uint64_t maxNodes = 0;   // 0: unlimited
  int multiPV = 1;         // number of fully scored root moves
  int drawScore = 0;       // score of a repetition draw for the side to move at the root
  bool useLMR = true;
};

enum class Bound : uint8_t { None = 0, Upper = 1, Lower = 2, Exact = 3 };

struct SearchLine {
  Move move;
  int score = 0;
  Bound bound = Bound::None;  // Exact for the MultiPV lines, Upper (= "at most") for the rest
  std::vector<Move> pv;
};

struct SearchInfo {
  int depth = 0;
  int seldepth = 0;
  uint64_t nodes = 0;
  int64_t timeMs = 0;
  bool aborted = false;
  std::vector<SearchLine> lines;  // all root moves, best first
  Move best() const { return lines.empty() ? Move() : lines[0].move; }
  int score() const { return lines.empty() ? 0 : lines[0].score; }
};

using Evaluator = std::function<int(const Position&)>;
using InfoCallback = std::function<void(const SearchInfo&)>;

class Searcher {
 public:
  explicit Searcher(size_t ttMegabytes = 64);
  void setEvaluator(Evaluator e) { eval_ = std::move(e); }
  void setWeights(const EvalWeights& w);
  void clearTT();
  void stop() { stop_ = true; }

  // `history`: Zobrist keys of the game so far (oldest first); the root key may or may
  // not be included as the last element.
  SearchInfo search(const Position& root, const std::vector<uint64_t>& history, const SearchLimits& limits,
                    InfoCallback onIteration = nullptr);

 private:
  struct TTEntry {
    uint64_t key;
    uint32_t move;
    int16_t score;
    int8_t depth;
    uint8_t boundGen;  // bits 0-1 bound, bits 2-7 generation
  };
  struct RootMove {
    Move move;
    int score = -SCORE_INF;
    int prevScore = -SCORE_INF;
    Bound bound = Bound::None;
    std::vector<Move> pv;
  };

  int negamax(Position& pos, int depth, int alpha, int beta, int ply, bool pvNode, bool& rep);
  int qsearch(Position& pos, int alpha, int beta, int ply, int qply);
  bool isRepetition(uint64_t key) const;
  bool timeUp();
  TTEntry* probe(uint64_t key, bool& found);
  void store(uint64_t key, int depth, int score, Bound b, Move m, int ply);
  int orderMoves(const Position& pos, Move* moves, int n, Move ttMove, int ply, int* scores);
  int evalPos(const Position& p) { return eval_ ? eval_(p) : evaluate(p, weights_); }
  void updatePV(int ply, Move m);

  std::vector<TTEntry> tt_;
  uint64_t ttMask_ = 0;
  uint8_t gen_ = 0;
  EvalWeights weights_;
  Evaluator eval_;
  std::atomic<bool> stop_{false};

  // per-search state
  SearchLimits limits_;
  std::vector<uint64_t> path_;
  uint64_t nodes_ = 0;
  int seldepth_ = 0;
  int64_t startMs_ = 0;
  bool aborted_ = false;
  int rootSide_ = 0;
  int rootDepth_ = 1;
  Move killers_[128][2];
  int history_[2][72][MAX_SQ];
  Move pv_[128][128];
  int pvLen_[128];
};

// Convenience: one-shot search with a fresh searcher.
SearchInfo searchPosition(const Position& p, const SearchLimits& limits, const std::vector<uint64_t>& history = {});

}  // namespace pk
