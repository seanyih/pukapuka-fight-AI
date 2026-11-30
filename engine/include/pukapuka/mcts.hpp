// Batched AlphaZero-style MCTS.  Many independent "slots" (games or analysis roots)
// each run their own search tree; leaf evaluations are collected into one batch so the
// network can be run on the GPU once per round:
//
//     while (...) { n = mcts.gather(features, ...); <run net>; mcts.scatter(logits, values, n, movesLeft); }
//
// Modes:
//   * self-play: slots play complete games, producing training samples
//     (input planes, visit-count policy, final result).
//   * arena: like self-play but a side can be controlled by alpha-beta, the 3x4
//     tablebase or a random player, and/or by a different network (the caller decides
//     which network evaluates a leaf from the slot id and the root side returned by gather()).
//   * analysis: setRoot() a position per slot, run until every slot reached the
//     simulation budget, then read visit counts / Q values.
#pragma once

#include <cstdint>
#include <atomic>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "pukapuka/core.hpp"
#include "pukapuka/nn.hpp"

namespace pk {

class Searcher;
class Tablebase3x4;

enum class Controller : int { Mcts = 0, AlphaBeta = 1, Tablebase = 2, Random = 3 };

struct MctsConfig {
  int simulations = 200;
  float cpuctBase = 19652.0f;  // c(N) = cpuctInit + log((N + base + 1) / base)
  float cpuctInit = 1.25f;
  float fpuReduction = 0.25f;  // value of unvisited children = parent Q - fpuReduction
  float dirichletAlpha = 0.3f;
  float dirichletFrac = 0.25f;
  bool addNoise = true;
  int temperaturePlies = 12;   // sample moves ~ visit counts for this many plies, then argmax
  float temperature = 1.0f;
  // playout cap randomisation (KataGo): with probability 1 - fullSearchProb a move is
  // searched with fastSimulations and no noise, and is not recorded as a sample.
  float fullSearchProb = 1.0f;
  int fastSimulations = 50;
  int maxPlies = 300;          // draw after this many plies
  int repetitionDraw = 3;      // draw at the N-th occurrence of a position
  int randomOpeningPlies = 0;  // play up to this many uniformly random moves at the start
  // reduced set-ups (challenges with fewer pieces): with this probability a game starts with
  // 0..reducedStartMaxRemove random non-Leader pieces removed from each side
  float reducedStartProb = 0.0f;
  int reducedStartMaxRemove = 2;
  bool reuseTree = true;
  // arena controllers per side (SELF, OPP) and their settings
  Controller controller[2] = {Controller::Mcts, Controller::Mcts};
  uint64_t alphaBetaNodes = 20000;
  int alphaBetaTimeMs = 0;
  bool tablebaseDtmOptimal = true;  // false: random among result-preserving moves
  int threads = 0;                  // CPU threads for gather/scatter (0 = all; needs OpenMP)
  // moves-left utility (needs a network with a moves-left head): when a child's value is
  // clearly decided (|Q| > movesLeftThreshold), prefer shorter lines when winning and longer
  // lines when losing:  Q += -sign(Q) * w * movesLeftWeight * tanh((M_child - M_ref) / movesLeftScale)
  float movesLeftWeight = 0.1f;     // 0 = off
  float movesLeftThreshold = 0.5f;
  float movesLeftScale = 20.0f;     // plies
};

struct TrainingSample {
  std::vector<float> planes;            // NUM_PLANES * n
  std::vector<std::pair<int, float>> policy;  // sparse visit distribution
  float value = 0;                      // final result from the side to move's view
  float rootQ = 0;                      // search value at the root
  int ply = 0;
  float movesLeft = 0;                  // plies from this position to the end of the game
};

struct GameRecord {
  int slot = 0;
  int result = 0;   // +1 SELF won, -1 OPP won, 0 draw
  int plies = 0;
  int reason = 0;   // EndReason
  std::string start;  // start position string
  std::vector<std::string> moves;
};

struct RootStats {
  std::vector<Move> moves;
  std::vector<int> visits;
  std::vector<float> q;      // from the root side to move's point of view
  std::vector<float> prior;
  std::vector<float> movesLeft;  // average estimated plies left after each move
  float rootValue = 0;       // average value from the root side to move's view
  float rootMovesLeft = 0;   // average estimated plies left from the root
  int totalVisits = 0;
};

class BatchMcts {
 public:
  BatchMcts(int cols, int rows, int slots, const MctsConfig& cfg, uint64_t seed = 1);
  ~BatchMcts();
  BatchMcts(const BatchMcts&) = delete;
  BatchMcts& operator=(const BatchMcts&) = delete;

  int numSlots() const { return int(slots_.size()); }
  int numActions() const { return nn::numActions(*g_); }
  int numInputs() const { return nn::numInputs(*g_); }
  const Geometry& geometry() const { return *g_; }
  MctsConfig& config() { return cfg_; }

  // Self-play / arena: (re)start a game in every slot; finished games are replaced by new
  // ones until the game limit is reached.
  void startSelfPlay();
  // Self-play / arena: games start from these positions (default: the initial position).
  void setStartPositions(const std::vector<std::string>& positions);
  // Stop starting new games when `n` games have been started in total (-1: unlimited).
  void setGameLimit(long n) { gameLimit_ = n; }
  void setTablebase(const Tablebase3x4* tb) { tb_ = tb; }

  // Analysis mode: put a position (with optional history keys) into a slot.  The slot
  // then searches until `simulations` and stops.
  void setRoot(int slot, const Position& p, const std::vector<uint64_t>& history = {});
  bool analysisDone() const;
  RootStats rootStats(int slot) const;
  // Main line of an analysis slot: follow the most visited child from the root (at most
  // `maxLen` moves, stops at unvisited or terminal nodes).  [0] = best move, [1] = expected reply.
  std::vector<Move> principalVariation(int slot, int maxLen = 16) const;

  // Collects up to one leaf per active slot.  features: [maxBatch, NUM_PLANES, rows, cols];
  // slotIds/rootSides: [maxBatch].  Returns the number of leaves (0 = nothing to evaluate;
  // check finished()).
  int gather(float* features, int* slotIds, int* rootSides, int maxBatch);
  // logits: [n, numActions]; values: [n] in [-1, 1] from the leaf side to move's view.
  // movesLeft: [n] estimated plies to the end of the game (may be null = no moves-left head).
  void scatter(const float* logits, const float* values, int n, const float* movesLeft = nullptr);

  bool finished() const;  // no active slot left (game limit reached / analysis done)
  std::vector<TrainingSample> popSamples();
  std::vector<GameRecord> popGames();
  long gamesStarted() const { return gamesStarted_; }
  long gamesFinished() const { return gamesFinished_; }
  uint64_t simulations() const { return totalSims_.load(); }
  int threads() const;  // threads actually used (1 without OpenMP)

 private:
  struct Node;
  struct Slot;
  void startGame(Slot& s);
  void beginMove(Slot& s);
  void advance(Slot& s);    // run selections until the slot waits for an evaluation
  bool selectLeaf(Slot& s);  // true: a leaf needs evaluation
  void backup(Slot& s, float leafValue, float leafMovesLeft);
  void expand(Slot& s, int node, const Position& pos, const float* logits);
  void finishMove(Slot& s);
  void playMove(Slot& s, const Move& m);
  void endGame(Slot& s, int result, int reason);
  void addNoise(Slot& s, int node);
  void rerootTo(Slot& s, int child);
  bool externalMove(Slot& s);  // alpha-beta / tablebase / random controllers
  int repetitions(const Slot& s, uint64_t key) const;

  const Geometry* g_;
  MctsConfig cfg_;
  std::vector<std::unique_ptr<Slot>> slots_;
  std::vector<std::string> starts_;
  std::vector<int> pending_;  // slot ids of the last gather()
  std::vector<TrainingSample> samples_;
  std::vector<GameRecord> games_;
  const Tablebase3x4* tb_ = nullptr;
  std::unique_ptr<Searcher> ab_;
  long gameLimit_ = -1;
  long gamesStarted_ = 0;
  long gamesFinished_ = 0;
  std::atomic<uint64_t> totalSims_{0};
  std::mutex mu_;    // samples_, games_, game counters
  std::mutex abMu_;  // shared alpha-beta searcher
  std::mt19937_64 rng_;
};

}  // namespace pk
