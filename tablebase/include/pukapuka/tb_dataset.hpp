// Supervised training data for the 4x3 network from the exact tablebase ("distillation").
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "pukapuka/tablebase.hpp"

namespace pk {

struct TbDatasetConfig {
  long positions = 200000;
  uint64_t seed = 1;
  int threads = 0;              // 0 = all (OpenMP)
  // how the sampling games are played (per ply): optimal move / random move that does not
  // lose at once / any random move.  The rest of the probability mass goes to "optimal".
  float pSafeRandom = 0.25f;
  float pRandom = 0.05f;
  int randomOpeningPlies = 4;   // up to this many random opening moves
  int maxPlies = 160;
  float sampleProb = 0.35f;     // probability that a visited position is recorded
  // policy targets
  float winTemperature = 2.0f;   // wins:   weight exp(-(plies - fastest) / T)
  float lossTemperature = 4.0f;  // losses: weight exp((plies - longest) / T) * exp(-trapWeight * good_reply_fraction)
  float trapWeight = 2.0f;
  // games start from these positions (default: the 4x3 initial position); every start must
  // be covered by one of the oracles, and all starts must have the same board size
  std::vector<std::string> startPositions;
  // share of games that start from a uniformly random position with the material of one of
  // the start positions (any arrangement, pieces on the board or in hand), instead of a
  // listed opening; makes the network cover openings it has never seen
  float randomStartProb = 0.0f;
};

struct TbDataset {
  std::vector<float> planes;     // [k, NUM_PLANES * n]
  std::vector<float> policy;     // [k, numActions]
  std::vector<float> value;      // [k]  +1 / 0 / -1 for the side to move
  std::vector<float> movesLeft;  // [k]  plies to the end with optimal play (0 for draws)
  std::vector<float> movesLeftMask;  // [k] 1 = movesLeft is meaningful (not a draw)
  long count = 0;
};

TbDataset generateTbDataset(const std::vector<const ExactOracle*>& oracles, const TbDatasetConfig& cfg);

// `n` uniformly random positions with the material of one of `startPositions` (default: the
// 4x3 initial position), drawn exactly like the random starts of generateTbDataset: any
// arrangement, no immediate win, no Leader already on the enemy back rank, random side to move.
std::vector<std::string> randomStartPositions(const std::vector<const ExactOracle*>& oracles,
                                              const std::vector<std::string>& startPositions, long n, uint64_t seed);
inline TbDataset generateTbDataset(const Tablebase3x4& tb, const TbDatasetConfig& cfg) {
  return generateTbDataset(std::vector<const ExactOracle*>{&tb}, cfg);
}

}  // namespace pk
