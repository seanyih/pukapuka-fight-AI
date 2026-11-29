// Neural-network input/output encoding shared by training (Python) and inference
// (PC / web).  Everything is expressed in the *canonical frame*: the side to move is
// always drawn as SELF moving towards higher columns (for OPP to move the board is
// rotated by 180 degrees and the colours are swapped).  See docs/encoding.md.
#pragma once

#include <vector>

#include "pukapuka/core.hpp"

namespace pk::nn {

// Input planes, each rows x cols (row-major, canonical frame):
//   0..4   own   Leader, Whale, Dolphin, Turtle, Golden turtle (1/0)
//   5..9   enemy Leader, Whale, Dolphin, Turtle, Golden turtle (1/0)
//   10..12 own   hand Whale, Dolphin, Turtle (count / 2, constant plane)
//   13..15 enemy hand Whale, Dolphin, Turtle (count / 2, constant plane)
//   16     current position occurred before at least once (constant plane)
//   17     current position occurred before at least twice (next repetition draws)
//   18     constant 1
constexpr int NUM_PLANES = 19;

// Action space (size 11 * n for n = cols * rows squares):
//   board move: from_sq * 8 + dir              (dir = index into DIR_DR / DIR_DC)
//   drop:       8 * n + hand_type * n + to_sq  (hand_type 0 Whale, 1 Dolphin, 2 Turtle)
// Squares and directions are canonical.  Promotion is forced, so it needs no action.
inline int numActions(const Geometry& g) { return 11 * g.n; }
inline int numInputs(const Geometry& g) { return NUM_PLANES * g.n; }

int canonicalSquare(const Position& p, int sq);
// `previousOccurrences`: how often the current position appeared before in the game.
void encode(const Position& p, int previousOccurrences, float* out);
int actionIndex(const Position& p, const Move& m);
Move actionToMove(const Position& p, int action);  // null Move if not legal
// Fills mask[a] = 1 for legal actions (mask has numActions entries); returns #legal.
int legalMask(const Position& p, float* mask);
// Permutation of actions under the row mirror (a rule symmetry): a -> perm[a].
std::vector<int> mirrorPermutation(const Geometry& g);

}  // namespace pk::nn
