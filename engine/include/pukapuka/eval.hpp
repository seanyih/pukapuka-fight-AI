// Hand-written evaluation (material + simple positional terms).  Scores are from the
// side to move's point of view, roughly in "centi-turtles" (a Turtle ~ 110).
#pragma once

#include "pukapuka/core.hpp"

namespace pk {

struct EvalWeights {
  // board values, indexed by PieceType (Leader handled by mate scores)
  int board[NUM_TYPES] = {0, 0, 330, 360, 110, 450};
  // hand values, indexed by PieceType (only Whale/Dolphin/Turtle used)
  int hand[NUM_TYPES] = {0, 0, 340, 370, 130, 0};
  int leaderAdvance = 28;   // per column advanced towards the enemy back rank
  int leaderInner = 10;     // Leader not on an edge row
  int turtleAdvance = 25;   // per column advanced
  int centre = 18;          // Whale/Dolphin/Golden on an inner square
  int leaderEscapes = 6;    // per safe square next to the own Leader
  int attackedLeaderZone = 12;  // per enemy-attacked square next to the own Leader
};

// The reference tool's evaluation is EvalWeights with leaderEscapes = attackedLeaderZone = 0.
EvalWeights referenceWeights();

int evaluate(const Position& p, const EvalWeights& w);
int evaluate(const Position& p);  // default weights

}  // namespace pk
