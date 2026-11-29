// Pukapuka fight AI — rules engine (animal-shogi family, parametrised board).
//
// Coordinate convention (same as the reference tool):
//   * The board has `cols x rows` squares. Square index = row * cols + col.
//   * "Forward" for SELF (先手 / sente) is increasing col. SELF starts on col 0,
//     the enemy back rank for SELF is col (cols-1).
//   * OPP (後手 / gote) is the 180-degree rotation of SELF.
//
// Pieces: Leader(リーダー/Lion), Whale(クジラ/Elephant), Dolphin(イルカ/Giraffe),
//         Turtle(カメ/Chick), Golden turtle(金カメ/Hen).
#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace pk {

enum Side : int { SELF = 0, OPP = 1 };
inline constexpr Side other(Side s) { return Side(s ^ 1); }

enum PieceType : uint8_t {
  NO_TYPE = 0,
  LEADER = 1,
  WHALE = 2,
  DOLPHIN = 3,
  TURTLE = 4,
  GOLDEN = 5,
};
constexpr int NUM_TYPES = 6;       // including NO_TYPE
constexpr int NUM_HAND_TYPES = 3;  // WHALE, DOLPHIN, TURTLE
inline constexpr int handIndex(PieceType t) { return int(t) - int(WHALE); }
inline constexpr PieceType handType(int i) { return PieceType(i + int(WHALE)); }
inline constexpr PieceType demote(PieceType t) { return t == GOLDEN ? TURTLE : t; }

// Piece code on the board: 0 = empty, otherwise (side << 3) | type.
using Piece = uint8_t;
constexpr Piece NO_PIECE = 0;
inline constexpr Piece makePiece(Side s, PieceType t) { return Piece((int(s) << 3) | int(t)); }
inline constexpr Side pieceSide(Piece p) { return Side(p >> 3); }
inline constexpr PieceType pieceType(Piece p) { return PieceType(p & 7); }

constexpr int MAX_SQ = 64;
constexpr int MAX_DIM = 8;
using Bitboard = uint64_t;
inline constexpr Bitboard bit(int sq) { return Bitboard(1) << sq; }
int popLsb(Bitboard& b);
int popcount(Bitboard b);

// How the "try" (トライ) is judged.
//  LeaderMove (default, confirmed for the mobile game): a Leader move that ends on the
//              enemy back rank wins at once if the opponent cannot capture the Leader
//              with its next move (= standard Dobutsu shogi / clausecker).
//  AnyMove:    after ANY move of a side, if that side's Leader stands on the enemy back
//              rank unattacked, that side wins.  This is what the reference tool
//              (holodori pukapuka-guide-tool) implements; kept for cross-validation.
// The two only differ in positions that arise after a blunder (a side left the enemy
// Leader standing on its back rank without capturing it).
enum class TryRule : uint8_t { AnyMove = 0, LeaderMove = 1 };

// Directions (dr, dc) in SELF's frame (forward = +dc).  The index is also the
// direction index used by the neural-network action encoding.
constexpr int NUM_DIRS = 8;
extern const int DIR_DR[NUM_DIRS];
extern const int DIR_DC[NUM_DIRS];

struct Geometry {
  int cols = 0, rows = 0, n = 0;
  TryRule tryRule = TryRule::LeaderMove;
  Bitboard all = 0;
  Bitboard zone[2] = {0, 0};  // enemy back rank of each side (promotion / try zone)
  Bitboard attacks[2][NUM_TYPES][MAX_SQ] = {};
  int8_t step[2][NUM_DIRS][MAX_SQ] = {};  // destination or -1
  uint8_t dirMask[NUM_TYPES] = {};        // directions (own frame) each type moves in
  int8_t rotate[MAX_SQ] = {};             // 180-degree rotation of a square
  int8_t mirror[MAX_SQ] = {};             // row mirror (r -> rows-1-r), a rule symmetry

  // Returns a cached geometry; throws std::invalid_argument for bad sizes.
  static const Geometry& get(int cols, int rows, TryRule tr = TryRule::LeaderMove);

  int sq(int r, int c) const { return r * cols + c; }
  int rowOf(int s) const { return s / cols; }
  int colOf(int s) const { return s % cols; }
  std::string squareName(int s) const;  // e.g. "2b" = col 2, row b (二)
  int parseSquare(const std::string& s) const;  // -1 on failure
};

// A move. `from == DROP` for drops.
struct Move {
  static constexpr uint8_t DROP = 0xFF;
  uint8_t from = 0;
  uint8_t to = 0;
  uint8_t type = 0;      // type of the moving/dropped piece (before promotion)
  uint8_t flags = 0;     // bit0: promotion, bits 4..6: captured type

  static Move board(int from, int to, PieceType t, PieceType captured, bool promote) {
    Move m;
    m.from = uint8_t(from);
    m.to = uint8_t(to);
    m.type = t;
    m.flags = uint8_t((promote ? 1 : 0) | (int(captured) << 4));
    return m;
  }
  static Move drop(int to, PieceType t) {
    Move m;
    m.from = DROP;
    m.to = uint8_t(to);
    m.type = t;
    m.flags = 0;
    return m;
  }
  bool isDrop() const { return from == DROP; }
  bool promotes() const { return flags & 1; }
  PieceType captured() const { return PieceType((flags >> 4) & 7); }
  PieceType pieceType() const { return PieceType(type); }
  uint32_t pack() const { return uint32_t(from) | uint32_t(to) << 8 | uint32_t(type) << 16 | uint32_t(flags) << 24; }
  static Move unpack(uint32_t v) {
    Move m;
    m.from = uint8_t(v);
    m.to = uint8_t(v >> 8);
    m.type = uint8_t(v >> 16);
    m.flags = uint8_t(v >> 24);
    return m;
  }
  bool sameAs(const Move& o) const { return from == o.from && to == o.to && type == o.type; }
  bool operator==(const Move& o) const { return pack() == o.pack(); }
  bool operator!=(const Move& o) const { return !(*this == o); }
  bool isNull() const { return pack() == 0; }
};

constexpr int MAX_MOVES = 11 * MAX_SQ;  // 8 directions + 3 drop types per square

enum class Outcome : uint8_t {
  None = 0,
  LeaderCaptured = 1,  // the mover captured the enemy Leader
  Try = 2,             // the mover's Leader completed a try
};

class Position {
 public:
  const Geometry* g = nullptr;
  Piece board[MAX_SQ] = {};
  uint8_t hand[2][NUM_HAND_TYPES] = {};
  Bitboard occ[2] = {0, 0};
  Bitboard typeBB[2][NUM_TYPES] = {};
  int8_t leaderSq[2] = {-1, -1};
  Side stm = SELF;
  uint64_t key = 0;

  Position() = default;
  explicit Position(const Geometry& geo);

  // Initial setup of the reference tool for this geometry
  // (3 rows: standard Dobutsu layout; 4 rows: 2 Dolphin, Whale, Leader, 2 Turtle each).
  static Position initial(const Geometry& geo);

  // Text form, e.g. the 4x3 start position:  "4x3 D..w/LTtl/W..d - S"
  //   <cols>x<rows> <row0>/<row1>/... <hand> <side>
  //   rows are listed from row 0 (一) downward, each from col 1 (SELF home) to col N;
  //   uppercase = SELF, lowercase = OPP; L W D T G = Leader Whale Dolphin Turtle Golden;
  //   '.' (or a digit run) = empty; hand = letters (e.g. "WWd") or '-'; side = S or O.
  static Position fromString(const std::string& s, TryRule tr = TryRule::LeaderMove);
  std::string toString() const;

  void clear();
  void put(int sq, Piece p);
  void remove(int sq);
  void setHand(Side s, PieceType t, int count);
  void setSideToMove(Side s);

  Bitboard attackersOf(int sq, Side by) const;
  bool attacked(int sq, Side by) const { return attackersOf(sq, by) != 0; }
  Bitboard attackMap(Side by) const;

  // All moves of the side to move (every pseudo-legal move is legal in this game;
  // moves that hang the Leader are allowed and simply lose).
  int generate(Move* out) const;
  std::vector<Move> legalMoves() const;
  int generateCaptures(Move* out) const;  // captures and promotions
  bool isLegal(const Move& m) const;
  // Completes the flags (capture/promotion) for a move given as from/to/type.
  bool complete(Move& m) const;

  // Plays the move in place (the side to move flips). Returns the outcome for the mover.
  Outcome play(const Move& m);

  // Does `side` have a move that wins at once (captures the Leader / completes a try)?
  bool findImmediateWin(Side side, Move* win = nullptr) const;
  bool hasImmediateWin(Move* win = nullptr) const { return findImmediateWin(stm, win); }
  // Is the side to move under an immediate threat (opponent could win at once if it moved)?
  bool threatened() const { return findImmediateWin(other(stm)); }

  int handCount(Side s, PieceType t) const { return hand[s][handIndex(t)]; }
  bool hasLeader(Side s) const { return leaderSq[s] >= 0; }

  uint64_t computeKey() const;
  bool valid(std::string* why = nullptr) const;
  // Position with colours swapped and board rotated by 180 degrees (stm flips too).
  Position rotated() const;
  // Position mirrored across the middle row (a symmetry of the rules).
  Position mirrored() const;
  bool operator==(const Position& o) const;

  std::string moveToString(const Move& m) const;          // "1b2b", "2c3c+", "T*2b"
  std::string moveToJapanese(const Move& m) const;        // "2二カメ成" style
  Move parseMove(const std::string& s) const;             // null move on failure
  std::string pretty() const;                             // multi-line board dump
};

// Zobrist keys (shared by every geometry).
namespace zobrist {
extern uint64_t psq[16][MAX_SQ];
extern uint64_t hand[2][NUM_HAND_TYPES][MAX_SQ + 1];
extern uint64_t side;
}  // namespace zobrist

std::string pieceName(PieceType t);       // Japanese name
char pieceLetter(Piece p);                // 'L','w',...

// ---------------------------------------------------------------------------
// Game: a position plus history, repetition detection and result.
// ---------------------------------------------------------------------------
enum class GameResult : uint8_t { Ongoing, SelfWins, OppWins, Draw };
enum class EndReason : uint8_t { None, LeaderCaptured, Try, NoMoves, Repetition, MaxPlies };

struct GameRules {
  int repetitionDraw = 3;  // the same position (incl. side to move & hands) for the Nth time = draw
  int maxPlies = 0;        // 0 = unlimited; otherwise draw after this many plies
};

class Game {
 public:
  explicit Game(const Position& start, GameRules rules = {});
  const Position& position() const { return pos_; }
  const std::vector<Move>& moves() const { return moves_; }
  // keys_[i] = key of the position before ply i; keys_.back() = current position.
  const std::vector<uint64_t>& keys() const { return keys_; }
  GameResult result() const { return result_; }
  EndReason reason() const { return reason_; }
  bool over() const { return result_ != GameResult::Ongoing; }
  int ply() const { return int(moves_.size()); }
  int repetitionCount() const;  // occurrences of the current position so far (>=1)
  // Plays a legal move; returns false (and does nothing) for an illegal move or a finished game.
  bool play(const Move& m);
  bool undo();
  const GameRules& rules() const { return rules_; }

 private:
  void updateResult(Outcome o, Side mover);
  GameRules rules_;
  Position pos_;
  std::vector<Position> stack_;
  std::vector<Move> moves_;
  std::vector<uint64_t> keys_;
  GameResult result_ = GameResult::Ongoing;
  EndReason reason_ = EndReason::None;
};

}  // namespace pk
