#include "pukapuka/core.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <tuple>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace pk {

int popLsb(Bitboard& b) {
#if defined(_MSC_VER)
  unsigned long idx;
  _BitScanForward64(&idx, b);
  b &= b - 1;
  return int(idx);
#else
  int idx = __builtin_ctzll(b);
  b &= b - 1;
  return idx;
#endif
}

int popcount(Bitboard b) {
#if defined(_MSC_VER)
  return int(__popcnt64(b));
#else
  return __builtin_popcountll(b);
#endif
}

const int DIR_DR[NUM_DIRS] = {-1, -1, -1, 0, 0, 1, 1, 1};
const int DIR_DC[NUM_DIRS] = {-1, 0, 1, -1, 1, -1, 0, 1};

namespace {
constexpr uint8_t DIRMASK[NUM_TYPES] = {
    0x00,  // none
    0xFF,  // Leader: 8 directions
    0xA5,  // Whale: 4 diagonals (dirs 0,2,5,7)
    0x5A,  // Dolphin: 4 orthogonals (dirs 1,3,4,6)
    0x10,  // Turtle: forward (dir 4)
    0xDE,  // Golden: all but the two backward diagonals (dirs 1,2,3,4,6,7)
};

const char* const ROW_KANJI[] = {"一", "二", "三", "四", "五", "六", "七", "八", "九", "十"};
}  // namespace

// ---------------------------------------------------------------------------
// Zobrist
// ---------------------------------------------------------------------------
namespace zobrist {
uint64_t psq[16][MAX_SQ];
uint64_t hand[2][NUM_HAND_TYPES][MAX_SQ + 1];
uint64_t side;

namespace {
struct Init {
  Init() {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    auto next = [&s]() {  // splitmix64
      uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
      return z ^ (z >> 31);
    };
    for (auto& a : psq)
      for (auto& v : a) v = next();
    for (auto& a : hand)
      for (auto& b : a)
        for (auto& v : b) v = next();
    side = next();
    for (int sq = 0; sq < MAX_SQ; sq++) psq[0][sq] = 0;
    for (int s = 0; s < 2; s++)
      for (int t = 0; t < NUM_HAND_TYPES; t++) hand[s][t][0] = 0;
  }
} init_;
}  // namespace
}  // namespace zobrist

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------
const Geometry& Geometry::get(int cols, int rows, TryRule tr) {
  if (cols < 2 || rows < 1 || cols > MAX_DIM || rows > MAX_DIM || cols * rows > MAX_SQ)
    throw std::invalid_argument("unsupported board size");
  static std::mutex mu;
  static std::map<std::tuple<int, int, int>, std::unique_ptr<Geometry>> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto k = std::make_tuple(cols, rows, int(tr));
  auto it = cache.find(k);
  if (it != cache.end()) return *it->second;

  auto g = std::make_unique<Geometry>();
  g->cols = cols;
  g->rows = rows;
  g->n = cols * rows;
  g->tryRule = tr;
  g->all = (g->n == 64) ? ~Bitboard(0) : (bit(g->n) - 1);
  for (int t = 0; t < NUM_TYPES; t++) g->dirMask[t] = DIRMASK[t];
  for (int r = 0; r < rows; r++) {
    g->zone[SELF] |= bit(g->sq(r, cols - 1));
    g->zone[OPP] |= bit(g->sq(r, 0));
  }
  for (int s = 0; s < g->n; s++) {
    int r = g->rowOf(s), c = g->colOf(s);
    g->rotate[s] = int8_t(g->sq(rows - 1 - r, cols - 1 - c));
    g->mirror[s] = int8_t(g->sq(rows - 1 - r, c));
    for (int side = 0; side < 2; side++) {
      int sign = side == SELF ? 1 : -1;
      for (int d = 0; d < NUM_DIRS; d++) {
        int nr = r + DIR_DR[d] * sign, nc = c + DIR_DC[d] * sign;
        g->step[side][d][s] = (nr >= 0 && nr < rows && nc >= 0 && nc < cols) ? int8_t(g->sq(nr, nc)) : int8_t(-1);
      }
      for (int t = 1; t < NUM_TYPES; t++) {
        Bitboard b = 0;
        for (int d = 0; d < NUM_DIRS; d++)
          if ((DIRMASK[t] >> d & 1) && g->step[side][d][s] >= 0) b |= bit(g->step[side][d][s]);
        g->attacks[side][t][s] = b;
      }
    }
  }
  const Geometry& ref = *g;
  cache.emplace(k, std::move(g));
  return ref;
}

std::string Geometry::squareName(int s) const {
  if (s < 0 || s >= n) return "??";
  std::string out = std::to_string(colOf(s) + 1);
  out += char('a' + rowOf(s));
  return out;
}

int Geometry::parseSquare(const std::string& s) const {
  if (s.size() < 2) return -1;
  size_t i = 0;
  int c = 0;
  while (i < s.size() && isdigit((unsigned char)s[i])) c = c * 10 + (s[i++] - '0');
  if (i == 0 || i + 1 != s.size()) return -1;
  int r = s[i] - 'a';
  c -= 1;
  if (c < 0 || c >= cols || r < 0 || r >= rows) return -1;
  return sq(r, c);
}

// ---------------------------------------------------------------------------
// Position basics
// ---------------------------------------------------------------------------
Position::Position(const Geometry& geo) : g(&geo) { clear(); }

void Position::clear() {
  for (auto& p : board) p = NO_PIECE;
  for (auto& h : hand)
    for (auto& c : h) c = 0;
  occ[0] = occ[1] = 0;
  for (auto& a : typeBB)
    for (auto& b : a) b = 0;
  leaderSq[0] = leaderSq[1] = -1;
  stm = SELF;
  key = 0;
}

void Position::put(int sq, Piece p) {
  if (board[sq] != NO_PIECE) remove(sq);
  if (p == NO_PIECE) return;
  Side s = pieceSide(p);
  PieceType t = pieceType(p);
  board[sq] = p;
  occ[s] |= bit(sq);
  typeBB[s][t] |= bit(sq);
  if (t == LEADER) leaderSq[s] = int8_t(sq);
  key ^= zobrist::psq[p][sq];
}

void Position::remove(int sq) {
  Piece p = board[sq];
  if (p == NO_PIECE) return;
  Side s = pieceSide(p);
  PieceType t = pieceType(p);
  board[sq] = NO_PIECE;
  occ[s] &= ~bit(sq);
  typeBB[s][t] &= ~bit(sq);
  if (t == LEADER && leaderSq[s] == sq) leaderSq[s] = -1;
  key ^= zobrist::psq[p][sq];
}

void Position::setHand(Side s, PieceType t, int count) {
  int i = handIndex(t);
  if (i < 0 || i >= NUM_HAND_TYPES) throw std::invalid_argument("piece type cannot be in hand");
  if (count < 0 || count > MAX_SQ) throw std::invalid_argument("bad hand count");
  key ^= zobrist::hand[s][i][hand[s][i]];
  hand[s][i] = uint8_t(count);
  key ^= zobrist::hand[s][i][hand[s][i]];
}

void Position::setSideToMove(Side s) {
  if (s != stm) {
    stm = s;
    key ^= zobrist::side;
  }
}

uint64_t Position::computeKey() const {
  uint64_t k = 0;
  for (int s = 0; s < g->n; s++)
    if (board[s]) k ^= zobrist::psq[board[s]][s];
  for (int side = 0; side < 2; side++)
    for (int i = 0; i < NUM_HAND_TYPES; i++) k ^= zobrist::hand[side][i][hand[side][i]];
  if (stm == OPP) k ^= zobrist::side;
  return k;
}

Position Position::initial(const Geometry& geo) {
  Position p(geo);
  const int cols = geo.cols, rows = geo.rows;
  auto set = [&](int r, int c, Side s, PieceType t) {
    if (r >= 0 && r < rows && c >= 0 && c < cols) p.put(geo.sq(r, c), makePiece(s, t));
  };
  if (rows == 3) {
    set(0, 0, SELF, DOLPHIN);
    set(1, 0, SELF, LEADER);
    set(2, 0, SELF, WHALE);
    if (cols >= 4) set(1, 1, SELF, TURTLE);
    set(0, cols - 1, OPP, WHALE);
    set(1, cols - 1, OPP, LEADER);
    set(2, cols - 1, OPP, DOLPHIN);
    if (cols >= 4) set(1, cols - 2, OPP, TURTLE);
  } else if (rows == 4) {
    set(0, 0, SELF, DOLPHIN);
    set(1, 0, SELF, LEADER);
    set(2, 0, SELF, WHALE);
    set(3, 0, SELF, DOLPHIN);
    if (cols >= 4) {
      set(1, 1, SELF, TURTLE);
      set(2, 1, SELF, TURTLE);
    }
    set(0, cols - 1, OPP, DOLPHIN);
    set(1, cols - 1, OPP, WHALE);
    set(2, cols - 1, OPP, LEADER);
    set(3, cols - 1, OPP, DOLPHIN);
    if (cols >= 4) {
      set(1, cols - 2, OPP, TURTLE);
      set(2, cols - 2, OPP, TURTLE);
    }
  } else {
    const int mid = rows / 2;
    set(mid, 0, SELF, LEADER);
    if (cols >= 4) set(mid, 1, SELF, TURTLE);
    set(mid - 1, 0, SELF, DOLPHIN);
    set(mid + 1, 0, SELF, WHALE);
    set(mid - 2, 0, SELF, WHALE);
    set(mid + 2, 0, SELF, DOLPHIN);
    set(mid, cols - 1, OPP, LEADER);
    if (cols >= 4) set(mid, cols - 2, OPP, TURTLE);
    set(mid - 1, cols - 1, OPP, WHALE);
    set(mid + 1, cols - 1, OPP, DOLPHIN);
    set(mid - 2, cols - 1, OPP, DOLPHIN);
    set(mid + 2, cols - 1, OPP, WHALE);
  }
  return p;
}

char pieceLetter(Piece p) {
  static const char L[] = " LWDTG";
  char c = L[pieceType(p)];
  return pieceSide(p) == SELF ? c : char(c - 'A' + 'a');
}

std::string pieceName(PieceType t) {
  switch (t) {
    case LEADER: return "リーダー";
    case WHALE: return "クジラ";
    case DOLPHIN: return "イルカ";
    case TURTLE: return "カメ";
    case GOLDEN: return "金カメ";
    default: return "?";
  }
}

static PieceType typeFromLetter(char c) {
  switch (toupper((unsigned char)c)) {
    case 'L': return LEADER;
    case 'W': return WHALE;
    case 'D': return DOLPHIN;
    case 'T': return TURTLE;
    case 'G': return GOLDEN;
    default: return NO_TYPE;
  }
}

std::string Position::toString() const {
  std::ostringstream o;
  o << g->cols << 'x' << g->rows << ' ';
  for (int r = 0; r < g->rows; r++) {
    if (r) o << '/';
    for (int c = 0; c < g->cols; c++) {
      Piece p = board[g->sq(r, c)];
      o << (p ? pieceLetter(p) : '.');
    }
  }
  o << ' ';
  std::string h;
  for (int s = 0; s < 2; s++)
    for (int i = 0; i < NUM_HAND_TYPES; i++)
      for (int k = 0; k < hand[s][i]; k++) h += pieceLetter(makePiece(Side(s), handType(i)));
  o << (h.empty() ? "-" : h) << ' ' << (stm == SELF ? 'S' : 'O');
  return o.str();
}

Position Position::fromString(const std::string& str, TryRule tr) {
  std::istringstream in(str);
  std::string dims, boardStr, handStr = "-", sideStr = "S";
  if (!(in >> dims >> boardStr)) throw std::invalid_argument("position string: missing fields");
  in >> handStr >> sideStr;
  size_t x = dims.find_first_of("xX");
  if (x == std::string::npos) throw std::invalid_argument("position string: bad size field");
  int cols = std::stoi(dims.substr(0, x)), rows = std::stoi(dims.substr(x + 1));
  const Geometry& geo = Geometry::get(cols, rows, tr);
  Position p(geo);
  int r = 0, c = 0;
  for (size_t i = 0; i < boardStr.size(); i++) {
    char ch = boardStr[i];
    if (ch == '/') {
      if (c != cols) throw std::invalid_argument("position string: row length mismatch");
      r++;
      c = 0;
      continue;
    }
    if (isdigit((unsigned char)ch)) {
      c += ch - '0';
      continue;
    }
    if (r >= rows || c >= cols) throw std::invalid_argument("position string: too many squares");
    if (ch != '.' && ch != '-') {
      PieceType t = typeFromLetter(ch);
      if (t == NO_TYPE) throw std::invalid_argument("position string: bad piece letter");
      Side s = isupper((unsigned char)ch) ? SELF : OPP;
      if (t == LEADER && p.leaderSq[s] >= 0) throw std::invalid_argument("position string: two leaders");
      p.put(geo.sq(r, c), makePiece(s, t));
    }
    c++;
  }
  if (r != rows - 1 || c != cols) throw std::invalid_argument("position string: wrong number of rows/cols");
  if (handStr != "-") {
    int cnt[2][NUM_HAND_TYPES] = {};
    for (char ch : handStr) {
      PieceType t = typeFromLetter(ch);
      if (t == GOLDEN) t = TURTLE;
      if (t != WHALE && t != DOLPHIN && t != TURTLE) throw std::invalid_argument("position string: bad hand piece");
      cnt[isupper((unsigned char)ch) ? SELF : OPP][handIndex(t)]++;
    }
    for (int s = 0; s < 2; s++)
      for (int i = 0; i < NUM_HAND_TYPES; i++) p.setHand(Side(s), handType(i), cnt[s][i]);
  }
  if (sideStr == "O" || sideStr == "o" || sideStr == "G" || sideStr == "g" || sideStr == "w")
    p.setSideToMove(OPP);
  else if (!(sideStr == "S" || sideStr == "s" || sideStr == "b"))
    throw std::invalid_argument("position string: bad side to move");
  return p;
}

// ---------------------------------------------------------------------------
// Attacks & move generation
// ---------------------------------------------------------------------------
Bitboard Position::attackersOf(int sq, Side by) const {
  // A piece of side `by` on x attacks sq iff x is reached from sq by the mirrored
  // (other side's) pattern of the same type.
  const Side o = other(by);
  Bitboard r = 0;
  for (int t = 1; t < NUM_TYPES; t++)
    if (typeBB[by][t]) r |= g->attacks[o][t][sq] & typeBB[by][t];
  return r;
}

Bitboard Position::attackMap(Side by) const {
  Bitboard r = 0, b = occ[by];
  while (b) {
    int s = popLsb(b);
    r |= g->attacks[by][pieceType(board[s])][s];
  }
  return r;
}

int Position::generate(Move* out) const {
  int n = 0;
  const Side us = stm;
  const Bitboard own = occ[us];
  Bitboard b = own;
  while (b) {
    int s = popLsb(b);
    PieceType t = pieceType(board[s]);
    Bitboard tg = g->attacks[us][t][s] & ~own;
    while (tg) {
      int to = popLsb(tg);
      bool promo = (t == TURTLE) && (g->zone[us] & bit(to));
      out[n++] = Move::board(s, to, t, pieceType(board[to]), promo);
    }
  }
  const Bitboard empty = g->all & ~(occ[0] | occ[1]);
  for (int i = 0; i < NUM_HAND_TYPES; i++) {
    if (!hand[us][i]) continue;
    Bitboard e = empty;
    while (e) out[n++] = Move::drop(popLsb(e), handType(i));
  }
  return n;
}

int Position::generateCaptures(Move* out) const {
  int n = 0;
  const Side us = stm;
  Bitboard b = occ[us];
  while (b) {
    int s = popLsb(b);
    PieceType t = pieceType(board[s]);
    Bitboard tg = g->attacks[us][t][s] & ~occ[us];
    if (t != TURTLE) tg &= occ[other(us)];
    else tg &= occ[other(us)] | g->zone[us];
    while (tg) {
      int to = popLsb(tg);
      bool promo = (t == TURTLE) && (g->zone[us] & bit(to));
      out[n++] = Move::board(s, to, t, pieceType(board[to]), promo);
    }
  }
  return n;
}

std::vector<Move> Position::legalMoves() const {
  Move buf[MAX_MOVES];
  int n = generate(buf);
  return std::vector<Move>(buf, buf + n);
}

bool Position::complete(Move& m) const {
  if (m.to >= g->n) return false;
  if (m.isDrop()) {
    int i = handIndex(m.pieceType());
    if (i < 0 || i >= NUM_HAND_TYPES || !hand[stm][i] || board[m.to]) return false;
    m.flags = 0;
    return true;
  }
  if (m.from >= g->n) return false;
  Piece p = board[m.from];
  if (!p || pieceSide(p) != stm) return false;
  PieceType t = pieceType(p);
  if (!(g->attacks[stm][t][m.from] & bit(m.to))) return false;
  if (board[m.to] && pieceSide(board[m.to]) == stm) return false;
  m = Move::board(m.from, m.to, t, pieceType(board[m.to]), t == TURTLE && (g->zone[stm] & bit(m.to)));
  return true;
}

bool Position::isLegal(const Move& m) const {
  Move c = m;
  return complete(c) && c == m;
}

Outcome Position::play(const Move& m) {
  const Side us = stm, them = other(us);
  Outcome out = Outcome::None;
  if (m.isDrop()) {
    int i = handIndex(m.pieceType());
    key ^= zobrist::hand[us][i][hand[us][i]];
    hand[us][i]--;
    key ^= zobrist::hand[us][i][hand[us][i]];
    put(m.to, makePiece(us, m.pieceType()));
  } else {
    Piece mover = board[m.from];
    Piece cap = board[m.to];
    remove(m.from);
    if (cap) {
      remove(m.to);
      PieceType ct = pieceType(cap);
      if (ct == LEADER) {
        out = Outcome::LeaderCaptured;
      } else {
        int i = handIndex(demote(ct));
        key ^= zobrist::hand[us][i][hand[us][i]];
        hand[us][i]++;
        key ^= zobrist::hand[us][i][hand[us][i]];
      }
    }
    PieceType nt = pieceType(mover);
    if (nt == TURTLE && (g->zone[us] & bit(m.to))) nt = GOLDEN;
    put(m.to, makePiece(us, nt));
  }
  if (out == Outcome::None && leaderSq[us] >= 0 && (g->zone[us] & bit(leaderSq[us]))) {
    bool leaderMoved = !m.isDrop() && m.to == leaderSq[us];
    if ((g->tryRule == TryRule::AnyMove || leaderMoved) && !attacked(leaderSq[us], them)) out = Outcome::Try;
  }
  stm = them;
  key ^= zobrist::side;
  return out;
}

bool Position::findImmediateWin(Side side, Move* win) const {
  const Side them = other(side);
  // 1. capture the enemy Leader.
  if (leaderSq[them] >= 0) {
    Bitboard a = attackersOf(leaderSq[them], side);
    if (a) {
      if (win) {
        int from = popLsb(a);
        PieceType t = pieceType(board[from]);
        *win = Move::board(from, leaderSq[them], t, LEADER, t == TURTLE && (g->zone[side] & bit(leaderSq[them])));
      }
      return true;
    }
  }
  const int ls = leaderSq[side];
  if (ls < 0) return false;
  Position tmp = *this;
  if (tmp.stm != side) tmp.setSideToMove(side);
  const bool inZone = g->zone[side] & bit(ls);
  if (inZone && g->tryRule == TryRule::AnyMove) {
    // Any move that leaves the Leader on the back rank unattacked wins.
    Move buf[MAX_MOVES];
    int n = tmp.generate(buf);
    for (int i = 0; i < n; i++) {
      Position c = tmp;
      if (c.play(buf[i]) != Outcome::None) {
        if (win) *win = buf[i];
        return true;
      }
    }
    return false;
  }
  // 2. Leader steps onto an unattacked square of the enemy back rank.
  Bitboard tg = g->attacks[side][LEADER][ls] & g->zone[side] & ~occ[side];
  while (tg) {
    int to = popLsb(tg);
    Move m = Move::board(ls, to, LEADER, pieceType(board[to]), false);
    Position c = tmp;
    if (c.play(m) != Outcome::None) {
      if (win) *win = m;
      return true;
    }
  }
  return false;
}

bool Position::valid(std::string* why) const {
  auto fail = [&](const char* w) {
    if (why) *why = w;
    return false;
  };
  if (!g) return fail("no geometry");
  if (leaderSq[SELF] < 0 || leaderSq[OPP] < 0) return fail("each side needs exactly one leader");
  for (int s = 0; s < 2; s++)
    if (popcount(typeBB[s][LEADER]) != 1) return fail("each side needs exactly one leader");
  if (key != computeKey()) return fail("hash mismatch");
  return true;
}

Position Position::rotated() const {
  Position p(*g);
  for (int s = 0; s < g->n; s++)
    if (board[s]) p.put(g->rotate[s], makePiece(other(pieceSide(board[s])), pieceType(board[s])));
  for (int side = 0; side < 2; side++)
    for (int i = 0; i < NUM_HAND_TYPES; i++) p.setHand(other(Side(side)), handType(i), hand[side][i]);
  p.setSideToMove(other(stm));
  return p;
}

Position Position::mirrored() const {
  Position p(*g);
  for (int s = 0; s < g->n; s++)
    if (board[s]) p.put(g->mirror[s], board[s]);
  for (int side = 0; side < 2; side++)
    for (int i = 0; i < NUM_HAND_TYPES; i++) p.setHand(Side(side), handType(i), hand[side][i]);
  p.setSideToMove(stm);
  return p;
}

bool Position::operator==(const Position& o) const {
  if (g->cols != o.g->cols || g->rows != o.g->rows || stm != o.stm) return false;
  for (int s = 0; s < g->n; s++)
    if (board[s] != o.board[s]) return false;
  for (int side = 0; side < 2; side++)
    for (int i = 0; i < NUM_HAND_TYPES; i++)
      if (hand[side][i] != o.hand[side][i]) return false;
  return true;
}

std::string Position::moveToString(const Move& m) const {
  if (m.isDrop()) return std::string(1, "?LWDTG"[m.type]) + "*" + g->squareName(m.to);
  return g->squareName(m.from) + g->squareName(m.to) + (m.promotes() ? "+" : "");
}

std::string Position::moveToJapanese(const Move& m) const {
  int r = g->rowOf(m.to), c = g->colOf(m.to);
  std::string s = std::to_string(c + 1) + (r < 10 ? ROW_KANJI[r] : std::to_string(r + 1)) + pieceName(m.pieceType());
  if (m.isDrop()) s += "打";
  else if (m.promotes()) s += "成";
  return s;
}

Move Position::parseMove(const std::string& in) const {
  std::string s = in;
  while (!s.empty() && (s.back() == '+' || isspace((unsigned char)s.back()))) s.pop_back();
  Move m;
  size_t star = s.find('*');
  if (star != std::string::npos) {
    if (star != 1) return Move();
    PieceType t = typeFromLetter(s[0]);
    int to = g->parseSquare(s.substr(2));
    if (t == NO_TYPE || to < 0) return Move();
    m = Move::drop(to, t);
  } else {
    // split into two squares: digits+letter, digits+letter
    size_t i = 0;
    while (i < s.size() && isdigit((unsigned char)s[i])) i++;
    if (i == 0 || i >= s.size()) return Move();
    int from = g->parseSquare(s.substr(0, i + 1));
    int to = g->parseSquare(s.substr(i + 1));
    if (from < 0 || to < 0) return Move();
    m.from = uint8_t(from);
    m.to = uint8_t(to);
  }
  if (!complete(m)) return Move();
  return m;
}

std::string Position::pretty() const {
  std::ostringstream o;
  o << "    ";
  for (int c = 0; c < g->cols; c++) o << ' ' << (c + 1) << ' ';
  o << '\n';
  for (int r = 0; r < g->rows; r++) {
    o << "  " << char('a' + r) << ' ';
    for (int c = 0; c < g->cols; c++) {
      Piece p = board[g->sq(r, c)];
      o << ' ' << (p ? pieceLetter(p) : '.') << ' ';
    }
    o << '\n';
  }
  auto h = [&](Side s) {
    std::string out;
    for (int i = 0; i < NUM_HAND_TYPES; i++)
      for (int k = 0; k < hand[s][i]; k++) out += pieceLetter(makePiece(s, handType(i)));
    return out.empty() ? std::string("-") : out;
  };
  o << "  hand SELF: " << h(SELF) << "   hand OPP: " << h(OPP) << "\n";
  o << "  to move: " << (stm == SELF ? "SELF (先手, moves toward higher columns)" : "OPP (後手)") << '\n';
  return o.str();
}

// ---------------------------------------------------------------------------
// Game
// ---------------------------------------------------------------------------
Game::Game(const Position& start, GameRules rules) : rules_(rules), pos_(start) {
  keys_.push_back(pos_.key);
  Move dummy[MAX_MOVES];
  if (!pos_.hasLeader(SELF) || !pos_.hasLeader(OPP)) {
    result_ = pos_.hasLeader(SELF) ? GameResult::SelfWins : GameResult::OppWins;
    reason_ = EndReason::LeaderCaptured;
  } else if (pos_.generate(dummy) == 0) {
    result_ = pos_.stm == SELF ? GameResult::OppWins : GameResult::SelfWins;
    reason_ = EndReason::NoMoves;
  }
}

int Game::repetitionCount() const {
  return int(std::count(keys_.begin(), keys_.end(), keys_.back()));
}

void Game::updateResult(Outcome o, Side mover) {
  if (o != Outcome::None) {
    result_ = mover == SELF ? GameResult::SelfWins : GameResult::OppWins;
    reason_ = o == Outcome::LeaderCaptured ? EndReason::LeaderCaptured : EndReason::Try;
    return;
  }
  if (rules_.repetitionDraw > 0 && repetitionCount() >= rules_.repetitionDraw) {
    result_ = GameResult::Draw;
    reason_ = EndReason::Repetition;
    return;
  }
  Move dummy[MAX_MOVES];
  if (pos_.generate(dummy) == 0) {
    result_ = pos_.stm == SELF ? GameResult::OppWins : GameResult::SelfWins;
    reason_ = EndReason::NoMoves;
    return;
  }
  if (rules_.maxPlies > 0 && ply() >= rules_.maxPlies) {
    result_ = GameResult::Draw;
    reason_ = EndReason::MaxPlies;
  }
}

bool Game::play(const Move& m) {
  if (over() || !pos_.isLegal(m)) return false;
  stack_.push_back(pos_);
  Side mover = pos_.stm;
  Outcome o = pos_.play(m);
  moves_.push_back(m);
  keys_.push_back(pos_.key);
  updateResult(o, mover);
  return true;
}

bool Game::undo() {
  if (stack_.empty()) return false;
  pos_ = stack_.back();
  stack_.pop_back();
  moves_.pop_back();
  keys_.pop_back();
  result_ = GameResult::Ongoing;
  reason_ = EndReason::None;
  return true;
}

}  // namespace pk
