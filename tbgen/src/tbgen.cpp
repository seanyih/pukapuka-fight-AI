#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "pukapuka/tbgen_io.hpp"

#ifdef PK_HAVE_OPENMP
#include <omp.h>
#endif

namespace pk::tbgen {

bool buildTables(Tables& T, int cols, int rows, int whales, int dolphins, int turtles, bool mirror) {
  if (cols * rows > MAXN || cols < 2 || rows < 1) return false;
  T = Tables();
  const Geometry& g = Geometry::get(cols, rows, TryRule::LeaderMove);
  T.cols = cols;
  T.rows = rows;
  T.n = g.n;
  T.mirror = (mirror && rows % 2 == 0) ? 1 : 0;
  T.count[0] = whales;
  T.count[1] = dolphins;
  T.count[2] = turtles;
  T.all = uint16_t((1u << T.n) - 1);
  for (int s = 0; s < 2; s++) {
    T.zone[s] = uint16_t(g.zone[s]);
    for (int t = 0; t < 6; t++)
      for (int q = 0; q < T.n; q++) T.att[s][t][q] = uint16_t(g.attacks[s][t][q]);
  }
  for (int q = 0; q < T.n; q++) {
    T.rot[q] = uint8_t(g.rotate[q]);
    T.mir[q] = uint8_t(g.mirror[q]);
  }
  for (int a = 0; a <= MAXN; a++) {
    T.binom[a][0] = 1;
    for (int b = 1; b <= MAXN; b++) T.binom[a][b] = a == 0 ? 0 : T.binom[a - 1][b - 1] + T.binom[a - 1][b];
  }
  // (in hand SELF, in hand OPP) pairs.  One enumeration (hs-major, up to the largest count)
  // is shared by all kinds; impossible pairs of smaller kinds give empty cohorts.
  const int cmax = std::max({T.count[0], T.count[1], T.count[2]});
  if (cmax > MAXN) return false;
  std::vector<std::pair<int, int>> enumPairs;
  for (int hs = 0; hs <= cmax; hs++)
    for (int ho = 0; ho + hs <= cmax; ho++) {
      T.pairCode[hs][ho] = uint8_t(enumPairs.size());
      enumPairs.push_back({hs, ho});
    }
  std::vector<std::pair<int, int>> pairs[KINDS];
  for (int k = 0; k < KINDS; k++) {
    pairs[k] = T.count[k] ? enumPairs : std::vector<std::pair<int, int>>{{0, 0}};  // (0,0) has code 0
    T.npairs[k] = int(pairs[k].size());
  }
  T.cohortMult[0] = 1;
  T.cohortMult[1] = T.npairs[0];
  T.cohortMult[2] = T.npairs[0] * T.npairs[1];
  T.ncohorts = T.npairs[0] * T.npairs[1] * T.npairs[2];
  if (T.ncohorts > MAX_COHORTS) return false;
  uint64_t off = 0;
  for (int c = 0; c < T.ncohorts; c++) {
    T.cohortOffset[c] = off;
    int rest = c;
    uint64_t size = 1;
    int f = T.n - 2;
    for (int k = 0; k < KINDS; k++) {
      int code = rest % T.npairs[k];
      rest /= T.npairs[k];
      int hs = pairs[k][code].first, ho = pairs[k][code].second;
      int b = T.count[k] - hs - ho;
      T.cohortHS[c][k] = uint8_t(hs);
      T.cohortHO[c][k] = uint8_t(ho);
      T.cohortB[c][k] = uint8_t(std::max(0, b));
      if (b < 0 || b > f) {
        size = 0;
        continue;
      }
      size *= T.binom[f][b];
      for (int i = 0; i < b; i++) size *= uint64_t(T.states[k]);
      f -= b;
    }
    off += size;
  }
  T.cohortOffset[T.ncohorts] = off;
  T.blockSize = off;
  T.selfLeaderSquares = T.mirror ? uint64_t(T.n / 2) : uint64_t(T.n);
  T.total = T.selfLeaderSquares * uint64_t(T.n - 1) * T.blockSize;
  return true;
}

bool parseMaterial(const std::string& s, int& w, int& d, int& t) {
  w = d = t = 0;
  size_t i = 0;
  while (i < s.size()) {
    char c = char(toupper((unsigned char)s[i++]));
    int n = 0;
    bool digit = false;
    while (i < s.size() && isdigit((unsigned char)s[i])) {
      n = n * 10 + (s[i++] - '0');
      digit = true;
    }
    if (!digit) n = 1;
    if (c == 'W') w += n;
    else if (c == 'D') d += n;
    else if (c == 'T') t += n;
    else return false;
  }
  return true;
}

std::string materialName(const Tables& T) {
  std::string s;
  if (T.count[0]) s += "W" + std::to_string(T.count[0]);
  if (T.count[1]) s += "D" + std::to_string(T.count[1]);
  if (T.count[2]) s += "T" + std::to_string(T.count[2]);
  return s.empty() ? "none" : s;
}

// ---------------------------------------------------------------------------
// CPU solver
// ---------------------------------------------------------------------------
int solveCpu(const Tables& T, std::vector<int8_t>& values, int threads, const Logger& log) {
  values.assign(T.total, 0);
  const uint64_t words = (T.total + 31) / 32;
  std::vector<uint32_t> fresh(words);
#ifdef PK_HAVE_OPENMP
  if (threads <= 0) threads = omp_get_max_threads();
#else
  threads = 1;
#endif
  const int8_t* V = values.data();
  auto status = [V](uint64_t i) { return V[i] > 0 ? ST_WIN : V[i] < 0 ? ST_LOSS : ST_UNKNOWN; };
  auto t0 = std::chrono::steady_clock::now();
  int round = 1;
  for (;; round++) {
    uint64_t newInRound = 0;
    for (int phase = 0; phase < 2; phase++) {
      const bool winPhase = phase == 0;
      uint64_t found = 0;
#ifdef PK_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 4096) reduction(+ : found) num_threads(threads)
#endif
      for (int64_t w = 0; w < int64_t(words); w++) {
        uint32_t bits = 0;
        const uint64_t base = uint64_t(w) * 32;
        for (int j = 0; j < 32; j++) {
          const uint64_t idx = base + j;
          if (idx >= T.total) break;
          if (V[idx] != 0) continue;
          if (decide(T, idx, winPhase, round, status)) bits |= 1u << j;
        }
        fresh[w] = bits;
        found += uint64_t(popc16(bits));
      }
      if (found) {
        // beyond 127 rounds the stored distance saturates (win/draw/loss stay exact)
        const int r = std::min(round, 127);
        applyFresh(values, fresh.data(), words, int8_t(winPhase ? r : -r));
      }
      newInRound += found;
      if (log) {
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        char buf[160];
        std::snprintf(buf, sizeof buf, "round %3d %-4s: %14llu new  (%.0f s)", round, winPhase ? "win" : "loss",
                      (unsigned long long)found, s);
        log(buf);
      }
    }
    if (!newInRound) break;
  }
  return round - 1;
}

void applyFresh(std::vector<int8_t>& values, const uint32_t* fresh, uint64_t words, int8_t val, uint64_t firstWord) {
  int8_t* v = values.data() + firstWord * 32;
#ifdef PK_HAVE_OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t w = 0; w < int64_t(words); w++)
    for (uint32_t b = fresh[w]; b; b &= b - 1) v[uint64_t(w) * 32 + ctz16(b)] = val;
}

#ifndef PK_HAVE_CUDA
int solveCuda(const Tables&, std::vector<int8_t>&, int, const Logger&) { return -1; }
bool cudaAvailable() { return false; }
#endif

bool writeTable(const std::string& path, const Tables& T, const std::vector<int8_t>& values, int maxRound, std::string* err) {
  FileHeader h;
  std::memset(&h, 0, sizeof h);
  std::memcpy(h.magic, "PKTB4\0\0\0", 8);
  h.version = 1;
  h.cols = uint32_t(T.cols);
  h.rows = uint32_t(T.rows);
  h.mirror = uint32_t(T.mirror);
  for (int k = 0; k < KINDS; k++) h.count[k] = uint32_t(T.count[k]);
  h.tryRule = 1;
  h.maxRound = uint32_t(maxRound);
  h.total = T.total;
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    if (err) *err = "cannot open " + path;
    return false;
  }
  f.write(reinterpret_cast<const char*>(&h), sizeof h);
  const size_t chunk = size_t(1) << 26;
  for (size_t off = 0; off < values.size(); off += chunk)
    f.write(reinterpret_cast<const char*>(values.data() + off), std::streamsize(std::min(chunk, values.size() - off)));
  if (!f) {
    if (err) *err = "write failed: " + path;
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// positions
// ---------------------------------------------------------------------------
bool covers(const Tables& T, const Position& p) {
  if (p.g->cols != T.cols || p.g->rows != T.rows || p.g->tryRule != TryRule::LeaderMove) return false;
  if (!p.hasLeader(SELF) || !p.hasLeader(OPP)) return false;
  int c[KINDS] = {0, 0, 0};
  for (int s = 0; s < 2; s++) {
    if (popcount(p.typeBB[s][LEADER]) != 1) return false;
    c[0] += popcount(p.typeBB[s][WHALE]) + p.hand[s][0];
    c[1] += popcount(p.typeBB[s][DOLPHIN]) + p.hand[s][1];
    c[2] += popcount(p.typeBB[s][TURTLE]) + popcount(p.typeBB[s][GOLDEN]) + p.hand[s][2];
  }
  return c[0] == T.count[0] && c[1] == T.count[1] && c[2] == T.count[2];
}

Position toPosition(const Tables& T, const State& s) {
  Position p(Geometry::get(T.cols, T.rows, TryRule::LeaderMove));
  for (int q = 0; q < T.n; q++)
    if (s.sq[q]) p.put(q, s.sq[q]);
  for (int side = 0; side < 2; side++)
    for (int k = 0; k < KINDS; k++) p.setHand(Side(side), handType(k), s.hand[side][k]);
  return p;
}

void materialOf(const Position& p, int& w, int& d, int& t) {
  w = d = t = 0;
  for (int s = 0; s < 2; s++) {
    w += popcount(p.typeBB[s][WHALE]) + p.hand[s][0];
    d += popcount(p.typeBB[s][DOLPHIN]) + p.hand[s][1];
    t += popcount(p.typeBB[s][TURTLE]) + popcount(p.typeBB[s][GOLDEN]) + p.hand[s][2];
  }
}

uint64_t indexOf(const Tables& T, const Position& pos) {
  const Position p = pos.stm == SELF ? pos : pos.rotated();
  State s;
  std::memset(&s, 0, sizeof s);
  for (int q = 0; q < T.n; q++) s.sq[q] = p.board[q];
  for (int side = 0; side < 2; side++)
    for (int k = 0; k < KINDS; k++) s.hand[side][k] = p.hand[side][k];
  if (T.mirror && p.leaderSq[SELF] >= T.n / 2) {
    State m = s;
    for (int q = 0; q < T.n; q++) m.sq[T.mir[q]] = s.sq[q];
    s = m;
  }
  return rank(T, s);
}

}  // namespace pk::tbgen

namespace pk {

bool GenericTablebase::load(const std::string& path, std::string* err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    if (err) *err = "cannot open " + path;
    return false;
  }
  tbgen::FileHeader h;
  f.read(reinterpret_cast<char*>(&h), sizeof h);
  if (!f || std::memcmp(h.magic, "PKTB4", 5) != 0 || h.version != 1) {
    if (err) *err = path + " is not a pukapuka generic tablebase (*.pktb)";
    return false;
  }
  tbgen::Tables T;
  if (!tbgen::buildTables(T, int(h.cols), int(h.rows), int(h.count[0]), int(h.count[1]), int(h.count[2]), h.mirror != 0) ||
      T.total != h.total || uint32_t(T.mirror) != h.mirror) {
    if (err) *err = path + ": header does not match this build's index layout";
    return false;
  }
  std::vector<int8_t> v(h.total);
  const size_t chunk = size_t(1) << 26;
  for (size_t off = 0; off < v.size() && f; off += chunk)
    f.read(reinterpret_cast<char*>(v.data() + off), std::streamsize(std::min(chunk, v.size() - off)));
  if (!f) {
    if (err) *err = path + " is truncated";
    return false;
  }
  T_ = T;
  values_.swap(v);
  return true;
}

std::optional<TbValue> GenericTablebase::probe(const Position& p) const {
  if (!covers(p)) return std::nullopt;
  return tbgen::toTbValue(values_[tbgen::indexOf(T_, p)]);
}

std::vector<TbMoveInfo> GenericTablebase::analyze(const Position& p, bool replyStats) const {
  if (!covers(p)) return {};
  return analyzeByProbe(*this, p, replyStats);
}

}  // namespace pk
