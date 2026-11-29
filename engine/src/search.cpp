#include "pukapuka/search.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>

namespace pk {

namespace {
int64_t nowMs() {
  using namespace std::chrono;
  return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}
constexpr int VAL[NUM_TYPES] = {0, 10000, 330, 360, 110, 450};
constexpr int MAX_PLY = 120;

inline int scoreToTT(int s, int ply) {
  if (s >= SCORE_MATE_BOUND) return s + ply;
  if (s <= -SCORE_MATE_BOUND) return s - ply;
  return s;
}
inline int scoreFromTT(int s, int ply) {
  if (s >= SCORE_MATE_BOUND) return s - ply;
  if (s <= -SCORE_MATE_BOUND) return s + ply;
  return s;
}
inline int historyIndex(const Move& m) { return m.isDrop() ? 64 + m.type : m.from; }
}  // namespace

Searcher::Searcher(size_t ttMegabytes) {
  size_t n = std::max<size_t>(1, ttMegabytes) * 1024 * 1024 / sizeof(TTEntry);
  size_t p = 1;
  while (p * 2 <= n) p *= 2;
  tt_.resize(p);
  ttMask_ = p - 1;
  clearTT();
}

void Searcher::setWeights(const EvalWeights& w) { weights_ = w; }

void Searcher::clearTT() {
  std::memset(static_cast<void*>(tt_.data()), 0, tt_.size() * sizeof(TTEntry));
  std::memset(history_, 0, sizeof history_);
}

Searcher::TTEntry* Searcher::probe(uint64_t key, bool& found) {
  TTEntry* e = &tt_[key & ttMask_];
  found = e->key == key;
  return e;
}

void Searcher::store(uint64_t key, int depth, int score, Bound b, Move m, int ply) {
  TTEntry* e = &tt_[key & ttMask_];
  const bool same = e->key == key;
  const uint8_t oldGen = e->boundGen >> 2;
  if (!same && oldGen == (gen_ & 63) && e->depth > depth + 2 && Bound(e->boundGen & 3) != Bound::None) return;
  if (same && b == Bound::None) {  // keep the old score, refresh the move only
    if (!m.isNull()) e->move = m.pack();
    return;
  }
  e->key = key;
  e->move = m.isNull() && same ? e->move : m.pack();
  e->score = int16_t(scoreToTT(score, ply));
  e->depth = int8_t(std::max(-1, std::min(depth, 120)));
  e->boundGen = uint8_t(int(b) | ((gen_ & 63) << 2));
}

bool Searcher::isRepetition(uint64_t key) const {
  // path_.back() is the current node; compare with earlier positions with the same side to move
  for (int i = int(path_.size()) - 3; i >= 0; i -= 2)
    if (path_[i] == key) return true;
  return false;
}

bool Searcher::timeUp() {
  if (stop_) return true;
  if (limits_.maxNodes && nodes_ >= limits_.maxNodes) return true;
  if (limits_.timeMs > 0 && nowMs() - startMs_ >= limits_.timeMs) return true;
  return false;
}

void Searcher::updatePV(int ply, Move m) {
  pv_[ply][ply] = m;
  int len = std::max(pvLen_[ply + 1], ply + 1);
  for (int j = ply + 1; j < len; j++) pv_[ply][j] = pv_[ply + 1][j];
  pvLen_[ply] = len;
}

int Searcher::orderMoves(const Position& pos, Move* moves, int n, Move ttMove, int ply, int* scores) {
  for (int i = 0; i < n; i++) {
    const Move& m = moves[i];
    int s;
    if (!ttMove.isNull() && m == ttMove) s = 10000000;
    else if (m.captured() == LEADER) s = 9000000;
    else if (m.captured()) s = 1000000 + VAL[m.captured()] * 16 - VAL[m.type] / 16;
    else if (m.promotes()) s = 900000;
    else if (ply < 128 && m == killers_[ply][0]) s = 800000;
    else if (ply < 128 && m == killers_[ply][1]) s = 790000;
    else s = history_[pos.stm][historyIndex(m)][m.to];
    scores[i] = s;
  }
  return n;
}

static inline void pickNext(Move* moves, int* scores, int i, int n) {
  int b = i;
  for (int j = i + 1; j < n; j++)
    if (scores[j] > scores[b]) b = j;
  if (b != i) {
    std::swap(moves[i], moves[b]);
    std::swap(scores[i], scores[b]);
  }
}

int Searcher::qsearch(Position& pos, int alpha, int beta, int ply, int qply) {
  pvLen_[ply] = ply;
  if ((++nodes_ & 1023) == 0 && timeUp()) aborted_ = true;
  if (aborted_) return 0;
  if (ply > seldepth_) seldepth_ = ply;
  Move win;
  if (pos.hasImmediateWin(&win)) {
    pv_[ply][ply] = win;
    pvLen_[ply] = ply + 1;
    return SCORE_MATE - (ply + 1);
  }
  if (ply >= MAX_PLY - 1) return evalPos(pos);
  const bool threatened = pos.threatened();
  Move moves[MAX_MOVES];
  int scores[MAX_MOVES];
  int n, best = -SCORE_INF;
  if (threatened) {
    if (qply >= 6) return evalPos(pos);
    n = pos.generate(moves);
    if (n == 0) return -(SCORE_MATE - ply);
  } else {
    best = evalPos(pos);
    if (best >= beta) return best;
    if (best > alpha) alpha = best;
    n = pos.generateCaptures(moves);
  }
  for (int i = 0; i < n; i++)
    scores[i] = moves[i].captured() ? VAL[moves[i].captured()] * 16 - VAL[moves[i].type] / 16 : (moves[i].promotes() ? 100 : 0);
  for (int i = 0; i < n; i++) {
    pickNext(moves, scores, i, n);
    Position c = pos;
    int score;
    if (c.play(moves[i]) != Outcome::None) {
      score = SCORE_MATE - (ply + 1);
      pvLen_[ply + 1] = ply + 1;
    } else {
      score = -qsearch(c, -beta, -alpha, ply + 1, qply + 1);
    }
    if (aborted_) return 0;
    if (score > best) {
      best = score;
      if (score > alpha) {
        alpha = score;
        updatePV(ply, moves[i]);
        if (alpha >= beta) break;
      }
    }
  }
  return best;
}

int Searcher::negamax(Position& pos, int depth, int alpha, int beta, int ply, bool pvNode, bool& rep) {
  rep = false;
  pvLen_[ply] = ply;
  if ((++nodes_ & 1023) == 0 && timeUp()) aborted_ = true;
  if (aborted_) return 0;
  if (ply > seldepth_) seldepth_ = ply;
  Move win;
  if (pos.hasImmediateWin(&win)) {
    pv_[ply][ply] = win;
    pvLen_[ply] = ply + 1;
    return SCORE_MATE - (ply + 1);
  }
  if (isRepetition(pos.key)) {
    rep = true;
    return pos.stm == rootSide_ ? limits_.drawScore : -limits_.drawScore;
  }
  if (depth <= 0 || ply >= MAX_PLY - 1) return qsearch(pos, alpha, beta, ply, 0);

  bool found;
  TTEntry* e = probe(pos.key, found);
  Move ttMove;
  if (found) {
    ttMove = Move::unpack(e->move);
    if (!ttMove.isNull() && !pos.isLegal(ttMove)) ttMove = Move();
    Bound b = Bound(e->boundGen & 3);
    if (!pvNode && b != Bound::None && e->depth >= depth) {
      int s = scoreFromTT(e->score, ply);
      if (b == Bound::Exact || (b == Bound::Lower && s >= beta) || (b == Bound::Upper && s <= alpha)) return s;
    }
  }

  const bool threatened = pos.threatened();
  const int ext = (threatened && ply < 2 * rootDepth_ + 4) ? 1 : 0;

  Move moves[MAX_MOVES];
  int scores[MAX_MOVES];
  int n = pos.generate(moves);
  if (n == 0) return -(SCORE_MATE - ply);
  orderMoves(pos, moves, n, ttMove, ply, scores);

  const int alphaOrig = alpha;
  int best = -SCORE_INF;
  Move bestMove;
  bool nodeRep = false;
  for (int i = 0; i < n; i++) {
    pickNext(moves, scores, i, n);
    const Move m = moves[i];
    Position c = pos;
    int score;
    bool childRep = false;
    if (c.play(m) != Outcome::None) {
      score = SCORE_MATE - (ply + 1);
      pvLen_[ply + 1] = ply + 1;
    } else {
      path_.push_back(c.key);
      const int newDepth = depth - 1 + ext;
      const bool quiet = !m.captured() && !m.promotes();
      const bool killer = m == killers_[ply][0] || m == killers_[ply][1];
      int r = 0;
      if (limits_.useLMR && depth >= 3 && i >= 3 && quiet && !threatened && !killer) r = (i >= 8 && depth >= 5) ? 2 : 1;
      if (i == 0) {
        score = -negamax(c, newDepth, -beta, -alpha, ply + 1, pvNode, childRep);
      } else {
        score = -negamax(c, newDepth - r, -alpha - 1, -alpha, ply + 1, false, childRep);
        if (!aborted_ && score > alpha && r) score = -negamax(c, newDepth, -alpha - 1, -alpha, ply + 1, false, childRep);
        if (!aborted_ && score > alpha && score < beta && pvNode)
          score = -negamax(c, newDepth, -beta, -alpha, ply + 1, true, childRep);
      }
      path_.pop_back();
    }
    if (aborted_) return 0;
    if (childRep && score >= best) nodeRep = true;
    if (score > best) {
      best = score;
      bestMove = m;
      if (score > alpha) {
        alpha = score;
        updatePV(ply, m);
        if (alpha >= beta) {
          if (!m.captured() && !m.promotes() && ply < 128) {
            if (killers_[ply][0] != m) {
              killers_[ply][1] = killers_[ply][0];
              killers_[ply][0] = m;
            }
            int& h = history_[pos.stm][historyIndex(m)][m.to];
            h += depth * depth;
            if (h > 400000) {
              for (auto& a : history_)
                for (auto& b : a)
                  for (auto& v : b) v /= 2;
            }
          }
          break;
        }
      }
    }
  }
  rep = nodeRep;
  if (!nodeRep) {
    Bound b = best >= beta ? Bound::Lower : (best > alphaOrig ? Bound::Exact : Bound::Upper);
    store(pos.key, depth, best, b, bestMove, ply);
  } else {
    store(pos.key, -1, 0, Bound::None, bestMove, ply);
  }
  return best;
}

SearchInfo Searcher::search(const Position& root, const std::vector<uint64_t>& history, const SearchLimits& limits,
                            InfoCallback onIteration) {
  limits_ = limits;
  stop_ = false;
  aborted_ = false;
  nodes_ = 0;
  startMs_ = nowMs();
  gen_++;
  std::memset(killers_, 0, sizeof killers_);
  for (auto& a : history_)
    for (auto& b : a)
      for (auto& v : b) v /= 4;
  path_ = history;
  if (path_.empty() || path_.back() != root.key) path_.push_back(root.key);
  rootSide_ = root.stm;

  SearchInfo info;
  Move moves[MAX_MOVES];
  int scores[MAX_MOVES];
  const int n = root.generate(moves);
  if (n == 0) return info;
  orderMoves(root, moves, n, Move(), 0, scores);
  std::vector<RootMove> rms;
  {
    std::vector<int> idx(n);
    for (int i = 0; i < n; i++) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    for (int i : idx) {
      RootMove rm;
      rm.move = moves[i];
      rms.push_back(rm);
    }
  }
  const int k = std::max(1, std::min(limits.multiPV, n));
  const int64_t limitMs = limits.timeMs;

  for (int depth = 1; depth <= std::max(1, limits.maxDepth); depth++) {
    rootDepth_ = depth;
    seldepth_ = 0;
    // depth 1 always completes so that there is a move to play
    if (depth == 1) limits_.timeMs = 0, limits_.maxNodes = 0;
    else limits_.timeMs = limitMs, limits_.maxNodes = limits.maxNodes;
    bool stopFlag = stop_;
    std::vector<int> exact;  // exact scores of this iteration, sorted descending
    std::vector<RootMove> cur = rms;
    for (auto& rm : cur) {
      Position c = root;
      int score;
      int alpha = int(exact.size()) >= k ? exact[k - 1] : -SCORE_INF;
      bool rep = false;
      if (c.play(rm.move) != Outcome::None) {
        score = SCORE_MATE - 1;
        rm.pv = {rm.move};
      } else {
        path_.push_back(c.key);
        if (alpha == -SCORE_INF) {
          score = -negamax(c, depth - 1, -SCORE_INF, SCORE_INF, 1, true, rep);
        } else {
          score = -negamax(c, depth - 1, -alpha - 1, -alpha, 1, false, rep);
          if (!aborted_ && score > alpha) score = -negamax(c, depth - 1, -SCORE_INF, -alpha, 1, true, rep);
        }
        path_.pop_back();
        if (aborted_) break;
        if (alpha == -SCORE_INF || score > alpha) {
          rm.pv.assign(1, rm.move);
          for (int j = 1; j < pvLen_[1]; j++) rm.pv.push_back(pv_[1][j]);
        }
      }
      rm.prevScore = rm.score;
      rm.score = score;
      if (alpha == -SCORE_INF || score > alpha) {
        rm.bound = Bound::Exact;
        exact.insert(std::upper_bound(exact.begin(), exact.end(), score, std::greater<int>()), score);
      } else {
        rm.bound = Bound::Upper;
      }
    }
    if (aborted_) {
      if (depth == 1) {}  // cannot happen (no limits at depth 1)
      break;
    }
    std::stable_sort(cur.begin(), cur.end(), [](const RootMove& a, const RootMove& b) {
      bool ea = a.bound == Bound::Exact, eb = b.bound == Bound::Exact;
      if (ea != eb) return ea;
      return a.score > b.score;
    });
    rms = cur;
    info.depth = depth;
    info.seldepth = seldepth_;
    info.nodes = nodes_;
    info.timeMs = nowMs() - startMs_;
    info.lines.clear();
    for (auto& rm : rms) info.lines.push_back(SearchLine{rm.move, rm.score, rm.bound, rm.pv});
    if (onIteration) onIteration(info);
    if (stopFlag || stop_) break;
    const int bestScore = rms[0].score;
    if (isMateScore(bestScore) && matePlies(bestScore) <= depth) break;
    if (n == 1 && depth >= 4) break;
    if (limitMs > 0 && nowMs() - startMs_ > limitMs * 55 / 100) break;
    if (limits.maxNodes && nodes_ >= limits.maxNodes) break;
  }
  info.aborted = aborted_;
  info.nodes = nodes_;
  info.timeMs = nowMs() - startMs_;
  return info;
}

SearchInfo searchPosition(const Position& p, const SearchLimits& limits, const std::vector<uint64_t>& history) {
  static thread_local Searcher s(32);
  return s.search(p, history, limits);
}

}  // namespace pk
