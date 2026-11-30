#include "pukapuka/mcts.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

#ifdef PK_HAVE_OPENMP
#include <omp.h>
#endif

#include "pukapuka/search.hpp"
#include "pukapuka/tablebase.hpp"

namespace pk {

struct BatchMcts::Node {
  uint32_t move = 0;
  float prior = 0;
  float W = 0;  // sum of values from the view of the player who moved INTO this node
  float M = 0;  // sum of estimated plies left from this node
  int N = 0;
  int first = -1;  // first child index, -1 = not expanded
  uint16_t nchild = 0;
  int8_t term = -1;  // -1 unknown, 0 not terminal, 1 terminal
  float termValue = 0;  // terminal value from this node's side-to-move view
};

struct BatchMcts::Slot {
  int id = 0;
  bool active = false;
  bool analysis = false;
  bool waiting = false;
  bool fullSearch = true;
  bool noiseApplied = false;
  Position pos;
  std::vector<uint64_t> keys;  // game history, keys.back() == pos.key
  std::vector<Node> nodes;
  int root = -1;
  int simsDone = 0;
  int simsTarget = 0;
  int ply = 0;
  // pending leaf
  std::vector<int> path;
  std::vector<uint64_t> extra;  // keys along the current selection path
  Position leafPos;
  // current game
  std::vector<TrainingSample> gameSamples;
  std::vector<Side> sampleSides;
  GameRecord rec;
  std::mt19937_64 rng;
};

BatchMcts::BatchMcts(int cols, int rows, int slots, const MctsConfig& cfg, uint64_t seed)
    : g_(&Geometry::get(cols, rows)), cfg_(cfg), rng_(seed) {
  for (int i = 0; i < slots; i++) {
    auto s = std::make_unique<Slot>();
    s->id = i;
    s->rng.seed(seed * 0x9E3779B97F4A7C15ULL + uint64_t(i) * 7919 + 1);
    s->pos = Position(*g_);
    slots_.push_back(std::move(s));
  }
}

BatchMcts::~BatchMcts() = default;

void BatchMcts::setStartPositions(const std::vector<std::string>& positions) {
  starts_ = positions;
  for (auto& p : starts_) (void)Position::fromString(p);  // validate early
}

void BatchMcts::startSelfPlay() {
  for (auto& s : slots_) {
    s->analysis = false;
    startGame(*s);
  }
}

int BatchMcts::repetitions(const Slot& s, uint64_t key) const {
  int c = 0;
  for (uint64_t k : s.keys) c += k == key;
  for (uint64_t k : s.extra) c += k == key;
  return c;
}

// ---------------------------------------------------------------------------
// game flow
// ---------------------------------------------------------------------------
void BatchMcts::startGame(Slot& s) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (gameLimit_ >= 0 && gamesStarted_ >= gameLimit_) {
      s.active = false;
      return;
    }
    gamesStarted_++;
  }
  for (int attempt = 0;; attempt++) {
    Position p = starts_.empty() ? Position::initial(*g_)
                                 : Position::fromString(starts_[s.rng() % starts_.size()]);
    if (cfg_.reducedStartProb > 0 && std::uniform_real_distribution<float>(0, 1)(s.rng) < cfg_.reducedStartProb) {
      // reduced set-up: remove 0..reducedStartMaxRemove random non-Leader pieces per side
      for (int side = 0; side < 2; side++) {
        int r = int(s.rng() % (cfg_.reducedStartMaxRemove + 1));
        for (int i = 0; i < r; i++) {
          std::vector<int> sq;
          Bitboard b = p.occ[side] & ~p.typeBB[side][LEADER];
          while (b) sq.push_back(popLsb(b));
          if (sq.empty()) break;
          p.remove(sq[s.rng() % sq.size()]);
        }
      }
    }
    std::string start = p.toString();
    int k = cfg_.randomOpeningPlies > 0 ? int(s.rng() % (cfg_.randomOpeningPlies + 1)) : 0;
    std::vector<uint64_t> keys{p.key};
    std::vector<std::string> mv;
    bool ok = true;
    for (int i = 0; i < k; i++) {
      auto moves = p.legalMoves();
      if (moves.empty()) { ok = false; break; }
      // avoid random moves that lose at once
      std::vector<Move> safe;
      for (auto& m : moves) {
        Position c = p;
        if (c.play(m) == Outcome::None && !c.hasImmediateWin()) safe.push_back(m);
      }
      if (safe.empty()) { ok = false; break; }
      Move m = safe[s.rng() % safe.size()];
      mv.push_back(p.moveToString(m));
      p.play(m);
      keys.push_back(p.key);
    }
    if (!ok && attempt < 20) continue;
    s.pos = p;
    s.keys = keys;
    s.rec = GameRecord();
    s.rec.slot = s.id;
    s.rec.start = start;
    s.rec.moves = mv;
    break;
  }
  s.active = true;
  s.analysis = false;
  s.waiting = false;
  s.ply = int(s.keys.size()) - 1;
  s.nodes.clear();
  s.root = -1;
  s.gameSamples.clear();
  s.sampleSides.clear();
  beginMove(s);
}

void BatchMcts::beginMove(Slot& s) {
  s.simsDone = 0;
  s.noiseApplied = false;
  s.fullSearch = s.analysis || cfg_.fullSearchProb >= 1.0f ||
                 std::uniform_real_distribution<float>(0, 1)(s.rng) < cfg_.fullSearchProb;
  s.simsTarget = s.fullSearch ? cfg_.simulations : cfg_.fastSimulations;
  if (s.root < 0) {
    s.nodes.clear();
    s.nodes.emplace_back();
    s.root = 0;
    s.nodes[0].term = 0;
  }
  if (!s.analysis) {
    Move buf[MAX_MOVES];
    if (s.pos.generate(buf) == 1 && cfg_.controller[s.pos.stm] == Controller::Mcts) {
      // forced move: no search, no sample
      playMove(s, buf[0]);
      return;
    }
  }
  if (s.nodes[s.root].first >= 0) addNoise(s, s.root);
}

void BatchMcts::addNoise(Slot& s, int node) {
  if (s.noiseApplied || !s.fullSearch || s.analysis || !cfg_.addNoise || cfg_.dirichletFrac <= 0) return;
  Node& nd = s.nodes[node];
  if (nd.first < 0 || nd.nchild == 0) return;
  std::gamma_distribution<float> gam(cfg_.dirichletAlpha, 1.0f);
  std::vector<float> eta(nd.nchild);
  float sum = 0;
  for (auto& e : eta) sum += (e = gam(s.rng));
  if (sum <= 0) return;
  for (int i = 0; i < nd.nchild; i++) {
    Node& c = s.nodes[nd.first + i];
    c.prior = (1 - cfg_.dirichletFrac) * c.prior + cfg_.dirichletFrac * eta[i] / sum;
  }
  s.noiseApplied = true;
}

void BatchMcts::rerootTo(Slot& s, int child) {
  if (!cfg_.reuseTree || child < 0 || s.nodes[child].first < 0) {
    s.nodes.clear();
    s.root = -1;
    return;
  }
  std::vector<Node> fresh;
  fresh.reserve(s.nodes.size() / 2 + 16);
  fresh.push_back(s.nodes[child]);
  // BFS copy: queue holds (old index, new index)
  std::vector<std::pair<int, int>> q{{child, 0}};
  for (size_t qi = 0; qi < q.size(); qi++) {
    auto [oi, ni] = q[qi];
    const Node& on = s.nodes[oi];
    if (on.first < 0) continue;
    int nf = int(fresh.size());
    fresh[ni].first = nf;
    for (int k = 0; k < on.nchild; k++) {
      fresh.push_back(s.nodes[on.first + k]);
      q.push_back({on.first + k, nf + k});
    }
  }
  s.nodes.swap(fresh);
  s.root = 0;
}

void BatchMcts::playMove(Slot& s, const Move& m) {
  // find the child for tree reuse before the position changes
  int child = -1;
  if (s.root >= 0 && !s.nodes.empty()) {
    const Node& r = s.nodes[s.root];
    for (int k = 0; r.first >= 0 && k < r.nchild; k++)
      if (Move::unpack(s.nodes[r.first + k].move) == m) child = r.first + k;
  }
  const Side mover = s.pos.stm;
  s.rec.moves.push_back(s.pos.moveToString(m));
  Outcome o = s.pos.play(m);
  s.keys.push_back(s.pos.key);
  s.ply++;
  if (o != Outcome::None) return endGame(s, mover == SELF ? 1 : -1, o == Outcome::LeaderCaptured ? int(EndReason::LeaderCaptured) : int(EndReason::Try));
  if (cfg_.repetitionDraw > 0 && repetitions(s, s.pos.key) >= cfg_.repetitionDraw) return endGame(s, 0, int(EndReason::Repetition));
  Move buf[MAX_MOVES];
  if (s.pos.generate(buf) == 0) return endGame(s, s.pos.stm == SELF ? -1 : 1, int(EndReason::NoMoves));
  if (cfg_.maxPlies > 0 && s.ply >= cfg_.maxPlies) return endGame(s, 0, int(EndReason::MaxPlies));
  rerootTo(s, child);
  beginMove(s);
}

void BatchMcts::endGame(Slot& s, int result, int reason) {
  for (size_t i = 0; i < s.gameSamples.size(); i++) {
    s.gameSamples[i].value = float(s.sampleSides[i] == SELF ? result : -result);
    s.gameSamples[i].movesLeft = float(s.ply - s.gameSamples[i].ply);
  }
  s.rec.result = result;
  s.rec.plies = s.ply;
  s.rec.reason = reason;
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& ts : s.gameSamples) samples_.push_back(std::move(ts));
    games_.push_back(std::move(s.rec));
    gamesFinished_++;
  }
  s.gameSamples.clear();
  s.sampleSides.clear();
  s.nodes.clear();
  s.root = -1;
  startGame(s);
}

void BatchMcts::finishMove(Slot& s) {
  if (s.analysis) {
    s.active = false;
    return;
  }
  const Node& r = s.nodes[s.root];
  if (r.first < 0 || r.nchild == 0) return;  // cannot happen
  std::vector<int> visits(r.nchild);
  int total = 0;
  for (int k = 0; k < r.nchild; k++) total += visits[k] = s.nodes[r.first + k].N;
  int pick = 0;
  if (s.ply < cfg_.temperaturePlies && cfg_.temperature > 0 && total > 0) {
    std::vector<double> w(r.nchild);
    for (int k = 0; k < r.nchild; k++) w[k] = std::pow(double(visits[k]), 1.0 / cfg_.temperature);
    pick = int(std::discrete_distribution<int>(w.begin(), w.end())(s.rng));
  } else {
    int best = -1;
    for (int k = 0; k < r.nchild; k++) {
      if (visits[k] > best || (visits[k] == best && (s.rng() & 1))) {
        best = visits[k];
        pick = k;
      }
    }
  }
  if (s.fullSearch && total > 0) {
    TrainingSample ts;
    ts.planes.resize(nn::numInputs(*g_));
    nn::encode(s.pos, repetitions(s, s.pos.key) - 1, ts.planes.data());
    for (int k = 0; k < r.nchild; k++)
      if (visits[k] > 0)
        ts.policy.push_back({nn::actionIndex(s.pos, Move::unpack(s.nodes[r.first + k].move)), float(visits[k]) / total});
    ts.rootQ = r.N > 0 ? -r.W / r.N : 0;
    ts.ply = s.ply;
    s.gameSamples.push_back(std::move(ts));
    s.sampleSides.push_back(s.pos.stm);
  }
  playMove(s, Move::unpack(s.nodes[r.first + pick].move));
}

bool BatchMcts::externalMove(Slot& s) {
  const Controller c = cfg_.controller[s.pos.stm];
  if (c == Controller::Mcts) return false;
  Move m;
  if (c == Controller::Random) {
    auto mv = s.pos.legalMoves();
    m = mv[s.rng() % mv.size()];
  } else if (c == Controller::Tablebase && tb_ && Tablebase3x4::compatible(s.pos)) {
    auto an = tb_->analyze(s.pos, false);
    if (!an.empty()) {
      std::vector<Move> best;
      for (auto& x : an)
        if (cfg_.tablebaseDtmOptimal ? x.value == an[0].value : x.value.wdl == an[0].value.wdl) best.push_back(x.move);
      m = best[s.rng() % best.size()];
    }
  }
  if (m.isNull()) {  // alpha-beta (also the fallback for tablebase-incompatible positions)
    SearchLimits lim;
    lim.maxNodes = cfg_.alphaBetaNodes;
    lim.timeMs = cfg_.alphaBetaTimeMs;
    lim.multiPV = 1;
    std::lock_guard<std::mutex> lock(abMu_);  // one searcher shared by all slots
    if (!ab_) ab_ = std::make_unique<Searcher>(16);
    m = ab_->search(s.pos, s.keys, lim).best();
  }
  s.nodes.clear();
  s.root = -1;
  playMove(s, m);
  return true;
}

// ---------------------------------------------------------------------------
// search
// ---------------------------------------------------------------------------
bool BatchMcts::selectLeaf(Slot& s) {
  Position pos = s.pos;
  s.path.assign(1, s.root);
  s.extra.clear();
  int node = s.root;
  for (;;) {
    Node& nd = s.nodes[node];
    if (nd.term == 1) {
      backup(s, nd.termValue, 0.0f);
      return false;
    }
    if (nd.first < 0) {
      s.leafPos = pos;
      s.waiting = true;
      return true;
    }
    // PUCT
    const float cpuct = cfg_.cpuctInit + std::log((nd.N + cfg_.cpuctBase + 1) / cfg_.cpuctBase);
    const float sqrtN = std::sqrt(float(std::max(1, nd.N)));
    const float parentQ = nd.N > 0 ? -nd.W / nd.N : 0.0f;
    const float fpu = parentQ - cfg_.fpuReduction;
    const bool useML = cfg_.movesLeftWeight > 0 && nd.N > 0;
    const float mRef = useML ? nd.M / nd.N - 1.0f : 0.0f;
    int best = nd.first;
    float bestScore = -1e30f;
    for (int k = 0; k < nd.nchild; k++) {
      const Node& c = s.nodes[nd.first + k];
      float q = c.N > 0 ? c.W / c.N : fpu;
      if (useML && c.N > 0) {
        float aq = std::fabs(q);
        if (aq > cfg_.movesLeftThreshold) {
          float w = std::min(1.0f, (aq - cfg_.movesLeftThreshold) / std::max(1e-3f, 1.0f - cfg_.movesLeftThreshold));
          float d = std::tanh((c.M / c.N - mRef) / cfg_.movesLeftScale);
          q += (q > 0 ? -1.0f : 1.0f) * w * cfg_.movesLeftWeight * d;
        }
      }
      float u = cpuct * c.prior * sqrtN / (1 + c.N);
      if (q + u > bestScore) {
        bestScore = q + u;
        best = nd.first + k;
      }
    }
    Outcome o = pos.play(Move::unpack(s.nodes[best].move));
    s.extra.push_back(pos.key);
    s.path.push_back(best);
    Node& c = s.nodes[best];
    if (c.term < 0) {
      c.term = 0;
      if (o != Outcome::None) {
        c.term = 1;
        c.termValue = -1.0f;  // the side to move at c has lost
      } else if (cfg_.repetitionDraw > 0 && repetitions(s, pos.key) >= cfg_.repetitionDraw) {
        c.term = 1;
        c.termValue = 0.0f;
      } else if (cfg_.maxPlies > 0 && s.ply + int(s.extra.size()) >= cfg_.maxPlies) {
        c.term = 1;
        c.termValue = 0.0f;
      }
    }
    node = best;
  }
}

void BatchMcts::backup(Slot& s, float v, float ml) {
  for (int i = int(s.path.size()) - 1; i >= 0; i--) {
    Node& nd = s.nodes[s.path[i]];
    nd.N++;
    nd.W += -v;
    nd.M += ml;
    v = -v;
    ml += 1.0f;
  }
  s.simsDone++;
  totalSims_++;
  if (s.simsDone >= s.simsTarget) finishMove(s);
}

void BatchMcts::expand(Slot& s, int node, const Position& pos, const float* logits) {
  Move buf[MAX_MOVES];
  int n = pos.generate(buf);
  if (n == 0) {
    s.nodes[node].term = 1;
    s.nodes[node].termValue = -1.0f;
    return;
  }
  int first = int(s.nodes.size());
  s.nodes.resize(s.nodes.size() + n);
  float mx = -1e30f;
  std::vector<float> lg(n);
  for (int i = 0; i < n; i++) {
    lg[i] = logits[nn::actionIndex(pos, buf[i])];
    mx = std::max(mx, lg[i]);
  }
  float sum = 0;
  for (int i = 0; i < n; i++) sum += (lg[i] = std::exp(lg[i] - mx));
  for (int i = 0; i < n; i++) {
    Node& c = s.nodes[first + i];
    c = Node();
    c.move = buf[i].pack();
    c.prior = lg[i] / sum;
  }
  Node& nd = s.nodes[node];
  nd.first = first;
  nd.nchild = uint16_t(n);
  if (node == s.root) addNoise(s, node);
}

void BatchMcts::advance(Slot& s) {
  if (!s.active || s.waiting) return;
  if (!s.analysis)
    for (int guard = 0; s.active && guard < 4 * std::max(1, cfg_.maxPlies) && externalMove(s); guard++) {
    }
  for (int guard = 0; s.active && !s.waiting && guard < 256; guard++) {
    if (selectLeaf(s)) break;
    if (!s.analysis)
      while (s.active && cfg_.controller[s.pos.stm] != Controller::Mcts && externalMove(s)) {
      }
  }
}

int BatchMcts::threads() const {
#ifdef PK_HAVE_OPENMP
  return cfg_.threads > 0 ? cfg_.threads : std::max(1, omp_get_max_threads());
#else
  return 1;
#endif
}

int BatchMcts::gather(float* features, int* slotIds, int* rootSides, int maxBatch) {
  pending_.clear();
  const int inputs = nn::numInputs(*g_);
  const int ns = int(slots_.size());
  // phase 1 (parallel): run tree selection in every slot until it needs an evaluation
#ifdef PK_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads())
#endif
  for (int i = 0; i < ns; i++) advance(*slots_[i]);
  // phase 2: collect waiting slots (also ones left over from a too small previous batch)
  for (int i = 0; i < ns && int(pending_.size()) < maxBatch; i++)
    if (slots_[i]->active && slots_[i]->waiting) pending_.push_back(i);
  const int n = int(pending_.size());
#ifdef PK_HAVE_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads())
#endif
  for (int k = 0; k < n; k++) {
    Slot& s = *slots_[pending_[k]];
    nn::encode(s.leafPos, repetitions(s, s.leafPos.key) - 1, features + size_t(k) * inputs);
    slotIds[k] = s.id;
    rootSides[k] = int(s.pos.stm);
  }
  return n;
}

void BatchMcts::scatter(const float* logits, const float* values, int n, const float* movesLeft) {
  const int A = nn::numActions(*g_);
  const int m = std::min(n, int(pending_.size()));
#ifdef PK_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads())
#endif
  for (int i = 0; i < m; i++) {
    Slot& s = *slots_[pending_[i]];
    if (!s.waiting) continue;
    s.waiting = false;
    int leaf = s.path.back();
    expand(s, leaf, s.leafPos, logits + size_t(i) * A);
    const bool term = s.nodes[leaf].term == 1;
    float v = term ? s.nodes[leaf].termValue : std::max(-1.0f, std::min(1.0f, values[i]));
    float ml = term || !movesLeft ? 0.0f : std::max(0.0f, movesLeft[i]);
    backup(s, v, ml);
  }
  pending_.clear();
}

bool BatchMcts::finished() const {
  for (auto& s : slots_)
    if (s->active) return false;
  return true;
}

void BatchMcts::setRoot(int slot, const Position& p, const std::vector<uint64_t>& history) {
  Slot& s = *slots_.at(slot);
  if (p.g->cols != g_->cols || p.g->rows != g_->rows) throw std::invalid_argument("position has the wrong board size");
  s.analysis = true;
  s.active = true;
  s.waiting = false;
  s.pos = p;
  s.keys = history;
  if (s.keys.empty() || s.keys.back() != s.pos.key) s.keys.push_back(s.pos.key);
  s.ply = 0;
  s.nodes.clear();
  s.root = -1;
  beginMove(s);
  Move buf[MAX_MOVES];
  if (s.pos.generate(buf) == 0) s.active = false;
}

bool BatchMcts::analysisDone() const {
  for (auto& s : slots_)
    if (s->analysis && s->active) return false;
  return true;
}

RootStats BatchMcts::rootStats(int slot) const {
  const Slot& s = *slots_.at(slot);
  RootStats r;
  if (s.root < 0 || s.nodes.empty()) return r;
  const Node& rt = s.nodes[s.root];
  r.totalVisits = rt.N;
  r.rootValue = rt.N > 0 ? -rt.W / rt.N : 0;
  r.rootMovesLeft = rt.N > 0 ? rt.M / rt.N : 0;
  for (int k = 0; rt.first >= 0 && k < rt.nchild; k++) {
    const Node& c = s.nodes[rt.first + k];
    r.moves.push_back(Move::unpack(c.move));
    r.visits.push_back(c.N);
    r.q.push_back(c.N > 0 ? c.W / c.N : 0.0f);
    r.prior.push_back(c.prior);
    r.movesLeft.push_back(c.N > 0 ? c.M / c.N : 0.0f);
  }
  return r;
}

std::vector<Move> BatchMcts::principalVariation(int slot, int maxLen) const {
  const Slot& s = *slots_.at(slot);
  std::vector<Move> pv;
  if (s.root < 0 || s.nodes.empty()) return pv;
  int node = s.root;
  while (int(pv.size()) < maxLen) {
    const Node& nd = s.nodes[node];
    if (nd.first < 0 || nd.nchild == 0 || nd.term == 1) break;
    int best = -1;
    for (int k = 0; k < nd.nchild; k++) {
      const Node& c = s.nodes[nd.first + k];
      if (c.N > 0 && (best < 0 || c.N > s.nodes[best].N)) best = nd.first + k;
    }
    if (best < 0) break;
    pv.push_back(Move::unpack(s.nodes[best].move));
    node = best;
  }
  return pv;
}

std::vector<TrainingSample> BatchMcts::popSamples() {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<TrainingSample> out;
  out.swap(samples_);
  return out;
}

std::vector<GameRecord> BatchMcts::popGames() {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<GameRecord> out;
  out.swap(games_);
  return out;
}

}  // namespace pk
