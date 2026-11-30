#include "pukapuka/tb_dataset.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#include "pukapuka/nn.hpp"
#include "pukapuka/tbgen_io.hpp"

#ifdef PK_HAVE_OPENMP
#include <omp.h>
#endif

namespace pk {

namespace {

void policyTarget(const std::vector<TbMoveInfo>& an, const Position& p, const TbDatasetConfig& cfg, float* out) {
  const TbValue best = an[0].value;
  std::vector<double> w(an.size(), 0.0);
  if (best.wdl > 0) {
    for (size_t i = 0; i < an.size(); i++)
      if (an[i].value.wdl > 0) w[i] = std::exp(-(an[i].value.plies - best.plies) / cfg.winTemperature);
  } else if (best.wdl == 0) {
    for (size_t i = 0; i < an.size(); i++)
      if (an[i].value.wdl == 0) w[i] = 1.0;
  } else {
    int longest = 0;
    for (auto& x : an) longest = std::max(longest, x.value.plies);
    for (size_t i = 0; i < an.size(); i++) {
      const auto& x = an[i];
      double good = x.oppReplies > 0 ? double(x.oppGoodReplies) / x.oppReplies : 1.0;
      w[i] = std::exp((x.value.plies - longest) / cfg.lossTemperature) * std::exp(-cfg.trapWeight * good);
    }
  }
  double sum = 0;
  for (double v : w) sum += v;
  for (size_t i = 0; i < an.size(); i++)
    if (w[i] > 0) out[nn::actionIndex(p, an[i].move)] += float(w[i] / sum);
}

}  // namespace

TbDataset generateTbDataset(const std::vector<const ExactOracle*>& oracles, const TbDatasetConfig& cfg) {
  // start positions and the oracle that covers each of them
  std::vector<Position> starts;
  std::vector<const ExactOracle*> startOracle;
  if (cfg.startPositions.empty()) starts.push_back(Position::initial(Geometry::get(4, 3)));
  for (auto& s : cfg.startPositions) starts.push_back(Position::fromString(s));
  for (auto& p : starts) {
    const ExactOracle* o = nullptr;
    for (auto* x : oracles)
      if (x && x->covers(p)) { o = x; break; }
    if (!o) throw std::invalid_argument("no tablebase covers the start position " + p.toString());
    if (p.g->cols != starts[0].g->cols || p.g->rows != starts[0].g->rows)
      throw std::invalid_argument("all start positions must have the same board size");
    startOracle.push_back(o);
  }
  const Geometry& g = *starts[0].g;
  const int I = nn::numInputs(g), A = nn::numActions(g);
  // one sampler per distinct material among the start positions: a random index of the
  // generic solver's index is a uniformly random position of that material
  struct Sampler {
    tbgen::Tables T;
    const ExactOracle* oracle;
  };
  std::vector<Sampler> samplers;
  if (cfg.randomStartProb > 0) {
    for (size_t i = 0; i < starts.size(); i++) {
      int w, d, t;
      tbgen::materialOf(starts[i], w, d, t);
      bool seen = false;
      for (auto& s : samplers) seen = seen || (s.T.count[0] == w && s.T.count[1] == d && s.T.count[2] == t);
      if (seen) continue;
      Sampler s;
      if (!tbgen::buildTables(s.T, g.cols, g.rows, w, d, t, true))
        throw std::invalid_argument("random starts: unsupported board/material (at most 16 squares)");
      s.oracle = startOracle[i];
      samplers.push_back(s);
    }
  }
  auto randomStart = [&](std::mt19937_64& rng, const ExactOracle*& oracle) {
    const Sampler& s = samplers[rng() % samplers.size()];
    oracle = s.oracle;
    for (int attempt = 0;; attempt++) {
      tbgen::State st;
      tbgen::unrank(s.T, rng() % s.T.total, st);
      Position p = tbgen::toPosition(s.T, st);
      // skip trivial (immediate win) and post-blunder (a Leader already on the enemy back
      // rank) positions; a random side to move via the colour-swapped rotation
      bool back = (g.zone[SELF] & bit(p.leaderSq[SELF])) || (g.zone[OPP] & bit(p.leaderSq[OPP]));
      if ((back || p.hasImmediateWin() || !s.oracle->covers(p)) && attempt < 1000) continue;
      return (rng() & 1) ? p.rotated() : p;
    }
  };
  int nthreads = 1;
#ifdef PK_HAVE_OPENMP
  nthreads = cfg.threads > 0 ? cfg.threads : std::max(1, omp_get_max_threads());
#endif
  std::vector<TbDataset> parts(nthreads);
  const long perThread = (cfg.positions + nthreads - 1) / nthreads;
#ifdef PK_HAVE_OPENMP
#pragma omp parallel for schedule(static, 1) num_threads(nthreads)
#endif
  for (int t = 0; t < nthreads; t++) {
    TbDataset& d = parts[t];
    std::mt19937_64 rng(cfg.seed * 0x9E3779B97F4A7C15ULL + uint64_t(t) * 104729 + 7);
    std::uniform_real_distribution<float> uni(0, 1);
    while (d.count < perThread) {
      const bool fromRandom = !samplers.empty() && uni(rng) < cfg.randomStartProb;
      const ExactOracle* tbp = nullptr;
      Position startPos;
      if (fromRandom) {
        startPos = randomStart(rng, tbp);
      } else {
        const size_t si = rng() % starts.size();
        tbp = startOracle[si];
        startPos = starts[si];
      }
      const ExactOracle& tb = *tbp;
      Game game(startPos);
      int opening = (!fromRandom && cfg.randomOpeningPlies > 0) ? int(rng() % (cfg.randomOpeningPlies + 1)) : 0;
      for (int ply = 0; ply < cfg.maxPlies && !game.over() && d.count < perThread; ply++) {
        const Position& p = game.position();
        auto an = tb.analyze(p, true);
        if (an.empty()) break;  // outside the tablebase (post-blunder position): end this game
        if (ply >= opening && uni(rng) < cfg.sampleProb) {
          size_t off = d.planes.size();
          d.planes.resize(off + I);
          nn::encode(p, game.repetitionCount() - 1, d.planes.data() + off);
          size_t po = d.policy.size();
          d.policy.resize(po + A, 0.0f);
          policyTarget(an, p, cfg, d.policy.data() + po);
          const TbValue v = *tb.probe(p);
          d.value.push_back(float(v.wdl));
          d.movesLeft.push_back(float(v.plies));
          d.movesLeftMask.push_back(v.wdl != 0 ? 1.0f : 0.0f);
          d.count++;
        }
        // choose the move to continue the game
        float r = uni(rng);
        Move m;
        if (ply < opening || r < cfg.pRandom) {
          m = an[rng() % an.size()].move;
        } else if (r < cfg.pRandom + cfg.pSafeRandom) {
          std::vector<Move> safe;
          for (auto& x : an) {
            Position c = p;
            if (c.play(x.move) == Outcome::None && !c.hasImmediateWin()) safe.push_back(x.move);
          }
          m = safe.empty() ? an[0].move : safe[rng() % safe.size()];
        } else {
          std::vector<Move> opt;
          for (auto& x : an)
            if (x.value == an[0].value) opt.push_back(x.move);
          m = opt[rng() % opt.size()];
        }
        game.play(m);
      }
    }
  }
  TbDataset out;
  for (auto& d : parts) {
    out.planes.insert(out.planes.end(), d.planes.begin(), d.planes.end());
    out.policy.insert(out.policy.end(), d.policy.begin(), d.policy.end());
    out.value.insert(out.value.end(), d.value.begin(), d.value.end());
    out.movesLeft.insert(out.movesLeft.end(), d.movesLeft.begin(), d.movesLeft.end());
    out.movesLeftMask.insert(out.movesLeftMask.end(), d.movesLeftMask.begin(), d.movesLeftMask.end());
    out.count += d.count;
  }
  return out;
}

}  // namespace pk
