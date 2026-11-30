// Python bindings (module pukapuka_az._core) for the C++ engine: rules, NN encoding,
// alpha-beta, 3x4 tablebase and batched MCTS.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <optional>

#include "pukapuka/core.hpp"
#include "pukapuka/mcts.hpp"
#include "pukapuka/nn.hpp"
#include "pukapuka/notices.h"
#include "pukapuka/search.hpp"
#include "pukapuka/tablebase.hpp"
#include "pukapuka/tb_dataset.hpp"
#include "pukapuka/tbgen_io.hpp"

namespace py = pybind11;
using namespace pk;

using FArr = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IArr = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;

static TryRule parseTryRule(const std::string& s) {
  if (s == "any" || s == "anymove") return TryRule::AnyMove;
  if (s == "leader" || s == "leadermove") return TryRule::LeaderMove;
  throw std::invalid_argument("try_rule must be 'any' or 'leader'");
}

PYBIND11_MODULE(_core, m) {
  m.doc() = "pukapuka engine bindings";
  m.attr("NUM_PLANES") = nn::NUM_PLANES;
  m.attr("SELF") = int(SELF);
  m.attr("OPP") = int(OPP);
  m.def("licenses", []() {
    return std::string("pukapuka-fight-AI\n=================\n") + PK_PROJECT_LICENSE +
           "\nBundled third-party code: clausecker/dobutsu (BSD-2-Clause)\n"
           "==========================================================\n" + PK_DOBUTSU_COPYING;
  }, "License texts of this package and of the bundled clausecker/dobutsu code.");

  py::class_<Move>(m, "Move")
      .def(py::init<>())
      .def_property_readonly("from_sq", [](const Move& x) { return x.isDrop() ? -1 : int(x.from); })
      .def_property_readonly("to_sq", [](const Move& x) { return int(x.to); })
      .def_property_readonly("piece", [](const Move& x) { return int(x.type); })
      .def_property_readonly("is_drop", &Move::isDrop)
      .def_property_readonly("promotes", &Move::promotes)
      .def_property_readonly("captured", [](const Move& x) { return int(x.captured()); })
      .def("pack", &Move::pack)
      .def_static("unpack", &Move::unpack)
      .def("is_null", &Move::isNull)
      .def("__eq__", [](const Move& a, const Move& b) { return a == b; })
      .def("__hash__", [](const Move& a) { return a.pack(); });

  py::class_<Position>(m, "Position")
      .def_static("initial", [](int cols, int rows, const std::string& tr) { return Position::initial(Geometry::get(cols, rows, parseTryRule(tr))); },
                  py::arg("cols") = 4, py::arg("rows") = 3, py::arg("try_rule") = "leader")
      .def_static("from_string", [](const std::string& s, const std::string& tr) { return Position::fromString(s, parseTryRule(tr)); },
                  py::arg("s"), py::arg("try_rule") = "leader")
      .def("to_string", &Position::toString)
      .def("__str__", &Position::toString)
      .def("__repr__", [](const Position& p) { return "Position('" + p.toString() + "')"; })
      .def("pretty", &Position::pretty)
      .def("copy", [](const Position& p) { return p; })
      .def_property_readonly("cols", [](const Position& p) { return p.g->cols; })
      .def_property_readonly("rows", [](const Position& p) { return p.g->rows; })
      .def_property_readonly("side_to_move", [](const Position& p) { return int(p.stm); })
      .def_property_readonly("key", [](const Position& p) { return p.key; })
      .def("legal_moves", &Position::legalMoves)
      .def("play", [](Position& p, const Move& mv) {
        if (!p.isLegal(mv)) throw std::invalid_argument("illegal move");
        return int(p.play(mv));
      }, "Play a move in place; returns 0 (game goes on), 1 (leader captured) or 2 (try).")
      .def("has_immediate_win", [](const Position& p) { return p.hasImmediateWin(); })
      .def("threatened", &Position::threatened)
      .def("move_to_string", &Position::moveToString)
      .def("move_to_japanese", &Position::moveToJapanese)
      .def("parse_move", [](const Position& p, const std::string& s) {
        Move mv = p.parseMove(s);
        if (mv.isNull()) throw std::invalid_argument("illegal or malformed move: " + s);
        return mv;
      })
      .def("rotated", &Position::rotated)
      .def("mirrored", &Position::mirrored)
      .def("__eq__", [](const Position& a, const Position& b) { return a == b; });

  // --- NN encoding ---------------------------------------------------------
  m.def("num_actions", [](int cols, int rows) { return nn::numActions(Geometry::get(cols, rows)); });
  m.def("encode", [](const Position& p, int prev) {
    FArr out({nn::NUM_PLANES, p.g->rows, p.g->cols});
    nn::encode(p, prev, out.mutable_data());
    return out;
  }, py::arg("position"), py::arg("previous_occurrences") = 0);
  m.def("action_index", &nn::actionIndex);
  m.def("action_to_move", &nn::actionToMove);
  m.def("legal_mask", [](const Position& p) {
    FArr out(nn::numActions(*p.g));
    nn::legalMask(p, out.mutable_data());
    return out;
  });
  m.def("mirror_permutation", [](int cols, int rows) {
    auto v = nn::mirrorPermutation(Geometry::get(cols, rows));
    IArr out(int(v.size()));
    std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(int32_t));
    return out;
  });

  // --- alpha-beta ------------------------------------------------------------
  py::class_<Searcher>(m, "Searcher")
      .def(py::init<size_t>(), py::arg("tt_mb") = 64)
      .def("clear", &Searcher::clearTT)
      .def("search", [](Searcher& s, const Position& p, const std::vector<uint64_t>& hist, int64_t timeMs, int depth,
                        uint64_t nodes, int multipv) {
        SearchLimits lim;
        lim.timeMs = timeMs;
        lim.maxDepth = depth;
        lim.maxNodes = nodes;
        lim.multiPV = multipv;
        SearchInfo info;
        {
          py::gil_scoped_release rel;
          info = s.search(p, hist, lim);
        }
        py::list lines;
        for (auto& l : info.lines) {
          py::dict d;
          d["move"] = l.move;
          d["score"] = l.score;
          d["exact"] = l.bound == Bound::Exact;
          d["mate"] = isMateScore(l.score);
          d["pv"] = l.pv;
          lines.append(d);
        }
        py::dict r;
        r["depth"] = info.depth;
        r["nodes"] = info.nodes;
        r["ms"] = info.timeMs;
        r["lines"] = lines;
        return r;
      }, py::arg("position"), py::arg("history") = std::vector<uint64_t>{}, py::arg("time_ms") = 1000,
         py::arg("max_depth") = 64, py::arg("nodes") = 0, py::arg("multipv") = 1);
  m.attr("SCORE_MATE") = SCORE_MATE;
  m.attr("SCORE_MATE_BOUND") = SCORE_MATE_BOUND;

  // --- exact tables (4x3 tablebase and generic *.pktb tables) ------------------------
  auto analyzeToList = [](const std::vector<TbMoveInfo>& v) {
    py::list out;
    for (auto& x : v) {
      py::dict d;
      d["move"] = x.move;
      d["wdl"] = x.value.wdl;
      d["plies"] = x.value.plies;
      d["opp_replies"] = x.oppReplies;
      d["opp_good_replies"] = x.oppGoodReplies;
      out.append(d);
    }
    return out;
  };
  py::class_<ExactOracle>(m, "ExactOracle")
      .def("covers", &ExactOracle::covers, "the table has values for this position (board, material)")
      .def("probe", [](const ExactOracle& o, const Position& p) -> py::object {
        auto v = o.probe(p);
        if (!v) return py::none();
        return py::make_tuple(v->wdl, v->plies);
      }, "(wdl, plies) for the side to move, or None if not covered")
      .def("analyze", [analyzeToList](const ExactOracle& o, const Position& p, bool replyStats) {
        return analyzeToList(o.analyze(p, replyStats));
      }, py::arg("position"), py::arg("reply_stats") = false);

  py::class_<Tablebase3x4, ExactOracle>(m, "Tablebase")
      .def(py::init([](const std::string& path) {
        auto tb = std::make_unique<Tablebase3x4>();
        std::string err;
        if (!tb->load(path, &err)) throw std::runtime_error("cannot load tablebase: " + err);
        return tb;
      }))
      .def_static("compatible", &Tablebase3x4::compatible)
      .def_static("generate", &Tablebase3x4::generate, py::arg("path"), py::arg("threads") = 4);

  py::class_<GenericTablebase, ExactOracle>(m, "GenericTablebase")
      .def(py::init([](const std::string& path) {
        auto tb = std::make_unique<GenericTablebase>();
        std::string err;
        if (!tb->load(path, &err)) throw std::runtime_error("cannot load table: " + err);
        return tb;
      }), "Load a *.pktb table made by pk-tbgen (read fully into RAM).")
      .def_property_readonly("material", &GenericTablebase::material)
      .def_property_readonly("cols", [](const GenericTablebase& t) { return t.tables().cols; })
      .def_property_readonly("rows", [](const GenericTablebase& t) { return t.tables().rows; })
      .def_property_readonly("positions", [](const GenericTablebase& t) { return t.tables().total; });

  m.def("load_exact_table", [](const std::string& path) -> py::object {
    if (path.size() > 5 && path.substr(path.size() - 5) == ".pktb") {
      auto tb = std::make_unique<GenericTablebase>();
      std::string err;
      if (!tb->load(path, &err)) throw std::runtime_error("cannot load table: " + err);
      return py::cast(std::move(tb));
    }
    auto tb = std::make_unique<Tablebase3x4>();
    std::string err;
    if (!tb->load(path, &err)) throw std::runtime_error("cannot load tablebase: " + err);
    return py::cast(std::move(tb));
  }, "dobutsu.tb (4x3) or *.pktb (generic) -> table object");

  m.def("tb_dataset", [](std::vector<const ExactOracle*> tables, long positions, uint64_t seed, int threads, float pSafe, float pRandom,
                         int opening, float winT, float lossT, float trapW, std::vector<std::string> starts,
                         float randomStartProb) {
    TbDatasetConfig c;
    c.positions = positions;
    c.seed = seed;
    c.threads = threads;
    c.pSafeRandom = pSafe;
    c.pRandom = pRandom;
    c.randomOpeningPlies = opening;
    c.winTemperature = winT;
    c.lossTemperature = lossT;
    c.trapWeight = trapW;
    c.startPositions = starts;
    c.randomStartProb = randomStartProb;
    TbDataset d;
    {
      py::gil_scoped_release rel;
      d = generateTbDataset(tables, c);
    }
    const Geometry& g = starts.empty() ? Geometry::get(4, 3) : *Position::fromString(starts[0]).g;
    const py::ssize_t k = d.count, A = nn::numActions(g);
    FArr planes({k, py::ssize_t(nn::NUM_PLANES), py::ssize_t(g.rows), py::ssize_t(g.cols)});
    FArr policy({k, A});
    FArr value(k), ml(k), mask(k);
    std::memcpy(planes.mutable_data(), d.planes.data(), d.planes.size() * sizeof(float));
    std::memcpy(policy.mutable_data(), d.policy.data(), d.policy.size() * sizeof(float));
    std::memcpy(value.mutable_data(), d.value.data(), k * sizeof(float));
    std::memcpy(ml.mutable_data(), d.movesLeft.data(), k * sizeof(float));
    std::memcpy(mask.mutable_data(), d.movesLeftMask.data(), k * sizeof(float));
    py::dict r;
    r["planes"] = planes;
    r["policy"] = policy;
    r["value"] = value;
    r["moves_left"] = ml;
    r["moves_left_mask"] = mask;
    return r;
  }, py::arg("tables"), py::arg("positions") = 200000, py::arg("seed") = 1, py::arg("threads") = 0, py::arg("p_safe_random") = 0.25f,
     py::arg("p_random") = 0.05f, py::arg("random_opening_plies") = 4, py::arg("win_temperature") = 2.0f,
     py::arg("loss_temperature") = 4.0f, py::arg("trap_weight") = 2.0f, py::arg("start_positions") = std::vector<std::string>{},
     py::arg("random_start_prob") = 0.0f,
     "Supervised training data from exact tables (planes, policy, value, moves_left, moves_left_mask). "
     "tables: list of Tablebase / GenericTablebase; games start from start_positions (default: 4x3 initial).");
  m.def("random_start_positions", [](std::vector<const ExactOracle*> tables, std::vector<std::string> starts, long n,
                                     uint64_t seed) {
    py::gil_scoped_release rel;
    return randomStartPositions(tables, starts, n, seed);
  }, py::arg("tables"), py::arg("start_positions") = std::vector<std::string>{}, py::arg("n") = 1, py::arg("seed") = 1,
     "n uniformly random positions (as strings) with the material of one of start_positions, drawn like the "
     "random starts of tb_dataset (no immediate win, no Leader on the enemy back rank, random side to move).");

  // --- MCTS ------------------------------------------------------------------
  py::enum_<Controller>(m, "Controller")
      .value("MCTS", Controller::Mcts)
      .value("ALPHABETA", Controller::AlphaBeta)
      .value("TABLEBASE", Controller::Tablebase)
      .value("RANDOM", Controller::Random);

  py::class_<MctsConfig>(m, "MctsConfig")
      .def(py::init<>())
      .def_readwrite("simulations", &MctsConfig::simulations)
      .def_readwrite("cpuct_base", &MctsConfig::cpuctBase)
      .def_readwrite("cpuct_init", &MctsConfig::cpuctInit)
      .def_readwrite("fpu_reduction", &MctsConfig::fpuReduction)
      .def_readwrite("dirichlet_alpha", &MctsConfig::dirichletAlpha)
      .def_readwrite("dirichlet_frac", &MctsConfig::dirichletFrac)
      .def_readwrite("add_noise", &MctsConfig::addNoise)
      .def_readwrite("temperature_plies", &MctsConfig::temperaturePlies)
      .def_readwrite("temperature", &MctsConfig::temperature)
      .def_readwrite("full_search_prob", &MctsConfig::fullSearchProb)
      .def_readwrite("fast_simulations", &MctsConfig::fastSimulations)
      .def_readwrite("max_plies", &MctsConfig::maxPlies)
      .def_readwrite("repetition_draw", &MctsConfig::repetitionDraw)
      .def_readwrite("random_opening_plies", &MctsConfig::randomOpeningPlies)
      .def_readwrite("reduced_start_prob", &MctsConfig::reducedStartProb)
      .def_readwrite("reduced_start_max_remove", &MctsConfig::reducedStartMaxRemove)
      .def_readwrite("reuse_tree", &MctsConfig::reuseTree)
      .def_readwrite("alphabeta_nodes", &MctsConfig::alphaBetaNodes)
      .def_readwrite("alphabeta_time_ms", &MctsConfig::alphaBetaTimeMs)
      .def_readwrite("tablebase_dtm_optimal", &MctsConfig::tablebaseDtmOptimal)
      .def_readwrite("threads", &MctsConfig::threads)
      .def_readwrite("moves_left_weight", &MctsConfig::movesLeftWeight)
      .def_readwrite("moves_left_threshold", &MctsConfig::movesLeftThreshold)
      .def_readwrite("moves_left_scale", &MctsConfig::movesLeftScale)
      .def("set_controller", [](MctsConfig& c, int side, Controller ctl) { c.controller[side] = ctl; })
      .def("get_controller", [](const MctsConfig& c, int side) { return c.controller[side]; });

  py::class_<BatchMcts>(m, "BatchMcts")
      .def(py::init<int, int, int, const MctsConfig&, uint64_t>(), py::arg("cols"), py::arg("rows"), py::arg("slots"),
           py::arg("config"), py::arg("seed") = 1)
      .def_property_readonly("num_slots", &BatchMcts::numSlots)
      .def_property_readonly("num_actions", &BatchMcts::numActions)
      .def("set_config", [](BatchMcts& b, const MctsConfig& c) { b.config() = c; })
      .def("start_selfplay", &BatchMcts::startSelfPlay)
      .def("set_start_positions", &BatchMcts::setStartPositions)
      .def("set_game_limit", &BatchMcts::setGameLimit)
      .def("set_tablebase", &BatchMcts::setTablebase, py::keep_alive<1, 2>())
      .def("set_root", &BatchMcts::setRoot, py::arg("slot"), py::arg("position"), py::arg("history") = std::vector<uint64_t>{})
      .def("analysis_done", &BatchMcts::analysisDone)
      .def("finished", &BatchMcts::finished)
      .def_property_readonly("games_started", &BatchMcts::gamesStarted)
      .def_property_readonly("games_finished", &BatchMcts::gamesFinished)
      .def_property_readonly("simulations", &BatchMcts::simulations)
      .def_property_readonly("threads", &BatchMcts::threads)
      .def("gather", [](BatchMcts& b, py::array_t<float, py::array::c_style> feats, py::array_t<int32_t, py::array::c_style> slots,
                        py::array_t<int32_t, py::array::c_style> sides) {
        int maxBatch = int(std::min<py::ssize_t>(slots.size(), sides.size()));
        if (feats.size() < py::ssize_t(maxBatch) * b.numInputs()) throw std::invalid_argument("feature buffer too small");
        py::gil_scoped_release rel;
        return b.gather(feats.mutable_data(), slots.mutable_data(), sides.mutable_data(), maxBatch);
      }, "Fill preallocated buffers features [B, planes, rows, cols], slot_ids [B], root_sides [B]; returns n")
      .def("scatter", [](BatchMcts& b, FArr logits, FArr values, int n, std::optional<FArr> movesLeft) {
        if (logits.size() < py::ssize_t(n) * b.numActions() || values.size() < n) throw std::invalid_argument("buffers too small");
        if (movesLeft && movesLeft->size() < n) throw std::invalid_argument("moves_left buffer too small");
        const float* ml = movesLeft ? movesLeft->data() : nullptr;
        py::gil_scoped_release rel;
        b.scatter(logits.data(), values.data(), n, ml);
      }, py::arg("logits"), py::arg("values"), py::arg("n"), py::arg("moves_left") = py::none())
      .def("pop_samples", [](BatchMcts& b) {
        auto s = b.popSamples();
        const Geometry& g = b.geometry();
        const int A = b.numActions(), I = b.numInputs();
        py::ssize_t k = py::ssize_t(s.size());
        FArr planes({k, py::ssize_t(nn::NUM_PLANES), py::ssize_t(g.rows), py::ssize_t(g.cols)});
        FArr policy({k, py::ssize_t(A)});
        FArr value(k), rootq(k), movesLeft(k);
        IArr ply(k);
        float* pp = planes.mutable_data();
        float* pol = policy.mutable_data();
        std::memset(pol, 0, sizeof(float) * size_t(k) * A);
        for (py::ssize_t i = 0; i < k; i++) {
          std::memcpy(pp + i * I, s[i].planes.data(), sizeof(float) * I);
          for (auto& [a, pr] : s[i].policy) pol[i * A + a] = pr;
          value.mutable_data()[i] = s[i].value;
          rootq.mutable_data()[i] = s[i].rootQ;
          movesLeft.mutable_data()[i] = s[i].movesLeft;
          ply.mutable_data()[i] = s[i].ply;
        }
        py::dict d;
        d["planes"] = planes;
        d["policy"] = policy;
        d["value"] = value;
        d["root_q"] = rootq;
        d["moves_left"] = movesLeft;
        d["ply"] = ply;
        return d;
      })
      .def("pop_games", [](BatchMcts& b) {
        py::list out;
        for (auto& gr : b.popGames()) {
          py::dict d;
          d["slot"] = gr.slot;
          d["result"] = gr.result;
          d["plies"] = gr.plies;
          d["reason"] = gr.reason;
          d["start"] = gr.start;
          d["moves"] = gr.moves;
          out.append(d);
        }
        return out;
      })
      .def("root_stats", [](const BatchMcts& b, int slot) {
        RootStats r = b.rootStats(slot);
        py::dict d;
        d["moves"] = r.moves;
        d["visits"] = r.visits;
        d["q"] = r.q;
        d["prior"] = r.prior;
        d["root_value"] = r.rootValue;
        d["moves_left"] = r.movesLeft;
        d["root_moves_left"] = r.rootMovesLeft;
        d["total_visits"] = r.totalVisits;
        return d;
      });
}
