// pukapuka — command line front end (Checkpoint 1; the GUI comes later).
//
//   pukapuka analyze [--start 4x3|4x4 | --pos "<pos>"] [--moves "m1 m2 ..."] [--time ms]
//                    [--depth d] [--multipv k] [--tb dobutsu.tb] [--json]
//   pukapuka play    [--start 4x3|4x4] [--tb dobutsu.tb] [--time ms]     interactive
//   pukapuka gentb   [--out dobutsu.tb] [--threads n]
//   pukapuka perft   [--start ..|--pos ..] --depth d
//   pukapuka licenses                                                 license texts
//
// NOTE: this is an assistant for games against the in-game CPU.  Please do not use it
// against human opponents.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "pukapuka/notices.h"
#include "pukapuka/search.hpp"
#include "pukapuka/tablebase.hpp"
#include "pukapuka/tbgen_io.hpp"

using namespace pk;

namespace {

std::map<std::string, std::string> parseArgs(int argc, char** argv, int from) {
  std::map<std::string, std::string> a;
  for (int i = from; i < argc; i++) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) continue;
    k = k.substr(2);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a[k] = argv[++i];
    else a[k] = "1";
  }
  return a;
}

Position startPosition(const std::map<std::string, std::string>& a) {
  if (a.count("pos")) return Position::fromString(a.at("pos"));
  std::string s = a.count("start") ? a.at("start") : "4x3";
  size_t x = s.find('x');
  int cols = std::stoi(s.substr(0, x)), rows = std::stoi(s.substr(x + 1));
  return Position::initial(Geometry::get(cols, rows));
}

std::string jsonEscape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o;
}

std::string scoreText(int s) {
  if (isMateScore(s)) return std::string(s > 0 ? "WIN in " : "LOSS in ") + std::to_string(matePlies(s)) + " plies";
  char buf[32];
  std::snprintf(buf, sizeof buf, "%+d", s);
  return buf;
}

std::string pvText(const Position& root, const std::vector<Move>& pv) {
  std::string out;
  Position p = root;
  for (auto& m : pv) {
    if (!p.isLegal(m)) break;
    if (!out.empty()) out += ' ';
    out += p.moveToString(m);
    if (p.play(m) != Outcome::None) break;
  }
  return out;
}

struct Analysis {
  bool exact = false;
  std::string engine;
  std::string value;  // human readable
  std::vector<std::string> lines;
  std::string json;
};

using Tables = std::vector<std::unique_ptr<ExactOracle>>;

Analysis analyse(const Position& p, const std::vector<uint64_t>& hist, const Tables& tables, const SearchLimits& lim,
                 Searcher& searcher) {
  Analysis A;
  std::ostringstream js;
  const ExactOracle* tb = nullptr;
  for (auto& t : tables)
    if (t->covers(p)) { tb = t.get(); break; }
  if (tb) {
    auto moves = tb->analyze(p, true);
    auto v = tb->probe(p);
    if (v && !moves.empty()) {
      A.exact = true;
      A.engine = "tablebase (exact)";
      A.value = v->str();
      js << "{\"engine\":\"tablebase\",\"exact\":true,\"value\":\"" << v->str() << "\",\"moves\":[";
      for (size_t i = 0; i < moves.size(); i++) {
        auto& m = moves[i];
        char buf[256];
        std::snprintf(buf, sizeof buf, "%-8s %-14s %-5s opp-good-replies %d/%d", p.moveToString(m.move).c_str(),
                      p.moveToJapanese(m.move).c_str(), m.value.str().c_str(), m.oppGoodReplies, m.oppReplies);
        A.lines.push_back(buf);
        js << (i ? "," : "") << "{\"move\":\"" << p.moveToString(m.move) << "\",\"ja\":\"" << jsonEscape(p.moveToJapanese(m.move))
           << "\",\"value\":\"" << m.value.str() << "\",\"wdl\":" << m.value.wdl << ",\"plies\":" << m.value.plies
           << ",\"opp_replies\":" << m.oppReplies << ",\"opp_good_replies\":" << m.oppGoodReplies << "}";
      }
      js << "]}";
      A.json = js.str();
      return A;
    }
  }
  SearchInfo info = searcher.search(p, hist, lim);
  A.engine = "alpha-beta (approximate), depth " + std::to_string(info.depth) + ", " + std::to_string(info.nodes) + " nodes, " +
             std::to_string(info.timeMs) + " ms";
  A.value = info.lines.empty() ? "-" : scoreText(info.lines[0].score);
  js << "{\"engine\":\"alphabeta\",\"exact\":false,\"depth\":" << info.depth << ",\"nodes\":" << info.nodes << ",\"ms\":" << info.timeMs
     << ",\"moves\":[";
  for (size_t i = 0; i < info.lines.size(); i++) {
    auto& l = info.lines[i];
    char buf[512];
    std::snprintf(buf, sizeof buf, "%-8s %-14s %s%-22s pv: %s", p.moveToString(l.move).c_str(), p.moveToJapanese(l.move).c_str(),
                  l.bound == Bound::Exact ? "" : "<= ", scoreText(l.score).c_str(), pvText(p, l.pv).c_str());
    A.lines.push_back(buf);
    js << (i ? "," : "") << "{\"move\":\"" << p.moveToString(l.move) << "\",\"ja\":\"" << jsonEscape(p.moveToJapanese(l.move))
       << "\",\"score\":" << l.score << ",\"exact_score\":" << (l.bound == Bound::Exact ? "true" : "false")
       << ",\"mate\":" << (isMateScore(l.score) ? "true" : "false") << ",\"pv\":\"" << pvText(p, l.pv) << "\"}";
  }
  js << "]}";
  A.json = js.str();
  return A;
}

void printAnalysis(const Analysis& A, size_t maxLines) {
  std::printf("[%s] value for side to move: %s\n", A.engine.c_str(), A.value.c_str());
  for (size_t i = 0; i < A.lines.size() && i < maxLines; i++) std::printf("  %2zu. %s\n", i + 1, A.lines[i].c_str());
  if (!A.exact) std::printf("  (approximate result — not proven optimal)\n");
}

// --tb (or PUKAPUKA_TB): comma-separated list of dobutsu.tb (4x3) and *.pktb (pk-tbgen) files
Tables loadTB(const std::map<std::string, std::string>& a) {
  Tables out;
  std::string spec;
  if (a.count("tb")) spec = a.at("tb");
  else if (const char* env = std::getenv("PUKAPUKA_TB")) spec = env;
  std::stringstream ss(spec);
  std::string path;
  while (std::getline(ss, path, ',')) {
    if (path.empty()) continue;
    std::string err;
    if (path.size() > 5 && path.substr(path.size() - 5) == ".pktb") {
      auto t = std::make_unique<GenericTablebase>();
      if (t->load(path, &err)) out.push_back(std::move(t));
      else std::fprintf(stderr, "warning: %s not loaded (%s)\n", path.c_str(), err.c_str());
    } else {
      auto t = std::make_unique<Tablebase3x4>();
      if (t->load(path, &err)) out.push_back(std::move(t));
      else std::fprintf(stderr, "warning: tablebase not loaded (%s); falling back to approximate search\n", err.c_str());
    }
  }
  return out;
}

SearchLimits limitsFrom(const std::map<std::string, std::string>& a) {
  SearchLimits l;
  if (a.count("time")) l.timeMs = std::stoll(a.at("time"));
  if (a.count("depth")) l.maxDepth = std::stoi(a.at("depth"));
  if (a.count("multipv")) l.multiPV = std::stoi(a.at("multipv"));
  if (a.count("nodes")) l.maxNodes = std::stoull(a.at("nodes"));
  return l;
}

uint64_t perft(const Position& p, int d) {
  if (d == 0) return 1;
  Move buf[MAX_MOVES];
  int n = p.generate(buf);
  if (d == 1) return uint64_t(n);
  uint64_t t = 0;
  for (int i = 0; i < n; i++) {
    Position c = p;
    if (c.play(buf[i]) == Outcome::None) t += perft(c, d - 1);
  }
  return t;
}

int cmdPlay(const std::map<std::string, std::string>& a) {
  Tables tb = loadTB(a);
  SearchLimits lim = limitsFrom(a);
  lim.multiPV = std::max(lim.multiPV, 5);
  Searcher searcher(64);
  Game game(startPosition(a));
  std::printf("pukapuka interactive mode. Type 'help' for commands.\n");
  std::printf("NOTE: for games against the in-game CPU only — please do not use against people.\n");
  std::printf("Includes code from clausecker/dobutsu (BSD-2-Clause); see 'pukapuka licenses'.\n\n");
  std::string line;
  auto show = [&]() {
    std::printf("%s", game.position().pretty().c_str());
    std::printf("  position: %s\n", game.position().toString().c_str());
    if (game.over()) {
      static const char* R[] = {"ongoing", "SELF wins", "OPP wins", "draw"};
      static const char* W[] = {"", "leader captured", "try", "no legal moves", "repetition", "move limit"};
      std::printf("  GAME OVER: %s (%s)\n", R[int(game.result())], W[int(game.reason())]);
    }
  };
  show();
  while (std::printf("> "), std::fflush(stdout), std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string cmd;
    in >> cmd;
    if (cmd.empty()) continue;
    if (cmd == "quit" || cmd == "exit") break;
    if (cmd == "help") {
      std::printf(
          "  <move>          play a move, e.g. 2b3b, 3b4b+, T*2b\n"
          "  moves           list legal moves\n"
          "  hint | analyze  analyse the current position\n"
          "  go              let the engine play the side to move\n"
          "  undo            take back one move\n"
          "  new [4x3|4x4]   new game\n"
          "  setup <pos>     set a position, e.g. setup 4x3 D..w/LTtl/W..d - S\n"
          "  time <ms>       thinking time for the alpha-beta search\n"
          "  show            print the board\n"
          "  quit\n");
    } else if (cmd == "moves") {
      for (auto& m : game.position().legalMoves())
        std::printf("  %s (%s)\n", game.position().moveToString(m).c_str(), game.position().moveToJapanese(m).c_str());
    } else if (cmd == "hint" || cmd == "analyze") {
      if (game.over()) { show(); continue; }
      printAnalysis(analyse(game.position(), game.keys(), tb, lim, searcher), 10);
    } else if (cmd == "go") {
      if (game.over()) { show(); continue; }
      auto A = analyse(game.position(), game.keys(), tb, lim, searcher);
      std::string mv = A.lines.empty() ? "" : A.lines[0].substr(0, A.lines[0].find(' '));
      Move m = game.position().parseMove(mv);
      std::printf("engine plays %s (%s)\n", mv.c_str(), A.value.c_str());
      game.play(m);
      show();
    } else if (cmd == "undo") {
      if (!game.undo()) std::printf("nothing to undo\n");
      show();
    } else if (cmd == "new") {
      std::string s = "4x3";
      in >> s;
      std::map<std::string, std::string> b{{"start", s}};
      try { game = Game(startPosition(b)); } catch (std::exception& e) { std::printf("error: %s\n", e.what()); }
      show();
    } else if (cmd == "setup") {
      std::string rest;
      std::getline(in, rest);
      try { game = Game(Position::fromString(rest)); } catch (std::exception& e) { std::printf("error: %s\n", e.what()); }
      show();
    } else if (cmd == "time") {
      in >> lim.timeMs;
    } else if (cmd == "show") {
      show();
    } else {
      Move m = game.position().parseMove(cmd);
      if (m.isNull() || !game.play(m)) std::printf("illegal move or unknown command: %s\n", cmd.c_str());
      else show();
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s analyze|play|gentb|perft [options]\n"
                 "  analyze [--start 4x3|4x4 | --pos \"<pos>\"] [--moves \"..\"] [--time ms] [--depth d] [--multipv k]\n"
                 "          [--tb dobutsu.tb,4x4_W2D2T2.pktb,...] [--json]\n"
                 "  play    [--start 4x3|4x4] [--tb dobutsu.tb] [--time ms]\n"
                 "  gentb   [--out dobutsu.tb] [--threads n]\n"
                 "  perft   [--start ..|--pos ..] --depth d\n"
                 "  licenses  show the license texts (MIT; BSD-2-Clause for the bundled clausecker/dobutsu code)\n"
                 "The tablebase path can also be given by the PUKAPUKA_TB environment variable.\n",
                 argv[0]);
    return 2;
  }
  std::string cmd = argv[1];
  auto a = parseArgs(argc, argv, 2);
  try {
    if (cmd == "analyze") {
      Tables tb = loadTB(a);
      Game game(startPosition(a));
      if (a.count("moves")) {
        std::istringstream in(a.at("moves"));
        std::string mv;
        while (in >> mv) {
          Move m = game.position().parseMove(mv);
          if (m.isNull() || !game.play(m)) throw std::invalid_argument("illegal move in --moves: " + mv);
        }
      }
      if (game.over()) {
        std::printf(a.count("json") ? "{\"game_over\":true}\n" : "game over\n");
        return 0;
      }
      SearchLimits lim = limitsFrom(a);
      if (!a.count("multipv")) lim.multiPV = 3;
      Searcher searcher(64);
      auto A = analyse(game.position(), game.keys(), tb, lim, searcher);
      if (a.count("json")) std::printf("%s\n", A.json.c_str());
      else {
        std::printf("%s", game.position().pretty().c_str());
        printAnalysis(A, 20);
      }
    } else if (cmd == "play") {
      return cmdPlay(a);
    } else if (cmd == "gentb") {
      std::string out = a.count("out") ? a.at("out") : "dobutsu.tb";
      int th = a.count("threads") ? std::stoi(a.at("threads")) : 4;
      std::printf("generating %s with %d threads (about a minute)...\n", out.c_str(), th);
      if (!Tablebase3x4::generate(out, th)) {
        std::fprintf(stderr, "generation failed\n");
        return 1;
      }
      std::printf("done (%lld bytes)\n", Tablebase3x4::expectedFileSize());
    } else if (cmd == "licenses" || cmd == "--licenses") {
      std::printf("pukapuka-fight-AI\n=================\n%s\n", PK_PROJECT_LICENSE);
      std::printf("Bundled third-party code: clausecker/dobutsu (tablebase generator and access)\n"
                  "=============================================================================\n%s\n",
                  PK_DOBUTSU_COPYING);
    } else if (cmd == "perft") {
      Position p = startPosition(a);
      int d = a.count("depth") ? std::stoi(a.at("depth")) : 4;
      for (int i = 1; i <= d; i++) std::printf("perft(%d) = %llu\n", i, (unsigned long long)perft(p, i));
    } else {
      std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
      return 2;
    }
  } catch (std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
