// Cross-validation, part 2: replay a dump from ref_js_dump.mjs through our engine and
// compare legal-move sets, outcomes and successor positions.  Exit code 0 = all equal.
#include "pukapuka/core.hpp"
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <vector>
using namespace pk;

static std::vector<int> csv(const std::string& s) {
  std::vector<int> v; std::stringstream ss(s); std::string t;
  while (std::getline(ss, t, ',')) v.push_back(std::stoi(t));
  return v;
}
static Position build(int cols, int rows, int turn, const std::string& b, const std::string& hs, const std::string& ho) {
  Position p(Geometry::get(cols, rows, TryRule::AnyMove));
  auto bv = csv(b);
  for (int i = 0; i < cols * rows; i++)
    if (bv[i]) p.put(i, makePiece(bv[i] > 0 ? SELF : OPP, PieceType(std::abs(bv[i]))));
  auto a = csv(hs), o = csv(ho);
  for (int i = 0; i < 3; i++) { p.setHand(SELF, handType(i), a[i]); p.setHand(OPP, handType(i), o[i]); }
  p.setSideToMove(turn > 0 ? SELF : OPP);
  return p;
}
static std::string fmt(const Move& m) {
  if (m.isDrop()) return "d" + std::to_string(m.type) + "@" + std::to_string(m.to);
  return std::to_string(m.from) + "-" + std::to_string(m.to) + (m.promotes() ? "+" : "");
}
int main() {
  std::string line; long n = 0, bad = 0, ends = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    int cols, rows, turn; std::string b, hs, ho, bar;
    ss >> cols >> rows >> turn >> b >> hs >> ho >> bar;
    std::vector<std::string> ref; std::string t;
    while (ss >> t && t != "|") ref.push_back(t);
    Position p = build(cols, rows, turn, b, hs, ho);
    std::vector<std::string> ours;
    for (auto& m : p.legalMoves()) ours.push_back(fmt(m));
    std::sort(ours.begin(), ours.end());
    std::sort(ref.begin(), ref.end());
    n++;
    bool ok = ours == ref;
    std::string played; ss >> played;
    if (ok && played != "none") {
      int winner, nturn; std::string nb, nhs, nho;
      ss >> winner >> nturn >> nb >> nhs >> nho;
      Move mv; bool found = false;
      for (auto& m : p.legalMoves()) if (fmt(m) == played) { mv = m; found = true; }
      Position c = p; Outcome o = c.play(mv);
      int ourWinner = o == Outcome::None ? 0 : (p.stm == SELF ? 1 : -1);
      if (o != Outcome::None) ends++;
      Position expect = build(cols, rows, nturn, nb, nhs, nho);
      ok = found && ourWinner == winner && (o != Outcome::None || expect == c);
      if (o == Outcome::LeaderCaptured) ok = ok && (o != Outcome::None);
    }
    if (!ok) { if (++bad <= 10) std::cerr << "MISMATCH: " << line << "\n  ours: " << p.toString() << "\n"; }
  }
  std::printf("records=%ld game_ends=%ld mismatches=%ld\n", n, ends, bad);
  return bad ? 1 : 0;
}
