// The web build has no 3x4 tablebase (160 MB).  BatchMcts only refers to it for the
// tablebase controller of arena games, which the web engine never uses.
#include "pukapuka/tablebase.hpp"

namespace pk {
bool Tablebase3x4::compatible(const Position&) { return false; }
std::vector<TbMoveInfo> Tablebase3x4::analyze(const Position&, bool) const { return {}; }
}  // namespace pk
