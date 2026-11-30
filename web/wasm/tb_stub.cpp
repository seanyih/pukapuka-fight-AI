// The web build has no exact tables (the 3x4 tablebase is 160 MB).  BatchMcts refers to
// tables only through the abstract pk::ExactOracle (for the tablebase controller of arena
// games, which the web engine never uses), so nothing has to be stubbed any more; this
// file is kept so that the build script does not change.
#include "pukapuka/tablebase.hpp"
