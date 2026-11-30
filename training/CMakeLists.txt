# Builds the Python extension pukapuka_az._core (used by pip / scikit-build-core).
cmake_minimum_required(VERSION 3.16)
project(pukapuka_az LANGUAGES C CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(PK_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(PK_WITH_CUDA OFF CACHE BOOL "" FORCE)  # the Python module only probes tables
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_BINARY_DIR}/pukapuka_core)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_core src/bindings.cpp)
target_link_libraries(_core PRIVATE pk_mcts pk_tbgen)
install(TARGETS _core DESTINATION pukapuka_az)
# BSD-2-Clause clause 2: the wheel contains compiled clausecker/dobutsu code, so ship the notice.
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../LICENSE ${CMAKE_CURRENT_SOURCE_DIR}/../THIRD_PARTY_NOTICES.md DESTINATION pukapuka_az)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../tablebase/third_party/dobutsu/COPYING DESTINATION pukapuka_az RENAME LICENSE-dobutsu.txt)
