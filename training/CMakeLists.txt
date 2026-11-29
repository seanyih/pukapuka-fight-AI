# Builds the Python extension pukapuka_az._core (used by pip / scikit-build-core).
cmake_minimum_required(VERSION 3.16)
project(pukapuka_az LANGUAGES C CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(PK_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_BINARY_DIR}/pukapuka_core)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_core src/bindings.cpp)
target_link_libraries(_core PRIVATE pk_mcts)
install(TARGETS _core DESTINATION pukapuka_az)
