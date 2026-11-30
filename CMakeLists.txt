cmake_minimum_required(VERSION 3.16)
project(pukapuka_fight_ai LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PK_WITH_LZMA "Support reading dobutsu.tb.xz via liblzma (if found)" ON)
option(PK_BUILD_TOOLS "Build the command line tools and tests" ON)

# --- rules engine + search --------------------------------------------------
add_library(pk_engine STATIC
  engine/src/core.cpp
  engine/src/eval.cpp
  engine/src/nn.cpp
  engine/src/search.cpp)
target_include_directories(pk_engine PUBLIC engine/include)

# --- vendored clausecker/dobutsu (BSD-2-Clause, see tablebase/third_party/dobutsu/COPYING)
set(DOBUTSU_DIR tablebase/third_party/dobutsu)
set(DOBUTSU_SRC ${DOBUTSU_DIR}/moves.c ${DOBUTSU_DIR}/poscode.c ${DOBUTSU_DIR}/tbaccess.c
                ${DOBUTSU_DIR}/validation.c tablebase/src/dobutsu_shim.c)
if(NOT MSVC)
  list(APPEND DOBUTSU_SRC ${DOBUTSU_DIR}/tbgenerate.c ${DOBUTSU_DIR}/unmoves.c)
endif()
add_library(pk_dobutsu STATIC ${DOBUTSU_SRC})
target_include_directories(pk_dobutsu PUBLIC tablebase/include)
if(NOT MSVC)
  target_compile_options(pk_dobutsu PRIVATE -w)
  find_package(Threads REQUIRED)
  target_link_libraries(pk_dobutsu PUBLIC Threads::Threads)
endif()
if(PK_WITH_LZMA)
  find_package(LibLZMA QUIET)
  if(LIBLZMA_FOUND)
    target_compile_definitions(pk_dobutsu PRIVATE DOBUTSU_HAVE_LZMA)
    target_link_libraries(pk_dobutsu PUBLIC LibLZMA::LibLZMA)
    message(STATUS "pukapuka: liblzma found, .tb.xz supported")
  endif()
endif()

# License texts compiled into the binaries (BSD clause 2: binary redistributions must
# reproduce the notice).  Exposed as `pukapuka licenses` and pukapuka_az.licenses().
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/LICENSE PK_PROJECT_LICENSE)
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/${DOBUTSU_DIR}/COPYING PK_DOBUTSU_COPYING)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/engine/notices.h.in ${CMAKE_CURRENT_BINARY_DIR}/generated/pukapuka/notices.h @ONLY)
target_include_directories(pk_dobutsu PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/generated)

add_library(pk_tablebase STATIC tablebase/src/tablebase.cpp)
target_link_libraries(pk_tablebase PUBLIC pk_engine pk_dobutsu)

# --- batched MCTS (AlphaZero self-play / inference) -------------------------
add_library(pk_mcts STATIC engine/src/mcts.cpp tablebase/src/tb_dataset.cpp)
target_link_libraries(pk_mcts PUBLIC pk_tablebase pk_tbgen)
# multithreaded self-play (one OpenMP loop over the game slots in gather/scatter)
option(PK_WITH_OPENMP "Parallelise the batched MCTS with OpenMP" ON)
if(PK_WITH_OPENMP)
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    target_compile_definitions(pk_mcts PRIVATE PK_HAVE_OPENMP)
    target_link_libraries(pk_mcts PUBLIC OpenMP::OpenMP_CXX)
    message(STATUS "pukapuka: OpenMP found, multithreaded MCTS enabled")
  endif()
endif()

# --- generic exact solver for small material sets (CPU + optional CUDA) -----
add_library(pk_tbgen STATIC tbgen/src/tbgen.cpp)
target_include_directories(pk_tbgen PUBLIC tbgen/include)
target_link_libraries(pk_tbgen PUBLIC pk_tablebase)
if(PK_WITH_OPENMP AND OpenMP_CXX_FOUND)
  target_compile_definitions(pk_tbgen PRIVATE PK_HAVE_OPENMP)
  target_link_libraries(pk_tbgen PUBLIC OpenMP::OpenMP_CXX)
endif()
option(PK_WITH_CUDA "Build the CUDA solver for pk-tbgen if a CUDA compiler is found" ON)
if(PK_WITH_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 89 86 75)  # RTX 40 / 30 / 20 series; override with -DCMAKE_CUDA_ARCHITECTURES=..
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    target_sources(pk_tbgen PRIVATE tbgen/src/solve_cuda.cu)
    target_compile_definitions(pk_tbgen PRIVATE PK_HAVE_CUDA)
    set_target_properties(pk_tbgen PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    message(STATUS "pukapuka: CUDA found (${CMAKE_CUDA_COMPILER}), GPU solver enabled")
  else()
    message(STATUS "pukapuka: no CUDA compiler, pk-tbgen will be CPU only")
  endif()
endif()

if(PK_BUILD_TOOLS)
  add_executable(pukapuka engine/tools/cli.cpp)
  target_link_libraries(pukapuka PRIVATE pk_tbgen)

  enable_testing()
  add_executable(test_core engine/tests/test_core.cpp)
  target_link_libraries(test_core PRIVATE pk_engine)
  add_test(NAME core COMMAND test_core)

  add_executable(check_clausecker crossval/check_clausecker.cpp)
  target_link_libraries(check_clausecker PRIVATE pk_tablebase)
  add_test(NAME crossval_clausecker COMMAND check_clausecker 20000)

  add_executable(check_ref_dump crossval/check_ref_dump.cpp)
  target_link_libraries(check_ref_dump PRIVATE pk_engine)

  add_executable(test_tablebase tablebase/tests/test_tablebase.cpp)
  target_link_libraries(test_tablebase PRIVATE pk_tablebase)

  add_executable(pk-tbgen tbgen/tools/pk_tbgen.cpp)
  target_link_libraries(pk-tbgen PRIVATE pk_tbgen)
  add_executable(test_tbgen tbgen/tests/test_tbgen.cpp)
  target_link_libraries(test_tbgen PRIVATE pk_tbgen)
  add_test(NAME tbgen COMMAND test_tbgen)

  add_executable(bench_search crossval/bench_search.cpp)
  target_link_libraries(bench_search PRIVATE pk_tablebase)

  include(GNUInstallDirs)
  install(TARGETS pukapuka pk-tbgen RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(FILES LICENSE THIRD_PARTY_NOTICES.md DESTINATION ${CMAKE_INSTALL_DOCDIR})
  install(FILES ${DOBUTSU_DIR}/COPYING DESTINATION ${CMAKE_INSTALL_DOCDIR} RENAME LICENSE-dobutsu.txt)
endif()
