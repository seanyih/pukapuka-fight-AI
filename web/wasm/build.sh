#!/usr/bin/env bash
# Builds web/engine/pk_engine.{js,wasm} with Emscripten (emcc on PATH, e.g. `source emsdk_env.sh`).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$here/../.."
out="$here/../engine"
mkdir -p "$out"
em++ -O3 -std=c++17 -msimd128 -flto -fwasm-exceptions \
  -I"$root/engine/include" -I"$root/tablebase/include" \
  "$root/engine/src/core.cpp" "$root/engine/src/eval.cpp" "$root/engine/src/search.cpp" \
  "$root/engine/src/nn.cpp" "$root/engine/src/mcts.cpp" \
  "$here/net.cpp" "$here/api.cpp" "$here/tb_stub.cpp" \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createEngine \
  -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=64MB -sSTACK_SIZE=4MB \
  -sEXPORTED_FUNCTIONS=_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=ccall,UTF8ToString,HEAPU8,HEAPF32 \
  -o "$out/pk_engine.js"
ls -l "$out"
