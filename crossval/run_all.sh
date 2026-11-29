#!/usr/bin/env bash
# Runs every cross-validation / benchmark of Checkpoint 1.
#   crossval/run_all.sh <build dir> <dobutsu.tb> [reference index.html or URL] [dobutsu CLI binary]
set -euo pipefail
B=${1:-build}; TB=${2:-dobutsu.tb}
REF=${3:-https://holodori-tools.github.io/pukapuka-guide-tool/}; CLI=${4:-}
HERE=$(cd "$(dirname "$0")" && pwd)
echo "== rules vs clausecker/dobutsu (4x3)";        "$B/check_clausecker" 100000
echo "== tablebase self-consistency";             "$B/test_tablebase" "$TB" 1000000
if [ -n "$CLI" ]; then
  echo "== tablebase vs clausecker's dobutsu CLI"; python3 "$HERE/compare_dobutsu_cli.py" "$B/test_tablebase" "$CLI" "$TB" 30000
fi
if command -v node >/dev/null; then
  for sz in "4 3" "4 4"; do set -- $sz
    echo "== rules vs reference tool JS (${1}x${2})"
    node "$HERE/ref_js_dump.mjs" --src "$REF" --cols "$1" --rows "$2" --games 20000 --seed 7 | "$B/check_ref_dump"
  done
fi
echo "== alpha-beta vs tablebase (400 decision positions, 100 ms)"; "$B/bench_search" "$TB" --n 400 --time 100
