#!/usr/bin/env bash
set -euo pipefail

julia_dir="$(cd "$(dirname "$0")" && pwd)"
build="${JULIA_QT_BUILD:-$julia_dir/.build/qt-cpp}"
cmake -S "$julia_dir/qt" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target julia-qt --parallel "${JULIA_BUILD_JOBS:-4}"
exec "$build/julia-qt" "$@"
