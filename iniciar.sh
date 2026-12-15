#!/usr/bin/env bash
set -euo pipefail

genesys_dir="$(cd "$(dirname "$0")" && pwd)"
build="${GENESYS_QT_BUILD:-$genesys_dir/.build/qt-cpp}"
cmake -S "$genesys_dir/qt" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target genesys-da-qt --parallel "${GENESYS_BUILD_JOBS:-4}"
exec "$build/genesys-da" "$@"
