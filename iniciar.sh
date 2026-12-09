#!/usr/bin/env bash
set -euo pipefail

julia_dir="$(cd "$(dirname "$0")" && pwd)"
engine_src="${JULIA_IH_ENGINE_DIR-$julia_dir/../intelhd-ia/inference engine}"
if [[ ! -v JULIA_IH_ENGINE_DIR && ! -f "$engine_src/CMakeLists.txt" ]]; then
    engine_src=""
fi
variant=qt-cpp
if [[ -n "$engine_src" ]]; then
    variant=qt-ih-system
fi
build="${JULIA_QT_BUILD:-$julia_dir/.build/$variant}"
cmake -S "$julia_dir/qt" -B "$build" \
    -DJULIA_IH_ENGINE_DIR="$engine_src" -DJULIA_BUILD_CPP_ENGINE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target julia-qt --parallel "${JULIA_BUILD_JOBS:-4}"
exec "$build/julia-qt" "$@"
