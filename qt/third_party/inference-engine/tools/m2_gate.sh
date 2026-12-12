#!/usr/bin/env bash
# M2 gate: compile the validated OpenCL C program on the real UHD 620 and run
# every operator against the C++ reference. Numeric evidence only; timings are
# diagnostic and not a tok/s result.
set -euo pipefail

ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${ROOT:-$(cd "$ENGINE_DIR/.." && pwd)}"
MODEL="${MODEL:-$ROOT/workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf}"
BUILD="${BUILD:-/tmp/opencode/ihengine-build}"
OUT="${OUT:-$ROOT/workspace/diagnoses/engine-native-m2}"
REPEAT="${REPEAT:-3}"

cd "$ENGINE_DIR"
cmake -S "$ENGINE_DIR" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" -j"$(nproc)"
mkdir -p "$OUT"
"$BUILD/ihengine" kernels --model "$MODEL" --repeat "$REPEAT" \
  --output "$OUT/opencl-operators.json"
echo "M2 evidence: $OUT"
