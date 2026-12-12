#!/usr/bin/env bash
# Native M0 gate: build once, then emit the model manifest, tokenizer
# comparison, OpenCL probe and a 512-token plan under
# workspace/diagnoses/engine-native-m0/.
set -euo pipefail

ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${ROOT:-$(cd "$ENGINE_DIR/.." && pwd)}"
MODEL="${MODEL:-$ROOT/workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf}"
BUILD="${BUILD:-/tmp/opencode/ihengine-build}"
OUT="${OUT:-$ROOT/workspace/diagnoses/engine-native-m0}"

cd "$ENGINE_DIR"
cmake -S "$ENGINE_DIR" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" -j"$(nproc)"
BIN="$BUILD/ihengine"
mkdir -p "$OUT"

"$BIN" inspect --model "$MODEL" --output "$OUT/model-manifest.json"
"$BIN" compare-tokenizer --model "$MODEL" --output "$OUT/tokenizer-comparison.json"
"$BIN" gpu --output "$OUT/opencl-probe.json"
"$BIN" plan --model "$MODEL" --backend opencl_gen9 --context 512 --kv-dtype f32 \
  --output "$OUT/plan-opencl-512-f32.json"

echo "M0 evidence: $OUT"
