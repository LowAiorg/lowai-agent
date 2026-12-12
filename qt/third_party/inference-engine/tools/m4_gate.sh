#!/usr/bin/env bash
# M4 gate: OpenCL kernel timeline (profiled) and pp/tg bench (no profiler).
# Never run two GPU jobs at the same time on this host.
set -euo pipefail

ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${ROOT:-$(cd "$ENGINE_DIR/.." && pwd)}"
MODEL="${MODEL:-$ROOT/workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf}"
BUILD="${BUILD:-/tmp/opencode/ihengine-build}"
OUT="${OUT:-$ROOT/workspace/diagnoses/engine-native-m4}"
PROMPT="${PROMPT:-The quick brown fox jumps over the lazy dog. The capital of France is}"

cd "$ENGINE_DIR"
cmake -S "$ENGINE_DIR" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" -j"$(nproc)"
mkdir -p "$OUT"

"$BUILD/ihengine" trace --model "$MODEL" --prompt "Hello world" --context 32 \
  --max-new-tokens 2 --variant baseline \
  --trace-output "$OUT/trace-hello.jsonl" --output "$OUT/trace-hello.json"
"$BUILD/ihengine" trace --model "$MODEL" --prompt "$PROMPT" --context 128 \
  --max-new-tokens 4 --variant baseline \
  --trace-output "$OUT/trace-fox.jsonl" --output "$OUT/trace-fox.json"

"$BUILD/ihengine" bench --model "$MODEL" --prompt "$PROMPT" --backend opencl_gen9 \
  --context 128 --pp 32 --tg 8 --repeat 3 --variant baseline \
  --output "$OUT/bench-pp32-tg8.json"
"$BUILD/ihengine" bench --model "$MODEL" --prompt "$PROMPT" --backend opencl_gen9 \
  --context 256 --pp 64 --tg 8 --repeat 1 --variant baseline \
  --output "$OUT/bench-pp64-tg8.json"
# pp128 is deliberately not run here: the scalar batch path exceeds the 300 s
# window on this host. Do not report it as a measurement.

echo "M4 evidence: $OUT"
