#!/usr/bin/env bash
# Native M1 gate: float32 CPU reference against the pinned llama.cpp CPU build.
#
# Requires: the pinned llama.cpp source tree and a CPU build with
# libllama/libggml. The engine itself never links llama.cpp; the helper is only
# an oracle. The full PPL run is slow (about 13 minutes for ctx128/2 chunks on
# this host) and is not a performance measurement.
set -euo pipefail

ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${ROOT:-$(cd "$ENGINE_DIR/.." && pwd)}"
MODEL="${MODEL:-$ROOT/workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf}"
REPO="${REPO:-$ROOT/workspace/sources/llama-opencl-exp01/repo}"
BIN_LLAMA="${BIN_LLAMA:-$ROOT/workspace/builds/llama-upstream/opencl-6d8a8886fa44/bin}"
BUILD="${BUILD:-/tmp/opencode/ihengine-build}"
OUT="${OUT:-$ROOT/workspace/diagnoses/engine-native-m1}"
TMP="${TMP:-/tmp/opencode}"
PROMPT="${PROMPT:-The quick brown fox jumps over the lazy dog. The capital of France is}"
CTX="${CTX:-128}"
STEPS="${STEPS:-4}"
CHUNKS="${CHUNKS:-2}"
CORPUS_BYTES="${CORPUS_BYTES:-2000}"

cd "$ENGINE_DIR"
cmake -S "$ENGINE_DIR" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" -j"$(nproc)"
IH="$BUILD/ihengine"
mkdir -p "$OUT" "$TMP"

g++ -O2 -std=c++17 -Wno-deprecated-declarations "$ENGINE_DIR/tools/ref_logits.cpp" \
  -I "$REPO/include" -I "$REPO/ggml/include" \
  -L "$BIN_LLAMA" -Wl,-rpath,"$(realpath "$BIN_LLAMA")" \
  -lllama -lggml -lggml-base -o "$TMP/ref_logits"

"$TMP/ref_logits" "$MODEL" "$PROMPT" "$TMP/ref_fox" $((STEPS - 1)) "$CTX"

"$IH" compare-logits --model "$MODEL" --prompt "$PROMPT" \
  --reference "$TMP/ref_fox" --context "$CTX" --steps "$STEPS" --top-k 10 \
  --output "$OUT/logits-compare-fox.json"

head -c "$CORPUS_BYTES" "$ROOT/workspace/corpora/tinyshakespeare.txt" > "$TMP/corpus.txt"
"$BIN_LLAMA/llama-perplexity" -m "$MODEL" -f "$TMP/corpus.txt" \
  --chunks "$CHUNKS" -c "$CTX" -b "$CTX" -ub "$CTX" -t 4 -ngl 0 \
  --ppl-output-type 1 > "$TMP/reference-ppl.log" 2>&1
REF_PPL="$(sed -n 's/.*Final estimate: PPL = \([0-9.]*\).*/\1/p' "$TMP/reference-ppl.log" | tail -1)"
if [[ -z "$REF_PPL" ]]; then
  echo "could not parse reference PPL; see $TMP/reference-ppl.log" >&2
  exit 1
fi

"$IH" perplexity --model "$MODEL" --corpus "$TMP/corpus.txt" \
  --context "$CTX" --chunks "$CHUNKS" --reference-ppl "$REF_PPL" \
  --output "$OUT/ppl-128-2chunks.json"

"$IH" run --model "$MODEL" --prompt "Hello world" --context 32 \
  --max-new-tokens 2 --output "$OUT/run-hello.json"

"$IH" matvec --model "$MODEL" --rows 32 --repeat 3 \
  --output "$OUT/matvec-q4k-ffn_gate.json"

echo "M1 evidence: $OUT"
