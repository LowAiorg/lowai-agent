#!/usr/bin/env bash
# Reproducible CPU baseline + thread sweep for SDD_RENDIMIENTO_PORTABLE.md.
#
# Runs ihengine (CPU quantized) and, optionally, the pinned llama.cpp
# llama-bench build with the same model, pp/tg lengths and thread counts.
# Configurations are interleaved over several rounds and the order rotates
# each round, so a transient load hits every configuration similarly.
# Everything is written as JSON evidence plus a summary; nothing is promoted.
#
# Usage:
#   tools/baseline_sweep.sh                 # 7B/8B, 4/8/12/24 threads, pp128/tg128
#   SMOKE=1 tools/baseline_sweep.sh         # tiny smoke run
#   THREADS_LIST="12 24" RUN_LLAMA=0 tools/baseline_sweep.sh
set -euo pipefail

ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${ROOT:-$(cd "$ENGINE_DIR/.." && pwd)}"
BUILD="${BUILD:-$ENGINE_DIR/build}"
OUT="${OUT:-$ROOT/workspace/diagnoses/baseline-portable-$(date +%Y%m%d-%H%M%S)}"
MODELS="${MODELS:-$ROOT/workspace/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf $ROOT/workspace/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf}"
THREADS_LIST="${THREADS_LIST:-4 8 12 24}"
ROUNDS="${ROUNDS:-3}"
PP="${PP:-128}"
TG="${TG:-128}"
CONTEXT="${CONTEXT:-256}"
PROMPT="${PROMPT:-The quick brown fox jumps over the lazy dog. The capital of France is}"
LLAMA_BENCH="${LLAMA_BENCH:-$ROOT/workspace/builds/llama-upstream/cpu-6d8a8886fa44/bin/llama-bench}"
RUN_LLAMA="${RUN_LLAMA:-1}"
AFFINITY_THREADS="${AFFINITY_THREADS:-12}"
REBUILD="${REBUILD:-1}"
SMOKE="${SMOKE:-0}"

if [[ "$SMOKE" == "1" ]]; then
  PP=8
  TG=4
  CONTEXT=32
  ROUNDS=1
  THREADS_LIST="4 24"
fi

if (( PP + TG > CONTEXT )); then
  echo "CONTEXT must be >= PP + TG" >&2
  exit 2
fi

# One logical CPU per physical core, from the kernel's topology view.
if command -v lscpu >/dev/null 2>&1; then
  PHYSICAL_CPUS="$(
    lscpu -p=CPU,CORE,SOCKET | grep -v '^#' |
      awk -F, '!seen[$3":"$2]++ {print $1}' | paste -sd, -
  )"
else
  PHYSICAL_CPUS="0-$(( $(nproc) / 2 - 1 ))"
fi

mkdir -p "$OUT/ihengine" "$OUT/llama" "$OUT/logs"

if [[ "$REBUILD" == "1" ]]; then
  cmake --build "$BUILD" -j"$(nproc)" >/dev/null
fi

round_tag() { printf 'r%02d' "$1"; }

run_engine() {
  local model="$1" threads="$2" affinity="$3" round="$4"
  local slug tag evidence log
  slug="$(basename "$model" .gguf)"
  tag="${slug}-t${threads}-${affinity}-$(round_tag "$round")"
  evidence="$OUT/ihengine/$tag.json"
  log="$OUT/logs/$tag.engine.log"
  echo "[engine] round=$round threads=$threads affinity=$affinity $(basename "$model")" >&2
  if [[ "$affinity" == "physical" ]]; then
    IH_CPU_THREADS="$threads" taskset -c "$PHYSICAL_CPUS" \
      "$BUILD/ihengine" bench --model "$model" --prompt "$PROMPT" \
      --backend cpu --cpu-quantized --context "$CONTEXT" --pp "$PP" --tg "$TG" \
      --repeat 1 --output "$evidence" >"$log" 2>&1
  else
    IH_CPU_THREADS="$threads" \
      "$BUILD/ihengine" bench --model "$model" --prompt "$PROMPT" \
      --backend cpu --cpu-quantized --context "$CONTEXT" --pp "$PP" --tg "$TG" \
      --repeat 1 --output "$evidence" >"$log" 2>&1
  fi
  tail -n 3 "$log" >&2
}

run_llama() {
  local model="$1" threads="$2" affinity="$3" round="$4"
  local slug tag out log
  slug="$(basename "$model" .gguf)"
  tag="${slug}-t${threads}-${affinity}-$(round_tag "$round")"
  out="$OUT/llama/$tag.json"
  log="$OUT/logs/$tag.llama.log"
  if [[ ! -x "$LLAMA_BENCH" ]]; then
    echo "[llama] missing $LLAMA_BENCH; skipping" >&2
    return 0
  fi
  echo "[llama] round=$round threads=$threads affinity=$affinity $(basename "$model")" >&2
  if [[ "$affinity" == "physical" ]]; then
    taskset -c "$PHYSICAL_CPUS" "$LLAMA_BENCH" -m "$model" -p "$PP" -n "$TG" \
      -t "$threads" -r 1 -ngl 0 -o json >"$out" 2>"$log"
  else
    "$LLAMA_BENCH" -m "$model" -p "$PP" -n "$TG" -t "$threads" -r 1 -ngl 0 \
      -o json >"$out" 2>"$log"
  fi
  tail -n 1 "$log" >&2
}

# Stable configuration list per model, rotated by round.
configs() {
  local item
  for item in $THREADS_LIST; do echo "${item}:all"; done
  echo "${AFFINITY_THREADS}:physical"
}

for model in $MODELS; do
  [[ -f "$model" ]] || { echo "missing model: $model" >&2; exit 3; }
  mapfile -t CONFIGS < <(configs)
  count=${#CONFIGS[@]}
  for ((round = 1; round <= ROUNDS; ++round)); do
    offset=$(( (round - 1) % count ))
    for ((index = 0; index < count; ++index)); do
      entry="${CONFIGS[$(( (index + offset) % count ))]}"
      threads="${entry%%:*}"
      affinity="${entry##*:}"
      run_engine "$model" "$threads" "$affinity" "$round"
      if [[ "$RUN_LLAMA" == "1" ]]; then
        run_llama "$model" "$threads" "$affinity" "$round"
      fi
    done
  done
done

python3 "$ENGINE_DIR/tools/baseline_summary.py" \
  --out "$OUT" --pp "$PP" --tg "$TG" --rounds "$ROUNDS" \
  --threads "$THREADS_LIST" --physical-cpus "$PHYSICAL_CPUS" \
  --affinity-threads "$AFFINITY_THREADS"

echo "baseline evidence: $OUT"
