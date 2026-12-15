#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "$0")" && pwd)"
repo="$project"
if ! command -v cargo >/dev/null 2>&1 && [[ -x "$HOME/.cargo/bin/cargo" ]]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi
[[ "$(dpkg --print-architecture)" == amd64 ]] || { echo 'Este proceso produce binarios amd64.' >&2; exit 1; }
for variant in generic avx2; do
  build="$project/.build/llama-$variant"
  libs="$project/.build/libs-$variant"
  mkdir -p "$libs"
  extra=()
  if [[ "$variant" == generic ]]; then
    extra=(-DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_BMI2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF)
  fi
  cmake -S "$repo/memvid-agent-core/llama-cpp-turboquant" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF "${extra[@]}"
  cmake --build "$build" --parallel "${GENESYS_BUILD_JOBS:-4}"
  cp "$build/ggml/src/libggml.a" "$build/ggml/src/libggml-base.a" "$build/ggml/src/libggml-cpu.a" "$build/src/libllama.a" "$build/common/libllama-common.a" "$libs/"
  # Cargo reuses the same OUT_DIR and can keep the previous variant's link
  # inputs; clean these two packages so generic and AVX2 are really distinct.
  (cd "$repo/memvid-agent-core" && CARGO_TARGET_DIR="$repo/memvid-agent-core/target" cargo clean --release -p aten-ia -p genesys-da-backend --manifest-path "$project/Cargo.toml" >/dev/null)
  (cd "$repo/memvid-agent-core" && CARGO_BUILD_JOBS="${GENESYS_BUILD_JOBS:-4}" CARGO_TARGET_DIR="$repo/memvid-agent-core/target" LLAMA_LOCAL_LIBS="$libs" cargo build --release --locked --manifest-path "$project/Cargo.toml")
  cp "$repo/memvid-agent-core/target/release/genesys-da-backend" "$project/.build/genesys-da-backend-$variant"
done
