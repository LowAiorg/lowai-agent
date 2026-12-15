#!/usr/bin/env bash
# Build the CUDA backend for NVIDIA GPUs. Requires nvidia-cuda-toolkit and g++-12.
set -euo pipefail
project="$(cd "$(dirname "$0")" && pwd)"
repo="$project"
[[ "$(dpkg --print-architecture)" == amd64 ]] || { echo 'Este proceso produce binarios amd64.' >&2; exit 1; }
command -v nvcc >/dev/null || { echo 'Falta nvcc. Instala nvidia-cuda-toolkit.' >&2; exit 1; }
host_cxx="${GENESYS_CUDA_HOST_CXX:-/usr/bin/g++-12}"
[[ -x "$host_cxx" ]] || { echo "Falta el compilador CUDA host $host_cxx (instala g++-12)." >&2; exit 1; }
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader || true
arch="${GENESYS_CUDA_ARCH:-50}"
build="$project/.build/llama-cuda"
libs="$project/.build/libs-cuda"
rm -rf "$libs"
mkdir -p "$libs"
cmake -S "$repo/memvid-agent-core/llama-cpp-turboquant" -B "$build" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" \
  -DCMAKE_CUDA_HOST_COMPILER="$host_cxx" \
  -DGGML_VULKAN=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$build" --parallel "${GENESYS_BUILD_JOBS:-4}"
cuda_lib="$(find "$build" -name libggml-cuda.a -print -quit)"
[[ -n "$cuda_lib" ]] || { echo 'No se generó libggml-cuda.a.' >&2; exit 1; }
cp "$build/ggml/src/libggml.a" "$build/ggml/src/libggml-base.a" \
   "$build/ggml/src/libggml-cpu.a" "$cuda_lib" \
   "$build/src/libllama.a" "$build/common/libllama-common.a" "$libs/"
(cd "$repo/memvid-agent-core" && \
  CARGO_TARGET_DIR="$project/.build/target-cuda-$arch" \
  CARGO_BUILD_JOBS="${GENESYS_BUILD_JOBS:-4}" \
  LLAMA_LOCAL_LIBS="$libs" \
  cargo clean --release -p aten-ia >/dev/null 2>&1 || true)
(cd "$repo/memvid-agent-core" && \
  CARGO_TARGET_DIR="$project/.build/target-cuda-$arch" \
  CARGO_BUILD_JOBS="${GENESYS_BUILD_JOBS:-4}" \
  LLAMA_LOCAL_LIBS="$libs" \
  cargo build --release --locked --manifest-path "$project/Cargo.toml")
cp "$project/.build/target-cuda-$arch/release/genesys-da-backend" "$project/.build/genesys-da-backend-cuda"
printf 'Backend CUDA: %s\n' "$project/.build/genesys-da-backend-cuda"
