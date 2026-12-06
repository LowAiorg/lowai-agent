#!/usr/bin/env bash
set -euo pipefail
julia_dir="$(cd "$(dirname "$0")" && pwd)"
backend="$julia_dir/../memvid-agent-core/target/debug/julia-backend"
if [[ ! -x "$backend" ]]; then
  (cd "$julia_dir/../memvid-agent-core" && CARGO_TARGET_DIR="$julia_dir/../memvid-agent-core/target" cargo build --manifest-path "$julia_dir/Cargo.toml" --locked)
fi
export JULIA_CPU_BACKEND="$backend"
export JULIA_CUDA_BACKEND="$julia_dir/.build/julia-backend-cuda"
exec /usr/bin/python3 "$julia_dir/julia.py"
