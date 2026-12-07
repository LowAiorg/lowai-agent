#!/usr/bin/env bash
set -euo pipefail
julia_dir="$(cd "$(dirname "$0")" && pwd)"
backend="$julia_dir/target/debug/julia-backend"
# Cargo's incremental build is cheap when current and prevents an existing
# debug executable from masking source changes.
(cd "$julia_dir" && CARGO_TARGET_DIR="$julia_dir/target" cargo build --manifest-path "$julia_dir/Cargo.toml" --locked)
export JULIA_CPU_BACKEND="$backend"
export JULIA_CUDA_BACKEND="$julia_dir/.build/julia-backend-cuda"
exec /usr/bin/python3 "$julia_dir/julia.py"
