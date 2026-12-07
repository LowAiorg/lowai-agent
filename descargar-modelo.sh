#!/usr/bin/env bash
set -euo pipefail
julia_home="${JULIA_HOME:-$HOME/.local/share/julia}"
model_dir="$julia_home/models"
mkdir -p "$model_dir"
model="$model_dir/qwen2.5-1.5b-instruct-q4_k_m.gguf"
[[ -f "$model" ]] && exit 0
curl -fL --retry 5 -C - -o "$model.part" 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf'
if ! printf '%s  %s\n' 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e "$model.part" | sha256sum -c -; then
  rm -f "$model.part"
  echo 'El modelo descargado no coincide con el SHA-256 esperado; se ha borrado el parcial.' >&2
  exit 1
fi
mv "$model.part" "$model"
