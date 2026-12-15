#!/usr/bin/env bash
set -euo pipefail
genesys_home="${GENESYS_HOME:-$HOME/.local/share/genesys-da}"
model_dir="$genesys_home/models"
mkdir -p "$model_dir"
model="$model_dir/qwen2.5-0.5b-instruct-q4_k_m.gguf"
[[ -f "$model" ]] && exit 0
curl -fL --retry 5 -C - -o "$model.part" 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf'
if ! printf '%s  %s\n' 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db "$model.part" | sha256sum -c -; then
  rm -f "$model.part"
  echo 'El modelo descargado no coincide con el SHA-256 esperado; se ha borrado el parcial.' >&2
  exit 1
fi
mv "$model.part" "$model"
