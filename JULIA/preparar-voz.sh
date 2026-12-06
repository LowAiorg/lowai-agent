#!/usr/bin/env bash
set -euo pipefail
julia_home="${JULIA_HOME:-$HOME/.local/share/julia}"
mkdir -p "$julia_home/python" "$julia_home/models"
python3 -m pip install --target "$julia_home/python" 'vosk==0.3.45'
if [[ ! -d "$julia_home/models/vosk-model-small-es-0.42" ]]; then
  curl -fL --retry 2 -o "$julia_home/models/vosk-es.zip" https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip
  unzip -q "$julia_home/models/vosk-es.zip" -d "$julia_home/models"
  rm "$julia_home/models/vosk-es.zip"
fi
