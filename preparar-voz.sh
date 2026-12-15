#!/usr/bin/env bash
set -euo pipefail
genesys_home="${GENESYS_HOME:-$HOME/.local/share/genesys-da}"
mkdir -p "$genesys_home/python" "$genesys_home/models"
python3 -m pip install --target "$genesys_home/python" 'vosk==0.3.45'
if [[ ! -d "$genesys_home/models/vosk-model-small-es-0.42" ]]; then
  curl -fL --retry 2 -o "$genesys_home/models/vosk-es.zip" https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip
  unzip -q "$genesys_home/models/vosk-es.zip" -d "$genesys_home/models"
  rm "$genesys_home/models/vosk-es.zip"
fi
