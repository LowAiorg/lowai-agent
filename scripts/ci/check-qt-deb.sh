#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Uso: $0 paquete.deb" >&2
    exit 2
fi
package="$(realpath "$1")"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
[[ "$(dpkg-deb -f "$package" Package)" == genesys-da ]]
dpkg-deb -f "$package" Depends | grep -qi 'libqt6widgets6'
dpkg-deb -x "$package" "$work/root"

bin="$work/root/usr/bin"
for file in genesys-da genesys-da-dictate genesys-da-engine-cpp genesys-da-inference-engine genesys-da-model-download genesys-da-mv2-inspect genesys-da-memvid; do
    test -x "$bin/$file"
done
test -s "$work/root/usr/share/doc/genesys-da/SDD-MAESTRO.md"
test -s "$work/root/usr/share/doc/genesys-da/SDD-PENDIENTES.md"
test -s "$work/root/usr/share/doc/genesys-da/SDD-AGENTE.md"
test -s "$work/root/usr/share/doc/genesys-da/REGISTRO-HISTORICO.md"
test -s "$work/root/usr/share/doc/genesys-da/SMOLLM3-OPENCL.md"
test -s "$work/root/usr/share/doc/genesys-da/DEEPSEEK-V2.md"
test -s "$work/root/usr/share/doc/genesys-da/inference-engine/LICENSE"
test -s "$work/root/usr/share/doc/genesys-da/inference-engine/ORIGIN"
test -s "$work/root/usr/share/doc/genesys-da/LICENSE-llama.cpp"
test ! -e "$bin/ihengine"
test -s "$work/root/usr/share/icons/hicolor/256x256/apps/genesys-da.png"
grep -Fxq 'Exec=genesys-da' "$work/root/usr/share/applications/genesys-da.desktop"
if find "$work/root" -type f \( -name '*.gguf' -o -name '*.py' -o -name 'genesys-da-backend' \) | grep .; then
    echo "El paquete incluye pesos o componentes del MVP." >&2
    exit 1
fi

export GENESYS_HOME="$work/data"
export GENESYS_QT_HOME="$work/qt-data"
unset GENESYS_CPP_MODEL GENESYS_BACKEND GENESYS_MODEL_DOWNLOADER GENESYS_ENGINE
"$bin/genesys-da-model-download" --list >"$work/catalog.json"
grep -q 'deepseek-coder-v2-lite' "$work/catalog.json"
grep -q 'qwen2.5' "$work/catalog.json"
for engine in genesys-da-engine-cpp genesys-da-inference-engine; do
    if "$bin/$engine" >"$work/engine.json"; then
        echo "El motor debe informar del modelo ausente." >&2
        exit 1
    fi
    grep -q 'GENESYS_CPP_MODEL' "$work/engine.json"
done
python3 "$(dirname "$0")/../../qt/tests/inference_engine_smoke.py" "$bin/genesys-da-inference-engine"
"$bin/genesys-da-memvid" search --query prueba --limit 1 --memory-dir "$work/memvid-empty" >"$work/memvid.json"
grep -q '^\[\]$' "$work/memvid.json"
status=0
QT_QPA_PLATFORM=offscreen timeout 5 "$bin/genesys-da" || status=$?
[[ "$status" == 124 ]]
compgen -G "$GENESYS_QT_HOME/conversations/*.json" >/dev/null
