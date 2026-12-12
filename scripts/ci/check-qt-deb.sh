#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Uso: $0 paquete.deb" >&2
    exit 2
fi
package="$(realpath "$1")"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
[[ "$(dpkg-deb -f "$package" Package)" == julia-qt ]]
dpkg-deb -f "$package" Depends | grep -qi 'libqt6widgets6'
dpkg-deb -x "$package" "$work/root"

bin="$work/root/usr/bin"
for file in julia-qt julia-dictate julia-engine-cpp julia-inference-engine julia-model-download julia-mv2-inspect; do
    test -x "$bin/$file"
done
test -s "$work/root/usr/share/doc/julia/SDD-MAESTRO.md"
test -s "$work/root/usr/share/doc/julia/SDD-OPENCL-MOE-7B.md"
test -s "$work/root/usr/share/doc/julia/inference-engine/LICENSE"
test -s "$work/root/usr/share/doc/julia/inference-engine/ORIGIN"
test -s "$work/root/usr/share/doc/julia/LICENSE-llama.cpp"
test ! -e "$bin/ihengine"
test -s "$work/root/usr/share/icons/hicolor/256x256/apps/julia.png"
grep -Fxq 'Exec=julia-qt' "$work/root/usr/share/applications/julia.desktop"
if find "$work/root" -type f \( -name '*.gguf' -o -name '*.py' -o -name 'julia-backend' \) | grep .; then
    echo "El paquete incluye pesos o componentes del MVP." >&2
    exit 1
fi

export JULIA_HOME="$work/data"
export JULIA_QT_HOME="$work/qt-data"
unset JULIA_CPP_MODEL JULIA_BACKEND JULIA_MODEL_DOWNLOADER JULIA_ENGINE
"$bin/julia-model-download" --list >"$work/catalog.json"
grep -q 'qwen2.5' "$work/catalog.json"
for engine in julia-engine-cpp julia-inference-engine; do
    if "$bin/$engine" >"$work/engine.json"; then
        echo "El motor debe informar del modelo ausente." >&2
        exit 1
    fi
    grep -q 'JULIA_CPP_MODEL' "$work/engine.json"
done
python3 "$(dirname "$0")/../../qt/tests/inference_engine_smoke.py" "$bin/julia-inference-engine"
status=0
QT_QPA_PLATFORM=offscreen timeout 5 "$bin/julia-qt" || status=$?
[[ "$status" == 124 ]]
compgen -G "$JULIA_QT_HOME/conversations/*.json" >/dev/null
