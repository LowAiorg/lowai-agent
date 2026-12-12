#!/usr/bin/env bash
# Instala JULIA Qt con el motor inference-engine en el perfil del
# usuario. No necesita sudo: usa ~/.local y usa un lanzador propio.
set -euo pipefail

project_dir="$(cd "$(dirname "$0")" && pwd)"
build="${JULIA_QT_BUILD:-$project_dir/.build/qt-cpp}"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
prefix="$data_home/julia-qt-inference-engine"
bin_dir="${XDG_BIN_HOME:-$HOME/.local/bin}"
apps_dir="$data_home/applications"

cmake -S "$project_dir/qt" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target julia-qt --parallel "${JULIA_BUILD_JOBS:-4}"
cmake --install "$build" --prefix "$prefix"
mkdir -p "$bin_dir" "$apps_dir"

cat > "$bin_dir/julia-qt-inference-engine" <<WRAPPER
#!/bin/sh
set -eu
export JULIA_ENGINE=inference-engine
exec "$prefix/bin/julia-qt" "\$@"
WRAPPER
chmod 755 "$bin_dir/julia-qt-inference-engine"

cat > "$apps_dir/julia-qt-inference-engine.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=JULIA Qt (inference-engine)
Comment=Asistente local con motor inference-engine
Exec="$bin_dir/julia-qt-inference-engine"
Icon=$prefix/share/julia/julia.jpg
Terminal=false
Categories=Utility;
StartupNotify=false
DESKTOP
chmod 644 "$apps_dir/julia-qt-inference-engine.desktop"

printf 'Instalado: %s\n' "$prefix/bin/julia-qt"
printf 'Lanzador:  %s\n' "$bin_dir/julia-qt-inference-engine"
printf 'Menú:      %s\n' "$apps_dir/julia-qt-inference-engine.desktop"
