#!/usr/bin/env bash
# Instala JULIA Qt con el motor intelHD en el perfil del
# usuario. No necesita sudo: usa ~/.local y usa un lanzador propio.
set -euo pipefail

project_dir="$(cd "$(dirname "$0")" && pwd)"
build="${JULIA_QT_BUILD:-$project_dir/.build/qt-ih-system}"
engine_src="${JULIA_IH_ENGINE_DIR:-$project_dir/../intelhd-ia/inference engine}"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
prefix="$data_home/julia-qt-intelhd"
bin_dir="${XDG_BIN_HOME:-$HOME/.local/bin}"
apps_dir="$data_home/applications"

cmake -S "$project_dir/qt" -B "$build" \
    -DJULIA_BUILD_CPP_ENGINE=ON \
    -DJULIA_IH_ENGINE_DIR="$engine_src" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target julia-qt julia-mv2-inspect --parallel "${JULIA_BUILD_JOBS:-4}"
cmake --install "$build" --prefix "$prefix"
mkdir -p "$bin_dir" "$apps_dir"

cat > "$bin_dir/julia-qt-intelhd" <<WRAPPER
#!/bin/sh
set -eu
exec "$prefix/bin/julia-qt" "\$@"
WRAPPER
chmod 755 "$bin_dir/julia-qt-intelhd"

cat > "$apps_dir/julia-qt-intelhd.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=JULIA Qt (intelHD)
Comment=Asistente local con motor de inferencia intelHD
Exec="$bin_dir/julia-qt-intelhd"
Icon=$prefix/share/julia/julia.jpg
Terminal=false
Categories=Utility;
StartupNotify=false
DESKTOP
chmod 644 "$apps_dir/julia-qt-intelhd.desktop"

printf 'Instalado: %s\n' "$prefix/bin/julia-qt"
printf 'Lanzador:  %s\n' "$bin_dir/julia-qt-intelhd"
printf 'Menú:      %s\n' "$apps_dir/julia-qt-intelhd.desktop"
