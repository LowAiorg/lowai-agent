#!/usr/bin/env bash
# Instala JULIA con el motor inference-engine en el perfil del usuario.
# No necesita sudo: usa ~/.local y un lanzador llamado «julia».
set -euo pipefail

project_dir="$(cd "$(dirname "$0")" && pwd)"
build="${JULIA_QT_BUILD:-$project_dir/.build/qt-cpp}"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
prefix="$data_home/julia"
bin_dir="${XDG_BIN_HOME:-$HOME/.local/bin}"
apps_dir="$data_home/applications"

cmake -S "$project_dir/qt" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target julia-qt --parallel "${JULIA_BUILD_JOBS:-4}"
cmake --install "$build" --prefix "$prefix"
mkdir -p "$bin_dir" "$apps_dir"

cat > "$bin_dir/julia" <<WRAPPER
#!/bin/sh
set -eu
export JULIA_ENGINE=inference-engine
exec "$prefix/bin/julia" "\$@"
WRAPPER
chmod 755 "$bin_dir/julia"

cat > "$apps_dir/julia.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Julia
Comment=Asistente local con motor inference-engine
Exec="$bin_dir/julia"
Icon=$prefix/share/julia/julia.jpg
Terminal=false
Categories=Utility;
StartupNotify=false
DESKTOP
chmod 644 "$apps_dir/julia.desktop"

printf 'Instalado: %s\n' "$prefix/bin/julia"
printf 'Lanzador:  %s\n' "$bin_dir/julia"
printf 'Menú:      %s\n' "$apps_dir/julia.desktop"
