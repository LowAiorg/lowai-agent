#!/usr/bin/env bash
# Instala Genesys Desktop Agent con el motor inference-engine en el perfil del usuario.
# No necesita sudo: usa ~/.local y un lanzador llamado «genesys-da».
set -euo pipefail

project_dir="$(cd "$(dirname "$0")" && pwd)"
build="${GENESYS_QT_BUILD:-$project_dir/.build/qt-cpp}"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
prefix="$data_home/genesys-da"
bin_dir="${XDG_BIN_HOME:-$HOME/.local/bin}"
apps_dir="$data_home/applications"

cmake -S "$project_dir/qt" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target genesys-da-qt --parallel "${GENESYS_BUILD_JOBS:-4}"
cmake --install "$build" --prefix "$prefix"
mkdir -p "$bin_dir" "$apps_dir"

cat > "$bin_dir/genesys-da" <<WRAPPER
#!/bin/sh
set -eu
export GENESYS_ENGINE=inference-engine
exec "$prefix/bin/genesys-da" "\$@"
WRAPPER
chmod 755 "$bin_dir/genesys-da"

cat > "$apps_dir/genesys-da.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Genesys Desktop Agent
Comment=Asistente local con motor inference-engine
Exec="$bin_dir/genesys-da"
Icon=$prefix/share/genesys-da/genesys-da.png
Terminal=false
Categories=Utility;
StartupNotify=false
DESKTOP
chmod 644 "$apps_dir/genesys-da.desktop"

printf 'Instalado: %s\n' "$prefix/bin/genesys-da"
printf 'Lanzador:  %s\n' "$bin_dir/genesys-da"
printf 'Menú:      %s\n' "$apps_dir/genesys-da.desktop"
