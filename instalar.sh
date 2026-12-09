#!/usr/bin/env bash
set -euo pipefail
julia_dir="$(cd "$(dirname "$0")" && pwd)"
app_dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$app_dir"
# Desktop Exec syntax uses double quotes and backslash escaping.
escaped=${julia_dir//\\/\\\\}
escaped=${escaped//\"/\\\"}
escaped=${escaped//\$/\\\$}
escaped=${escaped//\`/\\\`}
cat > "$app_dir/julia-qt.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=JULIA
Comment=Asistente local con inferencia en C++
Exec="$escaped/iniciar.sh"
Icon=$escaped/qt/assets/Julia1.jpg
Terminal=false
Categories=Utility;
StartupNotify=false
DESKTOP
printf 'Lanzador creado: %s\n' "$app_dir/julia-qt.desktop"
