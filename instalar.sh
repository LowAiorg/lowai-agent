#!/usr/bin/env bash
set -euo pipefail
genesys_dir="$(cd "$(dirname "$0")" && pwd)"
app_dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$app_dir"
# Desktop Exec syntax uses double quotes and backslash escaping.
escaped=${genesys_dir//\\/\\\\}
escaped=${escaped//\"/\\\"}
escaped=${escaped//\$/\\\$}
escaped=${escaped//\`/\\\`}
cat > "$app_dir/genesys-da.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=LowAI Agent
Comment=Agente local de IA con inferencia y memoria privadas
Exec="$escaped/iniciar.sh"
Icon=$escaped/qt/assets/genesys-avatar-found.png
Terminal=false
Categories=Utility;
StartupNotify=false
DESKTOP
printf 'Lanzador creado: %s\n' "$app_dir/genesys-da.desktop"
