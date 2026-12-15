#!/usr/bin/env bash
# Build the binary separately with portable llama libraries before invoking this script.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")" && pwd)"
repo_dir="$project_dir"
if ! command -v cargo >/dev/null 2>&1 && [[ -x "$HOME/.cargo/bin/cargo" ]]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi
backend="${GENESYS_BACKEND_GENERIC:-$project_dir/.build/genesys-da-backend-generic}"
backend_avx2="${GENESYS_BACKEND_AVX2:-$project_dir/.build/genesys-da-backend-avx2}"
backend_cuda="${GENESYS_BACKEND_CUDA:-$project_dir/.build/genesys-da-backend-cuda}"
vosk_lib="${GENESYS_VOSK_LIB:-${GENESYS_HOME:-$HOME/.local/share/genesys-da}/python/vosk/libvosk.so}"
vosk_model="${GENESYS_VOSK_MODEL:-${GENESYS_HOME:-$HOME/.local/share/genesys-da}/models/vosk-model-small-es-0.42}"
output="${GENESYS_DEB_OUTPUT:-$project_dir/dist}"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$project_dir/Cargo.toml" | head -1)"
arch="$(dpkg --print-architecture)"
[[ "$arch" == amd64 ]] || { echo 'Este paquete incluye la biblioteca Vosk amd64; se necesita una compilación Vosk para otra arquitectura.' >&2; exit 1; }
[[ -f "$backend" && -f "$backend_avx2" && -f "$vosk_lib" && -f "$vosk_model/am/final.mdl" ]] || { echo 'Faltan el backend, libvosk o el modelo español. Consulta docs/SDD-MAESTRO.md.' >&2; exit 1; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
stage="$work/stage"
mkdir -p "$stage/DEBIAN" "$stage/usr/bin" "$stage/usr/lib/genesys-da" "$stage/usr/share/genesys-da" "$stage/usr/share/applications" "$stage/usr/share/doc/genesys-da-voz" "$stage/etc/apparmor.d"
install -m755 "$backend" "$stage/usr/lib/genesys-da/genesys-da-backend-generic"
install -m755 "$backend_avx2" "$stage/usr/lib/genesys-da/genesys-da-backend-avx2"
strip --strip-unneeded "$stage/usr/lib/genesys-da/genesys-da-backend-generic" "$stage/usr/lib/genesys-da/genesys-da-backend-avx2"
if [[ -f "$backend_cuda" ]]; then
  install -m755 "$backend_cuda" "$stage/usr/lib/genesys-da/genesys-da-backend-cuda"
  strip --strip-unneeded "$stage/usr/lib/genesys-da/genesys-da-backend-cuda"
else
  echo 'Aviso: no se incluye genesys-da-backend-cuda; el paquete será solo CPU.' >&2
fi
install -m755 "$vosk_lib" "$stage/usr/lib/genesys-da/libvosk.so"
install -m755 "$project_dir/benchmark_models.py" "$stage/usr/bin/genesys-da-benchmark"
install -m755 "$repo_dir/scripts/ci/run_model_smoke.py" "$stage/usr/bin/genesys-da-smoke"
install -m644 "$project_dir/genesys_da.py" "$project_dir/voz.py" \
  "$project_dir/conversation_store.py" "$project_dir/system_tools.py" \
  "$project_dir/agent_loop.py" "$stage/usr/lib/genesys-da/"
install -m644 "$repo_dir/memvid-agent-core/src/models_catalog.json" \
  "$stage/usr/lib/genesys-da/models_catalog.json"
cp -aL "$vosk_model" "$stage/usr/share/genesys-da/vosk-model-small-es-0.42"
find "$stage/usr/share/genesys-da/vosk-model-small-es-0.42" -type d -exec chmod 755 {} +
find "$stage/usr/share/genesys-da/vosk-model-small-es-0.42" -type f -exec chmod 644 {} +
cat > "$stage/usr/bin/genesys-da-voz" <<'LAUNCH'
#!/bin/sh
# Require all instruction sets used by the AVX2 build; otherwise use the baseline.
flags=" $(sed -n 's/^flags[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo | head -n 1) "
variant=avx2
for feature in sse4_2 avx avx2 fma f16c bmi2; do
  case "$flags" in *" $feature "*) ;; *) variant=generic ;; esac
done
export GENESYS_CPU_BACKEND="/usr/lib/genesys-da/genesys-da-backend-$variant"
export GENESYS_CUDA_BACKEND=/usr/lib/genesys-da/genesys-da-backend-cuda
export GENESYS_VOSK_LIB=/usr/lib/genesys-da/libvosk.so
export GENESYS_VOSK_MODEL=/usr/share/genesys-da/vosk-model-small-es-0.42
exec /usr/bin/python3 /usr/lib/genesys-da/genesys_da.py "$@"
LAUNCH
chmod 755 "$stage/usr/bin/genesys-da-voz"
cat > "$stage/usr/share/applications/genesys-da-voz.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=Genesys Desktop Agent
Comment=Asistente de voz local con memoria
Exec=/usr/bin/genesys-da-voz
Icon=audio-input-microphone
Terminal=false
Categories=Utility;
StartupNotify=false
DESKTOP
mkdir -p "$stage/usr/share/doc/genesys-da-voz/docs/evidencias"
install -m644 "$project_dir"/docs/*.md "$stage/usr/share/doc/genesys-da-voz/docs/"
cp -a "$project_dir/docs/evidencias/." "$stage/usr/share/doc/genesys-da-voz/docs/evidencias/"
find "$stage/usr/share/doc/genesys-da-voz/docs" -type d -exec chmod 755 {} +
find "$stage/usr/share/doc/genesys-da-voz/docs" -type f -exec chmod 644 {} +
install -m644 "$repo_dir/LICENSE" "$stage/usr/share/doc/genesys-da-voz/copyright"
/usr/bin/python3 "$project_dir/recopilar-licencias.py" "$stage/usr/share/doc/genesys-da-voz/licencias"
cat > "$stage/usr/share/doc/genesys-da-voz/THIRD-PARTY.txt" <<'LICENSES'
Vosk API 0.3.45, https://github.com/alphacep/vosk-api, Apache-2.0.
Spanish speech model vosk-model-small-es-0.42, Copyright 2022-2050 AC Technologies LLC,
https://alphacephei.com/vosk/models, Apache-2.0. Its README is included with the model.
El motor interno de Genesys Desktop Agent (memvid-agent-core, derivado de aten-ia), llama.cpp TurboQuant
y memvid-core se distribuyen bajo sus respectivas licencias; consulte los avisos incluidos.
The optional GPL-3.0-or-later epub crate is disabled in this Genesys Desktop Agent build.
LICENSES
install -m644 "$project_dir/bwrap.apparmor" "$stage/etc/apparmor.d/bwrap"
cat > "$stage/DEBIAN/postinst" <<'POSTINST'
#!/bin/sh
set -e
if [ -x /usr/sbin/apparmor_parser ]; then
  /usr/sbin/apparmor_parser -r /etc/apparmor.d/bwrap >/dev/null 2>&1 || true
fi
exit 0
POSTINST
cat > "$stage/DEBIAN/postrm" <<'POSTRM'
#!/bin/sh
set -e
if [ "$1" = "remove" ] || [ "$1" = "purge" ]; then
  rm -f /etc/apparmor.d/bwrap
  if [ -x /usr/sbin/apparmor_parser ]; then
    /usr/sbin/apparmor_parser -R /etc/apparmor.d/bwrap >/dev/null 2>&1 || true
  fi
fi
exit 0
POSTRM
chmod 755 "$stage/DEBIAN/postinst" "$stage/DEBIAN/postrm"
mkdir -p "$work/debian"
printf 'Source: genesys-da-voz\nSection: utils\nPriority: optional\nMaintainer: Dinámicas Electrónicas <dinamicas.electronicas@gmail.com>\n\nPackage: genesys-da-voz\nArchitecture: any\nDescription: Genesys Desktop Agent\n' > "$work/debian/control"
shlibdeps_args=(-e"$stage/usr/lib/genesys-da/genesys-da-backend-generic" -e"$stage/usr/lib/genesys-da/genesys-da-backend-avx2" -e"$stage/usr/lib/genesys-da/libvosk.so")
recommendations=("gnome-shell-extension-appindicator")
suggests=""
if [[ -f "$stage/usr/lib/genesys-da/genesys-da-backend-cuda" ]]; then
  # CUDA is optional: keep runtime libs as Suggests so apt never installs
  # hundreds of MB on machines without an NVIDIA GPU. Genesys Desktop Agent detects the GPU
  # and offers to install them from its settings dialog.
  shlibdeps_args+=(-e"$stage/usr/lib/genesys-da/genesys-da-backend-cuda" \
    -xlibnvidia-compute-580 -xlibcuda1 -xlibcublas12 -xlibcudart12)
  suggests="Suggests: libcudart12, libcublas12"
fi
joined="$(printf '%s, ' "${recommendations[@]}")"
recommends="Recommends: ${joined%, }"
shlibs="$(cd "$work" && dpkg-shlibdeps -O "${shlibdeps_args[@]}" | sed 's/^shlibs:Depends=//')"
size="$(du -sk "$stage/usr" | cut -f1)"
depends="$shlibs, python3, python3-gi, gir1.2-gtk-3.0, gir1.2-webkit2-4.1, libayatana-appindicator3-1, xdg-utils, git, bubblewrap, apparmor, pulseaudio-utils, speech-dispatcher, speech-dispatcher-espeak-ng, libnotify-bin"
{
  printf 'Package: genesys-da-voz\n'
  printf 'Version: %s\n' "$version"
  printf 'Architecture: %s\n' "$arch"
  printf 'Maintainer: Dinámicas Electrónicas <dinamicas.electronicas@gmail.com>\n'
  printf 'Installed-Size: %s\n' "$size"
  printf 'Depends: %s\n' "$depends"
  [[ -n "$recommends" ]] && printf '%s\n' "$recommends"
  [[ -n "$suggests" ]] && printf '%s\n' "$suggests"
  printf 'Section: utils\n'
  printf 'Priority: optional\n'
  printf 'Homepage: https://github.com/LowAiorg/genesys-da\n'
  printf 'Description: Asistente de voz local con memoria para GNOME\n'
  printf ' Genesys Desktop Agent integra voz en español y un modelo local con su motor interno.\n'
  printf ' Carga proyectos y aprende documentación en su memoria Memvid.\n'
} > "$stage/DEBIAN/control"
(cd "$stage" && find usr -type f -print0 | sort -z | xargs -0 md5sum > DEBIAN/md5sums)
chmod 755 "$stage" "$stage/DEBIAN"
mkdir -p "$output"
package="$output/genesys-da-voz_${version}_${arch}.deb"
dpkg-deb --build --root-owner-group -Zxz "$stage" "$package"
listing="$(dpkg-deb -c "$package")"
for required in \
  usr/share/doc/genesys-da-voz/docs/SDD-MAESTRO.md \
  usr/share/doc/genesys-da-voz/docs/evidencias/continuacion-sdd-verificacion.json \
  usr/share/doc/genesys-da-voz/docs/evidencias/integracion-sdd-checks.json \
  usr/bin/genesys-da-benchmark \
  usr/bin/genesys-da-smoke \
  usr/lib/genesys-da/genesys_da.py; do
  if ! grep -q " \./$required\$" <<<"$listing"; then
    echo "Falta en el paquete: $required" >&2
    exit 1
  fi
done
(cd "$output" && sha256sum "$(basename "$package")" > "$(basename "$package").sha256")
printf 'Paquete: %s\n' "$package"
printf 'SDD incluida: %s\n' "$package"
