#!/usr/bin/env bash
# Build the binary separately with portable llama libraries before invoking this script.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")" && pwd)"
repo_dir="$project_dir"
backend="${JULIA_BACKEND_GENERIC:-$project_dir/.build/julia-backend-generic}"
backend_avx2="${JULIA_BACKEND_AVX2:-$project_dir/.build/julia-backend-avx2}"
backend_cuda="${JULIA_BACKEND_CUDA:-$project_dir/.build/julia-backend-cuda}"
vosk_lib="${JULIA_VOSK_LIB:-${JULIA_HOME:-$HOME/.local/share/julia}/python/vosk/libvosk.so}"
vosk_model="${JULIA_VOSK_MODEL:-${JULIA_HOME:-$HOME/.local/share/julia}/models/vosk-model-small-es-0.42}"
output="${JULIA_DEB_OUTPUT:-$project_dir/dist}"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$project_dir/Cargo.toml" | head -1)"
arch="$(dpkg --print-architecture)"
[[ "$arch" == amd64 ]] || { echo 'Este paquete incluye la biblioteca Vosk amd64; se necesita una compilación Vosk para otra arquitectura.' >&2; exit 1; }
[[ -f "$backend" && -f "$backend_avx2" && -f "$vosk_lib" && -f "$vosk_model/am/final.mdl" ]] || { echo 'Faltan el backend, libvosk o el modelo español. Consulta README.md.' >&2; exit 1; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
stage="$work/stage"
mkdir -p "$stage/DEBIAN" "$stage/usr/bin" "$stage/usr/lib/julia" "$stage/usr/share/julia" "$stage/usr/share/applications" "$stage/usr/share/doc/julia-voz" "$stage/etc/apparmor.d"
install -m755 "$backend" "$stage/usr/lib/julia/julia-backend-generic"
install -m755 "$backend_avx2" "$stage/usr/lib/julia/julia-backend-avx2"
strip --strip-unneeded "$stage/usr/lib/julia/julia-backend-generic" "$stage/usr/lib/julia/julia-backend-avx2"
if [[ -f "$backend_cuda" ]]; then
  install -m755 "$backend_cuda" "$stage/usr/lib/julia/julia-backend-cuda"
  strip --strip-unneeded "$stage/usr/lib/julia/julia-backend-cuda"
else
  echo 'Aviso: no se incluye julia-backend-cuda; el paquete será solo CPU.' >&2
fi
install -m755 "$vosk_lib" "$stage/usr/lib/julia/libvosk.so"
install -m755 "$project_dir/benchmark_models.py" "$stage/usr/bin/julia-benchmark"
install -m755 "$repo_dir/scripts/ci/run_model_smoke.py" "$stage/usr/bin/julia-smoke"
install -m644 "$project_dir/julia.py" "$project_dir/voz.py" \
  "$project_dir/conversation_store.py" "$project_dir/system_tools.py" \
  "$project_dir/agent_loop.py" "$stage/usr/lib/julia/"
install -m644 "$repo_dir/memvid-agent-core/src/models_catalog.json" \
  "$stage/usr/lib/julia/models_catalog.json"
cp -aL "$vosk_model" "$stage/usr/share/julia/vosk-model-small-es-0.42"
find "$stage/usr/share/julia/vosk-model-small-es-0.42" -type d -exec chmod 755 {} +
find "$stage/usr/share/julia/vosk-model-small-es-0.42" -type f -exec chmod 644 {} +
cat > "$stage/usr/bin/julia-voz" <<'LAUNCH'
#!/bin/sh
# Require all instruction sets used by the AVX2 build; otherwise use the baseline.
flags=" $(sed -n 's/^flags[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo | head -n 1) "
variant=avx2
for feature in sse4_2 avx avx2 fma f16c bmi2; do
  case "$flags" in *" $feature "*) ;; *) variant=generic ;; esac
done
export JULIA_CPU_BACKEND="/usr/lib/julia/julia-backend-$variant"
export JULIA_CUDA_BACKEND=/usr/lib/julia/julia-backend-cuda
export JULIA_VOSK_LIB=/usr/lib/julia/libvosk.so
export JULIA_VOSK_MODEL=/usr/share/julia/vosk-model-small-es-0.42
exec /usr/bin/python3 /usr/lib/julia/julia.py "$@"
LAUNCH
chmod 755 "$stage/usr/bin/julia-voz"
cat > "$stage/usr/share/applications/julia-voz.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=JULIA
Comment=Asistente de voz local con memoria
Exec=/usr/bin/julia-voz
Icon=audio-input-microphone
Terminal=false
Categories=Utility;
StartupNotify=false
DESKTOP
readme="$project_dir/README.md"
[[ -f "$readme" ]] || readme="$repo_dir/README.md"
install -m644 "$readme" "$stage/usr/share/doc/julia-voz/README.md"
mkdir -p "$stage/usr/share/doc/julia-voz/docs/evidencias"
install -m644 "$project_dir"/docs/*.md "$stage/usr/share/doc/julia-voz/docs/"
cp -a "$project_dir/docs/evidencias/." "$stage/usr/share/doc/julia-voz/docs/evidencias/"
find "$stage/usr/share/doc/julia-voz/docs" -type d -exec chmod 755 {} +
find "$stage/usr/share/doc/julia-voz/docs" -type f -exec chmod 644 {} +
install -m644 "$repo_dir/LICENSE" "$stage/usr/share/doc/julia-voz/copyright"
/usr/bin/python3 "$project_dir/recopilar-licencias.py" "$stage/usr/share/doc/julia-voz/licencias"
cat > "$stage/usr/share/doc/julia-voz/THIRD-PARTY.txt" <<'LICENSES'
Vosk API 0.3.45, https://github.com/alphacep/vosk-api, Apache-2.0.
Spanish speech model vosk-model-small-es-0.42, Copyright 2022-2050 AC Technologies LLC,
https://alphacephei.com/vosk/models, Apache-2.0. Its README is included with the model.
El motor interno de JULIA (memvid-agent-core, derivado de aten-ia), llama.cpp TurboQuant
y memvid-core se distribuyen bajo sus respectivas licencias; consulte los avisos incluidos.
The optional GPL-3.0-or-later epub crate is disabled in this JULIA build.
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
printf 'Source: julia-voz\nSection: utils\nPriority: optional\nMaintainer: Dinámicas Electrónicas <dinamicas.electronicas@gmail.com>\n\nPackage: julia-voz\nArchitecture: any\nDescription: JULIA\n' > "$work/debian/control"
shlibdeps_args=(-e"$stage/usr/lib/julia/julia-backend-generic" -e"$stage/usr/lib/julia/julia-backend-avx2" -e"$stage/usr/lib/julia/libvosk.so")
recommendations=("gnome-shell-extension-appindicator")
suggests=""
if [[ -f "$stage/usr/lib/julia/julia-backend-cuda" ]]; then
  # CUDA is optional: keep runtime libs as Suggests so apt never installs
  # hundreds of MB on machines without an NVIDIA GPU. JULIA detects the GPU
  # and offers to install them from its settings dialog.
  shlibdeps_args+=(-e"$stage/usr/lib/julia/julia-backend-cuda" \
    -xlibnvidia-compute-580 -xlibcuda1 -xlibcublas12 -xlibcudart12)
  suggests="Suggests: libcudart12, libcublas12"
fi
joined="$(printf '%s, ' "${recommendations[@]}")"
recommends="Recommends: ${joined%, }"
shlibs="$(cd "$work" && dpkg-shlibdeps -O "${shlibdeps_args[@]}" | sed 's/^shlibs:Depends=//')"
size="$(du -sk "$stage/usr" | cut -f1)"
depends="$shlibs, python3, python3-gi, gir1.2-gtk-3.0, gir1.2-webkit2-4.1, libayatana-appindicator3-1, xdg-utils, git, bubblewrap, apparmor, pulseaudio-utils, speech-dispatcher, speech-dispatcher-espeak-ng, libnotify-bin"
{
  printf 'Package: julia-voz\n'
  printf 'Version: %s\n' "$version"
  printf 'Architecture: %s\n' "$arch"
  printf 'Maintainer: Dinámicas Electrónicas <dinamicas.electronicas@gmail.com>\n'
  printf 'Installed-Size: %s\n' "$size"
  printf 'Depends: %s\n' "$depends"
  [[ -n "$recommends" ]] && printf '%s\n' "$recommends"
  [[ -n "$suggests" ]] && printf '%s\n' "$suggests"
  printf 'Section: utils\n'
  printf 'Priority: optional\n'
  printf 'Homepage: https://github.com/lordpietre/julia\n'
  printf 'Description: Asistente de voz local con memoria para GNOME\n'
  printf ' JULIA integra voz en español y un modelo local con su motor interno.\n'
  printf ' Carga proyectos y aprende documentación en su memoria Memvid.\n'
} > "$stage/DEBIAN/control"
(cd "$stage" && find usr -type f -print0 | sort -z | xargs -0 md5sum > DEBIAN/md5sums)
chmod 755 "$stage" "$stage/DEBIAN"
mkdir -p "$output"
package="$output/julia-voz_${version}_${arch}.deb"
dpkg-deb --build --root-owner-group -Zxz "$stage" "$package"
listing="$(dpkg-deb -c "$package")"
for required in \
  usr/share/doc/julia-voz/docs/SDD-COMPATIBILIDAD-Y-BENCHMARK.md \
  usr/share/doc/julia-voz/docs/PLAN-PRUEBAS-Y-TRAZABILIDAD.md \
  usr/share/doc/julia-voz/docs/LICENCIAS-MODELOS.md \
  usr/share/doc/julia-voz/docs/evidencias/continuacion-sdd-verificacion.json \
  usr/share/doc/julia-voz/docs/evidencias/integracion-sdd-checks.json \
  usr/bin/julia-benchmark \
  usr/bin/julia-smoke \
  usr/lib/julia/julia.py; do
  if ! grep -q " \./$required\$" <<<"$listing"; then
    echo "Falta en el paquete: $required" >&2
    exit 1
  fi
done
(cd "$output" && sha256sum "$(basename "$package")" > "$(basename "$package").sha256")
printf 'Paquete: %s\n' "$package"
printf 'SDD incluida: %s\n' "$package"
