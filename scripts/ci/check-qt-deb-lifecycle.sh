#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

if [[ $# != 2 ]]; then
    echo "Uso: $0 paquete-anterior.deb paquete-nuevo.deb" >&2
    exit 2
fi

old="$(realpath "$1")"
new="$(realpath "$2")"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
root="$work/root"
mkdir -p "$root"

file_list() {
    dpkg-deb -c "$1" | awk '{print $6}' | sed 's#^\./##' |
        grep -v '^$' | grep -v '/$' | sort
}

old_version="$(dpkg-deb -f "$old" Version)"
new_version="$(dpkg-deb -f "$new" Version)"
[[ "$old_version" != "$new_version" ]]

file_list "$old" >"$work/old.list"
file_list "$new" >"$work/new.list"
comm -23 "$work/old.list" "$work/new.list" >"$work/removed"
comm -13 "$work/old.list" "$work/new.list" >"$work/added"
while IFS= read -r file; do
    [[ "$file" == usr/share/doc/genesys-da/SDD-OPENCL-MOE-7B.md ]] ||
        { echo "Eliminación inesperada en el paquete: $file" >&2; exit 1; }
done <"$work/removed"
while IFS= read -r file; do
    case "$file" in
        usr/share/doc/genesys-da/REGISTRO-HISTORICO.md) ;;
        usr/share/doc/genesys-da/SDD-PENDIENTES.md|usr/share/doc/genesys-da/SDD-AGENTE.md|usr/share/doc/genesys-da/DEEPSEEK-V2.md) ;;
        usr/share/doc/genesys-da/SMOLLM3-OPENCL.md|usr/share/doc/genesys-da/evidencias/smollm3-opencl-2026-12-15.json|usr/share/doc/genesys-da/evidencias/smollm3-opencl-2026-12-15-experimentos.jsonl) ;;
        usr/share/doc/genesys-da/evidencias/latencia-2026-12-14/*.jsonl|usr/share/doc/genesys-da/evidencias/latencia-2026-12-14/huellas.json) ;;
        usr/share/doc/genesys-da/evidencias/latencia-2026-12-15/control-cpu-*.jsonl) ;;
        usr/share/doc/genesys-da/evidencias/latencia-2026-12-15/pruebas-largas-2026-12-15.json|usr/share/doc/genesys-da/evidencias/latencia-2026-12-15/documentos-sinteticos-2026-12-15.json|usr/share/doc/genesys-da/evidencias/latencia-2026-12-15/chat-publico-fijo-2026-12-15.json|usr/share/doc/genesys-da/evidencias/latencia-2026-12-15/chat-documento-activo-2026-12-15.json) ;;
        usr/share/doc/genesys-da/evidencias/pendientes-2026-12-15.json|usr/share/doc/genesys-da/evidencias/m06-matriz-modelos-2026-12-16.json) ;;
        usr/bin/genesys-da-memvid) ;;
        *) echo "Archivo nuevo inesperado en el paquete: $file" >&2; exit 1 ;;
    esac
done <"$work/added"

dpkg-deb -x "$old" "$root"
dpkg-deb -x "$new" "$root"
# Extraction alone leaves files that dpkg removes during an upgrade.
while IFS= read -r file; do
    rm -- "$root/$file"
done <"$work/removed"
[[ "$(dpkg-deb -f "$new" Version)" == "$new_version" ]]
test -x "$root/usr/bin/genesys-da"
test -x "$root/usr/bin/genesys-da-inference-engine"
test -x "$root/usr/bin/genesys-da-memvid"
test -s "$root/usr/share/doc/genesys-da/SDD-MAESTRO.md"
test -s "$root/usr/share/doc/genesys-da/SDD-PENDIENTES.md"
test -s "$root/usr/share/doc/genesys-da/SDD-AGENTE.md"
test -s "$root/usr/share/doc/genesys-da/REGISTRO-HISTORICO.md"
test -s "$root/usr/share/doc/genesys-da/SMOLLM3-OPENCL.md"
test -s "$root/usr/share/doc/genesys-da/DEEPSEEK-V2.md"
test ! -e "$root/usr/share/doc/genesys-da/SDD-OPENCL-MOE-7B.md"

# Uninstall: remove every file owned by the new package and leave no files.
while IFS= read -r file; do
    [[ -z "$file" ]] && continue
    rm -f -- "$root/$file"
done <"$work/new.list"
if find "$root" -type f | grep -q .; then
    echo "Quedaron archivos tras la desinstalación:" >&2
    find "$root" -type f >&2
    exit 1
fi
if find "$root" -type f \( -name '*.gguf' -o -name '*.py' -o -name 'genesys-da-backend' \) | grep -q .; then
    echo "El paquete contiene pesos o componentes no permitidos." >&2
    exit 1
fi

echo "lifecycle OK: $old_version -> $new_version; $(wc -l <"$work/new.list") archivos"
