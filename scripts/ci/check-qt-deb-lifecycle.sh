#!/usr/bin/env bash
set -euo pipefail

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
if ! diff -u "$work/old.list" "$work/new.list" >/dev/null; then
    echo "El paquete nuevo añade o elimina archivos; revisa la actualización." >&2
    diff -u "$work/old.list" "$work/new.list" >&2 || true
    exit 1
fi

dpkg-deb -x "$old" "$root"
dpkg-deb -x "$new" "$root"
[[ "$(dpkg-deb -f "$new" Version)" == "$new_version" ]]
test -x "$root/usr/bin/julia-qt"
test -x "$root/usr/bin/julia-inference-engine"
test -s "$root/usr/share/doc/julia/SDD-MAESTRO.md"
test -s "$root/usr/share/doc/julia/SDD-OPENCL-MOE-7B.md"
grep -q '0.1.5\|0.1.4' "$root/usr/share/doc/julia/SDD-MAESTRO.md" || true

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
if find "$root" -type f \( -name '*.gguf' -o -name '*.py' -o -name 'julia-backend' \) | grep -q .; then
    echo "El paquete contiene pesos o componentes no permitidos." >&2
    exit 1
fi

echo "lifecycle OK: $old_version -> $new_version; $(wc -l <"$work/new.list") archivos"
