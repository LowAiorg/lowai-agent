#!/usr/bin/env bash
# Emit a Markdown bundle of Genesys Desktop Agent files to feed a language model.
#
# Usage:
#   scripts/export-context.sh [minimal|app|engine|docs|full] [output.md]
#
# Default output: dist/contexto-genesys-da-<mode>.md
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:-minimal}"
OUTPUT="${2:-$ROOT/dist/contexto-genesys-da-$MODE.md}"

files=()
case "$MODE" in
  minimal)
    files=(docs/SDD-MAESTRO.md iniciar.sh qt/CMakeLists.txt qt/engine/CMakeLists.txt)
    ;;
  app)
    files=(docs/SDD-MAESTRO.md iniciar.sh instalar.sh qt/CMakeLists.txt qt/src/*.h qt/src/*.cpp qt/tests/*.cpp)
    ;;
  engine)
    files=(docs/SDD-MAESTRO.md qt/engine/CMakeLists.txt qt/engine/*.h qt/engine/*.cpp
           memvid-agent-core/src/models_catalog.json)
    ;;
  docs)
    files=(docs/SDD-MAESTRO.md)
    ;;
  full)
    files=(docs/SDD-MAESTRO.md)
    while IFS= read -r -d '' file; do
      [[ "$file" == docs/SDD-MAESTRO.md ]] || files+=("$file")
    done < <(git ls-files -z -- . | grep -zvE '(^|/)(llama-cpp-turboquant|evidencias)/')
    ;;
  *)
    echo "Uso: $0 [minimal|app|engine|docs|full] [salida.md]" >&2
    exit 2
    ;;
esac

filtered=()
for file in "${files[@]}"; do
  [[ -f "$ROOT/$file" ]] || continue
  case "$file" in
    *llama-cpp-turboquant*|docs/evidencias/*|target/*|.build/*|dist/*) continue ;;
    *.gguf|*.mv2|*.deb|*.sha256|*.png|*.jpg|*.jpeg|*.gif|*.pdf|*.so|*.a|*.o|*.rlib|*.rmeta|*.pyc|Cargo.lock|memvid-agent-core/Cargo.lock) continue ;;
  esac
  filtered+=("$file")
done
files=("${filtered[@]}")

if [[ ${#files[@]} -eq 0 ]]; then
  echo "No hay archivos que incluir para el modo $MODE." >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT")"
{
  echo "# Contexto de Genesys Desktop Agent"
  echo
  echo "- Modo: \`$MODE\`"
  echo "- Commit: \`$(git rev-parse --short HEAD 2>/dev/null || echo desconocido)\`"
  echo "- Fecha: $(date -Iseconds)"
  echo "- Archivos: ${#files[@]}"
  echo
  echo "> Bundle generado por \`scripts/export-context.sh\` para pasarlo a un modelo."
  echo
  for file in "${files[@]}"; do
    echo "## \`$file\`"
    echo
    case "$file" in
      *.py) lang=python ;;
      *.rs) lang=rust ;;
      *.sh) lang=bash ;;
      *.toml) lang=toml ;;
      *.json) lang=json ;;
      *.yml|*.yaml) lang=yaml ;;
      *.md) lang=markdown ;;
      *.h) lang=c ;;
      *) lang=text ;;
    esac
    echo "\`\`\`$lang"
    cat "$file"
    echo "\`\`\`"
    echo
  done
} > "$OUTPUT"

bytes="$(wc -c < "$OUTPUT")"
tokens=$((bytes / 4))
echo "Contexto: $OUTPUT"
echo "Archivos: ${#files[@]} · $bytes bytes · ~$tokens tokens (estimación bytes/4)"
