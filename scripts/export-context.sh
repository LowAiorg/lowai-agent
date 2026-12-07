#!/usr/bin/env bash
# Emit a Markdown bundle of JULIA files to feed a language model.
#
# Usage:
#   scripts/export-context.sh [minimal|app|engine|docs|full] [output.md]
#
# Default output: dist/contexto-julia-<mode>.md
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:-minimal}"
OUTPUT="${2:-$ROOT/dist/contexto-julia-$MODE.md}"

files=()
case "$MODE" in
  minimal)
    files=(
      README.md docs/GUIA-USUARIO.md docs/ARQUITECTURA.md docs/DESARROLLO.md
      docs/CONTEXTO-MODELO.md
      Cargo.toml src/main.rs
      julia.py system_tools.py agent_loop.py conversation_store.py voz.py
      memvid-agent-core/Cargo.toml memvid-agent-core/config.example.json
    )
    ;;
  app)
    files=(
      README.md docs/GUIA-USUARIO.md docs/ARQUITECTURA.md docs/DESARROLLO.md
      docs/CONTEXTO-MODELO.md
      Cargo.toml src/main.rs
      julia.py system_tools.py agent_loop.py conversation_store.py voz.py
      benchmark_models.py recopilar-licencias.py
      memvid-agent-core/Cargo.toml memvid-agent-core/config.example.json
      tests/*.py
      scripts/ci/*.py scripts/ci/*.sh
      scripts/export-context.sh
      compilar-gpu.sh compilar-portable.sh crear-deb.sh descargar-modelo.sh
      iniciar.sh instalar.sh preparar-voz.sh
      .github/workflows/*.yml .gitea/workflows/*.yml
    )
    ;;
  engine)
    files=(
      memvid-agent-core/Cargo.toml memvid-agent-core/build.rs
      memvid-agent-core/wrapper.h memvid-agent-core/config.example.json
      memvid-agent-core/rustfmt.toml
      memvid-agent-core/src/*.rs
      memvid-agent-core/src/*/*.rs
      memvid-agent-core/tests/*.rs
    )
    ;;
  docs)
    files=(
      README.md docs/README.md
      docs/GUIA-USUARIO.md docs/ARQUITECTURA.md docs/DESARROLLO.md
      docs/CONTEXTO-MODELO.md
      docs/SDD-COMPATIBILIDAD-Y-BENCHMARK.md
      docs/PLAN-PRUEBAS-Y-TRAZABILIDAD.md
      docs/LICENCIAS-MODELOS.md
    )
    ;;
  full)
    while IFS= read -r -d '' file; do
      files+=("$file")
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
  echo "# Contexto de JULIA"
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
