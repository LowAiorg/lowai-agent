# Contexto para pasar JULIA a un modelo

Este documento indica qué archivos conviene pasar a un modelo de lenguaje y
cómo generar un único Markdown con ellos. La estimación de tokens es
aproximada (`bytes / 4`); el español y el código pueden desviarse.

Para generar el bundle:

```bash
scripts/export-context.sh minimal   # ~82k tokens
scripts/export-context.sh app       # ~138k tokens
scripts/export-context.sh engine    # ~153k tokens
scripts/export-context.sh docs      # ~32k tokens
scripts/export-context.sh full      # ~303k tokens
```

La salida por defecto es `dist/contexto-julia-<modo>.md` y no se versiona.

---

## 1. Recomendación según el contexto del modelo

| Contexto del modelo | Conjunto recomendado |
|---:|---|
| 32k–64k | `docs` + `src/main.rs` + `agent_loop.py` + `Cargo.toml` + `config.example.json` |
| 128k | `minimal` (app + documentación clave) |
| 200k | `app` (app + pruebas + scripts + CI) |
| 256k+ | `engine` o `full` |

Para una revisión de código concreta, pasa solo los archivos afectados y el
documento de arquitectura. Para una revisión de producto, usa `docs`.

---

## 2. Conjunto `minimal` (~82k tokens)

Incluye:

- `README.md`
- `docs/GUIA-USUARIO.md`
- `docs/ARQUITECTURA.md`
- `docs/DESARROLLO.md`
- `docs/CONTEXTO-MODELO.md`
- `Cargo.toml`
- `src/main.rs`
- `julia.py`
- `system_tools.py`
- `agent_loop.py`
- `conversation_store.py`
- `voz.py`
- `memvid-agent-core/Cargo.toml`
- `memvid-agent-core/config.example.json`

Es el conjunto más útil para entender y modificar la aplicación sin el motor
completo.

## 3. Conjunto `app` (~138k tokens)

Añade al mínimo:

- `tests/*.py` (herramientas, UI, agente, archivos, CUDA, integración).
- `scripts/ci/*.py` y `*.sh` (verificación, SDD, catálogo, smoke).
- `scripts/export-context.sh`.
- `compilar-*.sh`, `crear-deb.sh`, `preparar-voz.sh`, `iniciar.sh`,
  `instalar.sh`, `descargar-modelo.sh`.
- `.github/workflows/*.yml` y `.gitea/workflows/*.yml`.

Útil para revisar pruebas, empaquetado y CI.

## 4. Conjunto `engine` (~153k tokens)

Incluye el motor Rust:

- `memvid-agent-core/Cargo.toml`, `build.rs`, `wrapper.h`,
  `config.example.json`, `rustfmt.toml`.
- `memvid-agent-core/src/*.rs` y `src/*/*.rs`.
- `memvid-agent-core/tests/*.rs`.

No incluye `llama-cpp-turboquant` (código de terceros, ~155 MB).

## 5. Conjunto `docs` (~32k tokens)

- `README.md`, `docs/README.md`.
- `docs/GUIA-USUARIO.md`, `docs/ARQUITECTURA.md`, `docs/DESARROLLO.md`,
  `docs/CONTEXTO-MODELO.md`.
- `docs/SDD-COMPATIBILIDAD-Y-BENCHMARK.md`,
  `docs/PLAN-PRUEBAS-Y-TRAZABILIDAD.md`, `docs/LICENCIAS-MODELOS.md`.

Útil para que un modelo entienda el producto, el contrato y las evidencias sin
leer todo el código.

## 6. Conjunto `full` (~303k tokens)

Todos los archivos de texto versionados, excluyendo:

- `memvid-agent-core/llama-cpp-turboquant/` (llama.cpp de terceros).
- `docs/evidencias/` (420 KB de JSON y logs históricos; solo si auditas).
- `target/`, `.build/`, `dist/`, `.git/`, `__pycache__/`.
- `*.gguf`, `*.mv2`, `*.deb`, `*.sha256`, imágenes, PDF, `.so`, `.a`, `.o`,
  `.rlib`, `.rmeta`, `.pyc` y `Cargo.lock`.

Si necesitas la evidencia, añade `docs/evidencias/` manualmente o usa
`record_julia_evidence.py` para regenerarla.

---

## 7. Qué no pasar

| Ruta | Motivo |
|---|---|
| `memvid-agent-core/llama-cpp-turboquant/` | Código de terceros, ~155 MB |
| `target/`, `.build/`, `dist/` | Artefactos de compilación |
| `docs/evidencias/` | JSON/logs históricos; solo para auditoría |
| `*.gguf`, `*.mv2`, `*.deb` | Binarios grandes |
| `.git/` | Historial y objetos |
| `Cargo.lock` | Ruido para un modelo; la app no lo necesita para explicar el diseño |

---

## 8. Prompt sugerido

```text
Vas a revisar JULIA, un asistente local para Ubuntu/GNOME.
Te paso el README, la arquitectura y el código de la aplicación.

Contexto:
- Python + GTK3 en julia.py, system_tools.py, agent_loop.py.
- Backend Rust en src/main.rs y motor memvid-agent-core.
- Rutas deterministas antes del modelo; el agente valida y confirma.
- Persistencia atómica en ~/.local/share/julia.
- CUDA opcional con aviso de instalación.

Tareas:
1. Detectar errores o rutas no confinadas.
2. Proponer mejoras concretas con archivo y función.
3. Señalar documentación desactualizada.
4. No reescribas el motor ni ejecutes código; solo analiza.
```

Si el modelo tiene poco contexto, empieza por `docs` y luego pide archivos
concretos en otra conversación.
