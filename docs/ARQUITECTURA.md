# Arquitectura de JULIA

Este documento describe cómo se organiza JULIA, cómo fluye una petición y dónde
están las fronteras de seguridad. Para uso diario, consulta
[GUIA-USUARIO.md](GUIA-USUARIO.md); para compilar y probar,
[DESARROLLO.md](DESARROLLO.md).

---

## 1. Vista general

```text
┌──────────────────────────────────────────────────────────────┐
│ JULIA (Python + GTK3)                                        │
│  julia.py              interfaz, indicador, voz, rutas       │
│  system_tools.py       herramientas, validación, sandbox     │
│  agent_loop.py         planificador JSON y bucle de tools    │
│  conversation_store.py un JSON atómico por conversación       │
│  voz.py                enlace ctypes con Vosk                │
└───────────────┬──────────────────────────────────────────────┘
                │ JSON por stdin/stdout
┌───────────────▼──────────────────────────────────────────────┐
│ julia-backend (Rust, src/main.rs)                            │
│  chat · code · title · plan · file · project · learn · quit   │
└───────────────┬──────────────────────────────────────────────┘
                │
┌───────────────▼──────────────────────────────────────────────┐
│ memvid-agent-core                                            │
│  llama.cpp TurboQuant · Memvid · catálogo · RAG · API         │
└───────────────┬──────────────────────────────────────────────┘
                │
┌───────────────▼──────────────────────────────────────────────┐
│ GGUF local + memoria .mv2 + documentos indexados             │
└──────────────────────────────────────────────────────────────┘
```

Hay dos procesos: la interfaz Python y el backend Rust. El backend es el único
que enlaza llama.cpp y Memvid. La interfaz nunca ejecuta directamente texto
generado por el modelo.

---

## 2. Flujo de una petición

1. `Julia.submit_text()` recibe el mensaje.
2. Se prueban las rutas deterministas, en este orden:
   - abrir archivo (`open_request`),
   - crear/editar archivo (`write_request`),
   - analizar/contar carpeta (`folder_request`),
   - listar carpeta (`list_request`),
   - buscar texto (`grep_request`),
   - sandbox (`sandbox_request`),
   - consultas múltiples del equipo (`host_query`),
   - lectura explícita de archivo (`project_file_request`),
   - Git de solo lectura (`git_request`),
   - mapas (`map_request`).
3. Si nada coincide, se decide entre código (`is_coding_request`), agente
   (`needs_agent`) o chat normal.
4. Las rutas deterministas ejecutan `system_tools` en un hilo y muestran el
   `ToolResult`.
5. El agente llama a `agent_loop.run()`: el modelo recibe un prompt con las
   herramientas y responde JSON; Python valida, confirma y ejecuta.
6. El chat/código envía una acción al backend Rust y lee eventos JSON.

La prioridad determinista evita que el modelo elija herramientas para órdenes
claras y permite que funcionen mientras el GGUF se descarga o carga.

---

## 3. Componentes Python

### `julia.py`

| Elemento | Función |
|---|---|
| `cuda_backend()`, `cpu_backend()`, `choose_backend()` | Selección de backend |
| `missing_cuda_libraries()`, `cuda_install_argv()` | Detección y comando de instalación CUDA |
| `nvidia_info()` | Consulta con `nvidia-smi` |
| `read_backend_mode()`, `write_backend_mode()` | Persistencia de CPU/CUDA |
| `theme_css()`, `is_dark_theme()` | Tema GTK |
| `split_code()`, `conversation_text()` | Render y copia |
| `read_config()`, `write_config()`, `apply_model()` | Configuración atómica |
| `read_map_provider()`, `write_map_provider()`, `map_url()` | Mapas |
| `class Julia` | Ventana, indicador, backend, conversaciones, voz, herramientas |
| `Julia.submit_text()` | Enrutado principal |
| `Julia._request_*()` | Confirmaciones y ejecución local |
| `Julia._maybe_offer_cuda()` | Aviso de instalación de CUDA |
| `Julia._run_agent()` | Bucle del agente con callbacks GTK |

### `system_tools.py`

| Bloque | Función |
|---|---|
| `ToolResult` | Resultado uniforme (`name`, `title`, `text`, `ok`) |
| `identify()`, `host_*()` | Enrutado y lecturas del equipo |
| `project_file_request()`, `open_request()` | Lectura y apertura explícitas |
| `write_request()`, `list_request()`, `grep_request()`, `folder_request()` | Órdenes deterministas |
| `read_project_file()`, `list_project()`, `glob_project()`, `grep_project()` | Lectura y búsqueda |
| `write_project_file()`, `edit_project_file()`, `delete_project_file()` | Escritura atómica |
| `analyze_path()` | Resumen/conteo de carpetas |
| `open_project_path()` | `xdg-open` |
| `preview()` | Texto de confirmación |
| `project_test_command()`, `run_project_tests()` | Pruebas del proyecto |
| `run_command()` | argv sin shell |
| `git_*()` | Operaciones Git |
| `sandbox_*()` | Sandbox bubblewrap |
| `web.*`, `todo.*`, `script.*` | Web, tareas y scripts |
| `TOOL_SPECS`, `tools_for()`, `execute()` | Catálogo y despacho |

### `agent_loop.py`

| Elemento | Función |
|---|---|
| `parse_action()` | Extrae y valida el JSON |
| `system_prompt()` | Herramientas y reglas |
| `user_prompt()` | Petición, contexto y resultados |
| `run()` | Planificar → validar → confirmar → ejecutar → responder |
| `MAX_STEPS = 4` | Límite del bucle |

### `conversation_store.py`

`ConversationStore` carga, crea, selecciona y guarda conversaciones. `append()`
y `_save()` escriben con temporal, `fsync`, `rename` y `fsync` del directorio.
`import_legacy()` migra `chat/history.json` sin duplicar.

### `voz.py`

`Recognizer` carga `libvosk.so` y el modelo español; `accept()` y `final()`
transcriben; `close()` libera recursos.

---

## 4. Backend Rust (`src/main.rs`)

Acciones del protocolo JSON:

| Acción | Función |
|---|---|
| `chat` | Conversación con historial y RAG |
| `code` | Prompt de programación |
| `title` | Título breve |
| `plan` | Planificador del agente |
| `file` | Ingesta de un archivo |
| `project` | Indexación de una carpeta |
| `learn` | Aprendizaje de documentación |
| `quit` | Cierre ordenado |

Eventos: `ready`, `status`, `download`, `answer`, `error`, `title`, `plan`,
`done`, `legacy_history`.

El backend también expone una API HTTP compatible con OpenAI cuando
`api.enabled` está activo (`memvid-agent-core/src/api.rs`).

---

## 5. Motor (`memvid-agent-core`)

| Módulo | Función |
|---|---|
| `agent.rs` | Chat con historial y `record_exchange` |
| `generation.rs` | Generación, RAG, tokens y contexto |
| `models.rs` / `models_catalog.rs` | Descarga y catálogo de GGUF |
| `memvid/writer.rs` | Segmentos `.mv2` atómicos |
| `retrieval.rs` | Recuperación keyword |
| `languages_catalog.rs` | Catálogo y descarga de documentación |
| `extractor.rs` | PDF/EPUB tolerante a pánicos |
| `api.rs` | API HTTP OpenAI-compatible |
| `config.rs` | Configuración y valores por defecto |
| `session.rs` | Sesión y persistencia |
| `books_catalog.rs`, `feeds.rs`, `queue.rs` | Ingesta adicional |
| `finetune.rs` | Estimación y script de fine-tuning |
| `selfcheck.rs`, `purge.rs` | Autodiagnóstico y limpieza |

RAG es keyword: se indexan documentos y se recuperan por coincidencia de
palabras; no hay embeddings. El presupuesto de contexto se calcula antes de
inyectar fragmentos.

---

## 6. Persistencia

```text
~/.local/share/julia/
├── config.json                 configuración (0600)
├── backend / map_provider      preferencias
├── conversations/<id>.json     historial atómico
├── chat/                       tareas y auxiliares
├── memory/core.mv2             memoria principal
├── memory/conversations/       segmentos de inferencia
├── memory/knowledge/           documentos aprendidos
├── memory/knowledge_index.jsonl
├── memory/languages_catalog.json
├── memory/manifest.json
├── models/                     GGUF y Vosk
├── python/                     dependencias locales
└── indicator.lock              instancia única
```

Todas las escrituras sensibles son atómicas (`fsync` + `rename` + `fsync` del
directorio). El directorio es `0700`; archivos sensibles `0600`. El bloqueo
`indicator.lock` incluye PID y hora de arranque para detectar locks obsoletos.

---

## 7. Seguridad

- **Confinamiento:** `_project_target()` resuelve con `strict=True`, rechaza
  `..`, rutas absolutas fuera del proyecto y symlinks que salen.
- **Credenciales:** `.env`, `.netrc`, claves privadas y almacenes de
  certificados no se muestran desde el chat.
- **Shell:** `shell.run` usa argv, no `sh -c`, y bloquea metacaracteres.
- **Web:** límites de tamaño/tiempo; las descargas no se ejecutan.
- **Sandbox:** bubblewrap sin red, `$HOME` oculto, sistema de solo lectura,
  límites de CPU/memoria/procesos/descriptores.
- **Mapas:** solo URLs construidas para OSM/Google; el lugar se codifica.
- **CUDA:** la instalación de bibliotecas es explícita, con `pkexec` y aviso.
- **Privacidad:** no se envían conversaciones ni audio; solo se descargan
  modelos y documentación.

---

## 8. Estructura del repositorio

```text
julia/
├── README.md
├── LICENSE
├── Cargo.toml / Cargo.lock / src/main.rs
├── julia.py / system_tools.py / agent_loop.py
├── conversation_store.py / voz.py / benchmark_models.py
├── tests/
├── docs/
├── scripts/ci/                 verificación, SDD, smoke, catálogo
├── scripts/export-context.sh   bundle para modelos
├── compilar-*.sh / crear-deb.sh / preparar-voz.sh
├── iniciar.sh / instalar.sh
├── .github/workflows/          ci, verify, package
├── .gitea/workflows/           espejo
└── memvid-agent-core/          motor interno + llama.cpp TurboQuant
```

El motor se compila dentro del backend de JULIA; no es una aplicación aparte.

---

## 9. Decisiones de diseño

- **Local-first:** todo el cálculo y la memoria viven en el equipo.
- **Determinista antes que modelo:** las órdenes claras no dependen de que un
  modelo pequeño acierte con la herramienta.
- **Modelo como planificador, Python como ejecutor:** el modelo propone; el
  código valida y confirma.
- **Sin shell libre:** se ejecutan argv y se bloquean metacaracteres.
- **Persistencia atómica:** evita historiales truncados.
- **CUDA opcional:** el paquete funciona en CPU; CUDA se ofrece, no se impone.
- **Un solo producto:** JULIA es lo único que se instala y se ejecuta.
