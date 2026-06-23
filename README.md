# Julia — Local Cognitive Operating System

**Julia** es un sistema cognitivo local-first basado en eventos. Convierte un ordenador en un entorno con memoria persistente, percepción continua del sistema y un modelo dinámico del usuario y su entorno. No es un asistente conversacional tradicional. Es una capa cognitiva que observa, recuerda y actúa.

```
De herramientas aisladas    →  sistema con memoria
De interacción puntual     →  relación continua
De prompts                 →  eventos estructurados
De cloud                   →  inteligencia local
```

---

## Arquitectura

```
┌──────────────────────────────────────────────┐
│          COGNITIVE LAYER                     │
│  World Model · Personality · Proactive       │
│  Engine · Global Scheduler                   │
└──────────────────────┬───────────────────────┘
                       │ read-only queries
                       ▼
┌──────────────────────────────────────────────┐
│          REASONING LAYER (LLM)               │
│  Prompt Builder · Hybrid RAG · LlamaContext  │
│  Context Policy · LLM Worker Pool            │
└──────────────────────┬───────────────────────┘
                       │ tool calls / actions
                       ▼
┌──────────────────────────────────────────────┐
│          SYSTEM LAYER (OS bridge)            │
│  Event Bus · Input Modules · Output Modules  │
│  Event Dedup · Action Graph                  │
└──────────────────────────────────────────────┘
```

### Reglas del sistema

- **Cognitive Layer** solo emite *intentions* — nunca acciones directas
- **Reasoning Layer** es la única que toca el LLM
- **System Layer** no decide — solo ejecuta
- Toda decisión queda registrada en el **Action Graph** para trazabilidad

---

## Estado del proyecto

Julia es un fork de [aten-ia](https://github.com/lordpietre/aten-ia) en transición activa. Actualmente en **Fase 0 (Fundación)** del plan de migración. Ver [`plan.md`](plan.md).

### Capacidades actuales
- ✅ LLM local (llama.cpp, CPU, sin GPU)
- ✅ Persistencia `.mv2` con writes atómicos
- ✅ Keyword RAG sobre knowledge index
- ✅ Extracción PDF/EPUB/HTML/MD
- ✅ Web fetching + RSS/Atom feeds
- ✅ API HTTP/1.1 OpenAI-compatible
- ✅ Fine-tuning vía `llama-finetune`

### Próximas fases

| Fase | Estado |
|---|---|
| **F0 — Fundación** | 🔄 En progreso |
| **F1 — Event Bus** | ⏳ Pendiente |
| **F2 — Input Modules** | ⏳ Pendiente |
| **F3 — Memory Graph** | ⏳ Pendiente |
| **F4 — Proactive + Personality** | ⏳ Pendiente |
| **F5 — RAG híbrido + LLM pool** | ⏳ Pendiente |
| **F6 — Observabilidad /why** | ⏳ Pendiente |
| **F7 — Hardening & Release** | ⏳ Pendiente |

---

## Inicio rápido

### Requisitos

- Rust >= 1.85.0 (via `rust-toolchain.toml`)
- `cmake libssl-dev clang libgomp-dev`

### Build

```bash
cargo build
```

Primera compilación ~30 min (llama.cpp desde fuente). Posteriores <1s.

### Ejecutar

```bash
cargo run
```

Primer inicio: wizard interactivo para elegir modelo y configuración. Descarga automática de `Qwen2.5-0.5B-Instruct` (~350 MB) si no existe.

### Tests

```bash
cargo test -- --test-threads=1
```

Los tests de integración usan `tempfile::tempdir()` + `LlamaContext::null()` — no necesitan GGUF.

---

## Configuración

`julia.json` con secciones para modelo, personalidad, world model, event bus, módulos y scheduler.

| Variable | Default | Descripción |
|---|---|---|
| `MODEL_PATH` | `models/qwen2.5-0.5b.gguf` | Ruta al modelo GGUF |
| `MODEL_NAME` | `Qwen2.5-0.5B-Instruct` | Nombre del modelo activo |
| `MODEL_CTX` | `8192` | Tamaño de contexto |

---

## Licencia

Apache 2.0
