# Plan de Desarrollo: `aten-ia` → `julia` (Local Cognitive Operating System)

---

## Parte I — Estado Actual del Sistema

### Stack Tecnológico

| Capa | Tecnología | Detalle |
|---|---|---|
| **Lenguaje** | Rust edition 2024 (min 1.85.0) | FFI con C via bindgen, `unsafe extern "C"` |
| **LLM** | llama.cpp fork (turboquant) | cmake + bindgen, link estático, CPU-only, sin GPU |
| **Persistencia** | memvid-core v2.0.139 | Contenedores `.mv2` con atomic rename + fsync |
| **RAG** | Keyword-only | Substring match + BM25-like scoring, sin embeddings |
| **API** | Raw TCP `TcpListener` | HTTP/1.1 manual, single-threaded, sin SSE |
| **HTTP cliente** | ureq 3 + rustls | Síncrono, sin openssl |
| **Serialización** | serde + serde_json | ConversationBatch, KnowledgeEntry, Manifest, Config |
| **Build** | cmake crate + bindgen | 5 libs estáticas: llama, llama-common, ggml-cpu, ggml, ggml-base |
| **Distribución** | `.deb`, `.tar.gz`, `.snap` | Dual GitHub/Gitea releases |

### Arquitectura Actual

```
REPL/API Input → Agent.chat()
                  → KnowledgeIndex.search()   (keyword BM25)
                  → ContextPolicy.trim()      (token budget)
                  → PromptBuilder.build()     (template + RAG)
                  → LlamaContext.eval()       (tokenize + eval + sample)
                  → Session.push()
                  → cada 5 interactions → MemvidWriter (.mv2)
```

### Estructura del Proyecto

```
aten-ia/
├── memvid-agent-core/          ← Crate principal
│   ├── Cargo.toml              ← 20+ dependencias, v0.3.11
│   ├── build.rs                ← llama.cpp estático, cross-compile
│   ├── config.json             ← Config v1 con serde defaults
│   ├── rust-toolchain.toml     ← channel 1.85.0
│   ├── IMPROVEMENTS_PLAN.md    ← 12 items (bugs + features)
│   ├── src/
│   │   ├── main.rs             ← REPL + setup wizard (931 LOC)
│   │   ├── lib.rs              ← 23 módulos declarados
│   │   ├── agent.rs            ← Orchestrador (690 LOC, 22 tests)
│   │   ├── api.rs              ← HTTP/1.1 TCP server (508 LOC, 15 tests)
│   │   ├── config.rs           ← Load/save/validate/env overrides (366 LOC, 20 tests)
│   │   ├── prompt.rs           ← 4 chat templates + RAG injection (251 LOC, 9 tests)
│   │   ├── context_policy.rs   ← Token-budget trimming (234 LOC, 13 tests)
│   │   ├── generation.rs       ← Pipeline generate (90 LOC, 2 tests)
│   │   ├── types.rs            ← Tipos compartidos + Format detection (455 LOC, 26 tests)
│   │   ├── retrieval.rs        ← Keyword JSONL index + BM25 scoring (501 LOC, 30 tests)
│   │   ├── session.rs          ← Message buffer + flush (236 LOC, 15 tests)
│   │   ├── models.rs           ← Auto-download GGUF + SHA256 (70 LOC)
│   │   ├── models_catalog.rs   ← 20 modelos en catálogo JSON (196 LOC, 5 tests)
│   │   ├── languages_catalog.rs← Free-programming-books catalog (509 LOC, 21 tests)
│   │   ├── books_catalog.rs    ← EbookFoundation catalog (339 LOC, 13 tests)
│   │   ├── extractor.rs        ← PDF/EPUB/HTML/MD extraction (898 LOC, 62 tests)
│   │   ├── chunker.rs          ← Heading/Paragraph/Fixed chunking (473 LOC, 23 tests)
│   │   ├── feeds.rs            ← RSS/Atom parsing (138 LOC, 5 tests)
│   │   ├── queue.rs            ← JSONL persistent URL queue (258 LOC, 9 tests)
│   │   ├── web_fetcher.rs      ← HTTP con rate limiting (226 LOC, 9 tests)
│   │   ├── finetune.rs         ← Fine-tuning vía binario externo
│   │   ├── utils.rs            ← FileLock, atomic_write, SHA256 (201 LOC, 14 tests)
│   │   ├── shutdown.rs         ← SIGINT/SIGTERM handlers (~20 LOC, 2 tests)
│   │   ├── llama/              ← FFI + LlamaContext (~270 LOC, 6 tests)
│   │   └── memvid/             ← .mv2 writer/reader/manifest (~1300 LOC, 45 tests)
│   ├── tests/
│   │   ├── functional.rs       ← Tests de integración funcional
│   │   ├── writer_integration.rs← Tests de writer .mv2
│   │   └── kv_cache_and_history.rs ← Tests de KV cache
│   └── llama-cpp-turboquant/   ← Fork C++ con TurboQuant KV-cache
├── scripts/
│   ├── build-portable.sh       ← Docker build Ubuntu 20.04
│   └── validate-compat.sh      ← glibc version checks
├── docker/Dockerfile.build     ← Ubuntu 20.04 con cross toolchains
├── man/aten-ia.1               ← Página de manual
├── wiki/                       ← 4 páginas wiki
├── .github/workflows/          ← CI + release (GitHub Actions)
├── .gitea/workflows/           ← CI + release (Gitea Actions)
├── snapcraft.yaml              ← Snap package config
├── AGENTS.md                   ← Guía de desarrollo
├── plan.md                     ← Este documento
├── IMPROVEMENTS_PLAN.md        ← Bugs + features plan
├── PORTABILITY_SPEC.md         ← Especificación de portabilidad
└── wrapper.h                   ← Bindgen FFI header
```

### Capacidades Actuales (reutilizables para Julia)

- ✅ **LLM local** (CPU, llama.cpp turboquant, sin GPU)
- ✅ **Persistencia `.mv2`** con writes atómicos (write → fsync → rename → fsync)
- ✅ **Keyword RAG** sobre `knowledge_index.jsonl` (memoria factual)
- ✅ **Sesiones** con flush cada 5 interacciones (memoria contextual)
- ✅ **Extracción PDF/EPUB/HTML/MD** (input module de documentos)
- ✅ **Web fetching** + **RSS/Atom feeds** (input module de contenido web)
- ✅ **Feed queue persistente** con estados y retries
- ✅ **API HTTP/1.1** con auth Bearer token
- ✅ **FileLock** singleton con PID
- ✅ **Signal handlers** SIGINT/SIGTERM
- ✅ **Fine-tuning** vía binario externo `llama-finetune`
- ✅ **Auto-download de modelos** desde HuggingFace

### Limitaciones Actuales

| Aspecto | Estado |
|---|---|
| **Paradigma** | Reactivo (chat → respuesta). Sin proactividad. |
| **Event Bus** | No existe. Todo el flujo es función directa. |
| **Input Modules** | Solo web fetching + ingest manual (no hay watchers, OS, red, GPS) |
| **Output Modules** | Solo API HTTP (no hay notificaciones, file ops, shell) |
| **World Model** | No existe. El sistema no sabe nada del estado del usuario/máquina. |
| **Personality** | Developer prompt fijo. Sin perfil dinámico. |
| **Proactividad** | Cero. El sistema nunca inicia interacción. |
| **Memoria** | Solo factual + contextual. Sin memoria narrativa ni inferencial. |
| **Concurrencia** | `Mutex<Agent>`, single-threaded. Sin paralelismo. |
| **API** | Sin streaming SSE, sin WebSocket, sin eventos. |
| **Config** | v1 plana, sin hot-reload. |
| **RAG** | Keyword-only. Sin embeddings semánticos. |

---

## Parte II — Plan de Mejoras: `aten-ia` → `julia`

Este plan traduce las recomendaciones técnicas en un roadmap accionable con fases, entregables, PRs, tests y métricas de éxito para transformar `aten-ia` en `julia` manteniendo compatibilidad y reduciendo riesgo.

### 1. Objetivos y principios guía

#### Objetivos principales

1. **Aislamiento estricto** entre Cognitive / Reasoning / System layers.
2. **Event Bus robusto** con deduplicación, backpressure y trazabilidad.
3. **World Model temporal**, probabilístico y explicable.
4. **Proactive Engine anti-spam**, auditable y controlado por personalidad.
5. **Escalabilidad** sin bloquear el LLM y con concurrencia segura.
6. **Observabilidad completa**: Action Graph y `/why`.

#### Principios de diseño

- **Contratos explícitos** entre capas: Cognitive solo emite intentions (read-only queries a World), Reasoning toca el LLM, System ejecuta acciones.
- **Migración incremental** con PRs pequeños y tests en cada paso.
- **Guardrails de seguridad** para acciones destructivas (shell, file delete).
- **Local-first y privacidad por diseño**: sin telemetría, sin cloud obligatorio.

### 2. Arquitectura objetivo: 3 capas con aislamiento duro

```
┌──────────────────────────────────────────────┐
│          COGNITIVE LAYER (Julia)             │
│  · World Model (temporal probabilistic)      │
│  · Personality (inertia + anchor profile)    │
│  · Proactive Engine (hybrid scoring)         │
│  · Global Scheduler                          │
└──────────────────────┬───────────────────────┘
                       │ read-only queries (NUNCA acciones directas)
                       ▼
┌──────────────────────────────────────────────┐
│           REASONING LAYER (LLM)              │
│  · Prompt Builder (+ world state injection)  │
│  · Context Policy (token budget)             │
│  · Hybrid RAG (keyword + embeddings)         │
│  · LlamaContext / LLM worker pool            │
└──────────────────────┬───────────────────────┘
                       │ tool calls / actions
                       ▼
┌──────────────────────────────────────────────┐
│            SYSTEM LAYER (OS bridge)          │
│  · Event Bus (bounded queues, 3 prioridades) │
│  · Event Deduplication (fingerprint)         │
│  · Input Modules (filesystem, system, net)   │
│  · Output Modules (notifications, shell, fs) │
└──────────────────────────────────────────────┘
```

**Reglas críticas**:
- Cognitive Layer solo emite **intentions** (nunca acciones directas)
- Reasoning Layer es la única que toca el LLM
- System Layer no decide — solo ejecuta
- Toda decisión queda registrada en el **Action Graph** para trazabilidad

### 3. Fases, entregables y timeline

| Fase | Duración | Entregables clave |
|---|---|---|
| **Fase 0 — Fundación** | 1-2 sem | Renombrado crate, estructura `core/` `runtime/` `observability/`, `julia.json` v2, CI actualizado |
| **Fase 1 — Event Bus** | 4 sem | EventBus 3 colas bounded, dedup LRU sharded, backpressure NACK, GlobalScheduler |
| **Fase 2 — Input Modules** | 3 sem | Filesystem, system, network, timer como InputModules con fingerprinting |
| **Fase 3 — Memory Graph** | 3 sem | EventStore append-only, RelationStore, UnifiedMemoryGraph API |
| **Fase 4 — Proactive + Personality** | 4 sem | ProactiveEngine scoring, personality base+delta, anti-loop cost model |
| **Fase 5 — Reasoning & RAG** | 3 sem | Hybrid RAG (keyword + embeddings), prompt injection defenses, LLM pool |
| **Fase 6 — Observabilidad** | 2 sem | TraceEntry JSONL, `/why` REPL, dashboards y alertas |
| **Fase 7 — Hardening & Release** | 2-3 sem | FFI audit, CI sanitizers, canary rollout, signed artifacts |

**Total**: ~22-24 semanas (~5-6 meses)

### 4. Detalle técnico por fase

#### Fase 0 — Fundación (semanas 1-2)

**Acciones**:
- [ ] Renombrar crate `aten-ia` → `julia`, `memvid_agent_core` → `julia_core`
- [ ] Crear layout `core/` `runtime/` `observability/` manteniendo compatibilidad de API pública
- [ ] Mover módulos existentes:
  - `llama/`, `prompt.rs`, `context_policy.rs`, `generation.rs` → `core/reasoning/`
  - `retrieval.rs`, `session.rs`, `memvid/` → `core/memory/`
  - `web_fetcher.rs`, `feeds.rs`, `extractor.rs`, `queue.rs` → `runtime/input/`
  - `api.rs` → `runtime/output/`
- [ ] Definir `julia.json` v2 con secciones:
  ```json
  {
    "personality": { "base_profile": "assistant", "learning_rate": 0.01, "inertia": 0.9 },
    "world_model": { "decay_intervals": { "user_activity": 900 }, "confidence_threshold": 0.3 },
    "event_bus": { "dedup_window_seconds": 5, "max_queue_sizes": { "high": 100, "normal": 500, "background": 2000 } },
    "proactive": { "min_score": 0.5, "cooldowns": { "notification": 300 } },
    "modules": { "input": { "filesystem": true }, "output": { "notifications": true } },
    "scheduler": { "tasks": [{ "name": "world_heartbeat", "interval": 30 }] }
  }
  ```
- [ ] Actualizar CI, scripts de build, man page

**PR**: `PR-F0 — renombrado crate + julia.json v2 + CI updates`
**Checklist**: compila en CI, tests existentes pasan, `cargo test --test-threads=1` verde

---

#### Fase 1 — Event Bus, dedup y scheduler (semanas 3-6)

**Diseño**:
```rust
struct EventBus {
    high: mpsc::Sender<Event>,       // user messages, API → capacidad 100
    normal: mpsc::Sender<Event>,     // proactive suggestions → capacidad 500
    background: mpsc::Sender<Event>, // system metrics, filesystem → capacidad 2000
}
```

**Componentes**:
- [ ] **Event**: `{ id, trace_id, timestamp, source, type, payload, metadata, relevance }`
- [ ] **EventType**: `UserMessage`, `ApiRequest`, `FileModified`, `SystemMetric`, `NetworkChange`, `TimerTick`, `ProactiveSuggestion`, `InferredState`, `ActionRequest`, `ActionResult`
- [ ] **Backpressure**: productores reciben `NACK` + exponential backoff cuando colas llenas
- [ ] **Dedup**: `EventFingerprint` con xxHash64, LRU time-bucketed cache sharded por CPU
  ```rust
  struct EventFingerprint {
      event_type: EventType,
      source: String,
      payload_hash: u64,    // xxHash64
      time_bucket: i64,     // discretizado a intervalos configurables
  }
  ```
- [ ] **Routing pipeline**: `normalize → dedup → filter → rank → route`
- [ ] **GlobalScheduler**: tareas cron-like (`world_heartbeat` 30s, `proactive_eval` 60s, `memory_cleanup` 1h)
- [ ] `trace_id` propagado en todos los eventos (UUID v7 con timestamp)

**Tests**:
- Unit: serialización de eventos, fingerprinting colisiones, NACK behavior
- Integration: ráfagas concurrentes (1000 eventos/s), dedup ratio, queue fill metrics

**PR**: `PR-F1 — EventBus core + dedup + backpressure + tests`
**Checklist**: 3 colas operativas, dedup > 0.7 en tests de ruido, backpressure sin panic, scheduler ticks

---

#### Fase 2 — Input Modules (semanas 7-9)

**Módulos**:
- [ ] **`runtime/input/filesystem.rs`**: `notify` crate con fingerprinting + ignore lists
  - Publica `Event::FileModified` → background queue
  - Config: directorios, patrones de ignorado
- [ ] **`runtime/input/system.rs`**: `sysinfo` crate polling periódico
  - Publica `Event::SystemMetric` (CPU%, RAM, procesos top) → background
  - Config: intervalo (default 30s)
- [ ] **`runtime/input/network.rs`**: cambios de conectividad
  - Publica `Event::NetworkChange` → background
- [ ] **`runtime/input/timer.rs`**: integrado con GlobalScheduler
- [ ] **`InputModuleRegistry`**: `register()`, `start()`, `stop()`, health checks
- [ ] Preservar `web_fetcher`, `feeds`, `extractor` como input modules bajo demanda

**Tests**: filesystem con temp dirs, system con sysinfo mock, ráfagas de eventos

**PR**: `PR-F2 — input modules + integration tests`

---

#### Fase 3 — Memory System extendido (semanas 10-12)

**Componentes**:
- [ ] **`core/memory/narrative.rs` — `EventStore`**:
  - Append-only log de eventos en JSONL
  - Queries por rango de tiempo, tipo, fuente
  - Rotación por tamaño (configurable, default 500MB)
  - Evidence list por campo para trazabilidad
- [ ] **`core/memory/inferential.rs` — `RelationStore`**:
  - Triples `(subject, predicate, object, confidence, timestamp)`
  - Relaciones derivadas por el LLM (e.g., `user→trabaja_en→proyecto_X`)
- [ ] **`core/memory/mod.rs` — `UnifiedMemoryGraph`**:
  - Wrapper sobre: KnowledgeIndex + Session + EventStore + RelationStore
  - API: `store_event()`, `query_factual()`, `query_narrative()`, `query_relations()`
  - Snapshots delta-encoded y versionados
- [ ] Migrar `Session.flush()` para persistir eventos en EventStore además de .mv2

**Tests**: EventStore append/query con 10k eventos, RelationStore inferencias, grafo unificado

**PR**: `PR-F3 — EventStore + UnifiedMemoryGraph`

---

#### Fase 4 — Proactive Engine y Personality (semanas 13-16)

**ProactiveEngine**:
```rust
struct ProactiveSignal {
    urgency: f32,       // 0-1
    relevance: f32,     // 0-1
    confidence: f32,    // 0-1
    cost: f32,          // 0-1 (notificaciones molestas, CPU, riesgo)
}

// score = (urgency * relevance * confidence) - cost - recency_penalty
// Se ejecuta solo si score > threshold(personality)
```

- [ ] **Scoring híbrido**: producto ponderado con penalización por repetición
- [ ] **Global arbiter**: ejecuta top-N señales por tick, evita saturación
- [ ] **Dry-run simulation mode**: evaluar reglas sin ejecutar acciones
- [ ] **Reglas built-in**: `HighCpuRule`, `IdleRule`, `PatternRule`, `DailySummaryRule`
- [ ] **Cooldown por regla + global**: evitar spam
- [ ] **Anti-loop**: `recency_penalty` penaliza acciones similares en ventana de tiempo

**Personality**:
```rust
struct PersonalityProfile {
    base: PersonalityTraits,    // NUNCA se reemplaza
    delta: PersonalityTraits,   // acumulado por feedback, reseteable
}

struct PersonalityTraits {
    curiosity: f32, proactivity: f32, formality: f32,
    empathy: f32, intrusiveness: f32,
    uncertainty_tolerance: f32, verbosity: f32,
}
```

- [ ] **Anchor profile**: la personalidad base nunca se reemplaza por completo
- [ ] **Actualización con inercia**: `trait = trait * 0.9 + delta * 0.1`
- [ ] **Decay de deltas**: sin feedback reciente, los deltas vuelven a cero
- [ ] **Guardrails**: límites absolutos, opt-in para acciones intrusivas
- [ ] **Perfiles predefinidos**: `assistant` (default), `analyst`, `friend`
- [ ] Integración con `PromptBuilder`: system prompt = developer + personality + world state

**Tests**: reglas mock, scoring, cooldown, anti-loop, personality inertia, clamping

**PR**: `PR-F4 — ProactiveEngine + personality + anti-loop tests`

---

#### Fase 5 — Reasoning, RAG y LLM pool (semanas 17-19)

**Mejoras**:
- [ ] **Hybrid RAG**: keyword (existente) + embeddings locales cuantizados (llama.cpp embedding function)
  - Cache LRU para embeddings y RAG results
  - Fusión de resultados con ranking ponderado
- [ ] **LLM worker pool**: tokens de concurrencia (max 1 concurrent LLM call)
  - Cancelación de requests vía `CancellationToken`
  - Timeout configurable por request
- [ ] **Prompt sanitization**: trust_score por fuente de conocimiento
  - RAG sources con alta confianza → inyectadas sin modificaciones
  - RAG sources con baja confianza → prefijo "según fuente no verificada"
- [ ] **Context cache**: LRU para resultados de RAG y embeddings

**Tests**: hybrid retrieval ranking, cache hits, pool concurrency, prompt injection

**PR**: `PR-F5 — RAG híbrido + LLM pool`

---

#### Fase 6 — Observabilidad y `/why` (semanas 20-21)

**TraceEntry**:
```rust
struct TraceEntry {
    trace_id: Uuid,
    parent_id: Option<Uuid>,
    event: Event,
    world_snapshot: WorldState,
    personality_snapshot: PersonalityTraits,
    rules_evaluated: Vec<RuleResult>,
    prompt_used: Option<String>,
    llm_output: Option<String>,
    actions_dispatched: Vec<ActionResult>,
    timestamp: DateTime<Utc>,
}
```
- [ ] Almacenamiento persistente en JSONL con rotación
- [ ] `trace_id` generado como UUID v7 (con timestamp embebido) en cada Event

**Comandos REPL**:
- [ ] `/why <action_id>`: devuelve cadena causal completa y evidencia
  - "Actué porque FileModified(/etc/config.yml) → ConfigChangeRule score 0.82 → Notification delivered"
- [ ] `/world <field>`: devuelve competing hypotheses y evidence summary

**Métricas**:
- `events_in/sec` por cola
- `queue_fill_ratio` por cola
- `dedup_ratio` = eventos únicos / eventos recibidos
- `llm_latency_p50/p95`
- `proactive_actions_per_hour`

**Tests**: TraceEntry logging, /why query, snapshots consistentes

**PR**: `PR-F6 — Observabilidad /why + dashboards`

---

#### Fase 7 — Hardening, CI y release (semanas 22-24)

**Acciones**:
- [ ] **FFI audit**: revisar todo `unsafe` en `llama/` y encapsular en safe wrappers
- [ ] **CI sanitizers**: añadir `-Z sanitizer=address` en CI (Linux x86_64)
- [ ] **Fuzzing**: eventos malformados y ráfagas de 10k eventos/s
- [ ] **Canary rollout**: feature flags para módulos nuevos, activación progresiva
- [ ] **Artefactos firmados**: `.deb` + `.tar.gz` con GPG signatures
- [ ] **Runbooks**: rollback plan, incident response

**PR**: `PR-F7 — hardening + release`

---

### 5. PRs, tests y checklist de aceptación

#### PRs prioritarios

| PR | Fase | Contenido |
|---|---|---|
| PR-F0 | 0 | Renombrado crate + `julia.json` v2 + CI updates |
| PR-F1 | 1 | EventBus core + dedup + backpressure + tests |
| PR-F2 | 2 | Filesystem input module + integration tests |
| PR-F3 | 3 | EventStore + UnifiedMemoryGraph |
| PR-F4 | 4 | ProactiveEngine + personality + anti-loop tests |
| PR-F5 | 5 | RAG híbrido + LLM pool |
| PR-F6 | 6 | Observabilidad /why + dashboards |
| PR-F7 | 7 | Hardening + release |

#### Checklist de aceptación por PR

- [ ] Compila en CI en Linux x86_64 (`cargo build`)
- [ ] Tests unitarios pasan (`cargo test --lib --test-threads=1`)
- [ ] Tests de integración básicos pasan (`cargo test --test-threads=1`)
- [ ] `cargo fmt --all -- --check` sin errores
- [ ] `cargo clippy --lib` sin nuevos warnings
- [ ] Documentación de API y `julia.json` actualizada
- [ ] No regresiones en funcionalidades existentes

### 6. Observabilidad, métricas y SLOs

#### Métricas clave

| Métrica | Fuente | Propósito |
|---|---|---|
| `events_in/sec` por cola | EventBus | Detectar picos y cuellos de botella |
| `queue_fill_ratio` por cola | EventBus | Backpressure health |
| `dedup_ratio` | Dedup layer | Efectividad del filtrado de ruido |
| `llm_latency_p50/p95` | LLM pool | Rendimiento del razonamiento |
| `proactive_actions_per_hour` | ProactiveEngine | Frecuencia de intervención |
| `false_positive_est` | Muestreo manual | Calidad de las inferencias |

#### SLOs sugeridos

| Métrica | Target |
|---|---|
| high events processed | < 200 ms p95 |
| normal events processed | < 1 s p95 |
| background events processed | < 5 s p95 |
| dedup_ratio en escenarios con ruido | > 0.7 |
| uptime (sin crash) | > 99.9% |

### 7. Seguridad, privacidad y guardrails

#### Seguridad

- **FFI**: encapsular todo `unsafe` en wrappers safe con tests de invariantes
- **LLM timeouts**: cancelación forzosa si excede timeout configurable
- **Rate limits**: NACK a productores que exceden su cuota

#### Privacidad

- **Local-first por defecto**: todo funciona sin internet
- **Cifrado opcional**: stores cifrados con clave local (futuro)
- **Sanitización de prompts**: redactar datos sensibles (emails, paths personales) en traces
- **Retención configurable**: política de borrado para EventStore y traces

#### Guardrails operacionales

| Acción | Guardrail |
|---|---|
| Shell commands | Whitelist + confirmación explícita del usuario |
| File delete | Siempre requiere confirmación |
| File write | Solo dentro de directorios autorizados |
| Notificaciones | Rate limit: max 5/min |
| Proactive suggestions | Score > threshold + cooldown por regla |

---

*Documento mantenido en `plan.md`. Última actualización: Junio 2026.*
