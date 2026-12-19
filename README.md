# LowAI Agent

**lowai-agent** (anteriormente Genesys Desktop Agent, repositorio `genesys-da`) es el agente local de escritorio de [LowAI](https://lowai.org): inferencia privada con modelos GGUF abiertos, memoria persistente Memvid y un modo agente opcional con permisos explícitos y confirmación de herramientas.

- Landing detallada: [lowai.org/lowai-agent.html](https://lowai.org/lowai-agent.html)
- Organización: [github.com/LowAiorg](https://github.com/LowAiorg)

## Qué incluye

- **Aplicación nativa Qt 6 / C++17** con chat, diálogo de modelos, historial de conversaciones, permisos del agente, voz opcional y exportación.
- **Motor de inferencia C++17 integrado** para GGUF: CPU float32, CPU cuantizada AVX2/OpenMP, OpenCL Gen9.5 y compilación CUDA opcional. Incluye catálogo de 24 modelos con revisión fijada y SHA-256, descarga atómica, caché KV reutilizable, TurboQuant y corte de repeticiones.
- **Backend Rust + sidecar Memvid** con memoria atómica `.mv2` para conversaciones y conocimiento, RAG documental (PDF, EPUB, HTML, libros de programación), API local compatible con OpenAI y reconstrucción de índices.
- **Modo agente controlado** con permisos por capacidad en `settings.ini`, esquema JSON dinámico en el planificador, validación y confirmación en Qt, límites de bucle y herramientas de archivos, shell, pruebas, builds, Git, red, MCP, sensores locales, sandbox Python con bubblewrap y tareas persistentes.
- **Empaquetado y CI** para Ubuntu: instalación local sin sudo, paquete `.deb` con CPack, compilación portable/AVX2/CUDA y flujos GitHub/Gitea.

## Inicio rápido

```bash
./instalar-qt-inference-engine.sh   # instalación local del usuario, sin sudo
./iniciar.sh                        # compila y arranca la app Qt
./descargar-modelo.sh               # descarga un modelo GGUF pequeño verificado
./preparar-voz.sh                   # voz opcional (Vosk)
```

Compilación de variantes:

```bash
./compilar-portable.sh   # backends Rust genérico + AVX2
./compilar-gpu.sh        # backend CUDA (nvcc + g++-12)
```

## Documentación

- [SDD maestro](docs/SDD-MAESTRO.md) — latencia, caché KV, matmuls, evaluación y mediciones.
- [SDD del modo agente](docs/SDD-AGENTE.md) — catálogo de herramientas, permisos y seguridad.
- [SDD de pendientes](docs/SDD-PENDIENTES.md) — prioridades P-01…P-20 y M-01…M-06 con evidencia.
- [SmolLM3 en OpenCL](docs/SMOLLM3-OPENCL.md) y [DeepSeek-Coder-V2-Lite](docs/DEEPSEEK-V2.md).
- [Registro histórico](docs/REGISTRO-HISTORICO.md) y [evidencias](docs/evidencias/).

## Licencia

Apache-2.0 en la raíz del repositorio. Los componentes de terceros conservan sus propias licencias.
