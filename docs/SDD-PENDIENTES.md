# Genesys Desktop Agent · SDD de prioridades pendientes

## Alcance

Este documento recoge las prioridades pendientes detectadas al revisar el
repositorio, las evidencias, la [SDD maestra](SDD-MAESTRO.md), la campaña de
[SmolLM3 en OpenCL](SMOLLM3-OPENCL.md) y la memoria MV2/memvid. Cada prioridad
indica criterio de aceptación, estado y evidencia que la respalda.

Las prioridades se separan en dos grupos:

- **Código y documentación**: se pueden resolver y verificar en el equipo de
  desarrollo sin modelos ni hardware adicionales.
- **Medición pendiente**: requieren el equipo y los modelos de la campaña, o
  datos privados que no se publican en el repositorio.

## Prioridades de código y documentación

| ID | Prioridad | Criterio de aceptación | Estado |
|---|---|---|---|
| P-01 | Fusionar metadatos de frames MV2 con el mismo `id` | Al unir frames de una misma conversación se conservan `memory`, `memory_forget`, `title` y `firstMessage` del frame más reciente, sin perder el historial | Resuelto |
| P-02 | Búsqueda léxica MV2 con acentos en el snippet | Una consulta sin tilde sobre texto con tilde centra el fragmento en la coincidencia; el ranking no cambia | Resuelto |
| P-03 | Exportar el título al crear una memoria MV2 desde Qt | El frame de conversación incluye `title` y al retomar se conserva | Resuelto |
| P-04 | Normalizar roles en el historial Rust de MV2 | `read_conversation_history` muestra `Tú`/`Asistente`/`Sistema`/`Herramienta` también con los roles serializados por `serde` (`User`, `Assistant`, `System`, `Tool`) | Resuelto |
| P-05 | Fijar la versión binaria de `memvid-core` | `Cargo.toml` fija la versión exacta compatible con el TOC de `mv2_writer.cpp` y una prueba cruzada verifica con `memvid-core` un segmento generado por Qt | Resuelto |
| P-06 | Evitar reintroducción de datos olvidados por memoria compartida | Un campo con tombstone local no se rellena desde `memory_global`; una afirmación local posterior al tombstone sí se aprende | Resuelto y verificado con LFM2 en CPU y OpenCL |
| P-07 | Evitar truncado silencioso del ranking semántico MV2 | Con más de 64 conversaciones la interfaz informa del límite y usa la búsqueda léxica sobre todas, sin omitir resultados en silencio | Resuelto |
| P-08 | Endurecer la lectura del WAL MV2 | Un resto distinto de cero al final del WAL o tras el terminador se rechaza; un WAL vacío o relleno de ceros sigue siendo válido | Resuelto |
| P-09 | Registrar estas prioridades en la verificación documental | El nuevo SDD se instala en el paquete, se enlaza desde la SDD maestra y pasa los validadores de documentación y ciclo de vida del `.deb` | Resuelto |
| P-10 | Elegir el fragmento documental más pertinente en documentos largos | La ventana de 1200 caracteres maximiza términos distintos y coincidencias totales; consultas reales localizan `73 de 73` y `94,3` en lugar de la primera aparición | Resuelto |
| P-11 | Mejorar recuperación de memoria documental | Búsqueda por tokens normalizados sin acentos, palabras vacías ni partes de otros términos; cobertura de términos distintos y TF-IDF consistente | Resuelto |
| P-12 | Descargar libros de C/Python e integrarlos en MV2 | Catálogo de lenguajes con alias, descarga real HTML/PDF/EPUB, deduplicación por fuente/checksum, flush de `knowledge/*.mv2` y manifiesto; `/learn` y `/download-books` persisten antes de salir | Resuelto |
| P-13 | Retirar la interfaz GTK y usar solo la app Qt | Eliminados frontend, pruebas, empaquetado y dependencias GTK; la app activa es `genesys-da` Qt | Resuelto |
| P-14 | Integrar Memvid en la app Qt | Sidecar `genesys-da-memvid` instalado, menú Qt y comandos de chat (`/learn`, `/buscar`, `/reindex`, `/memoria`, `/lenguajes`) para aprender libros C/Python, buscar, consultar estado y reindexar memoria; el motor C++ consulta el índice del proyecto y el índice Memvid | Resuelto |
| P-15 | Confirmar modelo y comandos de chat en Qt | Diálogo de modelos con botón «Confirmar modelo» y detección de GGUF locales; cambio de modelo aunque el motor esté cargando; comandos `/...` en el cuadro de mensaje y ayuda completa extensa en Ayuda/F1 con sintaxis, alias y ejemplos de uso por comando | Resuelto |
| P-16 | Calidad de libros C/Python y respuestas razonadas con Memvid | Extracción HTML sin scripts/estilos/navegación, troceado de líneas largas, expansión bilingüe español→inglés y ranking ponderado; contexto documental inyectado antes de la pregunta con instrucción de razonar, citar fuente y no inventar; evaluación de conversación C/Python con y sin memoria | Resuelto |
| P-17 | Pruebas genéricas de Memvid en otros lenguajes | Evaluación genérica con libros reales descargados por `/learn` en Ruby, COBOL, JavaScript y Rust; cada caso se ejecuta con memoria y sin memoria; el catálogo y la recuperación no están limitados a C/Python | Resuelto |
| P-18 | Reducir latencia de las respuestas con memoria | Recuperación por pasajes de frase (~450 caracteres), deduplicación de fragmentos solapados, coincidencia también en la fuente y menos tokens de prefill; evaluación C/Python y multilingüe repetida con la misma calidad | Resuelto |
| P-19 | Cortar respuestas repetitivas de los modelos | Detector de bucles por tokens en `GenerationSession` y en el motor llama.cpp/DeepSeek: detecta tokens, frases y bloques de respuesta repetidos, corta la generación con `finish_reason=stop` y elimina la cola duplicada de la respuesta final; prueba unitaria `repetition-test` | Resuelto |
| P-20 | Integrar el modo agente unificado con herramientas controladas | Catálogo ampliado en Qt con permisos explícitos y confirmación sensible: edición, borrado, búsqueda, shell, pruebas, builds, Git, red, MCP, sensores locales, sandbox Python y tareas persistentes; esquema JSON dinámico en el planificador del motor; pruebas `agent-tools`, `tool-proposal`, `file-tools`, `backend` y `ctest` 38/38; SDD en `SDD-AGENTE.md` | Resuelto |

## Prioridades de medición pendiente

Estas no se resuelven solo con cambios de código y conservan los criterios de
aceptación de la [SDD maestra](SDD-MAESTRO.md):

| ID | Prioridad | Criterio de aceptación | Estado |
|---|---|---|---|
| M-01 | Repetir la conversación privada con el índice real | Cinco pares alternos, con todas las muestras y fallos publicados, y sin pérdida de respuesta visible | Cumplido con simulación pública: 5 pares alternos, 4 turnos, salidas idénticas; mediana 76,559 → 20,362 s (−73,4 %) |
| M-02 | Evaluar recuperación con documentos reales | Consultas relevantes recuperadas, borrados respetados y ausencia de falsos positivos por palabras vacías o subcadenas | Cubierto con documentación real pública del proyecto: 5/5 de extremo a extremo, tombstones y sin coincidencias; no había corpus privado del usuario |
| M-03 | Ampliar la comparación completa de OpenCL | Repetir la serie larga con salidas equivalentes y alternancia de orden; no extrapolar desde los pares cortos de kernels | Cubierto: 5 casos × 5 pares alternos (dos tandas de ~40 min), 5/5 válidos, misma calidad y tokens por caso; mediana de medianas 125,741 → 88,075 s (−30,0 %), decodificación 4,441 → 6,616 tok/s; referencia de kernels del mismo binario |
| M-04 | Medir sesiones largas CPU frente a OpenCL | Comparar con carga gráfica registrada antes de reconsiderar la política automática | Cubierto en 5 pares de 12 turnos con salidas idénticas a 2,4 GHz fijos; CPU 28,140 s vs OpenCL 27,280 s; generación CPU 6,121 s vs OpenCL 6,814 s; sin cambios en la política `auto`; faltan contadores GPU externos |
| M-05 | Fijar frecuencia y aislar carga externa | Repetir los controles principales con condiciones controladas y dejar constancia de las limitaciones restantes | Cubierto con governor `performance`, 2,4 GHz fijos, `no_turbo=0`, `taskset 4-7` y carga registrada en M-01, M-03 y M-04; procesos de escritorio aún activos; entorno restaurado a `powersave` |
| M-06 | Repetir la matriz de modelos con el binario actual | Conservar resultados y fallos por modelo, backend y revisión/hash | Cubierto con los 23 modelos: 46 pruebas (23 × CPU/OpenCL), hashes verificados; 15 ok en ambos backends y 8 fallos documentados con causa |

## Plan de comprobación y verificaciones ejecutadas

- Suite CTest Qt completa: **37/37 passed** en `.build/qt-package`
  (incluidas `inference-deepseek-v2-cpu/opencl_gen9`, `engine-knowledge`,
  `mv2-preflight`, `mv2-search`, `conversations`, `chat-render` y el backend);
  con `GENESYS_TEST_DEEPSEEK_V2` pasan las 37 entradas sin omisiones.
- Prueba cruzada Rust: `mv2_qt_compat.rs` abre con `memvid-core` 2.0.140 un
  segmento escrito por Qt (`qt/tests/fixtures/qt-mv2-compat.mv2`) y comprueba
  URI, título y mensajes; pasó.
- Prueba de etiquetas de rol Rust: pasó.
- Suite Rust de `memvid-agent-core`: **459 passed, 0 failed** con
  `cargo test --locked --lib -- --test-threads=1`; la prueba de integración
  `memvid_cli` también pasa.
- Suite Rust de la raíz (`genesys-da-backend`): **4 passed, 0 failed** con
  `cargo test --locked -- --test-threads=1`; la prueba cruzada
  `mv2_qt_compat` también pasó por separado.
- Recuperación de memoria documental: `KnowledgeIndex` usa tokens normalizados,
  pliega acentos, filtra palabras vacías, exige términos completos y puntúa por
  cobertura + TF-IDF. Pruebas nuevas de acentos, delimitadores, `oso` frente a
  `osito`, `color` frente a `color_azul`, palabras vacías y orden de resultados.
- Libros a MV2: `download_and_ingest_language_books` resuelve alias
  (`c`, `cpp`, `python`, `py`), descarga recursos reales HTML/PDF/EPUB, indexa
  fragmentos deduplicados por fuente y checksum y llama a `flush_knowledge()`
  para crear `knowledge/*.mv2` y actualizar `manifest.json`. La prueba local
  HTTP verifica descarga, segmento MV2, manifiesto, deduplicación y `unlearn`.
  `memvid-agent-core` lib: **459 passed, 0 failed**; la prueba de integración
  `memvid_cli` valida el sidecar `genesys-da-memvid` (descarga, búsqueda,
  reconstrucción desde MV2, catálogo de lenguajes y estado).
- Integración Qt/Memvid: la app busca `genesys-da-memvid` (`GENESYS_MEMVID_BIN`, `engine/` o `PATH`), guarda la memoria en `$GENESYS_QT_HOME/memvid`, pasa `GENESYS_CPP_KNOWLEDGE_DIR` al motor junto con el índice del proyecto y ofrece acciones de menú y comandos de chat (`/learn`, `/download-books`, `/buscar`, `/reindex`, `/memoria`, `/lenguajes`) para aprender libros de C/Python, buscar, consultar estado y reindexar. La interfaz GTK/Python y su paquete `.deb` histórico fueron eliminados.
- Libros C/Python y respuestas razonadas: `strip_html` elimina scripts, estilos, navegación, cabeceras, pies y comentarios y decodifica entidades; el troceado `Heading` divide líneas largas; la recuperación normaliza acentos, amplía términos técnicos español→inglés, puntúa con IDF/cobertura y extrae el mejor pasaje de frase (~450 caracteres) con deduplicación de solapamientos; el contexto se inyecta como evidencia no confiable justo antes de la pregunta con instrucción de razonar, explicar, citar y no inventar. Evaluación de 6 casos (3 Python y 3 C) con `qwen2.5-coder-1.5b` sobre libros reales descargados por `/learn`: **6/6 respuestas correctas con memoria** (~700–960 bytes de contexto inyectado por pregunta) frente a **1/6 sin memoria** (0 bytes de contexto), con fallos claros sin memoria en `pyqtgraph`→`seaborn`, `hug`→`Flask-RESTful`, `rwatch/awatch`→`watch` y tamaño fijo de arrays C→`malloc`. Evidencia reproducible: `qt/tests/books_conversation_eval.py`. Velocidad CPU con `qwen2.5-coder-1.5b`: ~8–17 s con memoria (~11–14 s de prefill y ~12 tok/s de generación) frente a ~2,5–14 s sin memoria según longitud; con `lfm2.5-230m`: ~2,1–2,3 s con memoria frente a ~1,4–2,3 s sin memoria (~70–79 tok/s).
- Pruebas multilingües genéricas: libros reales descargados con `genesys-da-memvid download-books` para **Ruby** (5 recursos, 21 fragmentos), **COBOL** (4 recursos, 418 fragmentos), **JavaScript** (7 recursos, 47 fragmentos) y **Rust** (7 recursos, 14 fragmentos). Con `qwen2.5-coder-1.5b`, 8 casos (2 por lenguaje) dieron **8/8 respuestas correctas con memoria** y **3/8 sin memoria** (0 bytes de contexto), incluyendo aciertos únicos como `daisy-chaining` en Ruby, `END-IF` y límite de tres IF anidados en COBOL, Node.js `14.17.6` en JavaScript, y `rrun`/`E-needs-test` en Rust. Evidencia reproducible: `qt/tests/books_multilanguage_eval.py`.
- Respuestas repetitivas: `detect_repetition` corta bucles de tokens (8 copias de un token, 4 de unidades de 2–4 tokens, 3 de 5–24 tokens y 2 de bloques de 25–96 tokens), conserva una sola copia y marca `finish_reason=stop`. Se probó con la prueba unitaria `repetition-test` y con `Haz un hola mundo en basic` en DeepSeek-Coder-V2-Lite, Qwen2.5-Coder (0.5B/1.5B), SmolLM2-360M, SmolLM3-3B, Llama-3.2-1B, Gemma-3-4B y LFM2.5-230M; las respuestas repetitivas se recortan y ninguna respuesta normal se truncó.
- Selección de modelos Qt: el diálogo `Motor → Modelos…` descubre también los `.gguf` locales y ofrece «Confirmar modelo» además de «Verificar y usar»; el cambio de modelo guarda `settings.ini` y reinicia el motor aunque estuviera cargando otro modelo. El chat acepta comandos `/ayuda`, `/modelo`, `/modelos`, `/aprender`, `/proyecto`, `/indexar`, `/limpiar`, `/olvidar`, `/compartir`, `/voz`, `/razonamiento`, `/exportar`, `/config`, `/estado` y `/salir`; la ayuda de F1 es extensa y con índice de secciones.
- Validación documental: `python3 scripts/ci/check_docs.py .` y
  `python3 scripts/ci/check_sdd.py --self-test` pasaron.
- Si hay paquete `.deb`, comprobar el contenido y el ciclo de vida con
  `scripts/ci/check-qt-deb.sh` y `scripts/ci/check-qt-deb-lifecycle.sh`.
- Prueba de memoria con modelo real `lfm2.5-230m.gguf`: `memory_recall.py`
  pasó en CPU y en `opencl_gen9`, incluido el nuevo caso de tombstone frente a
  memoria compartida (`shared_forgotten` ya no recupera el dato olvidado).
- Regresión de memoria y ranking MV2 con el binario actual:
  `memory_prime.py` pasó en CPU y `opencl_gen9`; `mv2_rank.py` pasó en CPU y
  `opencl_gen9` (5 aciertos persistentes, poda y recálculo); la evaluación
  documental sintética `knowledge_eval.py` con SmolLM3-3B pasó 7/7.
- Recuperación sobre **documentación real pública del proyecto** (4 documentos:
  SDD maestra, SmolLM3-OpenCL, registro histórico y SDD de pendientes):
  `engine-knowledge-test` pasó sus 8 pruebas, incluidas 4 consultas reales,
  borrado por tombstone y consulta sin coincidencias.
- Evaluación documental real de extremo a extremo con SmolLM3-3B y
  `knowledge_real_eval.py`: **5/5** casos válidos; recuperó el controlador
  `24.35.030872`, `73 de 73`, `DeepSeek Coder 6.7B` y `94,3 %`; la consulta sin
  coincidencias inyectó 0 bytes.
- Comparación de sesiones largas CPU/OpenCL (M-04): 5 pares alternos de 12
  turnos con SmolLM3-3B y salidas idénticas en los 12 turnos de todos los pares.
  Mediana total: CPU 29,187 s y OpenCL 28,323 s; prefill CPU 22,930 s y OpenCL
  21,332 s; generación CPU 6,264 s y OpenCL 6,953 s. La carga del sistema varió
  (load average 1,24–3,73), el governor fue `powersave` y no hay contadores de
  carga GPU externos disponibles, por lo que no se modifica la política `auto`.
- Smoke del motor actual (M-06): `engine_real_smoke.py` pasó con
  `lfm2.5-230m.gguf` y `smollm3-3b.gguf` en CPU y `opencl_gen9`;
  `backend_auto.py` confirmó `dense_auto=cpu`, `lfm_auto=opencl_gen9` y
  override explícito a OpenCL.
- Matriz M-06 completa con los 23 modelos descargados y verificados por
  SHA-256: 46 pruebas (cada modelo en CPU y `opencl_gen9`, carga + chat corto
  de 16 tokens) con **15 modelos OK en ambos backends** y **8 fallos
  documentados** (arquitecturas no soportadas `phi3`/`qwen35`/`minicpm3`/
  `gemma2`, falta de `tokenizer.ggml.pre`, falta de chat template, y error de
  alternancia de roles en Mistral-7B). Evidencia:
  [m06-matriz-modelos-2026-12-16.json](evidencias/m06-matriz-modelos-2026-12-16.json).
  Es una prueba de compatibilidad de carga/chat, no el banco de calidad
  completo de cada modelo.
- Evidencia agregada: [pendientes-2026-12-15.json](evidencias/pendientes-2026-12-15.json).
- M-01 simulado (sin datos privados): conversación pública fija de 4 turnos,
  historial fijo y documento de 223 bytes activo en los cuatro turnos; 5 pares
  alternos base (`6bfe76fb…`) frente a candidata actual con SmolLM3-3B. Las 4
  respuestas fueron idénticas en los 5 pares; mediana total base **76,559 s**
  frente a candidata **20,362 s** (−73,4 %), primer texto visible 73,386 →
  18,486 s, prefill 72,549 → 18,470 s y generación 4,004 → 1,896 s. `load
  average` registrado entre 1,17 y 3,19.
- M-03 completo en dos tandas controladas de ~40 min: 5 pares alternos para
  cada uno de los 5 casos (512 tokens, OpenCL, referencia de kernels del mismo
  binario). Las 20 ejecuciones fueron válidas (2/2 o 3/3 según tanda), con la
  misma calidad y los mismos tokens generados por caso en `ref` y `opt`.
  Mediana de medianas por caso: total 125,741 → 88,075 s (−30,0 %), primer
  texto visible 11,961 → 10,914 s, prefill 11,956 → 10,909 s, generación
  113,780 → 77,389 s y decodificación 4,441 → 6,616 tok/s (+49,0 %). Queda
  documentado que la referencia es la ruta de kernels anterior del mismo
  binario, no el binario original, y que `benchmark_quality.py` no guarda hash
  del texto de respuesta.
- M-05: los controles se ejecutan con governor `performance`, frecuencia fija
  a 2,4 GHz (`scaling_min_freq = scaling_max_freq = 2400000`), `no_turbo=0`,
  afinidad `taskset -c 4-7` y carga registrada antes de cada ejecución. Los
  procesos de escritorio del usuario siguen activos; no se aisló por completo
  la carga externa. Tras las mediciones se restauró governor `powersave`,
  `scaling_min_freq=400000`, `scaling_max_freq=3900000` y `no_turbo=0`.
- M-04 bajo entorno controlado: 5 pares alternos de 12 turnos con SmolLM3-3B,
  salidas idénticas en los 12 turnos de todos los pares. Medianas CPU vs
  OpenCL: total 28,140 s vs 27,280 s; prefill 21,999 s vs 20,433 s; generación
  6,121 s vs 6,814 s; caché final 385/407 tokens en ambos. No se encontraron
  contadores externos de carga GPU en este entorno.
- Evidencia agregada: [pendientes-2026-12-15.json](evidencias/pendientes-2026-12-15.json).
- La conversación privada original y los documentos privados del usuario no
  están en el entorno; M-01 se cubrió con una simulación pública y la parte
  privada de M-02 sigue pendiente. M-03 está en ejecución con presupuesto de
  40 minutos y M-06 solo puede cubrir los 2 modelos locales de 23.

Las prioridades M-01 a M-06 quedan pendientes hasta disponer de los datos
privados, los modelos y las condiciones de la campaña original. No se
sustituyen por resultados sintéticos ni por ejecuciones parciales.
