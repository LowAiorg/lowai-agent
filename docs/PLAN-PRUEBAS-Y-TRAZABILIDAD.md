# Plan de pruebas, trazabilidad y aceptación del SDD

Documentación relacionada: [README](../README.md) · [Guía de usuario](GUIA-USUARIO.md) · [Arquitectura](ARQUITECTURA.md) · [Desarrollo](DESARROLLO.md)

**Fecha:** 6 de diciembre de 2026. **Referencia:**
[SDD de compatibilidad y benchmark](SDD-COMPATIBILIDAD-Y-BENCHMARK.md).
Este plan separa la validación del software de la certificación de un GGUF y de
la aceptación de escritorio. Los fixtures que empiezan por `GGUF` en pruebas
unitarias son bytes sintéticos; no representan modelos capaces de inferencia.

## 1. Condiciones de ejecución y evidencias

- Ejecutar Rust con `--locked -- --test-threads=1`: existen pruebas que modifican
  variables de entorno compartidas. Las pruebas nuevas de cancelación inyectan
  una función local y no alteran la señal global del proceso.
- Las pruebas de descarga usan un servidor HTTP en `127.0.0.1`, un directorio
  temporal y datos sintéticos. No descargan pesos ni alteran los modelos del usuario.
- El hash de fuente, comando, directorio, código de salida, duración y hash del log
  quedan en [continuacion-sdd-verificacion.json](evidencias/continuacion-sdd-verificacion.json).
  Los logs completos están en `evidencias/continuacion-sdd/`. La herramienta
  `scripts/ci/record_julia_evidence.py` regenera ambos; no se ejecuta en CI.
- Para la matriz real usar el mismo hash de GGUF que el catálogo, identificar el
  binario y fijar contexto, KV, lote, hilos, backend y capas. Conservar también los
  fallos, el stderr nativo y las condiciones de RAM/VRAM.
- Una prueba omitida, sin evidencia o solo de HTTP no se registra como aprobada
  para inferencia. Las pruebas antiguas conservan su versión y sus limitaciones.
- `scripts/ci/check_catalog_hf.py` consulta la API de Hugging Face para contrastar
  revisión, tamaño y SHA-256 LFS. Es opcional, requiere red y no descarga pesos:
  sus resultados no demuestran que la inferencia funcione.
- `scripts/ci/download_catalog_model.py` descarga un modelo del catálogo a un
  temporal exclusivo, verifica SHA-256 y firma GGUF y solo entonces lo publica.
  No sobrescribe un archivo existente con hash distinto.

## 2. Pruebas de descarga implementadas (RF-07, T1/T2)

Los nombres de test siguientes están en `memvid-agent-core/src/models.rs`, salvo
los que indican `models_catalog`. Se ejecutan con `cargo test --locked --lib models
-- --test-threads=1`; ese filtro incluye además dos pruebas de la API de modelos.

| Caso | Entrada/fallo | Resultado exigido | Prueba automatizada |
|---|---|---|---|
| DL-01 | Archivo existente y hash correcto | Aceptar sin descarga | `ensure_model_accepts_existing_file_with_matching_checksum` |
| DL-02 | Archivo existente y hash incorrecto | Error; no modificar el archivo | `ensure_model_rejects_existing_file_with_wrong_checksum`; `catalog_download_uses_verified_atomic_transfer` |
| DL-03 | Firma incorrecta con hash correcto | Rechazar también si el checksum coincide | `matching_checksum_does_not_bypass_gguf_signature` |
| DL-04 | HTTP con longitud conocida | Destino completo; ningún temporal propio restante | `ensure_model_downloads_atomically` |
| DL-05 | HTTP sin Content-Length | Verificar hash y firma; emitir progreso inicial/final con total 0 | `download_without_content_length_is_verified_and_reports_final_progress` |
| DL-06 | Servidor corta antes de Content-Length | Error; sin destino ni temporal | `ensure_model_rejects_truncated_download` |
| DL-07 | Checksum de descarga incorrecto | Error; no publicar | `ensure_model_discards_download_on_checksum_mismatch` |
| DL-08 | Descarga HTML | Rechazar; limpiar temporal | `invalid_download_cleans_unique_temporary_file` |
| DL-09 | Cancelación antes de leer | Limpiar únicamente el temporal propio | `cancelled_download_cleans_temporary_and_preserves_other_attempts` |
| DL-10 | Cancelación después de transferir | No publicar aunque los bytes estén completos | `cancellation_after_transfer_prevents_publication` |
| DL-11 | Dos intentos concurrentes, mismo hash | Ambos completan sin sobrescribir ni borrar el temporal ajeno | `concurrent_downloads_do_not_overwrite_or_delete_each_other` |
| DL-12 | Otro proceso crea un destino de distinto hash | Conservar ese destino y devolver conflicto | `concurrent_different_model_is_preserved_and_reported` |
| DL-13 | Escritor devuelve ENOSPC | Propagar causa y limpiar temporal al salir por error | `transfer_propagates_disk_full_and_cleans_owned_temporary` |
| DL-14 | Destino ocupado por directorio | Error de publicación; conservar destino; limpiar temporal | `publication_failure_cleans_temporary_and_preserves_destination` |
| DL-15 | Entrada de catálogo por HTTP | Usar descarga común y verificar también el cache hit | `models_catalog::tests::catalog_download_uses_verified_atomic_transfer` |
| DL-16 | Archivo inválido de catálogo sin hash | Rechazar sin borrarlo | `models_catalog::tests::catalog_download_rejects_existing_invalid_file_without_removing_it` |

**Límites:** DL-13 inyecta ENOSPC en `Write`; además,
`scripts/ci/storage_failures.py` probó ENOSPC real en un tmpfs de 1 MiB,
directorio de solo lectura y SIGKILL durante la transferencia. No se han
inyectado errores de `fsync`, cortes de alimentación o fallos de enlaces
duros. La prueba concurrente usa hilos y conexiones distintas en un proceso;
falta la variante con dos procesos y un filesystem remoto. No hay reanudación
ni limpieza automática de temporales huérfanos; el SIGKILL comprueba que el
temporal queda aislado y nunca se publica como modelo.

## 3. Trazabilidad de requisitos y cierre

| Requisito | Entregable actual | Criterio aún pendiente |
|---|---|---|
| RF-01 selección | Migración probada y preservación de rutas | Selección/reinicio real en GTK por familia |
| RF-02 plantilla | Metadatos GGUF y fallo temprano; smoke Gemma/Qwen/Llama | Referencia oficial y roles de cada revisión |
| RF-03 salida | Casos cortos con familias locales | Historial, UTF-8 entre tokens, herramientas y EOG por modelo |
| RF-04 fallos | Logs nativos y salida de aborto simulado | Aborto CUDA real observado y recuperado desde GTK |
| RF-05 CPU/CUDA | Capacidad y capas solicitadas en `ready` | Capas reales y memoria efectiva por dispositivo |
| RF-06 caché/lote | Gemma 3 con contexto 8192, lote 128 y V turbo3 | Llenado de contexto y otras combinaciones KV/modelo |
| RF-07 integridad | DL-01…DL-16, catálogo con hash/revisión, 22/22 metadatos HF, 22/22 archivos locales y ENOSPC/solo lectura/SIGKILL reales | fsync fallido, corte de alimentación, filesystem remoto, otras máquinas y revisión legal |
| RF-08 benchmark | Ejecutable aislado, JSON y hashes | Memoria pico y carga externa controlada |
| RF-09 métricas | Greedy y conteo real de tokens | Prefill, TTFT y decode medidos por separado |
| RF-10 catálogo completo | Matriz explícita en §4 | Todos los modelos con T3/T4 y licencia documentada |
| RF-11 datos | Directorios temporales en pruebas y benchmark | Actualización e instalación limpia con datos de prueba |

## 4. Matriz de los 22 modelos

`Smoke exacto` significa que hay una prueba histórica con hash de archivo igual
al catálogo. No significa certificación: ninguna fila completa aún todos los
casos T3/T4. La revisión fija y el SHA-256 completo se encuentran en el
[catálogo versionado](../memvid-agent-core/src/models_catalog.json).
La API de Hugging Face confirmó el 22/22 la revisión, el tamaño y el SHA-256 LFS
publicados; véase [la verificación del catálogo](evidencias/catalogo-hf-verificacion.json).
No se descargaron los pesos. La licencia es el metadato declarado en Hugging
Face, no una aprobación legal; `no declarada` no implica que el modelo carezca
de licencia, solo que la API no la expone. El inventario con enlaces a las model
cards está en [LICENCIAS-MODELOS.md](LICENCIAS-MODELOS.md).
Los 22 archivos locales también se verificaron en SHA-256, tamaño y firma GGUF:
[modelos-locales-verificacion.json](evidencias/modelos-locales-verificacion.json).
Los fallos reales de ENOSPC, solo lectura y SIGKILL están en
[almacenamiento-fallos-2026-12-06.json](evidencias/almacenamiento-fallos-2026-12-06.json).

| ID | SHA-256 (prefijo) | Evidencia actual | T3/T4 completos | Licencia (metadato HF) |
|---|---|---|---|---|
| `smollm2-360m` | `2fa3f013dcdd` | T3 CPU automatizado; hash exacto; respuestas repetitivas en el smoke | T3 CPU sí; T4 pendiente | HF: Apache-2.0 |
| `qwen2.5-coder-0.5b` | `8c3d7a77d612` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: Apache-2.0 |
| `qwen2.5-coder-1.5b` | `f530705d4476` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: Apache-2.0 |
| `qwen2.5-0.5b` | `74a4da8c9fdb` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: Apache-2.0 |
| `qwen2.5-1.5b` | `1adf0b11065d` | T3 CPU automatizado; hash de catálogo coincide; T3 CUDA con 4 capas | T3 CPU sí; T4 parcial (CUDA 4 capas) | HF: Apache-2.0 |
| `qwen2.5-3b` | `9c9f56a391a3` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: other (revisar) |
| `smollm3-3b` | `4de907d2d388` | T3 con marcadores `<think>` visibles; hash exacto | No apto aún; requiere manejo de razonamiento | HF: Apache-2.0 |
| `phi4-mini` | `01999f17c39c` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: no declarada |
| `qwen3-4b` | `2fde00ce69dd` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: no declarada |
| `qwen3.5-4b` | `00fe7986ff5f` | T3 con marcadores `<think>` visibles; hash exacto | No apto aún; requiere manejo de razonamiento | HF: Apache-2.0 |
| `gemma3-4b` | `499603024258` | T3 CPU automatizado (2 turnos, UTF-8, RAG, code/title/plan); smoke exacto CPU; CUDA OOM a 2 capas | T3 CPU sí; T4 OOM controlado | HF: no declarada |
| `llama-3.2-1b` | `1d0e9419ec4e` | T3 CPU automatizado; hash exacto; repite el primer turno en el smoke | T3 CPU sí; T4 pendiente | HF: no declarada |
| `llama-3.2-3b` | `6c99cc00ae91` | T3 CPU automatizado; smoke exacto CPU; CUDA OOM a 2 capas | T3 CPU sí; T4 OOM controlado | HF: Llama 3.2 |
| `minicpm3-4b` | `64913247e927` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: no declarada |
| `deepseek-coder-6.7b` | `92da6238854f` | `auto` falla por plantilla ausente; `manual:deepseek` genera pero introduce U+FFFD en el código | No apto aún; corrupción UTF-8 en `code` | HF: other (revisar) |
| `qwen2.5-coder-7b` | `1664fccab734` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: Apache-2.0 |
| `qwen3-8b` | `d98cdcbd03e1` | T3 con marcadores `<think>` visibles; hash exacto | No apto aún; requiere manejo de razonamiento | HF: Apache-2.0 |
| `lfm2.5-8b-a1b` | `4923ec14f06b` | T3 CPU automatizado; hash exacto; razonamiento interno oculto correctamente | T3 CPU sí; T4 pendiente | HF: other (revisar) |
| `mistral-7b` | `14850c84ff9f` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: no declarada |
| `codellama-7b` | `0701500c591c` | T3 CPU automatizado con `manual:llama2`; hash exacto | T3 CPU sí; T4 pendiente | HF: Llama 2 |
| `phi4-14b` | `009aba717c09` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: MIT |
| `gemma2-9b` | `13b2a7b4115b` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: Gemma |

Dieciocho modelos tienen T3 CPU automatizado con hash de catálogo coincidente:
`gemma3-4b`, `llama-3.2-3b`, `qwen2.5-1.5b`, `smollm2-360m`,
`qwen2.5-coder-0.5b`, `qwen2.5-0.5b`, `llama-3.2-1b`, `qwen2.5-coder-1.5b`,
`qwen2.5-3b`, `phi4-mini`, `qwen3-4b`, `minicpm3-4b`, `mistral-7b`,
`qwen2.5-coder-7b`, `gemma2-9b`, `phi4-14b`, `lfm2.5-8b-a1b` y
`codellama-7b` (este último con `manual:llama2`). Cubre dos turnos, UTF-8, proyecto/RAG, `code`, `title` y
`plan`. Qwen 2.5 1.5B también completó el T3 en CUDA con 4 capas; Gemma 3 y
Llama 3.2 3B agotaron VRAM a 2 capas. SmolLM3 3B, Qwen3.5 4B y Qwen3 8B
mostraron marcadores `<think>` visibles y no se consideran aptos para RF-03
hasta manejar razonamiento. DeepSeek Coder 6.7B no incluye plantilla; con
`manual:deepseek` genera pero introduce U+FFFD en el código, así que sigue
bloqueado. SmolLM2 y Llama 3.2 1B dieron respuestas repetitivas. LFM2.5 8B A1B
es un modelo de razonamiento; el motor oculta sus bloques `<think>` y el límite
de tokens se amplió en título, código y plan para que la respuesta final quepa.
Los 22 modelos tienen alguna prueba T3: 18 válidos y 4 bloqueados. Evidencias:
[Gemma 3](evidencias/t3-gemma3-cpu-2026-12-06.json),
[Llama 3.2 3B](evidencias/t3-llama-3.2-3b-cpu-2026-12-06.json),
[Qwen 2.5 1.5B](evidencias/t3-qwen2.5-1.5b-cpu-2026-12-06.json),
[SmolLM2](evidencias/t3-smollm2-360m-cpu-2026-12-06.json),
[Qwen Coder 0.5B](evidencias/t3-qwen2.5-coder-0.5b-cpu-2026-12-06.json),
[Qwen 2.5 0.5B](evidencias/t3-qwen2.5-0.5b-cpu-2026-12-06.json),
[Llama 3.2 1B](evidencias/t3-llama-3.2-1b-cpu-2026-12-06.json),
[Qwen Coder 1.5B](evidencias/t3-qwen2.5-coder-1.5b-cpu-2026-12-06.json),
[Qwen 2.5 3B](evidencias/t3-qwen2.5-3b-cpu-2026-12-06.json),
[Phi-4 mini](evidencias/t3-phi4-mini-cpu-2026-12-06.json),
[Qwen3 4B](evidencias/t3-qwen3-4b-cpu-2026-12-06.json),
[MiniCPM3 4B](evidencias/t3-minicpm3-4b-cpu-2026-12-06.json),
[Mistral 7B](evidencias/t3-mistral-7b-cpu-2026-12-06.json),
[Qwen Coder 7B](evidencias/t3-qwen2.5-coder-7b-cpu-2026-12-06.json),
[Gemma 2 9B](evidencias/t3-gemma2-9b-cpu-2026-12-06.json),
[Phi-4 14B](evidencias/t3-phi4-14b-cpu-2026-12-06.json),
[LFM2.5 8B A1B](evidencias/t3-lfm2.5-8b-a1b-cpu-2026-12-08.json),
[CodeLlama 7B](evidencias/t3-codellama-7b-cpu-2026-12-06.json),
[Qwen CUDA](evidencias/t3-qwen2.5-1.5b-cuda-4capas-2026-12-06.json),
[Gemma OOM](evidencias/cuda-oom-gemma3-2capas-2026-12-06.json),
[Llama OOM](evidencias/cuda-oom-llama-3.2-3b-2capas-2026-12-06.json),
[Qwen3.5 marcadores](evidencias/marcadores-qwen3.5-4b-2026-12-06.json),
[SmolLM3 marcadores](evidencias/marcadores-smollm3-3b-2026-12-06.json),
[Qwen3 8B marcadores](evidencias/marcadores-qwen3-8b-2026-12-06.json),
[DeepSeek U+FFFD](evidencias/utf8-deepseek-coder-6.7b-2026-12-06.json),
[DeepSeek sin plantilla](evidencias/incompatible-deepseek-coder-6.7b-2026-12-06.json) y
[CodeLlama sin plantilla](evidencias/incompatible-codellama-7b-2026-12-06.json).
T4 completo sigue pendiente.

Para cerrar una fila ejecutar, como mínimo:

1. Verificar SHA-256, revisión, plantilla y licencia del archivo descargado.
2. Cargar en CPU con RAM suficiente; generar un saludo, dos turnos, un caso UTF-8,
   un prompt con RAG, `code`, `title` y `plan`. Confirmar salida no vacía, EOG y
   ausencia de marcadores de formato, sin confundir truncamiento con final natural.
3. Repetir en el backend GPU declarado con recursos suficientes, después con
   contexto/lote largo y las combinaciones KV que se vayan a anunciar como soportadas.
4. Provocar un fallo controlado de recursos; comprobar diagnóstico, proceso y
   preservación de conversaciones. Una prueba fallida no entra en medias de velocidad.
5. Guardar prompts, respuestas y logs, hashes de modelo/binario, uso de recursos,
   parámetros y fecha. Resolver o etiquetar como incompatible cualquier combinación
   que no pase; no extrapolar desde otra cuantización o conversión.

## 5. CI y reproducción

Las tareas nativas de [GitHub](../.github/workflows/ci.yml) y
[Gitea](../.gitea/workflows/ci.yml) incluyen las pruebas Python de JULIA y los
tests/formato de su backend. El motor conserva su suite completa. El workflow
de verificación ejecuta `check_sdd.py` a través de `check_docs.py`, que valida el
esquema del catálogo, los hashes de los logs, los casos de integración, la matriz
de 22 modelos y la trazabilidad RF-01…RF-11 sin descargar pesos ni ejecutar
inferencia. También ejecuta un auto-test con nueve fallos inyectados para
comprobar que el validador no acepta evidencias inválidas. La configuración ha
sido revisada localmente; una ejecución remota sigue pendiente.
El workflow de verificación (`verify.yml`) ejecuta `scripts/ci/verify.sh`, que
incluye la misma comprobación con `--strict-sources` antes de publicar.
`scripts/ci/check_deb_sdd.py` verifica un `.deb` o,
con `--installed`, la copia de `/usr`; `verify.sh` lo activa con `JULIA_DEB` o
`JULIA_DEB_INSTALLED=1`. `check_sdd.py --strict-sources` falla si alguna fuente
cambió desde el manifiesto; úsalo solo después de regenerar la evidencia. No se
automatizan aún GPU, construcción de JULIA en CI, sesiones GTK reales o descarga
de los 22 GGUF.

Comandos desde la raíz del repositorio (las bibliotecas locales son opcionales si
se permite la compilación/descarga normal de llama.cpp):

```bash
export LLAMA_LOCAL_LIBS="$PWD/.build/libs-avx2"
(cd memvid-agent-core && cargo test --locked -- --test-threads=1)
cargo test --locked --manifest-path Cargo.toml -- --test-threads=1
/usr/bin/python3 -m unittest discover -s tests -v
cargo +1.100.0 fmt --all --manifest-path memvid-agent-core/Cargo.toml -- --check
cargo +1.100.0 fmt --all --manifest-path Cargo.toml -- --check
cargo +1.100.0 clippy --locked --manifest-path memvid-agent-core/Cargo.toml --lib
python3 scripts/ci/check_sdd.py --self-test
python3 scripts/ci/check_deb_sdd.py --installed
git diff --check

# Opcional, requiere red y no descarga pesos:
python3 scripts/ci/check_catalog_hf.py --output /tmp/catalogo-hf.json

# Opcional, requiere un backend y un GGUF locales (T3 CPU):
python3 scripts/ci/run_model_smoke.py --backend /usr/lib/julia/julia-backend-avx2 \
  --model ~/.local/share/julia/models/gemma3-4b.gguf --output /tmp/t3-gemma.json
```

La variante AVX2 requiere un procesador compatible; usar las bibliotecas genéricas
para otro equipo. La suite Python requiere PyGObject y los tipos GTK 3 para importar
`julia.py`. Las pruebas de inferencia real se omiten si faltan las variables
`JULIA_TEST_BACKEND` y `JULIA_TEST_MODEL`.

## 6. Puerta de aceptación de distribución

La versión solo podrá anunciar compatibilidad de una combinación modelo/backend
cuando su fila y sus casos aplicables tengan evidencia. Antes de distribuir:
reconstruir los binarios, crear el `.deb`, verificar checksums, hacer smoke del
paquete extraído, instalar/actualizar en entorno aislado con conversaciones de
prueba y verificar reinicio, descarga, selección, voz y preservación de datos.

La segunda iteración no reemplaza el `.deb` anterior ni la instalación del usuario.
Un benchmark correcto valida una ejecución específica; no certifica por sí solo
el producto, la calidad de las respuestas o la seguridad de las herramientas.
