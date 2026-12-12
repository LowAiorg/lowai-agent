# Servidor OpenAI-compatible local (2026-12-08)

Estado: **servidor funcional con scheduler batched**. `ihengine serve` expone
una API compatible con OpenAI sobre sockets POSIX, sin dependencias HTTP
externas. Cubre C1 y el primer corte de C2 del
[`SDD-GLOBAL-OPENCL.md`](../../docs/sdd/SDD-GLOBAL-OPENCL.md); el estado
vivo está en [`ESTADO_ACTUAL.md`](../../docs/ESTADO_ACTUAL.md).

## Arranque

```bash
ihengine serve --model M.gguf --port 8080
# OpenCL
IH_OPENCL_HALF_STORAGE=1 ihengine serve --model M.gguf --backend opencl_gen9 \
  --kv-type f16 --port 8080
# con API key y CORS
ihengine serve --model M.gguf --port 8080 --api-key secreto \
  --cors-origin https://mi-ui.local
```

Opciones principales:

| Opción | Defecto | Uso |
|---|---|---|
| `--host` | `127.0.0.1` | bind local |
| `--port` | `8080` | puerto |
| `--api-key` / `IH_API_KEY` | vacío | exige `Authorization: Bearer` |
| `--cors-origin` | `*` | CORS; `none` lo desactiva |
| `--max-body-mb` | 8 | límite de body |
| `--max-concurrent` | 4 | conexiones simultáneas |
| `--batch-sequences` | 4 | peticiones batched en OpenCL (0/1 desactiva; ver abajo) |
| `--max-tokens` | 4096 | tope duro por petición |
| `--max-sessions` | 4 | sesiones con snapshot LRU |
| `--max-session-mb` | 512 | tamaño máximo por snapshot |
| `--session-dir` | — | persiste snapshots en disco y los recarga |
| `--session-key` | — | cifra los snapshots (ChaCha20-Poly1305) |
| `--session-kdf-iterations` | 120000 | iteraciones PBKDF2 para la clave |
| `--model-id` | nombre del GGUF | id en `/v1/models` |
| `--context` | 2048 | contexto |
| `--backend`, `--kv-type`, `--decode-variant`, `--device`, `--cpu-quantized` | — | igual que `chat` |

Para depurar integraciones (OpenCode, clientes OpenAI), `IH_HTTP_LOG=1`
imprime en stderr `método ruta body=<bytes>` de cada petición recibida.

## Endpoints

| Método | Ruta | Estado |
|---|---|---|
| GET | `/health` | ok |
| GET | `/v1/models`, `/v1/models/{id}` | ok |
| POST | `/v1/chat/completions` | ok, SSE y no-stream |
| POST | `/v1/completions` | ok, SSE y no-stream |
| POST | `/v1/embeddings` | OK: hidden final, mean pooling + L2 |
| OPTIONS | cualquier ruta | preflight CORS |

## Chat

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":16,"temperature":0}'
```

Respuesta:

```json
{"id":"chatcmpl-1","object":"chat.completion","choices":[{"index":0,
 "message":{"role":"assistant","content":"Hello! How can I help you today?"},
 "finish_reason":"stop","logprobs":null}],
 "usage":{"prompt_tokens":31,"completion_tokens":9,"total_tokens":40}}
```

SSE:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true,
       "stream_options":{"include_usage":true}}'
```

Emite `chat.completion.chunk`, deltas de `content`/`reasoning_content`, chunk
final con `finish_reason`, chunk de `usage` si se pide y `[DONE]`.

## Tools

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Weather in Paris?"}],
       "tools":[{"type":"function","function":{"name":"get_weather",
         "parameters":{"type":"object","properties":{"city":{"type":"string"}},
         "required":["city"]}}}],
       "tool_choice":"auto","parallel_tool_calls":true}'
```

Qwen2.5-3B devuelve:

```json
{"finish_reason":"tool_calls","message":{"content":"","tool_calls":[
 {"id":"call_1","type":"function","function":{
   "name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}}
```

Se soportan `tool_choice: none|auto|{function:name}` y
`parallel_tool_calls`. El parser usa la gramática de tool calls del motor para
evitar JSON inválido cuando el modelo entra en modo tool.

## JSON Schema

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Ada, 36, only JSON"}],
       "response_format":{"type":"json_schema","json_schema":{"name":"person",
         "schema":{"type":"object","properties":{"name":{"type":"string"},
         "age":{"type":"integer"}},"required":["name","age"]}}}}'
```

La generación queda restringida por `JsonSchemaGrammar`; también se acepta
`response_format: {"type":"json_object"}`.

## Razonamiento

`reasoning_effort` se acepta. Si es `low`/`none`/`high`, se añade una directiva
de sistema breve; para modelos que no exponen presupuesto de razonamiento es
una aproximación. LFM2.5 separa el contenido:

```json
{"message":{"content":"","reasoning_content":"The user says \"Hello\"..."}}
```

En streaming los deltas van en `reasoning_content` y después en `content`.

## Embeddings

`/v1/embeddings` usa una política explícita:

1. forward completo del modelo;
2. **mean pooling** de la hidden final sobre tokens no especiales
   (BOS/EOS/UNK fuera);
3. normalización **L2**;
4. `dimensions` opcional trunca y renormaliza.

```bash
curl http://127.0.0.1:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input":["Hello world","OpenCL"],"model":"local"}'
```

Devuelve `object: list`, `data[].embedding`, `model` y
`usage.prompt_tokens`. Se aceptan strings, arrays de strings y arrays de tokens;
máximo 64 entradas. No es un modelo de embeddings dedicado: es la hidden de un
modelo causal con pooling documentado.

## Sesiones, prompt cache y snapshots

Cada petición puede declarar sesión con `X-Session-Id` o con `user`/`session_id`
en el body. El servidor mantiene un **snapshot de estado por sesión**:

- al cambiar de sesión guarda KV, shortconv/Mamba y posición de la sesión
  activa (`--max-session-mb`, 512 MB por defecto);
- al volver a una sesión restaura su snapshot y reutiliza el prefijo;
- mantiene hasta `--max-sessions` (4 por defecto), con evicción LRU;
- si el prompt no empieza por el prefijo guardado, resetea esa sesión;
- en no-stream devuelve `X-IH-Prefix-Tokens` para diagnosticar el acierto;
- con `--session-dir DIR` persiste cada snapshot en disco (`<hex>.bin` +
  `<hex>.json`) y los recarga al arrancar, sobreviviendo a reinicios;
- con `--session-key`/`IH_SESSION_KEY` cifra el `.bin` **y** el `.json` de
  metadatos con **ChaCha20-Poly1305** y deriva la clave con
  PBKDF2-HMAC-SHA256 (`--session-kdf-iterations`, 120000 por defecto);
- los snapshots son compatibles con KV paginada (`--kv-paged`), incluidos
  sinks/recent y la tabla de bloques física;
- cada snapshot guarda un fingerprint (`context`, `paged`, `block_size`,
  `kv_type`, `backend`) y se ignora si el arranque no coincide.

Probado A → B → A en CPU y OpenCL: al volver a A se reutilizan 43 tokens de
prefijo. Tras reiniciar y recargar el snapshot, la conversación extendida
reutiliza 67 tokens (CPU, OpenCL, cifrado y KV paginada).

## `logprobs` y `n`

- `logprobs` y `top_logprobs` se devuelven en `choices[].logprobs` para
  chat/completions no-stream.
- `n` genera hasta 4 muestras; en streaming solo se admite `n=1`.
- `usage` suma prompt/completion de todas las muestras.

## `reasoning_effort`

Presupuesto exacto cuando el modelo usa `<think>...</think>` y el token de
cierre es único (LFM2.5):

| Valor | Tokens de razonamiento |
|---|---:|
| `none` | 0 (cierra al abrir) |
| `low` | 64 |
| `medium` | 256 |
| `high` | 1024 |

Al agotar el presupuesto se fuerza `</think>` y el modelo continúa con la
respuesta. Para modelos sin ese marcador solo se añade una directiva de sistema.

## Compatibilidad OpenAI

Soportado: `messages`, `prompt`, `max_tokens`/`max_completion_tokens`,
`temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `repeat_penalty`,
`presence_penalty`, `frequency_penalty`, `seed`, `stop`, `stream`,
`stream_options.include_usage`, `tools`, `tool_choice`,
`parallel_tool_calls`, `response_format`, `reasoning_effort`.

Errores con formato OpenAI:

```json
{"error":{"message":"...","type":"invalid_request_error",
          "param":null,"code":"unsupported"}}
```

## Límites

- **Batching OpenCL (G2.3/G2.4):** con backend `opencl_gen9`, modelo con KV
  lineal y hasta `--batch-sequences` peticiones activas, el decode comparte un
  `forward_batch` con una KV por petición. Medido en la UHD 620: 1B Q4_K
  **2,08×** con 4 peticiones y **2,59×** con 8; Qwen2.5-7B Q4_K **1,94×** con
  4. `--max-concurrent` debe ser ≥ las peticiones en vuelo.
  `--batch-sequences 0|1` vuelve al serializado. `mamba3`, `lfm2` denso y
  `--kv-paged` quedan fuera; `lfm2moe`/`smallthinker` entran con reset de
  shortconv.
- **Grammar/JSON Schema, tools y `logprobs`** se ejecutan dentro del lote con
  `logits_filter`/`stop_condition`/`compute_logprobs`; ya no pausan el lote.
  El serializado queda para CPU, embeddings y snapshots persistidos.
- **Prefijo KV por sesión (batched):** con `x-session-id` o `session_id` se fija
  una ranura y se reutiliza el prefijo común en el siguiente turno. Es en
  memoria y por proceso: no lee/escribe los snapshots de `--session-dir`. Dos
  peticiones concurrentes de la misma sesión no comparten prefijo. En modelos
  shortconv solo se reutiliza una extensión exacta del prefijo cacheado.
- **Prioridad y cancelación:** `x-ih-priority` o `priority` (0–3) ordena la
  admisión sin expropiar; la cancelación se detecta por `poll` del socket o
  fallo de escritura SSE. Un cliente que deja de leer sin cerrar no se detecta.
- Snapshots en memoria por defecto; `--session-dir` los persiste. Sin
  `--session-key` el `.bin` no va cifrado: usa un directorio privado.
- **Una KV activa en el camino serializado** (snapshots para alternar
  sesiones); el scheduler batched mantiene hasta `--batch-sequences` KV
  residentes y las sesiones fijadas que quepan en `--max-sessions` (LRU).
- No multimodal ni LoRA en el servidor. MCP se usa desde `ihengine agent` y
  `ihengine mcp`, no como endpoint del servidor.
- Tool calls: se soportan los marcadores de las familias de chat del motor;
  otros formatos requieren su parser.
- El transporte es HTTP/1.1 con `Connection: close`; SSE termina al cerrar.

## Reproducir la validación

```bash
./build/ihengine serve --model ../workspace/models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --backend cpu --cpu-quantized --context 512 --port 8099 --no-hash

curl -sS http://127.0.0.1:8099/health
curl -sS http://127.0.0.1:8099/v1/models
curl -sS http://127.0.0.1:8099/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":16,"temperature":0}'
```

Pruebas realizadas: SmolLM2-135M (chat, SSE, usage, JSON Schema), Qwen2.5-3B
(tool calls, SSE, auth, CORS) y LFM2.5-24B (reasoning_content en SSE y
no-stream). Tests del motor: **770/770**.
