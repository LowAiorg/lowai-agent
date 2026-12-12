# Cliente MCP local (2026-12-08)

Estado: **cliente MCP funcional por stdio y Streamable HTTP**, con herramientas,
recursos, prompts, reconexión y snapshots de sesión cifrados/paginados. Sin
dependencias externas para stdio; HTTP usa curl solo para `https://`.

## Comandos

```bash
# herramientas (stdio)
ihengine mcp --command "python3 servidor_mcp.py" --json

# herramientas (HTTP)
ihengine mcp --http http://127.0.0.1:8077/mcp --json

# invocar una herramienta con nombre prefijado
ihengine mcp --http http://127.0.0.1:8077/mcp \
  --call mcp__echo --args '{"text":"hola"}'

# varios servidores a la vez (prefijo automático server1/server2)
ihengine mcp \
  --command "python3 servidor_a.py" \
  --http http://127.0.0.1:8077/mcp --json

# prefijos explícitos, emparejados por orden con el endpoint
ihengine mcp \
  --command "python3 files.py" --prefix files \
  --command "python3 web.py" --prefix web \
  --call mcp__web__fetch --args '{"url":"https://example.com"}'

# recursos y prompts
ihengine mcp --http http://127.0.0.1:8077/mcp --list-resources --json
ihengine mcp --http http://127.0.0.1:8077/mcp --read-resource file:///demo.txt
ihengine mcp --http http://127.0.0.1:8077/mcp --list-prompts --json
ihengine mcp --http http://127.0.0.1:8077/mcp \
  --get-prompt greet --args '{"who":"Ada"}'

# autenticación HTTP
ihengine mcp --http https://host/mcp --token "$MCP_TOKEN" --json
ihengine mcp --http https://host/mcp \
  --header "X-Api-Key: ..." --header "X-Team: local" --json
```

`ihengine agent` usa los mismos endpoints y además puede inyectar recursos y
prompts en el contexto:

```bash
ihengine agent --model M.gguf --context 2048 \
  --prompt "..." \
  --mcp-command "python3 servidor_mcp.py" --mcp-timeout 30

# HTTP, dos servidores y contexto MCP
ihengine agent --model M.gguf --context 2048 \
  --prompt "..." \
  --mcp-http http://127.0.0.1:8077/mcp --mcp-token "$MCP_TOKEN" \
  --mcp-resource file:///demo.txt \
  --mcp-prompt greet
```

`--mcp-resource` y `--mcp-prompt` añaden un mensaje `system` con el contenido
devuelto por el servidor antes del prompt del usuario.

## Protocolo

### stdio

- JSON-RPC 2.0, mensajes delimitados por `\n`.
- `initialize`, `notifications/initialized`, `tools/list` (paginado por
  `nextCursor`) y `tools/call`.
- El proceso hijo se termina al salir (`SIGTERM`, luego `SIGKILL`).

### Streamable HTTP

- `POST` JSON-RPC a un único endpoint.
- Acepta respuesta `application/json`, arrays JSON-RPC y `text/event-stream`
  (se busca el mensaje con el `id` pedido).
- Guarda `Mcp-Session-Id` de la respuesta de `initialize` y lo envía en las
  siguientes peticiones, junto con `MCP-Protocol-Version`.
- `https://` se ejecuta con `curl`; `http://` usa sockets POSIX propios.
- Cabeceras extra con `--header`/`--mcp-header`; `--token` añade
  `Authorization: Bearer`.

### Herramientas, recursos y prompts

- Herramientas: `mcp__<tool>` (un servidor) o `mcp__<prefijo>__<tool>` (varios).
  El nombre original se conserva por servidor.
- Recursos: `resources/list` y `resources/read`. Se aplanan `contents[].text`;
  los `blob` se resumen como `[blob N base64 chars]`.
- Prompts: `prompts/list` y `prompts/get`. Se aplanan `messages[].content` como
  `rol: texto`.
- Los errores de recursos/prompts se devuelven como `{"error": "..."}`.

### Reconexión

- Si el proceso stdio muere o el servidor HTTP responde `404` (sesión perdida),
  el cliente reinicializa una vez y reintenta.
- **No** se reintentan `tools/call`: un fallo de transporte tras enviar la
  llamada podría duplicar efectos secundarios.
- La lista de herramientas no se re-descubre al reconectar para no cambiar los
  nombres que el modelo ya vio.

## Ejemplo de servidor de prueba

```python
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        out = {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
            "serverInfo": {"name": "mock", "version": "1"}}}
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        out = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [{
            "name": "echo", "description": "Echo text",
            "inputSchema": {"type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"]}}]}}
    elif method == "tools/call":
        text = msg["params"]["arguments"].get("text", "")
        out = {"jsonrpc": "2.0", "id": mid,
               "result": {"content": [{"type": "text", "text": text}]}}
    else:
        out = {"jsonrpc": "2.0", "id": mid,
               "error": {"code": -32601, "message": "unknown method"}}
    print(json.dumps(out), flush=True)
```

## Seguridad

- El servidor stdio es un proceso local que el usuario arranca explícitamente.
- Sus herramientas **no pasan por el sandbox de `agent_tools`**: los permisos
  `--allow-write/--allow-shell/--allow-net` no se aplican. Hay que confiar en
  ese servidor o ejecutarlo en un entorno restringido.
- HTTP soporta bearer/headers estáticos; no hay OAuth, DCR ni rotación de
  tokens. Para `https://` el certificado lo valida curl.
- `--token` es visible en la lista de procesos; preferir variables de entorno.

## Límites

- Hasta 16 servidores MCP por proceso.
- HTTP: solo `POST`; no se abre el `GET` SSE de mensajes iniciados por el
  servidor ni se usa `DELETE` para terminar la sesión.
- Sin reintentos de `tools/call` (ver arriba).
- Sin recursos/prompts MCP expuestos como herramientas al modelo; se inyectan
  como contexto con `--mcp-resource`/`--mcp-prompt`.
