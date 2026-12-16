# Genesys Desktop Agent · SDD del modo agente y herramientas

## Objetivo

Integrar en la aplicación Qt un modo agente unificado, seguro y controlado que
amplíe el antiguo modo de tres operaciones de archivo (`fs.list`, `fs.read` y
`fs.create`) con edición, borrado, búsqueda, ejecución controlada, Git, red,
MCP, sensores locales, sandbox Python y tareas persistentes.

La seguridad se basa en tres barreras independientes:

1. **Permisos explícitos por capacidad** en `Proyecto → Permisos del agente…`.
   Por defecto solo están activas lectura/búsqueda, creación de archivos nuevos
   y tareas. Edición, borrado, shell, Git, red, MCP, sistema y sandbox están
   desactivados hasta que la persona los activa y se guardan en `settings.ini`.
2. **Esquema JSON dinámico** enviado al planificador. El motor solo puede
   proponer herramientas incluidas en el esquema derivado de los permisos
   activos.
3. **Validación y ejecución en Qt** con rutas relativas al proyecto, rechazo de
   `..`, rutas absolutas, nombres sensibles y enlaces simbólicos, límites de
   tiempo/tamaño/salida y confirmación previa a toda operación sensible.

## Flujo de una petición

1. La app exige motor listo y carpeta de proyecto seleccionada.
2. Si la orden coincide con el enrutado rápido español (listar, leer, crear),
   se evita el planificador.
3. En otro caso, Qt envía `action: "plan"` con:
   - prompt de sistema con las herramientas permitidas,
   - petición y resultados previos como datos no confiables,
   - objeto `schema` con las alternativas válidas (`final` o `tool` + `args`).
4. El motor `genesys-da-inference-engine` usa ese esquema en su gramática JSON
   (con el esquema antiguo como respaldo si no llega ninguno).
5. Qt valida la respuesta con `ToolProposal::parse` y
   `AgentTools::validateArguments`. Si la herramienta no está permitida se
   detiene el agente.
6. Las herramientas sensibles muestran un diálogo **Confirmar herramienta** con
   vista previa (ruta, contenido, diff aproximado, comando, URL o código). El
   botón por defecto es No.
7. `AgentTools::execute` ejecuta la operación y el resultado se muestra en el
   chat como rol herramienta. El bucle admite hasta ocho operaciones, rechaza
   repeticiones idénticas y no inventa resultados.

## Catálogo de herramientas

| Herramienta | Permiso | Confirmación | Descripción y límites |
|---|---|---|---|
| `fs.list` | `files` | No | Lista hasta 200 entradas visibles del proyecto |
| `fs.read` | `files` | No | Lee texto UTF-8 hasta 256 KiB y 400 líneas |
| `fs.file_info` | `files` | No | Tamaño, fecha y número de líneas |
| `fs.glob` | `files` | No | Patrón glob relativo, máximo 500 resultados |
| `fs.grep` | `files` | No | Expresión regular en archivos de hasta 1 MiB, máx. 200 resultados |
| `fs.tree` | `files` | No | Árbol acotado por profundidad (1–8) y entradas (máx. 1000) |
| `fs.outline` | `files` | No | Símbolos o cabeceras de archivos de código/Markdown |
| `fs.create` | `create` | Sí | Solo archivos nuevos; nunca sobrescribe |
| `fs.write` | `edit` | Sí | Crea o sobrescribe un archivo de forma atómica |
| `fs.edit` | `edit` | Sí | Reemplazo exacto único en archivo existente |
| `fs.delete` | `delete` | Sí | Elimina un archivo normal; no enlaces ni directorios |
| `shell.run` | `shell` | Sí | Comando sin shell libre, sin tuberías/redirecciones/encadenamientos |
| `project.tests` | `shell` | Sí | Detecta y ejecuta pruebas Rust, Python o Node |
| `run_build` | `shell` | Sí | Detecta y ejecuta compilación ninja/cmake/cargo/npm/make |
| `git.status`, `git.diff`, `git.log`, `git.branch` | `git` | No | Consultas Git de solo lectura |
| `git.add`, `git.commit`, `git.push`, `git.pull` | `git` | Sí | Operaciones Git con argumentos validados y sin prompt interactivo |
| `web.fetch` | `network` | Sí | GET HTTP(S) con curl, límites de tiempo y tamaño |
| `web.download` | `network` | Sí | Guarda en `descargas/` dentro del proyecto, sin sobrescribir |
| `web.search` | `network` | Sí | Búsqueda HTML en DuckDuckGo, máximo 10 resultados |
| `mcp.list`, `mcp.call`, `mcp.read_resource`, `mcp.get_prompt` | `mcp` | Sí | Cliente MCP del servidor configurado en la interfaz |
| `host.datetime`, `host.memory`, `host.disk`, `host.cpu`, `host.network`, `host.system`, `host.temperature` | `host` | No | Sensores locales de solo lectura |
| `sandbox.run` | `sandbox` | Sí | Python con bubblewrap: sin red, HOME oculto, raíz de solo lectura |
| `todo.read`, `todo.write` | `todo` | No | Lista persistente en `$GENESYS_QT_HOME/agent/todos.json` |

## Seguridad de archivos

`FileTools` mantiene el acceso mediante descriptores abiertos relativos al
proyecto con `O_NOFOLLOW`:

- Se rechazan rutas absolutas, `..`, componentes vacíos y nombres sensibles
  (`.env`, claves, credenciales, certificados, `.git`, `.ssh`, `.gnupg`,
  `.aws`, `.kube`, `.docker`).
- Las búsquedas y el árbol omiten archivos ocultos, enlaces simbólicos y
  carpetas de compilación/dependencias.
- Las escrituras y ediciones usan temporal en el mismo directorio, `fsync` y
  `renameat` atómico; se rechazan enlaces simbólicos y destinos no regulares.
- `fs.delete` solo elimina archivos regulares dentro del proyecto.

## Red y descargas

- Solo se aceptan URL `http://` y `https://` válidas.
- `curl` se ejecuta con argumentos fijos, tiempo máximo, tamaño máximo y sin
  shell.
- `web.fetch` devuelve texto acotado y elimina scripts/estilos al pedir texto.
- `web.download` escribe primero un temporal y renombra a `descargas/` con
  nombre saneado y sufijo si ya existe.

## Git

Se invoca `git -C <proyecto>` con argumentos fijos o validados, entorno
filtrado y sin prompts interactivos (`GIT_TERMINAL_PROMPT=0`,
`GIT_ASKPASS=/bin/true`). Las rutas de `git add` no pueden empezar por guion ni
salir del proyecto; remoto y rama se validan con una lista blanca.

## Shell, pruebas y builds

`shell.run` no usa `/bin/sh`: divide el comando con reglas de comillas simples y
dobles y rechaza `|`, `&`, `;`, `<`, `>`, `$`, comillas invertidas, paréntesis y
saltos de línea. Se ejecuta en el proyecto con entorno filtrado, sesión propia,
límite de tiempo (1–300 s) y salida acotada a 32 KiB. `project.tests` y
`run_build` eligen un ejecutable detectado, sin aceptar comandos libres.

## MCP

- El servidor se configura en la UI como comando stdio o URL HTTP(S); el token
  opcional se lee de `GENESYS_MCP_TOKEN` y no se persiste en el repositorio.
- El cliente síncrono soporta `initialize`, `tools/list`, `tools/call`,
  `resources/list`, `resources/read`, `prompts/list` y `prompts/get`, con timeout.
- Las herramientas MCP están fuera del sandbox de archivos, por lo que el
  permiso `mcp` está desactivado por defecto y cada llamada pide confirmación
  mostrando el servidor y los argumentos.

## Sandbox Python

`sandbox.run` falla cerrado si no existe `bubblewrap` o el sistema bloquea los
namespaces. Usa `--ro-bind / /`, tmpfs para `/home`, `/root`, `/run` y `/tmp`,
directorio de trabajo temporal, `--unshare-net`, `--unshare-pid`, `--clearenv`,
`--cap-drop ALL` y límites de CPU, memoria, tamaño de archivo, procesos y
descriptores. El código se limita a 64 KiB y la salida a 32 KiB.

## Sensores del sistema

Las herramientas `host.*` leen información local de solo lectura (`/proc`,
`/sys`, `QStorageInfo`, `QSysInfo`, `getifaddrs`). Están bajo el permiso `host`,
desactivado por defecto.

## Criterios de aceptación

- `agent-tools-test` valida catálogo, esquema dinámico, permisos por defecto,
  validación de argumentos, edición/escritura/borrado, búsqueda, Git, shell,
  pruebas, sensores, sandbox, tareas persistentes, MCP stdio y red local.
- `tool-proposal-test` y `file-tools-test` amplían la cobertura del parser y de
  las operaciones de archivo.
- `backend-test` verifica que el esquema del planificador se transmite al motor.
- La ayuda F1, `/config` y `/estado` muestran el modo, permisos y servidor MCP.
- El paquete `.deb` incluye este documento y pasa `check-qt-deb.sh`.
- Las suites Qt y C++ (`ctest`) y las comprobaciones documentales pasan.
