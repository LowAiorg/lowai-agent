# JULIA

JULIA es un asistente local para Ubuntu/GNOME que combina chat, voz, memoria persistente y herramientas reales del sistema. Se abre desde un icono en la barra superior, funciona sin enviar la conversación a servicios externos y usa un modelo GGUF local con un motor propio integrado, llama.cpp y Memvid.

- Repositorio: <https://github.com/lordpietre/julia>
- Motor interno: integrado en JULIA (`memvid-agent-core`); no se instala como programa aparte.
- Licencia: Apache-2.0
- Plataforma principal: Ubuntu 24.04 amd64, GNOME Shell 46. El paquete está preparado para Ubuntu 24.04 o posterior.

## Un solo producto

JULIA es el único programa que se instala y se ejecuta. El motor que antes se desarrollaba como `aten-ia` está integrado como biblioteca interna (`memvid-agent-core`) dentro del backend de JULIA: no se instala un comando `aten-ia`, no hay un segundo servicio y el usuario solo ve JULIA. La documentación, el paquete, el lanzador, los datos y la interfaz usan el nombre JULIA; la procedencia y la licencia del motor se conservan en la sección de licencias.

---

## Índice

1. [Qué hace](#qué-hace)
2. [Arquitectura](#arquitectura)
3. [Requisitos](#requisitos)
4. [Instalación del paquete](#instalación-del-paquete)
5. [Primer arranque](#primer-arranque)
6. [Uso diario](#uso-diario)
7. [Conversaciones y memoria](#conversaciones-y-memoria)
8. [Proyectos y archivos](#proyectos-y-archivos)
9. [Herramientas deterministas](#herramientas-deterministas)
10. [Agente y tool calling](#agente-y-tool-calling)
11. [Código y sandbox](#código-y-sandbox)
12. [Aprendizaje de lenguajes](#aprendizaje-de-lenguajes)
13. [CPU y GPU](#cpu-y-gpu)
14. [Datos y configuración](#datos-y-configuración)
15. [Estructura del repositorio](#estructura-del-repositorio)
16. [Módulos y funciones](#módulos-y-funciones)
17. [Seguridad y límites](#seguridad-y-límites)
18. [Compilación](#compilación)
19. [Empaquetado `.deb`](#empaquetado-deb)
20. [Integración continua](#integración-continua)
21. [Pruebas](#pruebas)
22. [Solución de problemas](#solución-de-problemas)
23. [Limitaciones y siguientes pasos](#limitaciones-y-siguientes-pasos)
24. [Licencia](#licencia)

---

## Qué hace

JULIA combina dos rutas de respuesta:

- **Ruta determinista:** las consultas claras del equipo se ejecutan directamente, sin pedir al modelo que elija una herramienta. Funciona incluso mientras el modelo se descarga o carga. Ejemplos: temperatura, memoria, disco, CPU, red, sistema, hora, lectura de un archivo y apertura de un archivo.
- **Ruta del modelo:** el chat general, la escritura de código, los títulos de conversación y las tareas de varios pasos usan el modelo local. En modo agente, el modelo recibe un catálogo reducido de herramientas, responde con JSON y Python valida y ejecuta cada acción.

Capacidades principales:

- Chat GTK en español, con tema claro/oscuro, texto seleccionable y bloques de código monoespaciados.
- Selector de modelo en Configuración, con catálogo de modelos verificados y descarga al cambiar.
- Indicador en la barra superior para abrir u ocultar el chat, crear conversaciones, copiar el historial, hablar, abrir proyectos o salir.
- Conversaciones independientes, guardadas de forma atómica y con título generado por el modelo.
- Historial de entrada con `↑`/`↓` y copia de la conversación completa.
- Voz local con Vosk y respuesta hablada con Speech Dispatcher.
- Memoria persistente Memvid: conocimiento, proyectos y lotes de conversación.
- Aprendizaje de documentación por lenguaje (`aprende python`, `aprende lisp`, `/learn c++`).
- Herramientas de host, archivos, proyecto, shell acotado, web, tareas y sandbox.
- Panel de mapas incrustado con WebKit2GTK; proveedor OpenStreetMap o Google Maps seleccionable.
- Backends CPU genérico, CPU AVX2 y GPU NVIDIA CUDA.
- Paquete `.deb` con el programa, los backends, Vosk y el modelo de voz en español.

---

## Arquitectura

```text
┌──────────────────────────────────────────────────────────────┐
│ JULIA (Python + GTK3)                                       │
│  julia.py        interfaz, indicador, conversaciones, voz    │
│  system_tools.py herramientas deterministas y confirmaciones │
│  agent_loop.py   planificador JSON y bucle de herramientas   │
│  conversation_store.py  un JSON atómico por conversación     │
│  voz.py          enlace ctypes con Vosk                      │
└───────────────┬──────────────────────────────────────────────┘
                │ JSON por stdin/stdout
┌───────────────▼──────────────────────────────────────────────┐
│ julia-backend (Rust)                                         │
│  src/main.rs: chat, code, title, plan, file, project, learn  │
│  memvid-agent-core: llama.cpp, Memvid, catálogo de lenguajes │
└───────────────┬──────────────────────────────────────────────┘
                │
┌───────────────▼──────────────────────────────────────────────┐
│ Modelo GGUF local + memoria .mv2 + documentos indexados      │
└──────────────────────────────────────────────────────────────┘
```

La interfaz nunca ejecuta directamente texto generado por el modelo. El agente propone una herramienta y sus argumentos; `system_tools.py` valida la ruta, el esquema y los límites, pide confirmación cuando corresponde y devuelve un resultado estructurado.

---

## Requisitos

### Para usar el `.deb`

- Ubuntu 24.04 amd64 o posterior, GNOME y la extensión **Ubuntu AppIndicators** activa.
- Conexión a Internet en el primer arranque para descargar el modelo de lenguaje (~1,1 GB).
- Espacio libre para el modelo y la memoria (`~/.local/share/julia`).
- Micrófono y PulseAudio para la voz; Speech Dispatcher para la respuesta hablada.
- `bubblewrap` y AppArmor para el sandbox; el paquete instala el perfil necesario.
- `gir1.2-webkit2-4.1` para el panel de mapas incrustado.
- `xdg-utils` para abrir archivos con la aplicación predeterminada.
- `git` para las herramientas de repositorio.
- Opcional: GPU NVIDIA con driver y bibliotecas CUDA para el backend GPU.

### Para compilar

- Rust 1.100.0 (fijado por `rust-toolchain.toml`).
- `build-essential`, `cmake`, `libssl-dev`, `clang`, `libclang-dev`, `pkg-config`.
- `dpkg-dev`, `fakeroot`, `binutils` para el paquete.
- Para CUDA: `nvidia-cuda-toolkit` y `g++-12`.
- Python 3, `python3-gi` y `gir1.2-gtk-3.0` para ejecutar las pruebas de interfaz.

---

## Instalación del paquete

> El paquete se llama `julia-voz` para no colisionar con el paquete `julia` del lenguaje de programación. La aplicación, el lanzador visible y toda la interfaz se llaman **JULIA**.

```bash
sudo apt install ./julia-voz_0.1.3_amd64.deb
```

`apt` resuelve e instala automáticamente las dependencias declaradas por el paquete. No hace falta instalar Python, Vosk, Rust, WebKit ni Git por separado.

### Dependencias que instala el paquete

- `python3`, `python3-gi`, `gir1.2-gtk-3.0`
- `gir1.2-webkit2-4.1` para el panel de mapas
- `libayatana-appindicator3-1` para el indicador
- `xdg-utils` para abrir archivos
- `git` para las herramientas de repositorio
- `bubblewrap` y `apparmor` para el sandbox
- `pulseaudio-utils` para el micrófono
- `speech-dispatcher` y `speech-dispatcher-espeak-ng` para la voz
- `libnotify-bin` para notificaciones
- Bibliotecas base: `libc6`, `libgcc-s1`, `libgomp1`, `libstdc++6`

Recomendados (apt los instala por defecto; `--no-install-recommends` los omite):

- `gnome-shell-extension-appindicator` para mostrar el indicador en GNOME.

Sugeridos (apt **no** los instala por defecto; JULIA los ofrece al detectar NVIDIA):

- `libcudart12` y `libcublas12` para el backend NVIDIA CUDA.

En equipos sin NVIDIA o sin la extensión, JULIA se instala y funciona en CPU y en la ventana normal.

No son dependencias del paquete: la conexión a Internet, el espacio para el modelo (`~/.local/share/julia`) ni el micrófono físico; se comprueban al usar la función correspondiente.

Después abre **JULIA** en el menú de aplicaciones o pulsa su icono en la barra superior. El paquete incluye:

- `/usr/bin/julia-voz` — lanzador que elige AVX2 o genérico según la CPU.
- `/usr/lib/julia/julia.py`, `system_tools.py`, `agent_loop.py`, `conversation_store.py`, `voz.py`.
- `/usr/lib/julia/models_catalog.json` — catálogo de modelos del selector.
- `/usr/lib/julia/julia-backend-generic`, `julia-backend-avx2` y, si se compiló, `julia-backend-cuda`.
- `/usr/lib/julia/libvosk.so` y `/usr/share/julia/vosk-model-small-es-0.42`.
- `/usr/share/applications/julia-voz.desktop`.
- `/etc/apparmor.d/bwrap` para permitir el sandbox de usuario.

Desinstalar el paquete no borra `~/.local/share/julia`: conserva conversaciones, configuración, modelos y conocimiento. Para borrar también los datos personales hay que eliminar esa carpeta manualmente.

### Docker y contenedores

El `.deb` se puede instalar en una imagen `ubuntu:24.04`:

```bash
docker run --rm -it \
  -v "$PWD/julia-voz_0.1.3_amd64.deb:/tmp/julia.deb:ro" \
  -v julia-data:/root/.local/share/julia \
  ubuntu:24.04
```

Dentro del contenedor:

```bash
apt-get update
apt-get install -y /tmp/julia.deb
```

Para una imagen mínima sin GNOME, usa `apt-get install --no-install-recommends /tmp/julia.deb`; la ventana y el chat siguen funcionando, pero el indicador de GNOME no estará disponible. Las bibliotecas CUDA son `Suggests`, así que no se instalan automáticamente en ningún caso.

Comprobaciones realizadas en `ubuntu:24.04`:

- `apt` resuelve todas las dependencias y el paquete queda `install ok installed`.
- `python3` importa GTK 3 y WebKit2 4.1.
- Están presentes `julia-backend-generic`, `julia-backend-avx2` y el catálogo de modelos.
- `dpkg -V julia-voz` queda limpio si se desactiva la exclusión de documentación que traen algunas imágenes Docker (`/etc/dpkg/dpkg.cfg.d/excludes`).

JULIA es una aplicación de escritorio: para abrir la interfaz dentro de un contenedor hacen falta un servidor X11/Wayland, DBus y, para voz, acceso a PulseAudio y `/dev/snd`. Sin esos elementos la instalación es correcta, pero no se puede usar la ventana ni el micrófono. El modelo de lenguaje no va dentro del `.deb`: se descarga en el primer arranque, por lo que el contenedor necesita Internet y un volumen para `~/.local/share/julia`. El sandbox puede requerir `--privileged` o una política de namespaces adecuada; si no está disponible, JULIA lo indica y sigue funcionando.

---

## Primer arranque

1. JULIA crea `~/.local/share/julia/` y arranca el backend.
2. Si falta el modelo, descarga `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` desde Hugging Face y verifica su SHA-256.
3. Mientras descarga o carga, se puede escribir o hablar. El mensaje queda en cola y se envía al terminar.
4. La barra de estado muestra descarga, carga, errores y la opción de cancelar o reintentar el motor.
5. Las consultas deterministas del equipo siguen funcionando durante la carga.

El modelo se puede cambiar en `config.json`. El modelo de voz se puede preparar en desarrollo con `preparar-voz.sh`.

---

## Uso diario

### Ventana e indicador

- El icono **JULIA** de la barra abre o cierra el chat.
- **☰** abre la lista de conversaciones y permite crear otra.
- **⧉** copia título, roles, fechas y todos los mensajes.
- **⚙** abre Configuración: modelo de lenguaje, CPU/GPU y proveedor de mapas.
- **?** muestra el catálogo de herramientas.
- **🛠** activa el modo agente para tareas de varios pasos.
- **🔊 Voz** activa o desactiva la respuesta hablada.
- **Proyecto** selecciona una carpeta para indexarla.
- **Reintentar motor** reinicia el backend sin borrar el historial.
- **Cancelar tarea** interrumpe una descarga, una herramienta o el agente.

### Teclado

| Atajo | Acción |
|---|---|
| `Intro` | Enviar el mensaje |
| `Mayús+Intro` | Nueva línea sin enviar |
| `↑` | Recuperar el último mensaje enviado; otra vez, el anterior |
| `↓` | Avanzar en el historial y recuperar el borrador al final |

### Voz

Pulsa **🎙 Hablar**, habla y pulsa **■ Terminar de hablar**. Vosk transcribe en local; la respuesta se reproduce con `spd-say` si **🔊 Voz** está activo. El micrófono solo se abre al pulsar Hablar. La precisión depende del micrófono y del modelo Vosk.

### Consultas rápidas

Escribe o pulsa los botones de temperatura, memoria, disco, CPU, red u hora. También puedes preguntar «¿qué herramientas tienes?» o «ayuda».

### Modelos

En **⚙ Configuración → Modelo de lenguaje** se elige el GGUF que usa JULIA. El catálogo enumera 21 modelos Q4_K_M, desde SmolLM2 360M hasta Phi-4 14B, con tamaño y contexto recomendado. Una entrada en el catálogo no implica que se haya validado la inferencia en todos los equipos. Al guardar:

- Si el modelo ya está descargado, el motor se reinicia con él.
- Si no está descargado, el backend lo descarga al arrancar y muestra el progreso en la barra de estado.
- Los modelos grandes pueden no caber en la RAM disponible o en la VRAM de la GPU; revisa el tamaño antes de elegirlos.
- El modelo actual se conserva si seleccionas el mismo; los modelos personalizados fuera del catálogo aparecen como «Actual».

La lista se genera desde `models_catalog.json`. El paquete la instala en `/usr/lib/julia/models_catalog.json`. `auto` usa la plantilla integrada en el GGUF mediante el reconocedor de llama.cpp; si falta o no es compatible, el motor informa del error. Las 21 referencias fijan una revisión y el SHA-256 publicado por Hugging Face; las configuraciones antiguas conservan el hash que ya tenían, si lo había. Las descargas de arranque y catálogo comparten una ruta que comprueba la firma GGUF y el hash disponible antes de publicar el archivo definitivo. Un hash incorrecto en un archivo existente produce un error y conserva el archivo para su revisión. Cada intento usa un temporal independiente; los fallos recuperables y la cancelación lo eliminan. Una terminación forzada puede dejar un `.aten-model-*.part` huérfano, que no se usa como modelo. La publicación requiere que el sistema de archivos admita enlaces duros; si no los admite, se informa del error.

Para contrastar revisión, tamaño y SHA-256 publicados sin descargar los pesos:
`python3 scripts/ci/check_catalog_hf.py`. Requiere red y registra también la licencia declarada; no certifica la inferencia ni sustituye la revisión legal de cada licencia. Para descargar un modelo del catálogo de forma atómica y verificada:
`python3 scripts/ci/download_catalog_model.py smollm2-360m`. Para comprobar los
GGUF ya descargados: `python3 scripts/ci/check_local_models.py --output /tmp/modelos.json`.
Para reproducir fallos de almacenamiento reales: `python3 scripts/ci/storage_failures.py`
(usa `sudo` para montar un tmpfs de 1 MiB y probar ENOSPC, solo lectura y SIGKILL).

### Modelos incluidos

| Modelo | ID | Tamaño | Contexto | Plantilla |
|---|---|---:|---:|---|
| SmolLM2-360M-Instruct | `smollm2-360m` | ~258 MB | 4096 | `auto` |
| Qwen2.5-Coder-0.5B-Instruct | `qwen2.5-coder-0.5b` | ~379 MB | 8192 | `auto` |
| Qwen2.5-Coder-1.5B-Instruct | `qwen2.5-coder-1.5b` | ~940 MB | 8192 | `auto` |
| Qwen2.5-0.5B-Instruct | `qwen2.5-0.5b` | ~469 MB | 8192 | `auto` |
| Qwen2.5-1.5B-Instruct | `qwen2.5-1.5b` | ~940 MB | 8192 | `auto` |
| Qwen2.5-3B-Instruct | `qwen2.5-3b` | ~1840 MB | 8192 | `auto` |
| SmolLM3-3B-Instruct | `smollm3-3b` | ~1827 MB | 8192 | `auto` |
| Phi-4-mini-Instruct | `phi4-mini` | ~2376 MB | 8192 | `auto` |
| Qwen3-4B-Instruct | `qwen3-4b` | ~2382 MB | 8192 | `auto` |
| Qwen3.5-4B-Instruct | `qwen3.5-4b` | ~2614 MB | 8192 | `auto` |
| Gemma-3-4B-Instruct | `gemma3-4b` | ~2374 MB | 8192 | `auto` |
| Llama-3.2-1B-Instruct | `llama-3.2-1b` | ~770 MB | 8192 | `auto` |
| Llama-3.2-3B-Instruct | `llama-3.2-3b` | ~1926 MB | 8192 | `auto` |
| MiniCPM3-4B | `minicpm3-4b` | ~2355 MB | 8192 | `auto` |
| DeepSeek-Coder-6.7B-Instruct | `deepseek-coder-6.7b` | ~3894 MB | 8192 | `auto` |
| Qwen2.5-Coder-7B-Instruct | `qwen2.5-coder-7b` | ~4466 MB | 8192 | `auto` |
| Qwen3-8B-Instruct | `qwen3-8b` | ~4795 MB | 8192 | `auto` |
| Mistral-7B-Instruct-v0.3 | `mistral-7b` | ~4170 MB | 8192 | `auto` |
| CodeLlama-7B-Instruct | `codellama-7b` | ~3892 MB | 8192 | `auto` |
| Phi-4-14B | `phi4-14b` | ~8634 MB | 8192 | `auto` |
| Gemma-2-9B-It | `gemma2-9b` | ~5494 MB | 8192 | `auto` |

### Mapas

Pide «enséñame Madrid», «muéstrame el mapa de París», «¿dónde está Roma?» o «cómo llegar a Barcelona». JULIA amplía la ventana y muestra un panel WebKit con el mapa; no hace falta que el modelo esté cargado.

- El proveedor se elige en **⚙ Configuración → Mapas**.
- **OpenStreetMap** abre la búsqueda y el mapa de OpenStreetMap.
- **Google Maps** usa su endpoint de mapa incrustado dentro de un iframe.
- El botón **✕** del panel cierra el mapa.
- La consulta del lugar se codifica en la URL; solo se permiten los dominios de los dos proveedores.

---

## Conversaciones y memoria

Cada conversación se guarda en un archivo JSON independiente:

```text
~/.local/share/julia/conversations/<id>.json
```

El archivo contiene `version`, `id`, `title`, `created`, `updated` y `messages`. Cada mensaje tiene `id`, `role` (`user`, `assistant`, `tool`, `error`), `text`, `timestamp` y, si procede, `tool`. La escritura es atómica: archivo temporal, `fsync`, `rename` y `fsync` del directorio. El directorio es `0700` y los archivos `0600`.

- Al arrancar se abre la conversación más reciente.
- El modelo genera un título breve tras el primer intercambio; mientras tanto se usa un título provisional.
- Si el modelo aún está cargando, la petición de título se difiere.
- El historial antiguo de `chat/history.json` se migra una sola vez a una conversación «Historial anterior» sin duplicar mensajes.
- Los lotes de inferencia también se escriben en Memvid `.mv2` para recuperación y memoria.
- La conversación visible y el contexto enviado al modelo están separados: se envía un contexto acotado para no superar la ventana del modelo.

---

## Proyectos y archivos

Selecciona **Proyecto** o escribe «mira este proyecto». JULIA indexa hasta 200 archivos de código y texto, con un máximo de 512 KiB por archivo y 8 MiB en total. Omite carpetas ocultas, `target`, `node_modules`, `vendor`, `dist`, `build`, `venv`, `__pycache__`, `.git` y enlaces simbólicos que salgan del proyecto.

También puedes pedir:

- «lee el archivo ruta/dentro/del/proyecto» — muestra hasta 256 KiB y 400 líneas.
- «abre el archivo ruta con la aplicación» — abre con `xdg-open` tras confirmación.
- «crea el archivo ruta con el texto …» — crea o sobrescribe tras confirmación.
- «lista la carpeta ruta» o «qué hay en ruta» — lista el contenido de una carpeta.
- «analiza la carpeta ruta» — resume archivos, subcarpetas, tamaño y extensiones.
- «cuántos archivos hay en ruta» — cuenta archivos y subcarpetas de forma recursiva.
- «busca TEXTO en el proyecto» o «busca TEXTO en la carpeta ruta» — busca texto o regex.
- «ejecuta las pruebas del proyecto» — detecta Cargo, `unittest` o npm y pide confirmación.

Estas órdenes de una sola acción se resuelven sin pasar por el modelo. El modo
agente queda para peticiones de varios pasos o ambiguas («lista los archivos,
busca los TODO y resúmelo»).

El análisis de carpetas acepta rutas absolutas dentro de tu carpeta personal o
rutas relativas al proyecto seleccionado. Omite archivos ocultos y carpetas como
`target`, `node_modules`, `vendor`, `dist`, `build`, `venv`, `__pycache__` y
`.git`; se detiene a 20 000 archivos o 10 segundos.

Las rutas quedan confinadas a la carpeta seleccionada. Se rechazan rutas absolutas, `..`, enlaces que salgan del proyecto, archivos binarios y nombres habituales de credenciales (`.env`, claves privadas, almacenes de certificados).

---

## Herramientas deterministas

Se ejecutan sin pasar por el modelo y sin descargar nada:

| Herramienta | Función |
|---|---|
| `host.temperature` | Sensores de CPU, NVMe y zonas térmicas, con fuente y unidades |
| `host.memory` | RAM total, disponible y en uso |
| `host.disk` | Espacio libre y ocupado |
| `host.cpu` | Modelo, uso aproximado y carga media |
| `host.network` | Nombre del equipo, IPv4 local, interfaz y puerta de enlace |
| `host.system` | Versión de Ubuntu, núcleo y arquitectura |
| `host.datetime` | Fecha, hora y zona horaria local |
| `fs.read` | Leer un archivo del proyecto |
| `fs.write` | Crear o sobrescribir un archivo, con confirmación |
| `fs.edit` | Reemplazar un texto exacto, con confirmación |
| `fs.delete` | Eliminar un archivo, con confirmación |
| `fs.list` | Listar una carpeta del proyecto |
| `fs.glob` | Buscar archivos por patrón |
| `fs.grep` | Buscar texto o regex dentro del proyecto |
| `fs.open` | Abrir un archivo con la aplicación predeterminada |
| `project.tests` | Ejecutar las pruebas detectadas del proyecto |
| `help` | Mostrar el catálogo de herramientas |

Las lecturas no piden confirmación. Las escrituras, borrados, comandos, descargas, apertura de archivos, acceso web y sandbox sí la piden.

---

## Agente y tool calling

El modo agente se activa con **🛠** o con peticiones que requieren varios pasos («lista los archivos, busca los TODO y resúmelo»).

1. El modelo recibe un prompt de sistema con las herramientas disponibles y un contexto reciente acotado.
2. Debe responder con un único objeto JSON: `{"tool":"nombre","args":{...}}` o `{"final":"respuesta"}`.
3. `agent_loop.py` valida el JSON, comprueba que la herramienta exista y que sus argumentos sean correctos.
4. Si la acción es sensible, se muestra una confirmación con la ruta, URL o comando exacto.
5. La herramienta se ejecuta y el resultado vuelve al modelo.
6. El bucle se limita a 4 pasos; `task` delega una subtarea de 2 pasos sin recursión.

Herramientas del agente:

| Grupo | Herramientas |
|---|---|
| Host | `host.temperature`, `host.memory`, `host.disk`, `host.cpu`, `host.network`, `host.system`, `host.datetime` |
| Archivos | `fs.read`, `fs.list`, `fs.glob`, `fs.grep`, `fs.write`, `fs.edit`, `fs.delete`, `fs.open` |
| Proyecto | `project.select`, `project.tests` |
| Git | `git.status`, `git.diff`, `git.log`, `git.branch`, `git.add`, `git.commit`, `git.push`, `git.pull` |
| Scripts | `script.save` |
| Ejecución | `shell.run`, `sandbox.run` |
| Web | `web.fetch`, `web.search`, `web.download` |
| Tareas | `todo.read`, `todo.write`, `task` |

Límites:

- `shell.run` no usa un shell libre: separa argumentos, prohíbe `|`, `&&`, `||`, `;`, `>`, `<`, backticks y `$(`.
- `web.fetch` limita a 5 MiB y 20 s; `web.download` a 64 MiB y guarda en `~/Downloads` sin ejecutar.
- `fs.write` y `fs.edit` limitan a 256 KiB.
- `fs.grep` limita a 200 archivos y 8 MiB.
- `script.save` guarda hasta 512 KiB en `~/Downloads` sin ejecutar el script.
- `git.add`, `git.commit`, `git.push` y `git.pull` piden confirmación; `git.push` usa las credenciales configuradas en el sistema y nunca las pide JULIA.
- Las herramientas de proyecto y Git requieren una carpeta seleccionada.

### Git

Con un proyecto seleccionado, JULIA puede consultar el repositorio y preparar cambios:

- `git.status`, `git.diff`, `git.log` y `git.branch` son lecturas y no piden confirmación.
- `git.add`, `git.commit`, `git.push` y `git.pull` muestran la carpeta y la acción antes de ejecutarse.
- `git.commit` usa el mensaje indicado; `git.push` y `git.pull` usan las credenciales y el remoto configurados en Git.
- No se ejecuta `git` a través de un shell libre; las rutas se validan dentro del proyecto y `git.pull` usa `--ff-only` para evitar merges inesperados.

Puedes pedirlo en lenguaje natural: «haz un commit de los cambios con el mensaje arregla login», «muéstrame el diff» o «sube la rama actual».

---

## Código y sandbox

Las peticiones de programación usan un prompt específico de código: JULIA escribe funciones completas con imports y evita responder que no puede acceder al hardware. Se puede pedir una prueba en sandbox:

```text
ejecuta en el sandbox este código:
print(6 * 7)
```

Cada bloque de código de una respuesta muestra **⤓ Descargar script**. Al pulsarlo se guarda el código en `~/Downloads` con el nombre y la extensión sugeridos según el lenguaje (`py`, `sh`, `js`, `rs`, etc.); si ya existe, añade un sufijo. El archivo no se ejecuta. El agente también puede usar `script.save` para guardar un script generado.

`sandbox.run` usa **bubblewrap** con:

- Sin red.
- `$HOME` y `/root` ocultos.
- Sistema de solo lectura.
- Directorio temporal de trabajo.
- Límites de CPU, memoria, ficheros, procesos y descriptores.
- 10 s por defecto, 15 s como máximo.
- 64 KiB de código y 32 KiB de salida.
- Confirmación obligatoria antes de ejecutar.

Ubuntu 24.04 restringe los namespaces de usuario con AppArmor. El paquete instala y carga `/etc/apparmor.d/bwrap` para permitir el sandbox sin privilegios.

---

## Aprendizaje de lenguajes

Cuando se detecta un lenguaje en un mensaje, archivo o proyecto, JULIA descarga hasta tres recursos del catálogo de documentación integrado en JULIA, los extrae, los fragmenta y los guarda en Memvid antes de responder.

- `aprende python`, `aprende lisp`, `aprende de c++`, `/learn rust`.
- Se reconocen Lisp, Scheme, Racket, Clojure, Haskell, Ruby, Kotlin, Swift, Scala, Lua, Perl, Elixir, Dart, Bash, SQL, Fortran, Python, Rust, JavaScript, TypeScript, C, C++, Java, Go, PHP y C#.
- El aprendizaje explícito fuerza la descarga aunque el lenguaje ya figure como instalado.
- Se prefieren recursos HTML/texto sobre PDF/EPUB; los PDFs se usan si no hay texto.
- Cada recurso tiene un límite de 5 MiB y 20 s.
- Si falla el catálogo o la descarga, se avisa y no se marca el lenguaje como aprendido.
- La documentación aprendida queda disponible para el RAG keyword de Memvid; no se modifican los pesos del modelo.

---

## CPU y GPU

El backend se elige al arrancar:

- **CPU AVX2:** requiere `sse4_2`, `avx`, `avx2`, `fma`, `f16c` y `bmi2`. Es el más rápido en CPU.
- **CPU genérico:** funciona en procesadores sin AVX2; puede ser mucho más lento.
- **GPU NVIDIA CUDA:** usa `julia-backend-cuda` y solicita por defecto todas las capas; se pueden limitar con `JULIA_N_GPU_LAYERS`.

En **⚙ Configuración** se detecta NVIDIA con `nvidia-smi` y se permite elegir CPU o GPU. El modo se guarda en `~/.local/share/julia/backend` y el motor se reinicia al cambiarlo.

Si hay GPU NVIDIA y el paquete incluye `julia-backend-cuda` pero faltan las bibliotecas `libcudart12` o `libcublas12`, JULIA lo detecta al abrir el chat y en Configuración, y pregunta si quiere instalarlas. La instalación usa `pkexec apt-get install` (pedirá la contraseña de administrador); si se cancela, no vuelve a preguntar y el botón **Instalar CUDA** sigue disponible en Configuración. JULIA no instala ni actualiza el driver NVIDIA.

El backend CUDA se compila por defecto para `sm_50` (Quadro K2200/Maxwell). Para otra GPU:

```bash
JULIA_CUDA_ARCH=75 ./compilar-gpu.sh
```

La GPU necesita VRAM suficiente para el modelo, la caché y el contexto. Si no hay GPU, driver o backend CUDA, JULIA puede elegir CPU al iniciar; si CUDA falla durante la carga, muestra el error y no cambia silenciosamente la medición a CPU.

---

## Datos y configuración

```text
~/.local/share/julia/
├── config.json                 configuración del motor de JULIA
├── backend                     cpu o cuda
├── map_provider                osm o google
├── conversations/              un JSON por conversación (0700/0600)
├── chat/                       lista de tareas y datos auxiliares
├── memory/
│   ├── core.mv2                memoria principal
│   ├── conversations/          segmentos .mv2 de inferencia
│   ├── knowledge/              documentos aprendidos
│   ├── knowledge_index.jsonl   índice keyword
│   ├── languages_catalog.json  catálogo de lenguajes
│   └── manifest.json           manifiesto de segmentos
├── models/                     modelo GGUF y modelo Vosk
├── python/                     dependencias Python locales (Vosk)
└── indicator.lock              bloqueo de instancia única
```

- `JULIA_HOME` cambia la carpeta de datos.
- `JULIA_BACKEND` fuerza un binario de backend concreto.
- `JULIA_CPU_BACKEND`, `JULIA_CUDA_BACKEND`, `JULIA_VOSK_LIB` y `JULIA_VOSK_MODEL` permiten rutas alternativas.
- `JULIA_N_GPU_LAYERS` ajusta las capas solicitadas en GPU; si no se define se usa `999` en CUDA. En modo CPU se fuerza a `0`.
- `ATEN_THREADS` limita los hilos de inferencia.
- `ATEN_N_BATCH` puede reducir el lote de procesamiento del prompt: por ejemplo, `128` reduce algunos búferes de memoria. El valor efectivo se limita al contexto y a 2048.
- El modelo y la configuración se pueden editar en `config.json`; JULIA no borra datos al desinstalar.

TurboQuant no limita el contexto a 1024. Por defecto K y V son `f16`; para probarlo hay que ajustar `model.kv_type_k` y `model.kv_type_v`, por ejemplo `f16` y `turbo3`. En la Quadro K2200 de prueba, Gemma 3 respondió a un prompt de 1800 tokens con `model.n_ctx=8192`, V=`turbo3`, lote 128 y 10 capas GPU solicitadas. Solicitar 999 capas también funcionó en una prueba, pero en otra agotó la VRAM al variar el espacio libre. No se ha comprobado el contexto lleno ni todas las combinaciones de GPU y modelo. Cierra JULIA antes de editar su configuración y reiníciala después; por ejemplo: `ATEN_N_BATCH=128 JULIA_N_GPU_LAYERS=10 julia-voz` con GPU seleccionada.

---

## Estructura del repositorio

```text
julia/
├── README.md                     este documento
├── LICENSE                       Apache-2.0
├── .github/workflows/ci.yml      CI del repositorio: motor y pruebas JULIA
├── .github/workflows/verify.yml  Suite completa y SDD con --strict-sources
├── .github/workflows/package.yml Empaquetado .deb en tags v*
├── rust-toolchain.toml           Rust 1.100.0
├── Cargo.toml                    crate julia-backend
├── Cargo.lock
├── src/main.rs                   backend JSON (chat, code, title, plan, file, project, learn)
├── julia.py                      interfaz GTK, indicador, voz, conversaciones
├── system_tools.py               herramientas, validación, confirmaciones, sandbox
├── agent_loop.py                 planificador JSON y bucle de herramientas
├── conversation_store.py         almacenamiento atómico por conversación
├── voz.py                        enlace ctypes con Vosk
├── tests/                        pruebas unitarias e integración
├── scripts/ci/                   verificación y smoke del backend
├── compilar-portable.sh          backends CPU generic y AVX2
├── compilar-gpu.sh               backend CUDA
├── crear-deb.sh                  empaquetado .deb
├── preparar-voz.sh               descarga Vosk y el modelo español
├── descargar-modelo.sh           descarga el GGUF de Qwen
├── iniciar.sh                    arranque en desarrollo
├── instalar.sh                   lanzador de escritorio en desarrollo
├── bwrap.apparmor                perfil AppArmor para bubblewrap
├── recopilar-licencias.py        avisos de licencias del paquete
└── memvid-agent-core/
    ├── Cargo.toml                motor interno de JULIA (`memvid-agent-core`)
    ├── build.rs                  detección de llama.cpp, CUDA y libs precompiladas
    ├── src/                      motor, memoria, catálogo, extracción, API
    ├── tests/                    pruebas del núcleo
    └── llama-cpp-turboquant/     llama.cpp con TurboQuant
```

El motor interno vive en `memvid-agent-core/` y se compila dentro del backend de JULIA; no es una aplicación separada. El repositorio lo incluye para que GitHub Actions pueda compilar sin dependencias externas.

---

## Módulos y funciones

### `julia.py`

| Elemento | Función |
|---|---|
| `cuda_backend()` | Localiza el backend CUDA por variable de entorno o ruta instalada |
| `cpu_backend()` | Elige AVX2 o genérico según `/proc/cpuinfo` |
| `nvidia_info()` | Consulta nombre, VRAM, driver y compute capability con `nvidia-smi` |
| `read_backend_mode()` / `write_backend_mode()` | Leer y guardar `cpu`/`cuda` de forma atómica |
| `choose_backend()` | Resuelve el backend efectivo al arrancar |
| `theme_css()` / `is_dark_theme()` | Tema claro/oscuro según GNOME |
| `split_code()` | Separa prosa y bloques de código para renderizarlos |
| `navigate_history()` | Lógica de `↑`/`↓` conservando el borrador |
| `conversation_text()` | Genera el texto completo para copiar la conversación |
| `process_is_julia()` | Evita señalar un PID reutilizado por otro proceso |
| `map_url()` / `google_map_html()` | URLs y HTML del proveedor de mapas |
| `read_map_provider()` / `write_map_provider()` | Preferencia OpenStreetMap o Google Maps |
| `load_models_catalog()` / `current_model_id()` | Catálogo de modelos y modelo activo |
| `apply_model()` / `read_config()` / `write_config()` | Cambiar modelo y guardar `config.json` de forma atómica |
| `webkit_module()` | Carga perezosa de WebKit2GTK 4.1/4.0 |
| `indicator()` | Crea el AppIndicator de Ayatana |
| `class Julia` | Ventana, indicador, backend, conversaciones, voz, herramientas y agente |
| `Julia.start_backend()` | Lanza el backend y lee sus eventos JSON |
| `Julia.handle()` | Procesa `ready`, `status`, `download`, `answer`, `error`, `title`, `plan`, `done` |
| `Julia.submit_text()` | Enruta cada mensaje a herramienta, código, agente o chat |
| `Julia._request_*()` | Confirmaciones y ejecución de abrir, sandbox, pruebas y proyecto |
| `Julia.copy_conversation()` | Copia el historial completo al portapapeles |
| `Julia._save_script()` | Guarda un bloque de código en `~/Downloads` |
| `Julia._show_map()` / `_hide_map()` | Muestra o cierra el panel WebKit |
| `Julia.toggle_voice()` / `transcribe()` | Captura y transcripción local con Vosk |

### `system_tools.py`

| Elemento | Función |
|---|---|
| `ToolResult` | Resultado uniforme: nombre, título, texto y `ok` |
| `identify()` | Enrutado determinista tolerante a errores de escritura |
| `host_query()` / `host_tools()` | Varias consultas de host en un mensaje |
| `temperatures()` | Sensores térmicos y zonas |
| `memory()`, `disk()`, `cpu()`, `system()`, `network()`, `datetime_info()` | Lecturas del equipo |
| `project_file_request()` | Extrae una petición explícita de lectura |
| `open_request()` | Extrae una petición explícita de apertura |
| `map_request()` | Extrae un lugar de «enséñame/muéstrame/mapa/dónde/cómo llegar» |
| `read_project_file()`, `list_project()`, `glob_project()`, `grep_project()` | Lectura y búsqueda confinadas |
| `write_project_file()`, `edit_project_file()`, `delete_project_file()` | Escritura atómica y borrado |
| `open_project_path()` | Abre con `xdg-open` |
| `preview()` | Texto de confirmación con diff, ruta, URL o comando |
| `project_test_command()`, `run_project_tests()` | Detecta y ejecuta pruebas del proyecto |
| `run_command()` | Ejecuta un argv sin shell, con timeout y límites |
| `git_status`, `git_diff`, `git_log`, `git_branch` | Consultas Git de solo lectura |
| `git_request()` | Enruta «git status/diff/log/rama» sin pasar por el modelo |
| `git_add`, `git_commit`, `git_push`, `git_pull` | Acciones Git con confirmación |
| `save_script()`, `save_script_download()` | Guardar scripts en una ruta o en `~/Downloads` |
| `script_extension()`, `script_filename()` | Extensión y nombre sugeridos por lenguaje |
| `sandbox_request()`, `sandbox_supported()`, `sandbox_run()` | Sandbox bubblewrap |
| `_http_get()`, `fetch_url()`, `download_url()`, `search_web()` | Web con límites |
| `todo_read()`, `todo_write()` | Lista de tareas persistente |
| `tools_for()`, `execute()`, `run()` | Catálogo y despacho de herramientas |

### `agent_loop.py`

| Elemento | Función |
|---|---|
| `parse_action()` | Extrae y valida el JSON del modelo |
| `system_prompt()` | Prompt con herramientas y reglas |
| `user_prompt()` | Petición, contexto y resultados anteriores |
| `run()` | Bucle acotado planificar → validar → confirmar → ejecutar → responder |
| `MAX_STEPS` | Límite de 4 pasos |

### `conversation_store.py`

| Elemento | Función |
|---|---|
| `ConversationStore` | Carga, crea, selecciona y guarda conversaciones |
| `new()`, `select()`, `list()` | Gestión de conversaciones |
| `append()` | Añade un mensaje y guarda de forma atómica |
| `set_title()` | Limpia y guarda el título |
| `import_legacy()` | Migra historial antiguo sin duplicados |
| `_save()` | Temporal + `fsync` + `rename` + `fsync` del directorio |

### `voz.py`

| Elemento | Función |
|---|---|
| `Recognizer` | Carga `libvosk.so` y el modelo español |
| `accept()` | Transcribe un bloque de audio |
| `final()` | Obtiene el resultado final |
| `close()` | Libera modelo y recognizer |

### `src/main.rs`

Acciones del protocolo JSON por stdin/stdout:

| Acción | Función |
|---|---|
| `chat` | Conversación con historial y RAG |
| `code` | Prompt específico de programación |
| `title` | Título breve de conversación |
| `plan` | Planificador JSON para el agente |
| `file` | Ingesta e indexación de un archivo |
| `project` | Indexación de una carpeta |
| `learn` | Aprendizaje de documentación de un lenguaje |
| `quit` | Cierre ordenado |

Funciones principales:

- `languages(text, filename)` — detecta lenguajes en texto o extensión.
- `explicit_language(text)` — reconoce «aprende X» y variantes.
- `learn(...)` — descarga, indexa y confirma el aprendizaje.
- `project_files(root)` — recorre un proyecto con límites y exclusiones.
- `legacy_history(data_dir)` — recupera el historial antiguo de Memvid.
- `event(value)` / `usage(result)` — emite eventos JSON y métricas de tokens.

### `memvid-agent-core`

| Módulo | Función |
|---|---|
| `agent.rs` | Chat con historial, `record_exchange`, `complete_with_system` |
| `generation.rs` | Generación, RAG, tokens reales, tok/s y contexto |
| `languages_catalog.rs` | Catálogo de lenguajes y descarga de recursos |
| `extractor.rs` | Extracción PDF/EPUB tolerante a pánicos |
| `memvid/writer.rs` | Segmentos `.mv2` atómicos y manifiesto |
| `models.rs` | Descarga del GGUF con progreso y timeout |
| `api.rs` | API HTTP compatible con OpenAI |
| `session.rs`, `retrieval.rs` | Sesión y recuperación keyword |

---

## Seguridad y límites

- Las lecturas de bajo riesgo no piden confirmación; las acciones que modifican el sistema sí.
- Las rutas de proyecto se resuelven con `resolve(strict=True)` y se comprueban contra la raíz seleccionada.
- No se leen `.env`, claves privadas ni almacenes de certificados desde el chat.
- `shell.run` no usa `sh -c`; recibe un argv separado y bloquea metacaracteres de shell.
- Las descargas no se ejecutan y se guardan en `~/Downloads` con nombre saneado.
- El panel de mapas solo carga URLs construidas para OpenStreetMap o Google Maps; el lugar se codifica y no se acepta HTML del modelo.
- El sandbox no tiene red, oculta `$HOME`, usa sistema de solo lectura y aplica límites de recursos.
- Las conversaciones se guardan con permisos `0600` en un directorio `0700`.
- No se envían conversaciones ni audio a servicios externos; solo se descargan modelos y documentación.
- Las operaciones privilegiadas y la instalación de paquetes no forman parte del flujo actual.

---

## Compilación

Desde la raíz del repositorio:

```bash
# Backends CPU generic y AVX2
./compilar-portable.sh

# Backend CUDA (opcional, requiere nvcc y g++-12)
./compilar-gpu.sh

# Vosk y modelo de voz para desarrollo
./preparar-voz.sh

# Paquete .deb
./crear-deb.sh
```

Los backends se generan en `.build/` y el paquete en `dist/`.

Variables útiles:

| Variable | Efecto |
|---|---|
| `JULIA_BUILD_JOBS` | Paralelismo de CMake/Cargo (por defecto 4) |
| `JULIA_CUDA_ARCH` | Arquitectura CUDA (por defecto `50`) |
| `JULIA_CUDA_HOST_CXX` | Compilador host de CUDA (por defecto `/usr/bin/g++-12`) |
| `JULIA_BACKEND_GENERIC`, `JULIA_BACKEND_AVX2`, `JULIA_BACKEND_CUDA` | Rutas de backends precompilados |
| `JULIA_VOSK_LIB`, `JULIA_VOSK_MODEL` | Rutas de Vosk y su modelo |
| `JULIA_DEB_OUTPUT` | Carpeta de salida del `.deb` |
| `JULIA_HOME` | Carpeta de datos para `preparar-voz.sh` y `crear-deb.sh` |

Para arrancar en desarrollo sin empaquetar:

```bash
./iniciar.sh
```

Compila el backend debug si hace falta y ejecuta la interfaz con el backend local.

---

## Empaquetado `.deb`

`crear-deb.sh`:

1. Comprueba que existen los backends, `libvosk.so` y el modelo de voz.
2. Copia los backends, los módulos Python, Vosk y el modelo a `/usr/lib/julia` y `/usr/share/julia`.
3. Instala el lanzador `/usr/bin/julia-voz`, el `.desktop`, el perfil AppArmor y la documentación.
4. Calcula dependencias con `dpkg-shlibdeps`.
5. Genera el control, los `md5sums` y el `.deb`.
6. Comprueba que el paquete incluye el SDD, el plan de pruebas, el manifiesto,
   el informe de integración, `julia-benchmark`, `julia-smoke` y `julia.py`.
7. Escribe el SHA-256 junto al paquete.

El paquete es `julia-voz_<versión>_amd64.deb`. Las bibliotecas CUDA (`libcudart12`, `libcublas12`) son **Suggests**, no dependencias ni recommends: no se instalan automáticamente. Si JULIA detecta una GPU NVIDIA y faltan, ofrece instalarlas desde la app.

Verificación sin `sudo`:

```bash
python3 scripts/ci/check_deb_sdd.py
python3 scripts/ci/check_deb_sdd.py --installed
```

Comprueba el SHA-256, la extracción, los documentos/evidencias SDD, `julia.py` y el catálogo frente al árbol, y que los backends incluidos estén presentes y sean ELF. `verify.sh` lo ejecuta si defines `JULIA_DEB` o `JULIA_DEB_INSTALLED=1`.

---

## Integración continua

En este repositorio, [GitHub CI](.github/workflows/ci.yml) y
[Gitea CI](.gitea/workflows/ci.yml) compilan y prueban el motor. La tarea nativa
incluye ahora las pruebas Python de JULIA y las pruebas y formato de su backend
Rust, reutilizando las bibliotecas llama.cpp ya compiladas. Las dependencias GTK
se instalan para poder importar la interfaz; las pruebas de flujo usan mocks y
no equivalen a una sesión gráfica real.

Las pruebas con GGUF necesitan `JULIA_TEST_BACKEND` y `JULIA_TEST_MODEL` y no se
activan en esa tarea. El workflow de verificación (`verify.yml`) ejecuta
`scripts/ci/verify.sh`, que valida la integridad de las evidencias, la matriz de
modelos, la trazabilidad RF-01…RF-11 y los enlaces del SDD con
`check_sdd.py --strict-sources`. El workflow de empaquetado (`package.yml`)
compila los backends CPU generic y AVX2 y, por defecto, el backend CUDA
(`build_cuda`; en tags `v*` siempre), prepara Vosk, genera el `.deb`, lo
valida con `check_deb_sdd.py` y lo sube como artefacto; en GitHub también lo
adjunta a la release cuando se empuja un tag `v*`. La matriz real de 21 modelos,
CUDA y la instalación limpia del `.deb` siguen pendientes de automatización. El
paquete de escritorio se genera con `crear-deb.sh` tras compilar los backends. La
modificación de CI debe confirmarse con una ejecución remota.

---

## Pruebas

Desde la raíz del proyecto:

```bash
# Suite completa: backend, motor, Python, SDD y documentos
./scripts/ci/verify.sh

# Por separado
python3 -m unittest discover -s tests
cargo test --locked --manifest-path Cargo.toml

# Validador SDD
python3 scripts/ci/check_sdd.py
python3 scripts/ci/check_sdd.py --strict-sources
python3 scripts/ci/check_sdd.py --self-test
```

El manifiesto y los logs de `docs/evidencias/` se regeneran con
`python3 scripts/ci/record_julia_evidence.py`; `--strict-sources` falla si el
código cambió desde la última evidencia.

Desde `memvid-agent-core/`:

```bash
cargo test --locked -- --test-threads=1
```

Cobertura principal:

- Enrutado determinista, errores de escritura y consultas múltiples.
- Temperatura, memoria, disco, CPU, red, sistema y hora con `/proc` y `/sys` simulados.
- Herramientas de archivo, shell, web, tareas, proyecto y sandbox.
- Confirmaciones, cancelación, límites y rutas fuera del proyecto.
- Conversaciones, títulos, migración, `↑`/`↓` y copia completa.
- Detección de lenguajes, aprendizaje y exclusión de archivos.
- Tema claro/oscuro, flujo de chat, descarga/cancelación y reinicio del motor.
- Backend Rust: detección de lenguajes, exclusión de proyectos y acciones del protocolo.
- Integración con servidor local para descarga, indexación y persistencia `.mv2`.

Las pruebas que requieren GNOME, micrófono o modelo real se omiten automáticamente cuando no están disponibles.

### Benchmark reproducible

Tras compilar el backend, desde la raíz del proyecto:

```bash
python3 benchmark_models.py --backend target/debug/julia-backend \
  --model "$HOME/.local/share/julia/models/gemma3-4b.gguf" \
  --model "$HOME/.local/share/julia/models/llama-3.2-3b.gguf" \
  --context 1024 --max-tokens 64 --threads 4 --gpu-layers 0 \
  --warmup 1 --runs 3 --output benchmark-cpu.json
```

El `.deb` reconstruido instala el mismo programa como `julia-benchmark`; usa como `--backend` la ruta completa de `/usr/lib/julia/julia-backend-avx2` o del backend CUDA. Para CUDA, selecciona su binario e indica `--gpu-layers 10` o las capas que quepan. Para probar TurboQuant, añade por ejemplo `--kv-k f16 --kv-v turbo3 --batch 128`. La prueba usa un directorio temporal, no descarga modelos y mide la ruta de completado sin RAG ni herramientas. El JSON conserva hashes, configuración, hardware, respuestas y fallos; el archivo de salida no se sobrescribe. La tasa divide los tokens generados por el tiempo de procesar el prompt y generar la respuesta, no mide solo la decodificación. La capacidad CUDA y las capas solicitadas no demuestran por sí solas cuántas capas se colocaron realmente en la GPU. Las comparaciones y el estado de cada modelo están en el [SDD y plan de pruebas](docs/SDD-COMPATIBILIDAD-Y-BENCHMARK.md).

Para un smoke T3 real (dos turnos, UTF-8, proyecto/RAG, `code`, `title` y `plan`):

```bash
python3 scripts/ci/run_model_smoke.py \\
  --backend /usr/lib/julia/julia-backend-avx2 \\
  --model "$HOME/.local/share/julia/models/gemma3-4b.gguf" \\
  --output /tmp/t3-gemma.json
```

No evalúa calidad ni EOG; falla si un evento falta, está vacío, contiene U+FFFD
o muestra marcadores de formato como `<think>`. El paquete instala el mismo
programa como `julia-smoke`; usa como `--backend` el binario instalado.

---

## Solución de problemas

### El modelo no termina de cargar

- Comprueba la conexión y el espacio libre.
- La barra muestra el progreso; usa **Cancelar tarea** o **Reintentar motor**.
- Si el modelo está corrupto, borra el `.part` y vuelve a intentarlo.
- Revisa `~/.local/share/julia/config.json` y la ruta del modelo.
- Si cambiaste de modelo en Configuración, el motor se reinicia y descarga el nuevo GGUF; el estado aparece en la barra.

### El modelo elegido no cabe

- Los modelos de 7B, 9B y 14B necesitan más RAM/VRAM que los pequeños.
- En GPU, revisa la VRAM libre con `nvidia-smi`; si no cabe, cambia a CPU o elige un modelo menor.
- El tamaño aproximado se muestra en el selector, pero la caché de contexto necesita memoria adicional. Para reducirla, cierra JULIA y ajusta `model.n_ctx` en `~/.local/share/julia/config.json` (por ejemplo, `1024`, siempre mayor que `generation.max_tokens`). Para probar diez capas CUDA, arranca `JULIA_N_GPU_LAYERS=10 julia-voz` desde una terminal y selecciona GPU. Reinicia el motor después de cambiar la configuración.

### No aparece el icono

- Activa la extensión **Ubuntu AppIndicators** en GNOME.
- Comprueba que `libayatana-appindicator3-1` está instalado.
- Ejecuta `julia-voz` desde una terminal para ver errores.

### No hay voz

- Comprueba el micrófono con `pactl list short sources`.
- Verifica que existen `libvosk.so` y el modelo Vosk.
- Instala `speech-dispatcher` y `speech-dispatcher-espeak-ng` para la salida hablada.

### El sandbox no funciona

- Instala `bubblewrap` y `apparmor`.
- Comprueba que `/etc/apparmor.d/bwrap` existe y está cargado.
- En Ubuntu 24.04, el perfil es necesario para permitir namespaces de usuario.

### El backend CUDA falla

- Comprueba `nvidia-smi` y el driver.
- Verifica que `/usr/lib/julia/julia-backend-cuda` existe.
- Abre **⚙ Configuración → Instalar CUDA** para instalar `libcudart12` y `libcublas12`, o ejecuta `sudo apt install libcudart12 libcublas12`.
- Cambia a CPU en **⚙ Configuración**.
- Recompila con la arquitectura correcta: `JULIA_CUDA_ARCH=75 ./compilar-gpu.sh`.

### El mapa no aparece

- Comprueba que `gir1.2-webkit2-4.1` está instalado.
- El panel muestra un aviso si WebKit no se puede cargar.
- Google Maps necesita salida a Internet; OpenStreetMap también.
- Si un proveedor falla, cambia al otro en **⚙ Configuración → Mapas**.

### El paquete no instala en un equipo sin NVIDIA

- CUDA es `Suggests` y el backend CUDA es opcional; el paquete instala y funciona en CPU.
- Si una versión antigua exigía `libcuda1`, instala la nueva o usa `apt install --no-install-recommends`.

### El historial no aparece

- Comprueba `~/.local/share/julia/conversations/`.
- Si un archivo está corrupto, JULIA lo omite; conserva una copia antes de editar.
- La migración antigua se ejecuta una sola vez y no borra datos.

---

## Limitaciones y siguientes pasos

- La búsqueda es keyword, no semántica; puede no recuperar todos los fragmentos relevantes.
- El modelo de 1,5B puede equivocarse al elegir herramientas; las rutas deterministas son preferibles para consultas claras.
- La integración del indicador depende de AppIndicator y de la extensión de GNOME; Wayland/GNOME 50 requiere validación específica.
- El sandbox actual ejecuta Python; otros lenguajes quedan pendientes.
- La instalación de paquetes y las operaciones privilegiadas no están implementadas.
- La búsqueda web depende de DuckDuckGo y puede ser bloqueada.
- La calidad de la voz depende del micrófono y del modelo Vosk; no se envía audio a la nube.
- Los mapas se cargan desde OpenStreetMap o Google Maps; ambos requieren Internet y pueden mostrar avisos de cookies o de uso.
- `git.push` y `git.pull` dependen del remoto y de las credenciales configuradas; JULIA no las solicita ni las guarda.
- Guardar un script no lo ejecuta; para probarlo hay que usar el sandbox o el proyecto.
- El paquete está probado en Ubuntu 24.04 amd64; falta una prueba limpia en Ubuntu 26.04.

Siguientes pasos previstos:

1. Exportar/importar conversaciones y borrar/renombrar desde la interfaz.
2. Herramientas `url.open`, `app.open`, portapapeles y notificaciones.
3. Sandbox para Node/Bash y transferencia explícita de archivos.
4. Instalación de paquetes con confirmación reforzada.
5. Tool calling nativo con gramática JSON y modelos mayores.
6. Pruebas en Ubuntu 26.04 y GNOME 50/Wayland.

---

## Licencia

JULIA se distribuye bajo **Apache-2.0**. Consulta `LICENSE` y los avisos de terceros incluidos en el paquete (`/usr/share/doc/julia-voz/`).

- El motor interno (`memvid-agent-core`, derivado de aten-ia) conserva su licencia Apache-2.0; llama.cpp TurboQuant y memvid-core mantienen sus licencias.
- Vosk y el modelo `vosk-model-small-es-0.42` son Apache-2.0.
- El inventario de licencias de los modelos y sus model cards está en [docs/LICENCIAS-MODELOS.md](docs/LICENCIAS-MODELOS.md); no es asesoría legal.
- El modelo de lenguaje se descarga por separado y conserva su propia licencia.

### Ajustes de inferencia desde Configuración

Abre **Inferencia: contexto, lote y capas GPU** para guardar el contexto en tokens,
el lote de entrada y las capas solicitadas. Guardar cambios reinicia el motor.
Un lote menor puede reducir memoria de cálculo sin reducir el contexto. En CPU
se usan cero capas GPU; en CUDA se respeta el valor guardado. Las variables
`MODEL_CTX`, `ATEN_N_BATCH` y `JULIA_N_GPU_LAYERS` del entorno tienen prioridad.
Estos ajustes no garantizan que el modelo quepa en RAM/VRAM. TurboQuant se sigue
configurando mediante `model.kv_type_k` y `model.kv_type_v` en `config.json`.
