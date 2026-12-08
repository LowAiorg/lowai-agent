# JULIA

JULIA es un asistente local para Ubuntu/GNOME: chat, voz, memoria persistente y
herramientas reales del sistema, con un modelo GGUF que se ejecuta en tu equipo.
No envía conversaciones ni audio a servicios externos.

- **Versión:** 0.1.4
- **Repositorio:** <https://github.com/lordpietre/julia>
- **Licencia:** Apache-2.0
- **Plataforma:** Ubuntu 24.04 amd64 o posterior, GNOME
- **Paquete:** `julia-voz` (para no colisionar con el lenguaje Julia)

El motor `memvid-agent-core` (llama.cpp + Memvid) va integrado en el backend de
JULIA: no se instala como programa aparte ni hay un segundo servicio.

---

## Índice

1. [Qué hace](#qué-hace)
2. [Instalación rápida](#instalación-rápida)
3. [Primer arranque](#primer-arranque)
4. [Uso](#uso)
5. [Comandos](#comandos)
6. [CPU y GPU](#cpu-y-gpu)
7. [Datos y configuración](#datos-y-configuración)
8. [Arquitectura](#arquitectura)
9. [Desarrollo](#desarrollo)
10. [Seguridad](#seguridad)
11. [Problemas frecuentes](#problemas-frecuentes)
12. [Documentación](#documentación)
13. [Licencia](#licencia)

---

## Qué hace

JULIA combina dos rutas:

- **Determinista:** consultas claras del equipo y operaciones de una sola acción
  se ejecutan directamente, sin esperar al modelo. Funciona incluso mientras el
  GGUF se descarga o carga.
- **Modelo:** chat general, código, títulos y tareas de varios pasos. En modo
  agente el modelo propone una herramienta en JSON; Python valida, pide
  confirmación si hace falta y ejecuta.

Capacidades principales:

- Chat GTK en español, tema claro/oscuro y bloques de código.
- Selector entre 22 modelos GGUF Q4_K_M, con descarga y verificación SHA-256.
- Indicador en la barra superior, conversaciones independientes y copia completa.
- Voz local con Vosk y respuesta hablada con Speech Dispatcher.
- Memoria Memvid: conversaciones, proyectos y documentación aprendida.
- Proyectos y archivos: leer, crear, editar, borrar, abrir, listar, buscar y
  analizar carpetas.
- Herramientas de host, Git, web, tareas, shell acotado y sandbox bubblewrap.
- Mapas incrustados con OpenStreetMap o Google Maps.
- Backends CPU genérico, CPU AVX2 y GPU NVIDIA CUDA.
- Paquete `.deb` con el programa, los backends, Vosk y el modelo de voz.

---

## Instalación rápida

### Paquete `.deb`

```bash
sudo apt install ./julia-voz_0.1.4_amd64.deb
```

`apt` instala las dependencias. Después abre **JULIA** en el menú de
aplicaciones o pulsa su icono en la barra superior.

El paquete incluye:

- `/usr/bin/julia-voz` y `/usr/lib/julia/` (interfaz, módulos y backends).
- `/usr/share/julia/vosk-model-small-es-0.42` y `libvosk.so`.
- `/usr/share/applications/julia-voz.desktop`.
- `/etc/apparmor.d/bwrap` para el sandbox.
- Documentación y evidencias en `/usr/share/doc/julia-voz/`.

Desinstalar **no** borra `~/.local/share/julia`: conserva conversaciones,
configuración, modelos y conocimiento.

Las bibliotecas CUDA (`libcudart12`, `libcublas12`) son **Suggests**: no se
instalan automáticamente. Si JULIA detecta una GPU NVIDIA y faltan, ofrece
instalarlas desde la interfaz.

### Docker

```bash
docker run --rm -it \
  -v "$PWD/julia-voz_0.1.4_amd64.deb:/tmp/julia.deb:ro" \
  -v julia-data:/root/.local/share/julia \
  ubuntu:24.04
```

Dentro del contenedor:

```bash
apt-get update
apt-get install -y /tmp/julia.deb
```

Para una imagen mínima sin GNOME usa `--no-install-recommends`. La ventana
necesita servidor X11/Wayland y DBus; la voz necesita PulseAudio y `/dev/snd`.
El modelo no va en el `.deb`: se descarga en el primer arranque.

Para compilar y empaquetar, consulta [docs/DESARROLLO.md](docs/DESARROLLO.md).

---

## Primer arranque

1. JULIA crea `~/.local/share/julia/` y arranca el backend.
2. Si falta el modelo, descarga `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` (~469 MB)
   desde Hugging Face y verifica su SHA-256.
3. Mientras descarga o carga puedes escribir o hablar: el mensaje queda en cola.
4. La barra de estado muestra descarga, carga, errores y botones de cancelar o
   reintentar.
5. Las consultas deterministas del equipo funcionan durante la carga.

El modelo se puede cambiar en **⚙ Configuración → Modelo de lenguaje**.

---

## Uso

### Ventana e indicador

| Control | Acción |
|---|---|
| Icono JULIA | Abrir u ocultar el chat |
| **☰** | Conversaciones; crear una nueva |
| **⧉** | Copiar toda la conversación |
| **⚙** | Configuración: modelo, CPU/GPU, mapas e inferencia |
| **?** | Catálogo de herramientas |
| **🛠** | Modo agente para tareas de varios pasos |
| **🔊 Voz** | Activar o desactivar la respuesta hablada |
| **Proyecto** | Seleccionar e indexar una carpeta |
| **Reintentar motor** | Reiniciar el backend sin borrar el historial |
| **Cancelar tarea** | Interrumpir descarga, herramienta o agente |

### Teclado

| Atajo | Acción |
|---|---|
| `Intro` | Enviar |
| `Mayús+Intro` | Nueva línea |
| `↑` | Recuperar el último mensaje; otra vez, el anterior |
| `↓` | Avanzar y recuperar el borrador |

### Voz

Pulsa **🎙 Hablar**, habla y pulsa **■ Terminar de hablar**. Vosk transcribe en
local; la respuesta se reproduce con `spd-say` si **🔊 Voz** está activo. El
micrófono solo se abre al pulsar Hablar.

### Consultas rápidas

Escribe o pulsa los botones de temperatura, memoria, disco, CPU, red u hora.
También puedes preguntar «¿qué herramientas tienes?» o «ayuda».

### Modelos

El catálogo incluye 22 modelos Q4_K_M, desde SmolLM2 360M hasta Phi-4 14B. La
tabla completa está en [docs/GUIA-USUARIO.md#modelos](docs/GUIA-USUARIO.md#modelos).

- Si el modelo ya está descargado, el motor se reinicia con él.
- Si no, el backend lo descarga al arrancar y muestra el progreso.
- Los modelos grandes pueden no caber en RAM o VRAM.
- Los modelos personalizados fuera del catálogo aparecen como «Actual».

Las 22 referencias fijan revisión y SHA-256. Las descargas comprueban la firma
GGUF y el hash antes de publicar el archivo definitivo; un hash incorrecto
conserva el archivo para revisión. La publicación usa un temporal propio y
requiere enlaces duros en el sistema de archivos.

### Mapas

Pide «enséñame Madrid», «muéstrame el mapa de París», «¿dónde está Roma?» o
«cómo llegar a Barcelona». El panel WebKit se abre sin necesidad de modelo.

- Proveedor en **⚙ Configuración → Mapas**: OpenStreetMap o Google Maps.
- La consulta se codifica en la URL; solo se permiten los dominios de ambos
  proveedores.
- **✕** cierra el mapa.

### Conversaciones y memoria

Cada conversación es un JSON atómico en
`~/.local/share/julia/conversations/<id>.json`, con permisos `0600` en un
directorio `0700`. El modelo genera un título breve tras el primer intercambio.
El historial antiguo de `chat/history.json` se migra una sola vez. Los lotes de
inferencia se guardan también en Memvid `.mv2`.

---

## Comandos

### Equipo

Se ejecutan sin modelo:

| Ejemplo | Herramienta |
|---|---|
| «¿Qué temperatura tiene mi ordenador?» | `host.temperature` |
| «¿Cuánta memoria RAM tengo?» | `host.memory` |
| «¿Cuánto espacio libre hay?» | `host.disk` |
| «¿Qué procesador tengo?» | `host.cpu` |
| «¿Cuál es mi IP local?» | `host.network` |
| «¿Qué versión de Ubuntu tengo?» | `host.system` |
| «¿Qué hora es?» | `host.datetime` |

### Archivos y proyectos

Selecciona **Proyecto** o escribe «mira este proyecto». JULIA indexa hasta 200
archivos de código y texto (512 KiB por archivo, 8 MiB en total) y omite
ocultos, `target`, `node_modules`, `vendor`, `dist`, `build`, `venv`,
`__pycache__`, `.git` y enlaces que salgan del proyecto.

| Ejemplo | Acción |
|---|---|
| «lee el archivo src/app.py» | `fs.read`; hasta 256 KiB / 400 líneas |
| «abre el archivo README.md con el editor» | `fs.open` con `xdg-open`, tras confirmación |
| «crea el archivo notas.txt con el texto hola» | `fs.write`, tras confirmación |
| «edita el archivo notas.txt: hola → adiós» | `fs.edit`, tras confirmación |
| «borra el archivo notas.txt» | `fs.delete`, tras confirmación |
| «lista la carpeta src» / «qué hay en src» | `fs.list` |
| «busca def saludo en el proyecto» | `fs.grep` |
| «analiza la carpeta /home/x/Documentos» | `fs.analyze` |
| «cuántos archivos hay en /home/x/Documentos» | `fs.count` |
| «ejecuta las pruebas del proyecto» | `project.tests`, tras confirmación |

Las órdenes de una sola acción se resuelven sin modelo. El análisis de carpetas
acepta rutas absolutas dentro de `$HOME` o relativas al proyecto, ignora las
mismas carpetas que el índice y se detiene a 20 000 archivos o 10 s. El resto de
peticiones de varios pasos usa el agente.

Las rutas quedan confinadas al proyecto: se rechazan `..`, rutas absolutas
externas, symlinks que salen de la carpeta, binarios y nombres habituales de
credenciales (`.env`, claves, almacenes de certificados).

### Agente

Actívalo con **🛠** o pide una tarea de varios pasos. El modelo responde JSON:

```json
{"tool":"fs.list","args":{"path":"."}}
```

o

```json
{"final":"respuesta"}
```

`agent_loop.py` valida la acción, pide confirmación si es sensible, ejecuta y
devuelve el resultado. Límite: 4 pasos; `task` delega una subtarea de 2 pasos.

| Grupo | Herramientas |
|---|---|
| Host | `host.*` |
| Archivos | `fs.read`, `fs.list`, `fs.glob`, `fs.grep`, `fs.analyze`, `fs.count`, `fs.write`, `fs.edit`, `fs.delete`, `fs.open` |
| Proyecto | `project.select`, `project.tests` |
| Git | `git.status`, `git.diff`, `git.log`, `git.branch`, `git.add`, `git.commit`, `git.push`, `git.pull` |
| Scripts | `script.save` |
| Ejecución | `shell.run`, `sandbox.run` |
| Web | `web.fetch`, `web.search`, `web.download` |
| Tareas | `todo.read`, `todo.write`, `task` |

Límites: `shell.run` no usa shell libre y bloquea `|`, `&&`, `||`, `;`, `>`,
`<`, backticks y `$(`; `web.fetch` 5 MiB/20 s; `web.download` 64 MiB a
`~/Downloads`; `fs.write`/`fs.edit` 256 KiB; `fs.grep` 200 archivos/8 MiB.

Git: `status`, `diff`, `log` y `branch` son lecturas; `add`, `commit`, `push` y
`pull` piden confirmación. JULIA no pide ni guarda credenciales.

### Código y sandbox

Las peticiones de programación usan un prompt específico. Cada bloque de código
tiene **⤓ Descargar script** (guarda en `~/Downloads`, no ejecuta). Para probar:

```text
ejecuta en el sandbox este código:
print(6 * 7)
```

`sandbox.run` usa bubblewrap sin red, con `$HOME` oculto, sistema de solo
lectura, límites de recursos y 10 s (máximo 15 s). En Ubuntu 24.04 el paquete
instala el perfil AppArmor necesario.

### Aprendizaje de lenguajes

`aprende python`, `aprende lisp`, `aprende de c++`, `/learn rust`. JULIA descarga
hasta tres recursos del catálogo, los fragmenta y los guarda en Memvid. No
modifica los pesos del modelo. Cada recurso: 5 MiB/20 s.

---

## CPU y GPU

- **CPU AVX2:** requiere `sse4_2`, `avx`, `avx2`, `fma`, `f16c`, `bmi2`.
- **CPU genérico:** funciona sin AVX2; más lento.
- **GPU NVIDIA CUDA:** usa `julia-backend-cuda`; `JULIA_N_GPU_LAYERS` limita las
  capas.

En **⚙ Configuración** se detecta NVIDIA con `nvidia-smi` y se elige CPU o GPU.
El modo se guarda en `~/.local/share/julia/backend` y el motor se reinicia.

Si hay GPU y backend CUDA pero faltan `libcudart12` o `libcublas12`, JULIA
pregunta al abrir el chat y muestra **Instalar CUDA** en Configuración. La
instalación usa `pkexec apt-get install` (pide contraseña); si se cancela, no
insiste. JULIA no instala ni actualiza el driver NVIDIA.

El backend se compila para `sm_50` por defecto. Para otra GPU:

```bash
JULIA_CUDA_ARCH=75 ./compilar-gpu.sh
```

La GPU necesita VRAM para modelo, caché y contexto. Si CUDA falla, JULIA
muestra el error y no cambia silenciosamente a CPU.

---

## Datos y configuración

```text
~/.local/share/julia/
├── config.json                 configuración del motor
├── backend                     cpu o cuda
├── map_provider                osm o google
├── conversations/              un JSON por conversación (0700/0600)
├── chat/                       tareas y datos auxiliares
├── memory/                     memoria Memvid (.mv2, índice y manifiesto)
├── models/                     GGUF y modelo Vosk
├── python/                     dependencias locales (Vosk)
└── indicator.lock              instancia única
```

Variables:

| Variable | Efecto |
|---|---|
| `JULIA_HOME` | Carpeta de datos |
| `JULIA_BACKEND` | Binario de backend concreto |
| `JULIA_CPU_BACKEND`, `JULIA_CUDA_BACKEND`, `JULIA_VOSK_LIB`, `JULIA_VOSK_MODEL` | Rutas alternativas |
| `JULIA_N_GPU_LAYERS` | Capas GPU (999 por defecto en CUDA; 0 en CPU) |
| `JULIA_CUDA_PROMPT=0` | Desactiva el aviso de instalación de CUDA |
| `ATEN_THREADS` | Hilos de inferencia |
| `ATEN_N_BATCH` | Lote del prompt (se limita al contexto y a 2048) |
| `MODEL_CTX`, `MODEL_PATH`, `MODEL_NAME`, `MODEL_URL` | Sobrescriben el modelo |

TurboQuant se configura en `config.json` con `model.kv_type_k` y
`model.kv_type_v` (por defecto `f16`; `turbo2/3/4` activan flash-attn). No
limita el contexto a 1024, pero cada combinación consume memoria distinta.

---

## Arquitectura

```text
JULIA (Python + GTK3)
  julia.py              interfaz, indicador, conversaciones, voz, rutas
  system_tools.py       herramientas, validación, confirmaciones, sandbox
  agent_loop.py         planificador JSON y bucle de herramientas
  conversation_store.py un JSON atómico por conversación
  voz.py                enlace ctypes con Vosk
        │ JSON por stdin/stdout
        ▼
julia-backend (Rust, src/main.rs)
  chat, code, title, plan, file, project, learn
        │
        ▼
memvid-agent-core: llama.cpp TurboQuant, Memvid, catálogo, RAG, API
        │
        ▼
Modelo GGUF + memoria .mv2 + documentos indexados
```

La interfaz nunca ejecuta texto generado por el modelo. El agente propone una
herramienta; `system_tools.py` valida ruta, esquema y límites, pide confirmación
y devuelve un resultado estructurado.

Detalle completo en [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md).

---

## Desarrollo

Requisitos: Rust 1.100.0, `build-essential`, `cmake`, `libssl-dev`, `clang`,
`libclang-dev`, `pkg-config`, `dpkg-dev`, `binutils`; para CUDA
`nvidia-cuda-toolkit` y `g++-12`.

```bash
./compilar-portable.sh   # backends CPU generic + AVX2
./compilar-gpu.sh        # backend CUDA (opcional)
./preparar-voz.sh        # Vosk + modelo español
./crear-deb.sh           # paquete .deb
./iniciar.sh             # ejecutar en desarrollo
```

Pruebas y SDD:

```bash
./scripts/ci/verify.sh
python3 -m unittest discover -s tests
cargo test --locked
python3 scripts/ci/check_sdd.py --strict-sources
python3 scripts/ci/record_julia_evidence.py
```

CI: `.github/workflows/ci.yml` (motor y pruebas), `verify.yml` (suite completa),
`package.yml` (`.deb` en tags `v*`, con CUDA por defecto). También hay espejo en
`.gitea/workflows/`.

Guía completa en [docs/DESARROLLO.md](docs/DESARROLLO.md).

---

## Seguridad

- Las lecturas de bajo riesgo no piden confirmación; escrituras, borrados,
  comandos, descargas, apertura de archivos, web y sandbox sí.
- Las rutas se resuelven con `resolve(strict=True)` y se comprueban contra el
  proyecto. No se leen `.env`, claves ni almacenes de certificados.
- `shell.run` recibe un argv separado y bloquea metacaracteres.
- Las descargas no se ejecutan y se guardan en `~/Downloads`.
- El sandbox no tiene red, oculta `$HOME` y usa sistema de solo lectura.
- Conversaciones `0600` en directorio `0700`.
- Solo se descargan modelos y documentación; no se envían conversaciones ni
  audio.
- La instalación de CUDA es una acción explícita del usuario mediante `pkexec`.

---

## Problemas frecuentes

| Síntoma | Comprobación |
|---|---|
| El modelo no carga | Conexión, espacio, barra de progreso, `.part` y ruta en `config.json` |
| El modelo no cabe | Usa un modelo menor, cambia a CPU o reduce `n_ctx`/lote/capas |
| No aparece el icono | Activa Ubuntu AppIndicators y `libayatana-appindicator3-1` |
| No hay voz | Micrófono con `pactl`, `libvosk.so`, modelo Vosk y Speech Dispatcher |
| El sandbox falla | `bubblewrap`, `apparmor` y `/etc/apparmor.d/bwrap` |
| CUDA falla | `nvidia-smi`, `/usr/lib/julia/julia-backend-cuda` y **Instalar CUDA** |
| El mapa no aparece | `gir1.2-webkit2-4.1`, Internet y proveedor alternativo |
| El paquete no instala sin NVIDIA | CUDA es opcional; el paquete funciona en CPU |
| El historial no aparece | `conversations/`; un JSON corrupto se omite |

Detalle en [docs/GUIA-USUARIO.md#solución-de-problemas](docs/GUIA-USUARIO.md#solución-de-problemas).

---

## Documentación

- [Guía de usuario](docs/GUIA-USUARIO.md): instalación, interfaz, comandos,
  modelos, CUDA y resolución de problemas.
- [Arquitectura](docs/ARQUITECTURA.md): componentes, protocolo JSON, módulos,
  datos y seguridad.
- [Desarrollo](docs/DESARROLLO.md): compilación, pruebas, SDD, empaquetado y CI.
- [Contexto para modelos](docs/CONTEXTO-MODELO.md): qué archivos pasar a un LLM,
  tamaños y exclusiones.
- [SDD de compatibilidad y benchmark](docs/SDD-COMPATIBILIDAD-Y-BENCHMARK.md).
- [Plan de pruebas y trazabilidad](docs/PLAN-PRUEBAS-Y-TRAZABILIDAD.md).
- [Licencias de modelos](docs/LICENCIAS-MODELOS.md).

---

## Licencia

JULIA se distribuye bajo **Apache-2.0**. Consulta `LICENSE` y los avisos de
terceros del paquete (`/usr/share/doc/julia-voz/`).

- `memvid-agent-core` conserva Apache-2.0; llama.cpp TurboQuant y memvid-core
  mantienen sus licencias.
- Vosk y `vosk-model-small-es-0.42` son Apache-2.0.
- El inventario de modelos y model cards está en
  [docs/LICENCIAS-MODELOS.md](docs/LICENCIAS-MODELOS.md); no es asesoría legal.
- El modelo de lenguaje se descarga aparte y conserva su licencia.
