# Guía de usuario de JULIA

JULIA es un asistente local para Ubuntu/GNOME. Esta guía cubre instalación,
primer arranque, interfaz, comandos, modelos, voz, CUDA y resolución de
problemas. Para el diseño interno, consulta
[ARQUITECTURA.md](ARQUITECTURA.md); para compilar y empaquetar,
[DESARROLLO.md](DESARROLLO.md).

---

## 1. Instalación

### Paquete `.deb`

```bash
sudo apt install ./julia-voz_0.1.4_amd64.deb
```

El paquete se llama `julia-voz` para no colisionar con el lenguaje Julia. La
aplicación y el lanzador visible se llaman **JULIA**.

`apt` instala las dependencias declaradas. Después abre JULIA desde el menú de
aplicaciones o pulsa su icono en la barra superior.

### Dependencias

Obligatorias (las instala `apt`): `python3`, `python3-gi`, `gir1.2-gtk-3.0`,
`gir1.2-webkit2-4.1`, `libayatana-appindicator3-1`, `xdg-utils`, `git`,
`bubblewrap`, `apparmor`, `pulseaudio-utils`, `speech-dispatcher`,
`speech-dispatcher-espeak-ng`, `libnotify-bin` y bibliotecas base de C/C++.

Recomendado: `gnome-shell-extension-appindicator` para el indicador.

Sugerido: `libcudart12` y `libcublas12` para CUDA. **No se instalan
automáticamente**; JULIA los ofrece si detecta una GPU NVIDIA.

### Docker

```bash
docker run --rm -it \
  -v "$PWD/julia-voz_0.1.4_amd64.deb:/tmp/julia.deb:ro" \
  -v julia-data:/root/.local/share/julia \
  ubuntu:24.04
```

Dentro:

```bash
apt-get update
apt-get install -y /tmp/julia.deb
```

La ventana necesita X11/Wayland y DBus; la voz necesita PulseAudio y `/dev/snd`.
El modelo se descarga en el primer arranque, así que el contenedor necesita
Internet y un volumen para `~/.local/share/julia`. Para una imagen mínima usa
`--no-install-recommends` (se omite el indicador de GNOME).

### Dónde se instala

- `/usr/bin/julia-voz`: lanzador que elige AVX2 o genérico según la CPU.
- `/usr/lib/julia/`: interfaz, módulos Python, catálogo y backends.
- `/usr/share/julia/vosk-model-small-es-0.42`: modelo de voz.
- `/usr/share/applications/julia-voz.desktop`.
- `/etc/apparmor.d/bwrap`.
- `/usr/share/doc/julia-voz/`: README, SDD, plan, evidencias y licencias.

Desinstalar no borra `~/.local/share/julia`.

---

## 2. Primer arranque

1. JULIA crea `~/.local/share/julia/` y arranca el backend.
2. Si falta el modelo, descarga `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` (~469 MB)
   desde Hugging Face y comprueba su SHA-256.
3. Mientras descarga o carga, el mensaje queda en cola. Las consultas del equipo
   funcionan sin esperar.
4. La barra de estado muestra descarga, carga y errores; permite cancelar o
   reintentar.
5. Cambia de modelo en **⚙ Configuración → Modelo de lenguaje**.

---

## 3. Interfaz

### Barra superior

| Control | Acción |
|---|---|
| Icono JULIA | Abrir u ocultar el chat |
| **☰** | Conversaciones; crear una nueva |
| **⧉** | Copiar título, roles, fechas y mensajes |
| **⚙** | Configuración |
| **?** | Catálogo de herramientas |
| **🛠** | Modo agente |
| **🔊 Voz** | Respuesta hablada |
| **Proyecto** | Seleccionar e indexar una carpeta |
| **Reintentar motor** | Reiniciar el backend |
| **Cancelar tarea** | Interrumpir descarga, herramienta o agente |

### Atajos

| Atajo | Acción |
|---|---|
| `Intro` | Enviar |
| `Mayús+Intro` | Nueva línea |
| `↑` | Mensaje anterior |
| `↓` | Siguiente / recuperar borrador |

### Voz

Pulsa **🎙 Hablar**, habla y pulsa **■ Terminar de hablar**. Vosk transcribe en
local y `spd-say` reproduce la respuesta si **🔊 Voz** está activo. El micrófono
solo se abre al pulsar Hablar.

---

## 4. Modelos

El catálogo contiene 22 GGUF Q4_K_M. El selector muestra tamaño y si el modelo
está descargado. Una entrada en el catálogo no implica que la inferencia se haya
validado en tu hardware.

| Modelo | ID | Tamaño | Contexto | Plantilla |
|---|---|---:|---:|---|
| SmolLM2-360M-Instruct | `smollm2-360m` | ~258 MB | 4096 | `auto` |
| Qwen2.5-Coder-0.5B-Instruct | `qwen2.5-coder-0.5b` | ~379 MB | 8192 | `auto` |
| Qwen2.5-0.5B-Instruct | `qwen2.5-0.5b` | ~469 MB | 8192 | `auto` |
| Llama-3.2-1B-Instruct | `llama-3.2-1b` | ~770 MB | 8192 | `auto` |
| Qwen2.5-Coder-1.5B-Instruct | `qwen2.5-coder-1.5b` | ~940 MB | 8192 | `auto` |
| Qwen2.5-1.5B-Instruct | `qwen2.5-1.5b` | ~940 MB | 8192 | `auto` |
| SmolLM3-3B-Instruct | `smollm3-3b` | ~1827 MB | 8192 | `auto` |
| Qwen2.5-3B-Instruct | `qwen2.5-3b` | ~1840 MB | 8192 | `auto` |
| Llama-3.2-3B-Instruct | `llama-3.2-3b` | ~1926 MB | 8192 | `auto` |
| MiniCPM3-4B | `minicpm3-4b` | ~2355 MB | 8192 | `auto` |
| Gemma-3-4B-Instruct | `gemma3-4b` | ~2374 MB | 8192 | `auto` |
| Phi-4-mini-Instruct | `phi4-mini` | ~2376 MB | 8192 | `auto` |
| Qwen3-4B-Instruct | `qwen3-4b` | ~2382 MB | 8192 | `auto` |
| Qwen3.5-4B-Instruct | `qwen3.5-4b` | ~2614 MB | 8192 | `auto` |
| CodeLlama-7B-Instruct | `codellama-7b` | ~3892 MB | 8192 | `manual:llama2` |
| DeepSeek-Coder-6.7B-Instruct | `deepseek-coder-6.7b` | ~3894 MB | 8192 | `manual:deepseek` |
| Mistral-7B-Instruct-v0.3 | `mistral-7b` | ~4170 MB | 8192 | `auto` |
| Qwen2.5-Coder-7B-Instruct | `qwen2.5-coder-7b` | ~4466 MB | 8192 | `auto` |
| Qwen3-8B-Instruct | `qwen3-8b` | ~4795 MB | 8192 | `auto` |
| Gemma-2-9B-It | `gemma2-9b` | ~5494 MB | 8192 | `auto` |
| Phi-4-14B | `phi4-14b` | ~8634 MB | 8192 | `auto` |

Notas:

- `auto` usa la plantilla incluida en el GGUF vía llama.cpp.
- `manual:*` usa la plantilla manual indicada.
- Los modelos grandes pueden no caber en RAM/VRAM; el contexto y la caché
  consumen memoria adicional.
- Las 22 URL fijan revisión y SHA-256; la descarga verifica firma GGUF y hash.
- Un hash incorrecto conserva el archivo para revisión.
- Los modelos personalizados fuera del catálogo aparecen como «Actual».

Para revisar el catálogo sin descargar pesos:

```bash
python3 scripts/ci/check_catalog_hf.py
python3 scripts/ci/check_local_models.py --output /tmp/modelos.json
python3 scripts/ci/download_catalog_model.py smollm2-360m
```

---

## 5. Mapas

Ejemplos: «enséñame Madrid», «muéstrame el mapa de París», «¿dónde está Roma?»,
«cómo llegar a Barcelona». El panel WebKit se abre sin cargar el modelo.

- Proveedor en **⚙ Configuración → Mapas**.
- OpenStreetMap no necesita clave; Google Maps usa su mapa incrustado.
- Solo se permiten los dominios de ambos proveedores; el lugar se codifica.
- **✕** cierra el panel.

---

## 6. Conversaciones y memoria

Cada conversación se guarda en un JSON atómico:

```text
~/.local/share/julia/conversations/<id>.json
```

Campos: `version`, `id`, `title`, `created`, `updated`, `messages`. Cada mensaje
tiene `id`, `role` (`user`, `assistant`, `tool`, `error`), `text`, `timestamp` y
`tool` si procede. El directorio es `0700` y los archivos `0600`.

- Se abre la conversación más reciente.
- El modelo genera un título breve tras el primer intercambio.
- El historial antiguo de `chat/history.json` se migra una vez.
- Los lotes de inferencia se guardan en Memvid `.mv2`.
- El contexto enviado al modelo se acota para no superar `n_ctx`.

---

## 7. Proyectos y archivos

Selecciona **Proyecto** o escribe «mira este proyecto». Se indexan hasta 200
archivos de código/texto (512 KiB por archivo, 8 MiB en total). Se omiten
ocultos, `target`, `node_modules`, `vendor`, `dist`, `build`, `venv`,
`__pycache__`, `.git` y symlinks que salen del proyecto.

| Petición | Acción |
|---|---|
| «lee el archivo src/app.py» | `fs.read`; 256 KiB / 400 líneas |
| «abre el archivo README.md con el editor» | `fs.open` con `xdg-open`; confirmación |
| «crea el archivo notas.txt con el texto hola» | `fs.write`; confirmación |
| «edita el archivo notas.txt: hola → adiós» | `fs.edit`; confirmación |
| «borra el archivo notas.txt» | `fs.delete`; confirmación |
| «lista la carpeta src» / «qué hay en src» | `fs.list` |
| «busca def saludo en el proyecto» | `fs.grep` |
| «analiza la carpeta /home/x/Documentos» | `fs.analyze` |
| «cuántos archivos hay en /home/x/Documentos» | `fs.count` |
| «ejecuta las pruebas del proyecto» | `project.tests`; confirmación |

Las órdenes de una sola acción se resuelven sin modelo. El análisis de carpetas
acepta rutas absolutas dentro de `$HOME` o relativas al proyecto; ignora las
carpetas del índice y se detiene a 20 000 archivos o 10 s. Las peticiones de
varios pasos usan el agente.

Seguridad: rutas confinadas al proyecto; se rechazan `..`, rutas absolutas
externas, symlinks que salen, binarios y nombres de credenciales (`.env`,
claves, almacenes de certificados).

---

## 8. Agente, Git, código y web

### Agente

Actívalo con **🛠** o pide varios pasos. El modelo responde JSON:

```json
{"tool":"fs.list","args":{"path":"."}}
```

o

```json
{"final":"respuesta"}
```

`agent_loop.py` valida, confirma si procede, ejecuta y devuelve el resultado.
Máximo 4 pasos; `task` delega una subtarea de 2 pasos.

Herramientas: `host.*`, `fs.*` (incluye `fs.analyze` y `fs.count`),
`project.select`, `project.tests`, `git.*`, `script.save`, `shell.run`,
`sandbox.run`, `web.*`, `todo.*` y `task`.

Límites: `shell.run` sin shell libre (bloquea `|`, `&&`, `||`, `;`, `>`, `<`,
backticks y `$(`); `web.fetch` 5 MiB/20 s; `web.download` 64 MiB a
`~/Downloads`; `fs.write`/`fs.edit` 256 KiB; `fs.grep` 200 archivos/8 MiB.

### Git

- Lecturas: `git.status`, `git.diff`, `git.log`, `git.branch`.
- Acciones con confirmación: `git.add`, `git.commit`, `git.push`, `git.pull`.
- `git.pull` usa `--ff-only`.
- JULIA no pide ni guarda credenciales; usa las del sistema.

### Código y sandbox

Las peticiones de programación usan un prompt específico. Cada bloque de código
tiene **⤓ Descargar script** (guarda en `~/Downloads`, no ejecuta). Para probar:

```text
ejecuta en el sandbox este código:
print(6 * 7)
```

`sandbox.run`: bubblewrap, sin red, `$HOME` oculto, sistema de solo lectura,
límites de recursos y 10 s (máximo 15 s). El paquete instala el perfil AppArmor
de Ubuntu 24.04.

### Web

`web.fetch` descarga y convierte HTML a texto; `web.search` usa DuckDuckGo;
`web.download` guarda en `~/Downloads` sin ejecutar. Todo pide confirmación.

---

## 9. Aprendizaje de lenguajes

`aprende python`, `aprende lisp`, `aprende de c++`, `/learn rust`. JULIA
descarga hasta tres recursos del catálogo, los fragmenta y los guarda en Memvid.
No modifica los pesos del modelo. Cada recurso: 5 MiB/20 s.

---

## 10. CPU, GPU y CUDA

- **CPU AVX2:** `sse4_2`, `avx`, `avx2`, `fma`, `f16c`, `bmi2`.
- **CPU genérico:** sin AVX2; más lento.
- **GPU NVIDIA CUDA:** `julia-backend-cuda`; capas con `JULIA_N_GPU_LAYERS`.

En **⚙ Configuración** se detecta NVIDIA con `nvidia-smi`. El modo se guarda en
`~/.local/share/julia/backend`.

Si hay GPU y backend CUDA pero faltan `libcudart12`/`libcublas12`, JULIA
pregunta al abrir el chat y ofrece **Instalar CUDA** en Configuración. La
instalación usa `pkexec apt-get install` y pide la contraseña de administrador.
Si cancelas, no vuelve a preguntar. JULIA no instala ni actualiza el driver.

El backend se compila para `sm_50` por defecto; para otra GPU:

```bash
JULIA_CUDA_ARCH=75 ./compilar-gpu.sh
```

Si CUDA falla durante la carga, JULIA muestra el error y no cambia
silenciosamente a CPU.

---

## 11. Datos y configuración

```text
~/.local/share/julia/
├── config.json
├── backend                 cpu o cuda
├── map_provider            osm o google
├── conversations/          JSON por conversación
├── chat/                   tareas y auxiliares
├── memory/                 memoria Memvid
├── models/                 GGUF y Vosk
├── python/                 dependencias locales
└── indicator.lock
```

Variables: `JULIA_HOME`, `JULIA_BACKEND`, `JULIA_CPU_BACKEND`,
`JULIA_CUDA_BACKEND`, `JULIA_VOSK_LIB`, `JULIA_VOSK_MODEL`,
`JULIA_N_GPU_LAYERS`, `JULIA_CUDA_PROMPT=0`, `ATEN_THREADS`, `ATEN_N_BATCH`,
`MODEL_CTX`, `MODEL_PATH`, `MODEL_NAME`, `MODEL_URL`.

TurboQuant: `model.kv_type_k` y `model.kv_type_v` en `config.json` (por defecto
`f16`; `turbo2/3/4` activan flash-attn). No limita el contexto a 1024, pero cada
combinación consume memoria distinta. Cierra JULIA antes de editar y reinicia.

---

## 12. Solución de problemas

### El modelo no termina de cargar

Comprueba conexión y espacio; usa **Cancelar tarea** o **Reintentar motor**;
borra un `.part` corrupto; revisa la ruta en `config.json`.

### El modelo no cabe

Usa un modelo menor, cambia a CPU o reduce `n_ctx`, `ATEN_N_BATCH` o
`JULIA_N_GPU_LAYERS`. En GPU revisa `nvidia-smi`.

### No aparece el icono

Activa Ubuntu AppIndicators y comprueba `libayatana-appindicator3-1`. Ejecuta
`julia-voz` desde una terminal para ver errores.

### No hay voz

Comprueba `pactl list short sources`, `libvosk.so`, el modelo Vosk y
Speech Dispatcher.

### El sandbox no funciona

Instala `bubblewrap` y `apparmor`; comprueba `/etc/apparmor.d/bwrap`.

### El backend CUDA falla

Comprueba `nvidia-smi`, `/usr/lib/julia/julia-backend-cuda` y usa **Instalar
CUDA** o `sudo apt install libcudart12 libcublas12`. Cambia a CPU si no hay
solución.

### El mapa no aparece

Instala `gir1.2-webkit2-4.1`, comprueba Internet y prueba el otro proveedor.

### El paquete no instala sin NVIDIA

CUDA es opcional; el paquete funciona en CPU.

### El historial no aparece

Revisa `conversations/`; un JSON corrupto se omite. La migración antigua se
ejecuta una sola vez.

---

## 13. Limitaciones

- RAG keyword, no semántico.
- Modelos pequeños pueden elegir mal las herramientas.
- El indicador depende de AppIndicator/GNOME.
- El sandbox ejecuta Python; otros lenguajes están pendientes.
- La instalación de paquetes solo cubre las bibliotecas CUDA.
- La búsqueda web depende de DuckDuckGo.
- La voz depende del micrófono y del modelo Vosk.
- `git.push`/`git.pull` dependen de credenciales y remoto del sistema.
- Guardar un script no lo ejecuta.
- Probado en Ubuntu 24.04 amd64; falta una prueba limpia en 26.04.
