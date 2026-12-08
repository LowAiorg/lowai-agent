# Vista previa de JULIA en C++ y Qt

Este directorio contiene una primera etapa experimental. La interfaz Qt habla
con el backend Rust existente mediante JSON por stdin/stdout: todavía no es el
portado completo a C++ ni sustituye la aplicación GTK. Mantiene su historial de
prueba en `~/.local/share/julia-qt-preview/conversations/` (o `JULIA_QT_HOME`),
separado de las conversaciones existentes. Si existe el antiguo `history.json`
de la vista previa, se importa una vez sin borrar ni modificar el original.
El motor usa `JULIA_HOME` y la
configuración del MVP; no ejecutar ambos motores a la vez con los mismos datos.
El diseño y los criterios de aceptación están en el
[SDD de migración](../docs/SDD-MIGRACION-CPP-QT.md).
La inspección previa de memorias antiguas y sus límites se describen en
[Compatibilidad de Memvid](../docs/MEMVID-COMPATIBILIDAD.md).

## Motor C++ experimental

Se puede compilar un motor independiente que enlaza el llama.cpp incluido:

```bash
cmake -S qt -B .build/qt-cpp -DJULIA_BUILD_CPP_ENGINE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build .build/qt-cpp -j 4
JULIA_CPP_MODEL=/ruta/modelo.gguf \
JULIA_BACKEND="$PWD/.build/qt-cpp/engine/julia-engine-cpp" \
  .build/qt-cpp/julia-qt
```

`JULIA_CPP_MODEL` permite elegir un GGUF local con una plantilla de chat
compatible. Si no se indica, el motor lee sin modificar `config.json` de
`JULIA_HOME` (o el directorio habitual del MVP), siempre que sus ajustes sean
compatibles. Rechaza explícitamente caché no `f16` y plantillas manuales que aún
no soporta, así como solicitudes GPU si no hay backend GPU disponible.
`JULIA_CPP_CONTEXT`, `JULIA_CPP_MAX_TOKENS` y `ATEN_THREADS`
ajustan contexto, máximo de salida e hilos; `ATEN_N_BATCH` ajusta el lote.
En la configuración del MVP también se respetan `top_k`, `top_p`, `temp` y
`julia_inference.n_batch`. Si se pasa `JULIA_CPP_MODEL`, se usan los valores
predeterminados del motor y los ajustes de entorno indicados explícitamente.

De forma opcional, `JULIA_CPP_KNOWLEDGE_DIR` apunta al directorio que contiene
`knowledge_index.jsonl` y, si existe, `knowledge_tombstones.jsonl` del MVP. El
motor consulta ese índice en modo de solo lectura y puede añadir hasta tres
fragmentos relevantes al chat; no lee ni modifica los archivos `.mv2`. Los
archivos inválidos o demasiado grandes producen un error explícito.

Para indexar por protocolo `file` o `project`, configura `JULIA_CPP_INDEX_DIR`
con un directorio dedicado. Los índices preexistentes sin marcador de JULIA
C++ se rechazan para evitar sobrescribir el índice del MVP. La recuperación
consulta tanto el índice nuevo como la memoria opcional indicada mediante
`JULIA_CPP_KNOWLEDGE_DIR`, sin duplicar la consulta si son la misma carpeta.
Se limitan a 200 archivos, 8 MiB por lote y 16 MiB de índice;
se omiten ocultos, enlaces y carpetas de compilación. Cada archivo se limita a
256 KiB y 400 líneas.

El motor admite `chat`, `plan`, `code`, `title`, `catalog`, `file`, `project` y
`quit`. El catálogo incorporado se puede consultar sin iniciar un modelo con
`.build/qt-cpp/engine/julia-model-download --list`. Una descarga explícita se
realiza con `julia-model-download --id ID --directory CARPETA`; exige HTTPS,
verifica GGUF y SHA-256, y no sobrescribe un destino existente. Los modelos
siguen siendo archivos externos con sus propias licencias.

Para un backend con CUDA se compila con `-DJULIA_CPP_CUDA=ON` y los requisitos
del toolkit NVIDIA; se puede indicar `-DCMAKE_CUDA_ARCHITECTURES=50` para la
Quadro K2200. `JULIA_N_GPU_LAYERS` controla las capas solicitadas. Si se solicitan
capas GPU y no hay backend GPU disponible, el arranque falla con un error. El
evento `ready` indica capas solicitadas, no mide las que realmente se ubicaron.

El motor no incluye todavía lectura o escritura completa de Memvid, voz,
plantillas manuales ni el resto del protocolo.
El backend Rust sigue siendo necesario para la funcionalidad completa del MVP.

Para reutilizar una compilación existente de las bibliotecas llama.cpp, se puede
pasar `-DJULIA_LLAMA_LIB_DIR=/ruta/a/bibliotecas` a CMake. El conjunto de
bibliotecas debe corresponder al código fuente y a la CPU de destino.

En Ubuntu 24.04 se necesitan `cmake`, un compilador C++17 y `qt6-base-dev`:

```bash
cmake -S qt -B .build/qt
cmake --build .build/qt
ctest --test-dir .build/qt --output-on-failure
JULIA_BACKEND="$PWD/.build/julia-backend-generic" .build/qt/julia-qt
```

Se puede usar otro backend mediante `JULIA_BACKEND`. El motor puede descargar
el modelo configurado si no está disponible. Si se desea aislar también sus
datos, establecer `JULIA_HOME` a un directorio de prueba; esto requiere un
modelo y una configuración válidos en ese directorio.

Actualmente incluye chat básico, un mensaje en cola durante el arranque,
estado del motor, recuperación de errores y creación, selección y cambio de
título de conversaciones de prueba. La conversación muestra bloques de código
y permite añadir imágenes locales PNG/JPEG para visualización; el backend
actual solo recibe texto y no analiza esas imágenes. El botón «Ver carpeta»
enumera de forma explícita una carpeta seleccionada y muestra el resultado en el
chat. Se pueden leer archivos de texto y crear archivos nuevos dentro de esa
carpeta; la creación requiere confirmación y no sobrescribe archivos existentes.
Con el motor C++ listo, **Indexar proyecto** lee texto de la carpeta seleccionada
y lo guarda en el índice privado de la vista previa, en
`~/.local/share/julia-qt-preview/index/`; `JULIA_CPP_INDEX_DIR` permite elegir
otro directorio. El resultado se muestra en la conversación y puede utilizarse
en preguntas posteriores. La indexación no modifica los documentos originales.
**Modelos…** muestra el catálogo y permite descargar o verificar un archivo
existente; cuando el motor C++ está listo, **Verificar y usar** comprueba su
SHA-256 y reinicia el motor con el modelo elegido. La selección dura la sesión
actual. El diálogo busca `julia-model-download` junto al motor compilado; se
puede indicar otra ruta mediante `JULIA_MODEL_DOWNLOADER` y otra carpeta con
`JULIA_MODEL_DIR`. El catálogo sigue siendo consultable con el backend anterior,
pero el cambio de modelo desde este diálogo solo funciona con el motor C++.
En **Modo herramientas**, con el motor listo y un proyecto seleccionado, el
modelo puede proponer hasta cuatro operaciones `fs.list`, `fs.read` o
`fs.create`. Cada propuesta requiere confirmación explícita y su resultado se
muestra en la conversación. La creación no sobrescribe archivos existentes.
El planificador requiere un modelo capaz de emitir el JSON esperado. Se ha
comprobado con Qwen2.5 1.5B en CPU que el adaptador recibe una respuesta de chat
y una propuesta JSON válida; esto no certifica que el modelo elija siempre la
herramienta correcta. El modo experimental todavía no admite
cancelación de una operación individual sin detener el motor. **Cancelar**
detiene el proceso del motor; después hay que pulsar **Reintentar**. Intro envía
el mensaje y Mayús+Intro inserta una línea nueva.
Faltan, entre otras funciones: migración de
datos, edición de archivos, un agente completo, voz, mapas, ajustes de modelos y GPU, indicador
de panel y empaquetado. La ventana aún no se despliega desde el icono. Antes
de reemplazar el MVP deben portarse y verificarse estas funciones y el motor,
conservarse las confirmaciones y límites de seguridad y validarse el diseño en
Ubuntu/Wayland y X11.
