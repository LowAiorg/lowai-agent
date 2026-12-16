# Genesys Desktop Agent · SDD de latencia en conversaciones de varios turnos

Las prioridades pendientes de código y de medición se mantienen en el
[SDD de pendientes](SDD-PENDIENTES.md). El modo agente unificado y sus permisos
se especifican en el [SDD del modo agente](SDD-AGENTE.md).

## Objetivo y alcance

Reducir el tiempo desde el envío de las preguntas tercera y cuarta hasta que
Genesys Desktop Agent muestra texto útil y termina la respuesta. La demora comunicada ronda
los siete minutos. En una conversación local de 17 turnos, los intervalos
entre las marcas de envío y respuesta guardada fueron 302,660 s y 348,837 s
en los turnos 3 y 4. El turno 8 llegó a 613,366 s. Esas marcas miden tiempo
total de pared con resolución de milisegundos. Las marcas de cada mensaje se muestran
en horas y minutos. El historial carece de datos de caché y del primer fragmento.

El caso de referencia es el chat de Qt con `genesys-da-inference-engine`,
SmolLM3-3B Q4_K_M en CPU, cuatro hilos, contexto de 2048 tokens, lote de 256,
temperatura cero y máximo de 256 tokens de salida. Son los ajustes efectivos
al arrancar con el modelo guardado en Qt. La [selección de dispositivo](../qt/src/main.cpp)
del menú Motor y el [diálogo de modelos](../qt/src/model_dialog.cpp) permiten
elegir CPU cuantizada, OpenCL o automático. La campaña del 14 de diciembre usa CPU.
El [registro de SmolLM3 en OpenCL](SMOLLM3-OPENCL.md), su
[evidencia de operadores, reinicio y comparación](evidencias/smollm3-opencl-2026-12-15.json)
y los [pares de experimentos de kernels](evidencias/smollm3-opencl-2026-12-15-experimentos.jsonl)
documentan la campaña del 15 de diciembre, los resultados y las comprobaciones
pendientes. El historial por sí solo no permite confirmar los ajustes usados en
una sesión pasada.

**Metas propuestas** para ambos turnos por separado, con el mismo equipo,
pesos, plantilla, límites, muestreo, razonamiento e historial de entrada.

| Medida | Criterio |
|---|---|
| Tiempo total | Bajar la mediana al menos un 50 % y dejarla por debajo de 120 s |
| Primera respuesta visible | Mediana por debajo de 60 s |
| Coste del motor | Menor tiempo de prefill a igualdad de tokens nuevos, sin regresión de generación superior al 5 % |
| Corrección | Generación visible, sin cancelación, pérdida de historial, datos ajenos ni recorte artificial de salida |
| Documentos | Recuperar consultas relevantes, respetar borrados y evitar fragmentos que solo coincidan por palabras vacías o partes de otros términos |

Una ejecución por versión sirve para diagnosticar. Para dar por alcanzadas
las metas de forma estable se requieren al menos cinco pares alternando el
orden de ejecución, con todas las muestras y fallos publicados. Se revisan
también los turnos 1 y 2 y una conversación que se acerca al límite de contexto.

## Recorrido y cambios

1. **Entrada documental.** Qt pasa el índice del proyecto al motor en cada
   chat. El [buscador](../qt/engine/knowledge.cpp) anterior aceptaba subcadenas
   comunes y pegaba hasta tres comienzos de archivo de 1200 caracteres al
   mensaje de sistema. En el caso investigado, las preguntas 2 a 4 recuperaban
   3600, 3600 y 3534 caracteres de contenido. Los términos significativos
   completos de esas preguntas no aparecían en los documentos. Ahora se
   buscan palabras e identificadores completos sin duplicados, se filtran
   palabras funcionales del español y se centra el fragmento en la coincidencia.
   Este cambio puede modificar la respuesta. Se mide aparte del cálculo puro.
2. **Caché.** Qt guarda la respuesta visible como texto y separa el bloque
   `<think>`. Al reconstruir la siguiente petición puede haber divergencia
   incluso con el mismo historial. La [sesión](../qt/engine/ih_session.cpp)
   compara los identificadores de tokens. [SmolLM3 en CPU](../qt/third_party/inference-engine/src/cpu.cpp)
   conserva el prefijo común exacto en la caché de claves y valores (KV).
   Se recalcula desde la primera diferencia, con al menos un token para obtener
   los logits. Las cachés paginadas, las capas recurrentes y las ventanas que
   perdieron posiciones quedan fuera de esta reutilización.
3. **Cálculo.** Las [matrices Q4_K y Q6_K](../qt/third_party/inference-engine/src/weights.cpp)
   en AVX2/FMA comparten la lectura y desempaquetado de pesos entre cuatro
   tokens de entrada. Cada token tiene su propio acumulador. Las sumas de
   activaciones Q8_K se calculan una vez por grupo. La red de avance comparte
   además la activación cuantificada entre `gate` y `up` en una sola pasada.
   En la atención densa, las cabezas calculan sus salidas en paralelo con
   memoria temporal independiente. Se conserva el orden de las operaciones
   de cada cabeza, de cada fila y de cada token.

## Por qué crece la espera

En un proceso ya iniciado, la espera suma preparación del mensaje, cálculo de
la entrada nueva, generación y comunicación con Qt. El primer texto visible
también puede requerir muchos pasos de razonamiento. El motor mantiene el
GGUF [mapeado en memoria](../qt/third_party/inference-engine/src/mapped_file.cpp)
y la sesión viva. El tiempo hasta `ready` puede ocultar lecturas de páginas
posteriores. Además, calcular el SHA-256 antes de lanzar el proceso calienta
la caché del sistema. Esta prueba no mide el arranque en frío.

El GGUF de referencia ocupa 1 915 306 528 bytes. Contiene 36 capas de
dimensión 2048, 16 cabezas de consulta, cuatro de claves y valores, 128
componentes por cabeza y una capa intermedia de dimensión 11 008.

- **Entrada.** Con un prefijo conservado de P tokens y N nuevos, cada cabeza
  densa evalúa N × P + N × (N + 1) / 2 posiciones. Cambiar el principio del
  mensaje invalida casi todo el trabajo previo. Las proyecciones de cada capa
  se repiten para los N tokens. En el tercer turno original se procesaron
  1078 tokens desde cero. El prefill consumió 364,37 de 388,27 s (93,8 %).
  Incluso eliminando toda la generación quedarían más de seis minutos.
- **Salida.** Cada paso depende del token anterior. Las 216 matrices Q4_K y
  37 Q6_K suman 1 906 864 128 bytes. Las proyecciones de la red de avance
  (`gate`, `up`, `down`) representan el 77,3 % de ese volumen. La proyección
  final del vocabulario comparte 215 470 080 bytes con la tabla de entrada.
  Los pesos de una pasada densa exceden ampliamente los 6 MiB de caché L3.
  Estas cifras son el tamaño lógico de los tensores, no una medición de
  ancho de banda ni un reparto del tiempo de CPU.
- **Historial.** Con KV en FP32 se almacenan 36 × 2 × 4 × 128 × 4 bytes por
  token, 144 KiB. A 2048 tokens son 288 MiB. Reutilizar KV ahorra calcular de
  nuevo el prefijo, aunque cada token nuevo sigue atendiendo a sus posiciones.

## Comparación con la PS4

El [artículo de Profesional Review](https://www.profesionalreview.com/2026/11/17/ps4-modificada-inteligencia-artificial-9-mil-millones-parametros/)
describe Garlic LLM. El [autor de la versión 1.19](https://github.com/leonardo-alegria/garlic-llm/blob/bc84d9fb9973a6c2d0615a8796073c30ea66dbb2/README.md#L15-L25)
comunica 31–39 tokens/s de texto para Qwen3.5-9B en una PS4 base o Slim. El artículo sitúa el tamaño de los pesos comprimidos en unos 4,5 GiB.
El [temporizador de respuesta](https://github.com/leonardo-alegria/garlic-llm/blob/bc84d9fb9973a6c2d0615a8796073c30ea66dbb2/chat/main.c#L759-L779)
empieza después de procesar la entrada y obtener el primer token. La cifra
describe generación. Quedan fuera el arranque y la espera hasta el primer
token. No se ha reproducido la prueba en una consola.

| Etapa | Implementación en Garlic LLM | Decisión para Genesys Desktop Agent |
|---|---|---|
| Carga | [Lee bloques de 32 MiB](https://github.com/leonardo-alegria/garlic-llm/blob/bc84d9fb9973a6c2d0615a8796073c30ea66dbb2/chat/engine.c#L515-L541) directamente en memoria accesible por la GPU. | Conservar el modelo residente. Medir por separado la apertura y la primera petición. |
| Contexto | [Anticipa el mensaje de sistema en reposo](https://github.com/leonardo-alegria/garlic-llm/blob/bc84d9fb9973a6c2d0615a8796073c30ea66dbb2/chat/main.c#L660-L668) y avanza la posición del diálogo. | Reutilizar solo tokens idénticos. Un documento o una edición pueden cambiar el prefijo. |
| Entrada | [Solapa la preparación en CPU con la GPU](https://github.com/leonardo-alegria/garlic-llm/blob/bc84d9fb9973a6c2d0615a8796073c30ea66dbb2/chat/engine.c#L1176-L1197) y [agrupa hasta 32 tokens](https://github.com/leonardo-alegria/garlic-llm/blob/bc84d9fb9973a6c2d0615a8796073c30ea66dbb2/shaders/prefill.h#L1-L18). | Compartir la descompresión de pesos en grupos de cuatro dentro del lote de CPU. Verificar los resultados de cada token. |
| Generación | [Kernels para GCN, pesos Q4 y Q3, KV de cuatro bits y predicción MTP](https://github.com/leonardo-alegria/garlic-llm/blob/bc84d9fb9973a6c2d0615a8796073c30ea66dbb2/README.md#L79-L89). El propio modelo propone hasta dos tokens y verifica el grupo. | El SmolLM3 analizado carece de esa cabeza MTP. Se mantienen los pesos y la precisión de KV. Cambiar cuantización, modelo o dispositivo requiere otra comparación y pruebas de calidad. |

## Medición reproducible

Compilar la revisión de referencia `34cf93b471d5f305c0a482f20f7c93a4662bf902`
y la candidata con el mismo compilador en directorios separados. Conservar
ambos binarios. Desde la raíz de la candidata, ejecutar para cada binario
el [banco de cuatro turnos](../qt/tests/multiturn_latency.py).

```bash
cmake -S qt -B .build/qt-latencia -DCMAKE_BUILD_TYPE=Release
cmake --build .build/qt-latencia --target genesys-da-inference-engine --parallel 4
motor=.build/qt-latencia/engine/genesys-da-inference-engine
modelo="$HOME/.local/share/genesys-da/models/smollm3-3b.gguf"
python3 qt/tests/multiturn_latency.py "$motor" "$modelo"
```

- Sin argumentos adicionales se encadenan cuatro preguntas públicas con las
  respuestas visibles recién generadas. Para reproducir las entradas fijas de
  un chat local, añadir `--conversation "$chat" --index-dir "$indice"`, donde
  `chat` es un JSON de conversación de Qt e `indice` la carpeta que contiene
  `knowledge_index.jsonl`. Cada turno recibe el historial guardado previo a esa
  pregunta. Se mantiene un único proceso durante los cuatro turnos.
- El banco aísla `GENESYS_HOME` y registra huellas SHA-256 de motor y modelo.
  No guarda preguntas, rutas del usuario, documentos ni respuestas privadas.
  Medir con índice y sin él distingue la selección documental del cálculo.
- El cronómetro monotónico arranca al enviar la petición JSON. El primer texto
  visible excluye espacios, etiquetas y razonamiento interno. El total llega
  hasta el evento `answer`. La carga hasta `ready` se informa aparte. Estas
  medidas excluyen el renderizado y la escritura a disco de la interfaz.
- Informar por turno de tokens de entrada, reutilizados y generados, tiempo
  de procesar la entrada (prefill), generación, primer texto y total. Los
  tokens generados incluyen razonamiento. Una respuesta de memoria directa,
  vacía, cancelada o fallida no cuenta como aceleración. Declarar los cortes
  por límite y revisar el texto cuando cambia la selección de documentos.
- La [prueba de matrices y caché](../qt/third_party/inference-engine/tests/test_main.cpp)
  compara los lotes con tokens individuales y los logits tras editar un
  sufijo con una sesión limpia. Las [pruebas del índice](../qt/tests/engine_knowledge_test.cpp)
  cubren términos técnicos, acentos, coincidencias espurias, archivos largos
  y exclusiones.

## Estado de la medición

Campaña local del 14 de diciembre de 2026, Intel Core i5-8265U, Linux x86-64.
Las [pruebas y licencias históricas](REGISTRO-HISTORICO.md) se conservan
aparte. Las cifras de otros modelos, GPU o respuestas de memoria directa
quedan fuera de esta comparación.

### Chat con el índice activo

Se congeló el historial previo de cada pregunta y se mantuvo el motor vivo.
Una pasada por versión, en este orden, con el [original](evidencias/latencia-2026-12-14/chat-base.jsonl)
y con la [candidata](evidencias/latencia-2026-12-14/chat-optimizado.jsonl).
Los tiempos están en segundos. La primera columna de tokens expresa el
total de entrada y cuántos de ellos se recuperaron de KV. La salida incluye
el razonamiento.

| Turno | Versión | Entrada / caché | Salida | Prefill | Generación | Primer texto | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Original | 71 / 0 | 157 | 15,09 | 46,82 | 54,07 | 61,94 |
| 1 | Candidata | 71 / 0 | 157 | 5,73 | 30,09 | 30,54 | 35,84 |
| 2 | Original | 1000 / 0 | 62 | 290,57 | 29,99 | 290,65 | 320,64 |
| 2 | Candidata | 124 / 71 | 82 | 4,44 | 15,84 | 4,48 | 20,32 |
| 3 | Original | 1078 / 0 | 44 | 364,37 | 23,82 | 364,45 | 388,27 |
| 3 | Candidata | 200 / 124 | 78 | 6,52 | 15,67 | 6,56 | 22,22 |
| 4 | Original | 1117 / 0 | 114 | 355,94 | 57,23 | 356,02 | 413,25 |
| 4 | Candidata | 260 / 200 | 116 | 5,39 | 21,02 | 5,43 | 26,46 |

El total bajó un 94,3 % en el turno 3 y un 93,6 % en el 4 en esta repetición.
En ambos turnos la candidata generó más tokens. Los cuatro finalizaron por
parada del modelo con respuesta visible. El original omitía la causa de fin
en el protocolo. La señal de listo llegó en 0,406 y 0,354 s respectivamente,
con la salvedad de la caché del sistema descrita arriba.

La búsqueda siguió activa. Seleccionó cero bytes de documentos para las
cuatro consultas. Al procesar solo 76 y 60 tokens nuevos en los turnos 3 y 4,
el tiempo restante se concentra en la generación. Un documento pertinente
que cambie el mensaje de sistema puede volver a exigir mucho prefill.
Una palabra técnica que coincide con una palabra funcional o una búsqueda
parcial puede perder coincidencias con el filtro nuevo. Falta medir la
recuperación en un conjunto amplio de consultas documentales.

La interfaz muestra el tiempo total y el del primer texto visible. Si la
salida se agota durante el razonamiento, informa de la falta de respuesta
visible y del límite alcanzado. El nuevo protocolo expone `finish_reason`
y `knowledge_bytes`. La prueba de interfaz simula ese caso y queda fuera de
los resultados de velocidad.

El intérprete de plantillas Jinja del motor admite métodos como `replace`,
`strip`, `lstrip`, `rstrip`, `startswith` y `endswith`, que usan plantillas
recientes como la de SmolLM3. Las conversaciones de chat desactivan por
defecto el razonamiento interno mediante el modo sin pensamiento de la propia
plantilla (`/no_think` o `enable_thinking=false`), de modo que el presupuesto
de salida se destina a la respuesta visible. Con `GENESYS_ENABLE_THINKING=1` se
activa el razonamiento, acotado por `GENESYS_REASONING_TOKENS` y con reserva de
tokens para contestar. Este ajuste es independiente del modelo y del backend.

### CPU con la misma carga de trabajo

El [control](../qt/tests/cpu_latency.py) lanza cinco pares alternos de
`ihengine bench`, en orden AB, BA, AB, BA y AB. Para construir las dos CLI se
usa el objetivo `ihengine` de cada revisión. El ejecutable de referencia de
esta campaña se enlazó con la biblioteca estática conservada de la compilación
original y el mismo `main.cpp`. Comando desde la raíz con ambas CLI disponibles.

```bash
cmake --build .build/qt-latencia --target ihengine --parallel 4
python3 qt/tests/cpu_latency.py "$cli_base" .build/qt-latencia/engine/ihengine/ihengine "$modelo"
```

Cada proceso hace una pasada de calentamiento y una medida. La CLI repite el
cuerpo de un texto público para completar 32 tokens, conserva un solo inicio
de secuencia y genera 12 por selección voraz. Coincidieron la huella de la
entrada y los 12 identificadores generados en las [diez ejecuciones](evidencias/latencia-2026-12-14/control-cpu.jsonl).
El primer token sale de los logits del prefill. La generación cronometrada
incluye el muestreo y las 11 pasadas restantes. Apertura y calentamiento
quedan fuera. Se mantuvieron cuatro hilos, AVX2, KV FP32 y contexto de 2048.

| Fase | Mediana original en s | Mediana candidata en s | Reducción de tiempo |
|---|---:|---:|---:|
| Procesar 32 tokens | 6,774 | 2,799 | 58,7 % |
| Generar la secuencia | 2,958 | 1,871 | 36,7 % |

Las dos fases mejoraron en los cinco pares. La entrada pasó de 4,72 a 11,43
tokens/s. Las pasadas de decodificación pasaron de 3,72 a 5,88 por segundo,
calculadas como 11 dividido por la mediana de la fase. Es un control corto
de cálculo con una sola secuencia. Su duración y la del chat miden cargas
distintas. No se fijó la frecuencia de la CPU ni se aisló la actividad del resto del equipo.

### Aislar el efecto del índice y medir las proyecciones

Como control adicional, `--reference-unindexed "$motor_base"` repite las
preguntas sin documentos en el binario original y compara en memoria la
salida completa con la candidata que sí consulta el índice. Aplicar este
control a preguntas sin documentos pertinentes. Un resultado diferente es
esperable cuando la respuesta debe basarse en un documento. La comparación
exacta incluye el razonamiento devuelto por el motor. Los registros conservan
solo el resultado de la comparación y los tiempos.

Para el desglose se enlaza una [sonda opcional](../qt/tests/profile_smollm3.cpp)
con los objetos de la candidata, exclusivamente en Linux x86-64, GNU ld,
CMake con Unix Makefiles, sin LTO y con SmolLM3-3B. Queda fuera del ejecutable
de distribución. La sonda mide con reloj monotónico las proyecciones por
dimensión, incluida la preparación del vector de salida en las capas. Para
cada pasada espera siete proyecciones por capa y una final de vocabulario.

```bash
build="$PWD/.build/qt-latencia"
c++ -O3 -std=c++17 -Iqt/third_party/inference-engine/src -c qt/tests/profile_smollm3.cpp -o "$build/profile.o"
(
  cd "$build/engine" || exit 1
  c++ -O3 -DNDEBUG -fopenmp -Wl,--wrap=_ZN2ih6matmulERKNS_9CpuMatrixERKSt6vectorIfSaIfEElRS5_ \
    -Wl,--wrap=_ZNK2ih9CpuMatrix6matmulEPKflPf "$build/profile.o" \
    CMakeFiles/genesys-da-inference-engine.dir/*.cpp.o libgenesys-da-engine-settings.a -lQt6Core \
    ihengine/libihengine_core.a libgenesys-da-blake3.a -lzstd -licuuc -ldl -lOpenCL -o "$build/profile"
)
python3 qt/tests/multiturn_latency.py "$build/profile" "$modelo" \
  --conversation "$chat" --index-dir "$indice" --reference-unindexed "$motor_base" \
  > "$build/control-indice.jsonl" 2> "$build/proyecciones.jsonl"
```

Las [huellas de la campaña](evidencias/latencia-2026-12-14/huellas.json)
identifican los archivos de medida y las fuentes utilizadas. El validador
comprueba la integridad de los registros, el orden de los pares y la
igualdad de los tokens del control de CPU. Las preguntas y el índice se
quedan en el equipo, por lo que un tercero solo puede repetir el control
público sin esos datos.

En las [dos series del control documental](evidencias/latencia-2026-12-14/control-indice.jsonl)
las cuatro salidas coincidieron exactamente. El motor original recibió el
mismo número de tokens que el optimizado y recalculó la entrada completa.
La tabla conserva también los tiempos de la ejecución instrumentada.

| Turno | Original sin índice, s | Candidata con índice y sonda, s | Entrada común | Reutilizados por la candidata |
|---|---:|---:|---:|---:|
| 1 | 71,73 | 40,92 | 71 | 0 |
| 2 | 56,32 | 21,97 | 124 | 71 |
| 3 | 73,72 | 23,75 | 200 | 124 |
| 4 | 102,95 | 29,43 | 260 | 200 |

La diferencia entre los 388,27 s del tercer turno con el índice antiguo y
los 73,72 s del mismo motor sin documentos muestra el peso de la selección
documental. También cambiaron las salidas y la carga del equipo entre
ejecuciones. Restar esos tiempos no aislaría el coste exacto del buscador.
La igualdad de texto se comprobó frente al original **sin** documentos.
Queda pendiente evaluar la calidad de las respuestas con material pertinente.

### Dónde se consume ahora el tiempo de CPU

Se midieron [437 pasadas de la candidata](evidencias/latencia-2026-12-14/proyecciones.jsonl).
Cuatro procesaron las entradas nuevas en lote. Las otras 433 procesaron un
token cada una, incluida la predicción de fin de respuesta. Los siguientes
valores suman segundos de pared de los cuatro turnos instrumentados.

| Operación | Entrada | Generación |
|---|---:|---:|
| Expansión y puerta de la red de avance (`up` y `gate`) | 10,73 | 36,12 |
| Proyección de vuelta (`down`) | 7,66 | 22,64 |
| Proyecciones de atención Q, K, V y O | 3,25 | 10,14 |
| Proyección de vocabulario | 0,08 | 8,12 |
| Resto de la fase, por diferencia | 2,88 | 14,28 |
| **Total de fase** | **24,59** | **91,30** |

El redondeo de cada celda puede alterar la suma en una centésima. El resto
incluye atención sobre KV, normalización, muestreo, coordinación y coste de
la sonda. Los productos de la red de avance consumieron el **74,8 % de la
entrada y el 64,4 % de la generación**. La siguiente prueba de optimización
se concentró en esas tres matrices, empezando por `gate` y `up`.

### Lectura conjunta de `gate` y `up`

La [multiplicación de matrices](../qt/third_party/inference-engine/src/weights.cpp)
incorpora `CpuMatrix::matmul_pair`. Cuantiza una sola vez la entrada a Q8_K y
recorre las filas de las dos matrices con los mismos bloques de activación y
sus sumas. Cada fila mantiene su propio acumulador y la secuencia de
operaciones de la llamada individual. La [capa densa](../qt/third_party/inference-engine/src/cpu.cpp)
usa esta ruta para `w_gate` y `w_up`; si cambian forma, tipo o ISA vuelve a
las dos llamadas independientes. `IH_CPU_PAIR_MATMUL=0` fuerza esa misma ruta
anterior en el mismo binario para comparar.

Se hicieron cinco pares alternos `off`/`on` con un calentamiento previo
descartado y el mismo binario que la campaña de CPU: SmolLM3-3B, cuatro hilos,
AVX2/FMA, contexto de 2048, KV FP32, 32 tokens de entrada y 12 de salida. Las [diez muestras](evidencias/latencia-2026-12-15/control-cpu-par.jsonl)
conservan huellas del motor y del modelo, la huella de la entrada y los
identificadores generados; las dos rutas coincidieron en todos los pares.

| Fase | Mediana anterior en s | Mediana conjunta en s | Reducción de tiempo |
|---|---:|---:|---:|
| Procesar 32 tokens | 3,2905 | 2,7684 | 15,9 % |
| Generar la secuencia | 2,0399 | 1,5188 | 25,6 % |
| Por token generado | 0,18533 | 0,13258 | 28,5 % |

Los cinco pares mejoraron en ambas fases. La carga del equipo varió durante
la serie y no se fijó la frecuencia de la CPU; por eso las diez muestras se
publican y se alterna el orden. La comparación de matrices del núcleo verifica
la igualdad exacta de resultados para Q4_K y Q6_K con 1, 4, 5, 6 y 11 tokens;
las pruebas pasaron con AVX2 y con la ruta portable forzada. Queda pendiente
repetir la serie de chat con esta ruta.

### Lectura compartida por filas en Q4_K

Se extendió la misma idea a dos filas de la misma matriz dentro de
`CpuMatrix::matmul`: las dos filas comparten los bloques Q8_K y sus sumas en
`dot_q4_k_pair_q8_k_avx2` y `dot_q6_k_pair_q8_k_avx2`. El control
`IH_CPU_ROW_PAIR=0` conserva la ruta de una fila por iteración en el mismo
binario.

Primero se probó con Q4_K y Q6_K juntos. La entrada mejoró de 1,9609 a
1,8272 s (−6,8 %) en la mediana de cinco pares, pero la generación empeoró
de 4,8155 a 5,1824 s (+7,6 % de tiempo, 0,12288 → 0,13384 s por token,
+8,9 %) y las cinco parejas empeoraron en generación. Se conservaron las
[diez muestras del descarte](evidencias/latencia-2026-12-15/control-cpu-filas-q4q6-descartado.jsonl)
y se limitó la ruta a Q4_K.

Con solo Q4_K, cinco pares alternos con 40 tokens de salida dieron:

| Fase | Mediana anterior en s | Mediana por filas Q4_K en s | Reducción de tiempo |
|---|---:|---:|---:|
| Procesar 32 tokens | 2,1443 | 2,0997 | 2,08 % |
| Generar la secuencia | 5,1641 | 5,0652 | 1,91 % |
| Por token generado | 0,13127 | 0,12915 | 1,62 % |

Las cinco parejas mejoraron en generación y cuatro de cinco en entrada. Las
[diez muestras](evidencias/latencia-2026-12-15/control-cpu-filas-q4.jsonl)
conservan las huellas del motor y del modelo, la huella de la entrada y los
40 identificadores generados; las dos rutas coincidieron. La comparación no
fijó la frecuencia de la CPU y la carga del equipo varió; la serie usó 40
tokens de salida en lugar de los 12 de la tabla anterior.

### Pruebas largas del 15 de diciembre

Se ejecutaron pruebas de contexto lleno, generación larga y chat multturno
sobre SmolLM3-3B. La [evidencia de las pruebas largas](evidencias/latencia-2026-12-15/pruebas-largas-2026-12-15.json)
conserva los resultados completos. La prueba de
[contexto lleno](../qt/tests/rewind_full_context.py) se amplió para admitir
también SmolLM3 en OpenCL, donde ya existe rewind denso.

| Prueba | Resultado |
|---|---|
| Contexto lleno CPU, 12 turnos, contexto 512 | OK. Caché 417/429 tokens; respuesta idéntica a sesión limpia; RSS 2,10 GB. |
| Contexto lleno OpenCL, 12 turnos, contexto 512 | OK. Caché 418/430 tokens; respuesta idéntica a sesión limpia; RSS 2,41 GB. |
| Generación CPU, 4 hilos, 256 de entrada y 512 de salida | Prefill 17,80 s (14,38 tok/s); decode 72,41 s (7,07 tok/s); RSS 2,54 GB. |
| Generación CPU, 8 hilos, misma carga | Prefill 18,20 s (14,07 tok/s); decode 81,59 s (6,28 tok/s); RSS 2,54 GB. |
| Generación OpenCL, 128 de entrada y 512 de salida | Prefill 6,40 s (20,00 tok/s); decode 80,62 s (6,35 tok/s); RSS 2,64 GB. |
| Chat multturno CPU, 4 preguntas públicas, máximo 256 tokens | 4/4 válidos. Total 13,16 / 16,49 / 12,71 / 13,43 s; caché 0 / 165 / 294 / 400 tokens. |
| Chat multturno OpenCL, mismas 4 preguntas públicas | 4/4 válidos. Total 11,57 / 12,59 / 9,56 / 10,51 s; caché 0 / 165 / 270 / 350 tokens. |

La prueba larga OpenCL se hizo con 128 tokens de entrada porque el lote de
prefill estaba limitado a 128. Después se amplió el lote a 256 y se comprobó
una entrada de 256 con 64 tokens de salida: 12,33 s de prefill (20,76 tok/s)
y 9,93 s de decode (6,45 tok/s). No se fijó la frecuencia de CPU/GPU.

En el chat público de cuatro turnos, OpenCL y CPU produjeron textos de
distinta longitud (231 y 306 tokens generados), por lo que no se comparan
directamente los totales. La decodificación fue ~6,77 tok/s en OpenCL frente a
~7,18 tok/s en CPU, mientras OpenCL tardó ~1,4 s por prefijo reutilizado frente
a ~1,85 s en CPU. No se cambia la política automática; faltan varias sesiones
largas con salidas equivalentes antes de modificarla.

### Evaluación documental sintética

Se añadió [una evaluación de extremo a extremo](../qt/tests/knowledge_eval.py)
con índice, documentos y preguntas sintéticas públicas: consulta términos
técnicos, acentos, C++, borrados por tombstone y coincidencias parciales. El
motor recibe el índice como en Qt y se comprueba `knowledge_bytes` y el hecho
esperado en la respuesta. Las [siete consultas](evidencias/latencia-2026-12-15/documentos-sinteticos-2026-12-15.json)
pasaron: cuatro recuperaron el documento pertinente y tres no inyectaron
contexto (documento borrado, «oso» frente a «osito» y «color» frente a
«color_azul»). La prueba unitaria
[del índice](../qt/tests/engine_knowledge_test.cpp) cubre además un corpus
sintético de nueve documentos y catorce consultas, incluidas dos consultas con
varios términos y una coincidencia en un documento largo.

### Chat público fijo con índice sintético

Se ejecutaron cinco pares alternos con el mismo binario y una conversación
pública fija de cinco turnos con índice sintético activo. Las consultas no
coincidían con los documentos sintéticos (`knowledge_bytes = 0`); se comparó
la ruta por defecto frente a `IH_CPU_PAIR_MATMUL=0 IH_CPU_ROW_PAIR=0`. Las dos
rutas produjeron las mismas respuestas (SHA-256) y los mismos recuentos de
tokens y caché. La mediana del tiempo total bajó de 17,543 a 16,005 s
(−8,8 %) y la de generación de 2,045 a 1,906 s (−6,8 %). Las
[diez ejecuciones](evidencias/latencia-2026-12-15/chat-publico-fijo-2026-12-15.json)
incluyen conversación, documentos y muestras. Es un control público; no
sustituye la conversación privada original ni una evaluación con documentos
reales.

También se ejecutó una conversación fija de cinco turnos con un documento
sintético activo que coincidía con todas las consultas. El contexto inyectado
fue de 223 bytes en los cinco turnos y la caché reutilizó 0 / 224 / 259 / 292 /
329 tokens; los cinco turnos fueron válidos y la pared sumó 18,5 s. Las
[muestras](evidencias/latencia-2026-12-15/chat-documento-activo-2026-12-15.json)
conservan el fixture, los recuentos y las huellas de respuesta.

### Estado de aceptación

La mejora observada del chat supera las metas de tiempo en la única
comparación completa con índice. El control de cálculo tiene cinco pares
adicionales de `gate` y `up` y una serie de cinco pares por filas Q4_K además
de la serie inicial. Se añadieron pruebas largas de contexto lleno, generación,
chat público, una serie de cinco pares de chat público fijo con índice
sintético y una evaluación documental sintética. Sigue pendiente repetir la
conversación privada con el índice real y una evaluación con documentos
reales para confirmar estabilidad.
Las comprobaciones de restauración con salida corta solo verifican corrección.
Tras editar el sufijo con SmolLM3, el motor reutilizó 123 de 131 tokens
y devolvió la misma salida que una sesión limpia. Las pruebas unitarias
del núcleo y del índice pasaron con AVX2 y con la ruta portable forzada.
CTest terminó 33 entradas sin fallos. Algunas pruebas internas omitieron
modelos opcionales, operaciones de red o dispositivos no disponibles.

Se compararon los dos ejecutables de `genesys-da-inference-engine` construidos
en modo Release para medir y para empaquetar. Sus secciones de código
`.text` son idénticas. Los únicos bytes distintos pertenecen al identificador
ELF de compilación y a la hora de compilación. Las tres huellas se incluyen
en `huellas.json`.

Ninguna cifra de esta campaña de CPU mide el rendimiento de OpenCL.

Las comprobaciones y mediciones de las prioridades pendientes del
[SDD de pendientes](SDD-PENDIENTES.md) se conservan en la
[evidencia de pendientes](evidencias/pendientes-2026-12-15.json) y en la
[matriz de modelos del 16 de diciembre](evidencias/m06-matriz-modelos-2026-12-16.json).
