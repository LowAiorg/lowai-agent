# SmolLM3-3B en OpenCL

## Cierre parcial del 16 de diciembre de 2026

El control fue el ejecutable de `2d0d05a`, ya optimizado, con SmolLM3-3B
Q4_K_M en la Intel UHD 620. El banco usó OpenCL, temperatura cero, contexto
2048, lote 256, cuatro hilos, un calentamiento y un máximo de 1024 tokens.
Se conservaron los primeros 104 tokens de entrada entre peticiones.

| Caso | Tokens | Tokens/s de generación | Fin | Puntuación |
|---|---:|---:|---|---:|
| Arquitectura API | 1024 | 2,04 | límite | 100 |
| Código Python | 219 | 2,11 | parada del modelo | 100 |
| SQL | 1024 | 5,43 | límite | 100 |

La prueba de Python pasó los casos funcionales de la caché LRU. El cuarto
turno se canceló tras 884 tokens y el quinto quedó sin respuesta al cerrar
el proceso. Se excluyen ambos. La carga de otros clientes de GPU tuvo una
mediana del 63,22 % durante la campaña y bajó temporalmente a menos del 2 %.
No se completó el recorrido del candidato. Estas medidas no permiten
atribuir una ganancia de velocidad ni afirmar equivalencia de calidad.

### Cambios implementados

1. `IH_OPENCL_PACK_Q6=1` separa los bits y las escalas Q6_K en grupos de
   32 bloques. `IH_OPENCL_INTERLEAVE_Q4=1` intercala pares de filas de
   gate y up. Ambas variantes son opcionales, conservan los bytes del GGUF
   y comparten la representación entre preparación y generación.
2. Con `GENESYS_SPECULATIVE_MODEL` apuntando al GGUF compatible de Llama
   3.2 1B, el objetivo verifica bloques sin copiar la KV lineal. Se comparan
   tres bloques con cuatro pasos normales y se reduce la anchura o se
   abandona el borrador cuando sale más caro. El usuario debe activar el
   borrador. `GENESYS_OPENCL_DENSE_SPEC=0` conserva la ruta anterior.
3. En chat SmolLM3 con temperatura cero y sin filtros ni razonamiento, la
   reducción OpenCL devuelve cuatro bytes por fila en lugar de 513 024.
   Se mantiene la proyección completa. `GENESYS_OPENCL_GREEDY=0` restaura
   la lectura de logits en CPU. Las gramáticas y el muestreo siguen en CPU.

Pasaron 820 comprobaciones del motor, 10 pruebas Python y 82 comprobaciones
de kernels Intel con `ihengine kernels --model "$modelo" --repeat 1`.
Las comparaciones de Q6_K, los lotes Q4_K y el máximo por fila dieron
error absoluto cero. SwiGLU intercalado dio 2,38 × 10⁻⁷ con tolerancia
10⁻⁴. Esto valida operaciones individuales. Queda pendiente comparar
secuencias completas, tiempos y paradas en condiciones semejantes.

```bash
python3 benchmark_quality.py --engine "$motor" --model "$modelo" \
  --backend opencl_gen9 --context 2048 --max-tokens 1024 --batch 256 \
  --threads 4 --warmup 1 --timeout 1200 --trace-token-ids \
  --opencl-pack-q6 --opencl-interleave-q4 --opencl-greedy
```

Para aislar variantes se puede anteponer `no-` a cada opción `opencl-*`.
Para ensayar el borrador se añade `--speculative-model "$borrador"`
y `--speculative-tokens 4`. Los informes incluyen SHA-256 de la respuesta,
los identificadores solicitados y las propuestas aceptadas y descartadas.

## Objetivo del 15 de diciembre de 2026

Generar más tokens por segundo en la Intel UHD Graphics 620 manteniendo
el GGUF, el contexto, la plantilla y la precisión de la caché KV. Medir
también el tiempo hasta el primer texto visible. Una respuesta que empieza
antes puede seguir generándose más despacio.

El [banco de calidad original](../benchmark_results/calidad-20261215-062531.md)
eligió SmolLM3-3B Q4_K_M con 84,9 puntos y cinco respuestas válidas. El
[JSON](../benchmark_results/calidad-20261215-062531.json) registra
`parameters.backend=auto` y `ready.backend=cpu` para este modelo. Los
6,64 tokens/s de ese informe miden la CPU. Para atribuir una mejora a
OpenCL hay que comparar dos ejecuciones en la misma GPU.

El proceso de Qt usa [la sesión de inference-engine](../qt/engine/ih_session.cpp).
En el equipo de prueba se cargó un GGUF de 1.915.306.528 bytes, con 36 capas,
dimensión 2048 y 16 cabezas de consulta que comparten cuatro cabezas KV.
La GPU tiene 24 unidades de cómputo y el controlador OpenCL NEO 24.35.030872.

## Qué se ha cambiado y por qué

De [Garlic LLM](https://github.com/leonardo-alegria/garlic-llm) se toma la
idea de aprovechar varias veces los datos que ya ha leído la GPU, como
hace al [agrupar la entrada](https://github.com/leonardo-alegria/garlic-llm/blob/bc84d9fb9973a6c2d0615a8796073c30ea66dbb2/shaders/prefill.h#L1-L18).
La adaptación conserva los pesos residentes, la caché en FP32 y el formato
GGUF. Este SmolLM3 carece de cabeza de predicción múltiple de tokens.

| Cambio | Trabajo que ahorra | Límite de aplicación |
|---|---|---|
| Dos filas Q4_K por subgrupo de ocho hilos | Se comparten la entrada y sus sumas. `gate`, `up` y SwiGLU se calculan juntos; Q, K y V cuando las tres son Q4_K, o Q y K cuando V es Q6_K. | Proyecciones compatibles, filas pares y columnas múltiplo de 256. |
| SwiGLU Q4_K de cuatro filas | Dos filas de salida (dos `gate` y dos `up`) reutilizan la misma activación decodificada. | Proyección Q4_K con al menos dos filas; las filas impares usan la ruta de dos filas. |
| Lecturas Q6_K en bloques | Se reúnen en registros las partes de cada peso. Los bloques de 210 bytes alternan la alineación cada dos posiciones. | Subgrupos de 16. Las lecturas de enteros respetan la [alineación de OpenCL](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroups.html). |
| Preparación por bloques de ocho tokens | Una llamada bidimensional agrupa los bloques completos. La última fracción se procesa aparte. | Proyecciones Q4_K y Q6_K con subgrupos. |
| Atención especializada | Se conserva el orden del cálculo causal. En la entrada cada subgrupo atiende un par (token, cabeza); en la salida cuatro subgrupos calculan ocho posiciones por barrera. | Cabezas de dimensión 128, subgrupos de 32 y caché lineal FP32. |
| Reutilización de prefijos | Al editar un mensaje se conserva el prefijo idéntico y se sobrescribe el resto de las claves y valores. | SmolLM3 denso con caché completa, sin paginación, estado recurrente ni sesiones por lotes. |
| Cola de OpenCL | El motor pide eventos solo al perfilar y los libera después de leer sus tiempos. | La cola en orden mantiene las dependencias de los kernels. |

El [motor en GPU](../qt/third_party/inference-engine/src/gpu_model.cpp)
selecciona los [kernels](../qt/third_party/inference-engine/kernels/gen9/llama_ops.cl)
según el modelo, los subgrupos y las extensiones anunciadas. Si falla la
compilación de las extensiones Intel, reintenta con el programa general.
El evento `ready` informa del dispositivo, `kv_type` y `smollm3_fast`.
La selección automática sigue eligiendo CPU para este modelo.

## Bitácora de pruebas

1. Se guardó el ejecutable que produjo el informe original y se verificó
   su SHA-256. Se descartó la primera comparación de velocidad por carga
   gráfica simultánea del escritorio. Las pruebas siguientes se hicieron
   de una en una, sin cambiar frecuencias ni la configuración del usuario.
2. Con ocho tokens de entrada y veinte de salida, la primera versión pasó
   de 5,77 a 7,37 tokens/s en `ihengine bench`. La segunda llegó a 7,78.
   Las tres devolvieron los mismos veinte identificadores. El primer token
   procede de la preparación, por lo que la herramienta divide veinte
   tokens por el tiempo de diecinueve pasos de generación.
3. La segunda versión completó las cinco preguntas con 84,6 puntos.
   Las medianas de velocidad y tiempo hasta el primer texto visible fueron
   de 6,00 tokens/s y 10,96 s. Se reutilizaron 104 tokens por pregunta.
   Esa medición intermedia no alternó ejecuciones ni binarios y no sustituye
   a la comparación final con el ejecutable que incluye la ruta QKV y la
   atención especializada, detallada en la sección de resultados.
4. El diagnóstico pasó 69 comprobaciones de operadores. Una traza de 196
   tokens de entrada y cinco de salida registró tiempos de las 2.826
   operaciones. Se usa el perfilado para localizar costes y se desactiva
   al medir velocidad. El reparto de tiempo de GPU durante los cuatro pasos
   de generación orientó las pruebas posteriores.

| Operación en la segunda versión | Tiempo de GPU durante la generación |
|---|---:|
| Proyecciones `gate` y `up` con SwiGLU | 39,2 % |
| Proyecciones Q6_K, incluida la salida al vocabulario | 27,9 % |
| Otras proyecciones Q4_K por pares | 15,9 % |
| Proyecciones Q, K y V | 9,8 % |
| Atención | 4,4 % |
| Resto | 2,8 % |

Durante la preparación, las multiplicaciones de bloques de ocho tokens
consumieron el 92,6 % del tiempo de GPU. Estas proporciones dependen de la
longitud de entrada y excluyen las esperas del proceso anfitrión.

### Experimentos y decisiones

- Se extendió la lectura por pares a Q, K y V cuando las tres matrices son
  Q4_K. Las capas con V en Q6_K mantienen la ruta anterior.
- Se probó reordenar las activaciones antes de cada multiplicación.
  En una proyección Q6_K de 11.008 columnas, la mediana de tres series
  pasó de 1,319 a 1,316 ms, sin contar la reordenación. Se descartó.
- Dividir la atención en dos kernels redujo el tiempo de GPU de 345 a
  302 microsegundos con 512 posiciones, pero lo elevó de 1.451 a 1.872
  con 2.048. Se mantuvo la atención en una sola llamada.
- Se interrumpió la comparación de extremo a extremo al medir un 70 % de
  uso de la GPU por otros procesos durante SQL. La repetición con la ventana
  minimizada registra el uso externo con los contadores de renderizado
  de DRM. Se conservan únicamente los agregados.
- Se probó leer dos filas Q6_K por subgrupo SG16. La comprobación numérica fue
  exacta (0 de diferencia), pero en cinco pares alternos con 8 tokens de
  entrada y 20 de salida la mediana bajó de 7,446 a 7,265 tokens/s (−2,4 %);
  las cinco parejas empeoraron. Se descartó.
- Se probó agrupar cuatro filas Q4_K en `run_matmul` para `wo` y `down`. Las
  salidas fueron exactas, pero la mediana de cinco pares con 40 tokens de
  salida cayó de 6,932 a 6,341 tokens/s (−8,5 %), con empeoramiento en las
  cinco parejas. Se descartó.
- Se mantuvo el SwiGLU Q4_K de cuatro filas: con 40 tokens de salida, cinco
  pares alternos dieron 6,774 → 6,958 tokens/s (+2,7 %), con mejora en todas
  las parejas y diferencia máxima 2,38 × 10⁻⁷ frente a la referencia.
- Se probó ampliar la atención decode a 32 posiciones por barrera
  (`attention_decode_f32_128_t32`). La comprobación numérica fue exacta (0 de
  diferencia), pero en cinco pares con 256 tokens de entrada y 48 de salida la
  mediana de decodificación pasó de 7,298 a 7,370 s (+1,0 % de tiempo) y el
  prefill no cambió. Se descartó.
- Se extendió la atención especializada a secuencias de hasta 128 tokens, que
  antes usaban `attention_fused_f32`. En cinco pares con 8 de entrada y 40 de
  salida, la decodificación pasó de 6,948 a 7,000 tokens/s (+0,75 %) y el
  prefill de 0,408 a 0,404 s; los 40 identificadores fueron idénticos.
  `IH_OPENCL_ATTN_LOW=0` conserva la ruta anterior como control.
- En las 18 capas con V en Q6_K se separaron Q/K por pares Q4_K y V por el
  kernel de bloques Q6_K. La pared mejoró +1,2 % en la mediana de cinco pares
  (cuatro mejoraron), mientras que el perfilado de un token atribuyó a esas
  18 capas 7,05 ms de GPU en la ruta anterior frente a 5,21 ms en la nueva
  (3,88 ms de Q/K por pares más 1,33 ms del bloque Q6_K para V). El control
  combinado de los dos cambios conservados dio +3,83 % en cinco pares (todas
  mejoraron). El perfilado sirve para atribuir el coste; la velocidad se mide
  con los pares sin perfilado.
- Todas las muestras de los experimentos aceptados y descartados, con sus
  huellas, están en
  [experimentos de kernels](evidencias/smollm3-opencl-2026-12-15-experimentos.jsonl).
  Los controles de las dos rutas finales son `IH_OPENCL_QKV_SPLIT=0` y
  `IH_OPENCL_SWIGLU_QUAD=0` en el mismo ejecutable.

## Resultados de la campaña

### Comparación completa en OpenCL

Se ejecutaron las cinco preguntas del banco con un máximo de 512 tokens y el
mismo GGUF. La [evidencia de la campaña](evidencias/smollm3-opencl-2026-12-15.json)
conserva los recuentos, tiempos, calificación, huellas de las respuestas y
el origen de cada archivo. El ejecutable original y el optimizado usaron la
misma GPU, el mismo controlador y la misma carga de trabajo. El optimizado
informó `ready.smollm3_fast=true`.

| Medida mediana | Motor original | Motor optimizado | Cambio |
|---|---:|---:|---:|
| Calidad media | 84,6 | 84,6 | igual |
| Casos válidos | 5/5 | 5/5 | igual |
| Tokens generados en total | 2 088 | 2 088 | igual |
| Tokens reutilizados por pregunta | 0 | 104 | — |
| Preparación de la entrada (s) | 18,047 | 11,668 | −35,4 % |
| Primer texto visible (s) | 18,052 | 11,674 | −35,3 % |
| Generación (s) | 117,913 | 82,699 | −29,9 % |
| Decodificación (tokens/s) | 4,20 | 6,19 | +47,4 % |
| Tiempo total (s) | 135,815 | 92,708 | −31,7 % |

Las cinco respuestas visibles tuvieron la misma huella SHA-256 en las dos
series y las cinco pasaron la calificación con la misma puntuación. El motor
original no reutilizó prefijos en OpenCL; el optimizado recuperó 104 tokens
comunes en cada pregunta. La preparación de la entrada incluye el cálculo de
los tokens nuevos y, por tanto, la mejora de esa fila combina el ahorro de la
caché con la aceleración de los kernels. La prueba de la sección siguiente
aísla el efecto de los kernels sobre el mismo binario.

### Comparación corta de kernels

Se alternaron diez ejecuciones de `ihengine bench` en cinco pares, con
`IH_OPENCL_SMOLLM3=0` para los kernels anteriores y `1` para los optimizados.
Las dos rutas compartieron binario, gestión de eventos, reutilización de
prefijos, entrada de 8 tokens y salida de 20 tokens. Generaron los mismos 20
identificadores.

| Medida mediana | Kernels anteriores | Kernels optimizados | Cambio |
|---|---:|---:|---:|
| Tokens/s (20 entre la mediana de decodificación) | 5,256 | 7,294 | +38,8 % |
| Pasos/s (19 pasos posteriores al primero) | 4,993 | 6,930 | +38,8 % |

El uso externo de GPU registrado por los contadores de DRM fue de 4,1–4,3 %
durante los pares. La comparación no aisló la frecuencia de la GPU ni la carga
del escritorio; por eso se publican las diez muestras y se alterna el orden.

### Validaciones

- El diagnóstico de operadores pasó **73 de 73** comprobaciones. Las nuevas
  comprobaciones comparan `matvec_q4k_pair_sg8`, `qkv_q4k_pair_sg8`,
  `qk_q4k_pair_sg8`, `swiglu_q4k_pair_sg8` y `swiglu_q4k_quad_sg8`,
  `matvec_q6k_block_sg16` con 2048 y 1792 columnas, la atención especializada
  de 128 canales con 1 y 5 tokens, y el bloque bidimensional de 16 tokens.
  Las diferencias máximas fueron 0 o del orden de 10⁻⁵ en las rutas Q6_K y
  de 10⁻⁷ en SwiGLU.
- La edición de un turno con SmolLM3 en OpenCL reutilizó 167 de 179 tokens y
  devolvió la misma respuesta que una sesión limpia. La preparación pasó de
  9,465 s en limpio a 0,764 s con el prefijo conservado.
- La política automática no cambió: un modelo denso (SmolLM3) sigue
  seleccionando CPU en `auto`, LFM2 selecciona OpenCL y la selección explícita
  de OpenCL funciona. Antes de modificar esa política falta medir sesiones
  largas frente a CPU en el mismo equipo con carga gráfica comparable.
- CTest terminó 33 entradas sin fallos y las pruebas del banco de calidad
  pasaron. La campaña de CPU del [SDD maestro](SDD-MAESTRO.md) se documenta
  aparte; ninguna cifra de esta sección mide CPU.

La comparación completa con el índice tiene una sola serie por ejecutable.
Los cinco pares cubren la ruta de kernels del mismo binario, no todo el chat.
Falta ampliar la serie larga y evaluar la calidad con material documental
pertinente antes de dar por estable la mejora.

## Reproducir la medición

En la raíz del repositorio, con Qt, CMake, un controlador Intel OpenCL
y el mismo archivo de pesos, se puede preparar el motor así.

```bash
build=.build/qt-genesys
modelo="$HOME/.local/share/genesys-da/models/smollm3-3b.gguf"
motor="$build/engine/genesys-da-inference-engine"
cli="$build/engine/ihengine/ihengine"
cmake -S qt -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --parallel 4 --target genesys-da-inference-engine ihengine ihengine_tests
"$cli" kernels --model "$modelo" --repeat 1
python3 qt/tests/rewind_equivalence.py "$motor" "$modelo" --backend opencl_gen9
```

Para arrancar la aplicación con ese directorio de compilación, ejecutar
`GENESYS_QT_BUILD="$build" ./iniciar.sh`. Seleccionar
**Motor → Dispositivo → OpenCL (GPU Intel)** con el motor `inference-engine`.
Para medir desde la terminal, usar el
[banco de calidad](../benchmark_quality.py) con el dispositivo explícito.

```bash
opciones=(--engine "$motor" --model "$modelo" --backend opencl_gen9
          --context 2048 --batch 256 --threads 4 --max-tokens 512 --warmup 1)
python3 benchmark_quality.py "${opciones[@]}" --smollm3-opencl-reference --output-dir "$build/referencia"
python3 benchmark_quality.py "${opciones[@]}" --output-dir "$build/optimizado"
```

El control `--smollm3-opencl-reference` selecciona los kernels anteriores
en el mismo motor. Ambas ejecuciones comparten la gestión de eventos y
la reutilización de prefijos. Para medir también esos dos cambios se necesita
el ejecutable original. Verificar `ready.backend`, `ready.device` y
`ready.smollm3_fast` en los JSON antes de comparar. Separar carga en frío,
preparación de la entrada, generación y tiempo completo de respuesta.

### Comparación corta de kernels

Alternar el orden reduce el efecto de la temperatura y de la frecuencia
de la GPU. El valor cero selecciona la referencia y el uno activa las
optimizaciones disponibles. Cada llamada escribe su propia evidencia.

```bash
for i in 1 2 3 4 5; do
    orden=(0 1)
    if (( i % 2 == 0 )); then orden=(1 0); fi
    for modo in "${orden[@]}"; do
        IH_OPENCL_SMOLLM3="$modo" "$cli" bench --model "$modelo" \
            --backend opencl_gen9 --context 2048 --decode-variant sg \
            --pp 8 --tg 20 --repeat 1 --no-hash \
            --prompt 'En una ciudad con muchas calles, el viento del mar se' \
            --output "$build/par-$i-$modo.json"
    done
done
```

Comprobar la igualdad de `bench.generated_tokens` y la selección en
`backend.smollm3_fast`. Para aislar los pasos posteriores al primer token,
dividir 19 por `bench.decode_median_seconds` y tomar la mediana de los
cinco valores de cada modo.
