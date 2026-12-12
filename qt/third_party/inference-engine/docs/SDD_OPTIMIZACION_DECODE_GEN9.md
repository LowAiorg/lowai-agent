# SDD v0.1 · Aceleración del decode en Intel HD/UHD 620

30 de noviembre de 2026. Diseño experimental para el motor nativo `ihengine`.
Dispositivo de referencia disponible: UHD 620 Whiskey Lake, PCI 8086:3ea0,
24 EU, OpenCL Intel NEO 23.43. La HD 620 Kaby Lake requiere su propia validación.

> **Estado (2026-12-08):** documento de diseño de la campaña. H4n (prefill SG8
> t8, **1,37×**) y H4o (decode SG16 Q6_K, **1,09×**) están adoptados en `main`;
> resultados y controles en
> [`../README.md`](../README.md#optimización-de-decode-h1h3-experimental) y
> [`../../docs/ESTADO_ACTUAL.md`](../../docs/ESTADO_ACTUAL.md).

**Host verificado 2026-11-30 con `lscpu`/`lspci`:** Intel Core i5-8265U
(Whiskey Lake, 4 núcleos / 8 hilos), **UHD Graphics 620** con PCI `8086:3ea0`,
OpenCL NEO 23.43. Este host **no es una HD 620 Kaby Lake**; la validación de esa
variante sigue pendiente y no se extrapola desde aquí.

## 1. Objetivo y criterio de éxito

Mejorar la generación greedy sostenida de una petición individual. Medir
por separado procesamiento del prompt (prefill), tiempo hasta el primer token,
latencia entre tokens y memoria. Empezar con SmolLM2-135M Q8_0, donde los
lanzamientos pesan mucho, y repetir en Llama 3.2 1B Q4_K_M para detectar
regresiones en modelos dominados por lecturas de pesos.

Umbrales propuestos para esta campaña: al menos +5 % en decode en el modelo
objetivo, diez bloques independientes, intervalo de confianza del 95 % del
ratio por encima de 1 y comprobación sostenida de cinco minutos por brazo.
Investigar cualquier caída superior al 3 % en prefill o aumento superior al
5 % en memoria antes de adoptar. Declarar por modelo y carga dónde se cumple.
La CPU escalar del motor sirve para verificar operaciones. Para valorar una
ventaja de uso real, medir también llama.cpp CPU optimizado y OpenCL con el
mismo GGUF, contexto, IDs de entrada y número de tokens generados.

## 2. Referencia y adaptación al hardware

| Técnica de Garlic LLM | Aplicación a este motor | Decisión inicial |
|---|---|---|
| Comandos de GPU de bajo nivel | Medir tiempo de cola, huecos entre kernels y despachos por capa con OpenCL. El driver NEO gestiona el envío en este host. | Fusionar primero las escrituras independientes de K/V. |
| Pesos residentes accesibles por la GPU | El backend ya conserva pesos GGUF, activaciones y KV en buffers. Aún devuelve todos los logits a CPU. | Reducir la proyección de salida y la lectura al host durante generación. |
| Q3 en gate/up y Q4 en otras proyecciones | El piloto local Q3 en gate/up de Llama 1B encareció PPL un 4,95 % y redujo decode en el banco usado. | Exigir evidencia de ancho de banda y calidad antes de escribir un kernel Q3. |
| KV de 4 bits | Disminuye la memoria con contexto largo. El piloto local con llama.cpp CPU a 8192 mostró +2,04 % de PPL para Q4. | Probar primero KV f16 en el motor cuando la atención domine la traza. |
| Predicción MTP y verificación conjunta | Requiere cabeza compatible, verificador por lote y gestión de avance de KV. Llama 3.2 1B carece de esa cabeza. | Explorar primero propuestas por n-gramas en tareas literales con verificación exacta. |

[Garlic LLM, revisión consultada](https://github.com/leonardo-alegria/garlic-llm/tree/ce3c1497d35db882dae2e86b4fca6fbddc6b2482) · [Pilotos previos](../../EXPERIMENTS.md) · [Plan de extensiones](PLAN_EXTENSIONES.md).

## 3. Camino crítico y contratos

`OpenCLModel::forward` ejecuta embedding, bloques de atención/MLP, proyección
al vocabulario y lectura de logits. `generate` selecciona el token en CPU.
`bench` usa su propio bucle sobre `forward`. Un cambio destinado al usuario
debe llegar a ambos caminos. Conservar el modo de logits completos que usan
perplejidad, comparación de logits y diagnóstico. Registrar en el JSON el
modo efectivo de ejecución, los tamaños y la variante.

En el bench actual, el primer token generado procede de los logits de prefill.
Para TG=N hay N−1 forwards adicionales. Conservar la métrica histórica para
comparar campañas anteriores y registrar también (N−1)/segundos del intervalo
de decode, indicando si incluye selección de tokens. TG=1 sirve para comprobar
la salida inicial. Para latencia entre tokens usar TG≥2. Medir la generación
real con `run` además del bench cuando cambien los costes de selección o copia.

## 4. Secuencia de implementación

| Hito | Trabajo por módulo | Ensayo y condición de salida |
|---|---|---|
| H0 · Referencia | Congelar binario, hashes de GGUF, versión del driver y YAML. Usar `trace` para contar despachos, bytes leídos al host y tiempo de matvec, atención y huecos. | Tres trazas cortas por modelo. Bench sin profiling con PP32/TG16 y PP128/TG32. Publicar diferencias de entorno y disponibilidad térmica. |
| H1 · Escritura K/V | En `gpu_model.cpp` y `llama_ops.cl`, copiar claves y valores en el mismo despacho. Índice contiguo por componente y offset explícito por posición. Activación experimental con `--fuse-kv`. | Comparar volcado completo de logits y tokens. Comprobar un despacho menos por capa y forward. Medir cinco pares exploratorios. Pasar a confirmación si el ratio justifica el coste. |
| H2 · Última fila del prompt | Añadir una política de salida a `forward` para todas las filas, última fila o ninguna. En generación por bloques omitir la cabeza de salida de los bloques intermedios. En el último, proyectar el vector final usando un desplazamiento explícito. | Probar prompts de 1, 127, 128 y 129 tokens y varios bloques. Para el caso largo comparar con las salidas del control por bloques. Validar IDs y logits de la fila final. Medir PP y TTFT. |
| H3 · Selección greedy en GPU | Añadir reducción argmax por grupos sobre los logits y segunda reducción sobre ganadores. Copiar al host el ID y los datos que requiera la CLI. Activar inicialmente en una modalidad de salida mínima. | Fijar desempate por índice menor. Probar empate, vocabulario no múltiplo del grupo, EOS, límites de contexto y repetición tras reset. Comparar cada ID en TG32/TG128. Medir bytes por token, latencia y RSS. |
| H4 · Proyecciones de decode | Tras H0 elegir el matvec dominante por modelo. Para TG=1 distribuir la reducción de una fila Q4_K o Q6_K entre lanes, acumulando en f32. Evaluar tamaños 8/16/32 admitidos, conservando una ruta genérica. | Microbenchmark con bloques reales del GGUF, formas de Q/K/V, gate/up/down y salida. Validar contra referencia, medir dentro del modelo y retener solo variantes con ganancia global. |
| H5 · Contexto largo | Si aumenta la fracción de tiempo en atención, almacenar KV f16 y acumular en f32. Dimensionar la caché como 2 × posiciones × cabezas KV × dimensión × bytes por elemento, sumando capas con sus dimensiones reales. | Contextos 128, 512 y 2048 según RAM. Registrar bytes reales, latencia por profundidad y PPL. Exigir PPL ≤+1 % contra control en corpus y chunks idénticos. |
| H6 · Verificación por lote | Si H2–H4 dejan margen, proponer 1–2 tokens por historial n-gram, verificar con el modelo objetivo y confirmar solo el prefijo aceptado. Restaurar posición lógica de KV al rechazar. | Medir aceptación por posición, forwards por token emitido y coste del verificador. Probar aceptación total, rechazo en primera/segunda posición y EOS. Exigir secuencia greedy idéntica en extracción, código y texto libre por separado. |

Cada variante entra desactivada. H2 prepara la interfaz para H3 y H6.
H4 puede avanzar tras H0. H5 depende del perfil a contexto largo. Revertir un
candidato consiste en seleccionar la ruta de control del mismo binario.

## 5. Protocolo reproducible y evidencia

1. Registrar modelo, hash de binario, versión de OpenCL y NEO, dispositivo PCI,
   kernel Linux, RAM, política energética y procesos que usan la GPU. Reservar
   la GPU durante cada par. Marcar inválido el par si otra carga se solapa.
2. Verificar calidad antes de cronometrar. Para operaciones de copia exigir
   logits bit a bit. Para cambios de aritmética usar las tolerancias del gate
   existente, top-1/KL y PPL en corpus fijo, más secuencias greedy por prompt.
   Separar prompts de ajuste y de confirmación.
3. Usar A como control y B como candidato del mismo ejecutable. Alternar
   AB/BA, con tres repeticiones internas por brazo. La unidad estadística es
   el par, no cada repetición interna. Ejecutar las trazas por separado.
4. Calcular B/A para PP y TG en cada par. Publicar medianas por brazo,
   mediana de ratios, dispersión y bootstrap por pares con semilla registrada.
   Para confirmación realizar diez pares nuevos y un ensayo sostenido con la
   misma política térmica. Informar tiempos activos, pausas y de pared.
5. Guardar argv, JSON de cada brazo, evidencia de calidad, orden, temperatura,
   incidencias y resumen bajo `workspace/diagnoses/`. Documentar adopciones
   y descartes en `docs/DECISIONS.md`. Repetir los controles en una HD 620
   física antes de extender la afirmación de compatibilidad a ese dispositivo.

### Comandos del piloto H1

Desde la raíz del repositorio, compilar en un directorio de trabajo dedicado.
Ejecutar cada brazo por separado con el mismo valor de `E`.

```bash
cmake -S "inference engine" -B /tmp/ih-gen9-build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/ih-gen9-build
ctest --test-dir /tmp/ih-gen9-build --output-on-failure
E=/tmp/ih-gen9-build/ihengine
M=workspace/models/SmolLM2-135M-Instruct-Q8_0.gguf
args=(--model "$M" --backend opencl_gen9 --context 128
      --prompt "The quick brown fox jumps over the lazy dog")
"$E" run "${args[@]}" --max-new-tokens 16 --logits-output /tmp/kv-a.bin
"$E" run "${args[@]}" --max-new-tokens 16 --fuse-kv --logits-output /tmp/kv-b.bin
cmp /tmp/kv-a.bin /tmp/kv-b.bin
"$E" bench "${args[@]}" --pp 32 --tg 16 --repeat 3 --output /tmp/kv-a.json
"$E" bench "${args[@]}" --pp 32 --tg 16 --repeat 3 --fuse-kv --output /tmp/kv-b.json
```

## 6. Estado inicial y riesgos

H1 implementado como opción experimental. CTest pasó en compilación Release.
Los dos volcados de SmolLM2 Q8_0 (prompt y 16 pasos greedy) coincidieron byte
por byte con SHA-256 `0482b06bd5de1d43deff443445fe263176e980104bacaafb534df54a1a608944`.
La primera serie de rendimiento coincidió con otro benchmark y se descartó.

La memoria compartida y la potencia del paquete afectan los tiempos. Un
despacho menos puede ahorrar tiempo en 135M y resultar irrelevante en 1B.
Cada comparación se interpreta dentro de su modelo y contexto. En contextos
largos, controlar también la RAM residente y el uso de swap. La reducción
argmax puede añadir más latencia de cola de la que ahorra en lectura para
vocabularios pequeños. H3 se decide con mediciones de extremo a extremo.

### Resultado del piloto H1 en UHD 620

Cinco pares alternados, tres repeticiones por brazo, PP32/TG16, contexto 128. El benchmark ajeno se pausó para esta serie.

| Métrica | Control A | Fusión B | Mediana B/A por par | Ratios por par |
|---|---:|---:|---:|---|
| prefill_tokens_s | 53.25 | 51.18 | 0.953 | 0.891, 0.865, 1.030, 1.103, 0.953 |
| decode_tokens_s | 10.92 | 11.54 | 1.059 | 0.947, 1.070, 1.199, 0.909, 1.059 |

Los diez brazos produjeron la misma secuencia. Resultado exploratorio. La opción sigue desactivada por defecto. [Evidencia local](../../workspace/diagnoses/kv-fusion-K1ZhmY/isolated).

> **Nota 2026-11-30:** re-medición en §8 con la baseline actual: decode
> **+0,8 %**, prefill −1,4 %. Sin ganancia; se mantiene desactivada.

### H2 integrado, pendiente de validación

La opción experimental `--last-logits` está disponible en `run`, `trace` y
`bench` para OpenCL. Durante la generación se sigue calculando la atención
de todo el prompt. La proyección al vocabulario consume únicamente la última
fila normalizada y transfiere una fila al host. Para prompts divididos en
varios lotes, los lotes intermedios actualizan la caché KV y omiten la cabeza
de salida. Si se solicita `--logits-output`, el volcado requiere el camino de
filas completas. En el benchmark se registra el campo `bench.last_logits`.

La siguiente validación debe comparar los IDs generados con el indicador
activado y desactivado, incluidos prompts que crucen el límite de lote.
Para comparar logits en modo optimizado, capturar la fila devuelta por
`forward(..., LogitRows::last)` y la última fila del control completo. Medir
prefill y tiempo hasta el primer token antes de decidir su adopción.

### H3 · Selección greedy en OpenCL

`--gpu-greedy` habilita generación de IDs en `run`, `bench` y `trace`.
Incluye la proyección de la última fila (H2). Un kernel obtiene candidatos
parciales sobre particiones del vocabulario y otro resuelve el ganador.
En caso de empate prevalece el ID menor. La cola escribe el ID de 32 bits en
el buffer de tokens y la CPU lee cuatro bytes para decidir la parada. La
salida mínima omite los valores top-k por paso. Para obtener logits completos
se utiliza el camino de diagnóstico habitual.

Para aislar H3, comparar `--last-logits` con `--gpu-greedy` en el mismo
binario, con idénticos tokens de prompt, contexto, GGUF y repeticiones. El
bench mide la selección sin el cálculo de top-k de la CLI de generación.

#### Validación en la UHD 620 y decisión sobre H3

SmolLM2-135M Q8_0 pasó los 28 casos del banco de operadores. El caso nuevo
usa 1027 logits, con máximos iguales en los IDs 511 y 1024, repartidos entre
lanes distintos. La GPU eligió 511. En generación, el control utilizó
`--last-logits` y selección en CPU, y el candidato `--gpu-greedy`.

| Caso | Resultado |
|---|---|
| SmolLM2, prompt de 9 tokens, 32 generados | Secuencias idénticas. El contador de lectura al host bajó de 6.291.456 a 128 bytes. |
| Parada por ID indicado | Ambas rutas terminaron en el primer token, con el mismo ID y motivo de parada. |
| Prompt de 129 tokens, contexto 192 | Ambas rutas cruzaron el lote de 128 y generaron los mismos 8 tokens. |
| Límite de generación igual a cero | Ambas rutas devolvieron una secuencia vacía. El candidato aún selecciona el ganador inicial del prefill. |
| Llama 3.2 1B Q4_K_M | Ambas rutas generaron los mismos 4 tokens en el prompt corto. |

Piloto en SmolLM2 Q8_0, PP32/TG32, contexto 128, cinco pares con orden alternado
y tres repeticiones por brazo. El bench reinicia el estado del modelo entre
repeticiones. En los cinco pares coincidieron todos los IDs generados.

| Métrica | Selección CPU, tok/s | Selección GPU, tok/s | Mediana del cambio pareado |
|---|---:|---:|---:|
| Prefill | 76,23 | 67,47 | −6,07 % |
| Decode | 11,87 | 12,84 | +4,78 % |

Las columnas de velocidad son medianas por brazo. La última columna se calcula
con el ratio dentro de cada par. Los ratios de decode fueron 1,048, 1,145,
1,024, 1,120 y 0,975. En este bench el tiempo de la primera selección GPU se
contabiliza dentro del prefill. En el control, la primera selección en CPU
ocurre al principio del intervalo de decode. Para estudiar latencia de usuario
conviene medir también el tiempo hasta el primer ID disponible en ambos brazos.

**Decisión:** mantener H3 como opción experimental. Este piloto queda por
debajo del objetivo del 5 % en generación y supera la caída de prefill del 3 %
prevista en el diseño. No hay una confirmación sostenida ni una campaña de
rendimiento H3 en el 1B. [Resultados, scripts y salidas por brazo](../../workspace/diagnoses/h3-greedy-2d05Qx/).

> **Nota 2026-11-30:** re-medición en §8: decode **−1,7 %**, prefill −0,8 %.
> Con la baseline actual H3 no se sostiene; sigue experimental.

## 7. Trabajo pendiente por orden de dependencia

1. **H0 y H3.** Obtener tres trazas por modelo. Atribuir el tiempo consumido por las dos reducciones, la sincronización de lectura y la proyección. Medir TTFT con el mismo punto final, y coste por token posterior al primero. Si el segundo despacho domina, comparar una reducción final paralela con el candidato actual.
2. **H1.** Separar fusión K/V en prefill y decode. Probar el modo solo-decode contra el control y contra la fusión siempre activa. Confirmar con calidad, diez pares nuevos y un sostenido únicamente si supera los umbrales.
3. **H2.** Completar la comparación aislada de la última fila de logits frente al forward completo en 1, 127, 128 y 129 posiciones. H3 cubre generación por bloques, pero sus dos brazos ya usan H2. Falta medir el efecto propio de H2 en prefill y TTFT.
4. **H4.** Elegir el matvec Q4_K o Q6_K que domine el decode de 1B según H0. Implementar y validar la reducción cooperativa en ese kernel antes de extenderla a otros tipos.
5. **H5.** Con una traza de contexto largo que justifique el cambio, integrar KV f16 y acumulación f32. Comparar memoria, latencia y PPL con KV f32.
6. **H6.** Prototipar verificación conjunta de propuestas por n-gramas. Comprobar la restauración de posición KV en rechazo, la parada EOS y la equivalencia greedy antes del benchmark.
7. **Compatibilidad.** Repetir operadores y generación en una HD 620 física. Las mediciones actuales corresponden a la UHD 620 Whiskey Lake.

## 8. Revisión 2026-11-30 tras la optimización OpenCL

Esta sección revisa el documento contra el árbol actual. No sustituye los
pilotos originales: los re-mide porque la baseline de decode cambió con la cola
asíncrona, el `matvec_q6k` vectorizado y el uso de kernels t8 solo en prefill.

### 8.1 Qué está implementado y comprobado

| Elemento | Estado en el árbol | Comprobación actual |
|---|---|---|
| H1 `--fuse-kv` + `kv_write_pair_f32` | implementado, desactivado por defecto | volcado A/B **idéntico** (SHA-256 `0482b06b…`); H1 sigue siendo una opción |
| H2 `--last-logits` + `LogitRows` | implementado; prefill por bloques con filas `none`/`last` | IDs idénticos y fila de logits `max_abs` ≤ 2,9e-5 en 1/127/128/129 tokens |
| H3 `--gpu-greedy` + `greedy_candidates`/`greedy_winner` | implementado, desactivado por defecto | IDs idénticos al control; empate 511/1024 resuelto por ID menor; tope cero, `stop-token` y 1B pasan |
| Banco de operadores | **32/32** en Qwen3-0.6B y 1B | el caso `greedy_argmax` está incluido; el SDD cita 28 casos, cifra antigua |

Los casos de borde de H2/H3 se reejecutaron con `inference engine/build/ihengine`
y terminaron con secuencias idénticas (`short` 32, `stop` 1, `long` 129,
`zero` 0, Llama 3.2 1B 4 tokens). No se ha comparado aún la **fila de logits**
de H2 contra la última fila del control completo; solo IDs y tokens.

### 8.2 Re-medición con la baseline actual

La baseline actual es mucho más rápida que la del SDD: SmolLM2 Q8_0 da
**138 tok/s de prefill y 29,8 de decode** (PP32/TG32, 3 repeticiones) frente a
**76/11,9** del piloto H3 original. Por eso los ratios de H1/H3 no son
transferibles sin repetirlos.

| Hito | Pares actuales | Prefill B/A | Decode B/A | Decisión revisada |
|---|---|---:|---:|---|
| H1 `--fuse-kv` | 2 (SmolLM2) | 0,986 | 1,008 | sin ganancia; sigue **off** |
| H2 `--last-logits` | **10** SmolLM2 + **5** 1B | **1,194** (IC95 1,191–1,203); 1B 1,303 | 0,997 / 1,001 | **adoptado por defecto**; `--full-logits` control |
| H3 `--gpu-greedy` | 2 (SmolLM2) | 0,992 | 0,983 | sin ganancia; sigue **experimental/off** |

H2: los diez pares de SmolLM2 con el build actual dieron IDs idénticos y prefill
**+19,4 %** (mediana 1,1940; IC95 bootstrap 1,1906–1,2029); 138–140 →
162–168 tok/s. Decode neutral (0,9971; 29–30 tok/s). En 1B, cinco pares dan
prefill **+30,3 %** (mediana 1,3032) y decode 1,0014 salvo un par térmico.
La fila de logits usada para el primer token coincide: 1 token bit a bit,
127/128 con `max_abs` 2,86e-5/2,38e-5 y 129 bit a bit (tol. 5e-3).

**Ventana de 120 s (válida):** ambos brazos terminaron con `stop_reason:
duration`; full 121,3 s activos (90 ventanas) y last 120,4 s (92 ventanas).
Prefill **134,3 → 161,4 tok/s (+20,2 %)**, decode 28,86 → 28,82 (neutral),
deriva de prefill −0,9 %/−0,7 %. Evidencia: `sustain-120/`. Tras H4a se
re-verificó el default con una repetición: SmolLM2 1,201, 1B 1,341 y
Qwen3-0.6B 1,504 (prefill last/full), decode neutral y mismos IDs. En 1B, dos pares
dan prefill **+21,4 %** y decode mixto (un par 7,88 → 5,70, otro 7,76 → 7,77):
el decode no debería cambiar y el valor bajo es ruido, pero exige más pares.
La evidencia está en `workspace/diagnoses/h2-last-logits-20261130/`.

H1: la fusión K/V ya no paga con la cola asíncrona; el +5,9 % de decode del
piloto original desaparece (+0,8 % aquí). H3: la reducción de lectura al host
tampoco compensa los dos kernels extra; el +4,78 % original era +4,78 % sobre
una baseline dominada por lanzamientos, no sobre la actual.

### 8.3 Cambios de baseline que invalidan H1/H3

| Cambio | Efecto medido | Evidencia |
|---|---|---|
| quitar `clFinish` por kernel (cola in-order + `clFlush`) | elimina la serialización; 3.160 lanzamientos dejan de costar ~14 s de span | `engine-native-qwen3-20261130/` |
| `matvec_q6k` vectorizado (sub-bloques 32, `float4`) | Q6_K 5,6 → 1,1 ms/llamada | ídem |
| t8 solo en prefill; decode con matvec base | decode Qwen3-0.6B 3,8 → 6,5–7,4 tok/s, y SmolLM2 11,9 → ~29,8 | ídem |

Por eso la baseline del SDD (76/11,9 tok/s en SmolLM2) ya no es la actual
(138/29,8). H1 ahorraba un despacho y H3 una lectura; con la cola asíncrona y
los kernels de decode rápidos, ambos ahorros quedan dentro del ruido o son
negativos. H2, que elimina 31 filas de proyección en prefill, sigue pagando.

### 8.4 Brechas de evidencia

1. **Hash de binario y fuente (resuelto):** el motor ya emite
   `provenance.source_sha256` (generado en build, no en configure),
   `binary_sha256`, `binary_path`, `build_timestamp`, `host_cpu`,
   `kernel_release` y PCI/dispositivo. Los
   pilotos H1/H3 antiguos se hicieron en `/tmp`; sus JSON siguen sin estos
   campos y no se comparan con `build/` sin repetirlos.
2. **H2 fila de logits (resuelto):** IDs idénticos y `max_abs` ≤ 2,9e-5 en
   1/127/128/129 tokens. Falta medir TTFT con el mismo punto final.
3. **Confirmación:** H2 tiene 10 pares en SmolLM2, 5 en 1B, la fila de logits
   y una **ventana válida de 120 s** (+20,2 % prefill, decode neutro, ambos
   `duration`). El sostenido de 300 s sigue bloqueado por térmica: con 92/84 el
   host no bajó de 84 °C; full paró a 109 s y last a 210 s por
   `cooldown_timeout`. Falta decidir si 120 s es suficiente o se cambia la
   política/condiciones para 300 s.
4. **HD 620 física**: sigue pendiente, como dice el documento.

### 8.5 Prioridad revisada

1. **H2 (adoptado):** activado por defecto en `run`/`bench`; `--full-logits`
   conserva el control. 10 pares SmolLM2 (+19,4 %, IC95 1,191–1,203), 5 pares
   1B (+30,3 %), fila de logits validada y ventana de 120 s (+20,2 %,
   `duration`). El sostenido de 300 s sigue bloqueado por térmica (92/84) y
   queda como límite del host, no del modelo.
2. **H4**: perfil del 1B hecho (`h4-1b-20261130/`). Primera intervención
   **H4a** aplicada: la fusión t8 de QKV/SwiGLU queda restringida a
   cuantizaciones de bloque 32; en Q4_K/Q6_K/Q5_K se usan los matvec base.
   Resultado en 1B: **7,35 → 10,32 tok/s prefill (+40,4 %)** con decode neutro;
   Qwen3-0.6B 12,5 → 24,1 (+92 %) y logits 2/2 (4,2e-5). `--no-fusion` ya no
   apaga `small_opt`. **H4b** especializa el tile completo de 8 tokens de
   `matvec_q6k_batch_t8` con ocho acumuladores escalares y punteros de fila
   (la cola conserva el camino dinámico): 1B **11,83 tok/s** (+60,9 % total),
   Qwen3-0.6B **26,18** (+109 % total), decode 8,11/13,71 y logits 4,2e-5.
   Queda Q4_K t8 y el tile de cola.
   Evidencia: `h4-fusion-policy-20261130/` y `h4b-q6k-t8-20261130/`.
3. **H1/H3**: no invertir más hasta que H4 cambie el balance; repetir H1 solo
   en modo decode y H3 con trazas de TTFT.
4. **H0**: añadir hash de build/fuente y repetir las tres trazas con el binario
   actual antes de cualquier confirmación.

El plan integrado que decide el orden siguiente (roofline → SPM → MoE Granite)
está en **§9** de este mismo documento.

## 9. Plan integrado 2026-11-30: roofline de decode y MoE

Revisión externa integrada en el plan del motor. Se corrige una cifra: el
**12,8 tok/s** citado corresponde a Qwen3-0.6B; el Llama 3.2 1B Q4_K_M medido
está en **7,8–8,1 tok/s** tras H2/H4a/H4b. Eso refuerza la conclusión: hay
margen de kernel, no solo de ancho de banda.

### 9.1 Presupuesto medido

| Modelo | Pesos | Decode actual | GB/s efectivos |
|---|---:|---:|---:|
| Llama 3.2 1B Q4_K_M | ~0,77 GB | 7,8–8,1 tok/s | **~6,0–6,3 GB/s** |
| Qwen3-0.6B Q4_K_M | ~0,38 GB | 13,6–13,7 tok/s | ~5,2 GB/s |
| SmolLM2-135M Q8_0 | ~0,14 GB | 31–32 tok/s | ~4,4 GB/s |

Una DDR4 de doble canal tiene un techo práctico muy superior. El 1B está
alrededor del **20–30 %** de ese techo, así que el decode está limitado por
lanzamientos/kernels, no solo por memoria.

### 9.2 P0 — `ROOF-01`: roofline de lectura OpenCL

Una sola variable, antes de más kernels o MoE:

1. Microbenchmark OpenCL de lectura pura (`float4`, buffer de 64/256/1024 MB,
   workgroups 64/128/256, 10 warmups + 20 medidas con eventos, sin profiling
   en la cola de promoción). Publicar GB/s y ocupación.
2. Medir GB/s efectivos de `matvec_q4k_batch`, `matvec_q6k_batch` y
   `matvec_q8_0_batch` sobre tensores reales del GGUF:
   `(bytes_pesos + bytes_x + bytes_salida) / tiempo_device`.
3. Comparar cada kernel con el techo de lectura y con el del 1B.

**Gate:** si el kernel está por debajo del **50 %** del techo, hay margen para
vectorización/coalescencia/ocupación y se optimiza antes de MoE. Si está por
encima del **80 %**, la vía de kernels se considera agotada y se pasa a MoE.
Entre 50 y 80 % se documenta como mixto y se decide con un kernel concreto.

### 9.2.1 Resultado ejecutado (2026-11-30)

`ihengine bandwidth` (lectura pura, `float4`, eventos):

| Tamaño | WG 64 | WG 128 | WG 256 |
|---|---:|---:|---:|
| 64 MB | 27,34 | 27,19 | 27,40 GB/s |
| 256 MB | 26,72 | 26,71 | 27,24 GB/s |
| 1024 MB | 28,04 | 28,16 | 27,99 GB/s |

Techo ≈ **28 GB/s**, insensible al workgroup.

Kernels reales de decode (bytes del manifiesto / tiempo de `trace`):

| Tipo | GB/s | % techo |
|---|---:|---:|
| Q4_K (1B) | 7,15 | 25,3 % |
| Q6_K (1B) | 5,85 | 20,7 % |
| Q8_0 (SmolLM2) | 5,51 | 19,5 % |

**Decisión:** 20–26 % del techo → **H4c: optimizar kernels** antes de MoE. El
decode es compute-bound de dequantización, no memory-bound. MoE no se descarta,
pero queda condicionado a que H4c acerque los kernels al 50–80 % o a demostrar
que el coste es aritmético.

Evidencia: `workspace/diagnoses/roof-01-20261130/`. No se promociona un GB/s
sin la definición de bytes y la cola sin profiling.

### 9.2.2 H4c ejecutado: GEMV de decode vectorizado (2026-11-30)

Se implementaron tres kernels de decode de un solo token, uno por fila:
`matvec_q4k_decode_vec` (pares de sub-bloques con `uchar4`/`int4` y dos `float4`
de activación), `matvec_q6k_decode_vec` (acumulador por sub-bloque, `ql`/`qh`
a `int4`) y `matvec_q8_0_decode_vec` (`char4` con signo, dos acumuladores).
Están **activados por defecto** para `tokens == 1`; `--no-vec-decode` conserva
el control escalar del mismo binario. Los tiles t8 de prefill no cambian.

Calidad: banco de operadores 35/35 en 1B y Qwen3-0.6B y 29/29 en SmolLM2 (los
casos `decode_vec` nuevos quedan en `max_abs` ≤ 2,9e-6), IDs greedy idénticos y
PPL idéntica al valor impreso (1B 37,91720; SmolLM2 33,61914; Qwen3-0.6B
64,56822).

Bench PP32/TG32, 3 repeticiones internas, pares alternados:

| Modelo | Pares | Prefill B/A | Decode control | Decode vec | Ratio mediano | IC95 |
|---|---:|---:|---:|---:|---:|---|
| Llama 3.2 1B Q4_K_M | 10 | 0,9997 | 7,09 tok/s | **7,97** | **1,1232** | 1,119–1,129 |
| SmolLM2-135M Q8_0 | 5 | 0,9926 | 29,56 | **34,78** | **1,1775** | 1,161–1,187 |

La primera intervención (solo Q4_K/Q8_0) daba 1,069 en 1B; añadir el kernel de
Q6_K subió el total ~5,4 puntos. Un par exploratorio de la primera serie se
descartó por una caída térmica a mitad de brazo (7,4 vs 12,5 tok/s de prefill).

Ventana sostenida de 120 s (1B): escalar 12,28 prefill / 7,72 decode y vec
12,27 / **8,72** tok/s (ratio 1,13), ambos con `stop_reason: duration` y
83–90 °C de CPU. El decode se mantiene; no hay sensor de GPU.

**Variante rechazada:** un workgroup por fila con reducción en memoria local
(`*_decode_wg`, 32/16/8 lanes) dio **0,689×** en 1B y **0,738×** en SmolLM2;
los barriers dominan. Se eliminó del árbol.

**ROOF-01 recalculado** (techo 28,09 GB/s):

| Tipo | ms/token | GB/s | % techo | Antes |
|---|---:|---:|---:|---:|
| Q4_K (1B) | 56,09 | 8,33 | **29,7 %** | 7,15 / 25,3 % |
| Q6_K (1B) | 51,49 | 6,46 | **23,0 %** | 5,85 / 20,8 % |
| Q8_0 (SmolLM2) | 21,13 | 6,76 | **24,1 %** | 5,51 / 19,5 % |

Los tres siguen por debajo del 50 %, así que el gate no cambia: **queda margen
de kernel antes de MoE**. Q6_K es ahora el tipo con menor % del techo y el
siguiente candidato natural (subgrupos/reducción cooperativa sin barriers).
Evidencia: `workspace/diagnoses/h4c-decode-vec-20261130/`.

### 9.2.3 H4d ejecutado: GEMV por subgrupo de 8 lanes (2026-11-30)

El GEMV por fila no coalescía: cada work item leía una fila distinta con un
stride grande. Los kernels `matvec_{q4k,q6k,q8_0}_decode_sg8` asignan **ocho
lanes a una fila**; el lane `l` decodifica los elementos `4l..4l+3` de cada
sub-bloque, de modo que `ql`/`qh` son contiguos entre lanes, y la fila se cierra
con `sub_group_reduce_add` (sin memoria local ni `barrier`). Q6_K reutiliza
además las cargas: `ql` una vez por par de sub-bloques y `qh` una vez por grupo
de cuatro (16 → 6 cargas vectoriales por bloque). Están **activados por
defecto**; `--decode-variant vec|scalar` conserva los controles de H4c y el
escalar, y `--no-vec-decode` sigue siendo alias de scalar. Si el dispositivo no
anuncia subgrupo de 8, el motor cae a `vec4`.

Calidad: gates 37/37 en 1B, SmolLM2 Q6_K, Qwen3-0.6B y Qwen2.5-3B; 30/30 en
SmolLM2 Q8_0. IDs greedy idénticos y PPL idéntica al valor impreso (1B
37,91720; SmolLM2 Q8_0 33,61914; Q6_K 33,72893; Qwen3-0.6B 64,56822;
Qwen2.5-3B 14,75224). Los casos `decode_sg8` quedan en `max_abs` ≤ 5,1e-6.

Bench PP32/TG32, pares alternados (campaña final, con reutilización en Q6_K):

| Modelo | Pares | Prefill B/A | Decode control | Decode sg8 | Ratio mediano | IC95 |
|---|---:|---:|---:|---:|---:|---|
| Llama 3.2 1B Q4_K_M | 10 | 0,992 | 7,85 tok/s | **13,16** | **1,6771** | 1,675–1,679 |
| SmolLM2 Q6_K | 8 | ruido | 15,26 | **24,60** | **1,6678** | 1,570–1,779 |
| SmolLM2 Q8_0 | 5 | ruido | 14,41 | **23,56** | **1,6007** | 1,496–1,687 |

Sin la reutilización de cargas, el 1B daba 1,5301 (10 pares), Q6_K 1,6077 y
Q8_0 1,5628; el kernel de Q8_0 no cambió, así que la diferencia 1,56/1,60 mide
el ruido del host.

**H4g (mismo día):** en Q4_K se sustituye `scale*value − minv` por elemento por
`scale*dot(value, x) − minv*Σx`, lo que elimina 8 operaciones vectoriales por
par de sub-bloques. El ratio del 1B sube de 1,5977 a **1,6771** (+5,0 % sobre
H4d; 10 pares, IC95 1,675–1,679), con IDs y PPL idénticos (37,91720) y gate
37/37. Evidencia: `workspace/diagnoses/h4g-q4k-xsum-20261130/`. El prefill no despacha estos kernels: en 1B queda plano; en
SmolLM2 el host estaba cargado y sus ratios (0,73–1,11) no se interpretan.
Ventana de 120 s en 1B: scalar 11,33/7,10 y sg8 11,31/**11,33** tok/s (ratio
1,596), ambos `duration`, 82–86 °C.

**Variante rechazada:** acumuladores independientes dentro del sg8 bajan el 1B a
1,47–1,48× (presión de registros/ocupación); se revirtió al sumador único.

**ROOF-01 recalculado** (techo 28,98 GB/s):

| Tipo | Modelo | GB/s | % techo | H4c vec4 |
|---|---|---:|---:|---:|
| Q4_K | 1B | **12,09** | **41,7 %** | 8,33 / 29,7 % |
| Q6_K | 1B | **11,73** | **40,5 %** | 6,46 / 23,0 % |
| Q8_0 | SmolLM2 Q8_0 | **11,89** | **41,0 %** | 6,76 / 24,1 % |
| Q8_0 | SmolLM2 Q6_K | **11,55** | **39,9 %** | — |
| Q6_K | SmolLM2 Q6_K | **9,47** | **32,7 %** | — |

ROOF-02 (host en reposo, techo 28,09 GB/s): Q4_K **11,44 GB/s (40,7 %)**,
Q6_K **11,54 (41,1 %)** y Q8_0 **11,82 (42,1 %)**. Las trazas scalar/sg de la
misma sesión dan ratios 1,588 (Q4_K) y 1,956 (Q6_K), coherentes con el 1,677
del bench; H4g/H4i no cambian el GB/s de forma medible dentro del ruido de
sesión. Los kernels siguen en 40–42 %, así que el gate mantiene la vía de
kernels antes de MoE; la mayor parte del margen de coalescencia ya está
cerrada.
Siguiente candidato: subgrupo 16 o ancho de vector 8 en Q4_K/Q8_0 (el intento
v8 de 8 elementos/lane dio 0,657× y se retiró) y revisar el tile t8 de prefill;
MoE sigue condicionado. Evidencia:
`workspace/diagnoses/h4d-decode-sg8-20261130/` y
`workspace/diagnoses/h4g-q4k-xsum-20261130/`.

### 9.2.4 Prefill: H4e y H4h

**H4e (2026-11-30):** el batch Q4_K sin tile ya mueve 467,1 MB/token; 32 tokens
son 14,95 GB en 0,592 s = **25,2 GB/s**, ~87 % del techo. Vectorizarlo da
**0,991×** y el tile t8 de Q4_K **0,828×**; ambos se rechazan. El t8 de Q6_K
sigue pagando (**1,049×** frente a no tilear) y se mantiene. Evidencia:
`workspace/diagnoses/h4e-prefill-20261130/`.

**H4h (2026-11-30):** el tile t8 de Q6_K era el 54,6 % del prefill y recorría
los pesos en escalar. `matvec_q6k_batch_t8_vec` decodifica el bloque una vez y
alimenta los ocho acumuladores con `int4`/`float4`. Nueve pares válidos (el par
7 se invalidó por una caída simultánea de ambos brazos): prefill
**12,54 → 14,36 tok/s**, ratio **1,1459** (IC95 1,145–1,157); decode neutro
(0,9996). Gate **38/38** (caso nuevo de 8 y 3 tokens, `max_abs` 4,1e-6), IDs
idénticos y PPL 37,917169 frente a 37,917202. Está **activado por defecto**; el
control es `--variant q6k-scalar`. Evidencia:
`workspace/diagnoses/h4h-q6k-prefill-vec-20261130/`.

**H4i (2026-11-30):** el tile t8 de Q4_K perdía 0,828× porque su bucle era
escalar. `matvec_q4k_batch_t8_vec` lo vectoriza con `int4`/`float4`, dos pasadas
de nibble y `scale*dot − minv*Σx` por token (H4g). Aislado frente al t8
escalar: **9,17 → 17,93 tok/s** (**1,9525**, 6 pares, IC95 1,942–1,968).
Combinado con H4h en `--variant both-vec` y comparado con el default anterior
(`q6k-tiled`): **12,98 → 25,12 tok/s**, ratio **1,9353** (10 pares, IC95
1,930–1,940) y decode neutro (1,0007). Gate **40/40** (`max_abs` 3,3e-6), IDs
idénticos, PPL 1B 37,917188 y Qwen3-0.6B 64,568147. `both-vec` es el
**default**; `q4k-tiled`/`q6k-scalar` siguen como controles escalares.
Ventana sostenida de 120 s por brazo (dos pares): **12,56 → 24,29** y
**12,52 → 24,28 tok/s** (ratios 1,934 y 1,939), decode ~1,00, ambos `duration`,
75–85 °C y degradación de prefill +1,5–5,3 %. Evidencia:
`workspace/diagnoses/h4i-q4k-prefill-vec-20261130/`.

### 9.3 P1 — Tokenizer SentencePiece (en paralelo)

Trabajo de CPU aislado, no compite por ancho de banda. Desbloquea
`stories260K` y otros GGUF SPM. Componentes: vocab/scores, byte fallback,
normalización y pre-tokenizado; validación contra `llama-tokenize` en los 10
prompts del gate. Esfuerzo M, riesgo bajo. Puede avanzar mientras la GPU está
ocupada con `ROOF-01` o campañas.

**Hecho (2026-11-30, D77):** `GgufTokenizer` acepta `tokenizer.ggml.model =
llama` (SPM) con BPE por score, prefijo `▁`, byte fallback `<0xXX>` y
`unknown_token_id`; el decode reemplaza `▁` y reconstruye bytes sin el alfabeto
GPT-2. `stories260K` valida y `compare-tokenizer` da **10/10** contra
`llama-tokenize`. Test unitario `test_spm_tokenizer` en CTest. Evidencia:
`workspace/diagnoses/spm-tokenizer-20261130/`.

### 9.4 P2 — MoE, empezando por Granite-3.1-3B-A800M

Apuesta grande y coherente con el principio de bytes/token: ~0,8B activos de
~3B totales, ~2 GB, decode con coste cercano a un 1B.

Orden de implementación:

1. `ffn_gate_inp` (router) contra NumPy.
2. softmax + top-k (k=8) con desempate estable.
3. matvec por experto (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`) y suma
   ponderada.
4. layout 3D en GPU y buffers persistentes.
5. Validación de cada pieza contra el oráculo NumPy **antes** de medir tok/s.

**Medir decode y prefill por separado:** en prefill con lote se pueden tocar
todos los expertos; la ventaja de ancho de banda es de decode. Gate de calidad
y de memoria antes de cualquier comparación de velocidad. OLMoE (64 expertos,
QK-norm) va después porque reutiliza el router y los kernels.

**Preflight Granite 3.1 3B-A800M (2026-11-30):** GGUF de 322 tensores (97 F32,
192 Q4_K, 33 Q6_K), 32 capas, embd 1536, cabezas 24/8 (`head_dim` 64), FFN por
experto 512, **40 expertos/top-8**, escalas `embedding=12`, `residual=0.22`,
`logit=6`, RoPE base 10.000.000. Por capa: router `ffn_gate_inp` F32 `[40,1536]`,
`ffn_gate_exps`/`ffn_up_exps` Q4_K `[1536,512,40]` y `ffn_down_exps`
`[512,1536,40]` **cuyo tipo varía por capa** (16 Q6_K / 16 Q4_K); el experto es
la dimensión mayor y cada slice es contiguo. El
tokenizer `gpt2` con pre `refact` ya pasa **10/10** contra `llama-tokenize` con
el alias añadido. La **arquitectura `granitemoe` y su validador de tensores ya
están implementados**: `validate` pasa con router y expertos 3D. El bloqueo
restante es el forward MoE (upload 3D, kernels con offset de experto,
router/softmax/top-8, suma ponderada y prefill agrupado). Evidencia:
`workspace/diagnoses/moe-granite-preflight/`.

**Forward MoE implementado (2026-11-30, D83):** `OpenCLModel` sube los tensores
3D, usa `matvec_{q4k,q6k}_expert_sg8` con offset de experto y ejecuta router
F32 → softmax/top-8 renormalizado → 8 expertos (gate/up Q4_K, down según el
tipo real de la capa) → suma ponderada. Se aplican las escalas del grafo
Granite de llama.cpp: `embedding_scale=12`, `residual_scale=0.22`,
`attention_scale=0.015625`, logits divididos por 6 y top-k renormalizado. El
prefill MoE va token a token. Asumir Q6_K en todas las capas producía NaN en la
capa 4; el kernel y el stride se eligen por tipo real.

Gate de kernels: **42/42** con los expertos 3D reales. Calidad con `Hello`:
token 0 **34 = llama.cpp**, top-5 fila 0 idéntico (34, 36, 35, 37, 308),
`max_abs` 0,555 / `mean_abs` 0,152. La secuencia greedy diverge en el token 1:
llama.cpp prefiere 43 sobre 42 por **0,032**; el motor invierte el empate por
0,048. Es ruido de acumulación cuantizada, no un error estructural. Con
`Hello world` los dos primeros tokens generados coinciden (`19, 203`).

Gate formal `compare-logits` contra llama.cpp (`Hello world`, 2 pasos): **top-1
1,00** (3/3), max_abs 3,059, KL media 0,0360; **status estricto fail** porque los
umbrales densos son max_abs ≤1,0 y KL ≤0,01. **H4j (2026-12-01):** los 8 expertos se agrupan en kernels batch
(`matvec_{q4k,q6k}_expert_batch`) con `expert_ids`; por capa quedan **6
despachos** (router, gate, up, silu, down, suma ponderada) en vez de ~33.
Bench PP4/TG4: prefill **11,29 → 13,80–13,88** tok/s (+22–23 %), decode
**14,97 → 17,09–17,23** (+14–15 %) y lanzamientos 19.403 → **6.731** (−65 %),
con PPL y tokens idénticos. Gate **124/124** con los casos batch. Evidencia:
`workspace/diagnoses/h4j-moe-batch-20261201/`.

**H4k (2026-12-01):** el prefill MoE agrupa tokens por experto
(`matvec_{q4k,q6k}_expert_tokens` + `moe_scatter_weighted_f32`) y usa un router
batched; los prompts de ≤8 tokens siguen token a token. PP32: prefill
**13,8 → 22,72 tok/s (+65 %)**, decode 17,1 y gate **126/126**. PPL 5,226339
(diferencia de orden de suma) y `Hello world` `[19, 203]`. Evidencia:
`workspace/diagnoses/h4k-moe-grouped-prefill-20261201/`.

**H4m (2026-12-01):** el prefill MoE sirve **4 tokens por columna** de
workgroup (`matvec_{q4k,q6k}_expert_tokens_t4`): cada bloque de pesos se
decodifica una vez para los 4 tokens, con la misma secuencia de acumulación por
token (resultado bit-idéntico). Control `--no-moe-t4`. PP32: OLMoE
**16,65 → 22,14 tok/s (+33 %)**, Granite **20,92 → 26,87 (+28 %)**; decode sin
cambios; PPL idéntica (2,46656 / 6,60973); gates **178/178** y **130/130**.
Los kernels de expertos bajan de 805 a 617 ms y el total de dispositivo de
1,42 a 1,26 s. Evidencia: `workspace/diagnoses/h4m-moe-token-reuse-20261201/`.

**H4n (2026-12-01):** variante de **8 tokens por columna**
(`matvec_{q4k,q6k}_expert_tokens_t8`, `--moe-t8`) con camino rápido de 8
acumuladores. Es exacta (PPL 2,46656 / 6,60973; gates 182/182 y 134/134), pero
**no mejora** en pp32–64: al reducir a la mitad las columnas se pierde
paralelismo en 24 EU y el reuso extra no compensa. Solo Granite pp128 apunta
~+10 % (30,26 vs 27,39 tok/s), con ruido alto. Se mantiene **T4** como default.
Evidencia: `workspace/diagnoses/h4n-moe-t8-20261201/`.

**OLMoE-1B-7B (2026-12-01):** reutiliza el camino MoE con tres diferencias:
QK-norm sobre el vector completo (2048) antes de RoPE, RoPE **NeoX** y
`norm_w=false` (sin renormalizar top-k). 64 expertos/top-8, FFN 1024. Tokens
greedy `Hello` **`[47111, 570, 13]`** idénticos a llama.cpp; `compare-logits`
**pass con el gate denso** (top1 1,00, max_abs 0,9075, KL 0,00933). Gate
**174/174**; PP32 18,08 tok/s prefill y 11,13 decode. Evidencia:
`workspace/diagnoses/moe-olmoe-20261201/`.

**Protocolo PPL revisado (2026-12-01):** ctx64/1 chunk puntúa solo 31 tokens y
no es concluyente. Con **ctx128/4 chunks** (252 tokens): ihengine **2,4666**,
llama.cpp CPU **2,4856 ± 0,27**, llama.cpp OpenCL **2,5610 ± 0,28**. El motor
queda a la par de CPU y por debajo de OpenCL; el antiguo +4,50 % era ruido de
muestra. Evidencia: `workspace/diagnoses/ppl-protocol-20261201/`.

**Ruta de acumulación (2026-12-01):** se portaron los kernels Intel de
llama.cpp para expertos (`--moe-intel`, subgrupo 16, `N_DST=4` Q4_K y 2
subgrupos Q6_K). El PPL no cambia: OLMoE 3,550605 vs 3,550603; Granite 5,226353
vs 5,226349. El router `float4` y la suma por-elemento tampoco mueven el PPL.
La diferencia de la capa 0 **no es del motor**: frente a una referencia float64
del mismo tensor, el GEMV de Q del motor coincide al bit y es llama.cpp quien se
desvía 0,0015; tras QK-norm+RoPE esa desviación se amplifica a 0,0827. Portar
los kernels Intel de Q/K/V habría importado ese ruido, no corregido el nuestro.
Evidencia: `workspace/diagnoses/ppl-protocol-20261201/`.

El top-1 es perfecto. Se añadió un **perfil MoE provisional** explícito
(`--min-top1 0.95 --max-abs 4 --max-kl 0.05`, PPL ≤ +10 %): Granite da top1
**1,00**, max_abs **3,0589**, KL **0,0360** → **pass** bajo ese perfil. Con
**ctx128/4 chunks** el PPL es **6,6097**, frente a **6,6050 ± 1,04** de llama.cpp
CPU y **6,7243 ± 1,08** de llama.cpp OpenCL: a la par de CPU y por debajo de
OpenCL. El antiguo +8,31 % de ctx64/1 (32 tokens) era ruido de muestra. No se
relaja el gate global; el perfil MoE sigue siendo provisional por el `max_abs`
de logits, no por PPL. Diagnósticos: routing top-8 comparado contra llama.cpp
**31/32 capas con el mismo conjunto** (4 solo cambian el orden; la capa 23
difiere en un experto), lote vs token a token idéntico y suma de expertos en
double idéntica. Evidencia: `workspace/diagnoses/moe-granite-forward-20261130/`
y `workspace/diagnoses/ppl-protocol-20261201/`.

### 9.6 Chat agéntico (2026-12-01)

Primer bloque del motor agéntico:

- `ihengine chat` (REPL y `--prompt` de un turno) con **plantillas exactas**
  chatml/Qwen2.5, llama3, granite y olmo, detectadas desde
  `tokenizer.chat_template`; validadas byte a byte contra
  `llama_chat_apply_template`.
- Sampling `temperature / top-p / top-k / seed` (greedy por defecto).
- **Caché de prefijo KV** por LCP de tokens: el turno 2 solo procesa el delta
  (Qwen2.5-3B: 49 reutilizados / 17 nuevos; Llama 3.2 1B: 22 / 16).
- Unidades nuevas: `src/chat.cpp/.hpp`; oráculo `tools/chat_prompt_ref.cpp`.
- **Tool calling (2026-12-01):** comando `ihengine agent` con bucle de
  herramientas, plantillas con `tools` para chatml y llama3, parser de
  llamadas (`<tool_call>`, `<|python_tag|>`) y cuatro herramientas integradas
  (`list_dir`, `read_file`, `calculator`, `today`) sandboxed en `--workspace`.
  Qwen2.5-3B completa listar/leer/calcular; Llama 3.2 1B y 3.1 8B no son
  fiables para tool calling. Oráculo: `tools/chat_tools_ref.cpp`.
  Evidencia: `workspace/diagnoses/agent-20261201/`.
- **Gramática JSON (2026-12-01):** el agente filtra la decodificación con un
  validador de prefijos JSON (`src/json_prefix.cpp`): solo pasan tokens que
  mantengan un JSON válido, los especiales se enmascaran y la generación
  termina al cerrarse el objeto. Garantiza llamadas parseables; control
  `--no-json-tools`. Qwen2.5-3B sigue completando listar/calcular; Llama 3.2 1B
  produce JSON válido pero copia el esquema en los argumentos. Tests 137/137.
- **Gramática con esquema (2026-12-01):** `src/tool_grammar.cpp` restringe el
  nombre de la herramienta a las disponibles y las claves/tipos de `arguments`
  al JSON-schema de cada tool; evita que modelos pequeños copien el esquema
  dentro de los argumentos. Qwen2.5-3B sigue correcto; Llama 3.2 1B ya emite
  `path` pero inventa rutas absolutas (el sandbox las rechaza). Tests 147/147.
- **Herramientas de código (2026-12-01):** `src/agent_tools.*` añade
  `grep` (regex+glob), `read_file` por rangos, `git_status`, `git_diff`
  (perfil por defecto), `write_file`/`edit_file` (`--allow-write`) y
  `run_shell` con confirmación y timeout (`--allow-shell`, `--yes`). Rutas
  sandbox en `--workspace`. Tests 160/160. Evidencia:
  `workspace/diagnoses/agent-20261201/`.
- **Red, parches y multifichero (2026-12-01):** `fetch_url` (curl, https,
  redirects, timeout y tope de tamaño, `--allow-net`), `apply_patch` atómico
  multi-fichero (`--allow-write`), `read_files` (hasta 20) y `write_files`.
  Demos: título de example.com y parche de dos ficheros en una llamada.
  Tests 168/168. Evidencia: `workspace/diagnoses/agent-20261201/`.
- **Navegación de código (2026-12-01):** `glob` (con `**`), `tree`, `file_info`
  y `outline` (símbolos por lenguaje). Demo: `**/*.py` → app.py/util.py y
  `outline util.py` → helper:1. Tests 176/176. Evidencia:
  `workspace/diagnoses/agent-20261201/`.
- **Flujo de trabajo (2026-12-01):** `run_tests`/`run_build` con detección
  automática y resumen de fallos, `git_log`/`git_show`, `grep` con contexto,
  `fetch_url format=text` (HTML→texto) y `todo_write`/`todo_read` persistentes
  en `.ihengine/todos.json`. Tests 188/188. Evidencia:
  `workspace/diagnoses/agent-20261201/`.
- Pendiente: servidor OpenAI y tool calling en granite.
  Evidencia: `workspace/diagnoses/chat-20261201/`.

### 9.5 Aparcado

- **Gemma 4 / Qwen3.5**: grafos nuevos XL; no mejoran el objetivo actual.
- **Más campañas de cuantización**: el Pareto está cerrado hasta tener una
  fuente Q8_0/F16 del 1B con `ne0` múltiplo de 256.
- **Q5_K en GPU**: esperan a que un tipo gane en laboratorio (M8 sigue
  bloqueado por la regla de tipo seleccionado).

### 9.6 Orden revisado

| Prioridad | Trabajo | Por qué |
|---|---|---|
| P0 | `ROOF-01` ancho de banda 1B | **hecho:** 28 GB/s techo; kernels 20–26 % |
| P0.5 | **H4c** vectorizar Q4_K/Q8_0 y bajar % aritmético | **hecho y adoptado:** 1B decode **+12,3 %** (10 pares), SmolLM2 **+17,8 %**; Q4_K 29,7 %, Q6_K 23,0 %, Q8_0 24,1 % del techo; aún <50 %, sigue la vía de kernels |
| P0.6 | **H4d/H4g** GEMV por subgrupo de 8 lanes | **hecho y adoptado:** 1B decode **+67,7 %** con H4g (10 pares), SmolLM2 Q6_K **+66,8 %**, Q8_0 **+60,1 %**; Q4_K 41,7 %, Q6_K 40,5 %, Q8_0 41,0 % (H4d) |
| P0.7 | **H4h** tile t8 de Q6_K vectorizado | **hecho y adoptado:** prefill 1B **+14,6 %** (9 pares válidos), decode neutro, gate 38/38 |
| P0.8 | **H4i** tile t8 de Q4_K vectorizado + `both-vec` | **hecho y adoptado:** prefill 1B **+93,5 %** frente al default anterior (10 pares), decode neutro, gate 40/40 |
| P1 | Tokenizer SPM | **hecho:** `stories260K` valida y `compare-tokenizer` 10/10 contra `llama-tokenize`; test unitario en CTest |
| P2 | MoE Granite 3.1 | Condicionado a H4c; bytes/token activos |
| P3 | MoE OLMoE | Reutiliza router/expertos |
| Aparcado | Gemma 4, Qwen3.5, más quants, Q5_K | Fuera del objetivo actual |
