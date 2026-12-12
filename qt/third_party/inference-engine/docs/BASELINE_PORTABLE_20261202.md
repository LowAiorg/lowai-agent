# Primera entrega del SDD de rendimiento portable (2026-12-02)

Implementación de la Fase 1 del
[SDD_RENDIMIENTO_PORTABLE.md](../SDD_RENDIMIENTO_PORTABLE.md): línea base
reproducible y barrido de hilos **antes** de tocar kernels.

Estado: recogida de datos completada; ver sección de resultados.

## 1. Qué se añadió al motor

La evidencia de `bench` ya incluía hashes del binario y del GGUF, pero no el
host ni la configuración efectiva de CPU. Ahora `provenance.hardware` registra:

| Bloque | Campos |
|---|---|
| `cpu` | modelo, vendor, lógicos, físicos, sockets, hilos/núcleo, nodos NUMA, MHz mín/máx, frecuencia actual por CPU, gobernador, driver, ISA (`avx2`, `fma`, `avx512f`, `sse4_2`), cachés |
| `affinity` | CPUs permitidas por `sched_getaffinity`, número y máscara lógica |
| `openmp` | hilos máximos, hilos efectivos, `IH_CPU_THREADS` solicitado, AVX2 activo y `IH_CPU_NO_AVX2` |
| `environment` | `IH_CPU_THREADS`, `IH_CPU_NO_AVX2`, `IH_OPENCL_HALF_STORAGE`, variables OpenMP |
| `memory` | `MemTotal`, `MemAvailable`, swap |
| `load_average` | carga 1/5/15 min y tareas ejecutables |
| `os` | distribución, kernel y máquina |

`bench` añade además `context`, `load_average_start` y `load_average_end`, y
`backend` registra `threads_effective`, `threads_default`, `threads_requested` y
`avx2`. Todo es aditivo: CLI, GGUF y formatos existentes no cambian, y
`IH_CPU_THREADS` / `IH_CPU_NO_AVX2` conservan su semántica.

El estado de despacho se expone desde `weights.hpp`
(`cpu_threads()`, `cpu_threads_default()`, `cpu_has_avx2()`) para que la
evidencia no dependa de leer variables de entorno fuera del motor.

## 2. Campaña reproducible

Herramientas nuevas:

- `tools/baseline_sweep.sh`: ejecuta ihengine y, opcionalmente, la revisión
  fijada de llama.cpp (`6d8a8886f`, build 12825) con el mismo GGUF y las mismas
  longitudes pp/tg. Las configuraciones se intercalan en rondas y el orden rota
  en cada ronda para repartir la carga transitoria del host.
- `tools/baseline_summary.py`: agrega la evidencia en `summary.json` y
  `summary.md` (mediana, mínimo, máximo, desviación y ratio frente a llama.cpp).

Protocolo por defecto:

```bash
tools/baseline_sweep.sh
```

- Modelos: Qwen2.5-7B-Instruct Q4_K_M y Llama-3.1-8B-Instruct Q4_K_M.
- `pp/tg/context`: 128/128/256.
- Hilos: 4, 8, 12 y 24; variante adicional de 12 hilos fijada a un CPU lógico
  por núcleo físico (`taskset`).
- Rondas: 3, con orden rotado.
- Calentamiento fuera de la ventana medida y una medición por proceso.
- llama.cpp: `llama-bench -ngl 0 -r 1` por ronda, con los mismos hilos.

Cada ejecución escribe JSON individual y un log; el directorio de evidencia
por defecto es
`workspace/diagnoses/baseline-portable-<fecha>/`.

## 3. Resultados

Evidencia completa: `workspace/diagnoses/baseline-portable-20261202/`
(`summary.json`, un JSON por ejecución y logs). Tres rondas por configuración,
orden rotado, `pp/tg = 128/128`. El binario medido es
`43086a4b0d4f…d8d53d` y las fuentes `63a35b4c9760…c8f7295`.

### ihengine (CPU cuantizada)

| Modelo | Hilos | Afinidad | Prefill tok/s | Decode tok/s | Decode mín–máx | RSS GB |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B Q4_K_M | 4 | all | 1,77 | 1,32 | 1,32–1,33 | 4,91 |
| Qwen2.5-7B Q4_K_M | 8 | all | 3,35 | 2,43 | 2,42–2,44 | 4,92 |
| Qwen2.5-7B Q4_K_M | 12 | all | 4,87 | **3,36** | 3,36–3,37 | 4,92 |
| Qwen2.5-7B Q4_K_M | 12 | physical | 4,89 | **3,37** | 3,34–3,38 | 4,91 |
| Qwen2.5-7B Q4_K_M | 24 | all | **7,07** | 3,31 | 3,31–3,32 | 4,92 |
| Llama-3.1-8B Q4_K_M | 4 | all | 1,65 | 1,20 | 1,20–1,21 | 5,19 |
| Llama-3.1-8B Q4_K_M | 8 | all | 3,13 | 2,19 | 2,15–2,21 | 5,19 |
| Llama-3.1-8B Q4_K_M | 12 | all | 4,54 | **2,95** | 2,94–2,96 | 5,19 |
| Llama-3.1-8B Q4_K_M | 12 | physical | 4,54 | 2,91 | 2,82–2,92 | 5,19 |
| Llama-3.1-8B Q4_K_M | 24 | all | **6,68** | 2,93 | 2,91–2,94 | 5,19 |

### Comparación con llama.cpp `6d8a8886f` (build 12825)

Mismo GGUF y mismas longitudes pp/tg; `llama-bench -ngl 0`.

| Modelo | Hilos | ihengine decode | llama.cpp decode | ratio | ihengine prefill | llama.cpp prefill | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B | 4 | 1,32 | 5,60 | 0,236 | 1,77 | 16,82 | 0,105 |
| Qwen2.5-7B | 8 | 2,43 | 6,27 | 0,387 | 3,35 | 32,49 | 0,103 |
| Qwen2.5-7B | 12 | 3,36 | 6,46 | 0,520 | 4,87 | 46,56 | 0,105 |
| Qwen2.5-7B | 12 physical | 3,37 | 6,45 | 0,522 | 4,89 | 46,59 | 0,105 |
| Qwen2.5-7B | 24 | 3,31 | 6,40 | 0,518 | 7,07 | 48,21 | 0,147 |
| Llama-3.1-8B | 4 | 1,20 | 5,17 | 0,233 | 1,65 | 15,47 | 0,107 |
| Llama-3.1-8B | 8 | 2,19 | 5,92 | 0,370 | 3,13 | 30,70 | 0,102 |
| Llama-3.1-8B | 12 | 2,95 | 6,11 | 0,484 | 4,54 | 43,60 | 0,104 |
| Llama-3.1-8B | 12 physical | 2,91 | 6,10 | 0,477 | 4,54 | 43,66 | 0,104 |
| Llama-3.1-8B | 24 | 2,93 | 6,06 | 0,484 | 6,68 | 44,59 | 0,150 |

### Hallazgos

1. **El decode satura a 12 hilos lógicos.** Pasar de 12 a 24 no mejora el
   decode y lo empeora ligeramente (−1,5 % en 7B, −0,7 % en 8B). El prefill, en
   cambio, sigue escalando hasta 24 (+45 % en 7B, +47 % en 8B frente a 12). El
   mejor ajuste depende del uso: 12 hilos para decode interactivo, 24 para
   prompts largos.
2. **La afinidad física a 12 hilos no aporta.** `12 all` y `12 physical` quedan
   dentro de la dispersión (≤1,4 % en 7B; 3,4 % en el caso 8B physical). No
   hace falta `taskset` para reproducir el mejor decode.
3. **La brecha con llama.cpp no es sólo de ancho de banda.** A 4 hilos ihengine
   lee 5,9–6,2 GB/s efectivos frente a 25–26 GB/s de llama.cpp: la diferencia
   por hilo es de ~4,3×. A 12 hilos ihengine llega a 14,5–15,7 GB/s y llama.cpp
   a ~30 GB/s. El motor satura antes y con menos ancho de banda, lo que apunta
   a la eficiencia del dot Q4_K y al patrón de lectura por fila, no a la DRAM
   agregada. Es el objetivo declarado de la Fase 2 (Q4_K × Q8_K entero AVX2).
4. **El prefill está ~10× por debajo.** El camino actual deconvierte cada
   fila a float y hace un dot float; llama.cpp usa GEMM cuantizado. El ratio
   ~0,10–0,15 es una línea base, no una regresión nueva. El SDD aparca el lote
   de prefill hasta que el perfil del prompt lo justifique.
5. **Memoria dentro de presupuesto.** 4,92 GB (7B) y 5,19 GB (8B) de RSS;
   `MemAvailable` se mantuvo en 7,7–8,1 GB tras la carga sobre un host de
   15,9 GB. Un muestreo externo de `VmSwap` durante una ejecución corta dio un
   máximo de 15,7 MB en 7B (0,3 % del RSS) y 0 en 8B: sin thrashing, aunque no
   se puede afirmar swap exactamente cero en el 7B. La confirmación formal de
   la dimensión «Memoria» del SDD queda para la campaña de promoción.
6. **Dispersión pequeña pese a la carga del escritorio.** La carga 1m observada
   fue 3,8–20,3; el máximo incluye los propios hilos OpenMP del bench (24), no
   sólo procesos externos. La dispersión entre rondas fue ≤1,2 % en todas las
   configuraciones de 7B y ≤3,4 % en 8B (`8B / 12 physical` es el peor caso),
   lo que respalda la comparación.

### Configuración reproducible publicada para este host

Para decode con KV corto y contexto 256:

```bash
IH_CPU_THREADS=12 ./build/ihengine bench --model <modelo> --backend cpu \
  --cpu-quantized --context 256 --pp 128 --tg 128 --repeat 3
```

No se cambia el valor por defecto del motor: 24 hilos sigue siendo mejor para
prefill y el SDD exige evidencia del i5-8265U / UHD 620 antes de modificar
defaults. `IH_CPU_THREADS=24` queda documentado como ajuste de prefill.

## 4. Lectura y límites

- Esta entrega **no promueve** ningún kernel ni cambia valores por defecto. El
  paquete sigue con los valores actuales.
- La comparación con llama.cpp es de throughput con las mismas longitudes de
  pp/tg, no con los mismos ids: `llama-bench` genera su propia secuencia
  sintética, mientras ihengine tokeniza el prompt y lo cicla hasta la longitud
  exacta.
- La afinidad `physical` fija el proceso a un CPU lógico por núcleo físico; el
  resto de configuraciones deja al planificador mover los hilos.
- El host no es un banco aislado: se registran carga, frecuencia y RSS para que
  la dispersión sea auditable. Las rondas intercaladas reducen, pero no
  eliminan, el efecto de procesos externos. El máximo de carga 1m observado
  (20,3) incluye los hilos del propio bench; el mínimo (3,8) es la mejor
  estimación de la carga externa durante la ventana.
- llama.cpp mide con su configuración por defecto, incluido `repack=1` y su
  propia secuencia sintética de tokens. ihengine no reempaqueta tensores. La
  comparación cuantifica la brecha de implementación, no una diferencia de
  calidad ni de formato GGUF.
- La compatibilidad con el i5-8265U / UHD 620 queda pendiente de ese equipo,
  tal como exige la sección 4 del SDD. Por eso el candidato no se activa por
  defecto.
- Quedan pendientes de la Fase 1 completa el microbenchmark de lectura
  sostenida fuera de caché por número de hilos, la lectura residente en la
  K2200 y el barrido equivalente en el i5. Esta entrega cubre el throughput de
  extremo a extremo, que es lo que fija la línea base del decode.

## 5. Siguiente paso

Con esta línea base fijada, la Fase 2 puede prototipar Q4_K × Q8_K con dot
entero AVX2 en `weights.cpp` y compararlo contra el control actual usando el
mismo `pp/tg`, el mismo host y pares alternados. La promoción exigirá ≥10 % de
mejora mediana en decode del 7B en el Xeon, IC95 del ratio por encima de 1,0 y
sin caídas >3 % en las cargas centinela.
