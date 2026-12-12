# intelHD IA — SDD: motor de inferencia propio para UHD 620

> **Nota de vigencia (2026-12-08):** documento de **diseño** v0.2 (28/11). Los
> hitos M0–M6 están cerrados según este SDD y la ruta viva (G2/G3, `serve`,
> MCP, SG8/SG16) está en
> [`../../docs/ESTADO_ACTUAL.md`](../docs/ESTADO_ACTUAL.md) y
> [`README.md`](README.md). Este archivo conserva los contratos y criterios.

**Versión:** 0.2 · **Fecha:** 28 de noviembre de 2026

**Relación:** complemento arquitectónico de `intelHD_IA_SDD_Siguiente_Fase_v1.0.md`.
**Estado:** revisión técnica de la propuesta v0.1; M0–M5 implementados y medidos en la UHD 620. M6 está **cerrado en lo planificado**: el 8B ejecuta, su prefill está validado contra un oráculo NumPy independiente, su PPL pasa hasta 4 chunks y el sostenido se confirma con política térmica (92/84 °C) en 5/5 parejas de 180 s, sin abortos ni el colapso anterior. No se declara rendimiento promocionado ni soporte de producción. Esta versión corrige los criterios de viabilidad, el orden de los hitos y los contratos de corrección.

> **Estado de implementación (2026-11-29):** M0–M5 completos (tokenizer
> 10/10, M1 −0,569 % PPL, M2 21/21 operadores (17/17 Q8_0 en SmolLM2), M3 19/19 logits, M4 timeline,
> M5 Q6_K tiled 3,31× prefill con 10 pares). M6: el 8B ejecuta y su prefill
> coincide con el oráculo NumPy (16/16 top-1, max abs 2,2e-4); el gate de
> `llama.cpp` pasa con `--skip-bos` (17/17, max abs 0,578, KL 0,00165) y la PPL
> pasa hasta 4 chunks (ctx128/4: 4,55458 vs 4,6966, −3,02 %, 252 tokens;
> ctx128/2: 3,62407 vs 3,7255). El sostenido del 8B queda cerrado con política
> térmica (`--thermal-abort-c 92`, `--thermal-cooldown-c 84`, budget 180 s):
> 5/5 parejas de 180 s alternadas dan tiled **2,53× prefill** (2,10–2,73) y
> decode **0,997×**, con 0 abortos; el peor drift fue +27,2 %/+33,0 % frente al
> +96,9 %/+233 % de la campaña sin política. El fallo original era la fila BOS
> del helper, no el motor. No se declara soporte de producción: falta una
> campaña de 32 chunks. Evidencia: [`README.md`](README.md) y
> `../workspace/diagnoses/engine-native-*`.

## 1. Tesis y decisión

El laboratorio actual demuestra que se puede ejecutar inferencia en la UHD 620 y, sobre todo, dónde se pierde tiempo: OpenCL oficial funciona con NEO legacy1 pero el decode no supera a CPU; OpenVINO acelera prefill pero su ruta Q4_K_M falla PPL y pierde generación; Vulkan ejecuta y es más lento en las cargas medidas. Si el objetivo es controlar de verdad la distribución de trabajo en las 24 EUs, la cuantización y los lanzamientos de kernels, tiene sentido construir un motor propio **especializado**.

«Motor propio» significa poseer el bucle de inferencia, planificador de memoria, ejecución de operadores y kernels OpenCL optimizados para Gen9.5. Durante el arranque se podrán reutilizar componentes contrastados para leer GGUF y tokenizar, con licencias revisadas y procedencia explícita. No se declara necesario reimplementar de inmediato todos los formatos GGUF, tokenizadores, servidores y familias de modelos. La transición a implementaciones propias de esas partes se decidirá con medidas y necesidades concretas.

**Decisión de arquitectura:** prototipo independiente **en C++17** para el host (carga, tokenización, bucle, planificador, KV, memoria y CLI), **OpenCL C** para los kernels de la iGPU y C/C++ con SIMD cuando se optimice la ruta CPU. Enlazable a una biblioteca nativa de carga/tokenización cuando convenga, con CPU de referencia y backend OpenCL propio. Antes de reconstruir todo el modelo, probar el primer kernel candidato también en una rama `ggml`: es la forma de medir su efecto en el modelo completo cuando el motor nuevo aún no está listo. La independencia del motor y la reutilización de bibliotecas nativas se documentarán por módulo, versión y licencia.

**Límite de Python:** `ihlab` es el laboratorio externo de pruebas y puede seguir usando Python para lanzar procesos, recoger telemetría y generar informes. **Ningún token, operador, planificador ni transferencia entre CPU/GPU del motor dependerá de Python**; `ihlab` invocará el ejecutable nativo como proceso separado e interpretará su JSON. La medición de tok/s debe poder ejecutarse con el binario nativo directamente, sin `ihlab` ni intérprete. Si la integración exige una interfaz de biblioteca, se expondrá C ABI y se dejará Python fuera del camino crítico.

La interfaz de backends de ggml existe y puede servir para un backend integrado más adelante; escoger integración solo si reduce mantenimiento sin impedir el control del planificador. GGUF almacena metadatos y tensores, por lo que la compatibilidad depende de interpretar también arquitectura, disposición y cuantización. Consultar las fuentes primarias citadas al final antes de fijar código o ABI.

## 2. Objetivos mensurables

1. Ejecutar un único modelo **Llama 3.2 1B GGUF Q4_K_M**, con prompts y salidas reproducibles, primero CPU y luego OpenCL UHD 620. Registrar hash del GGUF concreto; la referencia exacta se seleccionará en el host de pruebas.
2. Igualar la ruta de referencia con tolerancias predeclaradas: tokens greedy, logits, PPL y tareas del laboratorio. El primer paso con divergencia se podrá reproducir por capa y operador.
3. Medir pp128, pp512, tg32 y tg64, latencia por token, tiempo de pared, kernels, huecos/sincronizaciones, PSS/RSS, memoria GPU compartida y comportamiento térmico.
4. Mejorar **decode sostenido** frente a controles del **mismo modelo y configuración**: llama.cpp CPU, OpenCL ADD f16 corregido y, si pasa calidad/estabilidad con ese modelo, la variante OpenCL exp-001 que ya mejoró el control GPU en otro experimento. Antes de fijar un objetivo absoluto, medir estos tres controles en el GGUF 1B; el dato histórico de otro modelo no es un baseline del 1B. Para confirmar una mejora incremental GPU/GPU, exigir ≥5 % en campaña independiente; informar por separado del resultado frente al mejor control válido y frente a CPU.
5. Tras confirmar corrección y viabilidad del 1B, extender a un modelo 7B/8B Q4_K_M con condiciones de memoria y contexto explícitas. El preflight ejecutado usa Llama 3.1 8B; Qwen2.5-7B ejecuta en el motor, pero no pasa el gate de calidad y no se declara soportado.

### Criterios que no se aceptan como éxito

Un kernel a 38 GFLOPS si el modelo completo no gana; una salida con palabras plausibles sin PPL y logits; seleccionar OpenCL y caer a CPU; throughput de smoke que desaparece a los 3 minutos; benchmark con perfilador activado; una optimización válida solo con un tamaño de matriz y salida incorrecta en los bordes.

## 3. Alcance de la primera implementación

| Área | MVP | Más adelante |
|---|---|---|
| Arquitectura | Una familia Llama seleccionada y una configuración 1B fijada | Qwen, Gemma y otras familias, cada una con tests propios |
| Modelo | Un GGUF Q4_K_M exacto con tipos de tensores realmente presentes; manifestar tipos | F16 y otras cuantizaciones como modelos de control y extensiones |
| Modo | Inferencia causal de una secuencia, greedy determinista, prefill y decode | Sampling, sesiones múltiples, servidor y especulativo |
| Contexto | 512/1024 tokens probados y capacidad explícita de KV | Contextos largos, paged KV, batching dinámico |
| CPU | Ruta de referencia con mismas convenciones matemáticas | Núcleo CPU optimizado propio si aporta valor |
| GPU | OpenCL con NEO legacy1 aislado y dispositivo validado | Vulkan cuando haya hipótesis para superar la ruta OpenCL |
| Transporte | CLI simple con métricas JSON y logits opcionales | API/servicio compatible con otros clientes |

Es importante inspeccionar el **GGUF concreto** antes de implementar kernels: el nombre Q4_K_M describe una combinación de tipos de tensor; no basta con escribir un solo matvec Q4_K. La traza histórica contiene `q5_0` en el decode, pero hay que localizar qué tensores u operaciones lo originan en el modelo elegido, sin extrapolar de otra carga.

## 4. Módulos y contratos

```mermaid
flowchart TD
    A[GGUF y tokenizador] --> B[Modelo y tensores validados]
    B --> C[Planificador de capas y KV]
    C --> D[CPU de referencia]
    C --> E[OpenCL Gen9.5]
    D --> F[Logits y métricas]
    E --> F
```

### 4.1 `model_io`

Entrada: ruta GGUF y SHA-256 esperado. Salida: metadatos arquitectónicos, lista de tensores con nombre/tipo/shape/offset y errores precisos cuando algo no esté soportado. Verificar endianness, alineación, rangos, shards si existen, tamaños y cuantización real. La dependencia inicial de un parser externo se encapsula en una interfaz para poder cambiarla sin afectar al motor. El tokenizador debe compartir vocabulario, BOS/EOS y plantilla con la referencia; comparación de ID de tokens antes de comparar logits.

### 4.2 `graph` / planificador

Plan de una capa causal: embedding → normalización → proyecciones Q/K/V → RoPE → atención causal → proyección de salida → residuales → normalización → MLP → logits. Parametrizar número de capas, heads, GQA, dimensiones, epsilon, escalado RoPE y tipos de tensores desde el GGUF. La fórmula concreta se comprueba contra el modelo elegido: no asumir que todas las familias disponen capas u orden idénticos.

La planificación distingue prefill (múltiples tokens) y decode (un token), crea buffers reutilizables y registra operaciones que requieran CPU. Evitar asignaciones por token. No introducir fusiones hasta tener el camino simple correcto y perfilado. Especificar las fórmulas exactas y orden de residuales/normalizaciones del GGUF escogido, proyección Q/K/V y GQA, escalado y posición RoPE, activación MLP, sesgos si existen, proyección de logits, pesos de salida atados o independientes y tipo de acumulación; el esquema de flechas anterior es orientativo, no una especificación computable.

### 4.3 `kv_cache`

Asignación de K/V por capa y posición, capacidad de contexto fija inicial, tipo y disposición declarados, máscara causal correcta, lectura/escritura comprobadas en el salto prefill → decode. Inicializar o invalidar explícitamente entre peticiones. Declarar si K se guarda antes o después de RoPE, orden de dimensiones y reglas de actualización por posición. Comparar logits en pasos 0, 1, 2, 16, tras el salto prefill → decode y cerca del límite del contexto. Añadir caso de dos peticiones seguidas y caso de reset. Rechazar ctx que exceda el presupuesto de memoria calculado antes de asignar.

### 4.4 `backend_cpu`

Referencia simple y verificable de operaciones. No es requisito construir un motor CPU completo optimizado antes del primer kernel OpenCL: se pueden usar tensores de referencia por operación generados con una implementación nativa fijada y verificados con llama.cpp CPU. Proporcionar trazas por capa y logits cuando se construya el forward CPU. La referencia independiente simple de una operación y el resultado de llama.cpp CPU son dos oráculos distintos; si no coinciden, investigar antes de evaluar GPU. No asumir igualdad bit a bit entre reducciones en distinto orden; declarar tolerancia por operación y gate PPL del proyecto.

### 4.5 `backend_opencl_gen9`

Inicialización del ICD aislado; registrar plataforma, versión, extensiones, `cl_khr_fp16` si el kernel lo necesita, tamaños de subgrupo consultados para **cada kernel compilado**, límite de workgroup, memoria local, PCI/device ID y driver. OpenCL 3.x no garantiza todas las capacidades opcionales: comprobar las que realmente usa cada variante. Compilar kernels por configuración con clave de caché que incluya fuente, flags, dispositivo, driver, versión del runtime, tipo/layout de tensor y forma; registrar tiempo de compilación fuera de tok/s. Gestión de buffers persistentes de pesos, activaciones, KV y scratch; eventos OpenCL con perfilado solo para diagnóstico; contador de llamadas, copias y barreras. Nunca inferir “zero-copy” de la memoria física compartida: medir el coste de mapeo, coherencia y transferencia.

Operadores iniciales: RMSNorm, sumas y residuales, RoPE, matvec cuantizado y F16, matmul para prefill, softmax/atención causal, activaciones MLP, embedding y logits. Implementar primero una ruta simple para cada operador; medir el tiempo total por token antes de elegir fusiones. El motor debe detectar `unsupported` por forma/tipo en vez de ejecutarlo silenciosamente en CPU.

### 4.6 `runner` y observabilidad

CLI **compilada en C++17**: `inspect`, `validate`, `run`, `trace`, `bench`; son interfaces a implementar, no comandos existentes. Salida JSON estable con hashes, parámetros resueltos, backend efectivo, número de tokens, PP, TG, latencias por token, RSS/PSS, errores y marcadores de disponibilidad de sensores. Integrar en `ihlab` mediante un adaptador que ejecute el binario y lea JSON, sin llamadas por token a Python; para benchmarking usar los mismos prompts, modelos, temperatura y reglas de gates.

## 5. Diseño de kernels orientado a la UHD 620

### 5.1 Matvec de decode

Primero medir un matvec por tipo de tensor y shape real, no por una matriz idealizada. Despacho por filas/tiles, distribución en subgrupos 8/16/32 **solo si el dispositivo y el kernel lo anuncian**, lectura vectorizada compatible con alineación, acumulación en precisión que pase calidad, descompresión de escalas en registros y reducción determinista dentro de tolerancia. Preparar dos rutas: referencia sencilla y candidata. Repetir n=1, n=8, n=32 y bordes. El SG8 histórico aporta información de potencial, no se incorpora hasta explicar sus fallos paralelos.

### 5.2 Atención

Comparar atención simple en varios pasos con la referencia. Después comparar dos variantes: (a) materialización explícita de scores y softmax, útil como control; (b) kernel de atención por bloques que mantenga estados parciales en registros/local y reduzca despachos/tráfico. Validar causalidad, GQA, RoPE, longitud no múltiplo, cambios de bloque y precisión de acumulación. El perfil actual atribuye ~37 % de tiempo agregado de kernels TG64 a `flash_attn`, de modo que el experimento debe reportar también tiempo de pared y diferencias de implementación.

### 5.3 Lanzamientos y memoria

Registrar una línea temporal de cada token: CPU prepara, cola envía, GPU comienza/termina, CPU espera. Agrupar operadores solo cuando el mapa de tiempo señale que el coste de lanzamiento o sincronización es relevante. Mantener pesos y KV residentes cuando sea posible; evitar convertir pesos en cada token; medir caché, ocupación efectiva y ancho de banda sin confundir valor teórico de DDR4 con bytes observados. La GPU integrada comparte RAM y límites térmicos con CPU, así que offload parcial puede ganar o perder: medirlo como variante propia.

### 5.4 Especialización y portabilidad

Una capa genérica OpenCL sirve como control; perfiles de kernel especializados para Gen9/Gen9.5 se seleccionan por device ID, runtime, capacidades **comprobadas** y forma de trabajo. No trasladar automáticamente un tamaño de subgrupo o tile entre UHD 620, UHD 630 e Iris: cambian frecuencia, memoria disponible, subslices y límites térmicos. Autotuning solo entre variantes que pasan el test numérico y de concurrencia; cachear la elección por dispositivo/runtime/kernel/modelo/forma y repetirla cuando cambia cualquiera. Ninguna ruta presupone que Mesa Rusticl expone FP16 en esta GPU: el runtime utilizable documentado es NEO legacy1. Vulkan queda como posible backend futuro de la misma interfaz.

## 6. Secuencia de construcción

| Hito | Construcción | Prueba para continuar |
|---|---|---|
| M0 | Contratos, GGUF fijado, tokenización, baseline CPU/OpenCL 1B y presupuesto de RAM | Mismos IDs de entrada que llama.cpp; baseline y hashes disponibles |
| M1 | Harness C++ de operaciones, oráculos independientes y timeline CPU/GPU; un matvec simple | GPU real seleccionada; caso numérico y coste total medibles |
| M2 | Primer kernel candidato aislado; prueba dentro del backend ggml si es viable | Evidencia de impacto del kernel en modelo existente; decisión de seguir motor propio |
| M3 | Forward CPU trazable de una capa y del modelo, o adaptador nativo que exponga tensores equivalentes; grafo y KV | Logits por capa/paso, PPL y reset dentro del gate |
| M4 | OpenCL: matvec, norma, RoPE, residuales, atención, MLP y KV hasta completar prefill/decode | Logits, PPL/KL/tareas; GPU real sin fallback oculto |
| M5 | Adaptador `ihlab`, variantes de kernel y campañas independientes | ≥5 pares exploratorios y ≥10 confirmatorios, calidad correcta |
| M6 | 7B/8B Q4_K_M y sostenido 3–5 min | Presupuesto de memoria, temperatura y ventaja o rechazo documentados; el 8B ya validó el prefill contra un oráculo independiente y Qwen2.5-7B ejecuta pero falla el gate de calidad |

**Decisión de arquitectura en M2:** si el kernel mejorado en ggml ya entrega el beneficio buscado y el planificador existente no bloquea otros experimentos, seguir optimizando el backend existente. Si el timeline demuestra que el scheduler, la colocación de memoria o las sincronizaciones globales impiden avanzar, justificar el motor independiente con esa evidencia. Ambas rutas pueden compartir kernels y harness; no esperar al modelo completo M4 para decidir.

## 7. Protocolo de calidad y rendimiento

- **Correctitud por operación:** entradas sintéticas y tensores reales; ceros, extremos, bloques parciales, shapes no múltiples, distintas longitudes, concurrencia y repeticiones. Para rutas optimizadas, test que reproduce el fallo histórico de SG8 en paralelo.
- **Correctitud de modelo:** congelar GGUF, IDs de entrada, plantilla, BOS/EOS, posiciones, ctx, KV, batch y precisión; comparar logits por capa/paso, top-k, KL y PPL. Los tokens greedy pueden divergir cuando los dos logits mayores están casi empatados: registrar margen top-1/top-2 y señalar divergencia como diagnóstico, no exigir igualdad exacta en todos los prompts como gate único. Gate PPL +1 % frente a llama.cpp CPU del mismo modelo como límite del proyecto; declarar además tolerancias absolutas/relativas y tratamiento de valores cercanos a cero **antes** de ejecutar. Usar corpus de validación separado del corpus de ajuste y tareas deterministas. Confirmar que el procedimiento PPL calcula los mismos tokens y chunks en ambas rutas.
- **Rendimiento:** PP y TG separados, mismo prompt/tokens generados/ctx, carga fría y caliente separadas, pico de compilación distinto de RSS sostenido, ventana 3–5 minutos, al menos 10 pares independientes de confirmación alternando orden y temperatura inicial comparable. Definir TG como tokens generados entre dos timestamps nativos, excluyendo tokenización/carga/compilación e identificando si el primer token se incluye; reportar TTFT/TTFC aparte. Criterio inicial: mediana del cociente **pareado** de TG candidato/control ≥1,05 y límite inferior del IC bootstrap pareado >1,00, memoria pico comparable ≤+5 %. Registrar latencias por ventana para detectar degradación térmica y publicar también la diferencia con CPU y con el mejor control válido.
- **Atribución:** si la mejora procede de menos lanzamientos, mostrar reducción de llamadas/huecos; si procede de matvec, mostrar ahorro en kernel y tiempo de pared; si procede de KV/atención, demostrar que no cambia la secuencia. El perfilador no se usa para medir tok/s finales.

## 8. Riesgos de ingeniería

| Riesgo | Respuesta |
|---|---|
| Reescribir demasiado antes del primer token correcto | Una arquitectura/quantización/forma al inicio; API estrecha y M0–M3 como gates |
| Tokenizador o metadatos mal interpretados | Comparar IDs de tokens y manifiesto GGUF antes de depurar GPU |
| Matemática aparentemente correcta con degradación de PPL | Primera divergencia por capa, referencia CPU, PPL y KL |
| Falsa velocidad por caída a CPU | Registro del dispositivo real, estadísticas GPU, `unsupported` explícito |
| Altos costes de kernels pequeños | Timeline host/GPU y optimización del despacho solo si aparece en tiempo de pared |
| Multiplicar rutas y mantenimiento | Interfaz común, especializaciones con fallback comprobado, una familia inicial |
| Usar código externo sin revisar licencia | Registrar licencia y procedencia de parser, tokenizador y kernels; no copiar código incompatible |

## 9. Primera tarea concreta para OpenCode

Crear en C++17 el esqueleto del motor y el hito **M0**: elegir un GGUF Llama 3.2 1B Q4_K_M ya disponible, generar manifiesto de metadatos y tipos reales de tensor, tokenizar 10 prompts fijos y comparar IDs con llama.cpp. Añadir baselines CPU/OpenCL sobre ese modelo. Definir interfaces nativas `ModelReader`, `Tokenizer`, `ExecutionPlan`, `Backend`, `KVCache` y `TraceSink`, más formato JSON de evidencia; añadir tests de metadatos incompatibles y de tokenización. Separar `src/` (C++), `kernels/` (OpenCL C) y el adaptador de `ihlab` (Python, solo laboratorio). Compilar y ejecutar `inspect` sin Python. M1 implementa un harness numérico y de timeline para un matvec **antes** de obligar a reproducir todo el modelo en CPU. M2 compara ese kernel en el backend existente y decide si el motor independiente continúa.

### 9.1 Contratos que faltaban en v0.1

**Presupuesto de memoria.** Antes de crear un contexto, calcular y mostrar `pesos_mapeados`, `pesos_reempaquetados`, `activaciones`, `KV`, `scratch`, `caché_de_programas` y `pico_de_compilación`. No sumar virtualmente memoria compartida CPU/GPU como si fuesen dos VRAM independientes, pero registrar copias efectivas si existen. Si el modelo 7B con contexto solicitado supera el presupuesto disponible más reserva del sistema, abortar con error explícito. Registrar fallos de asignación, swap y páginas de memoria, nunca compensarlos silenciosamente descargando capas a CPU.

**GGUF y tokenizador.** Inspeccionar `general.architecture`, versión GGUF, versión de cuantización, lista real de tipos por tensor, orientación del tensor, offsets y alineación, metadatos de RoPE/contexto y vocabulario. Fijar un GGUF por hash. Distinguir prompt de texto, plantilla de chat y tokens de entrada: los tests de logits operan sobre secuencias explícitas de IDs; la prueba de tokenizador es separada. Rechazar metadatos incompatibles con error que incluya clave y valor.

**Fuente y licencias.** Declarar para cada módulo si es propio, enlazado o copiado; fijar commit y licencia de las dependencias. No diseñar una ABI basándose en la cabecera móvil de `master`. El mismo proceso de revisión se aplicará al GGUF/parser, tokenizador y cualquier kernel importado.

**Formatos de trazas.** Definir `trace_schema_version` y salida JSON de errores (`unsupported_model`, `unsupported_tensor_type`, `no_gpu`, `kernel_build_failed`, `quality_failed`, `out_of_memory`). Guardar checksum del modelo y build, driver, dispositivo, kernel, opciones de compilación, shapes, tipo de tensor, posiciones, secuencia de IDs y contadores de operaciones. Logits completos solo en muestras cortas de depuración para evitar escritura costosa durante benchmark. Host y dispositivo usan relojes diferentes: correlacionarlos explícitamente antes de sumar intervalos.

**Prefill/decode.** Implementar y medir por separado GEMM para prefill y matvec para decode, además del salto entre ambos. Una ruta correcta para `n=1` no cubre `pp128/pp512`; una matriz prefill no indica latencia de un token de decode. Registrar también elección de buffers, tipo del KV, número de capas en GPU y fallback por operación.

### 9.2 Cambios en la ficha experimental

| Campo | Contenido obligatorio |
|---|---|
| `baseline` | Mejor variante válida conocida para el **mismo GGUF** y control ADD f16 y CPU por separado |
| `model` | SHA-256, arquitectura y lista de tipos reales de tensor |
| `runtime` | ICD/driver/kernel, PCI ID, FP16/subgrupos por kernel, flags de compilación |
| `shape` | n, m, k, cuantización, longitud de contexto, batch, tamaño de grupo y tile |
| `quality` | Oráculos CPU independiente + llama.cpp, tolerancias predeclaradas, PPL/KL y corpus no usado en ajuste |
| `performance` | Tiempo de kernel y de pared separados, 5 pares de exploración, 10 pares independientes de confirmación |
| `decision` | Ganancia frente al mejor control, frente a CPU, coste de memoria, estabilidad y motivo de rechazo |

### 9.3 Revisión de precisión del estado heredado

Las cifras históricas de `flash_attn` ~37 % y `q5_0` ~34 % son del **tiempo agregado de kernels instrumentados en una carga TG64 determinada**, no porcentajes del tiempo de pared ni del GGUF 1B propuesto. El +12,68 % de exp-001 es una mejora GPU/GPU en sus campañas, no una predicción de este motor ni un resultado confirmado del 1B. La inestabilidad paralela del kernel SG8 bloquea su incorporación aunque su microbenchmark sea mejor. Un valor de OpenCL 3.0 o `cl_khr_fp16` en `clinfo` no demuestra que la implementación de un kernel compile ni que todos los subgrupos se admitan para esa forma.

## 10. Fuentes primarias para la implementación

- ggml, interfaz pública de backends: https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml-backend.h
- ggml, implementación de backends: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-backend-impl.h
- Especificación GGUF de ggml: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- Extensión Intel OpenCL de subgrupos: https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroups.html

Antes de implementar, fijar el commit de estas referencias. La documentación en ramas `master` puede cambiar y no equivale automáticamente al commit `6d8a8886fa44a4a404c58ace93052ea680193981` utilizado en las campañas históricas.
