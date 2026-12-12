# SDD — Rendimiento portable de ihengine

**Estado:** Fase 1 entregada; Fase 2 (Q8_K AVX2) implementada en `main` ·
**Fecha:** 2026-12-02 · **Actualizado:** 2026-12-08 · **Base:** ihengine 0.11.0

## 1. Objetivo

Mejorar el rendimiento del motor en el Xeon E5-2650 v4 + Quadro K2200 y conservar los caminos funcionales del Core i5-8265U + UHD 620. Medir por separado la latencia de procesamiento del prompt, el decode de una conversación y el consumo de memoria. El primer hito es acelerar el decode CPU de Qwen2.5-7B Q4_K_M sin degradar calidad ni compatibilidad.

> **Host actual (2026-12-08):** la UHD 620 es el banco de referencia; los
> resultados K2200 se conservan como históricos. La Fase 2 ya está en `main`
> (dot Q4_K/Q6_K × Q8_K, +35–78 % decode en 7B), pendiente de campaña pareada
> en host idle.

El 40–42 % histórico corresponde a GEMV OpenCL de decode en la UHD 620 frente a su lectura pura medida. Sirve de referencia para esa ruta. Cada dispositivo tendrá su propio límite medido y sus propias comparaciones.

## 2. Contratos y selección de rutas

| Entrada | Comportamiento |
|---|---|
| CPU float32 | Mantenerla como referencia numérica y ruta explícita. |
| CPU cuantizada | Conservar tipos GGUF admitidos y el camino escalar. Detectar AVX2/FMA en ejecución y habilitar kernels especializados por tipo. |
| OpenCL UHD 620 | Mantener variantes actuales y seleccionar subgrupos y FP16 solo si el dispositivo y el controlador satisfacen los requisitos del kernel. |
| OpenCL K2200 | Mantener el camino sin subgrupos y el control explícito de almacenamiento half. Verificar soporte y presupuesto de memoria antes de cargar el grafo. |

Mantener CLI, GGUF, tokenizadores y formatos de salida existentes. Los nuevos campos de diagnóstico deben ser aditivos. Las solicitudes explícitas de backend conservan su semántica y los casos incompatibles devuelven un error con la causa. Mantener `IH_CPU_THREADS`, `IH_CPU_NO_AVX2` e `IH_OPENCL_HALF_STORAGE`. El paquete debe conservar la ISA base y los entornos Ubuntu declarados. Compilar las funciones especializadas con atributos o unidades de compilación específicas, con el despacho fuera de los bucles de filas. Cualquier requisito nuevo de ISA se comprobará de forma independiente.

## 3. Implementación

### Fase 1 — Línea base y configuración CPU

- Registrar host, topología, afinidad, frecuencias, compilador, controlador, hash de GGUF y binario, contexto y backend efectivo. Medir lectura sostenida fuera de caché por número de hilos en CPU y lectura residente en GPU. Medir RSS/VRAM durante la carga y durante el decode.
- Comparar ihengine y una revisión fijada de llama.cpp con el mismo GGUF, tokens de entrada, contexto efectivo y configuración comparable. Empezar por Qwen2.5-7B Q4_K_M y Llama 3.1-8B Q4_K_M en el Xeon. Probar 4/8/12/24 hilos en Xeon y 2/4/8 en el i5, cuando esté disponible. Añadir afinidad por núcleos físicos como variante de la prueba. Conservar el valor indicado por el usuario.
- Publicar inicialmente el mejor ajuste medido como configuración reproducible del host. Cambiar el valor por defecto solo con evidencia de ambos equipos. Medir tiempos de GEMV, atención y regiones OpenMP antes de rediseñar el paralelismo.

### Fase 2 — Decode CPU

- En `weights.cpp`, prototipar Q4_K × Q8_K con dot entero AVX2. Cuantizar la activación una vez por entrada a GEMV y compartirla entre filas. Mantener el control AVX2 con activación float y el escalar. Cubrir escalas, mínimos y salidas extremas con los oráculos existentes. Aplicar el camino candidato exclusivamente a las formas y tipos validados. Un GGUF mixto mantiene el despacho de Q6_K y de los demás tipos.
- Si la traza muestra un coste material por regiones OpenMP, probar una región de ejecución reutilizable como cambio independiente. Comprobar determinismo, aislamiento entre sesiones y configuración de hilos.
- Medir prefill aparte. Abrir una optimización de lote solo si el perfil del prompt la justifica.

### Fase 3 — OpenCL por capacidades

- UHD 620: usar Q4_K de Llama 3.2 1B como primer caso. Comparar lectura con el mismo patrón de accesos, desempaquetado y GEMV completo. Probar subgrupo 16 frente a 8 con cargas pequeñas por lane. Si el patrón restringe la lectura, probar un layout preparado al cargar un tensor antes de extenderlo al grafo. Registrar coste de preparación y memoria.
- K2200: medir SmolLM2 Q8_0 y Granite MoE. Perfilar el fallback sin subgrupos, las reducciones locales y los huecos entre despachos. Evaluar variantes compatibles con almacenamiento half sin asumir aritmética FP16. Validar también dense 3B como regresión.
- Mantener 7B/8B Q4_K_M en CPU en el Xeon como configuración inicial. Condicionar un piloto de offload a una estimación con tiempos medidos por capa, transferencias y memoria, seguida de una prueba pareada frente a CPU.

## 4. Validación y promoción

| Dimensión | Criterio propuesto |
|---|---|
| Calidad | Pasar tests existentes, gate de operadores, tokenizer y comparación de logits. Para variantes que cambian aritmética, medir PPL contra el mismo GGUF y corpus, con objetivo de degradación relativa ≤1 % en al menos 32 chunks por modelo centinela. Registrar KL y divergencias greedy con los umbrales de logits ya definidos para la campaña. |
| Rendimiento | Al menos diez pares alternados tras calentamiento. Medir pp128/pp512 y tg128 por separado y registrar el contexto al comenzar decode. Informar mediana, dispersión e IC95 del ratio pareado. Repetir el candidato en ventana sostenida de 180 s. |
| Ganancia | Promover el primer candidato de CPU con ≥10 % de mejora mediana en decode del 7B en Xeon e IC95 por encima de 1,0. Cualquier caída superior al 3 % en las cargas centinela, confirmada al repetir, impide activarlo por defecto en la ruta afectada. |
| Compatibilidad | Probar Xeon CPU y K2200, i5 CPU y UHD 620, CPU escalar forzada y arranque sin OpenCL disponible. Cubrir instalación del paquete y selección de backend. Si falta el equipo i5, dejar la compatibilidad de hardware pendiente y mantener el candidato experimental. |
| Memoria | Confirmar 7B/8B en CPU sin swap en el Xeon y ejecución de los modelos centinela de la K2200 dentro de VRAM, con contexto documentado y sin errores de asignación. |

El 50 % de lectura efectiva en GEMV Q4_K de la UHD 620 es una meta exploratoria. La promoción depende de tokens/s de extremo a extremo y de los gates de calidad.

## 5. Entrega y reversión

Cada candidato se integra con su control seleccionable y registra kernel, hilos y motivo de selección en la evidencia del benchmark. Promover por combinación validada de backend y capacidades. Ante regresión, retirar la selección por defecto y repetir la campaña con el control. La primera entrega de implementación debe incluir la línea base reproducible y el barrido de hilos antes de cambiar kernels.

## Referencias del repositorio

- [Procedencia de la copia integrada](ORIGIN)
- [Línea base reproducible y barrido de hilos](docs/BASELINE_PORTABLE_20261202.md)
- [CPU cuantizada y resultados de partida](docs/CPU_CUANTIZADA_7B_8B_20261202.md)
- [SDD de decode Gen9 y medición ROOF-02](docs/SDD_OPTIMIZACION_DECODE_GEN9.md#L495)
- [README del motor](README.md)
