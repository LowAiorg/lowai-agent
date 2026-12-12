# Análisis de lo conseguido y empaquetado Ubuntu (2026-12-03)

> **Instantánea del 2026-12-03.** El banco de entonces era Xeon E5-2650 v4 +
> Quadro K2200; el host de referencia actual es la UHD 620 y el estado vivo
> está en [`../../docs/ESTADO_ACTUAL.md`](../../docs/ESTADO_ACTUAL.md). Los
> números de campaña de este documento se conservan tal cual; las secciones de
> dependencias y paquete se actualizan para el artefacto 0.11.0.

## 1. Lo que hemos conseguido

### Host nuevo

El banco pasó de una iGPU Intel UHD 620 a un **Xeon E5-2650 v4** (12C/24T,
15 GB) con una **Quadro K2200** (4 GB). El motor ya no tiene una GPU Intel: la
ruta OpenCL se validó sobre NVIDIA Maxwell, que no anuncia `cl_khr_fp16` ni
subgrupos.

### CPU cuantizada

Se añadió `--backend cpu --cpu-quantized`:

- mantiene los bloques GGUF en RAM, sin expandir a float32;
- soporta Q3_K/Q4_K/Q6_K/Q8_0/Q5_0/Q5_1/Q4_0/Q4_1;
- AVX2+FMA con detección en runtime, OpenMP por filas;
- reutiliza cada fila durante el prefill y cada bloque en el tile de 8 tokens.

| Modelo | Memoria | Prefill | Decode |
|---|---:|---:|---:|
| Qwen2.5-3B Q4_K | 2,07 GB | 12,98 | 8,09 tok/s |
| Qwen2.5-7B Q4_K | 4,82 GB | 5,84 | 3,89 tok/s |
| Llama-3.1-8B Q4_K | 5,09 GB | 5,72 | 3,61 tok/s |
| Qwen2.5-7B Q3_K | 3,43 GB | 5,70 | 0,71 tok/s |

La PPL quedó validada: 7B Q4 `5,54337` vs `5,5620` de llama.cpp; 8B Q4
`4,97192` vs `5,0855`; 8B `compare-logits` top-1 12/12, KL 0,00111.

### OpenCL sobre K2200

- `IH_OPENCL_HALF_STORAGE=1` permite usar almacenamiento half sin
  `cl_khr_fp16`.
- Se corrigió RoPE NeoX de Qwen3 en la CPU.
- Dense 3B: 10–13 tok/s prefill y ~2,45 decode.
- Se validaron Llama-1B, SmolLM2, Qwen2.5-3B y Qwen3-0.6B con PPL/greedy
  equivalentes.

### MoE sin subgrupos

La K2200 no tiene subgrupos; se añadieron kernels de expertos de respaldo:

- 8 lanes por fila, reducción en memoria local;
- tile de hasta 8 tokens para reutilizar el bloque;
- Granite-3.1-3B-A800M vuelve a ejecutar a **14,07/7,58 tok/s**;
- PPL 5,22636, equivalente a la ruta histórica con subgrupos.

OLMoE no cabe en 4 GB.

### Q3_K 7B

Se implementó Q3_K completo (dequant, CPU, embedding, decode y prefill t8):

- Qwen2.5-7B Q3_K puro: 3,12 GiB;
- GPU 2,92/1,43 tok/s; CPU 5,70/0,71;
- PPL 13,9479 vs 13,9730 de llama.cpp (−0,18 %), sobre un modelo
  re-cuantizado desde Q4_K (calidad no representativa de un Q3_K desde F16).

### Estado y límites

- **241/241 tests** unitarios en esa fecha; hoy `main` mide **917/917** sin el
  GGUF SPM opcional.
- Lo que cabe: dense 3B con buena velocidad; 7B/8B por CPU cuantizada.
- Lo que no: 7B/8B Q4 en 4 GB; OLMoE; 13B+; Gemma 4/Qwen3.5 sin integrar
  (LFM2.5-24B-A2B y SmallThinker-21B-A3B sí se integraron el 2026-12-08).
- El offload de capas estaba diseñado entonces; se implementó en P2.2
  (2026-12-07, `--gpu-layers`/`--stream-layers`). Para 7B/8B el decode sigue
  siendo mejor en CPU cuantizada.

## 2. Dependencias del motor

### Runtime (binario empaquetado)

| Dependencia | Motivo | Nota |
|---|---|---|
| `libc6 >= 2.29` | glibc | Ubuntu 20.04+ |
| `libgomp1` | OpenMP | Paquete estándar |
| `libOpenCL.so.1` | loader OpenCL | `ocl-icd-libopencl1` |
| ICD/driver OpenCL | ejecutar en GPU | `intel-opencl-icd`, `mesa-opencl-icd`, `pocl`, NVIDIA… |
| Modelo `.gguf` | datos | no se empaqueta |

El paquete portable **no depende de ICU ni de libstdc++**: se enlazan
estáticamente. El kernel OpenCL va embebido en el binario; no necesita
`kernels/`.

Sin GPU, el motor funciona en CPU. La sonda `ihengine gpu` devuelve
`unavailable` si no hay plataforma/ICD.

### Build

| Herramienta | Uso |
|---|---|
| CMake ≥ 3.16 | configuración |
| Ninja o Make | build |
| GCC ≥ 9 / Clang con C++17 | compilador |
| `libicu-dev` | categorías Unicode del tokenizer |
| `ocl-icd-opencl-dev` + `opencl-headers` | cabeceras y loader OpenCL (opcional) |
| `libgomp` | OpenMP |

No hay dependencia de Python en el motor nativo. Python solo aparece en
herramientas de laboratorio (`tools/reference`, adaptadores).

## 3. Paquete Ubuntu

Se añadió `debian/` y `tools/build_deb.sh`. El paquete resultante es:

```text
dist/ihengine_0.11.0-1_amd64.deb   (~1,7 MB)
```

Contenido:

- `/usr/bin/ihengine`
- `/usr/share/man/man1/ihengine.1.gz`
- `/usr/share/doc/ihengine/README.md.gz`
- `/usr/share/doc/ihengine/docs/*.md`
- `/usr/share/doc/ihengine/copyright`

Dependencias declaradas por `dpkg-shlibdeps`:

```text
libc6 (>= 2.29), libgomp1 (>= 4.9),
ocl-icd-libopencl1 | libopencl1
```

Recomienda `curl | wget` para el subcomando `ihengine download`, que descarga
GGUF del catálogo o de Hugging Face y verifica la cabecera y el SHA-256.

### Por qué es portable entre LTS

- Se compila en **Ubuntu 20.04** (glibc 2.29).
- ICU y libstdc++ se enlazan estáticamente (`-DIH_STATIC_ICU=ON
  -DIH_STATIC_RUNTIME=ON`).
- Solo quedan glibc, libgomp y el loader OpenCL como dependencias dinámicas.
- Probado instalando el `.deb` en **20.04, 22.04 y 24.04**; ejecuta CPU y
  OpenCL en el host 24.04 con la K2200.

### Construir

```bash
cd "inference engine"
tools/build_deb.sh
# o manualmente en Ubuntu 20.04:
dpkg-buildpackage -b -uc -us
```

El script usa Docker `ubuntu:20.04`, instala las dependencias de build y deja
el `.deb` en `dist/`. El build estático tarda un par de minutos.

### Instalar / probar / desinstalar

```bash
sudo apt install ./dist/ihengine_0.11.0-1_amd64.deb
ihengine version
ihengine gpu
ihengine download --list
man ihengine
ihengine run --model /ruta/modelo.gguf --backend cpu --cpu-quantized \
  --prompt "Hello" --context 128 --max-new-tokens 8
sudo apt remove ihengine
```

### Límites de “cualquier Ubuntu”

- **20.04, 22.04 y 24.04:** soportados por el mismo `.deb`.
- **18.04 y anteriores:** no; glibc 2.27 y un toolchain C++17 más antiguo. Para
  esos habría que compilar en esa release o usar un formato con runtime propio.
- **Ubuntu futuro:** al ser forward-compatible con glibc, debería funcionar en
  versiones nuevas; conviene repetir el gate de instalación.
- Si se necesita un único artefacto para **cualquier distribución**, no un
  `.deb`, la vía es **AppImage/Flatpak/Snap** o un binario estático con musl.
  Un `.deb` siempre está atado a la ABI de la libc con la que se construye.

### Alternativas de distribución

1. **Un `.deb` por LTS** con ICU dinámica: más pequeño, pero más artefactos.
2. **Este `.deb` portable**: un artefacto para 20.04+; es el elegido.
3. **AppImage/Flatpak**: para cualquier distro, a costa de tamaño y runtime.
4. **Snap**: integración Ubuntu, pero requiere publicación y revisión.

### Licencia

El proyecto usa **Apache-2.0** desde el 2026-12-03 (texto en `LICENSE`).
`debian/copyright` lo declara y permite distribuir el paquete. ICU, Khronos y
los modelos conservan sus licencias.

## 4. Reproducir los gates

```bash
# CPU cuantizada 7B/8B
./build/ihengine perplexity --model ../workspace/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --backend cpu --cpu-quantized --corpus ../workspace/corpora/tinyshakespeare.txt \
  --context 128 --chunks 8

# OpenCL dense
IH_OPENCL_HALF_STORAGE=1 ./build/ihengine run --model ../workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  --prompt "Hello world" --backend opencl_gen9 --context 32 --max-new-tokens 2

# MoE
IH_OPENCL_HALF_STORAGE=1 ./build/ihengine bench --model ../workspace/models/moe/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf \
  --prompt "Hello world" --backend opencl_gen9 --context 64 --pp 32 --tg 8 --repeat 2

# Q3_K
IH_OPENCL_HALF_STORAGE=1 ./build/ihengine bench --model /tmp/opencode/Qwen2.5-7B-Instruct-Q3_K.gguf \
  --prompt "Hello world" --backend opencl_gen9 --context 64 --pp 32 --tg 8 --repeat 2
```
