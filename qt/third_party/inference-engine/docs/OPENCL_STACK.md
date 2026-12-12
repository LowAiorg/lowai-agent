# Pila OpenCL: cabeceras, cargador y driver

> **Actualizado 2026-12-08.** Host de referencia: UHD 620 con **NEO legacy1
> 24.35 aislado** en `/home/x/opt/neo-legacy-2435`; el sistema tiene NEO 23.43.
> El bloque de Xeon + K2200 es histórico. Estado vivo en
> [`../../docs/ESTADO_ACTUAL.md`](../../docs/ESTADO_ACTUAL.md).

Hay que separar tres piezas que no se actualizan juntas:

| Capa | Qué aporta | Dónde está en este host |
|---|---|---|
| Cabeceras Khronos | Tipos, constantes y prototipos `CL/*.h` | `/usr/include/CL` (Ubuntu) o `~/opt/opencl-headers/include/CL` (main) |
| Cargador ICD | `libOpenCL.so.1`, lee `/etc/OpenCL/vendors` y carga el ICD | `ocl-icd-libopencl1` 2.3.2 |
| Driver/ICD Intel | Compila los kernels OpenCL C y ejecuta en la GPU | `/etc/OpenCL/vendors/intel.icd` → `/usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so` |

El driver instalado es el Intel Compute Runtime/NEO de Ubuntu:

| Paquete | Versión |
|---|---|
| `intel-opencl-icd` | `23.43.27642.40-1ubuntu3` |
| `libigc1` / `libigdfcl1` | `1.0.15468.25-2ubuntu0.1` |
| `libopencl-clang14` | `14.0.0-4build2` |
| `ocl-icd-libopencl1` | `2.3.2-1build1` |
| `ocl-icd-opencl-dev` | `2.3.2-1build1` |
| `opencl-headers` | `3.0~2023.12.14-1` |

El dispositivo reporta:

```text
Platform:       Intel(R) OpenCL Graphics
Device:         Intel(R) UHD Graphics 620
Device Version: OpenCL 3.0 NEO
Driver Version: 23.43.027642
OpenCL C:       1.2
```

## Identificar lo que se está usando

```bash
clinfo | grep -E 'Platform Name|Platform Version|Device Name|Device Version|Driver Version|OpenCL C'
ls -l /etc/OpenCL/vendors
cat /etc/OpenCL/vendors/intel.icd
ldd build/ihengine | grep -i opencl
grep -E 'OpenCL_INCLUDE_DIR|OpenCL_LIBRARY' build/CMakeCache.txt
```

`ihengine gpu` imprime la misma información desde el propio motor.

## Cabeceras main en un prefijo aislado

`tools/opencl_headers_bootstrap.sh` clona Khronos `OpenCL-Headers`, compila su
proyecto CMake e instala solo las cabeceras en `~/opt/opencl-headers`. No toca
`/usr/include/CL`, el cargador ni el driver.

```bash
cd "inference engine"
tools/opencl_headers_bootstrap.sh
# para actualizar un clon existente a origin/main:
OPENCL_HEADERS_UPDATE=1 tools/opencl_headers_bootstrap.sh
```

Equivale a:

```bash
mkdir -p ~/src && cd ~/src
git clone https://github.com/KhronosGroup/OpenCL-Headers.git
cd OpenCL-Headers
cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$HOME/opt/opencl-headers"
cmake --build build --target install
```

Revisión usada en la validación del 2026-11-29:

```text
82f60316cc142e7b21dc1d8983b26de18858fbd9
82f6031 2026-10-22 don't include altivec.h on GCC (#321)
```

Las cabeceras main declaran OpenCL 3.1 por defecto. El motor fija
`CL_TARGET_OPENCL_VERSION=300` en `CMakeLists.txt` para que el código compile
contra la API 3.0 que realmente ofrece el driver NEO, sin exponer llamadas
3.1 que el ICD no soporta.

## Compilar contra ellas

Se usa un directorio de build separado; el build normal sigue usando las
cabeceras de Ubuntu.

```bash
cd "inference engine"
cmake -S . -B build-opencl-headers -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DOpenCL_INCLUDE_DIR="$HOME/opt/opencl-headers/include"
cmake --build build-opencl-headers -j"$(nproc)"
```

Comprobaciones:

```bash
grep OpenCL_INCLUDE_DIR build-opencl-headers/CMakeCache.txt
ldd build-opencl-headers/ihengine | grep -i opencl
./build-opencl-headers/ihengine_tests
./build-opencl-headers/ihengine gpu
M=../workspace/models/SmolLM2-135M-Instruct-Q8_0.gguf
./build-opencl-headers/ihengine kernels --model "$M"
```

Resultado de la última validación: compila sin errores, enlaza contra el
`libOpenCL.so.1` del sistema, `72/72` tests y gate de kernels del modelo
`27/27` (SmolLM2 Q8_0). Un `run` de SmolLM2 Q8_0 con «Hello world» da logits
`max abs 0` y los mismos tokens que el binario de `build/` (786 lanzamientos
en ambos). El ICD efectivo sigue siendo NEO 23.43.027642.

## Qué no cambia

- No acelera la inferencia por sí solo.
- No actualiza el compilador de kernels (`libigc`/`libigdfcl`) ni el driver.
- No cambia la versión de OpenCL C del dispositivo (1.2).
- El cargador ICD sigue siendo `ocl-icd`; el driver sigue siendo el paquete
  `intel-opencl-icd` de Ubuntu.

Para actualizar el runtime habría que sustituir el ICD/driver (por ejemplo,
un NEO más nuevo empaquetado o compilado), y eso se valida aparte con
`clinfo`, `ihengine gpu` y los gates numéricos. Los builds de NEO/llama.cpp
que haya en `../workspace/builds/` no se usan salvo que se active su ICD de
forma explícita.

La matriz NEO×IGC (23.43/24.35 × 1.0.15468/1.0.17537) muestra que NEO 24.35
exige IGC 1.0.17537 para compilar los kernels y que la pérdida de prefill
sigue al IGC, no a NEO. Host Dell Latitude 3400 con la ventilación taponada
por la mesa: los tok/s absolutos no son comparables entre sesiones; usar
ratios pareados. Detalle:
[`../../docs/OPENCL_STACK.md`](../../docs/OPENCL_STACK.md).

## Host Xeon E5-2650 v4 + Quadro K2200 (histórico, 2026-12-01)

El host de banco de esa campaña no tenía GPU Intel. La pila efectiva era:

| Pieza | Valor |
|---|---|
| GPU | NVIDIA Quadro K2200 (GM107, Maxwell) |
| Driver | `nvidia-driver-580` 580.178.04 (DKMS) |
| OpenCL | NVIDIA CUDA 3.0, OpenCL C 1.2 |
| Límite | no anuncia `cl_khr_fp16` ni subgrupos |

Dos opt-ins de laboratorio, ambos desactivados por defecto:

- `IH_OPENCL_ALLOW_CPU=1` permite seleccionar un dispositivo OpenCL de CPU
  (PoCL) en hosts sin GPU Intel. Sin la variable el motor sigue siendo GPU-only.
- `IH_OPENCL_HALF_STORAGE=1` compila los kernels cuantizados con
  `-DENABLE_FP16` cuando el dispositivo no anuncia `cl_khr_fp16` pero acepta
  cargas half mediante `vload_half` (caso de NVIDIA Maxwell). Los kernels MoE
  Intel quedan fuera porque requieren subgrupos.

Con la K2200 el gate pasa 29/29 en Q8_0 y 49/49 en un Q4_K_M mixto, con PPL y
greedy idénticos a CPU. Detalle y cifras en
[`RENDIMIENTO_XEON_K2200_20261201.md`](RENDIMIENTO_XEON_K2200_20261201.md).
