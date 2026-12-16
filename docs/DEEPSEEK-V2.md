# DeepSeek-Coder-V2-Lite-Instruct en Genesys

## Uso y alcance a 16 de diciembre de 2026

Seleccionar **inference-engine**, el modelo **DeepSeek-Coder-V2-Lite-Instruct**
y **Motor → Dispositivo → CPU** u **OpenCL (GPU Intel)**. Automático usa
CPU para este modelo. La selección de dispositivo se toma al abrir el motor.
El GGUF de [LM Studio en Hugging Face](https://huggingface.co/lmstudio-community/DeepSeek-Coder-V2-Lite-Instruct-GGUF/tree/81793aca588452deb110103ff5400cc32c44e7f9)
se registra como `deepseek-coder-v2-lite`. Se eligió Q4_K_M para el equipo
de 22 GiB de RAM. Son 10 364 416 768 bytes, con SHA-256 verificado
`603bd3f8a0281d16571da7c08bd661ee17ff0d1be6fcbd1b42242da257ef0bb8`.
Los pesos permanecen fuera del repositorio distribuible.

[El ejecutable de inferencia](../qt/engine/main_ih.cpp) consulta
`general.architecture` del GGUF. Para `deepseek2` utiliza la implementación
de MLA y mezcla de expertos de llama.cpp incluida en el árbol, a través
de [la sesión compartida](../qt/engine/main.cpp). El nombre del archivo
puede cambiar. El protocolo informa del motor real, el dispositivo, la
preparación de la entrada, los tokens generados y la causa de parada.
Se usa la plantilla del archivo. Cada turno vuelve a procesar el historial.
Esta ruta admite chat, código, título y planificación. No dispone de
borrador especulativo, caché entre turnos ni la acción de ranking de la
sesión nativa.

En CPU se desactiva la copia para reordenar pesos que en esta máquina
reservaba 5575,57 MiB adicionales. En OpenCL se selecciona expresamente
el dispositivo y se mantienen en CPU los expertos enrutados. La UHD 620
no admite todas sus operaciones `MUL_MAT_ID` en los formatos del archivo.
Si el backend no está disponible, la selección explícita devuelve error.
Se desactivaron los kernels exclusivos de Adreno y se limitó el grupo GLU
al máximo admitido por el kernel. El tamaño fijo de 512 provocaba el
error OpenCL −54 en la Intel.

## Pruebas reales

Se usaron cuatro hilos y temperatura cero. El banco verificó la respuesta
en streaming y la parada natural de la pregunta sobre `sum([2, 3, 5])`.
La segunda petición pidió una función de Python por la acción `code`.
Los dos motores devolvieron el mismo texto, longitud y motivo de fin para
cada caso. Los tiempos excluyen la carga del modelo.

| Caso | Dispositivo | Contexto / lote | Entrada / salida | Preparación | Generación |
|---|---|---|---|---:|---:|
| Chat | CPU | 512 / 64 | 105 / 3 | 8,64 s | 0,54 s |
| Chat | OpenCL + CPU | 512 / 64 | 105 / 3 | 19,34 s | 1,72 s |
| Código | CPU | 2048 / 256 | 76 / 17 | 3,72 s | 2,52 s |
| Código | OpenCL + CPU | 2048 / 256 | 76 / 17 | 15,09 s | 13,86 s |

El chat respondió `10`. En código ambas salidas fueron las siguientes.

```python
def cuadrado(x):
    return x * x
```

El registro de OpenCL mostró 681,97 MiB de pesos en GPU, 540 MiB de KV
con contexto 2048 y 54 particiones del grafo. En esta petición la CPU
alcanzó 6,74 tokens/s y OpenCL híbrido 1,23. Son muestras individuales
cortas, sensibles a la carga del escritorio. Se recomienda CPU en este
equipo. Queda por medir el coste de los intercambios al pasar de los
expertos en CPU a las proyecciones en GPU. La campaña de 1024 tokens
corresponde a [SmolLM3](SMOLLM3-OPENCL.md).

## Reproducción

Usar una compilación desde fuentes con el SDK OpenCL. Una biblioteca
precompilada solo para CPU en `GENESYS_LLAMA_LIB_DIR` carece de ese
backend. Las opciones de instrucciones x86 corresponden al equipo probado.

```bash
build=.build/deepseek
cmake -S qt -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DGENESYS_LLAMA_LIB_DIR= -DGGML_OPENCL=ON \
  -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_EMBED_KERNELS=ON \
  -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_SSE42=ON
cmake --build "$build" --parallel 4 --target genesys-da-qt engine-catalog-test
export GENESYS_TEST_DEEPSEEK_V2="$HOME/.local/share/genesys-da/models/deepseek-coder-v2-lite.gguf"
ctest --test-dir "$build" -R 'engine-catalog|inference-deepseek-v2' --output-on-failure
```

La [prueba de integración](../qt/tests/deepseek_v2.py) se omite si falta
la variable del modelo. En equipos sin OpenCL se puede compilar con
`-DGGML_OPENCL=OFF` y seleccionar solo la prueba `inference-deepseek-v2-cpu`.
