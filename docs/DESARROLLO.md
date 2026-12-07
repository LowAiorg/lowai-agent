# Desarrollo y verificación de JULIA

Guía para compilar, probar, validar la evidencia SDD, empaquetar y publicar.
Para el uso de la aplicación, consulta [GUIA-USUARIO.md](GUIA-USUARIO.md).

---

## 1. Requisitos

- Rust 1.100.0 (`rust-toolchain.toml`).
- `build-essential`, `cmake`, `libssl-dev`, `clang`, `libclang-dev`,
  `pkg-config`.
- `dpkg-dev`, `binutils`, `fakeroot` para el `.deb`.
- `python3`, `python3-gi`, `gir1.2-gtk-3.0` para pruebas de interfaz.
- `python3-yaml` para validar workflows.
- CUDA opcional: `nvidia-cuda-toolkit` y `g++-12`.

La primera compilación de llama.cpp tarda bastante (decenas de minutos). En
local se pueden reutilizar las bibliotecas de `.build/libs-*` con
`LLAMA_LOCAL_LIBS`.

---

## 2. Compilar

```bash
# Backends CPU generic y AVX2
./compilar-portable.sh

# Backend CUDA (opcional)
JULIA_CUDA_ARCH=50 ./compilar-gpu.sh

# Vosk y modelo español
./preparar-voz.sh

# Ejecutar en desarrollo
./iniciar.sh

# Paquete .deb
./crear-deb.sh
```

Artefactos:

- `.build/julia-backend-generic`, `.build/julia-backend-avx2`,
  `.build/julia-backend-cuda`.
- `dist/julia-voz_<versión>_amd64.deb` y `.sha256`.

Variables:

| Variable | Efecto |
|---|---|
| `JULIA_BUILD_JOBS` | Paralelismo CMake/Cargo |
| `JULIA_CUDA_ARCH` | Arquitectura CUDA (`50` por defecto) |
| `JULIA_CUDA_HOST_CXX` | Compilador host CUDA (`/usr/bin/g++-12`) |
| `JULIA_BACKEND_GENERIC/AVX2/CUDA` | Backends precompilados |
| `JULIA_VOSK_LIB` / `JULIA_VOSK_MODEL` | Vosk y modelo |
| `JULIA_DEB_OUTPUT` | Salida del `.deb` |
| `JULIA_HOME` | Datos para `preparar-voz.sh`/`crear-deb.sh` |
| `LLAMA_LOCAL_LIBS` | Bibliotecas estáticas de llama.cpp |

`descargar-modelo.sh` descarga el Qwen2.5-0.5B por defecto; el modelo elegido
también se puede cambiar en Configuración o en `config.json`.

---

## 3. Pruebas

```bash
# Suite completa: backend, motor, Python, SDD y documentos
./scripts/ci/verify.sh

# Por partes
python3 -m unittest discover -s tests
cargo test --locked
(cd memvid-agent-core && cargo test --locked -- --test-threads=1)
cargo fmt --all -- --check
cargo clippy --locked
```

`MODEL_PATH` se comparte entre pruebas: ejecuta Rust con `--test-threads=1`.
Las pruebas que requieren GNOME, micrófono o un GGUF real se omiten.

Cobertura relevante:

- enrutado determinista y consultas múltiples;
- host con `/proc` y `/sys` simulados;
- archivos, proyectos, análisis de carpetas, shell, web y sandbox;
- confirmaciones, cancelación y rutas fuera del proyecto;
- conversaciones, títulos y migración;
- CUDA (detección, comando de instalación y bandera de aviso);
- backend Rust, catálogo, descarga y persistencia `.mv2`.

---

## 4. SDD y evidencias

El SDD y el plan de pruebas son el registro de compatibilidad y trazabilidad.
No los reescribas sin regenerar la evidencia: el validador comprueba la matriz
de 21 modelos, RF-01…RF-11, licencias, T3, almacenamiento y los hashes de los
logs.

```bash
python3 scripts/ci/check_sdd.py
python3 scripts/ci/check_sdd.py --strict-sources
python3 scripts/ci/check_sdd.py --self-test
./scripts/ci/check-docs.sh
```

Regenerar la evidencia (mantenedor):

```bash
python3 scripts/ci/record_julia_evidence.py
# Solo informes, sin repetir suites
python3 scripts/ci/record_julia_evidence.py --reports-only
```

`record_julia_evidence.py` ejecuta las suites y escribe:

- `docs/evidencias/continuacion-sdd-verificacion.json` (manifiesto),
- logs en `docs/evidencias/continuacion-sdd/`,
- `integracion-sdd-checks.json`,
- `continuacion-sdd-documentacion.json`.

`--strict-sources` falla si una fuente cambió desde la evidencia. Úsalo tras
regenerar y antes de publicar.

Validar el `.deb`:

```bash
python3 scripts/ci/check_deb_sdd.py dist/julia-voz_0.1.4_amd64.deb
python3 scripts/ci/check_deb_sdd.py --installed
```

---

## 5. Empaquetado

`crear-deb.sh`:

1. Comprueba backends, `libvosk.so` y el modelo Vosk.
2. Copia backends, módulos, Vosk y documentación a `/usr/lib/julia` y
   `/usr/share/julia`.
3. Instala lanzador, `.desktop`, AppArmor y documentación.
4. Calcula dependencias con `dpkg-shlibdeps`.
5. Genera control, `md5sums` y `.deb`.
6. Comprueba SDD, plan, manifiesto, informe, `julia-benchmark`, `julia-smoke` y
   `julia.py`.
7. Escribe el SHA-256.

El paquete declara:

- `Recommends: gnome-shell-extension-appindicator`
- `Suggests: libcudart12, libcublas12`

CUDA no se instala automáticamente; la app ofrece instalarlo.

---

## 6. Integración continua

| Workflow | Cuándo | Qué hace |
|---|---|---|
| `ci.yml` | push a `main`, PR, manual | Backend, motor y pruebas Python |
| `verify.yml` | tags `v*`, manual | `scripts/ci/verify.sh` con `--strict-sources` |
| `package.yml` | tags `v*`, manual | Backends CPU/CUDA, Vosk, `.deb`, validación y artefacto |

`package.yml` tiene el input `build_cuda` (por defecto `true`); en tags `v*`
compila CUDA siempre. En GitHub adjunta el `.deb` y `.sha256` a la release.
`.gitea/workflows/` replica `ci`, `verify` y `package`.

Antes de publicar:

```bash
./scripts/ci/verify.sh
python3 scripts/ci/check_deb_sdd.py
git push origin main
git push origin v0.1.4
```

---

## 7. Versionado y release

1. Actualiza la versión en `Cargo.toml` y `Cargo.lock`.
2. Actualiza referencias en README y docs.
3. Regenera la evidencia y ejecuta `verify.sh`.
4. Compila el `.deb` y valida con `check_deb_sdd.py`.
5. Commit, tag y push:

```bash
git tag -a v0.1.4 -m "JULIA 0.1.4"
git push origin main
git push origin v0.1.4
```

El tag dispara `Package .deb`: compila backends, prepara Vosk, genera el `.deb`,
lo valida y lo adjunta a la release de GitHub.

---

## 8. Contexto para un modelo

Para pasar el proyecto a un LLM:

```bash
scripts/export-context.sh minimal   # app + docs clave
scripts/export-context.sh app       # app, tests, scripts y CI
scripts/export-context.sh engine    # motor Rust
scripts/export-context.sh docs      # solo documentación
scripts/export-context.sh full      # todo el texto versionado
```

Salida por defecto: `dist/contexto-julia-<modo>.md`. El script excluye
`llama-cpp-turboquant`, `docs/evidencias`, `target`, `.build`, `dist`, binarios
y locks. Consulta [CONTEXTO-MODELO.md](CONTEXTO-MODELO.md) para tamaños,
estimación de tokens y archivos recomendados.

---

## 9. Estilo y convenciones

- Python: stdlib, sin dependencias externas en la app; `unittest`.
- Rust: edición 2024, `rustfmt`, `clippy --lib`.
- Mensajes de interfaz en español; nombres de código en inglés.
- Persistencia atómica y permisos restrictivos.
- No ejecutar texto del modelo; validar y confirmar.
- Las rutas de proyecto se resuelven y confinan.

---

## 10. Problemas de desarrollo

- **La primera compilación tarda:** usa `LLAMA_LOCAL_LIBS` o caché.
- **Falta `libclang`:** instala `libclang-dev`.
- **Enlaces rotos en docs:** `./scripts/ci/check-docs.sh`.
- **Evidencia con drift:** regenera con `record_julia_evidence.py`.
- **`.deb` sin CUDA:** compila `compilar-gpu.sh` antes de `crear-deb.sh`.
- **Paquete sin Vosk:** ejecuta `preparar-voz.sh` con `JULIA_HOME` de desarrollo.
- **Tag no publica:** revisa `package.yml` y los permisos de Actions.
