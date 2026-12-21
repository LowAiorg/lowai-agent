<div align="center">

# LowAI Agent

### Inteligencia artificial local · Privacidad · Autonomía controlada

**Agente de escritorio con inferencia local, memoria persistente y ejecución controlada de herramientas.**

[![LowAI](https://img.shields.io/badge/LowAI-Project-111111?style=for-the-badge)](https://lowai.org)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=for-the-badge)](LICENSE)
![Platform](https://img.shields.io/badge/Platform-Linux-FCC624?style=for-the-badge&logo=linux&logoColor=black)

![C++](https://img.shields.io/badge/C++-17-00599C?style=flat-square&logo=cplusplus)
![Rust](https://img.shields.io/badge/Rust-Backend-000000?style=flat-square&logo=rust)
![Qt](https://img.shields.io/badge/Qt-6-41CD52?style=flat-square&logo=qt&logoColor=white)
![OpenCL](https://img.shields.io/badge/OpenCL-Compute-red?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA-Optional-76B900?style=flat-square&logo=nvidia)
![GGUF](https://img.shields.io/badge/Models-GGUF-555555?style=flat-square)
![Memvid](https://img.shields.io/badge/Memory-Memvid-805AD5?style=flat-square)

---

[Web oficial](https://lowai.org/lowai-agent.html) ·
[Organización](https://github.com/LowAiorg) ·
[Arquitectura](#arquitectura) ·
[Inicio rápido](#inicio-rápido) ·
[Documentación](#documentación)

</div>

---

## Introducción

**LowAI Agent** es el agente local de escritorio del proyecto [LowAI](https://lowai.org).

Anteriormente denominado *Genesys Desktop Agent* (`genesys-da`), integra un motor de inferencia nativo, memoria persistente y un sistema de ejecución de herramientas bajo el control explícito del usuario.

El proyecto reúne en una misma aplicación la capacidad de conversar con modelos de inteligencia artificial, consultar conocimiento documental y ejecutar tareas sobre el entorno local.

> [!IMPORTANT]
> La inferencia se realiza localmente. El modo agente es opcional y dispone de permisos explícitos, validación y mecanismos de confirmación de herramientas.

## Capacidades principales

| Capacidad | Descripción |
| :--- | :--- |
| **Inferencia local** | Ejecución de modelos abiertos en formato GGUF. |
| **Computación heterogénea** | Backends CPU, AVX2, OpenCL y CUDA opcional. |
| **Memoria persistente** | Conversaciones y conocimiento mediante Memvid. |
| **RAG documental** | Recuperación de conocimiento desde documentos locales. |
| **Modo agente** | Ejecución de herramientas con permisos por capacidad. |
| **Interfaz nativa** | Aplicación de escritorio desarrollada en Qt 6. |
| **Integración** | API local compatible con OpenAI y soporte MCP. |
| **Interacción por voz** | Reconocimiento de voz opcional mediante Vosk. |

---

## Arquitectura

```mermaid
flowchart TB
    U["Usuario"]

    subgraph UI["Capa de presentación"]
        QT["Qt 6 / C++17"]
        CHAT["Chat e historial"]
        PERM["Permisos y confirmaciones"]
        VOICE["Voz opcional"]
    end

    subgraph CORE["Núcleo de LowAI Agent"]
        ENGINE["Motor de inferencia C++17"]
        RUST["Backend Rust"]
        AGENT["Planificador del agente"]
    end

    subgraph COMPUTE["Computación heterogénea"]
        CPU["CPU FP32"]
        AVX["AVX2 / OpenMP"]
        OCL["OpenCL Gen9.5"]
        CUDA["CUDA opcional"]
    end

    subgraph MEMORY["Memoria y conocimiento"]
        MEMVID["Memvid"]
        MV2["Almacenamiento .mv2"]
        RAG["RAG documental"]
        DOCS["PDF / EPUB / HTML"]
    end

    subgraph TOOLS["Herramientas controladas"]
        FILES["Archivos / Shell"]
        GIT["Git / Builds / Tests"]
        NET["Red / MCP"]
        SANDBOX["Sandbox Python"]
    end

    U --> QT
    QT --> CHAT
    QT --> PERM
    QT --> VOICE

    CHAT --> ENGINE
    QT --> RUST
    QT --> AGENT

    ENGINE --> CPU
    ENGINE --> AVX
    ENGINE --> OCL
    ENGINE --> CUDA

    RUST --> MEMVID
    MEMVID --> MV2
    RUST --> RAG
    DOCS --> RAG

    AGENT --> PERM
    PERM --> TOOLS

    classDef interface fill:#2563eb,color:#fff,stroke:#1d4ed8
    classDef core fill:#334155,color:#fff,stroke:#475569
    classDef compute fill:#166534,color:#fff,stroke:#15803d
    classDef memory fill:#6d28d9,color:#fff,stroke:#7c3aed
    classDef tools fill:#9a3412,color:#fff,stroke:#c2410c

    class QT,CHAT,PERM,VOICE interface
    class ENGINE,RUST,AGENT core
    class CPU,AVX,OCL,CUDA compute
    class MEMVID,MV2,RAG,DOCS memory
    class FILES,GIT,NET,SANDBOX tools
```

---

## Componentes

### 01 · Aplicación de escritorio

![Qt](https://img.shields.io/badge/Qt-6-41CD52?style=flat-square&logo=qt)
![C++](https://img.shields.io/badge/C++-17-00599C?style=flat-square)

Aplicación nativa desarrollada en **Qt 6 y C++17**.

- Interfaz de conversación.
- Selección y gestión de modelos.
- Historial de conversaciones.
- Configuración de permisos del agente.
- Confirmación de herramientas.
- Exportación de conversaciones.
- Reconocimiento de voz opcional.

### 02 · Motor de inferencia

![GGUF](https://img.shields.io/badge/Format-GGUF-555555?style=flat-square)
![OpenCL](https://img.shields.io/badge/Backend-OpenCL-red?style=flat-square)
![CUDA](https://img.shields.io/badge/Backend-CUDA-76B900?style=flat-square)

Motor de inferencia integrado en C++17, diseñado para ejecutar modelos GGUF aprovechando los recursos computacionales disponibles.

#### Backends computacionales

| Backend | Tecnología | Características |
| :--- | :--- | :--- |
| CPU | Float32 | Inferencia en CPU. |
| CPU cuantizada | AVX2 / OpenMP | SIMD y paralelismo multinúcleo. |
| GPU integrada | OpenCL Gen9.5 | Aceleración mediante GPU compatible. |
| GPU dedicada | CUDA | Compilación opcional. |

#### Gestión y optimización de modelos

| Funcionalidad | Implementación |
| :--- | :--- |
| Catálogo integrado | 24 modelos |
| Control de versiones | Revisión fijada |
| Verificación de integridad | SHA-256 |
| Descarga | Atómica |
| Caché KV | Reutilizable |
| Optimización adicional | TurboQuant |
| Control de generación | Corte de repeticiones |

```mermaid
flowchart LR
    A["Modelo GGUF"] --> B["Motor C++17"]
    B --> C["CPU FP32"]
    B --> D["AVX2 / OpenMP"]
    B --> E["OpenCL"]
    B --> F["CUDA"]
    C --> G["Inferencia"]
    D --> G
    E --> G
    F --> G
    G --> H["Tokens"]

    classDef model fill:#334155,color:#fff,stroke:#475569
    classDef compute fill:#166534,color:#fff,stroke:#15803d
    classDef output fill:#2563eb,color:#fff,stroke:#1d4ed8

    class A,B model
    class C,D,E,F compute
    class G,H output
```

### 03 · Memoria persistente y conocimiento

![Rust](https://img.shields.io/badge/Rust-Backend-black?style=flat-square&logo=rust)
![Memvid](https://img.shields.io/badge/Memvid-Persistent_Memory-805AD5?style=flat-square)
![RAG](https://img.shields.io/badge/RAG-Local_Knowledge-blue?style=flat-square)

El backend Rust y el sidecar Memvid proporcionan almacenamiento persistente para conversaciones y conocimiento documental.

- Memoria atómica en formato `.mv2`.
- Persistencia de conversaciones.
- Recuperación de conocimiento mediante RAG.
- Indexación de documentación.
- Reconstrucción de índices.
- API local compatible con OpenAI.

#### Fuentes de conocimiento

| Formato | Contenido |
| :--- | :--- |
| PDF | Documentos e informes |
| EPUB | Libros electrónicos |
| HTML | Documentación y contenido web |
| Libros de programación | Conocimiento técnico |

```mermaid
flowchart LR
    PDF["PDF"]
    EPUB["EPUB"]
    HTML["HTML"]
    BOOK["Libros técnicos"]

    PDF --> RAG["RAG documental"]
    EPUB --> RAG
    HTML --> RAG
    BOOK --> RAG

    RAG --> MEM["Memvid / .mv2"]
    MEM --> CTX["Recuperación de contexto"]
    CTX --> LLM["Modelo local"]
    LLM --> OUT["Respuesta"]

    classDef source fill:#334155,color:#fff,stroke:#475569
    classDef memory fill:#6d28d9,color:#fff,stroke:#7c3aed
    classDef output fill:#2563eb,color:#fff,stroke:#1d4ed8

    class PDF,EPUB,HTML,BOOK source
    class RAG,MEM,CTX memory
    class LLM,OUT output
```

### 04 · Modo agente

![Agent](https://img.shields.io/badge/Agent-Optional-334155?style=flat-square)
![Permissions](https://img.shields.io/badge/Permissions-Explicit-166534?style=flat-square)
![MCP](https://img.shields.io/badge/Protocol-MCP-555555?style=flat-square)

El modo agente amplía las capacidades del modelo mediante herramientas que permiten interactuar con el entorno local.

#### Catálogo de herramientas

| Categoría | Capacidades |
| :--- | :--- |
| **Sistema de archivos** | Operaciones sobre archivos. |
| **Shell** | Ejecución de comandos. |
| **Desarrollo** | Compilaciones y pruebas. |
| **Control de versiones** | Operaciones Git. |
| **Red** | Herramientas de comunicación. |
| **MCP** | Integración de herramientas externas. |
| **Sensores** | Acceso a sensores locales. |
| **Python** | Ejecución aislada mediante bubblewrap. |
| **Tareas** | Gestión de tareas persistentes. |

#### Control de ejecución

```mermaid
flowchart TD
    A["Petición del usuario"]
    B["Planificador"]
    C["Esquema JSON dinámico"]
    D["Validación de herramienta"]
    E{"¿Permiso concedido?"}
    F{"¿Requiere confirmación?"}
    G["Confirmación en Qt"]
    H{"¿Autorizada?"}
    I["Ejecución de herramienta"]
    J["Resultado"]
    K["Operación denegada"]

    A --> B
    B --> C
    C --> D
    D --> E
    E -->|No| K
    E -->|Sí| F
    F -->|Sí| G
    F -->|No| I
    G --> H
    H -->|Sí| I
    H -->|No| K
    I --> J

    classDef process fill:#334155,color:#fff,stroke:#475569
    classDef decision fill:#92400e,color:#fff,stroke:#b45309
    classDef success fill:#166534,color:#fff,stroke:#15803d
    classDef denied fill:#991b1b,color:#fff,stroke:#b91c1c

    class A,B,C,D,G process
    class E,F,H decision
    class I,J success
    class K denied
```

> [!NOTE]
> Los permisos se configuran por capacidad mediante `settings.ini`. El planificador utiliza esquemas JSON dinámicos, validación de herramientas y límites de bucle.

> [!CAUTION]
> Las herramientas de shell, archivos y red pueden modificar el entorno del usuario. Deben habilitarse únicamente las capacidades necesarias para cada tarea.

---

## Inicio rápido

### Dependencias de instalación · Ubuntu 26.04 LTS

En una instalación limpia y actualizada de Ubuntu 26.04 LTS, ejecuta el siguiente bloque para preparar el entorno de compilación de LowAI Agent. Incluye las herramientas de C++, Qt 6, Rust, OpenMP, OpenCL, Python y voz, así como las bibliotecas de desarrollo necesarias.

```bash
sudo add-apt-repository -y universe && \
sudo apt update && \
sudo apt install -y \
  build-essential gcc g++ clang libclang-dev \
  cmake ninja-build make pkg-config \
  git curl wget unzip ca-certificates \
  qt6-base-dev qt6-base-dev-tools \
  libicu-dev libzstd-dev zlib1g-dev \
  libssl-dev libsqlite3-dev \
  libomp-dev libopenblas-dev \
  ocl-icd-opencl-dev opencl-headers clinfo \
  libgl-dev libegl-dev libvulkan-dev \
  python3 python3-dev python3-pip python3-venv \
  libasound2-dev portaudio19-dev ffmpeg \
  rustup && \
rustup toolchain install 1.100.0 --component rustfmt && \
rustup default 1.100.0
```

> [!NOTE]
> La instalación de estas dependencias se ha comprobado en Ubuntu 26.04 LTS con Qt 6.10.2 y Rust 1.100.0. El proyecto requiere Qt 6.4 o superior y fija la versión de Rust en `rust-toolchain.toml`.
>
> Los paquetes OpenCL de desarrollo no sustituyen al controlador de la GPU. Para utilizar la aceleración OpenCL, instala el controlador compatible con tu hardware y comprueba su detección con `clinfo -l`. CUDA requiere dependencias adicionales y es opcional.

### Instalación local

Una vez instaladas las dependencias del sistema, ejecuta el siguiente comando desde la raíz del repositorio. La aplicación se instala en el entorno del usuario, sin necesidad de `sudo`.

```bash
./instalar-qt-inference-engine.sh
```

### Descarga de un modelo

Descarga un modelo GGUF pequeño con verificación de integridad.

```bash
./descargar-modelo.sh
```

### Iniciar la aplicación

Compila y ejecuta la interfaz Qt.

```bash
./iniciar.sh
```

### Reconocimiento de voz

Instalación opcional del sistema de voz basado en Vosk.

```bash
./preparar-voz.sh
```

---

## Compilación y distribución

### Variantes de compilación

| Variante | Comando | Descripción |
| :--- | :--- | :--- |
| Portable | `./compilar-portable.sh` | Backends Rust genérico y AVX2. |
| GPU | `./compilar-gpu.sh` | Backend CUDA con nvcc y g++-12. |

```bash
# Compilación portable
./compilar-portable.sh

# Compilación con CUDA
./compilar-gpu.sh
```

### Empaquetado e integración continua

| Componente | Tecnología |
| :--- | :--- |
| Distribución objetivo | Ubuntu |
| Instalación local | Sin sudo, una vez instaladas las dependencias del sistema |
| Empaquetado | CPack |
| Formato de distribución | `.deb` |
| Compilaciones | Portable / AVX2 / CUDA |
| Integración continua | GitHub / Gitea |

---

## Stack tecnológico

| Capa | Tecnología | Función |
| :--- | :--- | :--- |
| Presentación | Qt 6 | Interfaz de escritorio |
| Inferencia | C++17 | Motor de ejecución |
| Backend | Rust | Servicios locales |
| Modelos | GGUF | Formato de modelos |
| CPU | AVX2 / OpenMP | Aceleración computacional |
| GPU | OpenCL / CUDA | Inferencia acelerada |
| Memoria | Memvid | Persistencia de conocimiento |
| Recuperación | RAG | Contexto documental |
| API | Compatible con OpenAI | Integración local |
| Herramientas | MCP | Extensibilidad del agente |
| Aislamiento | bubblewrap | Sandbox Python |
| Voz | Vosk | Reconocimiento de voz |
| Distribución | CPack | Empaquetado |

---

## Documentación

### Software Design Documents

| Documento | Contenido |
| :--- | :--- |
| [SDD maestro](docs/SDD-MAESTRO.md) | Arquitectura, latencia, caché KV, matmuls, evaluación y mediciones. |
| [SDD del modo agente](docs/SDD-AGENTE.md) | Herramientas, permisos y seguridad. |
| [SDD de pendientes](docs/SDD-PENDIENTES.md) | Prioridades P-01…P-20 y M-01…M-06 con evidencia. |

### Investigación y modelos

| Documento | Contenido |
| :--- | :--- |
| [SmolLM3 en OpenCL](docs/SMOLLM3-OPENCL.md) | Documentación técnica del modelo en OpenCL. |
| [DeepSeek-Coder-V2-Lite](docs/DEEPSEEK-V2.md) | Documentación técnica del modelo. |

### Trazabilidad

| Recurso | Contenido |
| :--- | :--- |
| [Registro histórico](docs/REGISTRO-HISTORICO.md) | Evolución del proyecto. |
| [Evidencias](docs/evidencias/) | Evidencias técnicas y de desarrollo. |

---

## Licencia

LowAI Agent se distribuye bajo la licencia **Apache License 2.0**.

Consulta el archivo [LICENSE](LICENSE) para más información.

Los componentes de terceros conservan sus respectivas licencias.

---

<div align="center">

### LowAI

**Inteligencia artificial local y aprovechamiento de los recursos existentes.**

[lowai.org](https://lowai.org) ·
[GitHub](https://github.com/LowAiorg)

![Local AI](https://img.shields.io/badge/Local_AI-111111?style=for-the-badge)
![Open Source](https://img.shields.io/badge/Open_Source-111111?style=for-the-badge)
![User Control](https://img.shields.io/badge/User_Control-111111?style=for-the-badge)

</div>
