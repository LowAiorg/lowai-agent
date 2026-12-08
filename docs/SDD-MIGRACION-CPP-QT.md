# SDD: migración y rediseño de JULIA con C++ y Qt

**Estado:** propuesta de trabajo; implementación y aceptación incompletas.  
**Fecha:** 8 de diciembre de 2026.  
**Plataforma objetivo inicial:** Ubuntu 24.04 amd64 con GNOME, Wayland y X11.  
**Decisión:** C++ y Qt 6 para el código propio de la aplicación; la vista previa
usa temporalmente el backend Rust existente. Las bibliotecas de terceros no se
reescriben por el mero hecho de estar implementadas en otro lenguaje.

## 1. Objetivo y alcance

Conservar las capacidades del MVP local y llevarlas a una aplicación C++/Qt
con una interfaz adaptada a Ubuntu, accesible y con transiciones cuidadas. La
versión Qt no sustituirá la aplicación existente hasta superar los criterios
de aceptación de este documento. No se perderán ni sobrescribirán datos del
usuario durante el desarrollo o la migración.

La referencia funcional inicial es el código y las pruebas del MVP; sus
resultados históricos no certifican la nueva implementación. El
[SDD de modelos anterior](SDD-COMPATIBILIDAD-Y-BENCHMARK.md) conserva evidencia
específica del motor actual y no se sustituye hasta trasladar sus comprobaciones.

## 2. Arquitectura prevista

```text
Interfaz Qt (ventana, conversación, ajustes, accesibilidad)
    ↓ señales / comandos tipados
Aplicación C++ (estado, conversaciones, agente y herramientas)
    ↓ interfaces internas; trabajo pesado fuera del hilo visual
Motor C++ (inferencia, memoria, catálogo y recuperación)
    ↓
llama.cpp / memoria compatible / Vosk / servicios del sistema
```

Durante la transición, `qt/src/backend.*` adapta el protocolo JSON del motor
Rust y del nuevo `julia-engine-cpp` experimental. Mantener el límite de proceso durante la transición facilita aislar fallos;
no obliga a conservarlo en el producto final. El formato y la compatibilidad de
la memoria Memvid deben demostrarse antes de sustituir su implementación.

El despliegue anclado exactamente al icono del panel en GNOME/Wayland requiere
un prototipo específico del escritorio. Una extensión GNOME normalmente usa
JavaScript, por lo que queda pendiente la elección entre ese componente y la
restricción de un solo lenguaje. La alternativa debe ser una ventana Qt
utilizable sin extensión. No se afirma que la vista previa ya cumpla el anclaje.

## 3. Requisitos y aceptación

| ID | Requisito | Criterio de aceptación |
| --- | --- | --- |
| QT-01 | Chat local | Enviar texto y recibir respuestas UTF-8 del modelo; el historial pertinente llega una sola vez y la interfaz no se bloquea. |
| QT-02 | Arranque y fallos | Indicar descarga, carga, disponibilidad y error; permitir recuperar el motor y conservar el mensaje pendiente. |
| QT-03 | Conversaciones | Crear, listar, seleccionar, guardar y recuperar conversaciones y títulos; preservar orden y contenido. |
| QT-04 | Migración | Leer datos del MVP y migrarlos sin pérdida, con copia de seguridad, permisos y recuperación ante interrupción; repetir sin duplicar. |
| QT-05 | Herramientas y agente | Crear herramientas para archivos y proyectos, con lectura y escritura controladas, y un agente que pueda solicitarlas; conservar límites, cancelación y confirmaciones. No añadir órdenes fijas de red, hora u otras consultas de equipo por ahora. |
| QT-06 | Voz | Grabar solo bajo acción explícita, transcribir localmente y ofrecer salida hablada con control visible. |
| QT-07 | Modelos y hardware | Seleccionar catálogo o modelo existente; verificar descarga, configurar inferencia y CPU/CUDA, mostrar errores sin cambio silencioso de dispositivo. |
| QT-08 | Memoria y conocimiento | Conservar recuperación, indexación y compatibilidad demostrada con la memoria existente; no confundir aprendizaje documental con entrenamiento de pesos. |
| QT-09 | Diseño y accesibilidad | Disposición adaptable, tema claro/oscuro, teclado y etiquetas accesibles; animaciones respetan preferencias del sistema. |
| QT-10 | Panel | Al pulsar el icono se abre/cierra la conversación junto al icono cuando la integración de escritorio lo permita; documentar y probar el comportamiento alternativo. |
| QT-11 | Datos y privacidad | Procesar conversaciones y audio localmente; proteger archivos sensibles y comunicar las operaciones de red explícitas. |
| QT-12 | Entrega | `.deb` instalable y desinstalable en Ubuntu objetivo; conserva datos, incluye licencias y documenta dependencias. |
| QT-13 | Paridad | No retirar el MVP ni declarar migración completa sin verificar todos los requisitos aplicables en el producto empaquetado. |

## 4. Seguridad y datos

- El modelo propone acciones: el código valida esquemas, rutas y límites; nunca
  ejecuta libremente una respuesta del modelo.
- Las operaciones sensibles requieren confirmación explícita. Mantener los
  controles de confinamiento de proyectos, credenciales, shell y sandbox; probar
  enlaces simbólicos, rutas salientes, cancelación y errores de E/S.
- Las conversaciones usan directorios privados y archivos privados; escritura
  atómica y sincronización apropiada, errores visibles y recuperación sin
  sobrescribir datos corruptos. No prometer durabilidad sin probarla.
- Los archivos de pruebas usan rutas temporales. La vista previa tiene historial
  independiente, pero el backend puede utilizar el `JULIA_HOME` real: no iniciar
  simultáneamente ambos motores con el mismo directorio de datos.

### Conversación y herramientas extensibles

Los mensajes mantienen `role` y `text` para interoperar con el MVP y pueden
incorporar `blocks` con `type` y datos del contenido. Tipos iniciales: `text`,
`code` e `image`; los tipos desconocidos se conservan al guardar y se presentan
como no compatibles. El texto y el código se escapan al renderizar. Las imágenes
son locales, limitadas y no habilitan carga de URL ni ejecución de contenido.
El backend actual solo recibe los campos de texto; visión y adjuntos para el
modelo requieren soporte explícito posterior.

Las primeras herramientas permiten listar una carpeta seleccionada, leer texto
y crear archivos nuevos con confirmación, sin sobrescribir. Un modo experimental
permite al modelo proponer esas tres herramientas mediante un esquema JSON
validado; cada propuesta requiere confirmación del usuario y hay un máximo de
cuatro ejecuciones. Debe crecer hacia un catálogo de herramientas con nombre,
esquema de argumentos, contexto de proyecto, riesgo, solicitud y resultado.
La lectura y creación actuales usan rutas relativas, límites y descriptores que
no siguen enlaces simbólicos; quedan por auditar y ampliar para edición y
ejecución desde el modelo. Los cambios requieren confirmación.

## 5. Fases y puertas de salida

1. **Base y contratos:** compilación reproducible, adaptador del protocolo,
   estados del motor, chat y pruebas con proceso simulado.
2. **Datos y paridad de interacción:** conversaciones, migración segura,
   comandos deterministas, agente y confirmaciones; pruebas de regresión contra
   el MVP y fallos de almacenamiento.
3. **Voz y experiencia:** voz, mapas, ajustes, accesibilidad, temas, animación y
   prototipo de integración GNOME; ensayos reales en Wayland y X11.
4. **Motor C++:** sustituir el código propio Rust por componentes equivalentes;
   verificar GGUF, memoria y datos existentes, CPU/CUDA y modelos concretos.
5. **Producto:** paquete y CI, auditoría de licencias y comprobaciones de extremo
  a extremo. Retirar código/documentación anterior solo cuando las dependencias
  de CI, empaquetado y trazabilidad estén reemplazadas.

## 6. Plan de verificación

- Automatizar contratos de protocolo, colas, UTF-8, fallos y reintentos con un
  backend simulado; mantener pruebas independientes de modelos grandes.
- Comparar las operaciones y los límites con los tests Python existentes y
  añadir pruebas de migración, interrupciones y permisos en directorios aislados.
- Ejecutar inferencia con modelos reales identificados, en CPU y en CUDA cuando
  exista hardware; registrar modelo, parámetros y entorno para cada resultado.
- Probar instalación, actualización y desinstalación del `.deb`, Wayland y X11,
  accesibilidad, escalado, temas, micrófono, fallos de red y recuperación.
- Informar por separado resultados automatizados, pruebas manuales y pendientes;
  no extrapolar una prueba de un modelo o GPU al catálogo completo.

## 7. Estado de implementación

La vista previa en [qt/](../qt/README.md) compila y ofrece chat básico mediante
el backend Rust, un mensaje en cola durante el arranque y un historial de prueba
independiente con creación, selección y cambio de título de conversaciones.
La conversación muestra texto, bloques de código e imágenes locales de forma
extensible; el modelo actual no recibe imágenes. Las acciones explícitas listan
una carpeta, leen un archivo y crean archivos nuevos con confirmación. En el modo
de herramientas el modelo puede proponer estas acciones, previa confirmación
individual; el adaptador ha recibido una respuesta y una propuesta JSON válida
con Qwen2.5 1.5B en CPU, además de las pruebas con motor simulado. No se ha
certificado la elección correcta de herramientas en todos los casos ni modelos.
Se puede cancelar una petición deteniendo el proceso del motor y después
reiniciarlo; Intro envía mensajes y Mayús+Intro inserta líneas nuevas. No se
incluyen órdenes fijas de hora, red o equipo.
El almacén C++ lee y escribe archivos con la estructura básica del MVP, pero
todavía no se ha implementado la migración de los datos reales. El protocolo y
la cola se prueban con un backend simulado. La comprobación de inferencia real
descrita arriba utiliza un único modelo y no valida todo el catálogo. El resto de requisitos de paridad, motor C++,
anclaje al panel, empaquetado y verificación real siguen pendientes. El estado
se actualizará conforme se implementen y prueben.

Existe un primer motor C++ que usa llama.cpp y un GGUF local en CPU para `chat`,
`plan`, `code` y `title`, con historial y salida por el protocolo de eventos.
Puede leer la configuración compatible del MVP y, de forma opcional y en solo
lectura, recuperar fragmentos del índice JSONL respetando sus exclusiones. El
motor incorpora catálogo y un descargador explícito con SHA-256; también ofrece
indexación de texto en un directorio separado y una compilación opcional CUDA.
La interfaz Qt puede consultar el catálogo, descargar un modelo y verificarlo
antes de cambiar el motor C++; la selección no se guarda entre sesiones. También
permite indexar la carpeta seleccionada en el índice separado de la vista previa
y consultar ese índice junto al índice anterior de solo lectura, si se configura.
Esto no equivale a leer o escribir la memoria Memvid ni constituye paridad con
el backend Rust; no debe presentarse aún como sustituto del motor del MVP.
El alcance detallado y los criterios de compatibilidad están en
[MEMVID-COMPATIBILIDAD.md](MEMVID-COMPATIBILIDAD.md).
