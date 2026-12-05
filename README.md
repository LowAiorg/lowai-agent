# JULIA

JULIA es una aplicación local para Ubuntu/GNOME que combina chat, voz, memoria y herramientas para interactuar con el ordenador. La prioridad inmediata es que ese flujo funcione de principio a fin: un chat persistente accesible desde el icono, ejecución real de herramientas del sistema y resultados y errores visibles. Preguntar por la temperatura es un ejemplo de uso, no el objetivo completo.

## Estado de este repositorio

Por decisión del propietario, esta rama contiene ahora **solo este README**: no hay aquí código ejecutable ni instalador. El prototipo existente y el paquete de prueba permanecen en el proyecto local basado en aten-ia. El propósito de este reinicio es documentar primero el MVP funcional y reincorporar código después, cuando corresponda. Las capacidades futuras descritas a continuación están pendientes; no se presentan como implementadas.

El diseño histórico de un sistema cognitivo modular a largo plazo no condiciona la primera entrega. Se podrán añadir módulos y herramientas adicionales más adelante, uno a uno y con pruebas; no forman parte del trabajo de documentación de hoy.

## Prioridades inmediatas

1. Investigar y corregir el bloqueo comunicado al solicitar una tarea que inicia la descarga de un modelo; informar de descarga, carga, errores y cancelación.
2. Ejecutar herramientas reales del sistema: diagnóstico y sensores, lectura de un proyecto elegido y ejecución autorizada de pruebas o comandos acotados, con resultados verificables.
3. Ofrecer un chat persistente que se despliegue desde el icono, con voz, información de actividad y una apariencia integrada en Ubuntu.
4. Probar el flujo completo y distribuirlo como `.deb` para Ubuntu, preservando los datos del usuario.

La SDD y el plan siguientes describen el trabajo pendiente y sus criterios de aceptación. Aten-ia es la base existente del prototipo: [lordpietre/aten-ia](https://github.com/lordpietre/aten-ia).

---

## SDD — JULIA: chat persistente y herramientas del equipo

Versión: 0.1 de diseño · 5 de diciembre de 2026 · Estado: propuesta, pendiente de implementación y validación.

### 1. Objetivo

**Prioridad inmediata:** conseguir un asistente funcional con ejecución real de herramientas del sistema, chat persistente y estados claros. La temperatura es un ejemplo de herramienta, no el objetivo exclusivo. El diseño de hoy no implementa estas capacidades; los módulos adicionales quedan para etapas posteriores.

JULIA será una aplicación local de Ubuntu/GNOME que se abre desde un icono de la barra y permite conversar por texto y voz, consultar el propio equipo y realizar tareas autorizadas. Debe mantener una conversación visible entre reinicios, explicar lo que está haciendo y funcionar en CPU con hardware limitado. El motor seguirá basándose en aten-ia, llama.cpp con TurboQuant y memoria Memvid. El paquete `.deb` es el formato preferido; Snap es una alternativa a evaluar, no una dependencia del MVP.

Este documento no declara implementadas las capacidades futuras. El código y el paquete del prototipo actual permanecen en el proyecto local basado en aten-ia; por decisión del propietario, la rama principal del repositorio GitHub se reinicia conservando únicamente su README.

### 2. Situación y problemas observados

- El prototipo dispone de indicador, diálogo de texto, voz local, Qwen2.5 1.5B y aprendizaje de documentación por lenguaje. Persiste lotes de conversación en `.mv2`, pero no presenta un chat con historial recuperado y asociado a conversaciones. La sesión de inferencia actual se inicia vacía al reiniciar.
- El usuario indica que al preguntar por la temperatura se descarga un modelo orientado a herramientas y la aplicación se queda esperando. No se ha reproducido ni diagnosticado esa secuencia en esta revisión: deben capturarse estados y errores antes de atribuir una causa. El prototipo revisado no contiene un gestor general de herramientas del host ni una herramienta de temperatura.
- Un modelo instruct puede elegir una herramienta si el motor lo soporta; descargarlo o generar texto no lee por sí mismo los sensores. La ejecución debe estar implementada, validada y conectada al ciclo de respuesta.
- El indicador y las notificaciones eran poco visibles. La solución provisional muestra un diálogo de acciones; se solicita sustituirla por un chat desplegable, más informativo y con estética Ubuntu.

### 3. Alcance y resultados de aceptación

#### P0 — flujo utilizable

El producto mínimo incluye la cadena completa de ejecución de herramientas del host y un conjunto inicial útil: estado del equipo y sensores, lectura de archivos dentro de una carpeta elegida, y ejecución explícitamente autorizada de pruebas o comandos acotados del proyecto. La confirmación previa es obligatoria para acciones que modifican archivos o ejecutan procesos. Consultar temperatura es un caso de aceptación representativo.

1. Al pulsar el icono de JULIA se despliega u oculta el chat; el historial y la operación en curso no se pierden al ocultarlo. Cerrar y volver a abrir JULIA restaura mensajes, conversaciones y el estado recuperable. La ventana se puede abrir también desde el lanzador y manejar con teclado.
2. Texto y voz usan la misma conversación. El usuario ve mensaje enviado, progreso, resultado y errores. La persistencia debe sobrevivir a una terminación inesperada sin duplicar mensajes ya confirmados.
3. Una solicitud que requiere interactuar con el equipo selecciona una herramienta disponible, valida sus argumentos, solicita confirmación cuando proceda, la ejecuta y devuelve al chat su resultado real o un error. Por ejemplo, «¿Qué temperatura tiene mi ordenador?» lee sensores locales sin descargar otro modelo, indica valor, °C, componente/fuente y momento; si no hay sensor legible, lo explica sin inventar un valor.
4. La descarga de modelos es una operación explícita, observable y cancelable. La consulta del equipo y el chat con el modelo instalado no quedan bloqueados por intentar descargar otro modelo. Ante un fallo, se indica causa y reintento; se mantienen los mensajes y archivos válidos.
5. Interfaz coherente con Ubuntu/GNOME, en español, accesible con teclado y compatible con tema claro y oscuro; `.deb` reproducible para Ubuntu 26.04 amd64, probado en una instalación limpia.

#### Fuera del P0

Escucha permanente, privilegios root automáticos, ejecución sin confirmación de órdenes sugeridas por el LLM, agentes autónomos en segundo plano, GPU obligatoria, acceso remoto, reentrenamiento automático y ampliación de módulos que no sean necesarios para el MVP. Un modelo pequeño puede equivocarse: las lecturas del equipo proceden de herramientas y la salida conserva su fuente.

### 4. Experiencia de usuario

El indicador permanece en la barra superior. Al pulsarlo se despliega un chat con cabecera JULIA, estado del motor, historial desplazable, entrada multilínea, enviar, micrófono y acceso a proyectos. Cada conversación tiene título, fecha, nueva conversación y selección de historial. Ocultar el chat conserva borradores y procesamiento. Al iniciar se informa de la carga sin impedir escribir; la primera petición queda en cola visible y se puede cancelar antes de enviarse.

El diseño toma como base las convenciones GNOME/Ubuntu y Yaru/libadwaita: fondos neutros, acentos berenjena/naranja discretos, tipografía del sistema, espaciado generoso, contraste suficiente, estados no basados solo en color, escalado y navegación por teclado. El texto generado y los bloques de código son seleccionables; se permite copiar. Las respuestas y la actividad de herramientas se muestran en el mismo hilo con etiquetas claras.

Estados visibles por tarea: `en_cola`, `descargando` (bytes/total si se conoce), `verificando`, `cargando_modelo`, `pensando`, `ejecutando_herramienta`, `esperando_confirmación`, `completada`, `cancelada` y `error`. Cada operación tiene descripción, tiempo transcurrido y una salida útil; en esperas de red se muestra avance o un estado indeterminado, plazo y opción cancelar. Si el backend termina, se ofrece reintentar o reiniciarlo sin perder texto ya guardado.

La integración exacta con el indicador se decidirá mediante una prueba en Ubuntu 26.04/GNOME Shell 50: AppIndicator suele abrir un menú y Wayland no garantiza posicionamiento arbitrario de ventanas. Se evaluará un componente de panel GNOME con popover y un cliente GTK4/libadwaita; si se necesita extensión, el paquete debe explicar su habilitación. La implementación elegida debe cumplir el clic único solicitado o documentar y resolver explícitamente la limitación antes de aceptar la fase. No se da por hecho que GTK3 y GTK4 puedan mezclarse en un proceso.

### 5. Arquitectura propuesta

`Panel GNOME/cliente GTK` ⇄ `servicio de aplicación` ⇄ `orquestador de tareas` ⇄ `motor local aten-ia / memoria Memvid / registro de herramientas`.

- **Interfaz:** hilo principal solo para GTK; E/S, descarga, grabación e inferencia fuera de él. Suscripción a eventos y recuperación de estado al reconectar. Operaciones identificadas y cancelación que no congela la interfaz.
- **Orquestador:** ordena intención → selección validada → permisos → ejecución → resultado → respuesta. Las consultas inequívocas y de bajo riesgo, como temperatura, se enrutan de forma determinista; el LLM puede seleccionar entre herramientas registradas para solicitudes más complejas. Ningún texto del modelo se ejecuta directamente.
- **Registro de herramientas:** nombre y versión, descripción, esquema estricto de entrada/salida, plataforma y dependencias, riesgo, límites, plazo, cancelación, política de permisos y pruebas. El modelo solo ve herramientas disponibles y permitidas. Las salidas son datos no confiables, nunca instrucciones.
- **Motor:** un modelo conversacional configurado y un adaptador de tool calling compatible con su plantilla y formato. Validar llamadas, número máximo de pasos, tokens y tiempo. Modelo secundario solo si la persona lo elige y la compatibilidad/RAM están verificadas; nunca descargarlo por una consulta simple.
- **Memoria:** Memvid `.mv2` para contenido persistente e índice auxiliar con versión de esquema; IDs estables para conversaciones, mensajes, operaciones y llamadas. Guardado atómico, con confirmación de persistencia antes de mostrarlo como guardado. No depender exclusivamente del `Drop` del proceso.
- **Audio:** reconocimiento Vosk local y salida Speech Dispatcher como base; capturar solo al activarlo. Micrófono y dispositivo seleccionables, errores visibles y parada garantizada.

### 6. Contratos y persistencia

Eventos JSON versionados entre UI y servicio: `{version, tipo, tarea_id, conversacion_id, instante, datos}`. Los eventos de progreso incluyen estado, descripción y, si corresponde, bytes actuales/totales; los de error incluyen código estable, explicación y acción de recuperación, sin rutas ni secretos innecesarios. Mensajes y resultados reciben identificadores idempotentes. Se define `chat.enviar`, `chat.cancelar`, `chat.historial`, `tarea.estado`, `herramienta.solicitar`, `herramienta.resultado`, `modelo.estado` y eventos de voz; el contrato definitivo tendrá pruebas de compatibilidad y esquema antes de codificarse.

Una conversación almacena título, fecha, mensajes ordenados, rol, texto, estado, marcas temporales y referencias a herramientas/fuentes. La UI recupera páginas del historial y el motor recibe un contexto acotado: sistema + últimos mensajes + recuperación relevante, respetando la ventana del modelo. Los mensajes completos permanecen guardados aunque se recorte contexto. Evitar dobles escrituras, actualizar el índice coherentemente con `.mv2` y ensayar recuperación ante cierres durante escritura. La migración de segmentos antiguos debe ser idempotente, hacer copia y ofrecer modo de lectura si falla; no borrar datos existentes. `~/.local/share/julia/` y configuración actual se mantienen compatibles salvo migración explícita.

### 7. Ejecución inicial de herramientas del sistema

El MVP debe ejecutar herramientas reales, no limitarse a describirlas: diagnóstico de CPU/memoria/disco y sensores; lectura de archivos del proyecto elegido; y ejecución de una prueba o comando concreto dentro de ese proyecto tras mostrar argumentos, directorio y solicitar confirmación. La ejecución usa un programa y argumentos separados, no una cadena `sh -c`; captura salida y código de retorno, informa de progreso, límites y errores y permite cancelar. El acceso a operaciones fuera del proyecto o que necesiten privilegios queda deshabilitado hasta diseñar y probar su autorización. El catálogo debe poder ampliarse después sin rehacer el chat.

#### Ejemplo de herramienta: temperatura

`host.temperature.read` es una operación de solo lectura y sin elevación. Busca sensores disponibles en `/sys/class/thermal/thermal_zone*/` y `/sys/class/hwmon/hwmon*/`, identifica dispositivo y etiqueta cuando existan, interpreta las unidades según la fuente y devuelve `{status, readings:[{component, label, value_c, source, timestamp}], warnings}`. No asume que el primer sensor sea CPU; identifica solo lo que realmente puede justificar y conserva lecturas desconocidas como tales. Evita lecturas duplicadas cuando se pueda identificar la misma fuente, filtra datos inválidos y trata permisos, enlaces, ficheros ausentes, hardware sin sensores y desconexiones como resultados explícitos. El acceso a sensores del equipo se hace únicamente cuando se solicita.

Se probará con un árbol sysfs simulado: miligrados a °C, varias zonas, CPU/GPU/no identificados, atributos sin permiso, entradas malformadas o fuera de rango, fuentes vacías, duplicados y desaparición durante lectura. Una prueba real en Ubuntu comprueba que la etiqueta y el valor coinciden con la fuente disponible; no exige un sensor concreto. Ningún caso negativo debe fabricar una temperatura.

### 8. Seguridad y permisos

Cada herramienta ejecuta una función concreta con argumentos validados; no hay `sh -c` con texto del modelo. Lecturas de bajo riesgo se activan al solicitarlas. Leer un proyecto exige selección de carpeta; escritura, ejecución de pruebas/comandos, instalación de paquetes, red o cambios del sistema requieren una confirmación específica que muestre acción, destino y consecuencias. No solicitar ni almacenar contraseñas; operaciones privilegiadas se delegarán, si se implementan, a mecanismos normales del sistema y con confirmación explícita. Denegar accesos fuera del alcance seleccionado, proteger datos y claves, limitar salida/tiempo/tamaño y registrar operaciones sin registrar secretos ni conversaciones completas innecesariamente. Las pruebas de escritura y procesos usan directorios temporales, procesos controlados y sin acceso de red por defecto.

### 9. Verificación y entrega

- Pruebas unitarias de estado, herramienta y validación; integración con sysfs simulado, memoria temporal y servidor de descarga controlado; pruebas de concurrencia, cancelación, rutas inválidas y reinicio interrumpido.
- Pruebas funcionales del chat con backend simulado y modelo real: abrir/cerrar, enviar, voz, error, reapertura de conversación y uso de herramienta. Verificar que la temperatura no dispara descarga; que error de descarga no inmoviliza el chat.
- Medir latencia de apertura, uso de RAM, tiempo a primer token y duración de lecturas en un equipo representativo. Registrar hardware y umbrales acordados; no prometer velocidad sin medir.
- Validar instalación, desinstalación sin borrar datos, upgrade y dependencias del `.deb` en Ubuntu 26.04 limpio, accesibilidad y temas; comprobar variante CPU y caída controlada en hardware incompatible. Auditar avisos/licencias de dependencias y separación de modelos/datos personales.

### 10. Decisiones y cuestiones pendientes

1. Demostrar qué mecanismo de panel cumple clic único y accesibilidad en GNOME 50/Wayland sin depender de colocación no soportada.
2. Reproducir la descarga/bloqueo comunicado, con diagnósticos sin datos sensibles, antes de cambiar de modelo o proponer una causa.
3. Seleccionar el adaptador y, solo si hace falta, un modelo de tool calling que funcione en el hardware medido; si no, mantener rutas deterministas para P0.
4. Definir recuperación y migración de `.mv2` con pruebas sobre copias de datos existentes antes de tocar datos reales.

---

## Plan de implementación — JULIA

Estado: planificación. El trabajo de hoy consiste en documentar y preparar el repositorio; los puntos siguientes son implementación pendiente. **Prioridad inmediata: un MVP funcional que ejecute herramientas del sistema, con chat persistente y visibilidad de lo que hace.** La consulta de temperatura es una prueba representativa, no el alcance completo. Los módulos adicionales se irán añadiendo después, fuera de la entrega de hoy.

Referencia: `SDD.md`. El repositorio remoto se mantiene temporalmente solo con `README.md` por instrucción del propietario; el prototipo local basado en aten-ia y sus datos se conservan.

### Paso 1 — Diagnosticar y desbloquear el flujo actual

- [ ] Reproducir la solicitud que inicia la descarga del modelo de herramientas y queda esperando; registrar versión, secuencia y errores sin guardar datos privados. No atribuir una causa antes de reproducirla.
- [ ] Evitar la descarga automática de otro modelo para una solicitud que pueda resolver una herramienta ya disponible. Mostrar carga, descarga, progreso, plazo, cancelación y errores; no dejar el chat inmóvil.
- [ ] Mantener el modelo ya instalado como opción funcional; evaluar un modelo con tool calling solo si el flujo lo necesita y tras comprobar compatibilidad y recursos.

**Aceptación:** la petición siempre termina en resultado, error o cancelación visible; el usuario puede seguir utilizando la aplicación sin una descarga inesperada.

### Paso 2 — Ejecutar herramientas reales del sistema

- [ ] Crear un registro mínimo de herramientas con disponibilidad, argumentos y resultados validados; conectar selección → ejecución → resultado → respuesta en el chat. No limitarse a mostrar texto generado por el modelo.
- [ ] Incorporar al menos diagnóstico de CPU/memoria/disco y sensores, lectura de archivos de un proyecto seleccionado, y ejecución de una prueba o comando concreto dentro del proyecto tras confirmación explícita. No ejecutar como root ni pasar texto del modelo a un shell libre.
- [ ] Capturar salida y código de retorno, mostrar herramienta y destino, imponer límites de tiempo y tamaño, permitir cancelación y comunicar errores. Las operaciones que modifican archivos o ejecutan procesos exigen confirmar la acción.
- [ ] Para temperatura, leer sensores reales del equipo, identificar fuente/componente y unidades, e informar cuando no hay datos. No descargar otro modelo para una lectura directa.

**Pruebas necesarias:** selección y argumentos, rutas permitidas/prohibidas, salidas, errores, ausencia de permisos o sensores, proceso simulado, timeout, cancelación y confirmación; fixtures para sensores de temperatura y una prueba real de extremo a extremo. Temperatura es una de las pruebas, no la única herramienta.

### Paso 3 — Chat persistente y accesible desde el icono

- [ ] Al pulsar el icono, desplegar/ocultar el chat. Resolver y comprobar el comportamiento exacto en GNOME 50/Wayland; si requiere extensión GNOME, incluir su activación en la entrega.
- [ ] Mostrar mensajes, resultados de herramientas, progreso, errores y voz en un mismo hilo; permitir escribir durante la carga y conservar el borrador.
- [ ] Persistir conversaciones en `.mv2` con IDs, orden y recuperación tras reiniciar; conservar el historial previo mediante migración probada sobre copias. Recuperar contexto acotado para el modelo.
- [ ] Aplicar un diseño Ubuntu/GNOME con GTK/libadwaita, modo claro/oscuro, teclado, contraste, copia y bloques de código.

**Pruebas necesarias:** clic del icono, abrir/cerrar, reiniciar, interrupción durante escritura, duplicados, historial largo, lector de pantalla/teclado, voz y fallos del backend.

### Paso 4 — Entregar un MVP verificable

- [ ] Integrar pasos 1–3 y probar consultas reales del equipo y un comando de proyecto aprobado; reflejar en el chat cada ejecución y su resultado.
- [ ] Medir tiempo de inicio, respuesta y RAM en hardware representativo; documentar limitaciones reales.
- [ ] Actualizar el `.deb` nativo, licencias y documentación; probar instalación, actualización, arranque y desinstalación sin borrar datos en Ubuntu 26.04 limpio.
- [ ] Mantener recuperación frente a fallos, privacidad y permisos básicos; no añadir sistemas autónomos que no sean necesarios para el flujo.

**Aceptación del MVP:** el chat se abre desde el icono, recuerda la conversación y ejecuta herramientas útiles del host con resultados verificables; una solicitud de temperatura muestra la lectura o una ausencia explícita y nunca se queda esperando una descarga sin explicación.

### Después del MVP — Módulos y herramientas adicionales

No forman parte de la entrega de hoy. Se priorizarán una a una con pruebas de éxito, error, cancelación y permisos antes de habilitarlas:

| Herramienta futura | Ejemplos de verificación |
|---|---|
| Escritura y edición de archivos | Vista previa/diff, confirmación, directorio temporal, cancelación y rollback |
| Abrir aplicaciones o URL | Destino validado, permisos, aplicación inexistente y cancelación |
| Paquetes y cambios del sistema | Entorno desechable, confirmación específica, denegación y ausencia de privilegios; nunca guardar contraseñas |
| Más sensores y periféricos | Hardware presente/ausente, permisos, unidades y fuente del dato |
| Capacidades remotas o autónomas | Diseño y autorización específicos antes de implementarlas |

La prioridad no es completar la arquitectura histórica del README anterior. La prioridad es cerrar el flujo funcional y añadir módulos solo cuando estén justificados y probados.
