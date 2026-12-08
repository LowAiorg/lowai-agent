# Evaluación de la evolución de JULIA

Estado de la evaluación: 8 de diciembre de 2026. Esta propuesta no describe
funcionalidades ya migradas ni sustituye los resultados históricos de pruebas.

## Punto de partida

JULIA es una aplicación local para Ubuntu/GNOME con chat, voz, herramientas,
conversaciones persistentes, modelos GGUF y memoria Memvid. La interfaz GTK 3,
el agente, el almacenamiento de conversaciones y las herramientas están en
Python; el backend y buena parte del motor están en Rust. El motor enlaza
llama.cpp y otras bibliotecas nativas. La interfaz y el backend se comunican con
eventos JSON por stdin/stdout.

El núcleo Python de la aplicación suma unas 5.300 líneas, sin contar pruebas;
`julia.py` concentra interfaz, procesos y coordinación, y `system_tools.py`
reúne herramientas y límites de seguridad. Las pruebas existentes son una
referencia de comportamiento, no una garantía de equivalencia de una reescritura.
El indicador AppIndicator abre un menú y provoca la apertura de una ventana
independiente; no contiene el chat desplegado bajo el icono.

## Candidatos

| Lenguaje y tecnología | Ventajas | Costes y riesgos |
| --- | --- | --- |
| **Rust + GTK 4 + Libadwaita** | Reutiliza el backend y el motor Rust; integración GNOME; permite trasladar gradualmente lógica y pruebas. | Hay que portar las herramientas Python, integrar voz y WebKit, y diseñar concurrencia sin bloquear la interfaz. GTK 4 y Libadwaita requieren dependencias de desarrollo adicionales. |
| **C++ + Qt 6** | Buen soporte de interfaces y animaciones, y acceso directo a bibliotecas nativas. | Reescribir o mantener como biblioteca el motor Rust; Qt no elimina las limitaciones de posicionamiento de Wayland. Comprobar licencias de los módulos elegidos. |
| **Python + GTK 4 + Libadwaita** | Migración visual y de herramientas más rápida; aprovecha las pruebas Python. | Mantiene dos lenguajes propios si se conserva el motor Rust; reescribir el motor supondría una inversión considerable. |

Decisión posterior del usuario: **C++ y Qt**. La recomendación inicial era Rust
por la reutilización del motor; elegir C++ implica planificar también su
migración. Un único lenguaje de aplicación no implica reescribir bibliotecas
externas como Qt, Vosk, llama.cpp o CUDA.

## Interacción y diseño

- Presentar una conversación limpia con cabecera compacta, estado legible,
  historial desplazable y caja de escritura siempre accesible.
- Agrupar ajustes, conversaciones y herramientas secundarias en menús; mantener
  visibles enviar, voz, cancelar y el estado del modelo cuando sean pertinentes.
- Usar controles e iconos simbólicos de GNOME, contraste suficiente, tema
  claro/oscuro y navegación completa por teclado.
- Animar apertura, cambios de estado y aparición de mensajes con transiciones
  breves; respetar la configuración de animaciones del sistema.
- Mantener una ventana completa adaptable como alternativa para conversaciones
  largas, mapas, ajustes y cuando la integración del panel no esté disponible.

En Wayland una aplicación ordinaria no puede situar libremente una ventana junto
al icono del panel. Para un desplegable realmente anclado, una vía es una
extensión GNOME Shell con un indicador y un panel propios, que se comunique con
el servicio de JULIA. Las extensiones de GNOME están escritas en JavaScript:
esto introduce una pequeña pieza específica del escritorio y mantenimiento por
versiones de GNOME. Debe validarse con un prototipo antes de comprometer el
diseño. Si la condición de un solo lenguaje es estricta, habrá que aceptar una
ventana normal sin garantía de anclaje exacto al icono.

## Estrategia de migración propuesta

1. Registrar el comportamiento existente y sus límites con pruebas de contrato:
   protocolo del backend, archivos de configuración e historial, confirmaciones,
   herramientas, cancelación, voz y fallos de almacenamiento.
2. Separar en C++ persistencia, configuración y selección de backend; leer los
   datos existentes sin pérdida, con pruebas de migración y recuperación.
3. Portar las herramientas y el agente por grupos, conservando validaciones,
   confirmaciones, confinamiento de rutas y límites. No sustituir pruebas de
   comportamiento por pruebas que solo comprueben detalles de implementación.
4. Construir la nueva interfaz Qt y conectarla al backend existente; probar
   interfaz y accesibilidad en Ubuntu 24.04, Wayland y X11, incluyendo escalado,
   temas, voz, CPU, CUDA y fallos del motor.
5. Prototipar y verificar por separado el panel GNOME, sus versiones soportadas
   y la alternativa sin extensión. Integrarlo solamente si cumple el resultado
   visual solicitado y funciona con teclado y tecnologías de asistencia.
6. Cambiar lanzadores y paquete cuando exista paridad funcional comprobada;
   retirar Python de ejecución y documentación reemplazada junto con las
   referencias de CI y empaquetado. Mantener licencias y evidencia que siga
   siendo necesaria, distinguiendo siempre pruebas históricas de pruebas actuales.

## Documentación y verificación

El SDD y los archivos de evidencia están referenciados por verificadores, CI y
el `.deb`; varios además tienen cambios locales previos. Su antigüedad por sí
sola no demuestra que sean prescindibles. Antes de retirarlos hay que sustituir
sus comprobaciones y actualizar `crear-deb.sh`, `scripts/ci/verify.sh`,
`scripts/ci/check_docs.py`, `scripts/ci/check_deb_sdd.py` y los workflows.
No se deben borrar avisos de licencia ni presentar resultados antiguos como
certificación de una versión nueva.

En la revisión inicial pasaron 129 pruebas Python (2 omitidas), el chequeo de
documentación y el validador SDD con `--strict-sources`. No se ha ejecutado aquí
la suite completa Rust, ni se ha probado visualmente la aplicación, la voz,
CUDA o un modelo real. El validador advierte que la evidencia histórica no
certifica el código actual ni todos los modelos.

## Referencias

- [Rust, GTK 4 y Libadwaita](https://gtk-rs.org/gtk4-rs/stable/latest/book/libadwaita.html).
- [Ventanas y posicionamiento en Wayland](https://doc.qt.io/qt-6/application-windows.html).
- [Arquitectura de extensiones de GNOME Shell](https://gjs.guide/extensions/overview/architecture.html).
- [Animaciones y preferencias del sistema en GTK](https://docs.gtk.org/gtk4/class.Revealer.html).
