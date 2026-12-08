# Compatibilidad de la memoria Memvid

**Estado:** migración incompleta. El motor C++ no debe sustituir todavía al
backend Rust para memorias que necesiten compatibilidad completa con `.mv2`.
Este documento distingue verificaciones implementadas de capacidades pendientes.

## Formatos que usa el MVP

El proyecto fija `memvid-core` 2.0.140 en `Cargo.lock`. El backend Rust usa:

- `manifest.json`: relación de segmentos, nombres, tamaños y SHA-256.
- `core.mv2`: identidad de la memoria; el manifiesto no guarda su SHA-256.
- `conversations/*.mv2`: lotes de mensajes serializados en frames Memvid.
- `knowledge/*.mv2`: fragmentos de conocimiento serializados en frames.
- `knowledge_index.jsonl` y, opcionalmente, `knowledge_tombstones.jsonl`:
  índice de búsqueda y exclusiones por prefijo de fuente.

El formato MV2 2.1 tiene una cabecera fija, un registro WAL, una tabla de
contenidos binaria y un pie de confirmación. La biblioteca valida, entre otras
cosas, BLAKE3, límites, referencias, registros y posibles recuperaciones. La
tabla y el payload admiten variantes que una búsqueda de cadenas en el archivo
no interpreta correctamente. La [documentación del proyecto Memvid](https://github.com/memvid/memvid)
identifica sus SDK públicos; el proyecto también mantiene una [propuesta de interfaz C](https://github.com/memvid/memvid/issues/189).

## Capacidades actuales

| Capacidad | Estado en C++ |
| --- | --- |
| Consultar el índice JSONL antiguo | Implementado en modo de solo lectura y bajo configuración explícita. |
| Respetar exclusiones | Implementado para tombstones JSON válidos; ante una entrada inválida se rechaza la consulta. |
| Indexar nuevos documentos | Implementado en un índice C++ separado; no escribe `.mv2`. |
| Inspeccionar manifiesto y segmentos | `julia-mv2-inspect` comprueba estructura externa, BLAKE3 del pie y SHA-256 registrado; no modifica los archivos. |
| Leer frames y restaurar conversaciones `.mv2` | Pendiente. |
| Crear, modificar o recuperar `.mv2` | Pendiente. |
| Verificar la tabla decodificada, el WAL y todas las variantes del formato | Pendiente. |
| Compatibilidad completa y sustitución del backend | Pendiente. |

El índice nuevo de C++ y el índice antiguo pueden consultarse juntos. Esto no
convierte el índice JSONL en un lector Memvid ni garantiza los mismos resultados
de búsqueda que el motor Rust.

## Inspección previa de solo lectura

Con el motor experimental compilado:

```bash
.build/qt-cpp/engine/julia-mv2-inspect /ruta/a/la/memoria
```

La herramienta abre el manifiesto y los segmentos sin seguir enlaces simbólicos
en los componentes relevantes. Comprueba nombre y tamaño, cabecera MV2 2.1,
límites del WAL y la tabla, presencia y longitud del pie de confirmación, BLAKE3
de la tabla contra el pie y SHA-256 de los segmentos registrados en el manifiesto. Detecta
duplicados y cambios durante la lectura. Emite un informe JSON y devuelve un
código distinto de cero si encuentra errores.

La comprobación no valida la suma interna de la tabla decodificada, no decodifica
frames, no interpreta ni repara el WAL, y no demuestra que la biblioteca pueda recuperar
una memoria dañada. `core.mv2` solo recibe comprobaciones estructurales porque
el manifiesto del MVP no incluye su SHA-256; sí se comprueba su BLAKE3 de pie.
La herramienta limita cantidad y
tamaño de archivos para no procesar entradas ilimitadas; un resultado sin
errores no equivale a una certificación completa.

En la comprobación de desarrollo se trabajó sobre una copia temporal de la
memoria existente: 54 segmentos superaron las comprobaciones estructurales y
el BLAKE3 del pie; 53 también coincidieron con el SHA-256 del manifiesto. El
segmento central no dispone de ese SHA-256 en el manifiesto. Se compararon los
hashes de los archivos de la copia antes y después y no cambiaron. Esta prueba
no abre frames ni certifica que los datos puedan recuperarse o escribirse.

## Criterios para retirar el backend Rust

1. Disponer de una implementación o interfaz de biblioteca que lea y escriba
   el formato real, con una decisión explícita sobre cómo mantener la aplicación
   C++ y las dependencias externas.
2. Verificar de forma cruzada archivos escritos por ambas implementaciones,
   incluyendo frames múltiples, texto UTF-8, compresión, índices y metadatos.
3. Ensayar corrupción, WAL pendiente, corte durante escritura, bloqueos y
   concurrencia, sin usar datos reales de usuario para pruebas destructivas.
4. Migrar conversaciones, conocimiento, exclusiones y configuración de forma
   repetible, con copia de seguridad y recuperación ante interrupciones.
5. Comprobar la paridad del protocolo, modelos, CPU/CUDA, herramientas, voz,
   instalación y actualización antes de reemplazar el backend y sus pruebas.

Hasta cumplir esos criterios, las memorias existentes se conservan y la
aplicación antigua sigue siendo la referencia para leer y escribir `.mv2`.
