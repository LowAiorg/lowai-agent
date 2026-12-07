# Documentación de JULIA

| Documento | Para qué |
|---|---|
| [README](../README.md) | Presentación, instalación rápida y resumen |
| [Guía de usuario](GUIA-USUARIO.md) | Instalación, interfaz, comandos, modelos, CUDA y problemas |
| [Arquitectura](ARQUITECTURA.md) | Componentes, protocolo, módulos, datos y seguridad |
| [Desarrollo](DESARROLLO.md) | Compilar, probar, SDD, empaquetar, CI y release |
| [Contexto para modelos](CONTEXTO-MODELO.md) | Qué archivos pasar a un LLM y cómo generar el bundle |
| [SDD de compatibilidad](SDD-COMPATIBILIDAD-Y-BENCHMARK.md) | Requisitos, decisiones y evidencias de modelos |
| [Plan de pruebas](PLAN-PRUEBAS-Y-TRAZABILIDAD.md) | Matriz de 21 modelos y criterios de aceptación |
| [Licencias de modelos](LICENCIAS-MODELOS.md) | Inventario y checklist legal |

## Documentos de evidencia

`docs/evidencias/` contiene JSON y logs históricos (T3, CUDA, catálogo,
almacenamiento). No son documentación de uso: son el registro reproducible del
SDD. El validador `scripts/ci/check_sdd.py` comprueba sus hashes y referencias.

## Documentos que no se deben reescribir a la ligera

`SDD-COMPATIBILIDAD-Y-BENCHMARK.md`, `PLAN-PRUEBAS-Y-TRAZABILIDAD.md` y
`LICENCIAS-MODELOS.md` tienen un formato que consume el validador:

- matriz de 21 modelos con SHA-256 y licencia,
- RF-01…RF-11,
- referencias a todos los archivos de evidencia.

Si cambias su estructura, ejecuta `record_julia_evidence.py` y
`check_sdd.py --strict-sources`.
