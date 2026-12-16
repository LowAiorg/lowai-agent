#!/usr/bin/env python3
"""Banco de pruebas de calidad y velocidad real para modelos locales de Genesys Desktop Agent.

Ejecuta preguntas largas y técnicas a través del protocolo JSON del motor de
inferencia, mide tiempos reales de petición (TTFT visible, prefill, generación,
tokens/s) y evalúa la respuesta con comprobaciones objetivas:

- validez: respuesta visible no vacía, UTF-8 correcto, sin marcadores de
  plantilla visibles, sin rechazo ni error;
- calidad técnica: cobertura de conceptos esperados, requisitos numéricos,
  estructura y pruebas de ejecución para el caso de código;
- penalizaciones por respuestas muy cortas (según el caso) o repetitivas.

No usa un modelo juez ni servicios externos. Los resultados son reproducibles
con los mismos prompts, parámetros y versión del motor.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import platform
import queue
import re
import statistics
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_ENGINE_CANDIDATES = (
    ROOT / ".build/qt-genesys/engine/genesys-da-inference-engine",
    ROOT / ".build/qt-package/engine/genesys-da-inference-engine",
    Path("/usr/bin/genesys-da-inference-engine"),
)
FORMAT_MARKERS = (
    "<think", "</think", "<|im_start|>", "<|im_end|>", "<|endoftext|>",
    "<start_of_turn>", "<end_of_turn>", "<|eot_id|>", "<|start_header_id|>",
    "<|end_header_id|>", "[INST]", "[/INST]",
)
REFUSAL_RE = re.compile(
    r"\b(?:no puedo ayudar|no puedo hacer eso|no voy a (?:ayudar|hacer)|"
    r"me niego|no me es posible|lo siento,? pero no|como (?:modelo|ia|asistente)[^.]{0,40}no puedo)\b",
    re.I,
)


@dataclass(frozen=True)
class Check:
    name: str
    weight: float
    kind: str = "any"
    patterns: tuple[str, ...] = ()


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    prompt: str
    checks: tuple[Check, ...]
    min_chars: int = 350
    kind: str = "text"  # "text" o "code"
    code_tests: str | None = None


CASES: tuple[Case, ...] = (
    Case(
        id="arquitectura-api",
        title="Arquitectura de API de pagos de alta disponibilidad",
        min_chars=900,
        prompt=(
            "Diseña en detalle la arquitectura de una API de pagos de alta disponibilidad "
            "que procesa 5.000 solicitudes por segundo y debe evitar cobros duplicados "
            "cuando hay reintentos del cliente, fallos de red o caídas de nodos. "
            "Explica cómo combinarías balanceo de carga, idempotencia, reintentos con "
            "backoff exponencial y jitter, timeouts, circuit breaker, colas o un bus de "
            "eventos, patrón outbox/saga, dead-letter queues, consistencia transaccional "
            "entre servicio y base de datos, rate limiting por cliente, replicación y "
            "failover, y observabilidad con métricas, logs correlacionados y trazas "
            "distribuidas. Incluye los principales modos de fallo y sus mitigaciones, "
            "y justifica los compromisos de diseño. Responde en español, con secciones "
            "claras, cubriendo todos los puntos en unas 250-300 palabras."
        ),
        checks=(
            Check("idempotencia", 2.0, "any", (r"idempotenc", r"clave de idempotencia", r"idempotency[- ]key")),
            Check("reintentos-backoff-jitter", 2.0, "all", (r"backoff", r"jitter", r"(reintent|retry)")),
            Check("colas-bus-eventos", 1.5, "any", (r"\bcola(s)?\b", r"bus de eventos", r"kafka", r"rabbit", r"mensajer")),
            Check("dead-letter", 1.0, "any", (r"dead[- ]letter", r"\bDLQ\b")),
            Check("timeouts-circuit-breaker", 1.5, "any", (r"circuit breaker", r"cortocircuito", r"\btimeout")),
            Check("transacciones-outbox-saga", 1.5, "any", (r"outbox", r"\bsaga\b", r"consistencia transaccional", r"transacci[oó]n distribuida")),
            Check("observabilidad", 1.5, "all", (r"(m[eé]trica|metric)", r"(traza|trace)", r"\blogs?\b")),
            Check("rate-limiting", 1.0, "any", (r"rate limit", r"limitaci[oó]n de tasa", r"cuota", r"throttl")),
            Check("replicacion-failover", 1.0, "any", (r"failover", r"replicaci[oó]n", r"alta disponibilidad", r"l[ií]der")),
            Check("modos-fallo", 1.0, "any", (r"modo(s)? de fallo", r"fallo", r"ca[ií]da", r"partici[oó]n de red")),
            Check("extension", 1.0, "min_chars", ("900",)),
        ),
    ),
    Case(
        id="codigo-python",
        title="Implementación Python de una caché LRU",
        min_chars=250,
        kind="code",
        prompt=(
            "Implementa en Python 3 estándar una clase `LRUCache` con capacidad fija. "
            "Requisitos obligatorios: constructor `LRUCache(capacity)` que lance "
            "`ValueError` si `capacity <= 0`; método `get(key)` que devuelva el valor "
            "y marque la clave como usada recientemente, o `-1` si no existe; método "
            "`put(key, value)` que inserte o actualice la clave marcándola como la más "
            "reciente y, si se supera la capacidad, elimine la clave menos usada. "
            "Todas las operaciones deben ser O(1) en promedio; puedes usar "
            "`collections.OrderedDict` o una estructura equivalente. Añade type hints, "
            "docstring breve y un ejemplo de uso al final. Responde únicamente con un "
            "bloque de código Python completo y autocontenido, sin explicaciones fuera "
            "del bloque."
        ),
        checks=(
            Check("bloque-python", 1.0, "code_block"),
            Check("sintaxis", 1.0, "code_syntax"),
            Check("valor-invalido", 1.0, "code_test", ("test_capacity",)),
            Check("get-put-basico", 1.0, "code_test", ("test_basic",)),
            Check("actualizacion-reciente", 1.0, "code_test", ("test_update",)),
            Check("eviccion-lru", 2.0, "code_test", ("test_eviction",)),
            Check("capacidad-uno", 1.0, "code_test", ("test_capacity_one",)),
            Check("miss-devuelve-menos-uno", 1.0, "code_test", ("test_miss",)),
        ),
        code_tests=textwrap.dedent(
            """
            from solution import LRUCache

            def test_capacity():
                try:
                    LRUCache(0)
                    LRUCache(-2)
                except ValueError:
                    return
                raise AssertionError("capacity <= 0 debe lanzar ValueError")

            def test_basic():
                c = LRUCache(2)
                c.put("a", 1)
                c.put("b", 2)
                assert c.get("a") == 1
                assert c.get("b") == 2

            def test_update():
                c = LRUCache(2)
                c.put("a", 1)
                c.put("b", 2)
                c.put("a", 10)
                c.put("c", 3)
                assert c.get("a") == 10
                assert c.get("b") == -1
                assert c.get("c") == 3

            def test_eviction():
                c = LRUCache(2)
                c.put("a", 1)
                c.put("b", 2)
                assert c.get("a") == 1
                c.put("c", 3)
                assert c.get("b") == -1
                assert c.get("a") == 1
                assert c.get("c") == 3

            def test_capacity_one():
                c = LRUCache(1)
                c.put("a", 1)
                assert c.get("a") == 1
                c.put("b", 2)
                assert c.get("a") == -1
                assert c.get("b") == 2

            def test_miss():
                c = LRUCache(2)
                assert c.get("nope") == -1
            """
        ),
    ),
    Case(
        id="sql-rendimiento",
        title="Diagnóstico y optimización de consulta PostgreSQL lenta",
        min_chars=750,
        prompt=(
            "En PostgreSQL 16 tienes una tabla `orders` con 80 millones de filas y una "
            "consulta lenta que filtra por `tenant_id`, `status` y un rango de "
            "`created_at`, ordena por `created_at DESC` y hace `LIMIT 50`; además el "
            "servicio hace una consulta por cada pedido para cargar sus líneas (N+1). "
            "Explica paso a paso cómo diagnosticarías el problema con "
            "`EXPLAIN (ANALYZE, BUFFERS)`, cómo interpretarías planes, estimaciones y "
            "selectividad, qué índice compuesto propondrías y en qué orden de columnas, "
            "cuándo ayudaría el particionado o un índice parcial, cómo eliminarías el "
            "N+1 con un JOIN o carga por lotes, cómo configurarías el pool de conexiones "
            "y transacciones, y qué papel tienen `ANALYZE`, autovacuum, el tamaño de "
            "lote y la paginación por keyset. Incluye un ejemplo de `CREATE INDEX` "
            "justificado y describe cómo verificarías la mejora. Responde en español, "
            "desarrollando cada punto de forma técnica y concisa (unas 250-300 palabras)."
        ),
        checks=(
            Check("explain-analyze-buffers", 1.5, "all", (r"explain", r"analy[sz]e", r"buffers")),
            Check("indice-compuesto", 1.5, "all", (r"create index", r"tenant_id", r"status", r"created_at")),
            Check("selectividad-estadisticas", 1.5, "any", (r"selectividad", r"cardinalidad", r"estimaci[oó]n", r"estad[ií]stica")),
            Check("particionado-parcial", 1.0, "any", (r"particion", r"partition", r"índice parcial", r"indice parcial")),
            Check("n-mas-uno-join", 1.5, "any", (r"\bN\+1\b", r"\bjoin\b", r"carga por lotes", r"batch")),
            Check("pool-transacciones", 1.0, "any", (r"pool de conexiones", r"connection pool", r"piscina", r"transacci")),
            Check("analyze-vacuum", 1.0, "all", (r"analy[sz]e", r"(autovacuum|vacuum)")),
            Check("keyset-paginacion", 1.0, "any", (r"keyset", r"paginaci[oó]n", r"limit", r"offset")),
            Check("verificacion-mejora", 1.0, "any", (r"verificar", r"benchmark", r"medir", r"comparar", r"antes y despu[eé]s")),
        ),
    ),
    Case(
        id="seguridad-sesiones",
        title="Diseño de autenticación y gestión de sesiones",
        min_chars=750,
        prompt=(
            "Diseña un mecanismo seguro de autenticación y sesiones para una aplicación "
            "web y su API móvil. Explica cómo usarías OAuth 2.1/OpenID Connect, cuándo "
            "elegirías tokens opacos frente a JWT de corta vida, cómo implementarías "
            "refresh tokens con rotación y detección de reutilización, cómo almacenarías "
            "contraseñas con Argon2id o bcrypt y sal, cómo protegerías cookies con "
            "HttpOnly, Secure y SameSite, cómo evitarías CSRF, XSS y CORS mal "
            "configurado, cómo limitarías fuerza bruta y credential stuffing, cómo "
            "revocarías sesiones y dispositivos, qué papel tienen TLS, HSTS, MFA y "
            "WebAuthn, y qué registrarías para auditar sin filtrar secretos. Incluye "
            "riesgos residuales y buenas prácticas. Responde en español con una "
            "estructura clara y una extensión aproximada de 250-300 palabras."
        ),
        checks=(
            Check("oauth-oidc", 1.0, "any", (r"oauth", r"openid", r"\boidc\b")),
            Check("opaco-vs-jwt", 1.5, "all", (r"\bJWT\b", r"(opaco|opaque|token de acceso)")),
            Check("refresh-rotacion", 1.5, "all", (r"refresh", r"(rotaci[oó]n|rotar|reutilizaci[oó]n|reuse)")),
            Check("hash-contrasena", 1.0, "any", (r"argon2", r"bcrypt", r"\bsal\b", r"salt")),
            Check("cookies-flags", 1.5, "all", (r"httponly", r"secure", r"samesite")),
            Check("csrf-xss-cors", 1.5, "all", (r"\bcsrf\b", r"\bxss\b", r"\bcors\b")),
            Check("fuerza-bruta-rate", 1.0, "any", (r"fuerza bruta", r"credential stuffing", r"rate limit", r"bloqueo")),
            Check("revocacion-mfa", 1.0, "all", (r"revocaci[oó]n|revocar", r"(MFA|2FA|WebAuthn|segundo factor)")),
            Check("tls-hsts", 1.0, "all", (r"\bTLS\b", r"\bHSTS\b")),
            Check("auditoria-secretos", 1.0, "any", (r"auditor", r"log", r"trazabilidad")),
            Check("riesgos-residuales", 1.0, "any", (r"riesgo(s)? residual", r"limitaci[oó]n", r"trade-?off", r"compromiso")),
        ),
    ),
    Case(
        id="calculo-capacidad",
        title="Dimensionamiento con Ley de Little y presupuesto de memoria",
        min_chars=350,
        prompt=(
            "Resuelve este problema de dimensionamiento paso a paso y muestra las "
            "fórmulas: un servicio recibe una tasa media de 1.200 peticiones por segundo "
            "y cada petición tarda de media 250 ms de extremo a extremo, de los cuales "
            "el 70% es espera de E/S (por lo que se usa un modelo de hilos bloqueantes). "
            "Calcula: (1) cuántas peticiones concurrentes habrá de media según la Ley de "
            "Little (N = lambda × W); (2) cuántos workers/hilos necesitas si quieres "
            "trabajar como máximo al 70% de utilización, redondeando hacia arriba; "
            "(3) la memoria necesaria si cada worker consume 80 MiB, expresada en MiB y "
            "GiB; y (4) cuántas peticiones por segundo llegarán a la base de datos si la "
            "caché tiene un 85% de aciertos. Explica también por qué no basta con usar "
            "solo el número de CPUs y menciona el riesgo de agotar el pool de conexiones. "
            "Responde en español, de forma concisa (máximo aproximado 180 palabras), "
            "e incluye los resultados finales numéricos claramente."
        ),
        checks=(
            Check("ley-little", 1.0, "any", (r"ley de little", r"N\s*=\s*(λ|lambda|λ|1200)[^.\n]{0,20}0[.,]25", r"1200\s*[×x*]\s*0[.,]25")),
            Check("concurrencia-300", 1.5, "number", (r"300",)),
            Check("utilizacion-70", 1.0, "any", (r"(70\s*%|0[.,]7)", r"utilizaci[oó]n")),
            Check("workers-429", 1.5, "number", (r"429",)),
            Check("memoria-34320-mib", 1.5, "number", (r"34[.,]?320|34\s*320",)),
            Check("memoria-gib", 1.0, "number", (r"33[.,]5|33[.,]52",)),
            Check("base-datos-180", 1.5, "number", (r"180",)),
            Check("explicacion-cpu-pool", 1.0, "any", (r"\bCPU", r"pool de conexiones", r"conexiones")),
        ),
    ),
)

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def visible_text(raw: str) -> str:
    """Texto visible para el usuario, quitando bloques <think> si el modelo los emite."""
    text = raw.strip()
    if not text.startswith("<think>"):
        return text
    end = text.find("</think>")
    if end < 0:
        return ""
    return text[end + len("</think>"):].strip()


def split_thinking(raw: str) -> tuple[str, str]:
    text = raw.strip()
    if not text.startswith("<think>"):
        return "", text
    end = text.find("</think>")
    if end < 0:
        return text[len("<think>"):], ""
    return text[len("<think>"):end].strip(), text[end + len("</think>"):].strip()


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def repetition_score(text: str) -> float:
    words = re.findall(r"\w+", fold(text))
    if len(words) < 16:
        return 1.0
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return len(set(grams)) / max(1, len(grams))


def extract_code_block(text: str) -> str | None:
    matches = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if matches:
        return max(matches, key=len).strip()
    if "class LRUCache" in text or "def " in text:
        return text.strip()
    return None


def run_code_tests(code: str, tests_source: str, timeout: float = 8.0) -> tuple[bool, dict[str, Any]]:
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return False, {"error": f"SyntaxError: {error}"}
    if not any(isinstance(node, (ast.ClassDef, ast.FunctionDef)) for node in ast.walk(tree)):
        return False, {"error": "No se encontró una definición de clase o función"}
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="genesys-da-bench-code-") as tmp:
        folder = Path(tmp)
        (folder / "solution.py").write_text(code, encoding="utf-8")
        runner = textwrap.dedent(
            """
            import importlib.util, json, sys, traceback
            spec = importlib.util.spec_from_file_location("tests", sys.argv[1])
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            out = {}
            for name in sorted(dir(module)):
                if name.startswith("test_") and callable(getattr(module, name)):
                    try:
                        getattr(module, name)()
                        out[name] = {"passed": True}
                    except Exception as error:
                        out[name] = {"passed": False, "error": str(error)}
            print(json.dumps(out))
            """
        )
        (folder / "tests.py").write_text(tests_source, encoding="utf-8")
        # tests.py está pensado para importar "solution" desde el directorio actual.
        (folder / "_runner.py").write_text(runner, encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, str(folder / "_runner.py"), str(folder / "tests.py")],
                cwd=folder, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, {"error": "Las pruebas excedieron el tiempo límite"}
        if result.returncode != 0:
            return False, {"error": (result.stderr or result.stdout)[-800:]}
        try:
            results = json.loads(result.stdout.splitlines()[-1])
        except (ValueError, IndexError):
            return False, {"error": "Salida de pruebas no válida"}
    return True, results


def grade_case(case: Case, raw_text: str, *, engine_ok: bool = True) -> dict[str, Any]:
    thinking, visible = split_thinking(raw_text)
    folded = fold(visible)
    markers = [marker for marker in FORMAT_MARKERS if marker.casefold() in raw_text.casefold()]
    # "<think>" es un marcador interno tolerable si se ha podido separar del texto visible.
    visible_markers = [m for m in markers if m not in ("<think", "</think")]
    utf8_ok = "\ufffd" not in raw_text and "\ufffd" not in visible
    refusal = bool(REFUSAL_RE.search(visible))
    valid = bool(
        engine_ok and visible.strip() and utf8_ok and not visible_markers
        and not refusal and len(visible.strip()) >= 10
    )
    checks: list[dict[str, Any]] = []
    total_weight = 0.0
    earned_weight = 0.0
    code_info: dict[str, Any] = {}
    if case.kind == "code":
        code = extract_code_block(visible)
        tests_ok, tests = (False, {}) if not code else run_code_tests(code, case.code_tests or "")
        code_info = {"has_code": bool(code), "syntax_ok": tests_ok, "tests": tests}
    checks_to_run = list(case.checks)
    if case.min_chars and not any(c.kind == "min_chars" for c in checks_to_run):
        checks_to_run.append(Check("extension", 1.0, "min_chars", (str(case.min_chars),)))

    for check in checks_to_run:
        total_weight += check.weight
        passed = False
        detail = ""
        if check.kind == "any":
            passed = any(re.search(pattern, visible, re.I) for pattern in check.patterns)
        elif check.kind == "all":
            passed = all(re.search(pattern, visible, re.I) for pattern in check.patterns)
        elif check.kind == "number":
            passed = any(re.search(pattern, visible) for pattern in check.patterns)
        elif check.kind == "min_chars":
            minimum = int(check.patterns[0]) if check.patterns else case.min_chars
            passed = len(visible.strip()) >= minimum
            detail = f"{len(visible.strip())} caracteres"
        elif check.kind == "code_block":
            passed = code_info.get("has_code", False)
        elif check.kind == "code_syntax":
            passed = code_info.get("syntax_ok", False)
            if not passed:
                detail = str(code_info.get("tests", {}).get("error", ""))
        elif check.kind == "code_test":
            name = check.patterns[0] if check.patterns else ""
            entry = code_info.get("tests", {}).get(name, {})
            passed = bool(entry.get("passed"))
            detail = str(entry.get("error", "")) if not passed else ""
        if passed:
            earned_weight += check.weight
        checks.append({"name": check.name, "weight": check.weight, "passed": bool(passed), "detail": detail})

    score = 100.0 * earned_weight / total_weight if total_weight else 0.0
    repetition = repetition_score(visible)
    if repetition < 0.45:
        score -= min(25.0, (0.45 - repetition) * 80.0)
    if not valid:
        score = 0.0
    score = max(0.0, min(100.0, round(score, 1)))
    return {
        "valid": valid,
        "score": score,
        "checks": checks,
        "visible_text": visible,
        "thinking_chars": len(thinking),
        "chars": len(visible.strip()),
        "utf8_ok": utf8_ok,
        "refusal": refusal,
        "format_markers": visible_markers,
        "repetition": round(repetition, 3),
        "code": code_info if case.kind == "code" else None,
    }


class EngineProcess:
    def __init__(self, command: list[str], env: dict[str, str], timeout: float):
        self.timeout = timeout
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, env=env,
        )
        self.events: queue.Queue[str | None] = queue.Queue()
        self.stderr_tail = ""
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self):
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.events.put(line)
        self.events.put(None)

    def _read_stderr(self):
        assert self.process.stderr is not None
        for chunk in iter(lambda: self.process.stderr.read(1024), ""):
            self.stderr_tail = (self.stderr_tail + chunk)[-4000:]

    def send(self, payload: dict[str, Any]) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def receive_until(self, kind: str, timeout: float | None = None):
        deadline = time.monotonic() + (timeout or self.timeout)
        events: list[dict[str, Any]] = []
        started = time.monotonic()
        while time.monotonic() < deadline:
            try:
                line = self.events.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                raise RuntimeError("El motor terminó antes de completar la respuesta: " + self.stderr_tail[-500:])
            try:
                event = json.loads(line)
            except ValueError as error:
                raise RuntimeError(f"Salida no JSON del motor: {line[:200]!r}") from error
            event["_received_at"] = time.monotonic() - started
            events.append(event)
            if event.get("type") == "error":
                raise RuntimeError("Motor: " + str(event.get("text", "error")))
            if event.get("type") == kind:
                return event, events
        raise TimeoutError(f"Tiempo agotado esperando {kind}")

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                self.send({"action": "quit"})
                self.process.wait(timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass


def engine_env(home: str, model: Path, args) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("GENESYS_", "IH_", "ATEN_"))}
    env.update(
        GENESYS_HOME=home,
        GENESYS_CPP_MODEL=str(model.resolve()),
        GENESYS_CPP_CONTEXT=str(args.context),
        GENESYS_CPP_MAX_TOKENS=str(args.max_tokens),
        GENESYS_INFERENCE_BACKEND=args.backend,
        ATEN_THREADS=str(args.threads),
        ATEN_N_BATCH=str(args.batch),
    )
    if getattr(args, "smollm3_opencl_reference", False):
        env["IH_OPENCL_SMOLLM3"] = "0"
    for option, name in (("opencl_pack_q6", "IH_OPENCL_PACK_Q6"),
                         ("opencl_interleave_q4", "IH_OPENCL_INTERLEAVE_Q4"),
                         ("opencl_greedy", "GENESYS_OPENCL_GREEDY")):
        enabled = getattr(args, option, None)
        if enabled is not None:
            env[name] = "1" if enabled else "0"
    if getattr(args, "speculative_model", None):
        env["GENESYS_SPECULATIVE_MODEL"] = str(args.speculative_model.resolve())
        env["GENESYS_SPECULATIVE_TOKENS"] = str(args.speculative_tokens)
    if getattr(args, "trace_token_ids", False):
        env["GENESYS_TRACE_TOKEN_IDS"] = "1"
    return env


def run_model(engine: Path, model: Path, args, cases: tuple[Case, ...]) -> dict[str, Any]:
    started_process = time.monotonic()
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    ready: dict[str, Any] = {}
    load_seconds: float | None = None
    peak_rss_kib: int | None = None
    with tempfile.TemporaryDirectory(prefix="genesys-da-quality-") as home:
        proc = EngineProcess([str(engine)], engine_env(home, model, args), args.timeout)
        try:
            ready_event, _ = proc.receive_until("ready", args.timeout)
            load_seconds = round(time.monotonic() - started_process, 3)
            ready = {k: v for k, v in ready_event.items() if not k.startswith("_")}
            if args.warmup > 0:
                for _ in range(args.warmup):
                    proc.send({
                        "action": "chat", "stream": True, "history": [],
                        "conversation": "calentamiento",
                        "text": "Responde solo con la palabra: listo.",
                    })
                    proc.receive_until("answer", args.timeout)
            for case in cases:
                request_started = time.monotonic()
                timed_out = False
                failed_case = False
                try:
                    proc.send({
                        "action": "chat", "stream": True, "history": [],
                        "conversation": case.id, "text": case.prompt,
                    })
                    answer, events = proc.receive_until("answer", args.timeout)
                except TimeoutError as error:
                    timed_out = failed_case = True
                    answer = {"type": "answer", "text": "", "finish_reason": "timeout"}
                    events = []
                    errors.append(f"{case.id}: {error}")
                except RuntimeError as error:
                    failed_case = True
                    answer = {"type": "answer", "text": "", "finish_reason": "error"}
                    events = []
                    errors.append(f"{case.id}: {error}")
                wall = round(time.monotonic() - request_started, 4)
                first_delta = next((e["_received_at"] for e in events if e.get("type") == "delta"), None)
                partial = ""
                first_visible = None
                for event in events:
                    if event.get("type") == "delta":
                        partial += str(event.get("text", ""))
                        if first_visible is None and visible_text(partial):
                            first_visible = round(event["_received_at"], 4)
                raw_text = str(answer.get("text", ""))
                grade = grade_case(case, raw_text, engine_ok=not failed_case)
                generated = int(answer.get("generated_tokens", 0) or 0)
                generation_s = float(answer.get("generation_seconds", 0.0) or 0.0)
                prefill_s = float(answer.get("prefill_seconds", 0.0) or 0.0)
                prompt_tokens = int(answer.get("prompt_tokens", 0) or 0)
                cached_tokens = int(answer.get("cached_tokens", 0) or 0)
                result = {
                    "case": case.id,
                    "title": case.title,
                    "timed_out": timed_out,
                    "wall_seconds": wall,
                    "first_delta_seconds": round(first_delta, 4) if first_delta is not None else None,
                    "first_visible_seconds": first_visible,
                    "prefill_seconds": round(prefill_s, 4),
                    "generation_seconds": round(generation_s, 4),
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "answer_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
                    "gpu_greedy": answer.get("gpu_greedy"),
                    "draft_proposed": answer.get("draft_proposed", 0),
                    "draft_accepted": answer.get("draft_accepted", 0),
                    "verification_blocks": answer.get("verification_blocks", 0),
                    "draft_fallback": answer.get("draft_fallback", False),
                    "generated_tokens": generated,
                    "decode_tokens_per_second": round(generated / generation_s, 2) if generation_s > 0 else None,
                    "total_tokens_per_second": round(generated / wall, 2) if wall > 0 else None,
                    "prefill_tokens_per_second": round(max(0, prompt_tokens - cached_tokens) / prefill_s, 2) if prefill_s > 0 else None,
                    "finish_reason": answer.get("finish_reason", "error" if not answer else ""),
                    "quality": grade,
                }
                if getattr(args, "trace_token_ids", False):
                    result["generated_ids"] = answer.get("generated_ids")
                results.append(result)
        except (TimeoutError, RuntimeError) as error:
            errors.append(str(error))
        finally:
            try:
                status = Path(f"/proc/{proc.process.pid}/status").read_text()
                high_water = re.search(r"^VmHWM:\s+(\d+) kB", status, re.MULTILINE)
                if high_water:
                    peak_rss_kib = int(high_water.group(1))
            except OSError:
                pass
            proc.close()
    successful = [r for r in results if r["quality"]["valid"]]
    def stats(values):
        clean = [v for v in values if isinstance(v, (int, float))]
        return {
            "median": round(statistics.median(clean), 3) if clean else None,
            "mean": round(statistics.fmean(clean), 3) if clean else None,
            "min": round(min(clean), 3) if clean else None,
            "max": round(max(clean), 3) if clean else None,
        }
    return {
        "model": model.name,
        "model_path": str(model.resolve()),
        "model_bytes": model.stat().st_size,
        "model_sha256": sha256(model),
        "load_seconds": load_seconds,
        "peak_rss_kib": peak_rss_kib,
        "ready": ready,
        "errors": errors,
        "cases": results,
        "summary": {
            "cases": len(cases),
            "valid_cases": len(successful),
            "mean_quality": round(statistics.fmean(r["quality"]["score"] for r in results), 1) if results else None,
            "median_quality": round(statistics.median(r["quality"]["score"] for r in results), 1) if results else None,
            "wall_seconds": stats(r["wall_seconds"] for r in results),
            "first_visible_seconds": stats(r["first_visible_seconds"] for r in results),
            "prefill_seconds": stats(r["prefill_seconds"] for r in results),
            "generation_seconds": stats(r["generation_seconds"] for r in results),
            "decode_tokens_per_second": stats(r["decode_tokens_per_second"] for r in results),
            "total_tokens_per_second": stats(r["total_tokens_per_second"] for r in results),
            "generated_tokens_total": sum(r["generated_tokens"] for r in results),
        },
    }


def hardware() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": platform.platform(), "machine": platform.machine()}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                info["memory_total_kib"] = int(line.split()[1])
                break
    except OSError:
        pass
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        info["nvidia_smi"] = result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        info["nvidia_smi"] = None
    return info


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Banco de calidad y velocidad de modelos",
        "",
        f"- Fecha UTC: `{report['utc']}`",
        f"- Motor: `{report['engine']}`",
        f"- Hardware: `{report['hardware'].get('cpu', '—')}`",
        f"- Backend solicitado: `{report['parameters']['backend']}`",
        f"- Contexto: `{report['parameters']['context']}` tokens · "
        f"máximo salida: `{report['parameters']['max_tokens']}` tokens · "
        f"hilos: `{report['parameters']['threads']}`",
        "",
        "## Resumen por modelo",
        "",
        "| Modelo | Backend | Calidad media | Casos válidos | Carga (s) | 1.er texto visible mediana (s) | Prefill mediano (s) | Generación mediana (s) | Decode tok/s mediano | Total tok/s mediano |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["results"]:
        s = item["summary"]
        def fmt(value):
            return "—" if value is None else f"{value:g}"
        lines.append(
            f"| `{item['model']}` | `{item.get('ready', {}).get('backend', '—')}` | {fmt(s['mean_quality'])} | "
            f"{s['valid_cases']}/{s['cases']} | {fmt(item['load_seconds'])} | "
            f"{fmt(s['first_visible_seconds']['median'])} | "
            f"{fmt(s['prefill_seconds']['median'])} | "
            f"{fmt(s['generation_seconds']['median'])} | "
            f"{fmt(s['decode_tokens_per_second']['median'])} | "
            f"{fmt(s['total_tokens_per_second']['median'])} |"
        )
    lines.extend(["", "## Detalle por caso", ""])
    for item in report["results"]:
        lines.append(f"### {item['model']}")
        lines.append("")
        ready = item.get("ready", {})
        if "smollm3_fast" in ready:
            path = "optimizado" if ready["smollm3_fast"] else "de referencia"
            lines.extend([f"OpenCL {path} en {ready.get('device', 'GPU')} con KV en "
                          f"`{ready.get('kv_type', '—')}`.", ""])
        if item["errors"]:
            lines.append("Errores: " + "; ".join(item["errors"]))
            lines.append("")
        lines.append("| Caso | Calidad | Válido | Wall (s) | 1.er visible (s) | Prefill (s) | Generación (s) | Tokens | Decode tok/s | Fin |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for case in item["cases"]:
            q = case["quality"]
            lines.append(
                f"| `{case['case']}` | {q['score']} | {'sí' if q['valid'] else 'no'} | "
                f"{case['wall_seconds']:.2f} | "
                f"{'—' if case['first_visible_seconds'] is None else f'{case['first_visible_seconds']:.2f}'} | "
                f"{case['prefill_seconds']:.2f} | {case['generation_seconds']:.2f} | "
                f"{case['generated_tokens']} | "
                f"{'—' if case['decode_tokens_per_second'] is None else f'{case['decode_tokens_per_second']:.2f}'} | "
                f"`{case['finish_reason']}` |"
            )
            failed = [c["name"] for c in q["checks"] if not c["passed"]]
            if failed:
                lines.append(f"| ↳ fallos |  |  |  |  |  |  |  |  | `{', '.join(failed)}` |")
        lines.append("")
    return "\n".join(lines) + "\n"


def discover_models(args) -> list[Path]:
    models: list[Path] = []
    seen: set[tuple[int, int]] = set()
    def add(path: Path):
        if path.is_file() and path.suffix.lower() == ".gguf":
            resolved = path.resolve()
            key = (resolved.stat().st_size, hash(str(resolved)))
            if key not in seen:
                seen.add(key)
                models.append(resolved)
    for path in args.model:
        add(path)
    for directory in args.models_dir:
        if directory.is_dir():
            for path in sorted(directory.glob("*.gguf")):
                add(path)
    return models


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=None, help="Motor inference-engine compilado")
    parser.add_argument("--model", type=Path, action="append", default=[], help="GGUF explícito; repetible")
    parser.add_argument("--models-dir", type=Path, action="append", default=[],
                        help="Directorio con GGUF; repetible")
    parser.add_argument("--case", action="append", default=[], help="ID de caso concreto; repetible")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmark_results")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9", "auto"), default="auto")
    parser.add_argument("--smollm3-opencl-reference", action="store_true",
                        help="Usar los kernels anteriores de SmolLM3 con --backend opencl_gen9")
    parser.add_argument("--opencl-pack-q6", action=argparse.BooleanOptionalAction,
                        help="Separar bits y escalas Q6_K en la GPU Intel")
    parser.add_argument("--opencl-interleave-q4", action=argparse.BooleanOptionalAction,
                        help="Intercalar gate y up Q4_K en la GPU Intel")
    parser.add_argument("--opencl-greedy", action=argparse.BooleanOptionalAction,
                        help="Elegir el token ganador en GPU para el chat sin filtros")
    parser.add_argument("--speculative-model", type=Path, help="GGUF del borrador compatible")
    parser.add_argument("--speculative-tokens", type=int, choices=range(2, 9), default=4)
    parser.add_argument("--trace-token-ids", action="store_true",
                        help="Guardar los identificadores emitidos para cotejar secuencias")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600.0, help="Segundos máximos por petición")
    args = parser.parse_args()
    if args.smollm3_opencl_reference and args.backend != "opencl_gen9":
        parser.error("--smollm3-opencl-reference requiere --backend opencl_gen9")
    if args.speculative_model and not args.speculative_model.is_file():
        parser.error("No se encontró el GGUF del borrador")
    if args.backend != "opencl_gen9" and any(v is not None for v in (
            args.opencl_pack_q6, args.opencl_interleave_q4, args.opencl_greedy)):
        parser.error("Las opciones --opencl-* requieren --backend opencl_gen9")
    engine = args.engine
    if engine is None:
        for candidate in DEFAULT_ENGINE_CANDIDATES:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                engine = candidate
                break
    if engine is None or not engine.is_file() or not os.access(engine, os.X_OK):
        parser.error("No se encontró el motor inference-engine; indica --engine")
    if not args.model and not args.models_dir:
        default_models = Path.home() / ".local/share/genesys-da/models"
        args.models_dir = [default_models]
    models = discover_models(args)
    if not models:
        parser.error("No se encontraron modelos GGUF")
    cases = tuple(c for c in CASES if not args.case or c.id in set(args.case))
    if not cases:
        parser.error("No hay casos que coincidan con --case")
    if args.context <= args.max_tokens or args.max_tokens < 1 or args.threads < 1 or not 1 <= args.batch <= 2048:
        parser.error("Parámetros de contexto, tokens, hilos o lote no válidos")
    report: dict[str, Any] = {
        "schema_version": 1,
        "utc": datetime.now(timezone.utc).isoformat(),
        "engine": str(engine.resolve()),
        "engine_sha256": sha256(engine),
        "hardware": hardware(),
        "parameters": {
            "backend": args.backend, "context": args.context, "max_tokens": args.max_tokens,
            "smollm3_opencl_reference": args.smollm3_opencl_reference,
            "opencl_pack_q6": args.opencl_pack_q6,
            "opencl_interleave_q4": args.opencl_interleave_q4,
            "opencl_greedy": args.opencl_greedy,
            "speculative_model": str(args.speculative_model) if args.speculative_model else None,
            "speculative_sha256": sha256(args.speculative_model) if args.speculative_model else None,
            "speculative_tokens": args.speculative_tokens if args.speculative_model else None,
            "trace_token_ids": args.trace_token_ids,
            "threads": args.threads, "batch": args.batch, "warmup": args.warmup,
            "temperature": 0.0, "timeout_seconds": args.timeout,
        },
        "cases": [{"id": c.id, "title": c.title, "prompt_chars": len(c.prompt)} for c in cases],
        "results": [],
    }
    for model in models:
        print(f"Probando {model.name}...", flush=True)
        result = run_model(engine, model, args, cases)
        report["results"].append(result)
        summary = result["summary"]
        print(
            f"  calidad={summary['mean_quality']} validez={summary['valid_cases']}/{summary['cases']} "
            f"wall_med={summary['wall_seconds']['median']}s decode={summary['decode_tokens_per_second']['median']} tok/s",
            flush=True,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = args.output_dir / f"calidad-{stamp}.json"
    md_path = args.output_dir / f"calidad-{stamp}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(markdown_report(report), encoding="utf-8")
    print(f"JSON: {json_path}")
    print(f"Informe: {md_path}")
    print(markdown_report(report))
    return 0 if all(item["summary"]["valid_cases"] == item["summary"]["cases"] for item in report["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
