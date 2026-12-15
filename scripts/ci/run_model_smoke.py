#!/usr/bin/env python3
"""Run a real T3-style smoke through Genesys Desktop Agent's JSON protocol.

Covered in an isolated data directory: ready, two chat turns, UTF-8 text,
project indexing with a RAG question, code, title and plan. It records every
event and fails if an expected event is missing, empty or times out. It does not
download models or prove answer quality/EOG correctness.
"""
import argparse
import hashlib
import json
import os
import queue
import resource
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = "Eres una asistente local. Responde en español de forma clara y concisa."
FORMAT_MARKERS = (
    "<think", "</think", "<|im_start|>", "<|im_end|>", "<|endoftext|>",
    "<start_of_turn>", "<end_of_turn>", "<|eot_id|>", "<|start_header_id|>",
    "<|end_header_id|>", "[INST]", "[/INST]",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Reader(threading.Thread):
    def __init__(self, stream, output):
        super().__init__(daemon=True)
        self.stream = stream
        self.output = output

    def run(self):
        for line in self.stream:
            self.output.put(line)


class Backend:
    def __init__(self, command, env, timeout):
        self.timeout = timeout
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, env=env,
        )
        self.lines = queue.Queue()
        self.stderr_tail = ""
        Reader(self.process.stdout, self.lines).start()
        self.stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self.stderr_thread.start()

    def _read_stderr(self):
        for chunk in iter(lambda: self.process.stderr.read(1024), ""):
            self.stderr_tail = (self.stderr_tail + chunk)[-4000:]

    def send(self, payload):
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def wait(self, kind, timeout):
        deadline = time.monotonic() + timeout
        events = []
        while time.monotonic() < deadline:
            try:
                line = self.lines.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                break
            if not line:
                raise RuntimeError("El backend terminó antes de " + kind)
            try:
                event = json.loads(line)
            except ValueError:
                raise RuntimeError(
                    f"Salida no JSON del backend: {line.strip()[:200]}"
                )
            events.append(event)
            if event.get("type") == "error":
                raise RuntimeError("Backend: " + event.get("text", "error"))
            if event.get("type") == kind:
                return events
        raise TimeoutError(f"Tiempo agotado esperando {kind}")

    def close(self):
        try:
            if self.process.poll() is None:
                self.send({"action": "quit"})
                self.process.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            try:
                stream.close()
            except OSError:
                pass


def config_for(temp, model, args):
    return {
        "version": 1,
        "data_dir": str(temp / "memory"),
        "developer_mode": True,
        "developer_prompt": SYSTEM,
        "model": {
            "path": str(model), "name": model.name, "n_ctx": args.context,
            "n_gpu_layers": args.gpu_layers, "chat_template": args.template,
            "kv_type_k": args.kv_k, "kv_type_v": args.kv_v,
            "download_url": None, "sha256": None,
        },
        "generation": {
            "top_k": 40, "top_p": 0.95, "temp": 0.0,
            "max_tokens": args.max_tokens,
        },
        "api": {"enabled": False, "host": "127.0.0.1", "port": 8080, "token": None},
        "languages": {"installed": []},
    }


def step(backend, payload, expected, timeout, requested_max=None):
    started = time.monotonic()
    backend.send(payload)
    events = backend.wait(expected, timeout)
    event = events[-1]
    text = event.get("text", "")
    usage = event.get("usage") or {}
    completion = usage.get("completion_tokens")
    result = {
        "action": payload.get("action"),
        "expected": expected,
        "event": event,
        "text": text,
        "elapsed_ms": round((time.monotonic() - started) * 1000),
        "ok": bool(text.strip()),
        "utf8_ok": "\ufffd" not in text,
        "utf8_non_ascii": any(ord(char) > 127 for char in text),
        "format_markers": [
            marker for marker in FORMAT_MARKERS if marker in text
        ],
        "requested_max_tokens": requested_max,
        "eog_suspected": (
            isinstance(completion, int)
            and isinstance(requested_max, int)
            and completion < requested_max
        ) if completion is not None else None,
    }
    result["markers_ok"] = not result["format_markers"]
    if not result["ok"]:
        raise RuntimeError(f"Evento {expected} vacío para {payload.get('action')}")
    if not result["utf8_ok"]:
        raise RuntimeError(
            f"U+FFFD en la respuesta de {payload.get('action')}: "
            f"{text[-120:]!r}"
        )
    if not result["markers_ok"]:
        raise RuntimeError(
            f"Marcadores visibles en {payload.get('action')}: "
            + ", ".join(result["format_markers"])
        )
    return result


def run(args):
    with tempfile.TemporaryDirectory(prefix="genesys-da-t3-") as tmp_name:
        temp = Path(tmp_name)
        (temp / "memory").mkdir()
        (temp / "config.json").write_text(
            json.dumps(config_for(temp, args.model, args)), encoding="utf-8"
        )
        project = temp / "project"
        project.mkdir()
        (project / "guia.txt").write_text(
            "El cielo parece azul por la dispersión de Rayleigh. "
            "La luz azul se dispersa más que la luz roja.\n",
            encoding="utf-8",
        )
        env = os.environ.copy()
        for name in ("MODEL_PATH", "MODEL_NAME", "MODEL_CTX", "MODEL_URL",
                     "GENESYS_N_GPU_LAYERS", "ATEN_N_BATCH"):
            env.pop(name, None)
        env.update(
            GENESYS_HOME=str(temp),
            GENESYS_N_GPU_LAYERS=str(args.gpu_layers),
            ATEN_THREADS=str(args.threads),
            ATEN_N_BATCH=str(args.batch),
        )
        backend = Backend([str(args.backend.resolve())], env, args.timeout)
        steps = []
        errors = []
        try:
            ready = backend.wait("ready", args.timeout)
            steps.append({"action": "ready", "event": ready[-1], "ok": True})
            first = step(
                backend,
                {"action": "chat", "text": "Responde en una frase: ¿por qué parece azul el cielo?",
                 "history": []},
                "answer", args.timeout, args.max_tokens,
            )
            steps.append(first)
            history = [
                {"role": "user", "text": "Responde en una frase: ¿por qué parece azul el cielo?"},
                {"role": "assistant", "text": first["text"]},
            ]
            steps.append(step(
                backend,
                {"action": "chat", "text": "Continúa con una sola frase.",
                 "history": history},
                "answer", args.timeout, args.max_tokens,
            ))
            steps.append(step(
                backend,
                {"action": "chat",
                 "text": "Escribe exactamente: pingüino, ñandú, 日本語.",
                 "history": []},
                "answer", args.timeout, args.max_tokens,
            ))
            steps.append(step(
                backend,
                {"action": "project", "path": str(project)},
                "done", args.timeout,
            ))
            steps.append(step(
                backend,
                {"action": "chat",
                 "text": "Según la guía, ¿por qué parece azul el cielo?",
                 "history": []},
                "answer", args.timeout, args.max_tokens,
            ))
            steps.append(step(
                backend,
                {"action": "code",
                 "text": "Escribe una función Python que sume dos números.",
                 "max_tokens": args.max_tokens, "temperature": 0.0},
                "answer", args.timeout, args.max_tokens,
            ))
            steps.append(step(
                backend,
                {"action": "title",
                 "text": "Conversación sobre el color del cielo y la dispersión de la luz."},
                "title", args.timeout, 24,
            ))
            steps.append(step(
                backend,
                {"action": "plan", "system": SYSTEM,
                 "text": "Planifica en dos pasos cómo revisar un archivo de texto.",
                 "max_tokens": args.max_tokens, "temperature": 0.0},
                "plan", args.timeout, args.max_tokens,
            ))
        except (RuntimeError, TimeoutError, ValueError) as error:
            errors.append(str(error))
        finally:
            backend.close()
        peak_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        report = {
            "schema_version": 1,
            "utc": datetime.now(timezone.utc).isoformat(),
            "scope": (
                "Smoke T3 por el protocolo JSON: dos turnos, UTF-8, proyecto/RAG, "
                "code, title y plan. Comprueba eventos, texto no vacío, UTF-8 y "
                "marcadores; registra EOG heurístico, pero no evalúa calidad ni "
                "confirma el final de generación."
            ),
            "backend": args.backend.name,
            "backend_sha256": sha256(args.backend),
            "model": args.model.name,
            "model_sha256": sha256(args.model),
            "parameters": {
                "context": args.context, "max_tokens": args.max_tokens,
                "threads": args.threads, "batch": args.batch,
                "gpu_layers": args.gpu_layers, "kv_k": args.kv_k,
                "kv_v": args.kv_v,
            },
            "steps": steps,
            "errors": errors,
            "stderr_tail": backend.stderr_tail,
            "peak_child_rss_kib": peak_rss,
            "status": "ok" if not errors else "failed",
        }
        if args.output:
            if args.output.exists():
                raise SystemExit(f"El archivo ya existe: {args.output}")
            args.output.write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n"
            )
        print(json.dumps({
            "status": report["status"],
            "steps": [{"action": item["action"], "ok": item.get("ok")} for item in steps],
            "errors": errors,
        }, indent=2, ensure_ascii=False))
        return 0 if report["status"] == "ok" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--template", default="auto")
    parser.add_argument("--kv-k", default="f16")
    parser.add_argument("--kv-v", default="f16")
    parser.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    for path in (args.backend, args.model):
        if not path.is_file():
            parser.error(f"No existe: {path}")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
