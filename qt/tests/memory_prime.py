"""Prime the system + memory prefix and verify the next turn reuses it.

The prime request prefills the stable system message with the memory card. The
following greedy chat must reuse that prefix, produce the same text as a clean
session, and report a shorter prefill.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

MEMORY = {"cat": {"value": "Nube", "updated": "2026-12-12T10:00:00Z"}}
QUESTION = "Escribe una frase breve sobre el mar."


class Engine:
    def __init__(self, engine, model, backend):
        self.home = tempfile.TemporaryDirectory(prefix="genesys-da-prime-")
        env = dict(os.environ, GENESYS_HOME=self.home.name, GENESYS_CPP_MODEL=model,
                   GENESYS_CPP_CONTEXT="512", GENESYS_CPP_MAX_TOKENS="16",
                   GENESYS_CPP_TEMPERATURE="0",
                   GENESYS_INFERENCE_BACKEND=backend, IH_CPU_THREADS="4")
        self.process = subprocess.Popen(
            [engine], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1)
        self.ready = self.receive("ready")

    def receive(self, kind):
        for line in self.process.stdout:
            event = json.loads(line)
            if event["type"] == "error":
                raise RuntimeError(event["text"])
            if event["type"] == kind:
                return event
        raise RuntimeError("Motor terminado")

    def prime(self, history, memory, conversation):
        self.process.stdin.write(json.dumps(dict(
            action="prime", history=history, memory=memory,
            conversation=conversation)) + "\n")
        self.process.stdin.flush()
        return self.receive("primed")

    def chat(self, text, history, memory, conversation):
        self.process.stdin.write(json.dumps(dict(
            action="chat", stream=False, text=text, history=history,
            memory=memory, conversation=conversation)) + "\n")
        self.process.stdin.flush()
        return self.receive("answer")

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"action":"quit"}\n')
            self.process.stdin.flush()
        self.process.wait(timeout=60)
        self.home.cleanup()


def verify(engine, model, backend):
    warm = Engine(engine, model, backend)
    try:
        primed = warm.prime([], MEMORY, "prime-test")
        if primed["cached_tokens"] <= 0:
            raise RuntimeError("La precarga no guardó tokens")
        answer = warm.chat(QUESTION, [], MEMORY, "prime-test")
        if answer["cached_tokens"] <= 0:
            raise RuntimeError("El primer turno no reutilizó la precarga")
    finally:
        warm.close()

    clean = Engine(engine, model, backend)
    try:
        expected = clean.chat(QUESTION, [], MEMORY, "prime-clean")
    finally:
        clean.close()

    if answer["text"] != expected["text"]:
        raise RuntimeError(
            f"El texto precargado difiere: {answer['text']!r} != {expected['text']!r}")
    print(json.dumps(dict(
        status="ok", backend=backend, model=Path(model).name,
        primed_tokens=primed["cached_tokens"],
        primed_seconds=round(primed["prefill_seconds"], 3),
        chat_cached_tokens=answer["cached_tokens"],
        chat_prefill_seconds=round(answer["prefill_seconds"], 3),
        clean_prefill_seconds=round(expected["prefill_seconds"], 3),
        text=answer["text"]), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="cpu")
    args = parser.parse_args()
    model = args.model or os.environ.get("GENESYS_TEST_MODEL")
    if not model:
        print("precarga de memoria: se omite, configura GENESYS_TEST_MODEL o pasa un GGUF")
        sys.exit(0)
    try:
        verify(str(Path(args.engine).resolve()), str(Path(model).resolve()),
               args.backend)
    except RuntimeError as failure:
        print(f"precarga de memoria: {failure}", file=sys.stderr)
        sys.exit(1)
