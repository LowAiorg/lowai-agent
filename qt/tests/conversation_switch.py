"""Check conversation-aware LFM2 cache points across a switch.

The warm process opens conversation A, then B, advances B twice, and returns to
A. A must find its own earlier turn boundary even though it is no longer the
newest point. A request tagged with a different conversation must not reuse A's
point, but must still produce the same answer as a clean session.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


class Engine:
    def __init__(self, engine, model, backend):
        self.home = tempfile.TemporaryDirectory(prefix="genesys-da-switch-")
        env = dict(os.environ, GENESYS_HOME=self.home.name, GENESYS_CPP_MODEL=model,
                   GENESYS_CPP_CONTEXT="512", GENESYS_CPP_MAX_TOKENS="16",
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

    def chat(self, text, history, conversation):
        request = dict(action="chat", stream=False, text=text, history=history,
                       conversation=conversation)
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        return self.receive("answer")

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"action":"quit"}\n')
            self.process.stdin.flush()
        self.process.wait(timeout=30)
        self.home.cleanup()


def turn(question, answer):
    return [dict(role="user", text=question), dict(role="assistant", text=answer)]


def verify(engine, model, backend):
    first_a = "Hola, soy Ana. Responde solo: entendido."
    first_b = "Hola, conversación B. Responde solo: entendido."
    second_b = "Escribe una frase breve sobre el mar."
    second_a = "Escribe una frase breve sobre la montaña."

    warm = Engine(engine, model, backend)
    try:
        if not str(warm.ready.get("model_family", "")).startswith("lfm2"):
            print("cambio de conversación: se omite, el modelo no es LFM2")
            return
        answer_a = warm.chat(first_a, [], "A")
        answer_b = warm.chat(first_b, [], "B")
        warm.chat(second_b, turn(first_b, answer_b["text"]), "B")
        history_a = turn(first_a, answer_a["text"])

        back = warm.chat(second_a, history_a, "A")
        isolated = warm.chat(second_a, history_a, "C")
    finally:
        warm.close()

    clean = Engine(engine, model, backend)
    try:
        if not str(clean.ready.get("model_family", "")).startswith("lfm2"):
            print("cambio de conversación: se omite, el modelo no es LFM2")
            return
        expected = clean.chat(second_a, history_a, "A")
    finally:
        clean.close()

    if back["text"] != expected["text"]:
        raise RuntimeError(
            f"La vuelta a A difiere de la sesión limpia: {back['text']!r} != {expected['text']!r}")
    if back["cached_tokens"] <= 0:
        raise RuntimeError("La vuelta a A no restauró su punto de conversación")
    if expected["cached_tokens"] != 0:
        raise RuntimeError("La sesión limpia reutilizó caché inesperadamente")
    if isolated["cached_tokens"] != 0:
        raise RuntimeError("Una conversación distinta reutilizó el punto de A")
    if isolated["text"] != expected["text"]:
        raise RuntimeError("La conversación aislada no coincide con la sesión limpia")

    print(json.dumps(dict(
        status="ok", backend=backend, model=Path(model).name,
        model_family=warm.ready.get("model_family"),
        cached_on_return=back["cached_tokens"],
        cached_isolated=isolated["cached_tokens"],
        answer=back["text"]), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="cpu")
    args = parser.parse_args()
    model = args.model or os.environ.get("GENESYS_TEST_MODEL")
    if not model:
        print("cambio de conversación: se omite, configura GENESYS_TEST_MODEL o pasa un GGUF")
        sys.exit(0)
    try:
        verify(str(Path(args.engine).resolve()), str(Path(model).resolve()),
               args.backend)
    except RuntimeError as failure:
        print(f"cambio de conversación: {failure}", file=sys.stderr)
        sys.exit(1)
