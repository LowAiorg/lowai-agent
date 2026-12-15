"""Stop a running LFM2 turn with SIGTERM and keep the engine usable.

The engine installs a SIGTERM handler that only sets a flag. The generation loop
checks it between tokens, returns a cancelled answer, resets the partial prefix
and keeps the process (and its turn snapshots) alive.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


class Engine:
    def __init__(self, engine, model, backend):
        self.home = tempfile.TemporaryDirectory(prefix="genesys-da-cancel-")
        env = dict(os.environ, GENESYS_HOME=self.home.name, GENESYS_CPP_MODEL=model,
                   GENESYS_CPP_CONTEXT="512", GENESYS_CPP_MAX_TOKENS="128",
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

    def send(self, text, history=None):
        self.process.stdin.write(json.dumps(dict(
            action="chat", stream=True, text=text, history=history or [])) + "\n")
        self.process.stdin.flush()

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"action":"quit"}\n')
            self.process.stdin.flush()
            self.process.wait(timeout=30)
        self.home.cleanup()


def verify(engine, model, backend):
    session = Engine(engine, model, backend)
    try:
        if not str(session.ready.get("model_family", "")).startswith("lfm2"):
            print("cancelación: se omite, el modelo no es LFM2")
            return
        session.send("Escribe una historia larga sobre el mar y sus barcos.")
        time.sleep(0.2)
        if session.process.poll() is not None:
            raise RuntimeError("El motor terminó antes de poder cancelar")
        session.process.terminate()
        cancelled = session.receive("answer")
        if not cancelled.get("cancelled"):
            raise RuntimeError(f"La respuesta no se marcó como cancelada: {cancelled}")
        if session.process.poll() is not None:
            raise RuntimeError("El motor terminó después de cancelar")

        session.send("Responde solo: hola.")
        recovered = session.receive("answer")
        if recovered.get("cancelled") or not recovered.get("text", "").strip():
            raise RuntimeError(f"El motor no se recuperó: {recovered}")
        print(json.dumps(dict(status="ok", backend=backend, model=Path(model).name,
                              cancelled=cancelled.get("text", "")[:80],
                              recovered=recovered["text"]), ensure_ascii=False))
    finally:
        session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="cpu")
    args = parser.parse_args()
    model = args.model or os.environ.get("GENESYS_TEST_MODEL")
    if not model:
        print("cancelación: se omite, configura GENESYS_TEST_MODEL o pasa un GGUF")
        sys.exit(0)
    try:
        verify(str(Path(args.engine).resolve()), str(Path(model).resolve()),
               args.backend)
    except RuntimeError as failure:
        print(f"cancelación: {failure}", file=sys.stderr)
        sys.exit(1)
