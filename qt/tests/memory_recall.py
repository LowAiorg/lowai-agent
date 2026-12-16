"""Exercise the per-conversation memory index with a real LFM2 model.

Scenarios:
1. A fact stored outside the visible history is still recalled directly.
2. A tombstone newer than the statement suppresses the direct memory answer.
3. A statement newer than the tombstone is learned again.
4. A fact survives a history far beyond the configured context window.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

T1 = "2026-12-12T10:00:00Z"
T2 = "2026-12-12T10:05:00Z"
T3 = "2026-12-12T10:10:00Z"


class Engine:
    def __init__(self, engine, model, backend):
        self.home = tempfile.TemporaryDirectory(prefix="genesys-da-memory-")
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

    def chat(self, text, history=None, memory=None, forgotten=None, shared=None):
        request = dict(action="chat", stream=False, text=text,
                       history=history or [])
        if memory:
            request["memory"] = memory
        if forgotten:
            request["memory_forget"] = forgotten
        if shared:
            request["memory_global"] = shared
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        return self.receive("answer")

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"action":"quit"}\n')
            self.process.stdin.flush()
        self.process.wait(timeout=30)
        self.home.cleanup()


def history_with_fact():
    return [
        dict(role="user", text="Mi gato se llama Nube. Responde solo: entendido.",
             timestamp=T1),
        dict(role="assistant", text="Entendido.", timestamp=T1),
    ]


def verify(engine, model, backend):
    session = Engine(engine, model, backend)
    try:
        if not str(session.ready.get("model_family", "")).startswith("lfm2"):
            print("memoria: se omite, el modelo no es LFM2")
            return
        stored = {"cat": {"value": "Nube", "updated": T1}}
        direct = session.chat("¿Cómo se llama mi gato?", memory=stored)
        if direct.get("source") != "conversation_memory":
            raise RuntimeError(f"No recuperó el índice persistido: {direct}")
        if direct["text"] != "Tu gato se llama Nube.":
            raise RuntimeError(f"Respuesta de memoria inesperada: {direct['text']!r}")
        if direct.get("memory", {}).get("cat", {}).get("value") != "Nube":
            raise RuntimeError(f"El evento no devolvió el índice: {direct}")

        forgotten = session.chat("¿Cómo se llama mi gato?", history=history_with_fact(),
                                 memory=stored, forgotten={"cat": T2})
        if forgotten.get("source") == "conversation_memory":
            raise RuntimeError("El tombstone no bloqueó el dato olvidado")

        relearned = session.chat(
            "¿Cómo se llama mi gato?",
            history=history_with_fact() + [
                dict(role="user", text="Ahora mi gato se llama Luna.",
                     timestamp=T3),
                dict(role="assistant", text="Vale.", timestamp=T3),
            ],
            forgotten={"cat": T2})
        if relearned.get("source") != "conversation_memory":
            raise RuntimeError(f"No aprendió el dato posterior al olvido: {relearned}")
        if relearned["text"] != "Tu gato se llama Luna.":
            raise RuntimeError(f"Recuperó el dato antiguo: {relearned['text']!r}")

        shared = session.chat("¿Cómo se llama mi gato?", shared=stored)
        if shared.get("source") != "conversation_memory" or shared["text"] != "Tu gato se llama Nube.":
            raise RuntimeError(f"No recuperó la memoria compartida: {shared}")

        shared_forgotten = session.chat("¿Cómo se llama mi gato?", forgotten={"cat": T2},
                                        shared=stored)
        if shared_forgotten.get("source") == "conversation_memory":
            raise RuntimeError("El tombstone local permitió reintroducir el dato compartido")

        local_wins = session.chat(
            "¿Cómo se llama mi gato?",
            memory={"cat": {"value": "Luna", "updated": T3}},
            shared=stored)
        if local_wins.get("source") != "conversation_memory" or local_wins["text"] != "Tu gato se llama Luna.":
            raise RuntimeError(f"La memoria local no tuvo prioridad: {local_wins}")

        long_history = [dict(role="user",
                             text="Recuerda: mi gato se llama Nube. " + ("relleno " * 20),
                             timestamp=T1),
                        dict(role="assistant", text="Entendido.", timestamp=T1)]
        for index in range(60):
            long_history.append(dict(role="user",
                                     text=f"Mensaje {index} de relleno para agotar la ventana de contexto.",
                                     timestamp=T3))
            long_history.append(dict(role="assistant", text="Vale.", timestamp=T3))
        recalled = session.chat("¿Cómo se llama mi gato?", history=long_history)
        if recalled.get("source") != "conversation_memory":
            raise RuntimeError(f"No recuperó el dato fuera de la ventana: {recalled}")
        if recalled["text"] != "Tu gato se llama Nube.":
            raise RuntimeError(f"Respuesta fuera de ventana inesperada: {recalled['text']!r}")

        print(json.dumps(dict(status="ok", backend=backend, model=Path(model).name,
                              with_index=direct["text"], forgotten_tokens=forgotten["generated_tokens"],
                              relearned=relearned["text"], shared=shared["text"],
                              local_priority=local_wins["text"], outside_window=recalled["text"]),
                         ensure_ascii=False))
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
        print("memoria: se omite, configura GENESYS_TEST_MODEL o pasa un GGUF")
        sys.exit(0)
    try:
        verify(str(Path(args.engine).resolve()), str(Path(model).resolve()),
               args.backend)
    except RuntimeError as failure:
        print(f"memoria: {failure}", file=sys.stderr)
        sys.exit(1)
