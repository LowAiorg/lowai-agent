"""Compare cached continuations with clean sessions in four edit scenarios.

- identical prefix: a normal third turn
- last word: only the final word of the second user message changes
- topic change: an unrelated question keeps the shared prefix
- memory change: a new name changes the system card and must reset safely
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
        self.home = tempfile.TemporaryDirectory(prefix="genesys-da-matrix-")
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

    def chat(self, text, history):
        self.process.stdin.write(json.dumps(dict(
            action="chat", stream=False, text=text, history=history)) + "\n")
        self.process.stdin.flush()
        return self.receive("answer")

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"action":"quit"}\n')
            self.process.stdin.flush()
            self.process.wait(timeout=30)
        self.home.cleanup()


def setup(engine, model, backend, questions):
    session = Engine(engine, model, backend)
    history = []
    answers = []
    for question in questions:
        answer = session.chat(question, history)
        answers.append(answer)
        history.extend([dict(role="user", text=question),
                        dict(role="assistant", text=answer["text"])])
    return session, history, answers


def scenario(engine, model, backend, name, setup_questions, final_question,
             final_history_index, expected_cache):
    warm, history, answers = setup(engine, model, backend, setup_questions)
    try:
        final_history = history[:final_history_index] if final_history_index is not None else history
        rewound = warm.chat(final_question, final_history)
    finally:
        warm.close()

    clean = Engine(engine, model, backend)
    try:
        expected = clean.chat(final_question, final_history)
    finally:
        clean.close()

    if rewound["text"] != expected["text"]:
        raise RuntimeError(
            f"{name}: la respuesta difiere: {rewound['text']!r} != {expected['text']!r}")
    if expected["cached_tokens"] != 0:
        raise RuntimeError(f"{name}: la sesión limpia reutilizó caché")
    if expected_cache == "positive" and rewound["cached_tokens"] <= 0:
        raise RuntimeError(f"{name}: no se reutilizó el prefijo esperado")
    if expected_cache == "zero" and rewound["cached_tokens"] != 0:
        raise RuntimeError(f"{name}: se reutilizó un prefijo inválido")
    return dict(status="ok", scenario=name, backend=backend,
                cached_tokens=rewound["cached_tokens"],
                prompt_tokens=rewound["prompt_tokens"],
                answer=rewound["text"])


def verify(engine, model, backend):
    probe = Engine(engine, model, backend)
    try:
        if not str(probe.ready.get("model_family", "")).startswith("lfm2"):
            print("matriz rewind: se omite, el modelo no es LFM2")
            return
    finally:
        probe.close()

    first = "Mi gato se llama Nube. Responde solo: entendido."
    second = "Escribe una frase breve sobre el mar azul."
    third = "Escribe otra frase breve sobre el mar."
    unrelated = "Escribe una frase breve sobre Saturno y sus anillos."
    new_name = "Ahora me llamo Bea. Escribe una frase breve sobre el mar."

    results = [
        scenario(engine, model, backend, "prefijo_identico", [first, second],
                 third, None, "positive"),
        scenario(engine, model, backend, "ultima_palabra", [first, second],
                 "Escribe una frase breve sobre el mar verde.", 2, "positive"),
        scenario(engine, model, backend, "cambio_tema", [first], unrelated,
                 None, "positive"),
        scenario(engine, model, backend, "cambio_memoria", [first], new_name,
                 None, "zero"),
    ]
    print(json.dumps(dict(status="ok", backend=backend, model=Path(model).name,
                          scenarios=results), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="cpu")
    args = parser.parse_args()
    model = args.model or os.environ.get("GENESYS_TEST_MODEL")
    if not model:
        print("matriz rewind: se omite, configura GENESYS_TEST_MODEL o pasa un GGUF")
        sys.exit(0)
    try:
        verify(str(Path(args.engine).resolve()), str(Path(model).resolve()),
               args.backend)
    except RuntimeError as failure:
        print(f"matriz rewind: {failure}", file=sys.stderr)
        sys.exit(1)
