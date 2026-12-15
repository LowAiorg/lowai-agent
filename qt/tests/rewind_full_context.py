"""Compare an edited turn at full context with a clean session.

A conversation is grown until the prompt no longer fits in 512 tokens, so the
engine must drop whole old turns. The last user message is then edited and both
the warm process (with snapshots and a previously trimmed prompt) and a fresh
process receive the same history. The answer must match and neither may fail.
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
        self.home = tempfile.TemporaryDirectory(prefix="genesys-da-full-")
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


def verify(engine, model, backend):
    warm = Engine(engine, model, backend)
    try:
        family = warm.ready.get("model_family", "")
        dense = family in {"smollm3", "qwen2"} and (backend == "cpu" or family == "smollm3")
        if not (family.startswith("lfm2") or dense):
            print("contexto lleno: se omite, restauración no compatible")
            return
        history = []
        last_question = ""
        lengths = []
        for turn in range(12):
            last_question = (
                f"Turno {turn}. Escribe una frase breve sobre el mar, "
                "los barcos, el viento y las olas del puerto.")
            answer = warm.chat(last_question, history)
            lengths.append(answer["prompt_tokens"])
            history.extend([dict(role="user", text=last_question),
                            dict(role="assistant", text=answer["text"])])
        if dense and not any(b < a for a, b in zip(lengths, lengths[1:])):
            raise RuntimeError("La conversación no llegó a desplazar el historial")
        edited = last_question.rsplit(" ", 1)[0] + " montaña."
        previous = history[:-2]
        rewound = warm.chat(edited, previous)
        warm_cached = rewound["cached_tokens"]
        warm_prompt = rewound["prompt_tokens"]
        warm_peak = int(next(line for line in Path(f"/proc/{warm.process.pid}/status").read_text().splitlines()
                             if line.startswith("VmHWM:")).split()[1])
    finally:
        warm.close()

    clean = Engine(engine, model, backend)
    try:
        expected = clean.chat(edited, previous)
        clean_peak = int(next(line for line in Path(f"/proc/{clean.process.pid}/status").read_text().splitlines()
                              if line.startswith("VmHWM:")).split()[1])
    finally:
        clean.close()

    if not rewound["text"].strip() or not expected["text"].strip():
        raise RuntimeError("Una de las respuestas salió vacía con el contexto lleno")
    if dense and (warm_cached <= 0 or expected["cached_tokens"] != 0):
        raise RuntimeError("No se comparó la caché densa con una sesión limpia")
    if rewound["text"] != expected["text"]:
        raise RuntimeError(
            f"La respuesta con contexto lleno difiere: {rewound['text']!r} != {expected['text']!r}")
    print(json.dumps(dict(
        status="ok", backend=backend, model=Path(model).name,
        prompt_lengths=lengths,
        warm_cached_tokens=warm_cached, warm_prompt_tokens=warm_prompt,
        clean_prompt_tokens=expected["prompt_tokens"],
        warm_peak_rss_kib=warm_peak, clean_peak_rss_kib=clean_peak,
        answer=rewound["text"]), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="cpu")
    args = parser.parse_args()
    model = args.model or os.environ.get("GENESYS_TEST_MODEL")
    if not model:
        print("contexto lleno: se omite, configura GENESYS_TEST_MODEL o pasa un GGUF")
        sys.exit(0)
    try:
        verify(str(Path(args.engine).resolve()), str(Path(model).resolve()),
               args.backend)
    except RuntimeError as failure:
        print(f"contexto lleno: {failure}", file=sys.stderr)
        sys.exit(1)
