"""Check that a rewind matches a clean session with the same history.

The warm process answers one turn, receives a second turn, and then resends an
edited version of that second user message. The edit diverges inside the cached
conversation, so the engine must restore the previous turn boundary. A second,
fresh process prefills the edited history from scratch. Both must produce the
same greedy answer.

Without the snapshot path LFM2 resets the whole session, so this test still
passes but reports cached_tokens == 0. The assertion that cached_tokens > 0
distinguishes a real rewind from a full reload.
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
        self.home = tempfile.TemporaryDirectory(prefix="genesys-da-rewind-")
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
            action="chat", stream=True, text=text, history=history)) + "\n")
        self.process.stdin.flush()
        return self.receive("answer")

    def peak_rss_kib(self):
        status = Path(f"/proc/{self.process.pid}/status").read_text()
        return int(next(line for line in status.splitlines()
                        if line.startswith("VmHWM:")).split()[1])

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"action":"quit"}\n')
            self.process.stdin.flush()
        self.process.wait(timeout=30)
        self.home.cleanup()


def verify(engine, model, backend):
    first = "Mi gato se llama Nube. Responde solo: entendido."
    second = "Escribe una frase breve sobre mi gato."
    edited = "Escribe una frase breve sobre el mar."
    history = []

    warm = Engine(engine, model, backend)
    try:
        family = warm.ready.get("model_family", "")
        if not (family.startswith("lfm2") or family == "smollm3" or
                (family == "qwen2" and backend == "cpu")):
            print("rewind: se omite, el motor no admite este tipo de restauración")
            return
        initial = warm.chat(first, history)
        history = [dict(role="user", text=first),
                   dict(role="assistant", text=initial["text"])]
        warm.chat(second, history)
        rewound = warm.chat(edited, history)
        warm_peak = warm.peak_rss_kib()
    finally:
        warm.close()

    clean = Engine(engine, model, backend)
    try:
        expected = clean.chat(edited, history)
        clean_peak = clean.peak_rss_kib()
    finally:
        clean.close()

    if rewound["text"] != expected["text"]:
        raise RuntimeError(
            "La respuesta tras restaurar difiere de la sesión limpia: "
            f"{rewound['text']!r} != {expected['text']!r}")
    if rewound["cached_tokens"] <= 0:
        raise RuntimeError(
            "El motor reinició la sesión en vez de reutilizar el prefijo")
    if expected["cached_tokens"] != 0:
        raise RuntimeError("La sesión limpia reutilizó caché inesperadamente")
    print(json.dumps(dict(
        status="ok", backend=backend, model=Path(model).name,
        model_family=warm.ready.get("model_family"),
        warm_cached_tokens=rewound["cached_tokens"],
        warm_prompt_tokens=rewound["prompt_tokens"],
        clean_prompt_tokens=expected["prompt_tokens"],
        warm_prefill_seconds=rewound["prefill_seconds"],
        clean_prefill_seconds=expected["prefill_seconds"],
        warm_total_seconds=rewound["prefill_seconds"] + rewound["generation_seconds"],
        clean_total_seconds=expected["prefill_seconds"] + expected["generation_seconds"],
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
        print("rewind: se omite, configura GENESYS_TEST_MODEL o pasa un GGUF")
        sys.exit(0)
    try:
        verify(str(Path(args.engine).resolve()), str(Path(model).resolve()),
               args.backend)
    except RuntimeError as failure:
        print(f"rewind: {failure}", file=sys.stderr)
        sys.exit(1)
