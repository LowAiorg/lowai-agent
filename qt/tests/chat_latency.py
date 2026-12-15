"""Measure four turns in one Genesys Desktop Agent engine process (CPU, greedy).

The second turn introduces the memory card, the third exercises KV reuse and the
fourth exercises deterministic memory.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


def measure(engine, model, session, backend, cold=False):
    if cold:
        descriptor = os.open(model, os.O_RDONLY)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)
    with tempfile.TemporaryDirectory() as home:
        env = dict(os.environ, GENESYS_HOME=home, GENESYS_CPP_MODEL=model,
                   GENESYS_CPP_CONTEXT="512", GENESYS_CPP_MAX_TOKENS="16",
                   GENESYS_INFERENCE_BACKEND=backend, IH_CPU_THREADS="4")
        process_started = time.monotonic()
        with subprocess.Popen([engine], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, bufsize=1) as proc:
            first_text = None

            def receive(kind):
                nonlocal first_text
                for line in proc.stdout:
                    event = json.loads(line)
                    if event["type"] == "delta" and first_text is None:
                        first_text = time.monotonic()
                    if event["type"] == "error":
                        raise RuntimeError(event["text"])
                    if event["type"] == kind:
                        return event
                raise RuntimeError("Motor terminado")

            try:
                receive("ready")
                load_seconds = round(time.monotonic() - process_started, 3)
                history = []
                for question in ("Mi gato se llama Nube. Responde solo: entendido.",
                                 "Escribe una frase breve sobre mi gato.",
                                 "Escribe otra frase breve sobre mi gato.",
                                 "¿Cómo se llama mi gato? Responde solo el nombre."):
                    first_text = None
                    start = time.monotonic()
                    proc.stdin.write(json.dumps(dict(action="chat", stream=True, text=question, history=history)) + "\n")
                    proc.stdin.flush()
                    answer = receive("answer")
                    elapsed = time.monotonic() - start
                    status = Path(f"/proc/{proc.pid}/status").read_text()
                    peak_kib = int(next(line for line in status.splitlines() if line.startswith("VmHWM:")).split()[1])
                    print(json.dumps(dict(session=session, backend=backend, cold=cold,
                                          load_seconds=load_seconds, peak_rss_kib=peak_kib,
                                          model=Path(model).name, turn=len(history)//2 + 1,
                                          first_delta_seconds=round(first_text-start, 3) if first_text else None,
                                          wall_seconds=round(elapsed, 3), **answer),
                                     ensure_ascii=False), flush=True)
                    history.extend([dict(role="user", text=question), dict(role="assistant", text=answer["text"])])
            finally:
                if proc.poll() is None:
                    proc.stdin.write('{"action":"quit"}\n')
                    proc.stdin.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("models", nargs="+")
    parser.add_argument("--sessions", type=int, default=1)
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="cpu")
    parser.add_argument("--cold", action="store_true",
                        help="pide al sistema descartar las páginas del GGUF antes de cada sesión")
    args = parser.parse_args()
    if args.sessions < 1:
        parser.error("--sessions debe ser positivo")
    for session in range(1, args.sessions + 1):
        for candidate in args.models:
            measure(args.engine, candidate, session, args.backend, args.cold)
