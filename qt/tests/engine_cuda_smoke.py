#!/usr/bin/env python3
"""Opt-in real CUDA test; no user data is modified."""
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Uso: engine_cuda_smoke.py MOTOR GGUF")
    engine, model = (str(Path(value).resolve()) for value in sys.argv[1:])
    env = os.environ.copy()
    env.update(GENESYS_CPP_MODEL=model, GENESYS_CPP_CONTEXT="1024", GENESYS_CPP_MAX_TOKENS="32", GENESYS_N_GPU_LAYERS="1", ATEN_THREADS="4")
    env.pop("GENESYS_CPP_KNOWLEDGE_DIR", None)
    env.pop("GENESYS_CPP_INDEX_DIR", None)
    with tempfile.TemporaryFile(mode="w+") as errors:
        process = subprocess.Popen([engine], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=errors, text=True, bufsize=1)
        lines = queue.Queue()
        threading.Thread(target=lambda: [lines.put(line) for line in process.stdout], daemon=True).start()

        def wait(kind):
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                try:
                    event = json.loads(lines.get(timeout=min(0.5, max(0.01, deadline - time.monotonic()))))
                except queue.Empty as exc:
                    if process.poll() is not None:
                        errors.seek(0)
                        raise RuntimeError(f"El motor terminó antes de {kind}: {errors.read()[-2000:]}") from exc
                    continue
                if event.get("type") == "error":
                    raise AssertionError(event.get("text"))
                if event.get("type") == kind:
                    return event
            raise TimeoutError(f"No llegó {kind}")

        try:
            ready = wait("ready")
            assert ready.get("gpu_layers_requested") == 1 and ready.get("gpu_offload_supported") is True, ready
            process.stdin.write(json.dumps({"action": "chat", "text": "Di hola en una frase.", "history": []}) + "\n")
            process.stdin.flush()
            assert wait("answer")["text"].strip()
            process.stdin.write('{"action":"quit"}\n')
            process.stdin.flush()
            process.wait(timeout=10)
            assert process.returncode == 0
            errors.seek(0)
            log = errors.read()
            assert re.search(r"offloaded [1-9]\d*/\d+ layers to GPU", log), "No se observaron capas cargadas en GPU"
            print("Motor C++ CUDA: inferencia correcta y capas cargadas en GPU: OK")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdin.close()
            process.stdout.close()


if __name__ == "__main__":
    main()
