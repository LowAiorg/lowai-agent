"""Measure LFM2 cache-point capture as the conversation grows.

The engine reports the size and time of each turn-boundary snapshot. The test
checks the four-point / 192 MiB bounds and reports the median and worst capture.
Dense models do not need snapshots and are skipped.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile


class Engine:
    def __init__(self, engine, model, backend, context):
        self.home = tempfile.TemporaryDirectory(prefix="genesys-da-cache-points-")
        env = dict(os.environ, GENESYS_HOME=self.home.name, GENESYS_CPP_MODEL=model,
                   GENESYS_CPP_CONTEXT=str(context), GENESYS_CPP_MAX_TOKENS="16",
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

    def chat(self, text, history):
        self.process.stdin.write(json.dumps(dict(
            action="chat", stream=False, text=text, history=history,
            conversation="cache-points")) + "\n")
        self.process.stdin.flush()
        return self.receive("answer")

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"action":"quit"}\n')
            self.process.stdin.flush()
        self.process.wait(timeout=60)
        self.home.cleanup()


def verify(engine, model, backend, turns, context):
    warm = Engine(engine, model, backend, context)
    samples = []
    history = []
    try:
        if not str(warm.ready.get("model_family", "")).startswith("lfm2"):
            print("cache points: se omite, el modelo no es LFM2")
            return
        for index in range(turns):
            answer = warm.chat(f"Escribe una frase breve sobre el tema {index}.", history)
            if "cache_point_bytes" not in answer:
                raise RuntimeError("La respuesta no incluye métricas de la instantánea")
            samples.append({
                "turn": index + 1,
                "bytes": answer["cache_point_bytes"],
                "total_bytes": answer["cache_point_total_bytes"],
                "count": answer["cache_point_count"],
                "seconds": answer["cache_point_seconds"],
                "prefill_seconds": answer["prefill_seconds"],
                "cached_tokens": answer["cached_tokens"],
            })
            history.append(dict(role="user", text=f"Escribe una frase breve sobre el tema {index}."))
            history.append(dict(role="assistant", text=answer["text"]))
    finally:
        warm.close()

    limit = 192 * 1024 * 1024
    for sample in samples:
        if sample["count"] > 4:
            raise RuntimeError(f"Más de cuatro instantáneas: {sample}")
        if sample["total_bytes"] > limit:
            raise RuntimeError(f"Instantáneas por encima del límite: {sample}")
        if sample["seconds"] < 0 or sample["seconds"] > 5.0:
            raise RuntimeError(f"Tiempo de captura anómalo: {sample}")
    times = [sample["seconds"] for sample in samples]
    print(json.dumps(dict(
        status="ok", backend=backend, model=Path(model).name,
        context=context, turns=len(samples),
        capture_median=round(statistics.median(times), 6),
        capture_max=round(max(times), 6),
        bytes_last=samples[-1]["bytes"],
        total_bytes_last=samples[-1]["total_bytes"],
        count_last=samples[-1]["count"],
        samples=samples), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="cpu")
    parser.add_argument("--turns", type=int, default=12)
    parser.add_argument("--context", type=int, default=512)
    args = parser.parse_args()
    model = args.model or os.environ.get("GENESYS_TEST_MODEL")
    if not model:
        print("cache points: se omite, configura GENESYS_TEST_MODEL o pasa un GGUF")
        sys.exit(0)
    try:
        verify(str(Path(args.engine).resolve()), str(Path(model).resolve()),
               args.backend, args.turns, args.context)
    except RuntimeError as failure:
        print(f"cache points: {failure}", file=sys.stderr)
        sys.exit(1)
