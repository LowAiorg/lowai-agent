"""Screen OpenCL MoE variants on a small prompt.

Designed for LFM2.5-8B-A1B on the reference UHD 620. It compares the generic
expert path with the Intel expert kernels and the T1/T4/T8 reuse values.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

VARIANTS = {
    "base": {},
    "moe-intel": {"GENESYS_OPENCL_MOE_INTEL": "1"},
    "moe-reuse8": {"GENESYS_OPENCL_MOE_REUSE": "8"},
    "moe-reuse1": {"GENESYS_OPENCL_MOE_REUSE": "1"},
    "kv-f16": {"GENESYS_OPENCL_KV_TYPE": "f16"},
    "batch64": {"ATEN_N_BATCH": "64"},
    "batch32": {"ATEN_N_BATCH": "32"},
}


def measure(engine, model, backend, variant, env_extra, runs):
    for run in range(1, runs + 1):
        with tempfile.TemporaryDirectory(prefix="genesys-da-moe-") as home:
            env = dict(os.environ, GENESYS_HOME=home, GENESYS_CPP_MODEL=model,
                       GENESYS_CPP_CONTEXT="512", GENESYS_CPP_MAX_TOKENS="16",
                       GENESYS_INFERENCE_BACKEND=backend, IH_CPU_THREADS="4")
            env.update(env_extra)
            started = time.monotonic()
            process = subprocess.Popen(
                [engine], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, bufsize=1)
            ready = None
            for line in process.stdout:
                event = json.loads(line)
                if event["type"] == "error":
                    raise RuntimeError(event["text"])
                if event["type"] == "ready":
                    ready = event
                    break
            loaded = time.monotonic() - started
            started = time.monotonic()
            first = None
            process.stdin.write(json.dumps(dict(
                action="chat", stream=True,
                text="Escribe una frase breve sobre el mar.", history=[])) + "\n")
            process.stdin.flush()
            for line in process.stdout:
                event = json.loads(line)
                if event["type"] == "delta" and first is None:
                    first = time.monotonic()
                if event["type"] == "error":
                    raise RuntimeError(event["text"])
                if event["type"] == "answer":
                    result = dict(
                        variant=variant, run=run, backend=backend,
                        load_seconds=round(loaded, 2),
                        first_delta_seconds=round(first - started, 2) if first else None,
                        wall_seconds=round(time.monotonic() - started, 2),
                        prefill_seconds=event["prefill_seconds"],
                        generation_seconds=event["generation_seconds"],
                        generated_tokens=event["generated_tokens"],
                        moe_intel=ready.get("moe_intel"),
                        moe_reuse=ready.get("moe_reuse"),
                        kv_type=ready.get("kv_type"),
                        text=event["text"])
                    process.stdin.write('{"action":"quit"}\n')
                    process.stdin.flush()
                    process.wait(timeout=30)
                    print(json.dumps(result, ensure_ascii=False), flush=True)
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="opencl_gen9")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--variants", default="base,moe-intel,moe-reuse8,moe-reuse1,kv-f16")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs debe ser positivo")
    try:
        for name in [item.strip() for item in args.variants.split(",") if item.strip()]:
            if name not in VARIANTS:
                raise RuntimeError(f"Variante desconocida: {name}")
            measure(str(Path(args.engine).resolve()), str(Path(args.model).resolve()),
                    args.backend, name, VARIANTS[name], args.runs)
    except RuntimeError as failure:
        print(f"gpu moe: {failure}", file=sys.stderr)
        sys.exit(1)
