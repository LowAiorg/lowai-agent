"""Compare OpenCL prefill/decode variants on a long prompt.

Each variant starts a fresh engine with the same model and sends one long chat
request. The script is intended for the reference UHD 620 and for screening a
new GPU before changing defaults.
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
    "kv-f16": {"GENESYS_OPENCL_KV_TYPE": "f16"},
    "sg8": {"IH_DECODE_SG16": "0"},
    "batch32": {"ATEN_N_BATCH": "32"},
    "batch64": {"ATEN_N_BATCH": "64"},
    "fuse-kv": {"GENESYS_OPENCL_FUSE_KV": "1"},
}


def measure(engine, model, backend, variant, env_extra, prompt, runs):
    for run in range(1, runs + 1):
        with tempfile.TemporaryDirectory(prefix="genesys-da-gpu-tuning-") as home:
            env = dict(os.environ, GENESYS_HOME=home, GENESYS_CPP_MODEL=model,
                       GENESYS_CPP_CONTEXT="2048", GENESYS_CPP_MAX_TOKENS="16",
                       GENESYS_INFERENCE_BACKEND=backend, IH_CPU_THREADS="4")
            env.update(env_extra)
            process = subprocess.Popen(
                [engine], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, bufsize=1)
            for line in process.stdout:
                if json.loads(line)["type"] == "ready":
                    break
            started = time.monotonic()
            first = None
            process.stdin.write(json.dumps(dict(
                action="chat", stream=True, text=prompt, history=[])) + "\n")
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
                        first_delta_seconds=round(first - started, 3) if first else None,
                        wall_seconds=round(time.monotonic() - started, 3),
                        prefill_seconds=event["prefill_seconds"],
                        generation_seconds=event["generation_seconds"],
                        generated_tokens=event["generated_tokens"],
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
    parser.add_argument("--variants", default="base,kv-f16,sg8,batch32,batch64,fuse-kv")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs debe ser positivo")
    prompt = (("Genesys Desktop Agent conversa en local sobre el mar, los barcos, el viento "
               "y las olas del puerto. ") * 80)[:6000]
    prompt += "\n\nPregunta: ¿De qué trata el texto? Responde en una frase."
    try:
        for name in [item.strip() for item in args.variants.split(",") if item.strip()]:
            if name not in VARIANTS:
                raise RuntimeError(f"Variante desconocida: {name}")
            measure(str(Path(args.engine).resolve()), str(Path(args.model).resolve()),
                    args.backend, name, VARIANTS[name], prompt, args.runs)
    except RuntimeError as failure:
        print(f"gpu tuning: {failure}", file=sys.stderr)
        sys.exit(1)
