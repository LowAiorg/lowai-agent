"""Check the automatic backend policy.

The 20-session runs show that OpenCL helps LFM2/MoE but loses to the CPU on
dense Qwen2.5. `auto` must therefore keep dense chat models on the CPU while
still choosing OpenCL for the tuned families. An explicit OpenCL override must
remain available.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def probe(engine, model, backend, timeout=120):
    with tempfile.TemporaryDirectory(prefix="genesys-da-auto-") as home:
        env = dict(os.environ, GENESYS_HOME=home, GENESYS_CPP_MODEL=model,
                   GENESYS_CPP_CONTEXT="256", GENESYS_CPP_MAX_TOKENS="2",
                   GENESYS_INFERENCE_BACKEND=backend, IH_CPU_THREADS="4")
        process = subprocess.Popen(
            [engine], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1)
        try:
            for line in process.stdout:
                event = json.loads(line)
                if event["type"] == "error":
                    return None, event.get("text", "")
                if event["type"] == "ready":
                    return event, ""
            return None, "motor terminado sin ready"
        finally:
            if process.poll() is None:
                process.stdin.write('{"action":"quit"}\n')
                process.stdin.flush()
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("--lfm", default=os.environ.get("GENESYS_TEST_MODEL"))
    parser.add_argument("--dense", default=os.environ.get("GENESYS_TEST_DENSE_MODEL"))
    args = parser.parse_args()
    if not args.lfm or not args.dense:
        print("auto backend: se omite, configura GENESYS_TEST_MODEL y GENESYS_TEST_DENSE_MODEL")
        sys.exit(0)
    engine = str(Path(args.engine).resolve())

    explicit, error = probe(engine, str(Path(args.lfm).resolve()), "opencl_gen9")
    opencl = explicit is not None and explicit.get("backend") == "opencl_gen9"
    if not opencl:
        print(f"auto backend: se omite, OpenCL no disponible ({error})")
        sys.exit(0)

    dense, error = probe(engine, str(Path(args.dense).resolve()), "auto")
    if dense is None:
        print(f"auto backend: falló el modelo denso: {error}", file=sys.stderr)
        sys.exit(1)
    if dense.get("backend") != "cpu":
        print(f"auto backend: el modelo denso eligió {dense.get('backend')}",
              file=sys.stderr)
        sys.exit(1)

    lfm, error = probe(engine, str(Path(args.lfm).resolve()), "auto")
    if lfm is None:
        print(f"auto backend: falló LFM2: {error}", file=sys.stderr)
        sys.exit(1)
    if lfm.get("backend") != "opencl_gen9":
        print(f"auto backend: LFM2 eligió {lfm.get('backend')}", file=sys.stderr)
        sys.exit(1)

    override, error = probe(engine, str(Path(args.dense).resolve()), "opencl_gen9")
    if override is None or override.get("backend") != "opencl_gen9":
        print(f"auto backend: no se pudo forzar OpenCL: {error}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(dict(status="ok", dense_auto=dense.get("backend"),
                          lfm_auto=lfm.get("backend"),
                          dense_override=override.get("backend")),
                     ensure_ascii=False))
