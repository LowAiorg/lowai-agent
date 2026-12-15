"""Alternate two ihengine builds on a fixed CPU workload, emitting raw JSONL."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from multiturn_latency import digest


def measure(binary, model, dest, env):
    subprocess.run([binary, "bench", "--model", model, "--prompt",
                    "El ciclo del agua en la naturaleza.", "--backend", "cpu",
                    "--cpu-quantized", "--context", "2048", "--kv-type", "f32",
                    "--pp", "32", "--tg", "12", "--repeat", "1", "--output", dest],
                   env=env, check=True, stdout=subprocess.DEVNULL, timeout=600)
    result = json.loads(dest.read_text())
    bench = result["bench"]
    if (result["backend_selection"]["effective"] != "cpu"
            or not result["backend_selection"]["cpu_quantized"]
            or result["backend"]["threads_effective"] != 4
            or bench["context"] != 2048 or bench["kv_dtype"] != "f32"
            or bench["pp_tokens"] != 32 or bench["tg_tokens"] != 12
            or len(bench["generated_tokens"]) != 12):
        raise RuntimeError("La ejecución se desvió del perfil de CPU")
    fields = ("pp_token_sha256", "pp_tokens", "tg_tokens", "generated_tokens",
              "kv_dtype", "prefill_median_seconds", "decode_median_seconds",
              "per_token_median_seconds", "load_average_start", "load_average_end")
    return dict(threads=4, avx2=result["backend"]["avx2"],
                **{k: bench[k] for k in fields})


def compare(args, directory):
    model_hash = digest(args.model)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GENESYS_", "IH_", "ATEN_"))}
    env.update(IH_CPU_THREADS="4", GENESYS_HOME=str(directory))
    builds = [("base", args.base), ("opt", args.candidate)]
    reference = None
    for pair in range(1, args.pairs + 1):
        for label, binary in builds:
            row = measure(binary, args.model, directory / f"{label}-{pair}.json", env)
            print(json.dumps(dict(pair=pair, binary=label, engine_sha256=digest(binary),
                                  model_sha256=model_hash, **row)), flush=True)
            signature = (row["pp_token_sha256"], row["generated_tokens"], row["avx2"])
            if reference is None:
                reference = signature
            elif signature != reference:
                raise RuntimeError("Cambió la entrada, la secuencia de salida o la ruta de CPU")
        builds.reverse()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("Se necesita al menos un par")
    with tempfile.TemporaryDirectory() as directory:
        compare(args, Path(directory))
