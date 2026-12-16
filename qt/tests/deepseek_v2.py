"""Prueba opcional de DeepSeek V2 por el protocolo de Genesys."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def run(engine, model, backend):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GENESYS_", "ATEN_", "IH_"))}
    with tempfile.TemporaryDirectory() as home:
        env.update(GENESYS_HOME=home, GENESYS_CPP_MODEL=str(model.resolve()),
                   GENESYS_CPP_CONTEXT="512", GENESYS_CPP_MAX_TOKENS="32",
                   GENESYS_INFERENCE_BACKEND=backend, ATEN_THREADS="4", ATEN_N_BATCH="64")
        request = dict(action="chat", text="En Python, ¿cuánto vale sum([2, 3, 5])? Responde solo con el número.",
                       history=[], stream=True)
        result = subprocess.run([str(engine.resolve())], env=env, text=True, timeout=360,
                                input=json.dumps(request) + '\n{"action":"quit"}\n', stdout=subprocess.PIPE)
    events = [json.loads(line) for line in result.stdout.splitlines()]
    for event in events:
        print(json.dumps(event, ensure_ascii=False))
    result.check_returncode()
    ready = next(e for e in events if e["type"] == "ready")
    assert ready["family"] == "deepseek2" and ready["backend"] == backend
    assert ready["opencl"] == (backend == "opencl_gen9")
    assert (ready["gpu_layers_requested"] > 0) == ready["opencl"]
    answer = next(e for e in events if e["type"] == "answer")
    streamed = "".join(e["text"] for e in events if e["type"] == "delta")
    assert streamed.strip() == answer["text"] == "10"
    assert answer["generated_tokens"] > 0 and answer["finish_reason"] == "stop"
    assert answer["prompt_tokens"] > 0 and answer["prefill_seconds"] > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--model", type=Path, default=os.getenv("GENESYS_TEST_DEEPSEEK_V2"))
    parser.add_argument("--backend", choices=["cpu", "opencl_gen9"], default="cpu")
    args = parser.parse_args()
    if args.model is None:
        print("Configura GENESYS_TEST_DEEPSEEK_V2 para probar el GGUF local.")
        raise SystemExit(77)
    run(args.engine, args.model, args.backend)
