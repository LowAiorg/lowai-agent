"""Compare speculative greedy decoding with the normal target engine.

Both runs use the same target model and prompt. The speculative run loads a
smaller draft model with the same tokenizer. The test only requires identical
text and actual draft acceptances; it does not require a speedup because a
specific draft/target pair can be slower when acceptance is low.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

PROMPTS = [
    "Explica en dos frases por qué el cielo es azul.",
    "Escribe una lista breve de tres consejos para estudiar mejor.",
]


def run(engine, target, draft, backend, prompt, max_tokens):
    with tempfile.TemporaryDirectory(prefix="genesys-da-spec-") as home:
        env = dict(os.environ, GENESYS_HOME=home, GENESYS_CPP_MODEL=target,
                   GENESYS_CPP_CONTEXT="512", GENESYS_CPP_MAX_TOKENS=str(max_tokens),
                   GENESYS_INFERENCE_BACKEND=backend, IH_CPU_THREADS="4")
        if draft:
            env["GENESYS_SPECULATIVE_MODEL"] = draft
            env["GENESYS_SPECULATIVE_TOKENS"] = "4"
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
        started = time.monotonic()
        process.stdin.write(json.dumps(dict(
            action="chat", stream=False, text=prompt, history=[])) + "\n")
        process.stdin.flush()
        for line in process.stdout:
            event = json.loads(line)
            if event["type"] == "error":
                raise RuntimeError(event["text"])
            if event["type"] == "answer":
                result = dict(wall_seconds=round(time.monotonic() - started, 3),
                              prefill_seconds=event["prefill_seconds"],
                              generation_seconds=event["generation_seconds"],
                              proposed=event.get("draft_proposed", 0),
                              accepted=event.get("draft_accepted", 0),
                              text=event["text"], ready=ready)
                process.stdin.write('{"action":"quit"}\n')
                process.stdin.flush()
                process.wait(timeout=30)
                return result
        raise RuntimeError("Motor terminado sin respuesta")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("target", nargs="?")
    parser.add_argument("draft", nargs="?")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="opencl_gen9")
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()
    target = args.target or os.environ.get("GENESYS_TEST_MODEL")
    draft = args.draft or os.environ.get("GENESYS_TEST_DRAFT_MODEL")
    if not target or not draft:
        print("especulativa: se omite, configura GENESYS_TEST_MODEL y GENESYS_TEST_DRAFT_MODEL")
        sys.exit(0)
    try:
        for prompt in PROMPTS:
            normal = run(str(Path(args.engine).resolve()), str(Path(target).resolve()),
                         None, args.backend, prompt, args.max_tokens)
            speculative = run(str(Path(args.engine).resolve()), str(Path(target).resolve()),
                              str(Path(draft).resolve()), args.backend, prompt,
                              args.max_tokens)
            if normal["text"] != speculative["text"]:
                raise RuntimeError(
                    f"El texto especulativo difiere:\n{speculative['text']!r}\n{normal['text']!r}")
            if speculative["proposed"] <= 0 or speculative["accepted"] <= 0:
                raise RuntimeError(f"No hubo aceptación de draft: {speculative}")
            print(json.dumps(dict(
                status="ok", backend=args.backend, prompt=prompt,
                normal_seconds=normal["wall_seconds"],
                speculative_seconds=speculative["wall_seconds"],
                proposed=speculative["proposed"], accepted=speculative["accepted"],
                text=speculative["text"]), ensure_ascii=False))
    except RuntimeError as failure:
        print(f"especulativa: {failure}", file=sys.stderr)
        sys.exit(1)
