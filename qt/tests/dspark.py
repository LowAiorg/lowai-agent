"""Verify the DSpark (dflash) draft against the target with greedy decoding.

The test requires the target GGUF and the DSpark draft GGUF. It runs the same
prompt twice (plain target and speculative) and requires identical text. It
also requires the draft to propose and accept tokens; speed is reported but is
not a pass condition because a fast target can still make drafting slower.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

PROMPT = "Escribe los numeros del 1 al 10 separados por comas:"


def run(engine, model, draft, backend, max_tokens, draft_tokens,
        draft_backend=None):
    with tempfile.TemporaryDirectory(prefix="genesys-da-dspark-") as home:
        env = dict(os.environ, GENESYS_HOME=home, GENESYS_CPP_MODEL=model,
                   GENESYS_CPP_CONTEXT="512", GENESYS_CPP_MAX_TOKENS=str(max_tokens),
                   GENESYS_CPP_TEMPERATURE="0",
                   GENESYS_INFERENCE_BACKEND=backend, IH_CPU_THREADS="4")
        if draft:
            env["GENESYS_SPECULATIVE_MODEL"] = draft
            env["GENESYS_SPECULATIVE_TOKENS"] = str(draft_tokens)
            if draft_backend:
                env["GENESYS_DSPARK_BACKEND"] = draft_backend
        process = subprocess.Popen(
            [engine], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1)
        ready = None
        for line in process.stdout:
            event = json.loads(line)
            if event["type"] == "error":
                process.kill()
                raise RuntimeError(event["text"])
            if event["type"] == "ready":
                ready = event
                break
        started = time.monotonic()
        process.stdin.write(json.dumps(dict(
            action="chat", stream=False, text=PROMPT, history=[])) + "\n")
        process.stdin.flush()
        for line in process.stdout:
            event = json.loads(line)
            if event["type"] == "error":
                process.kill()
                raise RuntimeError(event["text"])
            if event["type"] == "answer":
                process.stdin.write('{"action":"quit"}\n')
                process.stdin.flush()
                process.wait(timeout=60)
                return dict(wall_seconds=round(time.monotonic() - started, 3),
                            prefill_seconds=event["prefill_seconds"],
                            generation_seconds=event["generation_seconds"],
                            proposed=event.get("draft_proposed", 0),
                            accepted=event.get("draft_accepted", 0),
                            draft_seconds=event.get("dspark_draft_seconds", 0.0),
                            verify_seconds=event.get("dspark_verify_seconds", 0.0),
                            inject_seconds=event.get("dspark_inject_seconds", 0.0),
                            replay_seconds=event.get("dspark_replay_seconds", 0.0),
                            text=event["text"], ready=ready)
        raise RuntimeError("Motor terminado sin respuesta")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("target", nargs="?")
    parser.add_argument("draft", nargs="?")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="cpu")
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--draft-tokens", type=int, default=4)
    parser.add_argument("--draft-backend", choices=("cpu", "opencl"), default="cpu")
    args = parser.parse_args()
    target = args.target or os.environ.get("GENESYS_TEST_DSPARK_TARGET")
    draft = args.draft or os.environ.get("GENESYS_TEST_DSPARK_DRAFT")
    if not target or not draft:
        print("DSpark: se omite, configura GENESYS_TEST_DSPARK_TARGET y "
              "GENESYS_TEST_DSPARK_DRAFT")
        sys.exit(0)
    try:
        normal = run(str(Path(args.engine).resolve()), str(Path(target).resolve()),
                     None, args.backend, args.max_tokens, args.draft_tokens)
        speculative = run(str(Path(args.engine).resolve()),
                          str(Path(target).resolve()), str(Path(draft).resolve()),
                          args.backend, args.max_tokens, args.draft_tokens,
                          args.draft_backend)
    except RuntimeError as failure:
        if args.draft_backend == "opencl" and "OpenCL" in str(failure):
            print(f"DSpark OpenCL: se omite, {failure}")
            sys.exit(0)
        print(f"DSpark: {failure}", file=sys.stderr)
        sys.exit(1)
    if normal["text"] != speculative["text"]:
        print("DSpark: el texto especulativo difiere del objetivo", file=sys.stderr)
        print(f"  normal: {normal['text']!r}", file=sys.stderr)
        print(f"  draft:  {speculative['text']!r}", file=sys.stderr)
        sys.exit(1)
    if speculative["proposed"] <= 0 or speculative["accepted"] <= 0:
        print("DSpark: el draft no propuso o no aceptó tokens", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(dict(
        status="ok", backend=args.backend, target=Path(target).name,
        draft=Path(draft).name, draft_backend=speculative["ready"].get(
            "draft_backend"),
        target_family=speculative["ready"].get("model_family"),
        text=speculative["text"], proposed=speculative["proposed"],
        accepted=speculative["accepted"],
        acceptance=round(speculative["accepted"] / speculative["proposed"], 4),
        draft_seconds=round(speculative["draft_seconds"], 3),
        verify_seconds=round(speculative["verify_seconds"], 3),
        inject_seconds=round(speculative["inject_seconds"], 3),
        replay_seconds=round(speculative["replay_seconds"], 3),
        normal_seconds=normal["wall_seconds"],
        speculative_seconds=speculative["wall_seconds"]), ensure_ascii=False))
