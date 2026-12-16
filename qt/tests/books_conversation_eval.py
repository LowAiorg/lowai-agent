"""Compare conversation quality with and without Memvid book memory.

Given an inference engine, a GGUF model and a Memvid memory directory built by
`/learn` (for example `genesys-da-memvid download-books --language python` and
`--language C` in the same directory), this script runs the same multi-turn
questions in two conditions:

* with memory: GENESYS_CPP_KNOWLEDGE_DIR points to the Memvid directory.
* without memory: no knowledge directory is configured.

It records knowledge_bytes, the answer of each turn and whether the answer
contains at least one expected keyword from the downloaded C/Python books.
The check passes when every with-memory turn injects context and is grounded,
and when no without-memory turn injects context.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

CASES = [
    {
        "id": "python-watchmedo",
        "language": "python",
        "question": "¿Qué hace la utilidad watchmedo de la biblioteca Watchdog en Python?",
        "expect_any": ["inotify", "shell-command", "shell command", "shell", "comando", "comandos"],
    },
    {
        "id": "python-pyqtgraph",
        "language": "python",
        "question": "¿Qué biblioteca alternativa a matplotlib se recomienda para gráficos en Python?",
        "expect_any": ["pyqtgraph"],
    },
    {
        "id": "python-hug",
        "language": "python",
        "question": "¿Qué biblioteca de Python permite versionar automáticamente una API con decoradores?",
        "expect_any": ["hug"],
    },
    {
        "id": "c-watchpoint",
        "language": "c",
        "question": "¿Cómo se llama el comando de gdb que detiene el programa cuando una variable cambia de valor?",
        "expect_any": ["watch"],
    },
    {
        "id": "c-rwatch-awatch",
        "language": "c",
        "question": "¿Qué comandos de gdb detectan lecturas y escrituras de una variable?",
        "expect_any": ["rwatch", "awatch"],
    },
    {
        "id": "c-array-size",
        "language": "c",
        "question": "¿Un array de C puede crecer o cambiar de tamaño?",
        "expect_any": ["fijo", "fixed", "cannot grow", "no puede"],
    },
]


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def has_keyword(text: str, keyword: str) -> bool:
    folded = fold(text)
    key = fold(keyword)
    if any(not (ch.isalnum() or ch == "_") for ch in key):
        return key in folded
    return re.search(rf"(?<!\w){re.escape(key)}(?!\w)", folded) is not None


def receive(process: subprocess.Popen[str], kind: str) -> dict:
    for line in process.stdout:
        event = json.loads(line)
        if event.get("type") == "error":
            raise RuntimeError(event.get("text", "error del motor"))
        if event.get("type") == kind:
            return event
    raise RuntimeError(f"el motor terminó sin evento {kind}")


def run_condition(engine: str, model: str, memory_dir: Path | None,
                  max_tokens: int, threads: int) -> list[dict]:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GENESYS_", "IH_", "ATEN_"))}
    with tempfile.TemporaryDirectory(prefix="genesys-books-eval-") as home:
        env.update(
            GENESYS_HOME=home,
            GENESYS_CPP_MODEL=model,
            GENESYS_CPP_CONTEXT="2048",
            GENESYS_CPP_MAX_TOKENS=str(max_tokens),
            GENESYS_INFERENCE_BACKEND="cpu",
            IH_CPU_THREADS=str(threads),
        )
        if memory_dir is not None:
            env["GENESYS_CPP_KNOWLEDGE_DIR"] = str(memory_dir)
        process = subprocess.Popen(
            [engine], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1,
        )
        results: list[dict] = []
        try:
            ready = receive(process, "ready")
            for case in CASES:
                started = time.monotonic()
                process.stdin.write(json.dumps({
                    "action": "chat", "stream": False,
                    "conversation": f"books-eval-{case['id']}", "history": [],
                    "text": case["question"],
                }, ensure_ascii=False) + "\n")
                process.stdin.flush()
                answer = receive(process, "answer")
                text = answer.get("text", "")
                knowledge_bytes = int(answer.get("knowledge_bytes", 0))
                generated = int(answer.get("generated_tokens", 0))
                generation_seconds = float(answer.get("generation_seconds", 0.0))
                prefill_seconds = float(answer.get("prefill_seconds", 0.0))
                folded = fold(text)
                matched = [word for word in case["expect_any"] if has_keyword(text, word)]
                passed = knowledge_bytes > 0 and bool(matched)
                results.append({
                    "id": case["id"],
                    "language": case["language"],
                    "question": case["question"],
                    "expect_any": case["expect_any"],
                    "answer": text,
                    "knowledge_bytes": knowledge_bytes,
                    "prefill_seconds": round(prefill_seconds, 3),
                    "generation_seconds": round(generation_seconds, 3),
                    "generated_tokens": generated,
                    "tokens_per_second": round(generated / generation_seconds, 2) if generation_seconds > 0 else None,
                    "matched_expected": matched,
                    "expected_any": case["expect_any"],
                    "elapsed_seconds": round(time.monotonic() - started, 2),
                    "passed": passed,
                })
                print(f"  {case['id']}: {knowledge_bytes} bytes, "
                      f"{'OK' if passed else 'FALLO'} ({results[-1]['elapsed_seconds']} s)",
                      file=sys.stderr, flush=True)
            process.stdin.write('{"action":"quit"}\n')
            process.stdin.flush()
            process.wait(timeout=30)
            return results
        finally:
            if process.poll() is None:
                process.kill()
            _ = ready


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("memory_dir", type=Path)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    engine = str(args.engine.resolve())
    model = str(args.model.resolve())
    memory_dir = args.memory_dir.resolve()
    index = memory_dir / "knowledge_index.jsonl"
    if not index.is_file():
        print(f"No existe el índice Memvid: {index}", file=sys.stderr)
        return 2
    with_memory = run_condition(engine, model, memory_dir,
                                args.max_tokens, args.threads)
    without_memory = run_condition(engine, model, None,
                                   args.max_tokens, args.threads)
    cases = []
    for left, right in zip(with_memory, without_memory):
        right_without = dict(right)
        right_without["passed"] = right["knowledge_bytes"] == 0 and \
            bool([word for word in right["expect_any"] if has_keyword(right["answer"], word)])
        cases.append({
            "id": left["id"],
            "language": left["language"],
            "question": left["question"],
            "expect_any": left["expect_any"],
            "with_memory": left,
            "without_memory": right_without,
        })
    with_passed = sum(1 for case in cases if case["with_memory"]["passed"])
    without_grounded = sum(1 for case in cases if case["without_memory"]["passed"])
    without_no_context = all(case["without_memory"]["knowledge_bytes"] == 0 for case in cases)
    status = "ok" if with_passed == len(cases) and without_no_context else "failed"
    output = {
        "status": status,
        "model": model,
        "memory_dir": str(memory_dir),
        "summary": {
            "cases": len(cases),
            "with_memory_passed": with_passed,
            "without_memory_expected_answers": without_grounded,
            "without_memory_knowledge_bytes_zero": without_no_context,
        },
        "cases": cases,
    }
    encoded = json.dumps(output, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(f"Resultado escrito en {args.output}")
    else:
        print(encoded)
    print(f"Con memoria: {with_passed}/{len(cases)} respuestas correctas con contexto")
    print(f"Sin memoria: {without_grounded}/{len(cases)} respuestas esperadas; "
          f"knowledge_bytes=0 en todas: {without_no_context}")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
