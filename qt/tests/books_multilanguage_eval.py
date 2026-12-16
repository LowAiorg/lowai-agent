"""Generic multi-language RAG evaluation with and without Memvid memory.

Each language directory under --memory-root must contain a Memvid
knowledge_index.jsonl created by `/learn` / `genesys-da-memvid download-books`
(for example ruby/, cobol/, javascript/, rust/). The same conversation
questions are asked in two conditions:

* with memory: GENESYS_CPP_KNOWLEDGE_DIR points to that language directory.
* without memory: no knowledge directory is configured.

The script reports knowledge_bytes, answers and expected-keyword matches for
every language, so adding another language only requires a directory and a few
public book questions.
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

LANGUAGE_CASES = {
    "ruby": [
        {
            "id": "ruby-daisy",
            "question": "En Ruby, ¿cómo se llama encadenar varias llamadas a métodos?",
            "expect_any": ["daisy"],
        },
        {
            "id": "ruby-attr",
            "question": "¿Qué método de Ruby permite definir atributos de una clase de forma abreviada?",
            "expect_any": ["attr_accessor"],
        },
    ],
    "cobol": [
        {
            "id": "cobol-if",
            "question": "En COBOL, ¿cuántos niveles de IF anidados se recomiendan como máximo?",
            "expect_any": ["tres", "3", "three"],
        },
        {
            "id": "cobol-end-if",
            "question": "En COBOL'85, ¿qué palabra clave termina una condición IF?",
            "expect_any": ["end-if", "end if"],
        },
    ],
    "javascript": [
        {
            "id": "js-node-version",
            "question": "¿Qué versión de Node.js se recomienda descargar en el tutorial de JavaScript de 30 días?",
            "expect_any": ["14.17.6"],
        },
        {
            "id": "js-babel",
            "question": "¿Qué guía de estilo de JavaScript asume que se usa Babel y babel-preset-airbnb?",
            "expect_any": ["airbnb"],
        },
    ],
    "rust": [
        {
            "id": "rust-rrun",
            "question": "¿Qué script define el autor para compilar y ejecutar ejemplos en Rust?",
            "expect_any": ["rrun"],
        },
        {
            "id": "rust-e-needs-test",
            "question": "¿Qué etiqueta marca los issues resueltos sin test de regresión en la Guide to Rustc Development?",
            "expect_any": ["e-needs-test", "e needs test"],
        },
    ],
}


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
                  cases: list[dict], max_tokens: int, threads: int) -> list[dict]:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GENESYS_", "IH_", "ATEN_"))}
    with tempfile.TemporaryDirectory(prefix="genesys-multilang-eval-") as home:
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
            receive(process, "ready")
            for case in cases:
                started = time.monotonic()
                process.stdin.write(json.dumps({
                    "action": "chat", "stream": False,
                    "conversation": f"eval-{case['id']}", "history": [],
                    "text": case["question"],
                }, ensure_ascii=False) + "\n")
                process.stdin.flush()
                answer = receive(process, "answer")
                text = answer.get("text", "")
                knowledge_bytes = int(answer.get("knowledge_bytes", 0))
                generated = int(answer.get("generated_tokens", 0))
                generation_seconds = float(answer.get("generation_seconds", 0.0))
                prefill_seconds = float(answer.get("prefill_seconds", 0.0))
                matched = [word for word in case["expect_any"] if has_keyword(text, word)]
                results.append({
                    "id": case["id"],
                    "question": case["question"],
                    "expect_any": case["expect_any"],
                    "answer": text,
                    "knowledge_bytes": knowledge_bytes,
                    "prefill_seconds": round(prefill_seconds, 3),
                    "generation_seconds": round(generation_seconds, 3),
                    "generated_tokens": generated,
                    "tokens_per_second": round(generated / generation_seconds, 2) if generation_seconds > 0 else None,
                    "matched_expected": matched,
                    "elapsed_seconds": round(time.monotonic() - started, 2),
                    "with_context": memory_dir is not None,
                    "passed": (knowledge_bytes > 0 and bool(matched))
                              if memory_dir is not None
                              else (knowledge_bytes == 0 and bool(matched)),
                })
                print(f"    {case['id']}: {knowledge_bytes} bytes, "
                      f"{'OK' if results[-1]['passed'] else 'FALLO'} "
                      f"({results[-1]['elapsed_seconds']} s)",
                      file=sys.stderr, flush=True)
            process.stdin.write('{"action":"quit"}\n')
            process.stdin.flush()
            process.wait(timeout=30)
            return results
        finally:
            if process.poll() is None:
                process.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("memory_root", type=Path,
                        help="Carpeta con un subdirectorio por idioma (ruby/, cobol/, ...)")
    parser.add_argument("--languages", nargs="*", default=list(LANGUAGE_CASES))
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    engine = str(args.engine.resolve())
    model = str(args.model.resolve())
    root = args.memory_root.resolve()
    languages = {}
    total_with = total_without = total_cases = 0
    for language in args.languages:
        if language not in LANGUAGE_CASES:
            print(f"Idioma sin casos definidos: {language}", file=sys.stderr)
            return 2
        memory_dir = root / language
        if not (memory_dir / "knowledge_index.jsonl").is_file():
            print(f"No existe el índice Memvid: {memory_dir / 'knowledge_index.jsonl'}",
                  file=sys.stderr)
            return 2
        cases = LANGUAGE_CASES[language]
        print(f"Idioma {language}: con memoria", file=sys.stderr, flush=True)
        with_memory = run_condition(engine, model, memory_dir, cases,
                                    args.max_tokens, args.threads)
        print(f"Idioma {language}: sin memoria", file=sys.stderr, flush=True)
        without_memory = run_condition(engine, model, None, cases,
                                       args.max_tokens, args.threads)
        combined = []
        for left, right in zip(with_memory, without_memory):
            combined.append({
                "id": left["id"],
                "question": left["question"],
                "expect_any": left["expect_any"],
                "with_memory": left,
                "without_memory": right,
            })
        with_passed = sum(1 for case in combined if case["with_memory"]["passed"])
        without_passed = sum(1 for case in combined if case["without_memory"]["passed"])
        without_zero = all(case["without_memory"]["knowledge_bytes"] == 0
                           for case in combined)
        languages[language] = {
            "memory_dir": str(memory_dir),
            "summary": {
                "cases": len(combined),
                "with_memory_passed": with_passed,
                "without_memory_expected_answers": without_passed,
                "without_memory_knowledge_bytes_zero": without_zero,
            },
            "cases": combined,
        }
        total_with += with_passed
        total_without += without_passed
        total_cases += len(combined)
    ok = all(language["summary"]["with_memory_passed"] == language["summary"]["cases"]
             and language["summary"]["without_memory_knowledge_bytes_zero"]
             for language in languages.values())
    output = {
        "status": "ok" if ok else "failed",
        "model": model,
        "summary": {
            "languages": len(languages),
            "cases": total_cases,
            "with_memory_passed": total_with,
            "without_memory_expected_answers": total_without,
        },
        "languages": languages,
    }
    encoded = json.dumps(output, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(f"Resultado escrito en {args.output}")
    else:
        print(encoded)
    print(f"Total con memoria: {total_with}/{total_cases}")
    print(f"Total sin memoria: {total_without}/{total_cases} respuestas esperadas")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
