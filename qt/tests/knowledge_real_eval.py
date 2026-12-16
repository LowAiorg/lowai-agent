"""End-to-end knowledge evaluation with the project's real documentation.

Builds a temporary JSONL index from public documentation files in docs/ and
asks the engine short questions whose answers are present in those files.

The check verifies both that relevant real documents reach the prompt
(`knowledge_bytes`) and that an unrelated query does not inject context.
Private questions and private documents are never used.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [
    "docs/SDD-MAESTRO.md",
    "docs/SMOLLM3-OPENCL.md",
    "docs/REGISTRO-HISTORICO.md",
    "docs/SDD-PENDIENTES.md",
]
CASES = [
    {
        "id": "controlador-opencl",
        "question": "¿Qué controlador OpenCL NEO se usó?",
        "expect_any": ["24.35.030872", "24.35"],
        "expect_knowledge": True,
    },
    {
        "id": "comprobaciones-operadores",
        "question": "¿Cuántas comprobaciones pasó el diagnóstico de operadores OpenCL?",
        "expect_any": ["73"],
        "expect_knowledge": True,
    },
    {
        "id": "deepseek-utf8",
        "question": "¿Qué modelo introduce U+FFFD en code?",
        "expect_any": ["DeepSeek", "deepseek", "6.7B", "6.7b"],
        "expect_knowledge": True,
    },
    {
        "id": "porcentaje-turno3",
        "question": "¿Qué porcentaje bajó el turno 3?",
        "expect_any": ["94,3", "94.3", "94 %", "94%"],
        "expect_knowledge": True,
    },
    {
        "id": "sin-coincidencias",
        "question": "¿Qué es un ornitorrinco?",
        "expect_any": [],
        "expect_knowledge": False,
    },
]


def receive(process, kind):
    for line in process.stdout:
        event = json.loads(line)
        if event.get("type") == "error":
            raise RuntimeError(event.get("text", "error del motor"))
        if event.get("type") == kind:
            return event
    raise RuntimeError("motor terminado sin respuesta")


def write_index(directory: Path) -> None:
    directory.mkdir()
    with (directory / "knowledge_index.jsonl").open("w", encoding="utf-8") as handle:
        for relative in SOURCES:
            source = ROOT / relative
            content = source.read_text(encoding="utf-8")
            handle.write(json.dumps({"source": relative, "content": content},
                                    ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path, nargs="?")
    args = parser.parse_args()
    model_arg = args.model or os.environ.get("GENESYS_TEST_MODEL")
    if not model_arg:
        print("evaluación documental real: se omite, pasa un GGUF o configura GENESYS_TEST_MODEL")
        return 0
    engine = str(args.engine.resolve())
    model = str(Path(model_arg).resolve())
    with tempfile.TemporaryDirectory(prefix="genesys-real-doc-eval-") as tmp:
        root = Path(tmp)
        home = root / "home"
        index = root / "index"
        home.mkdir()
        write_index(index)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("GENESYS_", "IH_", "ATEN_"))}
        env.update(GENESYS_HOME=str(home), GENESYS_CPP_MODEL=model,
                   GENESYS_CPP_CONTEXT="2048", GENESYS_CPP_MAX_TOKENS="64",
                   GENESYS_INFERENCE_BACKEND="cpu", IH_CPU_THREADS="4",
                   GENESYS_CPP_INDEX_DIR=str(index))
        process = subprocess.Popen([engine], env=env, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, text=True, bufsize=1)
        results = []
        try:
            ready = receive(process, "ready")
            for case in CASES:
                process.stdin.write(json.dumps({
                    "action": "chat", "stream": False, "conversation": "real-eval",
                    "history": [], "text": case["question"]}, ensure_ascii=False) + "\n")
                process.stdin.flush()
                answer = receive(process, "answer")
                text = answer.get("text", "")
                knowledge_bytes = answer.get("knowledge_bytes", 0)
                expected = case["expect_any"]
                passed = ((not expected or any(token in text for token in expected))
                          and bool(knowledge_bytes > 0) == case["expect_knowledge"])
                results.append({
                    "id": case["id"],
                    "question": case["question"],
                    "knowledge_bytes": knowledge_bytes,
                    "answer": text,
                    "expected_any": expected,
                    "expect_knowledge": case["expect_knowledge"],
                    "passed": passed,
                })
            process.stdin.write('{"action":"quit"}\n')
            process.stdin.flush()
            process.wait(timeout=30)
        finally:
            if process.poll() is None:
                process.kill()
        output = {
            "status": "ok" if all(item["passed"] for item in results) else "failed",
            "sources": SOURCES,
            "ready": {key: ready.get(key) for key in
                      ("backend", "model_family", "n_ctx", "threads")},
            "cases": results,
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if output["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
