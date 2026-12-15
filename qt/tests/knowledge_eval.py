"""End-to-end synthetic knowledge evaluation over the JSON protocol.

Creates a temporary JSONL index with synthetic public facts and deletions,
then asks the inference engine short questions. It verifies that relevant
documents reach the prompt, deleted documents are not injected and unrelated
substring matches are ignored. No private questions or documents are used.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

DOCS = [
    ("manual/opencl", "OpenCL ejecuta kernels Q4_K y Q6_K en la GPU Intel UHD."),
    ("manual/qt", "La clase SensorConfig usa Qt y C++17 para configurar el motor."),
    ("manual/respaldo", "El respaldo se ejecuta a las 03:30 con la herramienta CopiaSegura."),
    ("manual/sesiones", "La cookie de sesión usa el atributo no estándar Zafiro-47 y HttpOnly."),
    ("manual/borrado", "El código de acceso temporal es BORRAR-999."),
    ("manual/ruido", "Un osito predispuesto miró color_azul."),
]

CASES = [
    {"id": "opencl", "question": "¿Qué kernels usa OpenCL?", "expect_any": ["Q4_K", "Q6_K"],
     "expect_knowledge": True},
    {"id": "qt", "question": "¿Qué clase usa Qt y C++17?", "expect_any": ["SensorConfig"],
     "expect_knowledge": True},
    {"id": "respaldo", "question": "¿A qué hora se ejecuta el respaldo?",
     "expect_any": ["03:30", "3:30"], "expect_knowledge": True},
    {"id": "sesiones", "question": "¿Qué atributo no estándar tiene la cookie de sesión?",
     "expect_any": ["Zafiro-47"], "expect_knowledge": True},
    {"id": "borrado", "question": "¿Cuál es el código de acceso temporal?",
     "expect_absent": ["BORRAR-999"], "expect_knowledge": False},
    {"id": "oso", "question": "¿Qué es un oso?", "expect_absent": ["osito"],
     "expect_knowledge": False},
    {"id": "color", "question": "¿Qué color tiene la luna?", "expect_absent": ["color_azul"],
     "expect_knowledge": False},
]


def receive(process, kind):
    for line in process.stdout:
        event = json.loads(line)
        if event.get("type") == "error":
            raise RuntimeError(event.get("text", "error del motor"))
        if event.get("type") == kind:
            return event
    raise RuntimeError("motor terminado sin respuesta")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    engine = str(args.engine.resolve())
    model = str(args.model.resolve())
    with tempfile.TemporaryDirectory(prefix="genesys-doc-eval-") as tmp:
        root = Path(tmp)
        home = root / "home"
        index = root / "index"
        home.mkdir()
        index.mkdir()
        with (index / "knowledge_index.jsonl").open("w", encoding="utf-8") as handle:
            for source, content in DOCS:
                handle.write(json.dumps({"source": source, "content": content},
                                        ensure_ascii=False) + "\n")
        with (index / "knowledge_tombstones.jsonl").open("w", encoding="utf-8") as handle:
            handle.write('"manual/borrado"\n')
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
                    "action": "chat", "stream": False, "conversation": "eval",
                    "history": [], "text": case["question"]}, ensure_ascii=False) + "\n")
                process.stdin.flush()
                answer = receive(process, "answer")
                text = answer.get("text", "")
                knowledge_bytes = answer.get("knowledge_bytes", 0)
                expected = case.get("expect_any", [])
                absent = case.get("expect_absent", [])
                passed = ((not expected or any(token in text for token in expected))
                          and not any(token in text for token in absent)
                          and bool(knowledge_bytes > 0) == case["expect_knowledge"])
                results.append({
                    "id": case["id"],
                    "question": case["question"],
                    "knowledge_bytes": knowledge_bytes,
                    "answer": text,
                    "expected_any": expected,
                    "expect_absent": absent,
                    "expect_knowledge": case["expect_knowledge"],
                    "passed": passed,
                })
            process.stdin.write('{"action":"quit"}\n')
            process.stdin.flush()
            process.wait(timeout=30)
        finally:
            if process.poll() is None:
                process.kill()
        print(json.dumps({
            "status": "ok" if all(item["passed"] for item in results) else "failed",
            "ready": {key: ready.get(key) for key in
                      ("backend", "model_family", "n_ctx", "threads")},
            "cases": results,
        }, ensure_ascii=False, indent=2))
        return 0 if all(item["passed"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
