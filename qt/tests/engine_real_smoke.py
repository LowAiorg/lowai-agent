#!/usr/bin/env python3
"""Opt-in real GGUF integration test; all writable data is temporary."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Uso: engine_real_smoke.py MOTOR GGUF")
    engine, model = map(lambda value: str(Path(value).resolve()), sys.argv[1:])
    with tempfile.TemporaryDirectory(prefix="genesys-da-cpp-smoke-") as temporary:
        root = Path(temporary)
        memory = root / "memory"
        memory.mkdir()
        index = memory / "knowledge_index.jsonl"
        original = (json.dumps({"id": "1", "source": "prueba/activo", "content": "El código neblina es ZAFIRO47."}, ensure_ascii=False) + "\n" +
                    json.dumps({"id": "2", "source": "prueba/borrado", "content": "El código neblina es SECRETO99."}, ensure_ascii=False) + "\n")
        index.write_text(original, encoding="utf-8")
        (memory / "knowledge_tombstones.jsonl").write_text('"prueba/borrado"\n', encoding="utf-8")
        config = {"version": 1, "model": {"path": model, "n_ctx": 2048, "chat_template": "auto", "kv_type_k": "f16", "kv_type_v": "f16"},
                  "developer_mode": True, "developer_prompt": "Eres Genesys Desktop Agent. Responde en español.",
                  "generation": {"max_tokens": 96, "temp": 0.0, "top_k": 40, "top_p": 0.95}}
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        before = config_path.read_bytes()
        env = os.environ.copy()
        for key in ("GENESYS_CPP_MODEL", "GENESYS_CPP_CONTEXT", "GENESYS_CPP_MAX_TOKENS", "GENESYS_N_GPU_LAYERS"):
            env.pop(key, None)
        env.update(GENESYS_HOME=str(root), GENESYS_CPP_KNOWLEDGE_DIR=str(memory), GENESYS_CPP_INDEX_DIR=str(root / "cpp-index"), ATEN_THREADS="4")
        process = subprocess.Popen([engine], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True, bufsize=1)
        lines = queue.Queue()
        threading.Thread(target=lambda: [lines.put(line) for line in process.stdout], daemon=True).start()

        def wait(expected):
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                try:
                    event = json.loads(lines.get(timeout=max(0.01, deadline - time.monotonic())))
                except queue.Empty as exc:
                    raise TimeoutError(f"No llegó el evento {expected}") from exc
                if event.get("type") == "error" and expected != "error":
                    raise AssertionError(event.get("text"))
                if event.get("type") == expected:
                    return event
            raise TimeoutError(f"No llegó el evento {expected}")

        def send(payload, expected):
            process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            process.stdin.flush()
            return wait(expected)

        try:
            ready = wait("ready")
            if ready.get("inference_engine") == "inference-engine":
                query = "¿Cómo se llama mi gato?"
                for names in (["Nube", "Luna"], ["Sol"]):
                    history = [{"role": "user", "text": "Mi gato se llama " + name + "."} for name in names]
                    result = send({"action": "chat", "text": query, "history": history}, "answer")
                    assert result["text"] == "Tu gato se llama " + names[-1] + ".", result
                    assert result["generated_tokens"] == 0 and result["source"] == "conversation_memory", result
            catalog = send({"action": "catalog"}, "catalog")
            assert len(catalog.get("models", [])) >= 22
            answer = send({"action": "chat", "text": "¿Cuál es el código neblina? Responde solo el código.", "history": []}, "answer")
            assert "ZAFIRO47" in answer["text"].upper(), answer["text"]
            assert "SECRETO99" not in answer["text"].upper(), answer["text"]
            code = send({"action": "code", "text": "Escribe una función Python que devuelva 42."}, "answer")
            assert code["text"].strip(), "Respuesta de código vacía"
            title = send({"action": "title", "id": "t1", "text": "Una conversación sobre una función de suma."}, "title")
            assert title.get("id") == "t1" and title["text"].strip(), title
            sample = root / "ejemplo.txt"
            sample.write_text("El valor CLAVE_INDEX es TURQUESA852.", encoding="utf-8")
            assert "1 fragmentos nuevos" in send({"action": "file", "path": str(sample)}, "done")["text"]
            assert "0 fragmentos nuevos" in send({"action": "file", "path": str(sample)}, "done")["text"]
            assert (root / "cpp-index" / "knowledge_index.jsonl").exists()
            indexed = send({"action": "chat", "text": "CLAVE_INDEX", "history": []}, "answer")
            assert "TURQUESA852" in indexed["text"].upper(), indexed["text"]
            send({"action": "no-disponible"}, "error")
            assert config_path.read_bytes() == before, "Se modificó la configuración"
            assert index.read_text(encoding="utf-8") == original, "Se modificó el índice"
            process.stdin.write('{"action":"quit"}\n')
            process.stdin.flush()
            process.wait(timeout=10)
            assert process.returncode == 0, process.returncode
            print("Motor C++: configuración, catálogo, índice, memoria, chat, código y título: OK")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdin.close()
            process.stdout.close()


if __name__ == "__main__":
    main()
