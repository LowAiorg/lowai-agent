#!/usr/bin/env python3
"""Exercise real storage failures in the model download path.

Cases:
- ENOSPC on a small tmpfs (real filesystem full, not an injected writer).
- Read-only model directory (permission denied).
- SIGKILL during transfer (orphan .part, never published).

Requires passwordless sudo for the tmpfs mount. It does not download remote
models: a local HTTP server serves a synthetic GGUF payload.
"""
import argparse
import hashlib
import http.server
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BACKEND = Path("/usr/lib/genesys-da/genesys-da-backend-avx2")
if not DEFAULT_BACKEND.is_file():
    DEFAULT_BACKEND = ROOT / "target/debug/genesys-da-backend"
CONFIG_EXAMPLE = ROOT / "memvid-agent-core/config.example.json"


def make_payload(path, size=3 * 1024 * 1024):
    path.write_bytes(b"GGUF" + b"\0" * (size - 4))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Handler(http.server.BaseHTTPRequestHandler):
    payload = b""
    delay = 0.0

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()
        for index in range(0, len(self.payload), 64 * 1024):
            try:
                self.wfile.write(self.payload[index:index + 64 * 1024])
            except OSError:
                return
            if self.delay:
                time.sleep(self.delay)

    def log_message(self, *_):
        pass


def start_server(payload, delay=0.0):
    Handler.payload = payload
    Handler.delay = delay
    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def write_config(home, model_path, url, checksum):
    config = json.loads(CONFIG_EXAMPLE.read_text())
    config["data_dir"] = str(home / "memory")
    config["api"]["enabled"] = False
    config["model"].update(
        path=str(model_path), name="storage-test", n_ctx=1024,
        n_gpu_layers=0, chat_template="auto", download_url=url,
        sha256=checksum,
    )
    config["generation"]["max_tokens"] = 16
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.json").write_text(json.dumps(config))


def backend_env(home):
    env = os.environ.copy()
    for name in ("MODEL_PATH", "MODEL_NAME", "MODEL_CTX", "MODEL_URL",
                 "GENESYS_N_GPU_LAYERS", "ATEN_N_BATCH"):
        env.pop(name, None)
    env.update(GENESYS_HOME=str(home), ATEN_THREADS="1")
    return env


def run_backend(backend, home, timeout=90):
    result = subprocess.run(
        [str(backend)], input='{"action":"quit"}\n', capture_output=True,
        text=True, env=backend_env(home), timeout=timeout,
    )
    return result.returncode, result.stdout, result.stderr


def parts(directory):
    if not directory.is_dir():
        return []
    return sorted(directory.glob(".aten-model-*.part"))


def case_enospc(backend, root):
    mount = root / "small"
    mount.mkdir()
    subprocess.run(["sudo", "-n", "mount", "-t", "tmpfs", "-o", "size=1m", "tmpfs", str(mount)], check=True)
    try:
        subprocess.run(["sudo", "-n", "chown", f"{os.getuid()}:{os.getgid()}", str(mount)], check=True)
        home = mount / "home"
        models = mount / "models"
        models.mkdir()
        payload = b"GGUF" + b"\0" * (3 * 1024 * 1024 - 4)
        checksum = hashlib.sha256(payload).hexdigest()
        server = start_server(payload)
        try:
            url = f"http://127.0.0.1:{server.server_port}/model.gguf"
            target = models / "model.gguf"
            write_config(home, target, url, checksum)
            code, out, err = run_backend(backend, home)
        finally:
            server.shutdown()
            server.server_close()
        combined = (out + "\n" + err).lower()
        passed = (
            code != 0
            and not target.exists()
            and not parts(models)
            and ("no space" in combined or "os error 28" in combined or "espacio" in combined)
        )
        detail = f"exit={code}, final={target.exists()}, parts={len(parts(models))}, " + combined[-240:].replace("\n", " ")
        return {"case": "ENOSPC real en tmpfs", "passed": passed, "detail": detail}
    finally:
        subprocess.run(["sudo", "-n", "umount", str(mount)], check=False)


def case_readonly(backend, root):
    home = root / "home-ro"
    models = root / "readonly"
    models.mkdir()
    payload = b"GGUF" + b"\0" * (128 * 1024 - 4)
    checksum = hashlib.sha256(payload).hexdigest()
    server = start_server(payload)
    try:
        url = f"http://127.0.0.1:{server.server_port}/model.gguf"
        target = models / "model.gguf"
        write_config(home, target, url, checksum)
        models.chmod(0o555)
        try:
            code, out, err = run_backend(backend, home)
        finally:
            models.chmod(0o755)
    finally:
        server.shutdown()
        server.server_close()
    combined = (out + "\n" + err).lower()
    passed = code != 0 and not target.exists() and not parts(models)
    detail = f"exit={code}, final={target.exists()}, parts={len(parts(models))}, " + combined[-240:].replace("\n", " ")
    return {"case": "directorio de solo lectura", "passed": passed, "detail": detail}


def case_sigkill(backend, root):
    home = root / "home-kill"
    models = root / "kill-models"
    models.mkdir()
    payload = b"GGUF" + b"\0" * (8 * 1024 * 1024 - 4)
    checksum = hashlib.sha256(payload).hexdigest()
    server = start_server(payload, delay=0.05)
    target = models / "model.gguf"
    try:
        url = f"http://127.0.0.1:{server.server_port}/model.gguf"
        write_config(home, target, url, checksum)
        process = subprocess.Popen(
            [str(backend)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, env=backend_env(home),
        )
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not parts(models):
            time.sleep(0.1)
        time.sleep(0.3)
        process.send_signal(signal.SIGKILL)
        process.wait(timeout=10)
        leftover = parts(models)
        passed = bool(leftover) and not target.exists()
        detail = f"exit={process.returncode}, final={target.exists()}, orphan_parts={len(leftover)}"
        for part in leftover:
            part.unlink(missing_ok=True)
    finally:
        server.shutdown()
        server.server_close()
    return {"case": "SIGKILL durante la transferencia", "passed": passed, "detail": detail}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=Path, default=DEFAULT_BACKEND)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs/evidencias/almacenamiento-fallos-2026-12-06.json")
    args = parser.parse_args()
    if not args.backend.is_file():
        raise SystemExit(f"No existe el backend: {args.backend}")
    with tempfile.TemporaryDirectory(prefix="aten-storage-") as tmp:
        root = Path(tmp)
        cases = [
            case_enospc(args.backend, root),
            case_readonly(args.backend, root),
            case_sigkill(args.backend, root),
        ]
    report = {
        "schema_version": 1,
        "utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "ENOSPC real en tmpfs, directorio de solo lectura y SIGKILL durante "
            "la transferencia. No cubre fsync fallido, corte de alimentación, "
            "filesystem remoto ni dos procesos reales."
        ),
        "backend": str(args.backend),
        "backend_sha256": hashlib.sha256(args.backend.read_bytes()).hexdigest(),
        "cases": cases,
        "status": "ok" if all(case["passed"] for case in cases) else "failed",
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": report["status"], "cases": [
        {"case": case["case"], "passed": case["passed"]} for case in cases
    ]}, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
