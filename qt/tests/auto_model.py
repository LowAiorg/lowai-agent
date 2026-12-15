"""Check that a fresh profile downloads the recommended model on first run."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

FAKE_DOWNLOADER = """#!/bin/sh
id=""; dir=""
while [ $# -gt 0 ]; do
  case "$1" in
    --id) id="$2"; shift 2 ;;
    --directory) dir="$2"; shift 2 ;;
    *) shift ;;
  esac
done
mkdir -p "$dir"
printf 'fake model' > "$dir/$id.gguf"
echo '100%' >&2
exit 0
"""

FAKE_BACKEND = """#!/bin/sh
printf '{"type":"ready","engine":"genesys-da-cpp","text":"Listo","backend":"cpu","model_family":"lfm2","n_ctx":512}\\n'
while IFS= read -r line; do case "$line" in *quit*) exit 0;; esac; done
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="genesys-da-auto-model-") as root:
        root = Path(root)
        downloader = root / "download"
        backend = root / "backend"
        downloader.write_text(FAKE_DOWNLOADER)
        backend.write_text(FAKE_BACKEND)
        downloader.chmod(0o755)
        backend.chmod(0o755)
        models = root / "models"
        data = root / "data"
        env = dict(os.environ, GENESYS_QT_HOME=str(data),
                   GENESYS_MODEL_DIR=str(models),
                   GENESYS_MODEL_DOWNLOADER=str(downloader),
                   GENESYS_BACKEND=str(backend),
                   QT_QPA_PLATFORM="offscreen")
        env.pop("GENESYS_AUTO_MODEL", None)
        env.pop("GENESYS_CPP_MODEL", None)
        process = subprocess.Popen([str(Path(args.app).resolve())], env=env,
                                   stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        model = models / "lfm2.5-230m.gguf"
        settings = data / "settings.ini"
        deadline = time.monotonic() + 15
        try:
            while time.monotonic() < deadline:
                if model.is_file() and settings.is_file():
                    text = settings.read_text(errors="replace")
                    if "lfm2.5-230m.gguf" in text:
                        print(f"auto-model OK: {model}")
                        sys.exit(0)
                if process.poll() is not None:
                    print(f"auto-model: la aplicación terminó con {process.returncode}",
                          file=sys.stderr)
                    sys.exit(1)
                time.sleep(0.2)
            print("auto-model: no se descargó ni registró el modelo", file=sys.stderr)
            sys.exit(1)
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
