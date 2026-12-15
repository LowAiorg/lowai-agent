#!/usr/bin/env python3
"""Verify the SHA-256 and GGUF signature of locally downloaded catalog models.

It only reads local files; it does not download or run inference. Missing or
mismatched files are reported and make the command exit with code 1.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "memvid-agent-core/src/models_catalog.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_entry(entry, dest_dir):
    path = dest_dir / f"{entry['id']}.gguf"
    if not path.is_file():
        return {"id": entry["id"], "path": str(path), "status": "missing"}
    size = path.stat().st_size
    with path.open("rb") as stream:
        magic = stream.read(4)
    digest = sha256(path)
    size_mb = round(size / (1024 * 1024))
    sha_ok = digest == entry["sha256"]
    size_ok = size_mb == entry["size_mb"]
    return {
        "id": entry["id"],
        "path": str(path),
        "size_bytes": size,
        "size_mb_catalog": entry["size_mb"],
        "size_mb_local": size_mb,
        "size_ok": size_ok,
        "sha256_catalog": entry["sha256"],
        "sha256_local": digest,
        "sha256_ok": sha_ok,
        "gguf_magic": magic == b"GGUF",
        "status": "ok" if sha_ok and size_ok and magic == b"GGUF" else "mismatch",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest-dir", type=Path,
        default=Path.home() / ".local/share/genesys-da/models",
    )
    parser.add_argument("--output", type=Path,
                        help="escribe el informe JSON en esta ruta")
    parser.add_argument("--ids", nargs="*")
    args = parser.parse_args()
    catalog = json.loads(CATALOG.read_text())
    if args.ids:
        wanted = set(args.ids)
        catalog = [entry for entry in catalog if entry["id"] in wanted]
        missing = wanted - {entry["id"] for entry in catalog}
        if missing:
            parser.error("IDs desconocidos: " + ", ".join(sorted(missing)))
    entries = []
    for entry in catalog:
        print(f"Verificando {entry['id']}…", file=sys.stderr)
        entries.append(check_entry(entry, args.dest_dir))
    ok = sum(entry["status"] == "ok" for entry in entries)
    report = {
        "schema_version": 1,
        "utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "SHA-256, tamaño y firma GGUF de los archivos locales del catálogo. "
            "No descarga pesos ni ejecuta inferencia."
        ),
        "dest_dir": str(args.dest_dir),
        "checked": len(entries),
        "ok": ok,
        "status": "ok" if ok == len(entries) else "failed",
        "entries": entries,
    }
    if args.output:
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        )
    print(json.dumps({
        "checked": report["checked"],
        "ok": report["ok"],
        "status": report["status"],
        "failures": [
            {"id": entry["id"], "status": entry["status"]}
            for entry in entries if entry["status"] != "ok"
        ],
    }, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
