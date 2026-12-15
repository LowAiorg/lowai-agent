#!/usr/bin/env python3
"""Download a catalog model atomically and verify its published SHA-256.

This is a maintainer/evidence tool. It reads the versioned catalog, downloads to
a private ``.part`` file, checks SHA-256 and the GGUF signature, and only then
publishes the final name. Existing files are never overwritten; if their hash is
wrong the file is preserved and an error is returned. It does not run inference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "memvid-agent-core/src/models_catalog.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(entry, dest_dir):
    dest = dest_dir / f"{entry['id']}.gguf"
    if dest.is_file():
        actual = sha256(dest)
        if actual != entry["sha256"]:
            raise ValueError(
                f"{dest} existe pero su SHA-256 no coincide; no se sobrescribe"
            )
        return {"id": entry["id"], "path": str(dest), "status": "existing",
                "size": dest.stat().st_size, "sha256": actual}
    dest_dir.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(entry["url"], timeout=60) as response, \
                part.open("xb") as output:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                output.write(block)
        actual = sha256(part)
        if actual != entry["sha256"]:
            raise ValueError(f"SHA-256 descargado distinto para {entry['id']}")
        with part.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError(f"Firma GGUF ausente para {entry['id']}")
        os.replace(part, dest)
        return {"id": entry["id"], "path": str(dest), "status": "downloaded",
                "size": dest.stat().st_size, "sha256": actual}
    finally:
        try:
            part.unlink()
        except FileNotFoundError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+", help="identificadores del catálogo")
    parser.add_argument(
        "--dest-dir", type=Path,
        default=Path.home() / ".local/share/genesys-da/models",
    )
    args = parser.parse_args()
    catalog = {entry["id"]: entry for entry in json.loads(CATALOG.read_text())}
    unknown = [model_id for model_id in args.ids if model_id not in catalog]
    if unknown:
        parser.error("IDs desconocidos: " + ", ".join(unknown))
    results = []
    for model_id in args.ids:
        results.append(download(catalog[model_id], args.dest_dir))
        print(json.dumps(results[-1], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
