#!/usr/bin/env python3
"""Check catalog revisions, sizes and SHA-256 against the Hugging Face API.

This is an optional network tool: it does not download model weights, touch user
data or run inference. It verifies that each pinned file exists in the pinned
revision and that the published LFS SHA-256 matches the catalog. License
metadata is reported for review, not interpreted as legal approval.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "memvid-agent-core/src/models_catalog.json"
URL_RE = re.compile(
    r"^https://huggingface\.co/([^/]+/[^/]+)/resolve/([0-9a-f]{40})/(.+)$"
)
USER_AGENT = "genesys-da-sdd-catalog-check/1"


def fetch_json(url, timeout):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def parse_entry(entry):
    match = URL_RE.fullmatch(entry.get("url", ""))
    if not match:
        raise ValueError(f"URL no verificable en {entry.get('id')}")
    repo, revision, filename = match.groups()
    return repo, revision, urllib.parse.unquote(filename)


def license_of(repo, timeout):
    try:
        data = fetch_json(
            f"https://huggingface.co/api/models/{repo}", timeout
        )
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None
    card = data.get("cardData") or {}
    return card.get("license") or card.get("license_name")


def check_entry(entry, timeout):
    model_id = entry.get("id")
    repo, revision, filename = parse_entry(entry)
    url = (
        f"https://huggingface.co/api/models/{repo}/tree/{revision}"
        "?recursive=true"
    )
    try:
        files = fetch_json(url, timeout)
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        return {
            "id": model_id, "repo": repo, "revision": revision,
            "file": filename, "status": "error",
            "error": f"API: {error}",
        }
    item = next(
        (item for item in files
         if item.get("type") == "file" and item.get("path") == filename),
        None,
    )
    if item is None:
        return {
            "id": model_id, "repo": repo, "revision": revision,
            "file": filename, "status": "missing",
            "error": "El archivo no está en la revisión fijada",
        }
    lfs = item.get("lfs") or {}
    published = lfs.get("oid") or item.get("oid")
    size = item.get("size")
    size_mb = round(size / (1024 * 1024)) if isinstance(size, int) else None
    hash_ok = published == entry.get("sha256")
    size_ok = size_mb == entry.get("size_mb")
    status = "ok" if hash_ok and size_ok else "mismatch"
    return {
        "id": model_id,
        "repo": repo,
        "revision": revision,
        "file": filename,
        "size_bytes": size,
        "size_mb_catalog": entry.get("size_mb"),
        "size_mb_hf": size_mb,
        "size_ok": size_ok,
        "sha256_catalog": entry.get("sha256"),
        "sha256_hf": published,
        "sha256_ok": hash_ok,
        "license": license_of(repo, timeout),
        "status": status,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--output", type=Path,
                        help="escribe el informe JSON en esta ruta")
    parser.add_argument("--ids", nargs="*",
                        help="limita la comprobación a estos identificadores")
    args = parser.parse_args()
    catalog = json.loads(CATALOG.read_text())
    if args.ids:
        wanted = set(args.ids)
        catalog = [entry for entry in catalog if entry.get("id") in wanted]
        if len(catalog) != len(wanted):
            missing = sorted(wanted - {entry.get("id") for entry in catalog})
            raise SystemExit("IDs desconocidos: " + ", ".join(missing))
    entries = []
    for index, entry in enumerate(catalog):
        print(f"Comprobando {entry.get('id')}…", file=sys.stderr)
        entries.append(check_entry(entry, args.timeout))
        if index + 1 < len(catalog):
            time.sleep(0.2)
    ok = sum(entry["status"] == "ok" for entry in entries)
    report = {
        "schema_version": 1,
        "utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Revisión fijada, tamaño y SHA-256 LFS publicados por la API de "
            "Hugging Face. No descarga pesos ni demuestra inferencia; la "
            "licencia es metadato para revisión."
        ),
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
            {"id": entry["id"], "status": entry["status"],
             "error": entry.get("error")}
            for entry in entries if entry["status"] != "ok"
        ],
    }, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
