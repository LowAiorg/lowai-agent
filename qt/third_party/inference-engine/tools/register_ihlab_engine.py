#!/usr/bin/env python3
"""Register the native ``ihengine`` binary as an ihlab build.

The build identity is a content hash of the compiled sources (``src/``,
``kernels/`` and ``CMakeLists.txt``) plus the binary hash and the engine
version. When the engine is inside a Git checkout, the commit and dirty state
are recorded as well; the build is publishable only when that checkout is
clean.

Usage (from the repository root):

    .venv/bin/python "inference engine/tools/register_ihlab_engine.py"

It writes ``workspace/builds/intelhd-engine/engine-<hash>/manifest.json`` and
upserts the source and build rows in ``workspace/index.sqlite``. The printed
``build_id`` is what a campaign YAML must reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable

SOURCE_ID = "intelhd-engine"
PROFILE = "engine"
SOURCE_ROOTS = ("src", "kernels", "CMakeLists.txt")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_digest(engine_dir: Path) -> tuple[str, list[Path]]:
    files: list[Path] = []
    for relative in SOURCE_ROOTS:
        root = engine_dir / relative
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(
                path
                for path in sorted(root.rglob("*"))
                if path.is_file() and "__pycache__" not in path.parts
            )
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(engine_dir).as_posix()):
        digest.update(path.relative_to(engine_dir).as_posix().encode())
        digest.update(b"\0")
        digest.update(sha256_file(path).encode())
        digest.update(b"\n")
    return digest.hexdigest(), files


def tool_version(argv: Iterable[str]) -> str | None:
    try:
        completed = subprocess.run(
            list(argv), capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (completed.stdout or completed.stderr or "").strip()
    return text.splitlines()[0].strip() if text else None


def git_info(engine_dir: Path) -> tuple[str | None, bool, str | None]:
    """Return (commit, dirty, repo_root) for the engine checkout, if any."""
    try:
        root = subprocess.run(
            ["git", "-C", str(engine_dir), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if root.returncode != 0 or not root.stdout.strip():
            return None, False, None
        commit = subprocess.run(
            ["git", "-C", str(engine_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=30, check=False,
        )
        status = subprocess.run(
            ["git", "-C", str(engine_dir), "status", "--porcelain", "--", "."],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, False, None
    commit_sha = commit.stdout.strip() if commit.returncode == 0 else None
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else True
    return commit_sha or None, dirty, root.stdout.strip()


def main() -> int:
    engine_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-dir", type=Path, default=engine_dir)
    parser.add_argument("--workspace", type=Path, default=engine_dir.parent / "workspace")
    parser.add_argument("--binary", type=Path, default=None)
    parser.add_argument("--rebuild", action="store_true", help="run cmake --build before registering")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    engine_dir = args.engine_dir.resolve()
    workspace = args.workspace.resolve()
    binary = (args.binary or engine_dir / "build" / "ihengine").resolve()
    if args.rebuild:
        subprocess.run(["cmake", "--build", str(binary.parent), "-j", str(os.cpu_count() or 1)], check=True)
    if not binary.is_file():
        print(f"error: ihengine binary not found: {binary}", file=sys.stderr)
        return 2

    version_output = subprocess.run(
        [str(binary), "version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    version = version_output.splitlines()[0] if version_output else "unknown"
    binary_hash = sha256_file(binary)
    source_hash, files = source_digest(engine_dir)
    git_commit, git_dirty, git_root = git_info(engine_dir)
    publishable = bool(git_commit and not git_dirty)

    canonical = {
        "source_id": SOURCE_ID,
        "source_hash": source_hash,
        "binary_sha256": binary_hash,
        "version": version,
        "profile": PROFILE,
    }
    build_id = "build-" + hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:32]
    build_dir = workspace / "builds" / SOURCE_ID / f"engine-{source_hash[:12]}"
    build_dir.mkdir(parents=True, exist_ok=True)
    help_dir = build_dir / "help"
    help_dir.mkdir(exist_ok=True)
    (help_dir / "ihengine-version.txt").write_text(version_output + "\n", encoding="utf-8")

    manifest = {
        "build_id": build_id,
        "source_id": SOURCE_ID,
        "repo_url": "local://intelhd-ia/inference-engine",
        "commit_sha": git_commit or source_hash,
        "source_class": "git" if git_commit else "local",
        "patch_path": None,
        "patch_hash": None,
        "dirty": 1 if git_dirty or not git_commit else 0,
        "publishable": publishable,
        "profile": PROFILE,
        "recipe": {},
        "cmake_args": [],
        "build_args": [],
        "cmake_effective": {
            "ENGINE_VERSION": version,
            "KV_DTYPE": "f32",
            "OPENCL_PREFILL_BATCH": "128",
        },
        "architecture": os.uname().machine,
        "python": None,
        "tools": {
            "cc": tool_version([os.environ.get("CC", "cc"), "--version"]),
            "cxx": tool_version([os.environ.get("CXX", "c++"), "--version"]),
            "cmake": tool_version(["cmake", "--version"]),
            "ninja": tool_version(["ninja", "--version"]),
        },
        "binaries": {
            "ihengine": {
                "path": str(binary),
                "sha256": binary_hash,
                "size_bytes": binary.stat().st_size,
            }
        },
        "help": {
            "ihengine--version": {
                "hash": hashlib.sha256(version_output.encode()).hexdigest(),
                "path": str(help_dir / "ihengine-version.txt"),
            }
        },
        "verification": {"ok": True, "errors": [], "effective": {}},
        "build_dir": str(build_dir),
        "manifest_path": str(build_dir / "manifest.json"),
        "log_path": None,
        "help_dir": str(help_dir),
        "engine": {
            "version": version,
            "source_hash": source_hash,
            "source_files": len(files),
            "source_is_git": git_commit is not None,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "git_root": git_root,
        },
    }
    manifest_path = build_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    sys.path.insert(0, str(workspace.parent / "src"))
    from intelhd_lab.storage import init_db, record_build, record_source  # noqa: E402

    conn = init_db(workspace / "index.sqlite")
    source = {
        "source_id": SOURCE_ID,
        "repo_url": manifest["repo_url"],
        "commit_sha": git_commit or source_hash,
        "patch_hash": None,
        "dirty": bool(git_dirty or not git_commit),
        "source_class": "git" if git_commit else "local",
        "checkout_path": str(engine_dir),
    }
    with conn:
        record_source(conn, source)
        record_build(conn, manifest)

    summary = {
        "ok": True,
        "build_id": build_id,
        "source_hash": source_hash,
        "binary": str(binary),
        "binary_sha256": binary_hash,
        "engine_version": version,
        "manifest_path": str(manifest_path),
        "publishable": publishable,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"build_id: {build_id}")
        print(f"source:   {source_hash}")
        print(f"binary:   {binary} ({binary_hash[:16]}…)")
        print(f"manifest: {manifest_path}")
        if git_commit:
            print(f"git:      {git_commit}{' (dirty)' if git_dirty else ' (clean)'}")
        else:
            print("git:      no checkout")
        print(f"publishable: {'true' if publishable else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
