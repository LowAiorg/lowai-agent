#!/usr/bin/env python3
"""Static documentation checks for Genesys Desktop Agent.

- required files exist
- local Markdown links resolve
- memvid-agent-core/config.example.json never contains a token
- no obvious secrets in tracked text files
- CI and verification workflows parse and keep the expected steps
- SDD evidence and the model matrix stay consistent
- packaging scripts keep valid shell syntax
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - reported as a lighter structural check
    yaml = None

REQUIRED = [
    "docs/SDD-MAESTRO.md",
    "docs/SDD-PENDIENTES.md",
    "docs/REGISTRO-HISTORICO.md",
    "docs/SMOLLM3-OPENCL.md",
    "qt/tests/multiturn_latency.py",
    "qt/tests/cpu_latency.py",
    "qt/tests/profile_smollm3.cpp",
    "LICENSE",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "genesys_da.py",
    "system_tools.py",
    "agent_loop.py",
    "conversation_store.py",
    "voz.py",
    "src/main.rs",
    "memvid-agent-core/Cargo.toml",
    "memvid-agent-core/config.example.json",
    "qt/third_party/inference-engine/CMakeLists.txt",
    "qt/third_party/inference-engine/LICENSE",
    "qt/third_party/inference-engine/ORIGIN",
    "qt/third_party/inference-engine/kernels/gen9/llama_ops.cl",
    "qt/tests/inference_engine_smoke.py",
    "scripts/ci/check_sdd.py",
    "scripts/ci/check_deb_sdd.py",
    "scripts/ci/record_genesys_evidence.py",
    "scripts/ci/verify.sh",
    "scripts/ci/check-docs.sh",
    "scripts/ci/check-qt-deb.sh",
    "scripts/export-context.sh",
]

DOC_FILES = ["docs/SDD-MAESTRO.md", "docs/SDD-PENDIENTES.md",
             "docs/REGISTRO-HISTORICO.md", "docs/SMOLLM3-OPENCL.md"]

WORKFLOWS = {
    ".github/workflows/ci.yml": [
        "python3-gi", "gir1.2-gtk-3.0",
        "Backend tests", "Engine tests", "Python tests",
    ],
    ".gitea/workflows/ci.yml": [
        "python3-gi", "gir1.2-gtk-3.0",
        "Backend tests", "Engine tests", "Python tests",
    ],
    ".github/workflows/verify.yml": ["scripts/ci/verify.sh"],
    ".gitea/workflows/verify.yml": ["scripts/ci/verify.sh"],
    ".github/workflows/package.yml": [
        "GENESYS_ENABLE_DEB=ON", "cpack", "check-qt-deb.sh", "upload-artifact",
        "softprops/action-gh-release",
    ],
    ".gitea/workflows/package.yml": [
        "GENESYS_ENABLE_DEB=ON", "cpack", "check-qt-deb.sh", "upload-artifact",
    ],
}

PACKAGING_SCRIPTS = [
    "compilar-gpu.sh",
    "compilar-portable.sh",
    "crear-deb.sh",
    "descargar-modelo.sh",
    "iniciar.sh",
    "instalar-qt-inference-engine.sh",
    "instalar.sh",
    "preparar-voz.sh",
    "scripts/export-context.sh",
    "scripts/ci/check-qt-deb.sh",
    "scripts/ci/check-qt-deb-lifecycle.sh",
]

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
SECRET_RE = re.compile(
    r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-[A-Za-z0-9]{20,})"
)
BINARY_SUFFIXES = {
    ".gguf", ".mv2", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".deb",
    ".gz", ".zip", ".bin", ".rlib", ".rmeta", ".so", ".o", ".a", ".pyc",
}


def fail(msg: str) -> None:
    print(f"  FAIL  {msg}")
    raise SystemExit(1)


def ok(msg: str) -> None:
    print(f"  ok    {msg}")


def check_required(root: Path) -> None:
    missing = [p for p in REQUIRED if not (root / p).is_file()]
    if missing:
        fail("missing required files: " + ", ".join(missing))
    ok("required files present")


def check_links(root: Path) -> None:
    broken: list[str] = []
    for rel in DOC_FILES:
        path = root / rel
        text = path.read_text(encoding="utf-8")
        for match in LINK_RE.finditer(text):
            target = match.group(1).strip()
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1]
            else:
                target = target.split()[0]
            if (
                not target
                or target.startswith(("http://", "https://", "mailto:", "#"))
                or "://" in target
            ):
                continue
            target = target.split("#", 1)[0]
            if not target:
                continue
            resolved = (path.parent / target).resolve()
            if resolved.exists():
                continue
            if resolved.suffix == "" and resolved.with_suffix(".md").exists():
                continue
            broken.append(f"{rel}: {target}")
    if broken:
        fail("broken local links:\n    " + "\n    ".join(broken))
    ok("local Markdown links resolve")


def check_example_config(root: Path) -> None:
    cfg = json.loads((root / "memvid-agent-core/config.example.json").read_text())
    if cfg.get("api", {}).get("token") is not None:
        fail("config.example.json must not contain an API token")
    ok("config.example.json has no API token")


def tracked_files(root: Path) -> list[Path] | None:
    """Return tracked files, or None when git metadata is unavailable."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return [root / name for name in result.stdout.decode().split("\0") if name]


def check_secrets(root: Path) -> None:
    tracked = tracked_files(root)
    if tracked is None:
        skip_dirs = {
            ".git", "target", "llama-cpp-turboquant", "models", ".build",
            "dist", ".test-extract", "__pycache__",
        }
        files = [
            path for path in root.rglob("*")
            if path.is_file() and not any(part in skip_dirs for part in path.parts)
        ]
    else:
        files = [path for path in tracked if path.is_file()]
    hits: list[str] = []
    for path in files:
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for match in SECRET_RE.finditer(text):
            hits.append(f"{path.relative_to(root)}: {match.group(0)[:12]}…")
    if hits:
        fail("possible secrets in tracked files:\n    " + "\n    ".join(hits))
    ok("no obvious secrets in tracked files")


def check_workflows(root: Path) -> None:
    messages: list[str] = []
    for rel, markers in WORKFLOWS.items():
        path = root / rel
        text = path.read_text(encoding="utf-8")
        if yaml is not None:
            try:
                data = yaml.safe_load(text)
            except yaml.YAMLError as error:
                fail(f"{rel}: YAML inválido: {error}")
            if not isinstance(data, dict) or not data.get("jobs"):
                fail(f"{rel}: falta la sección jobs")
            mode = "YAML válido"
        else:
            if "jobs:" not in text:
                fail(f"{rel}: falta la sección jobs")
            mode = "estructura textual, PyYAML no instalado"
        missing = [marker for marker in markers if marker not in text]
        if missing:
            fail(f"{rel}: faltan pasos o dependencias: {', '.join(missing)}")
        messages.append(f"{rel}: {mode}")
    ok("; ".join(messages))


def load_check_sdd(root: Path):
    spec = importlib.util.spec_from_file_location(
        "check_sdd", root / "scripts/ci/check_sdd.py"
    )
    if spec is None or spec.loader is None:
        fail("no se pudo cargar scripts/ci/check_sdd.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_evidence(root: Path) -> None:
    evidence = root / "docs/evidencias"
    module = load_check_sdd(root)
    try:
        summary = module.validate(root)
        injected = module.self_test(root)
    except (OSError, ValueError, KeyError) as error:
        fail(f"evidencia SDD: {error}")
    injected_failures = [case for case in injected if case.get("kind") == "injected"]
    rejected = [case for case in injected_failures if case["passed"]]
    if len(rejected) != len(injected_failures):
        fail("el validador SDD no rechaza todos los fallos inyectados")
    try:
        catalog = json.loads(
            (root / "memvid-agent-core/src/models_catalog.json").read_text()
        )
        smoke = json.loads(
            (evidence / "continuacion-gemma3-cpu-turbo3.json").read_text()
        )
    except (OSError, ValueError) as error:
        fail(f"evidencia SDD: {error}")
    known_hashes = {entry["sha256"] for entry in catalog}
    results = smoke.get("results") or []
    if not results or any(result.get("status") != "ok" for result in results):
        fail("el smoke de Gemma 3 no está aprobado")
    if any(result.get("model_sha256") not in known_hashes for result in results):
        fail("el smoke de Gemma 3 no coincide con un hash del catálogo")
    ok(
        f"{summary['logs']} logs íntegros, {summary['models']} modelos validados, "
        f"{summary['licenses']} licencias contrastadas y "
        f"{summary['license_docs']} documentadas, "
        f"{summary['local_models']} archivos locales verificados, "
        f"{summary['storage_cases']} casos de almacenamiento, "
        f"{summary['t3_models']} evidencias T3, "
        f"{summary['evidence_files']} archivos de evidencia y "
        f"{summary['sources']} fuentes con hash; {summary['integration_cases']} "
        f"casos de integración y {len(rejected)} fallos inyectados rechazados; "
        f"smoke de Gemma 3 coherente"
    )


def check_packaging(root: Path) -> None:
    for rel in PACKAGING_SCRIPTS:
        result = subprocess.run(
            ["bash", "-n", str(root / rel)], capture_output=True, text=True
        )
        if result.returncode != 0:
            fail(f"bash -n {rel}: {result.stderr.strip()}")
    result = subprocess.run(
        ["git", "-C", str(root), "diff", "--check"], capture_output=True, text=True
    )
    if result.returncode != 0:
        fail("git diff --check:\n    " + result.stdout.strip())
    ok("Sintaxis bash y diff sin errores")


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    print(f"checking docs in {root}")
    check_required(root)
    check_links(root)
    check_example_config(root)
    check_secrets(root)
    check_workflows(root)
    check_evidence(root)
    check_packaging(root)
    print("docs: OK")


if __name__ == "__main__":
    main()
