#!/usr/bin/env python3
"""Regenerate JULIA SDD evidence logs, the verification manifest and reports.

This is a maintainer tool, not part of the CI gate: it runs the Rust and Python
suites and writes tracked evidence. Use ``--reports-only`` to regenerate the
integration and documentation reports from the current manifest. It does not
download models or touch user data.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/evidencias"
LOGDIR = EVIDENCE / "continuacion-sdd"

SOURCES = [
    "memvid-agent-core/src/agent.rs",
    "memvid-agent-core/src/config.rs",
    "memvid-agent-core/src/generation.rs",
    "memvid-agent-core/src/llama/context.rs",
    "memvid-agent-core/src/models.rs",
    "memvid-agent-core/src/models_catalog.rs",
    "memvid-agent-core/src/models_catalog.json",
    "memvid-agent-core/src/prompt.rs",
    "src/main.rs",
    "julia.py",
    "system_tools.py",
    "agent_loop.py",
    "benchmark_models.py",
    "tests/test_file_project_workflow.py",
    "tests/test_cuda.py",
    "tests/test_tools.py",
    "tests/test_ui.py",
    "tests/test_benchmark.py",
    "crear-deb.sh",
    "rust-toolchain.toml",
    "scripts/ci/check_sdd.py",
    "scripts/ci/check_docs.py",
    "scripts/ci/check_deb_sdd.py",
    "scripts/ci/check_catalog_hf.py",
    "scripts/ci/check_local_models.py",
    "scripts/ci/storage_failures.py",
    "scripts/ci/download_catalog_model.py",
    "scripts/ci/run_model_smoke.py",
    "scripts/ci/check-docs.sh",
    "scripts/ci/verify.sh",
    ".github/workflows/ci.yml",
    ".gitea/workflows/ci.yml",
    ".github/workflows/verify.yml",
    ".gitea/workflows/verify.yml",
    ".github/workflows/package.yml",
    ".gitea/workflows/package.yml",
]


def python_binary():
    system = Path("/usr/bin/python3")
    return str(system) if system.exists() else sys.executable


def llama_libs():
    env = os.environ.get("LLAMA_LOCAL_LIBS")
    if env:
        return env
    candidate = ROOT / ".build/libs-avx2"
    return str(candidate) if candidate.is_dir() else None


def run(name, cwd, command, env=None):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    log = LOGDIR / f"{name}.log"
    merged = os.environ.copy()
    merged.update(env or {})
    started = time.monotonic()
    result = subprocess.run(
        command, cwd=ROOT / cwd, env=merged, capture_output=True, text=True
    )
    log.write_text(result.stdout + result.stderr)
    return {
        "name": name,
        "cwd": cwd,
        "command": command,
        "exit_code": result.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "log": f"continuacion-sdd/{name}.log",
        "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
    }, log.read_text()


def parse_results(name, text):
    if name == "python-tests":
        ran = re.search(r"Ran (\d+) tests", text)
        skipped = re.search(r"OK \(skipped=(\d+)\)", text)
        return {
            "tests_run": int(ran.group(1)) if ran else 0,
            "skipped": int(skipped.group(1)) if skipped else 0,
        }
    results = []
    for match in re.finditer(
        r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored", text
    ):
        results.append({
            "status": match.group(1),
            "passed": int(match.group(2)),
            "failed": int(match.group(3)),
            "ignored": int(match.group(4)),
        })
    return {"test_results": results}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"No se pudo cargar {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DOC_SOURCES = [
    "README.md",
    "docs/README.md",
    "docs/GUIA-USUARIO.md",
    "docs/ARQUITECTURA.md",
    "docs/DESARROLLO.md",
    "docs/CONTEXTO-MODELO.md",
    "docs/SDD-COMPATIBILIDAD-Y-BENCHMARK.md",
    "docs/PLAN-PRUEBAS-Y-TRAZABILIDAD.md",
    "docs/LICENCIAS-MODELOS.md",
    "scripts/ci/check_docs.py",
    "scripts/ci/check_sdd.py",
    "scripts/ci/check_deb_sdd.py",
    "scripts/ci/check_catalog_hf.py",
    "scripts/ci/check_local_models.py",
    "scripts/ci/storage_failures.py",
    "scripts/ci/download_catalog_model.py",
    "scripts/ci/run_model_smoke.py",
    "scripts/ci/record_julia_evidence.py",
    "scripts/ci/check-docs.sh",
    "scripts/ci/verify.sh",
    "scripts/export-context.sh",
    "crear-deb.sh",
    "descargar-modelo.sh",
]


def write_integration_evidence():
    module = load_module("check_sdd", ROOT / "scripts/ci/check_sdd.py")
    cases = module.self_test(ROOT)
    report = {
        "checks": cases,
        "scope": ("Validador SDD y fallos inyectados en una copia temporal; "
                  "no repite la suite completa ni ejecuta CI remota"),
    }
    (EVIDENCE / "integracion-sdd-checks.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    return all(case["passed"] for case in cases)


def write_docs_evidence():
    module = load_module("check_docs", ROOT / "scripts/ci/check_docs.py")
    cases = [
        ("required_files", module.check_required),
        ("markdown_links", module.check_links),
        ("example_config", module.check_example_config),
        ("secrets", module.check_secrets),
        ("workflow_structure", module.check_workflows),
        ("evidence_hashes", module.check_evidence),
        ("packaging_syntax_and_diff", module.check_packaging),
    ]
    checks = []
    for name, function in cases:
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            try:
                function(ROOT)
                passed = True
            except SystemExit as error:
                passed = error.code == 0
        checks.append({"name": name, "passed": passed, "output": stream.getvalue()})
    status = all(check["passed"] for check in checks)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "status": "passed" if status else "failed",
        "checks": checks,
        "scope": (
            "Archivos requeridos, enlaces locales, configuración de ejemplo, "
            "secretos en archivos versionados, parseo YAML y pasos JULIA, "
            "integridad de evidencias SDD, smoke coherente con el catálogo y "
            "sintaxis de empaquetado. No es una ejecución remota de CI ni una "
            "auditoría de secretos."
        ),
        "source_sha256": {
            rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            for rel in DOC_SOURCES
        },
    }
    (EVIDENCE / "continuacion-sdd-documentacion.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    return status


def run_suites():
    libs = llama_libs()
    checks = []
    commands = [
        ("julia-tests", ".", ["cargo", "test", "--locked", "--", "--test-threads=1"], None),
        ("python-tests", ".", [python_binary(), "-m", "unittest", "discover", "-s", "tests", "-v"], None),
        ("motor-fmt", "memvid-agent-core", ["cargo", "fmt", "--all", "--", "--check"], None),
        ("julia-fmt", ".", ["cargo", "fmt", "--all", "--", "--check"], None),
        ("motor-clippy", "memvid-agent-core", ["cargo", "clippy", "--locked", "--lib"], None),
        ("diff-check", ".", ["git", "diff", "--check"], None),
    ]
    for name, cwd, command, env in commands:
        entry, text = run(name, cwd, command, env)
        entry.update(parse_results(name, text))
        checks.append(entry)
    entry, text = run(
        "motor-tests", "memvid-agent-core",
        ["cargo", "test", "--locked", "--", "--test-threads=1"],
        {"LLAMA_LOCAL_LIBS": libs} if libs else None,
    )
    entry.update(parse_results("motor-tests", text))
    checks.insert(0, entry)
    return checks, libs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports-only", action="store_true",
        help="regenera solo los informes de integración y documentación",
    )
    args = parser.parse_args()
    if args.reports_only:
        manifest = json.loads(
            (EVIDENCE / "continuacion-sdd-verificacion.json").read_text()
        )
        checks = manifest["checks"]
        passed = manifest["passed"]
    else:
        checks, libs = run_suites()
        passed = all(check["exit_code"] == 0 for check in checks)
        try:
            commit = subprocess.run(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "base_commit": commit,
            "environment": {"LLAMA_LOCAL_LIBS": libs} if libs else {},
            "checks": checks,
            "source_sha256": {
                rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
                for rel in SOURCES
            },
            "passed": passed,
        }
        (EVIDENCE / "continuacion-sdd-verificacion.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
        )
    integration_ok = False
    docs_ok = False
    try:
        integration_ok = write_integration_evidence()
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"SDD: no se pudo generar el informe de integración: {error}",
              file=sys.stderr)
    try:
        docs_ok = write_docs_evidence()
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"SDD: no se pudo generar el informe documental: {error}",
              file=sys.stderr)
    passed = passed and integration_ok and docs_ok
    print(json.dumps({
        "passed": passed,
        "integration": integration_ok,
        "documentation": docs_ok,
        "checks": [
            {"name": check["name"], "exit": check["exit_code"],
             "elapsed": check["elapsed_seconds"]}
            for check in checks
        ],
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
