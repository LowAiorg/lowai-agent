#!/usr/bin/env python3
"""Verify the SDD payload of a Genesys Desktop Agent .deb or of the installed package.

It does not install anything, need sudo or load a model. In .deb mode it checks
the sidecar SHA-256, extracts the package in a temporary directory and compares
the packaged documentation, evidence, catalog and Python entry point with the
repository. With --installed it compares /usr against the repository.
"""
import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def default_deb():
    candidates = sorted((ROOT / "dist").glob("genesys-da-voz_*_amd64.deb"))
    if candidates:
        return candidates[-1]
    return ROOT / "dist/sdd-modelos-final/genesys-da-voz_0.1.4_amd64.deb"


DEFAULT_DEB = default_deb()

REQUIRED = [
    "usr/share/doc/genesys-da-voz/docs/evidencias/continuacion-sdd-verificacion.json",
    "usr/share/doc/genesys-da-voz/docs/evidencias/integracion-sdd-checks.json",
    "usr/bin/genesys-da-benchmark",
    "usr/bin/genesys-da-smoke",
    "usr/lib/genesys-da/genesys_da.py",
    "usr/lib/genesys-da/models_catalog.json",
]

COMPARE = [
    ("usr/bin/genesys-da-smoke", "scripts/ci/run_model_smoke.py"),
    ("usr/lib/genesys-da/genesys_da.py", "genesys_da.py"),
    ("usr/lib/genesys-da/models_catalog.json", "memvid-agent-core/src/models_catalog.json"),
    ("usr/share/doc/genesys-da-voz/docs/SDD-MAESTRO.md", "docs/SDD-MAESTRO.md"),
]

BACKENDS = [
    ("usr/lib/genesys-da/genesys-da-backend-generic", ".build/genesys-da-backend-generic"),
    ("usr/lib/genesys-da/genesys-da-backend-avx2", ".build/genesys-da-backend-avx2"),
    ("usr/lib/genesys-da/genesys-da-backend-cuda", ".build/genesys-da-backend-cuda"),
]


def fail(message):
    print(f"  FAIL  {message}")
    raise SystemExit(1)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_sidecar(deb):
    sidecar = deb.with_suffix(deb.suffix + ".sha256")
    if not sidecar.is_file():
        print("  skip  no hay archivo .sha256 junto al paquete")
        return
    expected = sidecar.read_text().split()[0]
    actual = sha256(deb)
    if expected != actual:
        fail(f"SHA-256 del paquete no coincide: {actual} != {expected}")
    print(f"  ok    SHA-256 del paquete: {actual}")


def check_required(base, label):
    missing = [rel for rel in REQUIRED if not (base / rel).is_file()]
    if missing:
        fail(f"{label}: faltan archivos: " + ", ".join(missing))
    print(f"  ok    {label}: {len(REQUIRED)} archivos obligatorios presentes")


def compare_file(base, packaged, repo):
    left = base / packaged
    right = ROOT / repo
    if not left.is_file():
        fail(f"Falta en el paquete: {packaged}")
    if not right.is_file():
        print(f"  skip  no existe en el árbol: {repo}")
        return
    if sha256(left) != sha256(right):
        fail(f"Contenido distinto: {packaged} != {repo}")
    print(f"  ok    coincide: {packaged}")


def compare_docs(base, label):
    packaged = base / "usr/share/doc/genesys-da-voz/docs"
    repo = ROOT / "docs"
    if not packaged.is_dir():
        fail(f"{label}: falta usr/share/doc/genesys-da-voz/docs")
    count = 0
    for source in sorted(repo.rglob("*")):
        if not source.is_file():
            continue
        target = packaged / source.relative_to(repo)
        if not target.is_file():
            fail(f"{label}: falta {target.relative_to(base)}")
        if sha256(source) != sha256(target):
            fail(f"{label}: documentación distinta: {target.relative_to(base)}")
        count += 1
    print(f"  ok    {label}: {count} documentos y evidencias coinciden")


def compare_backends(base):
    for packaged, _repo in BACKENDS:
        left = base / packaged
        if not left.is_file():
            continue
        if left.stat().st_size < 1_000_000:
            fail(f"Backend demasiado pequeño: {packaged}")
        if left.read_bytes()[:4] != b"\x7fELF":
            fail(f"Backend sin cabecera ELF: {packaged}")
        print(f"  ok    backend ELF presente: {packaged}")


def check_python(path):
    result = subprocess.run(
        [sys.executable, "-c",
         "import ast, sys; ast.parse(open(sys.argv[1], encoding='utf-8').read())",
         str(path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        fail(f"genesys_da.py no compila: {result.stderr.strip()}")
    print("  ok    genesys_da.py compila")


def verify(base, label):
    check_required(base, label)
    compare_docs(base, label)
    for packaged, repo in COMPARE:
        compare_file(base, packaged, repo)
    compare_backends(base)
    check_python(base / "usr/lib/genesys-da/genesys_da.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deb", nargs="?", type=Path, default=DEFAULT_DEB,
                        help="ruta del .deb (por defecto dist/sdd-modelos-final)")
    parser.add_argument("--installed", action="store_true",
                        help="comprueba /usr en lugar de extraer un .deb")
    args = parser.parse_args()
    if args.installed:
        print("  checking installed Genesys Desktop Agent package")
        verify(Path("/"), "instalado")
        return 0
    deb = args.deb.expanduser().resolve()
    if not deb.is_file():
        fail(f"No existe el paquete: {deb}")
    print(f"  checking {deb}")
    check_sidecar(deb)
    try:
        with tempfile.TemporaryDirectory(prefix="genesys-da-deb-check-") as tmp_name:
            tmp = Path(tmp_name)
            result = subprocess.run(
                ["dpkg-deb", "-x", str(deb), str(tmp)],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                fail(f"dpkg-deb -x: {result.stderr.strip()}")
            verify(tmp, ".deb")
    except OSError as error:
        fail(f"no se pudo extraer el paquete: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
