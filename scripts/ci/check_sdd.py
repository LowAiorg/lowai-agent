#!/usr/bin/env python3
"""Validate SDD evidence and catalog integrity without network or model access."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import re
import shutil
import sys
import tempfile


SHA256_RE = re.compile(r"[0-9a-f]{64}")
REVISION_RE = re.compile(r"/resolve/([0-9a-f]{40})/")
ID_RE = re.compile(r"[a-z0-9][a-z0-9.-]*")
ARCHIVE = Path("docs/REGISTRO-HISTORICO.md")
LATENCY = Path("latencia-2026-12-14")


def validate_catalog(catalog, plan):
    ids = [entry.get("id") for entry in catalog]
    if len(set(ids)) != len(ids):
        raise ValueError("IDs duplicados en el catálogo")
    hashes = [entry.get("sha256") for entry in catalog]
    if len(set(hashes)) != len(hashes):
        raise ValueError("SHA-256 duplicados en el catálogo")
    urls = [entry.get("url") for entry in catalog]
    if len(set(urls)) != len(urls):
        raise ValueError("URLs duplicadas en el catálogo")
    for entry in catalog:
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not ID_RE.fullmatch(model_id):
            raise ValueError(f"ID de catálogo inválido: {model_id!r}")
        for field in ("name", "url", "description", "sha256", "chat_template"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError(f"Campo {field} ausente en {model_id}")
        if not isinstance(entry.get("size_mb"), int) or entry["size_mb"] <= 0:
            raise ValueError(f"size_mb inválido en {model_id}")
        context = entry.get("n_ctx_recommended")
        if not isinstance(context, int) or not 128 <= context <= 1048576:
            raise ValueError(f"n_ctx_recommended inválido en {model_id}")
        if entry["chat_template"] != "auto" and not entry["chat_template"].startswith(
            "manual:"
        ):
            raise ValueError(f"chat_template no válido en {model_id}")
        if not entry["url"].startswith("https://huggingface.co/"):
            raise ValueError(f"Proveedor no admitido en {model_id}")
        if not REVISION_RE.search(entry["url"]):
            raise ValueError(f"URL sin revisión fija en {model_id}")
        if not entry["url"].split("?", 1)[0].endswith(".gguf"):
            raise ValueError(f"URL sin archivo GGUF en {model_id}")
        if not SHA256_RE.fullmatch(entry["sha256"]):
            raise ValueError(f"SHA-256 inválido en {model_id}")
        if f"| `{model_id}` | `{entry['sha256'][:12]}` |" not in plan:
            raise ValueError(f"Matriz SDD desactualizada: {model_id}")
    for number in range(1, 12):
        if f"RF-{number:02}" not in plan:
            raise ValueError(f"Falta trazabilidad de RF-{number:02}")
    return len(ids)


LICENSE_LABELS = {
    "apache-2.0": "HF: Apache-2.0",
    "other": "HF: other (revisar)",
    "llama3.2": "HF: Llama 3.2",
    "llama2": "HF: Llama 2",
    "mit": "HF: MIT",
    "gemma": "HF: Gemma",
    None: "HF: no declarada",
}


def license_label(license_id):
    return LICENSE_LABELS.get(license_id, f"HF: {license_id}")


T3_ACTIONS = {"ready", "chat", "project", "code", "title", "plan"}


def validate_t3_evidence(catalog, evidence_dir):
    hashes = {entry["sha256"] for entry in catalog}
    files = sorted(evidence_dir.glob("t3-*.json"))
    if not files:
        raise ValueError("No hay evidencia T3")
    for path in files:
        data = json.loads(path.read_text())
        if data.get("schema_version") != 1 or data.get("status") != "ok":
            raise ValueError(f"Evidencia T3 no aprobada: {path.name}")
        if data.get("errors"):
            raise ValueError(f"Evidencia T3 con errores: {path.name}")
        for field in ("backend_sha256", "model_sha256"):
            if not isinstance(data.get(field), str) or not SHA256_RE.fullmatch(
                data[field]
            ):
                raise ValueError(f"Evidencia T3 sin {field}: {path.name}")
        if data["model_sha256"] not in hashes:
            raise ValueError(f"Modelo T3 fuera del catálogo: {path.name}")
        steps = data.get("steps") or []
        actions = {step.get("action") for step in steps}
        missing = T3_ACTIONS - actions
        if missing:
            raise ValueError(
                f"Evidencia T3 incompleta ({', '.join(sorted(missing))}): {path.name}"
            )
        if sum(step.get("action") == "chat" for step in steps) < 3:
            raise ValueError(f"Evidencia T3 sin tres turnos: {path.name}")
        for step in steps:
            if step.get("action") == "ready":
                continue
            if not step.get("ok"):
                raise ValueError(f"Paso T3 fallido en {path.name}: {step.get('action')}")
            if step.get("utf8_ok") is not True:
                raise ValueError(f"UTF-8 T3 no verificado en {path.name}")
            if step.get("markers_ok") is False:
                raise ValueError(f"Marcadores de formato visibles en {path.name}")
    return len(files)


def validate_storage_evidence(evidence_path):
    data = json.loads(evidence_path.read_text())
    if data.get("schema_version") != 1 or data.get("status") != "ok":
        raise ValueError("Evidencia de almacenamiento no aprobada")
    cases = data.get("cases") or []
    if not cases or any(case.get("passed") is not True for case in cases):
        raise ValueError("Casos de almacenamiento fallidos")
    if not isinstance(data.get("scope"), str) or not data["scope"].strip():
        raise ValueError("Evidencia de almacenamiento sin alcance")
    return len(cases)


def validate_local_evidence(catalog, evidence_path):
    data = json.loads(evidence_path.read_text())
    if data.get("schema_version") != 1 or data.get("status") != "ok":
        raise ValueError("Evidencia local no aprobada")
    if data.get("checked") != len(catalog) or data.get("ok") != len(catalog):
        raise ValueError("Evidencia local no cubre todos los modelos del catálogo")
    entries = {entry.get("id"): entry for entry in data.get("entries") or []}
    if set(entries) != {entry["id"] for entry in catalog}:
        raise ValueError("Evidencia local con IDs distintos del catálogo")
    for entry in catalog:
        local = entries[entry["id"]]
        if local.get("status") != "ok":
            raise ValueError(f"Archivo local no verificado: {entry['id']}")
        if local.get("sha256_local") != entry["sha256"]:
            raise ValueError(f"SHA-256 local distinto: {entry['id']}")
        if local.get("size_ok") is not True or local.get("gguf_magic") is not True:
            raise ValueError(f"Tamaño o firma GGUF local inválidos: {entry['id']}")
    return len(entries)


def validate_license_doc(root, catalog, evidence_path):
    data = json.loads(evidence_path.read_text())
    licenses = {entry["id"]: entry.get("license") for entry in data["entries"]}
    text = (root / ARCHIVE).read_text().split("## Inventario histórico de licencias de los pesos", 1)[1]
    rows = {}
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) != 7:
            continue
        model_id = parts[1].strip().strip("`")
        if model_id in licenses:
            rows[model_id] = parts[3].strip()
    missing = [entry["id"] for entry in catalog if entry["id"] not in rows]
    if missing:
        raise ValueError(f"Licencias sin documentar: {', '.join(missing)}")
    for entry in catalog:
        expected = license_label(licenses[entry["id"]]).removeprefix("HF: ")
        if rows[entry["id"]].casefold() != expected.casefold():
            raise ValueError(f"Licencia documentada distinta: {entry['id']}")
    return len(rows)


def validate_hf_evidence(catalog, plan, evidence_path):
    data = json.loads(evidence_path.read_text())
    if data.get("schema_version") != 1:
        raise ValueError("Evidencia HF con schema_version distinto de 1")
    if data.get("status") != "ok":
        raise ValueError("Evidencia HF no aprobada")
    if data.get("checked") != len(catalog) or data.get("ok") != len(catalog):
        raise ValueError("Evidencia HF no cubre todos los modelos del catálogo")
    if not isinstance(data.get("scope"), str) or not data["scope"].strip():
        raise ValueError("Evidencia HF sin alcance")
    entries = {}
    for entry in data.get("entries") or []:
        model_id = entry.get("id")
        if model_id in entries:
            raise ValueError(f"Evidencia HF duplicada: {model_id}")
        entries[model_id] = entry
    if set(entries) != {entry["id"] for entry in catalog}:
        raise ValueError("Evidencia HF con IDs distintos del catálogo")
    rows = {}
    for line in plan.splitlines():
        parts = line.split("|")
        if len(parts) != 7:
            continue
        cells = [cell.strip() for cell in parts[1:-1]]
        model_id = cells[0].strip("`")
        if model_id in entries:
            rows[model_id] = cells
    for entry in catalog:
        model_id = entry["id"]
        hf = entries[model_id]
        if hf.get("status") != "ok":
            raise ValueError(f"Evidencia HF fallida: {model_id}")
        if hf.get("sha256_hf") != entry["sha256"]:
            raise ValueError(f"SHA-256 HF distinto del catálogo: {model_id}")
        if hf.get("size_mb_hf") != entry["size_mb"]:
            raise ValueError(f"Tamaño HF distinto del catálogo: {model_id}")
        row = rows.get(model_id)
        if row is None:
            raise ValueError(f"Fila SDD ausente: {model_id}")
        expected = license_label(hf.get("license"))
        if row[4] != expected:
            raise ValueError(f"Licencia SDD desactualizada: {model_id}")
    return len(rows)


def validate_manifest(manifest, evidence):
    for field in ("created_at", "platform", "checks", "source_sha256", "passed"):
        if field not in manifest:
            raise ValueError(f"Manifiesto SDD sin {field}")
    if not isinstance(manifest["passed"], bool):
        raise ValueError("Manifiesto SDD con passed inválido")
    if not isinstance(manifest["platform"], str) or not manifest["platform"].strip():
        raise ValueError("Manifiesto SDD sin plataforma")
    try:
        datetime.fromisoformat(manifest["created_at"])
    except (TypeError, ValueError):
        raise ValueError("Manifiesto SDD con created_at inválido")
    commit = manifest.get("base_commit")
    if commit is not None and (
        not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)
    ):
        raise ValueError("Manifiesto SDD con base_commit inválido")
    sources = manifest.get("source_sha256")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("Manifiesto SDD sin hashes de fuentes")
    for rel, digest in sources.items():
        if not isinstance(rel, str) or not rel.strip():
            raise ValueError("Manifiesto SDD con ruta de fuente inválida")
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise ValueError(f"SHA-256 de fuente inválido: {rel}")
    checks = manifest.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError("Manifiesto SDD sin comprobaciones")
    for check in checks:
        for field in ("name", "cwd", "command", "exit_code", "elapsed_seconds",
                      "log", "log_sha256"):
            if field not in check:
                raise ValueError(f"Comprobación SDD sin {field}")
        if not isinstance(check["name"], str) or not check["name"].strip():
            raise ValueError("Comprobación SDD sin nombre")
        if not isinstance(check["cwd"], str):
            raise ValueError(f"Comprobación {check['name']} con cwd inválido")
        if not isinstance(check["command"], list) or not check["command"] or any(
            not isinstance(part, str) for part in check["command"]
        ):
            raise ValueError(f"Comprobación {check['name']} con comando inválido")
        if not isinstance(check["exit_code"], int) or isinstance(check["exit_code"], bool):
            raise ValueError(f"Comprobación {check['name']} con exit_code inválido")
        if (
            not isinstance(check["elapsed_seconds"], (int, float))
            or isinstance(check["elapsed_seconds"], bool)
            or check["elapsed_seconds"] < 0
        ):
            raise ValueError(f"Comprobación {check['name']} con duración inválida")
        if not isinstance(check["log"], str) or not check["log"].strip():
            raise ValueError(f"Comprobación {check['name']} sin log")
        if not isinstance(check["log_sha256"], str) or not SHA256_RE.fullmatch(
            check["log_sha256"]
        ):
            raise ValueError(f"Comprobación {check['name']} con hash inválido")
    return checks


def validate_latency(evidence, catalog):
    """Audit the published run without requiring access to the private chat."""
    directory = evidence / LATENCY
    hashes = json.loads((directory / "huellas.json").read_text())["evidence_sha256"]
    expected = {"chat-base.jsonl", "chat-optimizado.jsonl", "control-cpu.jsonl",
                "control-indice.jsonl", "proyecciones.jsonl"}
    if set(hashes) != expected:
        raise ValueError("Serie de latencia incompleta")
    series = {}
    for name in sorted(expected):
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[name]:
            raise ValueError(f"Registro de latencia modificado: {name}")
        series[name] = [json.loads(line) for line in data.splitlines()]

    model = next((entry["sha256"] for entry in catalog if entry["id"] == "smollm3-3b"), None)
    for name in ("chat-base.jsonl", "chat-optimizado.jsonl"):
        rows = series[name]
        if len(rows) != 5 or not model or rows[0]["model_sha256"] != model:
            raise ValueError(f"Modelo o número de turnos incorrecto: {name}")
        meta = rows[0]
        if not (meta["indexed"] and meta["fixed_history"] and meta["max_tokens"] == 256
                and meta["ready"]["backend"] == "cpu" and meta["ready"]["threads"] == 4
                and meta["ready"]["n_ctx"] == 2048 and meta["batch"] == 256):
            raise ValueError(f"Perfil de chat incorrecto: {name}")
        for i, row in enumerate(rows[1:], 1):
            if not (row["turn"] == i and row["generated_visible"] is True
                    and 0 < row["generated_tokens"] <= 256
                    and 0 <= row["cached_tokens"] < row["prompt_tokens"]
                    and 0 < row["first_visible_s"] <= row["wall_s"]
                    and row["prefill_seconds"] > 0 and row["generation_seconds"] > 0
                    and row["prefill_seconds"] + row["generation_seconds"] <= row["wall_s"]):
                raise ValueError(f"Turno inválido: {name} #{i}")

    control = series["control-indice.jsonl"]
    if (len(control) != 10 or control[0]["indexed"] or not control[5]["indexed"]
            or any(control[i]["model_sha256"] != model for i in (0, 5))):
        raise ValueError("Control documental incompleto")
    for base, candidate in zip(control[1:5], control[6:]):
        if not (candidate["same_output_without_index"] is True and candidate["knowledge_bytes"] == 0
                and base["prompt_tokens"] == candidate["prompt_tokens"]
                and base["generated_tokens"] == candidate["generated_tokens"]):
            raise ValueError("El control documental difiere de lo publicado")
    profile = series["proyecciones.jsonl"]
    batches = [r["prompt_tokens"] - r["cached_tokens"] for r in control[6:]]
    if (any(r["calls"] != 253 for r in profile)
            or [r["batch"] for r in profile if r["batch"] > 1] != batches):
        raise ValueError("El perfil de proyecciones no corresponde al chat")

    runs = series["control-cpu.jsonl"]
    expected_order = [(i, label) for i in range(1, 6)
                      for label in (("base", "opt") if i % 2 else ("opt", "base"))]
    if [(r["pair"], r["binary"]) for r in runs] != expected_order:
        raise ValueError("Pares de CPU incompletos o desordenados")
    for row in runs:
        if not (row["model_sha256"] == model and row["threads"] == 4 and row["kv_dtype"] == "f32"
                and row["pp_tokens"] == 32 and row["tg_tokens"] == len(row["generated_tokens"]) == 12
                and row["pp_token_sha256"] == runs[0]["pp_token_sha256"]
                and row["generated_tokens"] == runs[0]["generated_tokens"]):
            raise ValueError("Cambió la carga de trabajo del control de CPU")


def validate_references(evidence, manifest, docs):
    logs = {check["log"] for check in manifest["checks"]}
    manifest_names = {
        "continuacion-sdd-verificacion.json",
        "continuacion-sdd-documentacion.json",
        "integracion-sdd-checks.json",
    }
    count = 0
    for path in evidence.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(evidence).as_posix()
        count += 1
        if rel in logs or path.name in manifest_names:
            continue
        if path.name in docs or rel in docs:
            continue
        raise ValueError(f"Evidencia no referenciada: {rel}")
    return count


def source_drift(root, manifest):
    drift = []
    for rel, digest in manifest["source_sha256"].items():
        path = root / rel
        if not path.is_file():
            drift.append((rel, "falta"))
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            drift.append((rel, "cambió"))
    return drift


def validate(root, strict_sources=False):
    evidence = root / "docs/evidencias"
    manifest = json.loads((evidence / "continuacion-sdd-verificacion.json").read_text())
    checks = validate_manifest(manifest, evidence)
    if not manifest["passed"]:
        raise ValueError("El informe de verificación no está aprobado")
    drift = source_drift(root, manifest)
    if strict_sources and drift:
        detail = ", ".join(f"{rel} ({why})" for rel, why in drift)
        raise ValueError(f"Fuentes modificadas desde la evidencia: {detail}")
    for check in checks:
        path = (evidence / check["log"]).resolve()
        if not path.is_relative_to(evidence.resolve()):
            raise ValueError("Log fuera del directorio de evidencias")
        if check["exit_code"] != 0:
            raise ValueError(f"Comprobación fallida: {check['name']}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != check["log_sha256"]:
            raise ValueError(f"Log modificado: {check['name']}")
    integration = json.loads((evidence / "integracion-sdd-checks.json").read_text())
    cases = integration.get("checks") or []
    if not cases or not all(case.get("passed") for case in cases):
        raise ValueError("Las pruebas de integración del validador SDD no están aprobadas")
    if not isinstance(integration.get("scope"), str) or not integration["scope"].strip():
        raise ValueError("Informe de integración SDD sin alcance")
    catalog = json.loads(
        (root / "memvid-agent-core/src/models_catalog.json").read_text()
    )
    sdd = (root / "docs/SDD-MAESTRO.md").read_text()
    archive = (root / ARCHIVE).read_text()
    requirements, plan = archive.split("## Matriz histórica de pruebas", 1)
    plan = plan.split("## Inventario histórico de licencias de los pesos", 1)[0]
    models = validate_catalog(catalog, plan)
    for number in range(1, 12):
        if f"RF-{number:02}" not in requirements:
            raise ValueError(f"Falta RF-{number:02} en el registro histórico")
    licenses = validate_hf_evidence(
        catalog, plan, evidence / "catalogo-hf-verificacion.json"
    )
    license_docs = validate_license_doc(
        root, catalog, evidence / "catalogo-hf-verificacion.json"
    )
    local_models = validate_local_evidence(
        catalog, evidence / "modelos-locales-verificacion.json"
    )
    storage_cases = validate_storage_evidence(
        evidence / "almacenamiento-fallos-2026-12-06.json"
    )
    t3_models = validate_t3_evidence(catalog, evidence)
    validate_latency(evidence, catalog)
    evidence_files = validate_references(evidence, manifest, sdd + "\n" + archive)
    return {
        "logs": len(checks),
        "models": models,
        "licenses": licenses,
        "license_docs": license_docs,
        "local_models": local_models,
        "storage_cases": storage_cases,
        "t3_models": t3_models,
        "integration_cases": len(cases),
        "evidence_files": evidence_files,
        "sources": len(manifest["source_sha256"]),
        "source_drift": len(drift),
    }


def _expect_failure(root, name, needle, mutate, restore):
    try:
        mutate()
        try:
            validate(root)
        except ValueError as error:
            passed = needle in str(error)
            detail = str(error)
        else:
            passed = False
            detail = "El validador aceptó una evidencia inválida"
    finally:
        restore()
    return {"case": name, "kind": "injected", "passed": passed, "detail": detail}


def self_test(root):
    """Inject failures into a temporary copy and check the validator rejects them."""
    with tempfile.TemporaryDirectory(prefix="sdd-selftest-") as tmp_name:
        tmp = Path(tmp_name)
        evidence = tmp / "docs/evidencias"
        shutil.copytree(root / "docs/evidencias", evidence)
        (tmp / "memvid-agent-core/src").mkdir(parents=True)
        (tmp / "docs").mkdir(parents=True, exist_ok=True)
        catalog_path = tmp / "memvid-agent-core/src/models_catalog.json"
        plan_path = tmp / ARCHIVE
        shutil.copyfile(root / "memvid-agent-core/src/models_catalog.json", catalog_path)
        shutil.copyfile(root / ARCHIVE, plan_path)
        shutil.copyfile(root / "docs/SDD-MAESTRO.md", tmp / "docs/SDD-MAESTRO.md")
        catalog_text = catalog_path.read_text()
        plan_text = plan_path.read_text()
        cases = [
            {
                "case": "evidencia válida",
                "kind": "valid",
                "passed": bool(validate(tmp)),
                "detail": "El validador acepta el estado actual",
            }
        ]

        log_path = evidence / "continuacion-sdd/diff-check.log"
        log_bytes = log_path.read_bytes()

        def tamper_log():
            log_path.write_bytes(log_bytes + b"alterado\n")

        cases.append(
            _expect_failure(
                tmp,
                "log alterado rechazado",
                "Log modificado: diff-check",
                tamper_log,
                lambda: log_path.write_bytes(log_bytes),
            )
        )

        cpu_path = evidence / LATENCY / "control-cpu.jsonl"
        cpu_bytes = cpu_path.read_bytes()
        cases.append(
            _expect_failure(
                tmp,
                "muestra de latencia retirada",
                "Registro de latencia modificado: control-cpu.jsonl",
                lambda: cpu_path.write_bytes(cpu_bytes.split(b"\n", 1)[1]),
                lambda: cpu_path.write_bytes(cpu_bytes),
            )
        )

        def stale_matrix():
            plan_path.write_text(
                plan_text.replace("| `gemma3-4b` | `499603024258` |",
                                  "| `gemma3-4b` | `000000000000` |")
            )

        cases.append(
            _expect_failure(
                tmp,
                "matriz obsoleta rechazada",
                "Matriz SDD desactualizada: gemma3-4b",
                stale_matrix,
                lambda: plan_path.write_text(plan_text),
            )
        )

        def stale_license():
            plan_path.write_text(
                plan_text.replace("| HF: Apache-2.0 |", "| Pendiente |", 1)
            )

        cases.append(
            _expect_failure(
                tmp,
                "licencia obsoleta rechazada",
                "Licencia SDD desactualizada: smollm2-360m",
                stale_license,
                lambda: plan_path.write_text(plan_text),
            )
        )

        t3_path = next(evidence.glob("t3-*.json"))
        t3_text = t3_path.read_text()

        def failed_t3():
            data = json.loads(t3_text)
            data["status"] = "failed"
            t3_path.write_text(json.dumps(data))

        cases.append(
            _expect_failure(
                tmp,
                "T3 fallido rechazado",
                "Evidencia T3 no aprobada",
                failed_t3,
                lambda: t3_path.write_text(t3_text),
            )
        )

        catalog = json.loads(catalog_text)
        first = catalog[0]

        def unpinned_url():
            broken = json.loads(catalog_text)
            broken[0]["url"] = first["url"].replace(
                REVISION_RE.search(first["url"]).group(1), "main"
            )
            catalog_path.write_text(json.dumps(broken))

        cases.append(
            _expect_failure(
                tmp,
                "URL sin revisión rechazada",
                "URL sin revisión fija",
                unpinned_url,
                lambda: catalog_path.write_text(catalog_text),
            )
        )

        def duplicate_id():
            broken = json.loads(catalog_text)
            broken[1]["id"] = broken[0]["id"]
            catalog_path.write_text(json.dumps(broken))

        cases.append(
            _expect_failure(
                tmp,
                "ID duplicado rechazado",
                "IDs duplicados",
                duplicate_id,
                lambda: catalog_path.write_text(catalog_text),
            )
        )

        def missing_requirement():
            plan_path.write_text(plan_text.replace("RF-11", "RF-XX"))

        cases.append(
            _expect_failure(
                tmp,
                "requisito ausente rechazado",
                "Falta trazabilidad de RF-11",
                missing_requirement,
                lambda: plan_path.write_text(plan_text),
            )
        )

        manifest_path = evidence / "continuacion-sdd-verificacion.json"
        manifest_text = manifest_path.read_text()

        def manifest_without_platform():
            data = json.loads(manifest_text)
            del data["platform"]
            manifest_path.write_text(json.dumps(data))

        cases.append(
            _expect_failure(
                tmp,
                "manifiesto incompleto rechazado",
                "Manifiesto SDD sin platform",
                manifest_without_platform,
                lambda: manifest_path.write_text(manifest_text),
            )
        )

        orphan = evidence / "evidencia-huerfana.json"

        def add_orphan():
            orphan.write_text("{}\n")

        cases.append(
            _expect_failure(
                tmp,
                "evidencia huérfana rechazada",
                "Evidencia no referenciada: evidencia-huerfana.json",
                add_orphan,
                lambda: orphan.unlink(missing_ok=True),
            )
        )
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true",
                        help="prueba el validador con fallos inyectados")
    parser.add_argument("--strict-sources", action="store_true",
                        help="falla si alguna fuente cambió desde la evidencia")
    parser.add_argument("--json", action="store_true",
                        help="emite el resultado en JSON")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.self_test:
        try:
            cases = self_test(root)
        except (OSError, ValueError, KeyError) as error:
            print(f"SDD: ERROR: {error}", file=sys.stderr)
            return 1
        passed = all(case["passed"] for case in cases)
        if args.json:
            print(json.dumps({
                "checks": cases,
                "scope": ("Validador SDD y fallos inyectados en una copia temporal; "
                          "no repite la suite completa ni ejecuta CI remota"),
            }, indent=2, ensure_ascii=False))
        else:
            for case in cases:
                status = "ok" if case["passed"] else "FAIL"
                print(f"SDD self-test: {status} {case['case']}: {case['detail']}")
        return 0 if passed else 1
    try:
        summary = validate(root, strict_sources=args.strict_sources)
    except (OSError, ValueError, KeyError) as error:
        print(f"SDD: ERROR: {error}", file=sys.stderr)
        return 1
    print(f"SDD: {summary['logs']} logs íntegros, {summary['models']} modelos "
          f"validados y trazados, {summary['evidence_files']} archivos de "
          f"evidencia referenciados, {summary['integration_cases']} casos de "
          f"integración aprobados")
    print(f"SDD: {summary['sources'] - summary['source_drift']} fuentes sin "
          f"cambios, {summary['source_drift']} con drift histórico")
    print("La evidencia histórica no certifica el código actual ni todos los modelos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
