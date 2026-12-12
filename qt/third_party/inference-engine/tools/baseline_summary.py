#!/usr/bin/env python3
"""Summarise an interleaved baseline_sweep.sh run into JSON and Markdown."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
from pathlib import Path

TAG_RE = re.compile(
    r"^(?P<slug>.+)-t(?P<threads>\d+)-(?P<affinity>all|physical)-r(?P<round>\d+)$"
)


def stats(values: list[float]) -> dict:
    if not values:
        return {"median": None, "min": None, "max": None, "stdev": None, "n": 0}
    ordered = sorted(values)
    return {
        "median": statistics.median(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "stdev": statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
        "n": len(ordered),
    }


def tag_fields(path: Path) -> dict:
    return TAG_RE.match(path.stem).groupdict()  # type: ignore[union-attr]


def load_engine(path: Path) -> dict:
    document = json.loads(path.read_text())
    bench = document["bench"]
    backend = document.get("backend", {})
    hardware = document.get("provenance", {}).get("hardware", {})
    pp = int(bench["pp_tokens"])
    tg = int(bench["tg_tokens"])
    prefill = [pp / seconds for seconds in bench.get("prefill_seconds", []) if seconds > 0]
    decode = [tg / seconds for seconds in bench.get("decode_seconds", []) if seconds > 0]
    tag = tag_fields(path)
    return {
        "tag": path.stem,
        "round": int(tag["round"]),
        "model_path": document["model"].get("model_path"),
        "model_sha256": document["model"].get("model_sha256"),
        "model_architecture": document["model"].get("architecture"),
        "threads_effective": backend.get("threads_effective"),
        "threads_requested": backend.get("threads_requested"),
        "threads_default": backend.get("threads_default"),
        "avx2": backend.get("avx2"),
        "affinity": tag["affinity"],
        "threads_tag": int(tag["threads"]),
        "pp_tokens": pp,
        "tg_tokens": tg,
        "context": bench.get("context"),
        "prefill_tokens_s": stats(prefill),
        "decode_tokens_s": stats(decode),
        "prefill_median_seconds": bench.get("prefill_median_seconds"),
        "decode_median_seconds": bench.get("decode_median_seconds"),
        "rss_peak_bytes": document.get("memory", {}).get("rss_peak_bytes"),
        "weights_bytes": document.get("build", {}).get("weights_bytes"),
        "load_average_start": bench.get("load_average_start"),
        "load_average_end": bench.get("load_average_end"),
        "affinity_cpus": hardware.get("affinity", {}).get("cpus"),
        "frequency_median_mhz": hardware.get("cpu", {}).get("frequency", {}).get("median_mhz"),
        "binary_sha256": document.get("provenance", {}).get("binary_sha256"),
        "source_sha256": document.get("provenance", {}).get("source_sha256"),
        "build_timestamp": document.get("provenance", {}).get("build_timestamp"),
    }


def load_llama(path: Path, pp: int, tg: int) -> dict:
    document = json.loads(path.read_text())
    pp_entry = next(
        (row for row in document if row.get("n_prompt") == pp and row.get("n_gen") == 0),
        None,
    )
    tg_entry = next(
        (row for row in document if row.get("n_gen") == tg and row.get("n_prompt") == 0),
        None,
    )
    tag = tag_fields(path)
    reference = pp_entry or (document[0] if document else {})
    return {
        "tag": path.stem,
        "round": int(tag["round"]),
        "model_path": reference.get("model_filename"),
        "model_type": reference.get("model_type"),
        "build_commit": reference.get("build_commit"),
        "build_number": reference.get("build_number"),
        "cpu_info": reference.get("cpu_info"),
        "backends": reference.get("backends"),
        "n_threads": reference.get("n_threads"),
        "affinity": tag["affinity"],
        "threads_tag": int(tag["threads"]),
        "prefill_tokens_s": pp_entry.get("avg_ts") if pp_entry else None,
        "prefill_stddev_tokens_s": pp_entry.get("stddev_ts") if pp_entry else None,
        "decode_tokens_s": tg_entry.get("avg_ts") if tg_entry else None,
        "decode_stddev_tokens_s": tg_entry.get("stddev_ts") if tg_entry else None,
    }


def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["model_path"], row["threads_tag"], row["affinity"]), []).append(row)
    merged = []
    for (_model_path, _threads, _affinity), members in sorted(groups.items()):
        first = dict(members[0])
        first.pop("round", None)
        first["rounds"] = len(members)

        def values(key: str) -> list[float]:
            collected: list[float] = []
            for member in members:
                value = member.get(key)
                if value is None:
                    continue
                collected.append(value["median"] if isinstance(value, dict) else value)
            return collected

        first["prefill_tokens_s"] = stats(values("prefill_tokens_s"))
        first["decode_tokens_s"] = stats(values("decode_tokens_s"))
        first["rss_peak_bytes"] = max(
            (member["rss_peak_bytes"] for member in members if member.get("rss_peak_bytes")),
            default=None,
        )
        first["load_1m_max"] = max(
            (
                ((member.get("load_average_start") or {}).get("1m") or 0.0)
                for member in members
            ),
            default=None,
        )
        merged.append(first)
    return merged


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def markdown(report: dict) -> str:
    host = report["host"]
    protocol = report["protocol"]
    lines = [
        "# Línea base CPU reproducible — barrido de hilos",
        "",
        f"Generado: {report['generated_at']}",
        "",
        "## Protocolo",
        "",
        f"- `pp/tg/context`: {protocol['pp']}/{protocol['tg']}/{protocol['context']}",
        f"- rondas intercaladas con orden rotado: {protocol['rounds']}",
        f"- hilos: {', '.join(map(str, protocol['threads']))}",
        f"- afinidad física: CPUs {protocol['physical_cpus']}",
        f"- binario: `{host.get('binary_sha256')}`",
        f"- fuentes: `{host.get('source_sha256')}`",
        "",
        "## Host",
        "",
        "| Elemento | Valor |",
        "|---|---|",
        f"| CPU | {host.get('cpu')} |",
        f"| Núcleos físicos / lógicos | {host.get('physical_cores')} / {host.get('logical_cpus')} |",
        f"| Frecuencia máx. | {fmt(host.get('max_mhz'), 0)} MHz |",
        f"| Gobernador | {host.get('governor')} |",
        f"| SO / kernel | {host.get('distribution')} / {host.get('kernel_release')} |",
        f"| Carga 1m observada (mín–máx) | {fmt(host.get('load_1m_min'))}–{fmt(host.get('load_1m_max'))} |",
        "",
        "> La carga 1m incluye los hilos OpenMP del propio bench; el mínimo observado",
        "> es la mejor estimación de la carga externa durante la campaña.",
        "",
        "## Resultados por modelo",
        "",
    ]
    for model in report["models"]:
        lines += [
            f"### {model['name']}",
            "",
            f"- ruta: `{model['path']}`",
            f"- sha256: `{model['sha256']}`",
            "",
            "| Hilos | Afinidad | Prefill tok/s | Decode tok/s | Decode mín–máx | RSS (GB) |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        for row in model["engine"]:
            rss = row["rss_peak_bytes"]
            lines.append(
                f"| {row['threads_tag']} | {row['affinity']} | "
                f"{fmt(row['prefill_tokens_s']['median'])} | "
                f"{fmt(row['decode_tokens_s']['median'])} | "
                f"{fmt(row['decode_tokens_s']['min'])}–{fmt(row['decode_tokens_s']['max'])} | "
                f"{fmt(rss / 1e9 if rss else None)} |"
            )
        comparison = [row for row in report["comparison"] if row["model"] == model["name"]]
        if comparison:
            lines += [
                "",
                f"Comparación con llama.cpp ({report['llama']['build_commit']}, "
                f"build {report['llama']['build_number']}):",
                "",
                "| Hilos | Afinidad | ihengine decode tok/s | llama.cpp decode tok/s | ratio |",
                "|---:|---|---:|---:|---:|",
            ]
            for row in comparison:
                lines.append(
                    f"| {row['threads']} | {row['affinity']} | "
                    f"{fmt(row['engine_decode_tokens_s'])} | {fmt(row['llama_decode_tokens_s'])} | "
                    f"{fmt(row['decode_ratio'], 3)} |"
                )
        lines.append("")
    lines += [
        "## Notas",
        "",
        "- Los tiempos de carga y compilación quedan fuera de las medianas de pp/tg.",
        "- Las configuraciones se ejecutan en rondas intercaladas con orden rotado para",
        "  repartir la carga transitoria del host; la dispersión mín–máx lo refleja.",
        "- llama-bench genera su propia secuencia sintética de tokens; ihengine usa el",
        "  prompt tokenizado y lo cicla hasta la longitud exacta. La comparación es de",
        "  throughput con las mismas longitudes, no de los mismos ids.",
        "- La afinidad `physical` fija el proceso a un CPU lógico por núcleo físico.",
        "- Este documento es una línea base: no promueve ningún kernel ni cambia",
        "  valores por defecto. La promoción exige el protocolo de la sección 4 del SDD.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--pp", type=int, required=True)
    parser.add_argument("--tg", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--threads", required=True)
    parser.add_argument("--physical-cpus", required=True)
    parser.add_argument("--affinity-threads", type=int, required=True)
    args = parser.parse_args()

    out = Path(args.out)
    engine_rows = [load_engine(path) for path in sorted((out / "ihengine").glob("*.json"))]
    llama_rows = [
        load_llama(path, args.pp, args.tg) for path in sorted((out / "llama").glob("*.json"))
    ]
    engine_aggregate = aggregate(engine_rows)
    llama_aggregate = aggregate(llama_rows)

    models: dict[str, dict] = {}
    for row in engine_aggregate:
        name = Path(row["model_path"]).stem if row["model_path"] else row["tag"]
        models.setdefault(
            name,
            {"name": name, "path": row["model_path"], "sha256": row["model_sha256"], "engine": []},
        )
        models[name]["engine"].append(row)
    for model in models.values():
        model["engine"].sort(key=lambda row: (row["threads_tag"], row["affinity"] or ""))

    comparison = []
    for row in engine_aggregate:
        candidate = next(
            (
                other
                for other in llama_aggregate
                if other["threads_tag"] == row["threads_tag"]
                and other["affinity"] == row["affinity"]
                and other["model_path"] == row["model_path"]
            ),
            None,
        )
        if candidate is None:
            continue
        engine_ts = row["decode_tokens_s"]["median"]
        llama_ts = candidate["decode_tokens_s"]["median"]
        comparison.append(
            {
                "model": Path(row["model_path"]).stem,
                "threads": row["threads_tag"],
                "affinity": row["affinity"],
                "engine_decode_tokens_s": engine_ts,
                "llama_decode_tokens_s": llama_ts,
                "decode_ratio": (engine_ts / llama_ts) if engine_ts and llama_ts else None,
                "engine_prefill_tokens_s": row["prefill_tokens_s"]["median"],
                "llama_prefill_tokens_s": candidate["prefill_tokens_s"]["median"],
            }
        )

    first = engine_rows[0] if engine_rows else {}
    first_llama = llama_rows[0] if llama_rows else {}
    loads = [
        (row.get("load_average_start") or {}).get("1m")
        for row in engine_rows
        if (row.get("load_average_start") or {}).get("1m") is not None
    ]
    report = {
        "schema_version": "intelhd-baseline/1",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "pp": args.pp,
            "tg": args.tg,
            "context": args.pp + args.tg,
            "rounds": args.rounds,
            "threads": [int(value) for value in args.threads.split()],
            "physical_cpus": args.physical_cpus,
            "affinity_threads": args.affinity_threads,
        },
        "host": {
            "cpu": first_llama.get("cpu_info"),
            "physical_cores": None,
            "logical_cpus": None,
            "max_mhz": None,
            "governor": None,
            "distribution": None,
            "kernel_release": None,
            "binary_sha256": first.get("binary_sha256"),
            "source_sha256": first.get("source_sha256"),
            "build_timestamp": first.get("build_timestamp"),
            "load_1m_min": min(loads) if loads else None,
            "load_1m_max": max(loads) if loads else None,
            "load_note": "load average includes the benchmark's own runnable OpenMP "
                         "threads; the minimum observed is the closest estimate of "
                         "external load",
        },
        "models": list(models.values()),
        "comparison": comparison,
        "llama": {
            "build_commit": first_llama.get("build_commit"),
            "build_number": first_llama.get("build_number"),
            "rows": llama_rows,
            "aggregate": llama_aggregate,
        },
        "engine_rows": engine_rows,
        "engine_aggregate": engine_aggregate,
    }

    # Complete the host block from the first engine evidence, if present.
    engine_files = sorted((out / "ihengine").glob("*.json"))
    if engine_files:
        document = json.loads(engine_files[0].read_text())
        hardware = document.get("provenance", {}).get("hardware", {})
        cpu = hardware.get("cpu", {})
        report["host"].update(
            {
                "cpu": cpu.get("model", report["host"].get("cpu")),
                "physical_cores": cpu.get("physical_cores"),
                "logical_cpus": cpu.get("logical_cpus"),
                "max_mhz": cpu.get("max_mhz"),
                "governor": cpu.get("frequency", {}).get("governor"),
                "distribution": hardware.get("os", {}).get("distribution"),
                "kernel_release": hardware.get("os", {}).get("kernel_release"),
            }
        )

    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "summary.md").write_text(markdown(report) + "\n")
    print(f"summary: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
