"""Time four actual chat generations in one process. Emit JSONL, never chat text."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


QUESTIONS = (
    "¿Por qué flota un barco de acero?",
    "¿Cómo se aplica esa idea a un submarino?",
    "¿Qué ocurre si entra agua en sus tanques?",
    "¿Cómo consigue volver a la superficie?",
)


def visible(text):
    # Match the Qt streaming view and its persisted history (without reasoning).
    stripped = text.strip()
    if "<think>".startswith(stripped):
        return ""
    if stripped.startswith("<think>"):
        return stripped.partition("</think>")[2].strip()
    return stripped


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def receive(proc, kind, start, timeout):
    def timed_out(*_):
        raise TimeoutError(f"El motor no emitió {kind} en {timeout} segundos")

    previous = signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(timeout)
    try:
        return read_until(proc, kind, start)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def read_until(proc, kind, start):
    first = None
    partial = ""
    for line in proc.stdout:
        event = json.loads(line)
        if event["type"] == "error":
            raise RuntimeError(event["text"])
        if event["type"] == "delta" and first is None:
            partial += event["text"]
            if visible(partial):
                first = time.monotonic() - start
        if event["type"] == kind:
            return event, first, time.monotonic() - start
    raise RuntimeError(f"El motor terminó antes de {kind}")


def measure(args, home, reference=None):
    messages = []
    answers = []
    if args.conversation:
        messages = json.loads(args.conversation.read_text())["messages"]
        needed = args.turns * 2 - 1
        if len(messages) < needed or any(m["role"] != ("user" if i % 2 == 0 else "assistant")
                                         for i, m in enumerate(messages[:needed])):
            raise ValueError("Se necesitan preguntas consecutivas con sus respuestas previas")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GENESYS_", "IH_", "ATEN_"))}
    env.update(GENESYS_HOME=home, GENESYS_CPP_MODEL=str(args.model),
               GENESYS_CPP_CONTEXT="2048", GENESYS_CPP_MAX_TOKENS="256",
               GENESYS_INFERENCE_BACKEND=args.backend, IH_CPU_THREADS="4",
               ATEN_THREADS="4", ATEN_N_BATCH="256")
    if args.index_dir:
        if not (args.index_dir / "knowledge_index.jsonl").is_file():
            raise ValueError("Falta knowledge_index.jsonl")
        env["GENESYS_CPP_INDEX_DIR"] = str(args.index_dir)
    for item in args.env:
        key, separator, value = item.partition("=")
        if not separator or not key:
            raise ValueError("--env requiere KEY=VALUE")
        env[key] = value
    meta = dict(engine_sha256=digest(args.engine), model_sha256=digest(args.model),
                backend=args.backend, indexed=bool(args.index_dir),
                fixed_history=bool(messages), max_tokens=256, batch=256)
    if args.label:
        meta["label"] = args.label
    if args.env:
        meta["env"] = list(args.env)
    start = time.monotonic()
    with subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=env, encoding="utf-8", bufsize=1) as proc:
        try:
            ready, _, load = receive(proc, "ready", start, args.timeout)
            print(json.dumps(dict(**meta, load_s=load, ready=ready)), flush=True)
            if (ready.get("backend"), ready.get("n_ctx")) != (args.backend, 2048):
                raise RuntimeError("El backend o el contexto no coincide con el perfil")
            if args.backend == "cpu" and ready.get("threads") != 4:
                raise RuntimeError("El número de hilos no coincide con el perfil")
            history = []
            memory = {}
            failures = []
            for i in range(args.turns):
                if messages:
                    question = messages[2 * i]["text"]
                    history = [{key: m[key] for key in ("role", "text", "timestamp") if key in m}
                               for m in messages[:2 * i] if m.get("text")]
                else:
                    question = QUESTIONS[i]
                request = dict(action="chat", stream=True, conversation="benchmark",
                               history=history, text=question, memory=memory)
                line = json.dumps(request) + "\n"
                start = time.monotonic()
                proc.stdin.write(line)
                proc.stdin.flush()
                result, first, wall = receive(proc, "answer", start, args.timeout)
                answer = visible(result["text"])
                metrics = {k: result[k] for k in ("prompt_tokens", "cached_tokens",
                           "generated_tokens", "prefill_seconds", "generation_seconds",
                           "finish_reason", "knowledge_bytes") if k in result}
                metrics["answer_sha256"] = hashlib.sha256(answer.encode("utf-8")).hexdigest()
                valid = bool(answer and first is not None and result["generated_tokens"] > 0
                             and not result.get("cancelled") and not result.get("source"))
                answers.append(result["text"])
                if reference is not None:
                    metrics["same_output_without_index"] = reference[i] == answers[-1]
                print(json.dumps(dict(turn=i + 1, first_visible_s=first, wall_s=wall,
                                      generated_visible=valid, **metrics)), flush=True)
                if not valid:
                    failures.append(i + 1)
                    if not messages:
                        break
                memory = result.get("memory", {})
                history.extend([dict(role="user", text=question),
                                dict(role="assistant", text=answer)])
            proc.stdin.write('{"action":"quit"}\n')
            proc.stdin.flush()
            if proc.wait(timeout=30):
                raise RuntimeError("Error al cerrar el motor")
            if failures:
                raise RuntimeError(f"Turnos sin generación visible válida: {failures}")
            if reference is not None and reference != answers:
                raise RuntimeError("La salida difiere del control sin documentos")
        finally:
            if proc.poll() is None:
                proc.kill()
    return answers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--conversation", type=Path, help="Historial Qt fijo para cada pregunta")
    parser.add_argument("--index-dir", type=Path, help="Directorio del índice de Genesys Desktop Agent")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="cpu",
                        help="Backend del perfil de medida")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                        help="Variable de entorno explícita para controlar el motor; repetible")
    parser.add_argument("--label", default="", help="Etiqueta de la ejecución en el JSONL")
    parser.add_argument("--reference-unindexed", type=Path,
                        help="Comparar con otro motor sin índice en consultas sin documentos relevantes")
    parser.add_argument("--turns", type=int, default=4, help="Ampliar la serie con un historial local")
    parser.add_argument("--timeout", type=int, default=1200, help="Máximo de segundos por turno")
    args = parser.parse_args()
    if args.turns < 4 or (args.turns > 4 and not args.conversation) or args.timeout < 1:
        parser.error("Se requieren cuatro turnos o más con historial y un plazo positivo")
    control = None
    if args.reference_unindexed:
        if not (args.conversation and args.index_dir):
            parser.error("Para el control sin índice se necesitan un historial fijo y un índice")
        baseline = argparse.Namespace(**vars(args))
        baseline.engine = args.reference_unindexed
        baseline.index_dir = None
        with tempfile.TemporaryDirectory() as home:
            control = measure(baseline, home)
    with tempfile.TemporaryDirectory() as home:
        measure(args, home, control)
