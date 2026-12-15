"""Verify neural ranking over MV2 conversations with a real model.

Scenarios:
1. `action=rank` returns one score per document and the semantically relevant
   conversation wins over unrelated ones.
2. Ranking rebuilds the KV cache temporarily without losing the chat state:
   a later turn of the same conversation still reports cached tokens.
3. Invalid ranking requests are reported as JSON errors.
4. A second process reuses the persistent embedding cache without recomputing.
5. Pruning by MV2 conversation id removes stale vectors and forces a recompute.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

DOCUMENTS = [
    "Mi gato se llama Nube y duerme en el sofá.",
    "El motor diésel consume menos combustible en carretera.",
    "Rex es un perro que ladra a los coches.",
    "Ayer compré pan y tomates en el mercado.",
]
IDS = ["conv-a", "conv-b", "conv-c", "conv-d"]
SCOPE = "/tmp/mv2-rank-test"


class Engine:
    def __init__(self, engine, model, backend, home=None):
        self._temp = None
        if home is None:
            self._temp = tempfile.TemporaryDirectory(prefix="genesys-da-rank-")
            home = self._temp.name
        self.home = home
        env = dict(os.environ, GENESYS_HOME=self.home, GENESYS_CPP_MODEL=model,
                   GENESYS_CPP_CONTEXT="512", GENESYS_CPP_MAX_TOKENS="16",
                   GENESYS_INFERENCE_BACKEND=backend, IH_CPU_THREADS="4")
        self.process = subprocess.Popen(
            [engine], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1)
        self.ready = self.receive("ready")

    def receive(self, kind, allow_error=False):
        for line in self.process.stdout:
            event = json.loads(line)
            if event["type"] == "error" and not allow_error:
                raise RuntimeError(event["text"])
            if event["type"] == kind:
                return event
        raise RuntimeError("Motor terminado")

    def chat(self, text, history, conversation):
        request = dict(action="chat", stream=False, text=text, history=history,
                       conversation=conversation)
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        return self.receive("answer")

    def rank(self, query, documents, ids=None, scope=None, prune=False):
        request = dict(action="rank", query=query, documents=documents)
        if ids is not None:
            request["document_ids"] = ids
        if scope is not None:
            request["scope"] = scope
            request["prune"] = prune
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        return self.receive("rank")

    def rank_error(self, request):
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        return self.receive("error", allow_error=True)

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"action":"quit"}\n')
            self.process.stdin.flush()
        self.process.wait(timeout=30)
        if self._temp is not None:
            self._temp.cleanup()


def turn(question, answer):
    return [dict(role="user", text=question), dict(role="assistant", text=answer)]


def verify(engine, model, backend):
    home = tempfile.mkdtemp(prefix="genesys-da-rank-cache-")
    warm = Engine(engine, model, backend, home)
    try:
        ranked = warm.rank("¿Cómo se llama mi mascota que maúlla?", DOCUMENTS,
                           IDS, SCOPE, True)
        scores = ranked.get("scores", [])
        first_rank_seconds = ranked.get("rank_seconds", 0.0)
        if len(scores) != len(DOCUMENTS):
            raise RuntimeError(f"Se esperaban {len(DOCUMENTS)} puntuaciones, hay {len(scores)}")
        if scores[0] != max(scores):
            raise RuntimeError(f"El gato no quedó primero: {scores}")
        if scores[0] <= 0.05:
            raise RuntimeError(f"La relevancia semántica es demasiado baja: {scores}")
        if scores[1] >= scores[0] or scores[2] >= scores[0]:
            raise RuntimeError(f"Los documentos irrelevantes puntúan de más: {scores}")

        first = warm.chat("Hola, soy Ana. Responde solo: entendido.", [], "rank-cache")
        warm.rank("¿De qué color es el cielo?", ["El cielo es azul.", "El mar es verde."])
        second = warm.chat("Escribe una frase breve sobre el mar.",
                           turn("Hola, soy Ana. Responde solo: entendido.", first["text"]),
                           "rank-cache")
        if second["cached_tokens"] <= 0:
            raise RuntimeError("El ranking perdió el estado de la conversación")

        missing = warm.rank_error(dict(action="rank", query="gato"))
        if not missing.get("text"):
            raise RuntimeError("El error de ranking llegó vacío")
    finally:
        warm.close()

    cached = Engine(engine, model, backend, home)
    try:
        repeated = cached.rank("¿Cómo se llama mi mascota que maúlla?", DOCUMENTS,
                               IDS, SCOPE, True)
        if repeated["scores"] != scores:
            raise RuntimeError("El índice persistente devolvió otras puntuaciones")
        if repeated.get("cache_misses", -1) != 0:
            raise RuntimeError("El índice persistente recalculó documentos")
        if repeated.get("cache_hits", 0) != len(DOCUMENTS) + 1:
            raise RuntimeError(
                f"El índice persistente solo reutilizó {repeated.get('cache_hits', 0)} vectores")
        if os.environ.get("GENESYS_EMBEDDING_MODEL") and not warm.ready.get("embedding_model"):
            raise RuntimeError("El modelo de embeddings dedicado no se cargó")
        if repeated.get("rank_seconds", 0.0) >= first_rank_seconds:
            raise RuntimeError(
                f"El índice persistente no fue más rápido: {repeated.get('rank_seconds')} >= {first_rank_seconds}")
        pruned = cached.rank("¿Qué animal ladra?", DOCUMENTS[:2], IDS[:2],
                             SCOPE, True)
        if pruned.get("cache_pruned", 0) < 2:
            raise RuntimeError(
                f"La poda no retiró las conversaciones ausentes: {pruned.get('cache_pruned', 0)}")
        recomputed = cached.rank("¿Cómo se llama mi mascota que maúlla?", [DOCUMENTS[3]], [IDS[3]], SCOPE, True)
        if recomputed.get("cache_misses", 0) != 1:
            raise RuntimeError("La conversación podada no se recalculó")
    finally:
        cached.close()
        import shutil
        shutil.rmtree(home, ignore_errors=True)

    print(json.dumps(dict(
        status="ok", backend=backend, model=Path(model).name,
        embedding_model=warm.ready.get("embedding_model"),
        scores=scores, cached_after_rank=second["cached_tokens"],
        persistent_hits=repeated["cache_hits"],
        pruned=pruned["cache_pruned"],
        recomputed_after_prune=recomputed["cache_misses"],
        first_rank_seconds=round(first_rank_seconds, 4),
        cached_rank_seconds=round(repeated["rank_seconds"], 6),
        answer=second["text"]), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="cpu")
    args = parser.parse_args()
    model = args.model or os.environ.get("GENESYS_TEST_MODEL")
    if not model:
        print("ranking MV2: se omite, configura GENESYS_TEST_MODEL o pasa un GGUF")
        sys.exit(0)
    try:
        verify(str(Path(args.engine).resolve()), str(Path(model).resolve()),
               args.backend)
    except RuntimeError as failure:
        print(f"ranking MV2: {failure}", file=sys.stderr)
        sys.exit(1)
