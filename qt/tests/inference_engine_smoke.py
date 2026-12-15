"""Exercise the packaged Genesys Desktop Agent engine using a tiny, deterministic GGUF v3."""

import argparse
import json
import os
from pathlib import Path
from struct import pack
import subprocess
from tempfile import TemporaryDirectory


def miniature_gguf():
    # One residual layer with zero attention and FFN. Opposite embeddings and
    # a tied output make the next token exactly the last input token.
    uint32, string, array = 4, 8, 9
    f32, q8_0 = 0, 8
    dim = 64

    def text(value):
        data = value.encode()
        return pack("<Q", len(data)) + data

    metadata = {
        "general.architecture": (string, text("llama")),
        "llama.block_count": (uint32, pack("<I", 1)),
        "llama.embedding_length": (uint32, pack("<I", dim)),
        "llama.feed_forward_length": (uint32, pack("<I", dim)),
        "llama.context_length": (uint32, pack("<I", 256)),
        "llama.attention.head_count": (uint32, pack("<I", 1)),
        "tokenizer.ggml.model": (string, text("gpt2")),
        "tokenizer.ggml.pre": (string, text("gpt2")),
        "tokenizer.ggml.tokens": (array, pack("<IQ", string, 2) + text("A") + text("B")),
        "tokenizer.ggml.token_type": (array, pack("<IQII", uint32, 2, 1, 1)),
        "tokenizer.ggml.merges": (array, pack("<IQ", string, 0)),
        "tokenizer.chat_template": (string, text("{{ messages[1]['content'] }}")),
    }

    def row(value):
        return (pack("<e", 1.0) + pack("<b", value) * 32) * (dim // 32)

    tensors = {"token_embd.weight": (q8_0, (dim, 2), row(1) + row(-1))}
    for name in ("output_norm", "blk.0.attn_norm", "blk.0.ffn_norm"):
        tensors[name + ".weight"] = (f32, (dim,), pack("<f", 1.0) * dim)
    for name in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        tensors[f"blk.0.{name}.weight"] = (q8_0, (dim, dim), row(0) * dim)

    header = bytearray(pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, (kind, value) in metadata.items():
        header += text(key) + pack("<I", kind) + value
    data = bytearray()
    for name, (kind, shape, values) in tensors.items():
        header += text(name) + pack("<I", len(shape))
        header += b"".join(pack("<Q", length) for length in shape)
        header += pack("<IQ", kind, len(data))
        data += values
        data += bytes(-len(data) % 32)
    return header + bytes(-len(header) % 32) + data


def verify(engine, backend):
    with TemporaryDirectory(prefix="genesys-da-engine-") as home:
        model = Path(home) / "mini.gguf"
        model.write_bytes(miniature_gguf())
        env = {k: v for k, v in os.environ.items() if not k.startswith(("GENESYS_", "IH_", "ATEN_"))}
        env.update(GENESYS_HOME=home, GENESYS_CPP_MODEL=str(model), IH_CPU_THREADS="1",
                   GENESYS_CPP_MAX_TOKENS="2", GENESYS_INFERENCE_BACKEND=backend)
        requests = [dict(action="chat", stream=True, text=token, history=[]) for token in "AB"]
        requests.append(dict(action="quit"))
        process = subprocess.run(
            [str(Path(engine).resolve())], cwd=home, env=env, timeout=45,
            input="".join(json.dumps(item) + "\n" for item in requests),
            capture_output=True, text=True,
        )
        events = [json.loads(line) for line in process.stdout.splitlines()]
        if process.returncode or any(e["type"] == "error" for e in events):
            raise RuntimeError(f"Engine failed ({process.returncode}): {events} {process.stderr}")
        ready, = [e for e in events if e["type"] == "ready"]
        if ready["inference_engine"] != "inference-engine" or ready["backend"] != backend:
            raise RuntimeError(f"Unexpected engine: {ready}")
        if backend == "opencl_gen9":
            if ready.get("opencl_profiling") is not False:
                raise RuntimeError(f"OpenCL profiling must be off by default: {ready}")
            if ready.get("decode_variant") not in ("sg", "vec", "scalar"):
                raise RuntimeError(f"Missing decode variant: {ready}")
            if ready.get("kv_type") not in ("f32", "f16", "q8_0", "q4_0"):
                raise RuntimeError(f"Missing KV type: {ready}")
            if "moe_intel" not in ready or "moe_reuse" not in ready:
                raise RuntimeError(f"Missing MoE plan: {ready}")
        replies = [e["text"] for e in events if e["type"] == "answer"]
        streamed = "".join(e["text"] for e in events if e["type"] == "delta")
        if replies != ["AA", "BB"] or streamed != "AABB":
            raise RuntimeError(f"Unexpected responses: {events}")
        print(f"genesys-da-inference-engine ({backend}) OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("--backend", choices=("cpu", "opencl_gen9"), default="cpu")
    args = parser.parse_args()
    verify(args.engine, args.backend)
