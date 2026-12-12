#!/usr/bin/env python3
"""Independent NumPy forward pass and logits comparison.

Laboratory-only oracle for the native engine. It reads the GGUF with the
minimal reader in ``numpy_reference.py`` and runs a full float32 forward pass
for a fixed token sequence. It supports the ``llama``, ``qwen2`` and
``qwen3`` architectures (NeoX RoPE for Qwen, optional Q/K/V biases, QK-norm
and tied ``token_embd.weight`` output). It does not import the C++
engine or gguf-py and never runs in the engine's critical path.

Typical use (the engine must have been run with ``--logits-output``):

  ../.venv/bin/python tools/reference/numpy_forward.py \
      --model ../workspace/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
      --tokens 128000,791,4062,14198 \
      --engine-logits /tmp/opencode/eng.logits.bin \
      --output /tmp/opencode/engine-vs-numpy.json

The output is a JSON summary: top-1 agreement, max/mean absolute error and the
mean KL divergence over the prompt rows present in both files.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from numpy_reference import GGUFReader, dequantize, rms_norm, rope_adjacent, softmax  # noqa: E402


def _f32(reader: GGUFReader, name: str) -> np.ndarray:
    return np.frombuffer(reader.tensor_bytes(name), dtype="<f4").copy()


def _matrix(reader: GGUFReader, name: str) -> np.ndarray:
    tensor = reader.tensors[name]
    ne0, ne1 = tensor.shape
    return dequantize(reader.tensor_bytes(name), tensor.type_name).reshape(ne1, ne0)


def _embedding_row(reader: GGUFReader, token: int) -> np.ndarray:
    tensor = reader.tensors["token_embd.weight"]
    row_bytes = tensor.nbytes // tensor.shape[1]
    data = reader.tensor_bytes("token_embd.weight")
    return dequantize(data[token * row_bytes : (token + 1) * row_bytes], tensor.type_name)


def rope_neox(x: np.ndarray, positions: np.ndarray, n_rot: int,
              freq_base: float) -> np.ndarray:
    """NeoX/Qwen RoPE: rotate the first half against the second half."""
    half = n_rot // 2
    exponent = -2.0 * np.arange(half, dtype=np.float32) / n_rot
    angles = positions.astype(np.float32)[:, None] * np.power(
        np.float32(freq_base), exponent)[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    out = x.copy()
    first = x[:, :, :half]
    second = x[:, :, half:n_rot]
    out[:, :, :half] = first * cos - second * sin
    out[:, :, half:n_rot] = second * cos + first * sin
    return out


def _optional_tensor(reader: GGUFReader, name: str) -> Optional[np.ndarray]:
    if name not in reader.tensors:
        return None
    return _f32(reader, name)


def forward_logits(model: str, tokens: List[int]) -> np.ndarray:
    reader = GGUFReader(model)
    arch = str(reader.metadata.get("general.architecture", "llama"))
    meta = f"{arch}."
    eps = float(reader.metadata[meta + "attention.layer_norm_rms_epsilon"])
    base = float(reader.metadata[meta + "rope.freq_base"])
    n_heads = int(reader.metadata[meta + "attention.head_count"])
    n_kv = int(reader.metadata[meta + "attention.head_count_kv"])
    n_embd = int(reader.metadata[meta + "embedding_length"])
    blocks = int(reader.metadata[meta + "block_count"])
    head_dim = int(reader.metadata.get(meta + "attention.key_length",
                                       n_embd // n_heads))
    n_rot = int(reader.metadata.get(meta + "rope.dimension_count", head_dim))
    group = n_heads // n_kv
    factors = _optional_tensor(reader, "rope_freqs.weight")
    neox = arch in ("qwen2", "qwen3")
    no_rope_step = 4 if arch == "smollm3" else 0

    def rotate(values: np.ndarray) -> np.ndarray:
        if neox:
            return rope_neox(values, positions, n_rot, base)
        return rope_adjacent(values, positions, n_rot, base, factors)

    count = len(tokens)
    x = np.stack([_embedding_row(reader, token) for token in tokens]).astype(np.float32)
    positions = np.arange(count, dtype=np.int64)
    mask = np.triu(np.ones((count, count), dtype=bool), k=1)

    def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        kg = np.repeat(k, group, axis=1)
        vg = np.repeat(v, group, axis=1)
        scores = np.einsum("thd,shd->hts", q.astype(np.float64), kg.astype(np.float64))
        scores /= np.sqrt(head_dim)
        scores = np.where(mask[None, :, :], -np.inf, scores)
        probabilities = softmax(scores)
        return np.einsum("hts,shd->thd", probabilities, vg.astype(np.float64)).astype(np.float32)

    def linear(norm: np.ndarray, name: str, rows: int,
               bias: Optional[np.ndarray]) -> np.ndarray:
        values = (norm @ _matrix(reader, name).T).astype(np.float32)
        if bias is not None:
            values = values + bias
        return values.reshape(count, rows, head_dim)

    for layer in range(blocks):
        prefix = f"blk.{layer}."
        norm = rms_norm(x, _f32(reader, prefix + "attn_norm.weight"), eps)
        q = linear(norm, prefix + "attn_q.weight", n_heads,
                   _optional_tensor(reader, prefix + "attn_q.bias"))
        k = linear(norm, prefix + "attn_k.weight", n_kv,
                   _optional_tensor(reader, prefix + "attn_k.bias"))
        v = linear(norm, prefix + "attn_v.weight", n_kv,
                   _optional_tensor(reader, prefix + "attn_v.bias"))
        q_norm = _optional_tensor(reader, prefix + "attn_q_norm.weight")
        k_norm = _optional_tensor(reader, prefix + "attn_k_norm.weight")
        if q_norm is not None:
            q = rms_norm(q, q_norm, eps)
        if k_norm is not None:
            k = rms_norm(k, k_norm, eps)
        if no_rope_step == 0 or (layer + 1) % no_rope_step != 0:
            q = rotate(q)
            k = rotate(k)
        attn = attention(q, k, v).reshape(count, n_heads * head_dim)
        x = x + (attn @ _matrix(reader, prefix + "attn_output.weight").T).astype(np.float32)

        norm = rms_norm(x, _f32(reader, prefix + "ffn_norm.weight"), eps)
        gate = (norm @ _matrix(reader, prefix + "ffn_gate.weight").T).astype(np.float32)
        up = (norm @ _matrix(reader, prefix + "ffn_up.weight").T).astype(np.float32)
        activated = (gate / (1.0 + np.exp(-gate)) * up).astype(np.float32)
        x = x + (activated @ _matrix(reader, prefix + "ffn_down.weight").T).astype(np.float32)

    norm = rms_norm(x, _f32(reader, "output_norm.weight"), eps)
    output_name = "output.weight" if "output.weight" in reader.tensors else "token_embd.weight"
    return (norm @ _matrix(reader, output_name).T).astype(np.float32)


def read_llama_logits(path: str) -> np.ndarray:
    data = Path(path).read_bytes()
    if data[:8] != b"_IHLOG1_":
        raise ValueError("not a llama.cpp reference logits file")
    vocab, rows = struct.unpack_from("<ii", data, 8)
    return np.frombuffer(data, dtype="<f4", count=rows * vocab, offset=16).reshape(
        rows, vocab)


def read_engine_logits(path: str) -> Tuple[np.ndarray, int, int]:
    data = Path(path).read_bytes()
    if data[:8] != b"_IHENGR1":
        raise ValueError("not an ihengine --logits-output file")
    vocab, prompt_rows, steps = struct.unpack_from("<iii", data, 8)
    offset = 20
    prompt = np.frombuffer(data, dtype="<f4", count=prompt_rows * vocab, offset=offset)
    return prompt.reshape(prompt_rows, vocab), vocab, steps


def softmax_rows(values: np.ndarray) -> np.ndarray:
    shifted = values.astype(np.float64) - values.max(axis=1, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / exponential.sum(axis=1, keepdims=True)


def compare(engine: np.ndarray, reference: np.ndarray) -> dict:
    rows = min(len(engine), len(reference))
    engine = engine[:rows]
    reference = reference[:rows]
    difference = np.abs(engine.astype(np.float64) - reference.astype(np.float64))
    top1_engine = np.argmax(engine, axis=1)
    top1_reference = np.argmax(reference, axis=1)
    engine_probs = softmax_rows(engine)
    reference_probs = softmax_rows(reference)
    kl = np.sum(engine_probs * np.log((engine_probs + 1e-30) / (reference_probs + 1e-30)), axis=1)
    per_row = []
    for row in range(rows):
        per_row.append(
            {
                "row": row,
                "engine_top1": int(top1_engine[row]),
                "reference_top1": int(top1_reference[row]),
                "top1_match": bool(top1_engine[row] == top1_reference[row]),
                "max_abs": float(difference[row].max()),
                "mean_abs": float(difference[row].mean()),
                "kl": float(kl[row]),
            }
        )
    return {
        "rows": rows,
        "top1_matches": int(np.sum(top1_engine == top1_reference)),
        "top1_rate": float(np.mean(top1_engine == top1_reference)),
        "max_abs": float(difference.max()),
        "mean_abs": float(difference.mean()),
        "mean_kl": float(kl.mean()),
        "per_row": per_row,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokens", required=True, help="comma-separated token ids")
    parser.add_argument("--engine-logits", required=True, help="ihengine --logits-output file")
    parser.add_argument("--llama-logits", help="optional llama.cpp reference logits file")
    parser.add_argument("--save-reference", help="write the NumPy logits as a .npy file")
    parser.add_argument("--output")
    args = parser.parse_args()

    tokens = [int(value) for value in args.tokens.split(",") if value.strip()]
    if not tokens:
        parser.error("--tokens is empty")
    started = time.time()
    reference = forward_logits(args.model, tokens)
    engine, vocab, steps = read_engine_logits(args.engine_logits)
    summary = compare(engine, reference)
    summary.update(
        {
            "helper": "numpy_forward",
            "model": args.model,
            "tokens": tokens,
            "vocab": vocab,
            "engine_steps": steps,
            "seconds": round(time.time() - started, 3),
            "note": (
                "Independent float32 NumPy forward pass; laboratory-only oracle. "
                "The engine and this oracle are independent of llama.cpp's "
                "quantized first-row path."
            ),
        }
    )
    if args.save_reference:
        np.save(args.save_reference, reference)
    if args.llama_logits:
        llama = read_llama_logits(args.llama_logits)[: len(reference)]
        summary["numpy_vs_llama"] = compare(llama, reference)
    text = json.dumps(summary, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if summary["top1_rate"] == 1.0 and summary["max_abs"] <= 1e-2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
