#!/usr/bin/env python3
"""Independent NumPy references for the intelHD kernel gates.

Laboratory-only tool: it never runs in the engine's critical path and the
engine does not import it. The point is to have an implementation that is
independent from the C++/OpenCL code (and from gguf-py) when a Q4_K/Q6_K kernel
fails or looks suspicious.

Examples:
  ../.venv/bin/python tools/reference/numpy_reference.py --check-fixtures
  ../.venv/bin/python tools/reference/numpy_reference.py \
      --model ../workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
      --tensor blk.0.ffn_gate.weight --rows 32 \
      --compare /tmp/opencode/matvec-q4k.raw --tolerance 5e-3
"""

from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

QK_K = 256
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    12: ("Q4_K", QK_K, 144),
    14: ("Q6_K", QK_K, 210),
}


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: Tuple[int, ...]
    type_id: int
    offset: int
    absolute_offset: int
    nbytes: int

    @property
    def type_name(self) -> str:
        return GGML_TYPES[self.type_id][0]


class GGUFReader:
    """Minimal GGUF v2/v3 reader: only scalar metadata and tensor descriptors."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.metadata: Dict[str, object] = {}
        self.tensors: Dict[str, Tensor] = {}
        self.alignment = 32
        self.data_offset = 0
        self._parse()

    def _parse(self) -> None:
        with self.path.open("rb") as fh:
            magic = fh.read(4)
            if magic != b"GGUF":
                raise ValueError(f"{self.path}: not a GGUF file")
            version, = struct.unpack("<I", fh.read(4))
            if version not in (2, 3):
                raise ValueError(f"unsupported GGUF version {version}")
            tensor_count, kv_count = struct.unpack("<QQ", fh.read(16))

            for _ in range(kv_count):
                key = self._string(fh)
                value_type, = struct.unpack("<I", fh.read(4))
                value = self._value(fh, value_type)
                if value is not None:
                    self.metadata[key] = value
            raw = []
            for _ in range(tensor_count):
                name = self._string(fh)
                n_dims, = struct.unpack("<I", fh.read(4))
                dims = struct.unpack(f"<{n_dims}Q", fh.read(8 * n_dims))
                type_id, = struct.unpack("<I", fh.read(4))
                offset, = struct.unpack("<Q", fh.read(8))
                raw.append((name, dims, type_id, offset))
            self.alignment = int(self.metadata.get("general.alignment", 32))
            header_end = fh.tell()
            self.data_offset = (header_end + self.alignment - 1) // self.alignment * self.alignment
            for name, dims, type_id, offset in raw:
                if type_id not in GGML_TYPES:
                    raise ValueError(f"tensor {name}: unsupported type id {type_id}")
                _name, block, type_size = GGML_TYPES[type_id]
                if dims[0] % block:
                    raise ValueError(f"tensor {name}: ne0 is not a multiple of {block}")
                nbytes = (dims[0] // block) * type_size
                for dim in dims[1:]:
                    nbytes *= dim
                absolute = self.data_offset + offset
                self.tensors[name] = Tensor(name, dims, type_id, offset, absolute, nbytes)

    @staticmethod
    def _string(fh) -> str:
        length, = struct.unpack("<Q", fh.read(8))
        return fh.read(length).decode("utf-8", errors="replace")

    def _value(self, fh, value_type: int):
        scalar = {
            0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
            6: "<f", 10: "<Q", 11: "<q", 12: "<d",
        }
        if value_type in scalar:
            return struct.unpack(scalar[value_type], fh.read(struct.calcsize(scalar[value_type])))[0]
        if value_type == 7:
            return struct.unpack("<?", fh.read(1))[0]
        if value_type == 8:
            return self._string(fh)
        if value_type == 9:
            item_type, = struct.unpack("<I", fh.read(4))
            length, = struct.unpack("<Q", fh.read(8))
            for _ in range(length):
                self._value(fh, item_type)
            return None
        raise ValueError(f"unknown metadata value type {value_type}")

    def tensor_bytes(self, name: str) -> bytes:
        tensor = self.tensors[name]
        with self.path.open("rb") as fh:
            fh.seek(tensor.absolute_offset)
            data = fh.read(tensor.nbytes)
        if len(data) != tensor.nbytes:
            raise ValueError(f"short read for {name}")
        return data


def _f16(block: np.ndarray) -> np.ndarray:
    return block.view("<f2").astype(np.float32).reshape(block.shape[0])


def dequant_q4_k(data: bytes) -> np.ndarray:
    """GGML Q4_K block (144 bytes, 256 values)."""
    blocks = np.frombuffer(data, dtype=np.uint8).reshape(-1, 144)
    d = _f16(blocks[:, 0:2])
    dmin = _f16(blocks[:, 2:4])
    scales = blocks[:, 4:16].reshape(-1, 3, 4)
    low = scales[:, 0, :]
    mid = scales[:, 1, :]
    high = scales[:, 2, :]
    sc = np.concatenate([low & 0x3F, (high & 0x0F) | ((low >> 2) & 0x30)], axis=1)
    mn = np.concatenate([mid & 0x3F, (high >> 4) | ((mid >> 2) & 0x30)], axis=1)
    qs = blocks[:, 16:144].reshape(-1, 4, 32)
    values = []
    for sub in range(8):
        group = qs[:, sub // 2, :]
        q = (group >> 4) if (sub & 1) else (group & 0x0F)
        values.append(d[:, None] * sc[:, sub, None] * q - dmin[:, None] * mn[:, sub, None])
    return np.stack(values, axis=1).reshape(-1, 256).astype(np.float32)


def dequant_q6_k(data: bytes) -> np.ndarray:
    """GGML Q6_K block (210 bytes, 256 values)."""
    blocks = np.frombuffer(data, dtype=np.uint8).reshape(-1, 210)
    ql = blocks[:, 0:128]
    qh = blocks[:, 128:192]
    scales = blocks[:, 192:208].view(np.int8).astype(np.float32)
    d = _f16(blocks[:, 208:210])
    out = np.empty((blocks.shape[0], 256), dtype=np.float32)
    for sub in range(8):
        within = np.arange(32)
        ql_index = (sub >> 2) * 64 + (sub & 1) * 32 + within
        low = ((ql[:, ql_index] >> 4) if (sub & 2) else (ql[:, ql_index] & 0x0F)).astype(np.int32)
        qh_index = (sub >> 2) * 32 + within
        high = (qh[:, qh_index] >> ((sub & 3) * 2)) & 0x03
        value = (low | (high << 4)) - 32
        for group in range(2):
            start = sub * 32 + group * 16
            out[:, start:start + 16] = (d[:, None] * scales[:, start // 16, None] *
                                        value[:, group * 16:(group + 1) * 16])
    return out


def dequantize(data: bytes, type_name: str) -> np.ndarray:
    if type_name == "F32":
        return np.frombuffer(data, dtype="<f4").astype(np.float32)
    if type_name == "F16":
        return np.frombuffer(data, dtype="<f2").astype(np.float32)
    if type_name == "Q4_K":
        return dequant_q4_k(data).reshape(-1)
    if type_name == "Q6_K":
        return dequant_q6_k(data).reshape(-1)
    raise ValueError(f"no NumPy reference for {type_name}")


def matvec(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Reference y = W x with float64 accumulation over float32 weights."""
    return (matrix.astype(np.float64) @ vector.astype(np.float64)).astype(np.float32)


def rms_norm(x: np.ndarray, weight: np.ndarray, epsilon: float) -> np.ndarray:
    variance = np.mean(np.square(x, dtype=np.float32), axis=-1, keepdims=True)
    return (x / np.sqrt(variance + epsilon)) * weight


def rope_adjacent(x: np.ndarray, positions: np.ndarray, n_rot: int, freq_base: float,
                  factors: Optional[np.ndarray] = None) -> np.ndarray:
    """x shape (tokens, heads, head_dim); adjacent-pair RoPE."""
    pairs = n_rot // 2
    exponent = -2.0 * np.arange(pairs, dtype=np.float32) / n_rot
    angles = positions.astype(np.float32)[:, None] * np.power(np.float32(freq_base), exponent)[None, :]
    if factors is not None:
        angles = angles / factors[:pairs][None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    out = x.copy()
    even = x[:, :, 0:n_rot:2]
    odd = x[:, :, 1:n_rot:2]
    out[:, :, 0:n_rot:2] = even * cos - odd * sin
    out[:, :, 1:n_rot:2] = even * sin + odd * cos
    return out


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / np.sum(exponential, axis=-1, keepdims=True)


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True) -> np.ndarray:
    """q (tokens, heads, dim), k/v (tokens, kv_heads, dim); GQA is explicit."""
    scores = np.einsum("thd,shd->hts", q.astype(np.float64), k.astype(np.float64))
    scores *= 1.0 / np.sqrt(q.shape[-1])
    if causal:
        mask = np.triu(np.ones((q.shape[0], k.shape[0]), dtype=bool), k=1)
        scores = np.where(mask[None, :, :], -np.inf, scores)
    probabilities = softmax(scores)
    return np.einsum("hts,shd->thd", probabilities, v.astype(np.float64)).astype(np.float32)


def cpp_random_vector(rows: int, cols: int) -> np.ndarray:
    """Same deterministic LCG as `ihengine matvec`."""
    state = (4242 + rows + cols) & 0xFFFFFFFFFFFFFFFF
    values = np.empty(cols, dtype=np.float32)
    for index in range(cols):
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        values[index] = float((int(state >> 33) % 2001) - 1000) / 1000.0
    return values


def check_fixtures(engine_dir: Path) -> int:
    failures = 0
    for tag, type_name in (("q4k", "Q4_K"), ("q6k", "Q6_K")):
        block = (engine_dir / "tests" / "fixtures" / f"dequant_{tag}_block.bin").read_bytes()
        expected = np.frombuffer(
            (engine_dir / "tests" / "fixtures" / f"dequant_{tag}_expected.bin").read_bytes(),
            dtype="<f4")
        actual = dequantize(block, type_name)
        maximum = float(np.max(np.abs(actual - expected)))
        print(f"{type_name}: max_abs={maximum:.3e}")
        if maximum > 1e-5:
            failures += 1
    expected_tokens = (engine_dir / "tests" / "fixtures" / "tokenizer_reference.bin")
    if expected_tokens.exists():
        print("tokenizer fixture present (not implemented in this NumPy tool)")
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-dir", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--check-fixtures", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--tensor")
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--tolerance", type=float, default=5e-3)
    parser.add_argument("--compare", help="raw float32 output from `ihengine matvec --raw-output`")
    parser.add_argument("--out", help="write the NumPy float32 output")
    args = parser.parse_args()

    engine_dir = Path(args.engine_dir)
    if args.check_fixtures:
        return check_fixtures(engine_dir)
    if not args.model or not args.tensor:
        parser.error("--model and --tensor are required unless --check-fixtures is used")

    reader = GGUFReader(args.model)
    tensor = reader.tensors[args.tensor]
    cols = int(tensor.shape[0])
    rows = min(args.rows, int(tensor.shape[1]) if len(tensor.shape) > 1 else 1)
    row_bytes = tensor.nbytes // int(tensor.shape[1])
    data = reader.tensor_bytes(tensor.name)[: row_bytes * rows]
    weights = dequantize(data, tensor.type_name).reshape(rows, cols)
    vector = cpp_random_vector(rows, cols)
    expected = matvec(weights, vector)
    print(f"tensor: {tensor.name} ({tensor.type_name}) shape {rows}x{cols}")
    print(f"reference checksum: {float(np.sum(expected, dtype=np.float64)):.9f}")

    if args.out:
        Path(args.out).write_bytes(expected.astype("<f4").tobytes())
    if args.compare:
        raw = np.frombuffer(Path(args.compare).read_bytes(), dtype="<f4")
        if raw.size != rows:
            print(f"raw output has {raw.size} values, expected {rows}", file=sys.stderr)
            return 2
        diff = np.abs(raw.astype(np.float64) - expected.astype(np.float64))
        maximum = float(np.max(diff))
        mean = float(np.mean(diff))
        print(f"compare: max_abs={maximum:.3e} mean_abs={mean:.3e} tolerance={args.tolerance:.1e}")
        return 0 if maximum <= args.tolerance else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
