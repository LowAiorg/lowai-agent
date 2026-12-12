#!/usr/bin/env bash
# QP-01 pilot: per-tensor precision Pareto on SmolLM2-135M from Q8_0.
#
# Why SmolLM2: it is the only high-precision (Q8_0) GGUF registered locally.
# Its n_embd is 576, which is NOT divisible by 256, so K-quants (Q4_K/Q3_K)
# cannot be used for its matrices. The pilot therefore uses block-32 types
# (Q8_0/Q5_0/Q4_0). The plan document records K-quants as requiring a
# high-precision source with ne0 multiple of 256 (the 1B model has one, but no
# Q8_0/F16 1B GGUF is registered yet).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENGINE_DIR="$ROOT/inference engine"
BIN="${BIN:-$ROOT/workspace/builds/llama-upstream/opencl-6d8a8886fa44/bin}"
SOURCE="${SOURCE:-$ROOT/workspace/models/SmolLM2-135M-Instruct-Q8_0.gguf}"
MODEL_DIR="${MODEL_DIR:-$ROOT/workspace/models/quant-pareto}"
OUT="${OUT:-$ROOT/workspace/diagnoses/quant-pareto-20261128}"
CORPUS="${CORPUS:-$ROOT/workspace/corpora/tinyshakespeare.txt}"
CHUNKS="${CHUNKS:-32}"
CTX="${CTX:-512}"
THREADS="${THREADS:-4}"
mkdir -p "$MODEL_DIR" "$OUT"

# label|filename|base type|extra quantize args
VARIANTS=(
  "q8_0|smollm2-q8_0.gguf|Q8_0|"
  "q5_0|smollm2-q5_0.gguf|Q5_0|"
  "q5_0-gateup-q8_0|smollm2-q5_0-gateup-q8_0.gguf|Q5_0|--tensor-type blk\\..*\\.ffn_(gate|up)\\.weight=Q8_0"
  "q4_0|smollm2-q4_0.gguf|Q4_0|"
  "q4_0-gateup-q5_0|smollm2-q4_0-gateup-q5_0.gguf|Q4_0|--tensor-type blk\\..*\\.ffn_(gate|up)\\.weight=Q5_0"
)

for spec in "${VARIANTS[@]}"; do
  IFS='|' read -r label file base extra <<< "$spec"
  path="$MODEL_DIR/$file"
  if [[ "$label" == "q8_0" ]]; then
    path="$SOURCE"
  elif [[ ! -f "$path" ]]; then
    # shellcheck disable=SC2086
    "$BIN/llama-quantize" --allow-requantize $extra "$SOURCE" "$path" "$base" "$THREADS" \
      >"$OUT/quantize-$label.log" 2>&1
  fi
  echo "variant $label -> $path"
done

for spec in "${VARIANTS[@]}"; do
  IFS='|' read -r label file base extra <<< "$spec"
  if [[ "$label" == "q8_0" ]]; then path="$SOURCE"; else path="$MODEL_DIR/$file"; fi
  echo "=== $label ==="
  sha256sum "$path" | awk '{print $1}' > "$OUT/sha-$label.txt"
  stat -c '%s' "$path" > "$OUT/size-$label.txt"

  "$BIN/llama-perplexity" -m "$path" -f "$CORPUS" --chunks "$CHUNKS" \
    -c "$CTX" -b "$CTX" -ub "$CTX" -t "$THREADS" -ngl 0 --ppl-output-type 1 \
    >"$OUT/ppl-$label.log" 2>&1
  sed -n 's/.*Final estimate: PPL = \([0-9.]*\).*/\1/p' "$OUT/ppl-$label.log" | tail -1 \
    >"$OUT/ppl-$label.txt"

  "$BIN/llama-bench" -m "$path" -p 128 -n 32 -t "$THREADS" -ngl 0 -r 3 -o json \
    >"$OUT/bench-$label.json" 2>"$OUT/bench-$label.err"

  "$ENGINE_DIR/build/ihengine" plan --model "$path" --backend cpu --context "$CTX" \
    --json --output "$OUT/plan-$label.json" >/dev/null

  # inspect writes the manifest even when the tokenizer pre 'smollm' is
  # unsupported; the tensor types are still valid evidence.
  "$ENGINE_DIR/build/ihengine" inspect --model "$path" --no-hash --no-tensors \
    --no-metadata-preview --output "$OUT/manifest-$label.json" >/dev/null 2>&1 || true
done

python3 - "$OUT" <<'PY'
import csv, json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
variants = [
    ("q8_0", "Q8_0 source"),
    ("q5_0", "Q5_0 all"),
    ("q5_0-gateup-q8_0", "Q5_0 + gate/up Q8_0"),
    ("q4_0", "Q4_0 all"),
    ("q4_0-gateup-q5_0", "Q4_0 + gate/up Q5_0"),
]
rows = []
for key, label in variants:
    size = int((out / f"size-{key}.txt").read_text())
    sha = (out / f"sha-{key}.txt").read_text().strip()
    ppl = float((out / f"ppl-{key}.txt").read_text().strip())
    bench = json.loads((out / f"bench-{key}.json").read_text())
    pp = next(item for item in bench if item.get("n_prompt") == 128)
    tg = next(item for item in bench if item.get("n_gen") == 32)
    plan = json.loads((out / f"plan-{key}.json").read_text())["plan"]
    manifest = json.loads((out / f"manifest-{key}.json").read_text())
    params = pp["model_n_params"]
    rows.append({
        "variant": key,
        "label": label,
        "path": pp["model_filename"],
        "sha256": sha,
        "file_bytes": size,
        "weights_bytes": plan["memory_estimated"]["weights_bytes"],
        "kv_bytes_per_token_f16": plan["kv_bytes_per_token"],
        "bits_per_weight": plan["memory_estimated"]["weights_bytes"] * 8.0 / params,
        "tensor_types": manifest["model"]["tensor_types"],
        "ppl": ppl,
        "pp128_tokens_s": pp["avg_ts"],
        "tg32_tokens_s": tg["avg_ts"],
        "pp128_seconds": pp["avg_ns"] / 1e9,
        "tg32_seconds": tg["avg_ns"] / 1e9,
    })

# Pareto in (min weights_bytes, min ppl, max tg32_tokens_s). pp128 is recorded
# but not used to define the frontier.
for row in rows:
    row["pareto_3d"] = not any(
        other is not row
        and other["weights_bytes"] <= row["weights_bytes"]
        and other["ppl"] <= row["ppl"]
        and other["tg32_tokens_s"] >= row["tg32_tokens_s"]
        and (other["weights_bytes"] < row["weights_bytes"]
             or other["ppl"] < row["ppl"]
             or other["tg32_tokens_s"] > row["tg32_tokens_s"])
        for other in rows
    )

rows.sort(key=lambda row: row["weights_bytes"])
summary = {
    "schema_version": "intelhd-engine-experiment/1",
    "kind": "quantization_pareto",
    "experiment": "QP-01",
    "classification": "pilot",
    "model_family": "SmolLM2-135M-Instruct",
    "source": "SmolLM2-135M-Instruct-Q8_0.gguf",
    "source_sha256": rows[0]["sha256"] if rows[0]["variant"] == "q8_0" else None,
    "corpus": "workspace/corpora/tinyshakespeare.txt",
    "chunks": 32,
    "context": 512,
    "threads": 4,
    "device": "CPU (llama.cpp), n_gpu_layers=0",
    "note": "SmolLM2 n_embd=576 is not divisible by 256, so K-quants are invalid for this pilot; it uses block-32 Q8_0/Q5_0/Q4_0. The 1B Llama has ne0=2048 but no Q8_0/F16 source is registered yet.",
    "variants": rows,
    "pareto_frontier": [row["variant"] for row in rows if row["pareto_3d"]],
    "limits": [
        "Pilot model is 135M, not the fixed 1B; do not transfer values.",
        "PPL is the llama.cpp CPU control, not the own engine.",
        "Q8_0 source is requantized; this is not a from-F16 quantisation study.",
        "One repetition per PPL run; tok/s is llama-bench -r 3.",
        "No own-engine kernel for Q5_0/Q4_0 yet; this selects candidates only.",
    ],
}
(out / "pareto-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

with (out / "pareto.csv").open("w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["variant", "weights_bytes", "bits_per_weight", "ppl",
                     "pp128_tokens_s", "tg32_tokens_s", "pareto_3d"])
    for row in rows:
        writer.writerow([row["variant"], row["weights_bytes"], f"{row['bits_per_weight']:.4f}",
                         row["ppl"], f"{row['pp128_tokens_s']:.4f}",
                         f"{row['tg32_tokens_s']:.4f}", row["pareto_3d"]])

# Simple dependency-free SVG: bytes/token (x) vs PPL (y), labels include tok/s.
width, height = 900, 560
margin = 80
max_bytes = max(row["weights_bytes"] for row in rows)
min_bytes = min(row["weights_bytes"] for row in rows)
min_ppl = min(row["ppl"] for row in rows)
max_ppl = max(row["ppl"] for row in rows)
def xpos(value):
    return margin + (value - min_bytes) / max(1, max_bytes - min_bytes) * (width - 2 * margin)
def ypos(value):
    return height - margin - (value - min_ppl) / max(1e-9, max_ppl - min_ppl) * (height - 2 * margin)
parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
         '<rect width="100%" height="100%" fill="white"/>',
         f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#333"/>',
         f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#333"/>',
         f'<text x="{width/2}" y="35" text-anchor="middle" font-family="sans-serif" font-size="18">QP-01 SmolLM2-135M: bytes/token vs PPL (labels: tg32 tok/s)</text>',
         f'<text x="{width/2}" y="{height-25}" text-anchor="middle" font-family="sans-serif" font-size="14">weights bytes per token</text>',
         f'<text x="25" y="{height/2}" text-anchor="middle" transform="rotate(-90 25 {height/2})" font-family="sans-serif" font-size="14">PPL</text>']
for row in rows:
    x, y = xpos(row["weights_bytes"]), ypos(row["ppl"])
    color = "#c0392b" if row["pareto_3d"] else "#2c3e50"
    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}"/>')
    parts.append(f'<text x="{x+10:.1f}" y="{y-8:.1f}" font-family="sans-serif" font-size="12" fill="{color}">{row["variant"]} ({row["tg32_tokens_s"]:.1f} tg/s)</text>')
parts.append(f'<text x="{margin}" y="{height-margin+25}" font-family="monospace" font-size="11">{min_bytes} B</text>')
parts.append(f'<text x="{width-margin-80}" y="{height-margin+25}" font-family="monospace" font-size="11">{max_bytes} B</text>')
parts.append(f'<text x="{margin-55}" y="{margin}" font-family="monospace" font-size="11">{max_ppl:.2f}</text>')
parts.append(f'<text x="{margin-55}" y="{height-margin}" font-family="monospace" font-size="11">{min_ppl:.2f}</text>')
parts.append('</svg>')
(out / "pareto.svg").write_text("\n".join(parts) + "\n")

print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "QP-01 evidence: $OUT"
