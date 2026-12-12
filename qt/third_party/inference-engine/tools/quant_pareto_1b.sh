#!/usr/bin/env bash
# QP-01B: K-quant Pareto on Llama 3.2 1B from a Q8_0 source.
# Pilot uses 8 chunks ctx512 for all variants, including the clean registered
# Q4_K_M control. A later confirmation must use 32 chunks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENGINE_DIR="$ROOT/inference engine"
BIN="${BIN:-$ROOT/workspace/builds/llama-upstream/opencl-6d8a8886fa44/bin}"
MODEL_DIR="${MODEL_DIR:-$ROOT/workspace/models/quant-pareto-1b}"
OUT="${OUT:-$ROOT/workspace/diagnoses/quant-pareto-1b-20261128}"
CORPUS="${CORPUS:-$ROOT/workspace/corpora/tinyshakespeare.txt}"
CHUNKS="${CHUNKS:-8}"
CTX="${CTX:-512}"
THREADS="${THREADS:-4}"
CLEAN="${CLEAN:-$ROOT/workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf}"
mkdir -p "$OUT"

VARIANTS=(
  "q4km|$MODEL_DIR/llama32-1b-q4km.gguf|retain"
  "q4km-q3gateup|$MODEL_DIR/llama32-1b-q4km-q3gateup.gguf|retain"
  "q4km-q6gateup|$MODEL_DIR/llama32-1b-q4km-q6gateup.gguf|delete"
  "q5km|$MODEL_DIR/llama32-1b-q5km.gguf|delete"
  "q3km|$MODEL_DIR/llama32-1b-q3km.gguf|delete"
  "clean-q4km|$CLEAN|keep-existing"
)

for spec in "${VARIANTS[@]}"; do
  IFS='|' read -r label path keep <<< "$spec"
  if [[ ! -f "$path" ]]; then echo "missing $path" >&2; exit 2; fi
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
  "$ENGINE_DIR/build/ihengine" inspect --model "$path" --no-hash --no-tensors \
    --no-metadata-preview --output "$OUT/manifest-$label.json" >/dev/null 2>&1 || true
  if [[ "$keep" == "delete" ]]; then rm -f "$path"; fi
done

python3 - "$OUT" "$CHUNKS" "$CTX" <<'PY'
import csv, json, sys
from pathlib import Path

out = Path(sys.argv[1]); chunks = int(sys.argv[2]); ctx = int(sys.argv[3])
variants = [
    ("q4km", "Q4_K_M (requantized from Q8_0)"),
    ("q4km-q3gateup", "Q4_K_M + gate/up Q3_K"),
    ("q4km-q6gateup", "Q4_K_M + gate/up Q6_K"),
    ("q5km", "Q5_K_M"),
    ("q3km", "Q3_K_M"),
    ("clean-q4km", "registered Q4_K_M (clean control)"),
]
rows = []
for key, label in variants:
    size = int((out / f"size-{key}.txt").read_text())
    sha = (out / f"sha-{key}.txt").read_text().strip()
    ppl = float((out / f"ppl-{key}.txt").read_text().strip())
    bench = json.loads((out / f"bench-{key}.json").read_text())
    pp = next(x for x in bench if x.get("n_prompt") == 128)
    tg = next(x for x in bench if x.get("n_gen") == 32)
    plan = json.loads((out / f"plan-{key}.json").read_text())["plan"]
    manifest = json.loads((out / f"manifest-{key}.json").read_text())
    rows.append({
        "variant": key, "label": label, "sha256": sha, "file_bytes": size,
        "weights_bytes": plan["memory_estimated"]["weights_bytes"],
        "kv_bytes_per_token_f16": plan["kv_bytes_per_token"],
        "bits_per_weight": plan["memory_estimated"]["weights_bytes"] * 8.0 / pp["model_n_params"],
        "tensor_types": manifest["model"]["tensor_types"],
        "ppl": ppl, "pp128_tokens_s": pp["avg_ts"], "tg32_tokens_s": tg["avg_ts"],
        "pp128_seconds": pp["avg_ns"] / 1e9, "tg32_seconds": tg["avg_ns"] / 1e9,
    })
for row in rows:
    row["pareto_3d"] = not any(
        other is not row
        and other["weights_bytes"] <= row["weights_bytes"]
        and other["ppl"] <= row["ppl"]
        and other["tg32_tokens_s"] >= row["tg32_tokens_s"]
        and (other["weights_bytes"] < row["weights_bytes"]
             or other["ppl"] < row["ppl"]
             or other["tg32_tokens_s"] > row["tg32_tokens_s"])
        for other in rows)
rows.sort(key=lambda row: row["weights_bytes"])
summary = {
    "schema_version": "intelhd-engine-experiment/1",
    "kind": "quantization_pareto",
    "experiment": "QP-01B",
    "classification": "pilot",
    "model": "Llama-3.2-1B-Instruct",
    "source": "Llama-3.2-1B-Instruct-Q8_0.gguf",
    "source_sha256": "432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3",
    "corpus": "workspace/corpora/tinyshakespeare.txt",
    "chunks": chunks, "context": ctx, "threads": 4,
    "device": "CPU (llama.cpp), n_gpu_layers=0",
    "variants": rows,
    "pareto_frontier": [row["variant"] for row in rows if row["pareto_3d"]],
    "caveat": "Variants are requantized from Q8_0, not F16; the clean registered Q4_K_M control quantifies the requantization bias. 8 chunks is a pilot, not the 32-chunk campaign.",
    "limits": [
        "CPU control, not the own engine or the UHD 620.",
        "8 chunks ctx512 for all points; confirmation must use 32.",
        "Q8_0 source is requantized; not a from-F16 study.",
        "No own-engine kernel for Q3_K/Q5_K/Q6_K yet; this selects candidates only.",
    ],
}
(out / "pareto-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
with (out / "pareto.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["variant", "weights_bytes", "bits_per_weight", "ppl", "pp128_tokens_s", "tg32_tokens_s", "pareto_3d"])
    for row in rows:
        w.writerow([row["variant"], row["weights_bytes"], f"{row['bits_per_weight']:.4f}", row["ppl"],
                    f"{row['pp128_tokens_s']:.4f}", f"{row['tg32_tokens_s']:.4f}", row["pareto_3d"]])
# SVG, same simple format as QP-01.
w, h, m = 980, 620, 90
xs = [row["weights_bytes"] for row in rows]; ys = [row["ppl"] for row in rows]
xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
def X(v): return m + (v-xmin)/max(1,xmax-xmin)*(w-2*m)
def Y(v): return h-m-(v-ymin)/max(1e-9,ymax-ymin)*(h-2*m)
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">','<rect width="100%" height="100%" fill="white"/>',
       f'<line x1="{m}" y1="{h-m}" x2="{w-m}" y2="{h-m}" stroke="#333"/>',
       f'<line x1="{m}" y1="{m}" x2="{m}" y2="{h-m}" stroke="#333"/>',
       f'<text x="{w/2}" y="38" text-anchor="middle" font-family="sans-serif" font-size="18">QP-01B Llama 3.2 1B: bytes/token vs PPL (labels: tg32 tok/s)</text>',
       f'<text x="{w/2}" y="{h-28}" text-anchor="middle" font-family="sans-serif" font-size="14">weights bytes per token</text>',
       f'<text x="25" y="{h/2}" text-anchor="middle" transform="rotate(-90 25 {h/2})" font-family="sans-serif" font-size="14">PPL</text>']
for row in rows:
    x,y=X(row["weights_bytes"]),Y(row["ppl"]); color="#c0392b" if row["pareto_3d"] else "#2c3e50"
    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}"/>')
    parts.append(f'<text x="{x+10:.1f}" y="{y-9:.1f}" font-family="sans-serif" font-size="12" fill="{color}">{row["variant"]} ({row["tg32_tokens_s"]:.1f} tg/s)</text>')
parts += [f'<text x="{m-70}" y="{m}" font-family="monospace" font-size="11">{ymax:.2f}</text>',
          f'<text x="{m-70}" y="{h-m}" font-family="monospace" font-size="11">{ymin:.2f}</text>',
          f'<text x="{m}" y="{h-m+25}" font-family="monospace" font-size="11">{xmin} B</text>',
          f'<text x="{w-m-100}" y="{h-m+25}" font-family="monospace" font-size="11">{xmax} B</text>',
          '</svg>']
(out/"pareto.svg").write_text("\n".join(parts)+"\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY
echo "QP-01B evidence: $OUT"
