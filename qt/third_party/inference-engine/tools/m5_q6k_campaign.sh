#!/usr/bin/env bash
# Exploratory paired campaign: q6k baseline vs q6k-tiled on the same host,
# prompt, pp/tg and model. Runs are strictly sequential (one GPU job at a
# time). This is not a confirmation campaign and does not promote tok/s.
set -euo pipefail

ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${ROOT:-$(cd "$ENGINE_DIR/.." && pwd)}"
MODEL="${MODEL:-$ROOT/workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf}"
BUILD="${BUILD:-/tmp/opencode/ihengine-build}"
OUT="${OUT:-$ROOT/workspace/diagnoses/engine-native-m5}"
PAIRS="${PAIRS:-5}"
PP="${PP:-32}"
TG="${TG:-8}"
CONTEXT="${CONTEXT:-128}"
PROMPT="${PROMPT:-The quick brown fox jumps over the lazy dog. The capital of France is}"
CLASSIFICATION="${CLASSIFICATION:-exploratory}"
CONFIRMATION="${CONFIRMATION:-not run; exploratory pairs only}"

cd "$ENGINE_DIR"
cmake -S "$ENGINE_DIR" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" -j"$(nproc)"
mkdir -p "$OUT"

for pair in $(seq 1 "$PAIRS"); do
  if (( pair % 2 == 1 )); then
    order=(baseline q6k-tiled)
  else
    order=(q6k-tiled baseline)
  fi
  for variant in "${order[@]}"; do
    tag=$(printf "pair-%02d-%s" "$pair" "$variant")
    "$BUILD/ihengine" bench --model "$MODEL" --prompt "$PROMPT" \
      --backend opencl_gen9 --context "$CONTEXT" --pp "$PP" --tg "$TG" \
      --repeat 1 --variant "$variant" --output "$OUT/$tag.json"
  done
done

python3 - "$OUT" "$PAIRS" "$PP" "$TG" "$CLASSIFICATION" "$CONFIRMATION" <<'PY'
import json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
pairs = int(sys.argv[2])
pp = int(sys.argv[3])
tg = int(sys.argv[4])
classification = sys.argv[5]
confirmation = sys.argv[6]
rows = []
for pair in range(1, pairs + 1):
    base = json.loads((out / f"pair-{pair:02d}-baseline.json").read_text())
    tiled = json.loads((out / f"pair-{pair:02d}-q6k-tiled.json").read_text())
    b = base["bench"]
    t = tiled["bench"]
    rows.append({
        "pair": pair,
        "baseline_prefill_s": b["prefill_median_seconds"],
        "tiled_prefill_s": t["prefill_median_seconds"],
        "baseline_prefill_tok_s": b["prefill_tokens_s"],
        "tiled_prefill_tok_s": t["prefill_tokens_s"],
        "prefill_ratio": t["prefill_tokens_s"] / b["prefill_tokens_s"],
        "baseline_decode_s": b["decode_median_seconds"],
        "tiled_decode_s": t["decode_median_seconds"],
        "baseline_decode_tok_s": b["decode_tokens_s"],
        "tiled_decode_tok_s": t["decode_tokens_s"],
        "decode_ratio": (t["decode_tokens_s"] / b["decode_tokens_s"])
            if b["decode_tokens_s"] and t["decode_tokens_s"] else None,
        "rss_base": base["memory"]["rss_peak_bytes"],
        "rss_tiled": tiled["memory"]["rss_peak_bytes"],
    })
prefill = [row["prefill_ratio"] for row in rows]
decode = [row["decode_ratio"] for row in rows if row["decode_ratio"]]
summary = {
    "schema_version": "intelhd-engine-campaign/1",
    "kind": "paired_bench_campaign",
    "campaign": f"m5-q6k-tiled-pp{pp}-tg{tg}",
    "classification": classification,
    "model": str(Path("workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf")),
    "pairs": pairs,
    "pp_tokens": pp,
    "tg_tokens": tg,
    "primary_metric": "prefill_tokens_s",
    "rows": rows,
    "summary": {
        "prefill_ratio_median": statistics.median(prefill),
        "prefill_ratio_min": min(prefill),
        "prefill_ratio_max": max(prefill),
        "baseline_prefill_tok_s_median": statistics.median(
            [row["baseline_prefill_tok_s"] for row in rows]),
        "tiled_prefill_tok_s_median": statistics.median(
            [row["tiled_prefill_tok_s"] for row in rows]),
        "decode_ratio_median": statistics.median(decode) if decode else None,
        "baseline_decode_tok_s_median": statistics.median(
            [row["baseline_decode_tok_s"] for row in rows if row["baseline_decode_tok_s"]]),
        "tiled_decode_tok_s_median": statistics.median(
            [row["tiled_decode_tok_s"] for row in rows if row["tiled_decode_tok_s"]]),
        "rss_peak_delta_percent": 100.0 * (
            statistics.median([row["rss_tiled"] for row in rows]) /
            statistics.median([row["rss_base"] for row in rows]) - 1.0),
        "confirmation": confirmation,
        "promotion": "none",
    },
    "notes": [
        "Baseline and tiled runs are sequential; no concurrent GPU jobs.",
        "Each bench includes a warmup outside the measured window.",
        "This is a short pp32/tg8 campaign, not a sustained or thermal test.",
        "No tok/s is promoted from exploratory pairs.",
    ],
}
(out / "paired-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary["summary"], indent=2, sort_keys=True))
PY

echo "M5 exploratory campaign: $OUT"
