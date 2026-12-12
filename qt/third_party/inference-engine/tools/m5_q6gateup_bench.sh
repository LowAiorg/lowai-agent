#!/usr/bin/env bash
# Paired own-engine bench: Q4_K_M control vs Q4_K_M + gate/up Q6_K.
# Refuses to run while another llama.cpp/engine job is active on the host.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENGINE="$ROOT/inference engine"
OUT="${OUT:-$ROOT/workspace/diagnoses/engine-native-m5-q6gateup}"
PAIRS="${PAIRS:-5}"
PP="${PP:-32}"
TG="${TG:-8}"
CONTEXT="${CONTEXT:-128}"
PROMPT="${PROMPT:-The quick brown fox jumps over the lazy dog. The capital of France is}"
BASE="${BASE:-$ROOT/workspace/models/quant-pareto-1b/llama32-1b-q4km.gguf}"
Q6="${Q6:-$ROOT/workspace/models/quant-pareto-1b/llama32-1b-q4km-q6gateup.gguf}"

active_jobs() {
  pgrep -af 'llama-(bench|perplexity|cli)|ihengine (bench|trace|run|perplexity|compare-logits)' \
    | grep -v "m5_q6gateup_bench" | grep -v pgrep || true
}
if [[ -n "$(active_jobs)" ]]; then
  echo "refusing: another benchmark/perplexity is active:" >&2
  active_jobs >&2
  exit 3
fi
mkdir -p "$OUT"

for pair in $(seq 1 "$PAIRS"); do
  if (( pair % 2 == 1 )); then order=(base q6); else order=(q6 base); fi
  for variant in "${order[@]}"; do
    if [[ -n "$(active_jobs)" ]]; then
      echo "aborting pair $pair: host became busy" >&2
      exit 4
    fi
    if [[ "$variant" == "base" ]]; then model="$BASE"; else model="$Q6"; fi
    tag=$(printf "pair-%02d-%s" "$pair" "$variant")
    "$ENGINE/build/ihengine" bench --model "$model" --prompt "$PROMPT" \
      --backend opencl_gen9 --context "$CONTEXT" --pp "$PP" --tg "$TG" \
      --repeat 1 --variant q6k-tiled --output "$OUT/$tag.json"
  done
done

python3 - "$OUT" "$PAIRS" "$PP" "$TG" <<'PY'
import json, statistics, sys
from pathlib import Path
out=Path(sys.argv[1]); pairs=int(sys.argv[2]); pp=int(sys.argv[3]); tg=int(sys.argv[4])
rows=[]
for p in range(1,pairs+1):
    b=json.loads((out/f"pair-{p:02d}-base.json").read_text())["bench"]
    q=json.loads((out/f"pair-{p:02d}-q6.json").read_text())["bench"]
    rows.append({"pair":p,
        "base_prefill":b["prefill_median_seconds"],"q6_prefill":q["prefill_median_seconds"],
        "base_prefill_tok_s":b["prefill_tokens_s"],"q6_prefill_tok_s":q["prefill_tokens_s"],
        "prefill_ratio":q["prefill_tokens_s"]/b["prefill_tokens_s"],
        "base_decode_tok_s":b["decode_tokens_s"],"q6_decode_tok_s":q["decode_tokens_s"],
        "decode_ratio":q["decode_tokens_s"]/b["decode_tokens_s"]})
pre=[r["prefill_ratio"] for r in rows]
dec=[r["decode_ratio"] for r in rows if r["decode_ratio"]]
summary={"schema_version":"intelhd-engine-campaign/1","kind":"paired_bench_campaign",
 "campaign":f"m5-q6gateup-pp{pp}-tg{tg}","classification":"exploratory","pairs":pairs,
 "pp_tokens":pp,"tg_tokens":tg,"primary_metric":"prefill_tokens_s","rows":rows,
 "summary":{"prefill_ratio_median":statistics.median(pre),
   "prefill_ratio_min":min(pre),"prefill_ratio_max":max(pre),
   "decode_ratio_median":statistics.median(dec) if dec else None,
   "base_prefill_median":statistics.median([r["base_prefill_tok_s"] for r in rows]),
   "q6_prefill_median":statistics.median([r["q6_prefill_tok_s"] for r in rows]),
   "base_decode_median":statistics.median([r["base_decode_tok_s"] for r in rows if r["base_decode_tok_s"]]),
   "q6_decode_median":statistics.median([r["q6_decode_tok_s"] for r in rows if r["q6_decode_tok_s"]]),
   "promotion":"none","note":"short paired campaign; no sustained/thermal window"},
 "limits":["Own-engine OpenCL, one request, pp32/tg8.","No sustained/thermal window.","Candidates are requantized from Q8_0, not F16."]}
(out/"paired-summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
print(json.dumps(summary["summary"],indent=2,sort_keys=True))
PY
echo "Q6 gate/up paired bench: $OUT"
