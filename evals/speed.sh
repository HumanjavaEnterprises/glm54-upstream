#!/usr/bin/env bash
# speed.sh TAG MODEL.gguf "PIN:CACHE:SHARE[:DRAFT_N] ..." — decode speed of each placement on the same 3 prompts (TS=1,1 for two cards).
set -u; E=$(cd "$(dirname "$0")" && pwd); TAG=$1 MODEL=$2; L=${LOGS:?set LOGS}; mkdir -p "$E/results"
for cfg in $3; do
  IFS=: read -r PIN CACHE SHARE DRAFT_N <<< "$cfg"; . "$E/serve.sh"
  ( start_server "$L/$TAG.speed-$PIN-$CACHE-${DRAFT_N:-0}.log"
    PYTHONPATH="$E" python3 - "$PORT" "$cfg" "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader ${CUDA_VISIBLE_DEVICES:+-i "$CUDA_VISIBLE_DEVICES"} | paste -sd+)" <<'PY'
import os, sys; import glmchat
n = ms = d = a = 0
for q in ("Explain how a bicycle stays upright.", "Write a Python class for an LRU cache, with tests.", "Summarise the causes of the First World War."):
    p = glmchat.post(sys.argv[1], "/apply-template", {"messages": [{"role": "user", "content": q}]})["prompt"]
    for warm in (1, 0):   # the first run fills the cache, the second is measured
        t = glmchat.post(sys.argv[1], "/completion", {"prompt": p, "n_predict": 256, "temperature": 0, "cache_prompt": False})["timings"]
    d += t.get("draft_n", 0); a += t.get("draft_n_accepted", 0); n += t["predicted_n"]; ms += t["predicted_ms"]
print(f"pin:cache:share {sys.argv[2]}  {n/(ms/1000):.2f} tok/s  ({n} tokens)  VRAM {sys.argv[3]}" + (f"  drafts {a}/{d} accepted" if d else ""), flush=True)
PY
  ) || echo "pin:cache:share $cfg FAILED: $(tail -1 "$L/$TAG.speed-$PIN-$CACHE-${DRAFT_N:-0}.log" | cut -c1-160)"
done | tee "$E/results/$TAG.speed.txt"
