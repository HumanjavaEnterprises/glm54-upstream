#!/usr/bin/env bash
# gate.sh TAG MODEL.gguf — perplexity, long text, GSM8K 250, MMLU 500 and a refusal spot check, one 96 GB card, or two with TS=1,1.
#   LLAMA_BIN=llama.cpp/build/bin LOGS=logs evals/gate.sh TAG MODEL     placement: PIN, CACHE, SHARE (serve.sh)
#   thinking mode: EVAL_THINK (glmchat.py)
set -u; E=$(cd "$(dirname "$0")" && pwd); TAG=$1 MODEL=$2; L=${LOGS:?set LOGS}; mkdir -p "$E/results"; . "$E/serve.sh"
if [[ ! -s "$L/$TAG.ppl.log" ]] || ! grep -q "Final estimate" "$L/$TAG.ppl.log"; then
  "$BIN/llama-perplexity" "${COMMON[@]}" -f "$E/wikitext-2-test.txt" -c 512 --chunks 150 -b 2048 > "$L/$TAG.ppl.log" 2>&1
fi
grep -E "Final estimate" "$L/$TAG.ppl.log" | sed -E "s/^.*Final estimate: /$TAG: /" | tee -a "$E/results/perplexity.txt"
start_server "$L/$TAG.server.log"
python3 "$E/longtext.py" "$PORT" "$TAG" 1500,3000,7000
python3 "$E/evals.py" "$PORT" "$TAG" && mv "$E/$TAG.jsonl" "$E/$TAG.result.json" "$E/results/"
python3 "$E/refusal.py" "$PORT" "$TAG"
python3 - "$L/$TAG.server.log" <<'PY' | tee "$E/results/$TAG.gate-speed.txt"
import re, sys
n = t = 0
for line in open(sys.argv[1], errors="ignore"):
    m = re.search(r"eval time =\s*([\d.]+) ms /\s*(\d+) tokens", line)
    if m and "prompt" not in line: t += float(m.group(1)); n += int(m.group(2))
print(f"decode: {n} tokens in {t/1000:.0f} s = {n/(t/1000):.1f} tok/s (token-weighted)" if t else "no timings")
PY
