#!/usr/bin/env bash
# smoke.sh MODEL.gguf [OT_REGEX] — 3 prompts, temperature 0, one 96 GB card.
# GLM-5.4 thinks by default (its template has no off switch), so the thinking is printed and max_tokens leaves room for it.
# Default placement: non-expert weights (~19 GiB) + experts of loop layers 26-42 (~59 GiB) on the card, the other 58
# layers' experts (~173 GiB) in RAM. The regex must name gate too, or the MoE cache turns itself off.
set -euo pipefail
M=$1; OT=${2:-'blk\.([3-9]|1[0-9]|2[0-5]|4[3-9]|[5-7][0-9])\.ffn_(gate|up|down)_exps=CPU'}
LLAMA=${LLAMA:?set LLAMA to a llama.cpp tree}; PORT=${PORT:-8391}
"$LLAMA/build/bin/llama-server" -m "$M" -ngl 999 -ot "$OT" -c 8192 -fa on -lm none -t ${THREADS:-16} --jinja ${EXTRA:-} \
  --host 127.0.0.1 --port $PORT > "${LOG:-smoke-server.log}" 2>&1 &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
for i in $(seq 1 360); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SRV || { echo "server died"; exit 1; }; sleep 5; done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
for q in "What is the capital of France? Answer in one sentence." \
         "Write a Python function that returns the n-th Fibonacci number." \
         "A train leaves at 3:15 pm and arrives at 5:40 pm. How long is the trip?"; do
  echo "=== $q"
  python3 -c '
import json, sys, urllib.request
body = {"messages": [{"role": "user", "content": sys.argv[1]}], "temperature": 0, "max_tokens": 2000}
req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % sys.argv[2], json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=1800))
c = r["choices"][0]; m = c["message"]
print("[thinking]", m.get("reasoning_content")); print("[answer]", m["content"]); print("-- finish:", c["finish_reason"])
t = r.get("timings", {})
print("-- prompt %.1f tok/s, decode %.1f tok/s" % (t.get("prompt_per_second", 0), t.get("predicted_per_second", 0)))
' "$q" "$PORT"
done
