#!/usr/bin/env bash
# samewords.sh TAG MODEL.gguf — predict the same 1,024-token slices of text from a 2,048-token window and from a
# 6,144-token window. Past index_topk (2,048) the attention selection starts to choose; a healthy model predicts at
# least as well with more text before the slice. llama-perplexity adds stride/2 to -c, hence the odd numbers.
set -u; E=$(cd "$(dirname "$0")" && pwd); TAG=$1 MODEL=$2; L=${LOGS:?set LOGS}; mkdir -p "$E/results"; . "$E/serve.sh"; N=${N:-16}
run() { "$BIN/llama-perplexity" "${COMMON[@]}" -f "$E/wikitext-2-test.txt" -c "$1" --ppl-stride 1024 --chunks "$2" -b 2048 > "$L/$TAG.same$1.log" 2>&1; }
[[ -n ${REPORT_ONLY:-} ]] || { run 1536 $((N + 4)); run 5632 "$N"; }
python3 - "$L/$TAG.same1536.log" "$L/$TAG.same5632.log" "$N" <<'PY' | tee "$E/results/$TAG.samewords.txt"
import math, re, sys
def nll(f):   # running perplexity after each slice -> mean loss of each slice
    r = [float(x) for x in re.findall(r"\[\d+\](\d+\.\d{4}),", open(f, errors="ignore").read())]
    t = [(i + 1) * math.log(x) for i, x in enumerate(r)]
    return [b - a for a, b in zip([0] + t, t)]
s, l, n = nll(sys.argv[1]), nll(sys.argv[2]), int(sys.argv[3])
assert len(s) == n + 4 and len(l) == n, (len(s), len(l))
s = s[4:]   # the short window reaches the same slice 4 strides later
for i, (a, b) in enumerate(zip(s, l)): print(f"slice {i:2d}  short {math.exp(a):7.3f}  long {math.exp(b):7.3f}")
d = [b - a for a, b in zip(s, l)]; m = sum(d) / n; se = (sum((x - m) ** 2 for x in d) / (n - 1) / n) ** .5
print(f"perplexity on the same words: short {math.exp(sum(s)/n):.3f}, long {math.exp(sum(l)/n):.3f}; long is better in {sum(x < 0 for x in d)}/{n}; loss change {m:+.4f} +/- {se:.4f}")
PY
