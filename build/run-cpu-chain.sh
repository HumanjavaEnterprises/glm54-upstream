#!/usr/bin/env bash
# run-cpu-chain.sh: after the download, on the CPU: convert to BF16 GGUF, check the type map, uniform imatrix, bootstrap quant.
#   PY=<venv python> LLAMA=<llama.cpp tree> SRC=<HF dir> W=<work dir> Q=<dir for quants> run-cpu-chain.sh [DOWNLOAD_UNIT]
# Deletes nothing. Finished steps are skipped on a re-run.
set -euo pipefail
: "${PY:?}" "${LLAMA:?}" "${SRC:?}" "${W:?}" "${Q:?}"
HERE=$(cd "$(dirname "$0")" && pwd); SPLIT=${SPLIT:-50G}
export CUDA_VISIBLE_DEVICES= GGUF_PY="$LLAMA/gguf-py"
log() { echo "[$(date -Is)] $*"; }
room() { local a; a=$(df --output=avail -BG "$1" | tail -1 | tr -dc 0-9); [[ $a -ge $2 ]] || { log "need $2 GB on $1, have $a"; exit 75; }; }
mkdir -p "$W/bf16" "$W/logs" "$Q"
if [[ -n "${1:-}" ]]; then while systemctl --user is-active --quiet "$1"; do sleep 60; done; fi
log "source complete?"
"$PY" - "$SRC" <<'PY'
import json, os, sys
d = sys.argv[1]; idx = json.load(open(d + "/model.safetensors.index.json"))
files = sorted(set(idx["weight_map"].values())); total = 0
for f in files:
    p = f"{d}/{f}"
    if not os.path.exists(p): sys.exit(f"missing {f}: download not finished")
    with open(p, "rb") as h:
        n = int.from_bytes(h.read(8), "little"); head = json.loads(h.read(n))
    end = max(v["data_offsets"][1] for k, v in head.items() if k != "__metadata__")
    if os.path.getsize(p) != 8 + n + end: sys.exit(f"{f}: truncated")
    total += end
print(f"{len(files)} files, {total/1e9:.0f} GB, all complete")
PY
if ! grep -qs "Model successfully exported" "$W/logs/convert.log"; then
  log "step 2, convert"; room "$W" "${ROOM_BF16:-1550}"; rm -f "$W"/bf16/GLM-5.4-BF16*.gguf
  "$PY" "$LLAMA/convert_hf_to_gguf.py" "$SRC" --outtype bf16 --split-max-size "$SPLIT" --outfile "$W/bf16/GLM-5.4-BF16.gguf" > "$W/logs/convert.log" 2>&1
fi
grep -q "Model successfully exported" "$W/logs/convert.log"
FIRST=$(ls "$W"/bf16/GLM-5.4-BF16*.gguf | head -1)
log "step 3: type map"
"$PY" "$HERE/tools/make-typemap.py" "$SRC/config.json" > "$W/typemap.txt"
"$PY" "$HERE/tools/make-typemap.py" "$SRC/config.json" --check "$FIRST"
log "step 4, uniform imatrix"
"$PY" "$HERE/tools/make-uniform-imatrix.py" "$FIRST" "$W/uniform.imatrix.gguf"
BOOT="$Q/GLM-5.4-boot-uniform.gguf"
if [[ ! -s "$BOOT" ]]; then
  log "step 4, bootstrap quant"; room "$Q" "${ROOM_BOOT:-320}"
  "$LLAMA/build/bin/llama-quantize" --imatrix "$W/uniform.imatrix.gguf" --tensor-type-file "$W/typemap.txt" "$FIRST" "$BOOT.part" IQ2_XS "${THREADS:-32}"
  mv "$BOOT.part" "$BOOT"
fi
log "done"; ls -la "$Q"
