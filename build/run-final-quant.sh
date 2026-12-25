#!/usr/bin/env bash
# run-final-quant.sh — the one-card quant with the real importance matrix. CPU only; splitting for release is separate.
#   LLAMA=<llama.cpp tree> W=<work dir> Q=<output dir> run-final-quant.sh
set -euo pipefail
W="${W:?set W to the work dir}"; Q="${Q:?set Q to the output dir}"; LLAMA="${LLAMA:?set LLAMA to a llama.cpp tree}"
export CUDA_VISIBLE_DEVICES=
log() { echo "[$(date -Is)] $*"; }
IMAT="${IMAT:-$W/imatrix/GLM-5.4.imatrix.gguf}"; OUT="$Q/GLM-5.4-onecard.gguf"
FIRST=$(ls "$W"/bf16/GLM-5.4-BF16*.gguf | head -1)
[[ ! -e "$OUT" ]] || { log "$OUT exists, nothing to do"; exit 0; }
have=$(df --output=avail -BG "$Q" | tail -1 | tr -dc 0-9); [[ $have -ge 320 ]] || { log "need 320 GB on $Q, have $have"; exit 75; }
sha256sum "$IMAT" | tee "$OUT.imatrix.sha256"
log "final quant"
"$LLAMA/build/bin/llama-quantize" --imatrix "$IMAT" --tensor-type-file "$W/typemap.txt" "$FIRST" "$OUT.part" IQ2_XS "${THREADS:-32}"
mv "$OUT.part" "$OUT"
log "done"; ls -la "$Q"
