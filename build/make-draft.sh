#!/usr/bin/env bash
# make-draft.sh OUT.gguf — GLM-5.4's draft head: BF16 export, then experts Q4_K and the rest Q8_0. Needs PY, LLAMA, SRC, W, QUANT (llama-quantize).
set -euo pipefail; H=$(cd "$(dirname "$0")" && pwd); export CUDA_VISIBLE_DEVICES=
B=$W/bf16/mtp-GLM-5.4-BF16.gguf
[[ -s $B ]] || { "$PY" "$H/convert-mtp.py" "$SRC" --mtp --outtype bf16 --outfile "$B.part"; mv "$B.part" "$B"; }
"$QUANT" --tensor-type 'ffn_(gate|up|down)_exps=q4_k' "$B" "$1" Q8_0 16
