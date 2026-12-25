#!/usr/bin/env bash
# run-imatrix.sh BOOT.gguf CALIB.txt OUT.imatrix.gguf — two 96 GB cards.
# -ts 1,1 puts blocks 0-39 on CUDA0 and 40-77 on CUDA1. All loop layers' experts (26-53) stay on the cards, plus
# blocks 3-8 and 54-59 (~66 GiB of experts per card next to ~10 GiB of other weights); the other 35 blocks' experts
# load into RAM (~101 GiB, --load-mode none).
set -euo pipefail
M=$1 CAL=$2 OUT=$3
LLAMA=${LLAMA:?set LLAMA to a llama.cpp tree}
OT=${OT:-'blk\.(9|1[0-9]|2[0-5]|6[0-9]|7[0-7])\.ffn_(gate|up|down)_exps=CPU'}
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
# Resume: the imatrix is written every 10 chunks; a
# later run folds the saved one in with --in-file and skips the chunks it already covers.
RESUME=()
if [[ -s "$OUT" ]]; then
  K=$(GGUF_PY="$LLAMA/gguf-py" "${PY:-python3}" -c '
import os, sys; sys.path.insert(0, os.environ["GGUF_PY"]); import gguf
r = gguf.GGUFReader(sys.argv[1]); size = 2048
c = [t.data.reshape(-1)[0] for t in r.tensors if t.name == "blk.3.attn_output.weight.counts"][0]
print(int(-(-c // size)))' "$OUT")
  # Do not use imatrix.chunk_count here: it follows the largest count, and the loop layers (26-53) count each chunk
  # twice. Block 3 runs once per chunk. A chunk cut off part-way is skipped, not counted twice.
  cp "$OUT" "$OUT.prev"; RESUME=(--in-file "$OUT.prev" --chunk "$K"); echo "resume after $K chunks"
fi
exec "$LLAMA/build/bin/llama-imatrix" -m "$M" -f "$CAL" -o "$OUT" "${RESUME[@]}" --parse-special \
  -c 2048 -b 2048 -ub 2048 -ngl 999 -ts 1,1 -fa on -t 16 --load-mode none -ot "$OT" \
  --output-frequency 10 --save-frequency 50
