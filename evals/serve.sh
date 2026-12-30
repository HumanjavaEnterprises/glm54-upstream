# source this: sets PL (placement) and COMMON for one 96 GB card (two with TS=1,1), from MODEL, PIN, CACHE, SHARE, CTX, SERVER_ARGS (extra flags).
# PIN loop layers' experts, from block 26 up, stay on the card (default 17); the rest are in RAM, with an LRU cache on
# the card when CACHE (MiB) > 0. The regex must name gate too, or the cache turns itself off.
BIN=${LLAMA_BIN:?set LLAMA_BIN to llama.cpp/build/bin}; PORT=${PORT:-18927}; PIN=${PIN:-17}; CACHE=${CACHE:-0}
# PIN is a count, or an exact list of layers such as 26-30,39-43. DRAFT_N > 0 adds the draft model in DRAFT (GGUF); SPEC_TYPE: draft-mtp, or draft-dflash2, which needs llama.cpp PR #35983 (open).
CPU_LAYERS=$(python3 -c '
import sys; p = sys.argv[1]; on = set(range(26, 26 + int(p))) if p.isdigit() else set()
if not on and not p.isdigit():
    for r in p.split(","): a, _, b = r.partition("-"); on |= set(range(int(a), int(b or a) + 1))
print("|".join(str(i) for i in range(3, 78) if i not in on))' "$PIN")
PL=(-ot "blk\.($CPU_LAYERS)\.ffn_(gate|up|down)_exps=CPU")
[[ $CACHE -gt 0 ]] && PL+=(--moe-cache-mib "$CACHE" --moe-cache-cpu-share "${SHARE:-0.7}")
[[ -n ${TS:-} ]] && PL+=(-ts "$TS")   # two cards: TS=1,1 splits the layers (and the cache) between them
SPEC=(); [[ ${DRAFT_N:-0} -gt 0 ]] && SPEC=(-md "${DRAFT:?set DRAFT}" --spec-type "${SPEC_TYPE:-draft-mtp}" --spec-draft-n-max "$DRAFT_N" -ngld 999 ${DRAFT_DEV:+-devd $DRAFT_DEV})
COMMON=(-m "$MODEL" -ngl 999 "${PL[@]}" -fa on -t "${THREADS:-16}" -ub "${UB:-2048}" -lm none)
start_server() { # LOG
  "$BIN/llama-server" "${COMMON[@]}" "${SPEC[@]}" -c "${CTX:-8192}" -np 1 --jinja --cache-ram 0 ${SERVER_ARGS:-} --host 127.0.0.1 --port "$PORT" > "$1" 2>&1 &
  SRV=$!; trap 'kill -TERM $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
  for i in $(seq 720); do curl -sf "127.0.0.1:$PORT/health" >/dev/null && return; kill -0 $SRV || { echo "server died"; exit 1; }; sleep 5; done
  echo "server not ready"; exit 1; }
stop_server() { kill -TERM $SRV 2>/dev/null; wait $SRV 2>/dev/null; trap - EXIT; }
