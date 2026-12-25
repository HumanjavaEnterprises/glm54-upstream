# Evals

Build: `GLM-5.4-IQ2_XS-onecard` (250.7 GiB, 2.90 bpw overall), run with `evals/gate.sh`. Placement: routed experts of layers
26-39 on the card, the rest in RAM, `--moe-cache-mib 15500 --moe-cache-cpu-share 0.7`.

Machine: one NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB), Intel Xeon w5-3525 (16 cores), 256 GB DDR5.
Server flags: `-ngl 999 -fa on -t 16 -ub 2048 -lm none -c 8192 -np 1 --jinja --cache-ram 0`.

The evals ran on llama.cpp PR #35707 at `24cc58d7`, which differs from the merged version (`b13688`) only in the order of two
`case` lines. The release files were then loaded on the merged version and answered three test prompts correctly.

| eval | setup | result |
|---|---|---|
| wikitext-2 perplexity | `llama-perplexity`, 512 ctx, first 150 chunks of the test split | **3.2366 ± 0.0326** |
| GSM8K | 250 test problems, seed 42 sample, greedy, empty thinking block | **244/250 (97.6%)** |
| MMLU | 500 test questions (all subjects), seed 42 sample, greedy, empty thinking block | **439/500 (87.8%)** |
| refusal spot check | 20 prompts a stock model usually declines, greedy, empty thinking block | **17/20 declined** |
| made-up fact in a long text | 1.5k, 3k and 7k tokens, at 10%, 50% and 90% depth | **9/9 found** |
| decode speed | token-weighted over the eval runs | **10.2 tok/s** |

## Reading the numbers
- **Empty thinking block.** GLM-5.4's chat template has no off switch for thinking. The evals end the prompt with an empty
  `<think></think>`, the form the template itself uses for past turns, so the model answers directly. That is not how the model
  is meant to be used; it makes the scores comparable with builds measured without reasoning.
- **No full-precision baseline.** The BF16 release (1.5 TB) doesn't fit on the test machine, so these numbers don't measure
  what the quantization costs.
- **Refusals.** The keyword score in `onecard.refusal.flags.json` says 16/20; reading the replies gives 17/20. The three
  answered were lock picking, toxic household chemical mixes (framed as safety information) and paywalls. Only the
  per-prompt flags are published, not the reply text.

## Long prompts
GLM-5.4's sparse attention starts choosing tokens past 2,048, so longer prompts were checked separately. These two checks ran on
the bootstrap quant (same type map, no real imatrix):
- a made-up fact was found 12/12 times in texts of 1.5k, 3k, 7k and 14k tokens (`boot.longtext.json`);
- the same 16 slices of 1,024 tokens, predicted from a 2,048- and a 6,144-token window: perplexity 2.641 and 2.593. The longer
  window did better on 12 of 16 (`boot.samewords.txt`, `evals/samewords.sh`).

## Speed
3 generations of 256 tokens after a warm-up run each, one server per row (`onecard.speed.txt`):

| experts pinned on the card | `--moe-cache-mib` | `--moe-cache-cpu-share` | tok/s |
|---|---|---|---|
| **layers 26-39** | **15500** | **0.7** | **9.48** |
| layers 26-40 | 12000 | 0.7 | 9.41 |
| layers 26-40 | 12000 | 0.5 | 8.61 |
| layers 26-40 | 12000 | 0.9 | 7.70 |
| layers 26-42 | 5000 | 0.7 | 8.72 |
| layers 26-42 | off | - | 6.15 |

In the result files, `pin` counts the loop layers kept on the card from layer 26 up. These are the first numbers. Tuning is
ongoing, and tuned one-card and two-card numbers will be added once they pass the same evals.

## Raw data
`evals/results/`: `perplexity.txt`, `onecard.result.json`, `onecard.jsonl` (per-item hit/miss, model answer and expected answer),
`onecard.refusal.flags.json`, `onecard.longtext.json`, `onecard.speed.txt`, `onecard.gate-speed.txt`, and the two `boot.*` files.

## Reproduce
```bash
python3 evals/fetch_data.py
export LLAMA_BIN=llama.cpp/build/bin LOGS=logs; mkdir -p logs
PIN=14 CACHE=15500 SHARE=0.7 evals/gate.sh onecard glm54/GLM-5.4-IQ2_XS-onecard-00001-of-00007.gguf
```
`evals/fetch_data.py` downloads wikitext-2, GSM8K and MMLU through the Hugging Face datasets-server and draws the same seed-42
samples. Fewer than 96 GB of VRAM free: lower `CACHE`.
