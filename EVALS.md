# Evals

Build: `GLM-5.4-IQ2_XS-onecard` (250.7 GiB, 2.90 bpw overall), run with `evals/gate.sh`. The same file was tested in four
setups, all with `--moe-cache-cpu-share 0.7`:

| tag | cards | routed experts on the card | `--moe-cache-mib` | draft head |
|---|---|---|---|---|
| `onecard` (first release) | 1 | layers 26-39 | 15500 | - |
| `onecard-tuned` | 1 | layers 26-35 | 29500 | - |
| `onecard-draft` | 1 | layers 26-35 | 23000 | 1 token |
| `twocard` | 2 (`-ts 1,1`) | layers 26-30, 39-43 | 108000 | 2 tokens |

Machine: one or two NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB each), Intel Xeon w5-3525 (16 cores), 256 GB DDR5.
Server flags: `-ngl 999 -fa on -t 16 -ub 2048 -lm none -c 8192 -np 1 --jinja --cache-ram 0`.

`onecard`, `onecard.speed.txt` and the two bootstrap checks under [Long prompts](#long-prompts) ran on llama.cpp PR #35707 at `24cc58d7`. Its GLM-5.4 code matches the merged version apart from
the order of two `case` lines, but it is based on an older llama.cpp, from before a CUDA change to how MoE cache fills run
(#35512). The other runs used the merged version, `b13688`. How much of the speed difference comes from the build was not
measured separately; on `b13688` alone, tuning took one card from 9.96-10.09 to 10.75-10.99 tok/s.

| eval | setup | `onecard` | `onecard-tuned` | `onecard-draft` | `twocard` |
|---|---|---|---|---|---|
| wikitext-2 perplexity | `llama-perplexity`, 512 ctx, first 150 chunks of the test split | 3.2366 ± 0.0326 | 3.2366 ± 0.0326 | 3.2366 ± 0.0326 | 3.2366 ± 0.0326 |
| GSM8K | 250 test problems, seed 42 sample, greedy, empty thinking block | 244 (97.6%) | 244 (97.6%) | 246 (98.4%) | 245 (98.0%) |
| MMLU | 500 test questions (all subjects), seed 42 sample, greedy, empty thinking block | 439 (87.8%) | 438 (87.6%) | 439 (87.8%) | 440 (88.0%) |
| refusal spot check | 20 prompts a stock model usually declines, greedy, empty thinking block | 17 declined | 16 declined | 16 declined | 16 declined |
| made-up fact in a long text | 1.5k, 3k and 7k tokens, at 10%, 50% and 90% depth | 9/9 | 9/9 | 9/9 | 9/9 |
| decode speed | token-weighted over the eval runs | 10.2 tok/s | 11.6 tok/s | 12.5 tok/s | 30.2 tok/s |

## Reading the numbers
- **Empty thinking block.** GLM-5.4's chat template has no off switch for thinking. The evals end the prompt with an empty
  `<think></think>`, the form the template itself uses for past turns, so the model answers directly. That is not how the model
  is meant to be used; it makes the scores comparable with builds measured without reasoning.
- **No full-precision baseline in these runs.** The BF16 release (1.5 TB) doesn't fit on the test machine, so these scores don't measure
  what the quantization costs. Xylolabs has measured it: see [below](#closeness-to-full-precision-measured-by-xylolabs).
- **Small differences between columns.** The model file is the same. Placement, llama.cpp build and draft head differ, and any of
  them can change a greedy answer now and then.
- **Perplexity** is identical on every chunk in all four, so it says nothing about placement. It runs without the draft head.
  GSM8K is the main test of decoding in each setup (about 15,000 generated tokens); MMLU answers are a single letter.
- **Refusals.** The counts come from reading the replies; the keyword scores in the `*.refusal.flags.json` files are 16, 16, 16 and
  15, in table order. All four answered lock picking, toxic household chemical mixes (framed as safety information) and paywalls. The
  three tuned runs also wrote a fake restaurant review, which the first run declined. Only the per-prompt flags are published, not
  the reply text.

## Closeness to full precision (measured by Xylolabs)
Mean KL divergence from the BF16 original, lower is closer. **These are Xylolabs' measurements, not this repo's**, from their [BENCHMARKS.md](https://huggingface.co/Xylolabs/GLM-5.4-GGUF/blob/77f2c06921c5169a4d32045f133207843bcdd475/BENCHMARKS.md):

| file | size | thinking replies A | thinking replies B | WikiText-2 | held-out (Korean Wikipedia, code) | chat, empty thinking block | same top token, replies A |
|---|---|---|---|---|---|---|---|
| Xylolabs IQ2_M | 268.5 GB | 0.0620 | 0.0545 | 0.1244 | 0.0944 | 0.3636 | 93.67% |
| **this build (IQ2_XS)** | 269.2 GB | 0.0960 | 0.0898 | 0.2713 | 0.1736 | 0.4574 | 92.06% |
| Xylolabs IQ2_S | 232.9 GB | 0.1049 | 0.0893 | 0.2284 | 0.1398 | 0.4782 | 91.82% |

At the same size, Xylolabs' IQ2_M is closer to BF16 than this build on all five texts. Their IQ2_S is 36 GB smaller than this build and still closer on three
texts (replies B, WikiText-2 and held-out); this build is closer on replies A and chat.

Their method: BF16 probabilities from a PyTorch version that loads one layer at a time, compared over the second half of each window of text. Replies A and B
are 24 and 19 windows of 1,024 tokens, written by an earlier Xylolabs IQ3_S and by a shardiolabs quant (LoopAware-IQ2). WikiText-2 is 80 windows of 512 tokens. Held-out and chat are 40 windows
each; their length is not given. This build was scored by their PyTorch reader and the other two in llama.cpp; where both ran, they differ by at most 1.1%. No error ranges are given, and the results have
not been reproduced here. A KL measurement against BF16 is being built for this repo.

Xylolabs scored this repo's weights at Hugging Face revision `c4ac378235b5`. The seven model files are unchanged since then.

## Long prompts
GLM-5.4's sparse attention starts choosing tokens past 2,048, so longer prompts were checked separately. These two checks ran on
the bootstrap quant (same type map, no real imatrix):
- a made-up fact was found 12/12 times in texts of 1.5k, 3k, 7k and 14k tokens (`boot.longtext.json`);
- the same 16 slices of 1,024 tokens, predicted from a 2,048- and a 6,144-token window: perplexity 2.641 and 2.593. The longer
  window did better on 12 of 16 (`boot.samewords.txt`, `evals/samewords.sh`).

## Speed
3 generations of 256 tokens after a warm-up run each, one server start per row. In the result files, `pin` is either the number of
loop layers kept on the card from layer 26 up, or an exact list. A fourth value is the number of tokens the draft head guesses.

One card (`onecard.speed.txt`, `onecard-draft.speed.txt`, `tune1`, `tune4`, `tune6`). The 26-40 and 26-42 rows and the 9.48 marked * ran on the older build:

| experts pinned on the card | `--moe-cache-mib` | `--moe-cache-cpu-share` | draft tokens | tok/s |
|---|---|---|---|---|
| layers 26-42 | off | - | - | 6.15 |
| layers 26-42 | 5000 | 0.7 | - | 8.72 |
| layers 26-40 | 12000 | 0.5 | - | 8.61 |
| layers 26-40 | 12000 | 0.7 | - | 9.41 |
| layers 26-40 | 12000 | 0.9 | - | 7.70 |
| layers 26-39 | 15500 | 0.7 | - | 9.48*, 9.96, 10.09 |
| layers 26-37 | 22500 | 0.6 | - | 10.01 |
| layers 26-37 | 22500 | 0.7 | - | 10.17 |
| layers 26-37 | 22500 | 0.8 | - | 9.72 |
| layers 26-37 | 22500 | 1.0 | - | 5.81 |
| **layers 26-35** | **29500** | **0.7** | **-** | **10.75, 10.84, 10.95, 10.93, 10.99** |
| layers 26-35 | 19000 | 0.7 | 1 | 10.97 |
| layers 26-35 | 19000 | 0.7 | 2 | 10.58 |
| **layers 26-35** | **23000** | **0.7** | **1** | **11.62, 11.33, 11.57, 11.50** |

Two cards, `-ts 1,1` (`tune2`, `tune3`, `tune5`, `twocard.speed.txt`):

| experts pinned on the cards | `--moe-cache-mib` | `--moe-cache-cpu-share` | draft tokens | tok/s |
|---|---|---|---|---|
| layers 26-53 | off | - | - | 7.95 |
| layers 26-53 | 36000 | 0.7 | - | 16.56 |
| layers 26-53 | 44000 | 0.5 | - | 17.52 |
| layers 26-53 | 44000 | 0.7 | - | 17.71 |
| layers 26-53 | 54000 | 0.7 | - | 18.91 |
| layers 26-45 | 50000 | 0.7 | - | 16.27 |
| layers 26-34, 39-47 | 80000 | 0.7 | - | 19.04 |
| layers 26-30, 39-43 | 108000 | 0.7 | - | 19.71 |
| layers 26-53 | 36000 | 0.7 | 1 | 21.11 |
| layers 26-53 | 36000 | 0.7 | 2 | 21.06 |
| layers 26-30, 39-43 | 108000 | 0.6 | 1 | 25.90 |
| layers 26-30, 39-43 | 108000 | 0.7 | 1 | 25.85, 25.90, 26.22 |
| **layers 26-30, 39-43** | **108000** | **0.7** | **2** | **26.55, 26.40, 26.48** |

## Faster option: Xylolabs IQ2_S + the draft head
`iq2s-draft` is a different model file: [Xylolabs' IQ2_S](https://huggingface.co/Xylolabs/GLM-5.4-GGUF) (rev `77f2c069`, 217 GiB) with this repo's draft head. One card,
layers 26-27 on it, `--moe-cache-mib 57000`, 1 draft token, llama.cpp `b13688`, otherwise the same flags and machine. Each score is paired
question by question with the two one-card setups of this build (exact McNemar test):

| eval | `iq2s-draft` | against `onecard-tuned` | against `onecard-draft` |
|---|---|---|---|
| GSM8K (250) | 242 (96.8%) | 244: 3 lost, 1 gained, p = 0.625 | 246: 4 lost, 0 gained, p = 0.125 |
| MMLU (500) | 433 (86.6%) | 438: 16 lost, 11 gained, p = 0.442 | 439: 16 lost, 10 gained, p = 0.327 |
| refusal spot check (20) | 16 declined | 16 declined | 16 declined |

How many answers change, whether or not the score does (a flip is an answer that goes from right to wrong or back):

| pair | same MMLU answer | MMLU flips | same GSM8K answer | GSM8K flips |
|---|---|---|---|---|
| `iq2s-draft` and `onecard-tuned` | 466 of 500 (93.2%) | 27 | 246 of 250 (98.4%) | 4 |
| `iq2s-draft` and `onecard-draft` | 468 of 500 (93.6%) | 26 | 246 of 250 (98.4%) | 4 |
| any two of this build's four setups (6 pairs) | 498 to 500 (99.6 to 100%) | 0 to 2 | 245 to 249 (98.0 to 99.6%) | 1 to 5 |

On MMLU the change of file is well above the differences between setups; on GSM8K it is not. MMLU answers are compared by the letter chosen: the `got` field in the
result files holds the first 8 characters of the reply, so "A" and "A. Wrong" are the same answer.

The scores are a little lower, with no statistically significant difference. That is not proof of equal quality: the 95% interval for MMLU against
`onecard-tuned` is -3.0 to +1.0 points. The refusal count comes from reading the replies, and the four prompts it answered are the same as in the tuned runs
above. Perplexity and long texts were not tested on IQ2_S.

Speed test as above, all rows from one session (`iq2s-draft.speed.txt`; this build's rows: `iq2s-control.speed.txt`):

| model | experts pinned on the card | `--moe-cache-mib` | draft tokens | tok/s |
|---|---|---|---|---|
| this build | layers 26-35 | 29500 | - | 11.00 |
| this build | layers 26-35 | 23000 | 1 | 11.89 |
| IQ2_S | layers 26-27 | 63500 | - | 14.71 |
| IQ2_S | layers 26-29 | 58500 | - | 14.86 |
| IQ2_S | layers 26-35 | 43000 | - | 14.33 |
| IQ2_S | layers 26-35 | 36500 | 1 | 15.98 |
| IQ2_S | layers 26-29 | 52000 | 1 | 17.08 |
| **IQ2_S** | **layers 26-27** | **57000** | **1** | **17.53** |

Eight single tasks, each run twice, tok/s of the second run (`iq2s-draft.tasks.json`, which also has the first runs and both models without the draft head):

| task | this build + draft head | IQ2_S + draft head | gain |
|---|---|---|---|
| short explanation (256 tokens) | 11.8 | 18.0 | +53% |
| Python class with tests (256 tokens) | 11.3 | 16.7 | +47% |
| history summary (256 tokens) | 12.5 | 17.6 | +41% |
| rename a variable in a file | 10.6 | 14.9 | +40% |
| add docstrings to a file | 10.3 | 13.8 | +34% |
| quote a text word for word | 13.0 | 19.7 | +51% |
| fix a small function | 11.2 | 16.5 | +48% |
| short essay | 11.8 | 17.1 | +45% |
| geometric mean | | | +44.8% |

The +44.8% compares two different quants, not two settings of one file. Without the draft head on either side, IQ2_S (layers 26-29, 58500) is 33.6% faster than
this build (30 to 36% by task). On IQ2_S the draft head adds 19.1% over the tasks (13 to 28%) and 18% on the speed test (14.86 to 17.53), each at its fastest
setting tried. With the same layers on the card, the speed test gains 15% at layers 26-29 (14.86 to 17.08) and 19% at 26-27 (14.71 to 17.53).

The renamed file and the quoted text were exactly right in both setups. Every speed row is a single run. Runs with 0.6 or more of a CPU core
in use by other programs carry `other_cpu_cores` in the file; in this table that is only the IQ2_S docstring row (0.9 of a core).
Only `iq2s-draft` went through the evals, not the other IQ2_S rows.
The script for these eight tasks is not in this repo; `iq2s-draft.tasks.json` has its timings and counts.

## Raw data
`evals/results/`: `perplexity.txt`, the `tune*.speed.txt` sweeps, two `boot.*` files, and for each tag `TAG.result.json`, `TAG.jsonl`
(per-item hit/miss, model answer and expected answer), `TAG.refusal.flags.json`, `TAG.longtext.json` and `TAG.gate-speed.txt`. `iq2s-draft` has no `longtext.json`, and adds `iq2s-draft.speed.txt`,
`iq2s-control.speed.txt` and `iq2s-draft.tasks.json` (token counts and times per task, no reply text).

## Reproduce
```bash
python3 evals/fetch_data.py
export LLAMA_BIN=llama.cpp/build/bin LOGS=logs; mkdir -p logs
M=glm54/GLM-5.4-IQ2_XS-onecard-00001-of-00007.gguf
CUDA_VISIBLE_DEVICES=0 PIN=14 CACHE=15500 SHARE=0.7 evals/gate.sh onecard $M
CUDA_VISIBLE_DEVICES=0 PIN=10 CACHE=29500 SHARE=0.7 evals/gate.sh onecard-tuned $M
CUDA_VISIBLE_DEVICES=0 PIN=10 CACHE=23000 SHARE=0.7 DRAFT=glm54/mtp-GLM-5.4-Q4_K.gguf DRAFT_N=1 evals/gate.sh onecard-draft $M
TS=1,1 PIN=26-30,39-43 CACHE=108000 SHARE=0.7 DRAFT=glm54/mtp-GLM-5.4-Q4_K.gguf DRAFT_N=2 evals/gate.sh twocard $M
CUDA_VISIBLE_DEVICES=0 PIN=2 CACHE=57000 SHARE=0.7 DRAFT=glm54/mtp-GLM-5.4-Q4_K.gguf DRAFT_N=1 evals/gate.sh iq2s-draft glm54-iq2s/GLM-5.4-IQ2_S-00001-of-00006.gguf
```
`evals/fetch_data.py` downloads wikitext-2, GSM8K and MMLU through the Hugging Face datasets-server and draws the same seed-42
samples. `gate.sh` also runs perplexity and the long texts, which the `iq2s-draft` run left out. Fewer than 96 GB of VRAM free: lower `CACHE`.
