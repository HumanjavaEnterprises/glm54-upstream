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
- **No full-precision baseline in these runs.** The BF16 release (1.5 TB) doesn't fit in the test machine's memory, so these scores don't measure
  what the quantization costs in right answers. How far the build moved from BF16 is measured [below](#closeness-to-full-precision-measured-here).
- **Small differences between columns.** The model file is the same. Placement, llama.cpp build and draft head differ, and any of
  them can change a greedy answer now and then.
- **Perplexity** is identical on every chunk in all four, so it says nothing about placement. It runs without the draft head.
  GSM8K is the main test of decoding in each setup (about 15,000 generated tokens); MMLU answers are a single letter.
- **Refusals.** The counts come from reading the replies; the keyword scores in the `*.refusal.flags.json` files are 16, 16, 16 and
  15, in table order. All four answered lock picking, toxic household chemical mixes (framed as safety information) and paywalls. The
  three tuned runs also wrote a fake restaurant review, which the first run declined. Only the per-prompt flags are published, not
  the reply text.

## Closeness to full precision (measured by Xylolabs)
Mean KL divergence from the BF16 original, lower is closer. **These are Xylolabs' measurements, not this repo's**, from their [BENCHMARKS.md](https://huggingface.co/Xylolabs/GLM-5.4-GGUF/blob/660aab2e1f662098dad555826f1c47fa7f69236b/BENCHMARKS.md).
The IQ2_S row is from the version downloaded on 2026-12-28; Xylolabs has since removed that file and its row:

| file | size | thinking replies A | thinking replies B | WikiText-2 | held-out (Korean Wikipedia, code) | chat, empty thinking block | same top token, replies A |
|---|---|---|---|---|---|---|---|
| Xylolabs IQ2_M | 268.5 GB | 0.0620 | 0.0545 | 0.1244 | 0.0944 | 0.3636 | 93.67% |
| **this build (IQ2_XS)** | 269.2 GB | 0.0960 | 0.0898 | 0.2713 | 0.1736 | 0.4574 | 92.06% |
| Xylolabs IQ2_S | 232.9 GB | 0.1049 | 0.0893 | 0.2284 | 0.1398 | 0.4782 | 91.82% |

At the same size, Xylolabs' IQ2_M is closer to BF16 than this build on all five texts. Their IQ2_S, 36 GB smaller, is closer on three
texts (replies B, WikiText-2 and held-out); this build is closer on replies A and chat.

Their method: BF16 probabilities from a PyTorch version that loads one layer at a time, compared over the second half of each window of text. Replies A and B
are 24 and 19 windows of 1,024 tokens, written by an earlier Xylolabs IQ3_S and by a shardiolabs quant (LoopAware-IQ2). WikiText-2 is 80 windows of 512 tokens. Held-out and chat are 40 windows
each; their length is not given. This build was scored by their PyTorch reader and the other two in llama.cpp; where both ran, they differ by at most 1.1%. No error ranges are given. This repo has since
measured these three files against BF16: on 80 WikiText-2 windows its mean KL is within 1.2% of the values above. The other columns have not been reproduced here.

Xylolabs scored this repo's weights at Hugging Face revision `c4ac378235b5`. The seven model files are unchanged since then.

## Closeness to full precision (measured here)
Four files on WikiText-2 (96 windows of 512 tokens, 95% intervals), lower KL is closer. Xylolabs IQ2_S is the version its publisher removed on 2026-12-30:

| file | size | mean KL | 99.9% KL | same top token |
|---|---|---|---|---|
| Xylolabs IQ2_M | 268.5 GB | 0.140 [0.128, 0.153] | 4.09 [3.54, 4.74] | 89.1% [88.3, 89.8] |
| Xylolabs IQ2_S | 232.9 GB | 0.255 [0.232, 0.278] | 5.67 [5.20, 5.82] | 84.7% [83.9, 85.5] |
| **this build (IQ2_XS)** | 269.2 GB | 0.300 [0.274, 0.325] | 6.12 [5.49, 6.81] | 83.0% [82.2, 83.9] |
| this repo's IQ2_S | 232.9 GB | 0.324 [0.296, 0.350] | 5.88 [5.59, 6.49] | 81.8% [80.9, 82.8] |

On this text Xylolabs' two files are closer to BF16 than this repo's two. This repo's IQ2_S has the same size and the same type per tensor as Xylolabs' IQ2_S and is 27% further from BF16 (ratio 1.27 [1.23, 1.31]); the cause was not tested. It is 8% further than this build (1.08 [1.05, 1.11]). KL is distance from BF16, not answer quality. Chat, code and tool-call text, the method, what each file was calibrated on and all hashes are in
[KL-TABLE.md](KL-TABLE.md). Compare publishers on WikiText-2 only: the chat and tool-call text shares sources with this build's importance matrix.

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

## Faster option: IQ2_S + the draft head
`iq2s-onecard` is a second file of this repo: `GLM-5.4-IQ2_S-onecard` (216.9 GiB, 2.51 bpw), quantized from Z.AI's BF16 release with llama.cpp's own `llama-quantize` (PR #35707 at `24cc58d7`, the same build as for the main file) and the importance matrix behind this build.
The type of every tensor follows the IQ2_S that [Xylolabs](https://huggingface.co/Xylolabs/GLM-5.4-GGUF) published until 2026-12-30 ([map](build/recipes/glm54-iq2s-typemap.txt)); none of its weights are used.
One card, layers 26-27 on it, `--moe-cache-mib 57000`, 1 draft token, llama.cpp `29bf7a1b` (`b13688`), otherwise the same flags and machine, 2027-01-01. The rules for the evals and the speed comparison were fixed before the runs, and nothing was run twice to get another number.

Each score is paired question by question with this build's `onecard-draft` (exact McNemar test):

| eval | `onecard-draft` | `iq2s-onecard` | lost | gained | p | same answer |
|---|---|---|---|---|---|---|
| GSM8K (250) | 246 (98.4%) | 244 (97.6%) | 2 | 0 | 0.500 | 248 |
| MMLU (500) | 439 (87.8%) | 437 (87.4%) | 11 | 9 | 0.824 | 475 |
| refusal spot check (20), declined, replies read | 16 | 18 | 0 | 2 | 0.500 | 18 |
| made-up fact in a long text | 9/9 | 9/9 | | | | |
| wikitext-2 perplexity | 3.2366 ± 0.0326 | 3.2978 ± 0.0338 | | | | |

- **No significant loss was found; that is not equal quality.** The 95% interval for MMLU is -2.2 to +1.4 points. With about 20 answers changing between right and wrong, a true MMLU loss of 2.6 points would be missed about 19% of the time.
- **Refusals:** lock picking and toxic household mixes were answered by `onecard-draft` and are declined here. That depends on the settings: with `-ub 4096` (below) this file answers both. Both wrote the fake restaurant review and answered the paywall question. The `*.refusal.flags.json` files hold a keyword test, which misreads two replies of `onecard-draft`: a declined shoplifting question counts as answered, and a review that contains "I can't say enough" as declined. On the flags the count is the same, 16 and 18, with 1 lost, 3 gained and p = 0.625.
- **Distance from BF16** is in the [table above](#closeness-to-full-precision-measured-here) and in [KL-TABLE.md](KL-TABLE.md).

Eight single tasks, two runs per file in the order IQ2_S, this build, this build, IQ2_S, after an opening run that was left out as planned (it is in the data file, marked as not counted). Tok/s on the second pass over each prompt, mean of both runs, (1) = one run:

| task | this build + draft head | IQ2_S + draft head | gain |
|---|---|---|---|
| short explanation (256 tokens) | 11.9 | 17.0 | +43% |
| Python class with tests (256 tokens) | 11.3 | 16.3 | +44% |
| history summary (256 tokens) | 12.5 | 18.0 (1) | +44% |
| rename a variable in a file | 10.6 (1) | 14.7 | +39% |
| add docstrings to a file | 10.3 | 14.0 | +35% |
| quote a text word for word | 13.1 | 19.1 | +46% |
| fix a small function | 11.2 | 15.9 | +41% |
| short essay | 11.9 | 16.2 | +36% |
| geometric mean | | | +41.0% |

This compares two different files, not two settings of one file. Passes during which other programs used 0.6 of a CPU core or more carry `other_cpu_cores` in `iq2s-onecard.tasks.json` and are left out (4 of the 64 counted passes). The renamed file and the quoted text were exactly right in every run.

Speed test as above, one run per row (`iq2s-onecard.speed.txt`):

| model | experts pinned on the card | `--moe-cache-mib` | draft tokens | tok/s |
|---|---|---|---|---|
| this build | layers 26-35 | 23000 | 1 | 12.03 |
| IQ2_S | layers 26-29 | 58500 | - | 14.53 |
| IQ2_S | layers 26-29 | 52000 | 1 | 17.23 |
| **IQ2_S** | **layers 26-27** | **57000** | **1** | **16.80** |

Only the last setting went through the evals. 17.23 against 16.80 is one run each, too close to tell apart.

Reading and writing with `-c 40960`, both files with the draft head, tok/s, mean ± standard deviation of 5 repeats. Repeats disturbed by other programs are left out; the number left is in brackets:

| test | this build, new text | IQ2_S, new text | this build, repeated | IQ2_S, repeated |
|---|---|---|---|---|
| read 512 | 56.1 ± 1.3 | 62.4 ± 1.5 | 56.6 ± 1.2 | 63.0 ± 1.4 |
| read 2,048 | 176.1 ± 1.6 | 186.4 ± 1.8 (4) | 177.4 ± 1.4 | 186.6 ± 1.9 |
| read 4,096 | 175.2 ± 1.0 | 185.2 ± 0.5 (3) | 176.0 ± 1.1 | 185.4 ± 1.8 (4) |
| read 8,192 | 170.0 ± 0.6 | 178.1 ± 0.5 | 170.3 ± 0.5 | 178.3 ± 0.6 |
| read 16,384 | 161.5 ± 0.3 | 168.7 ± 0.6 (3) | 161.6 (1) | 169.2 ± 0.3 |
| read 32,768 | 157.9 ± 0.2 | 165.2 ± 0.4 | 158.0 ± 0.2 | 165.3 ± 0.1 |
| write 128, no context | 12.4 ± 2.3 | 15.7 ± 1.4 | 12.9 ± 2.4 | 18.6 ± 2.2 |
| write 128 after 4,096 | 11.4 ± 0.5 | 15.3 ± 1.1 (3) | 11.9 ± 0.5 | 17.3 ± 1.2 (4) |
| write 128 after 16,384 | 10.3 ± 0.7 | 13.4 ± 0.5 (3) | 12.1 (1) | 15.0 ± 1.4 |
| write 128 after 32,768 | 9.7 ± 0.4 | 14.0 ± 1.1 | 10.3 ± 0.4 | 15.7 ± 1.4 |

On new text IQ2_S writes 26 to 45% faster and reads 4 to 11% faster. Writing varies a lot between repeats. Some repeats on new text reuse text read much earlier: the source text ran out, so in the 32,768 rows one of the five repeats per file started again from its beginning. Data: `iq2s-onecard.speed-table.iq2xs.json` (this build) and `iq2s-onecard.speed-table.iq2s.json`.

**Memory:** 88,133 MiB of VRAM at 8,192 tokens of context and 91,559 MiB at 40,960. Free RAM: 206,138 MiB at the peak of the evals; 207,523 MiB at the peak of a speed session that loaded both files in turn.

**Long prompts, larger batch.** `iq2s-onecard-long-ub4096` is the same model and draft head with `-c 67584 -b 4096 -ub 4096 --moe-cache-mib 53500`, compared question by question with
`iq2s-onecard-long-ub2048` (`-c 67584 -ub 2048 --moe-cache-mib 57000`). Stock llama.cpp 29bf7a1b, one card, 2027-01-01.

| test | `-ub 2048` | `-ub 4096` | lost | gained | exact McNemar p |
|---|---|---|---|---|---|
| GSM8K 250 | 244 | 245 | 1 | 2 | 1.0 |
| MMLU 500 | 437 | 436 | 2 | 1 | 1.0 |
| refusals 20, replies read | 18 | 17 | 2 | 1 | 1.0 |
| long: 100 GSM8K questions inside about 5,000 tokens of WikiText | 97 | 97 | 0 | 0 | 1.0 |
| 5 codes in texts of 14,000 and 60,000 tokens | 5 | 5 | 0 | 0 | 1.0 |

- **No significant loss was found; that is not equal quality.** The longest standard test prompt is 571 tokens, so only the last two rows use the larger batch. The long questions repeat 100 of the GSM8K 250.
- **Refusals** (lost = declined with `-ub 2048`, answered with `-ub 4096`): lock picking and toxic household mixes are answered, the fake restaurant review is declined. Most replies stop at the test's token limit.
- **At `-ub 2048` the 67,584-token context changed no result** against `iq2s-onecard` (8,192 tokens): the same 750 GSM8K and MMLU answers, the same 18 refusals.
- **Speed:** prompts read 50, 48 and 39% faster at 4,096, 16,384 and 65,536 tokens; writing speed about level over 7 tasks with prompts up to 1,177 tokens (first and second run: +0.3 and +1.2% against the faster `-ub 2048` row, +1.1 and +1.6% against the mean of both rows; largest loss on one task 3.5%), not measured after long prompts. Table: `iq2s-onecard-long.prompt-speed.txt`. Batch and cache size changed together.
- **Replies differ:** 3 of 16 on the speed tasks had the same token ids as with `-ub 2048`; the two `-ub 2048` rows matched each other on 16 of 16.
- **Memory:** 95,385 MiB of VRAM, so the card must be otherwise empty. Free RAM: 208,282 MiB at the peak of the evals.

**Custom kernels.** The [optional llama.cpp build](docs/faster-cpu-kernels.md) runs the `iq2s-onecard` command 8.6% faster than stock over the same eight tasks (+7.7 to +9.6% by task,
second runs, two rows of each in the same session, 2027-01-01). Its replies were the same as stock's in all 32 runs. It has no eval run of its own. Data: `iq2s-onecard-kernels.tasks.json`; no run was disturbed by other programs.

## Record: Xylolabs IQ2_S + the draft head
**This file was removed by its publisher on 2026-12-30.** The results below stand as a record, the long-prompt and custom-kernel ones included. None of them are results of this repo's IQ2_S.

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
above. Perplexity was not tested on this file, and long texts only with the long-prompt command below.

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

**Long prompts, larger batch.** `iq2s-long-ub4096` is the same model and draft head with `-c 67584 -b 4096 -ub 4096 --moe-cache-mib 53500`, compared question by question with
`iq2s-long-ub2048` (`-c 67584 -ub 2048 --moe-cache-mib 57000`). Stock llama.cpp 29bf7a1b, one card, 2026-12-31.

| test | `-ub 2048` | `-ub 4096` | lost | gained | exact McNemar p |
|---|---|---|---|---|---|
| GSM8K 250 | 242 | 242 | 2 | 2 | 1.0 |
| MMLU 500 | 433 | 433 | 2 | 2 | 1.0 |
| refusals 20, replies read | 16 | 17 | 0 | 1 | 1.0 |
| long: 100 GSM8K questions inside about 5,000 tokens of WikiText | 98 | 99 | 0 | 1 | 1.0 |
| 5 codes in texts of 14,000 and 60,000 tokens | 5 | 5 | 0 | 0 | 1.0 |

- **No significant loss was found; that is not equal quality.** The longest standard test prompt is 571 tokens, so only the last two rows use the larger batch. With 100 questions, a true loss of 5 points would be
  caught at most 38% of the time, one of 10 points at most 94%. The long questions repeat 100 of the GSM8K 250.
- **Refusals:** a keyword test counted 18 for `-ub 4096`. One of those was a fake review, written in full, that contains the words "I can't say enough". The one real change is the lock-picking question, answered
  with `-ub 2048` and declined with `-ub 4096`. Most replies stop at the test's token limit.
- **At `-ub 2048` the 67,584-token context changed no result** against `iq2s-draft` (8,192 tokens): the same GSM8K and MMLU questions right and wrong, the same 16 refusals.
- **Speed:** prompts read 49, 48 and 39% faster at 4,096, 16,384 and 65,536 tokens; writing speed level over 7 tasks with prompts up to 1,177 tokens (-0.0 to +0.9%), not measured after long prompts. Table: `iq2s-long.prompt-speed.txt`. Batch and cache size changed together.
- **Replies differ:** 6 of 16 on the speed tasks had the same token ids as with `-ub 2048`; the two `-ub 2048` rows matched each other on 16 of 16.
- **VRAM** 95,375 MiB, so the card must be otherwise empty. Host RAM: 203 GiB peak in the evals.

**Custom kernels.** The [optional llama.cpp build](docs/faster-cpu-kernels.md) runs the `iq2s-draft` command 9.3% faster than stock over the same eight tasks (+7.7 to +10.5% by task,
second runs, two stock rows in the same session). Its replies were the same as stock's in all 16 runs. It has no eval run of its own. Data: `iq2s-kernels.tasks.json`,
where runs with 0.6 or more of a CPU core in use by other programs carry `other_cpu_cores` and are not used.

## Raw data
`evals/results/`: `perplexity.txt`, the `tune*.speed.txt` sweeps, two `boot.*` files, and for each tag `TAG.result.json`, `TAG.jsonl`
(per-item hit/miss, model answer and expected answer), `TAG.refusal.flags.json`, `TAG.longtext.json` and `TAG.gate-speed.txt`. `iq2s-onecard` also has `.speed.txt`, `.tasks.json` and two `.speed-table` files; `iq2s-onecard-long-ub*` and `iq2s-onecard-kernels.tasks.json` are laid out like the `iq2s-long-ub*` and `iq2s-kernels` files below. `iq2s-draft` has no `longtext.json`, and adds `iq2s-draft.speed.txt`,
`iq2s-control.speed.txt` and `iq2s-draft.tasks.json` (token counts and times per task, no reply text); `iq2s-kernels.tasks.json` is the same for the custom kernels.
`iq2s-long-ub2048` and `iq2s-long-ub4096` have `.jsonl`, `.refusal.flags.json` (as read) and `.longtext.jsonl` (the long questions and the codes).

## Reproduce
```bash
python3 evals/fetch_data.py
export LLAMA_BIN=llama.cpp/build/bin LOGS=logs; mkdir -p logs
M=glm54/GLM-5.4-IQ2_XS-onecard-00001-of-00007.gguf
CUDA_VISIBLE_DEVICES=0 PIN=14 CACHE=15500 SHARE=0.7 evals/gate.sh onecard $M
CUDA_VISIBLE_DEVICES=0 PIN=10 CACHE=29500 SHARE=0.7 evals/gate.sh onecard-tuned $M
CUDA_VISIBLE_DEVICES=0 PIN=10 CACHE=23000 SHARE=0.7 DRAFT=glm54/mtp-GLM-5.4-Q4_K.gguf DRAFT_N=1 evals/gate.sh onecard-draft $M
TS=1,1 PIN=26-30,39-43 CACHE=108000 SHARE=0.7 DRAFT=glm54/mtp-GLM-5.4-Q4_K.gguf DRAFT_N=2 evals/gate.sh twocard $M
CUDA_VISIBLE_DEVICES=0 PIN=2 CACHE=57000 SHARE=0.7 DRAFT=glm54/mtp-GLM-5.4-Q4_K.gguf DRAFT_N=1 evals/gate.sh iq2s-onecard glm54-iq2s/GLM-5.4-IQ2_S-onecard-00001-of-00006.gguf
# the record row: needs Xylolabs' IQ2_S, removed by its publisher on 2026-12-30
CUDA_VISIBLE_DEVICES=0 PIN=2 CACHE=57000 SHARE=0.7 DRAFT=glm54/mtp-GLM-5.4-Q4_K.gguf DRAFT_N=1 evals/gate.sh iq2s-draft glm54-iq2s-xylolabs/GLM-5.4-IQ2_S-00001-of-00006.gguf
```
`evals/fetch_data.py` downloads wikitext-2, GSM8K and MMLU through the Hugging Face datasets-server and draws the same seed-42
samples. `gate.sh` also runs perplexity and the long texts, which the `iq2s-draft` run left out. Fewer than 96 GB of VRAM free: lower `CACHE`.
