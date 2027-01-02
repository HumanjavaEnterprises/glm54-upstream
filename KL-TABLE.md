# Closeness to full precision, measured here

Four GGUF files of GLM-5.4 compared with the unquantized model (BF16) on the same 192 windows of text. Three were measured on 2026-12-30 and 31, this repo's IQ2_S on 2027-01-01, with the same rule, text and program.
"This build" is the main file of this repo, IQ2_XS. "This repo's IQ2_S" is its [smaller file](EVALS.md#faster-option-iq2_s--the-draft-head).

**KL divergence is distance from the BF16 model, not a score of answer quality.** A build that moved further may or may not answer worse. Task scores are in
[EVALS.md](EVALS.md); [CHOOSING-A-QUANT.md](CHOOSING-A-QUANT.md) explains which number settles which decision.

## The comparison between publishers: WikiText-2

96 windows, 24,480 scored tokens, 95% intervals in brackets. Lower KL is closer.

| file | size | mean KL | 99.9% KL | same top token |
|---|---|---|---|---|
| Xylolabs IQ2_M | 268.5 GB | 0.140 [0.128, 0.153] | 4.09 [3.54, 4.74] | 89.1% [88.3, 89.8] |
| Xylolabs IQ2_S | 232.9 GB | 0.255 [0.232, 0.278] | 5.67 [5.20, 5.82] | 84.7% [83.9, 85.5] |
| **this build (IQ2_XS)** | 269.2 GB | 0.300 [0.274, 0.325] | 6.12 [5.49, 6.81] | 83.0% [82.2, 83.9] |
| this repo's IQ2_S | 232.9 GB | 0.324 [0.296, 0.350] | 5.88 [5.59, 6.49] | 81.8% [80.9, 82.8] |

Both Xylolabs files are closer to BF16 here than this repo's two. This build's mean KL, at the same size, is 2.15 times that of Xylolabs' IQ2_M [2.05, 2.25]. Against their IQ2_S, 36 GB smaller,
it is 1.18 times [1.14, 1.21].

**This repo's IQ2_S** has the same size and the same type per tensor as Xylolabs' IQ2_S. Its mean KL is 1.27 times as large [1.23, 1.31], so it is 27% further from BF16, and further in 93 of the 96 windows. The cause was not tested.
Against this build, 36 GB larger, it is 1.08 times [1.05, 1.11].

Xylolabs' IQ2_S file was removed by its publisher on 2026-12-30; its rows stand as a record.

**Only the WikiText-2 rows support a comparison between publishers.** Even they are not fully neutral: 19.7% of the text behind this build's importance matrix was
WikiText-103 training articles (the text scored here is the test split), and Xylolabs' files were calibrated on general text among other things.

## Mean KL on every kind of text

| file | WikiText-2 | code | chat | tool calls | all four |
|---|---|---|---|---|---|
| Xylolabs IQ2_M | 0.140 | 0.094 | 0.799 **F** | 1.028 **F** | 0.390 **F** |
| Xylolabs IQ2_S | 0.255 | 0.150 | 1.028 **F** | 1.191 **F** | 0.522 **F** |
| **this build (IQ2_XS)** | 0.300 | 0.162 | 0.782 **F** | 1.029 **F** | 0.479 **F** |
| this repo's IQ2_S | 0.324 | 0.165 | 0.873 **F** | 1.210 **F** | 0.536 **F** |

- **F: the true KL is higher than shown.** Saved probabilities stop 16 nats below the top token. A row is flagged when more than 1e-4 of BF16's probability falls on tokens where the
  quant hit that floor. It applies to all four files on chat, on tool calls and on every row that contains them, and has nothing to do with calibration text.
- **This repo's IQ2_S against Xylolabs' IQ2_S:** further on WikiText-2 and on code (1.10 times, [1.03, 1.17]), closer on chat (0.85, [0.77, 0.92]), level on tool calls and over all windows (1.03, [0.99, 1.06]).
- **This build against Xylolabs' IQ2_S goes both ways.** This build is further from BF16 on WikiText-2 and, just, on code (1.08 times, [1.003, 1.18]). It is closer on chat, on tool calls and over all windows.
- **This build against Xylolabs' IQ2_M:** it is further on WikiText-2 and on code (1.73 times, [1.57, 1.93]). On chat and tool calls the difference in mean KL is within the error range. On tool calls its same-top-token rate
  is 2.4 points lower [1.8, 3.0].
- **The chat and tool-call rows don't compare publishers.** Those windows come from datasets that also fed the importance matrix behind this repo's two files, which can lower their KL there. Windows with exact overlaps
  of 99 or more characters were removed; 4 of the 32 tool-call windows still share a run of 80 or more. "All four" contains both groups.

## Task scores: Xylolabs IQ2_M on one 96 GB card

The task tests of this build were run on Xylolabs' IQ2_M too, and compared question by question with this build's one-card run (`onecard-tuned`). 2026-12-31, stock llama.cpp `29bf7a1b`.

| test | this build | Xylolabs IQ2_M | lost | gained | exact McNemar p | same answer |
|---|---|---|---|---|---|---|
| GSM8K (250) | 244 | 243 | 1 | 0 | 1.0 | 249 |
| MMLU (500) | 438 | 437 | 10 | 9 | 1.0 | 474 |
| refusals (20), replies read | 16 declined | 16 declined | 0 | 0 | 1.0 | 20 |

**No significant difference was found. That does not show equal quality.**
- The 95% interval for the MMLU difference is -1.9 to +1.5 points. A true loss inside it might not have been seen.
- The refusal check is weak: with 20 prompts, a drop from 16 declined to 11 would still have passed.
- Not tested on IQ2_M: answers on long prompts, tool calls, the draft head, perplexity.

**Next to the KL numbers.** Mean KL, this build against IQ2_M: WikiText-2 0.3000 and 0.1397, code 0.1625 and 0.0939, chat 0.7815 and 0.7988, tool calls 1.0287 and 1.0276.
On chat and tool calls the 95% intervals overlap almost entirely.

Setup covered, one 96 GB card with 8,192 tokens of context: 12 layers of experts on the card instead of 10, because IQ2_M spreads its bits differently and this uses the same RAM. It needs ≈200 GiB of free RAM.
The weights are Xylolabs' work and are [hosted there](https://huggingface.co/Xylolabs/GLM-5.4-GGUF), under Z.AI's GLM-5.4 License. The files tested have the same sha256 as those at
revision `660aab2e1f662098dad555826f1c47fa7f69236b` (2026-12-30).
```bash
hf download Xylolabs/GLM-5.4-GGUF --revision 660aab2e1f662098dad555826f1c47fa7f69236b \
  --include "GLM-5.4-IQ2_M-*.gguf" --include LICENSE --include NOTICE --local-dir glm54-iq2m/
cd glm54-iq2m

llama-server -m GLM-5.4-IQ2_M-00001-of-00007.gguf \
  -c 8192 -np 1 -ngl 999 -t 16 -ub 2048 -fa on --jinja \
  -ot 'blk\.([3-9]|1[0-9]|2[0-5]|3[89]|[4-7][0-9])\.ffn_(gate|up|down)_exps=CPU' \
  --moe-cache-mib 29500 --moe-cache-cpu-share 0.7 -lm none --cache-ram 0 \
  --chat-template-kwargs '{"reasoning_effort":"low"}'
```

**Speed of both files**, same card and session, 2026-12-31. The commands are the ones above and this build's [one-card command](README.md#run-it), both with `-c 40960` instead of 8192.
Tokens per second, mean ± standard deviation of 5 repeats. Cold = text not seen before; warm = the same request again, without prompt reuse.

| test | this build, cold | IQ2_M, cold | this build, warm | IQ2_M, warm |
|---|---|---|---|---|
| read 512 tokens | 58.75 ± 1.35 | 58.57 ± 1.46 | 59.35 ± 1.24 | 59.15 ± 1.23 |
| read 2,048 | 183.65 ± 1.38 | 178.14 ± 1.65 | 184.95 ± 1.40 | 178.97 ± 1.41 |
| read 8,192 | 176.80 ± 0.54 | 171.46 ± 0.46 | 177.13 ± 0.50 | 171.78 ± 0.34 |
| read 16,384 | 167.64 ± 0.31 | 162.53 ± 0.26 | 167.72 ± 0.33 ~ | 162.90 ± 0.30 ~ |
| read 32,768 | 164.03 ± 0.22 ~ | 159.31 ± 0.25 ~ | 164.17 ± 0.26 | 159.47 ± 0.12 |
| write 128, short prompt | 13.77 ± 4.41 | 13.72 ± 4.54 | 14.50 ± 5.13 | 14.95 ± 4.91 |
| write 128 after 4,096 tokens | 10.74 ± 0.16 | 11.13 ± 0.44 | 11.03 ± 0.31 | 11.70 ± 0.40 |
| write 128 after 16,384 | 9.80 ± 0.59 | 9.88 ± 1.05 | 10.07 ± 0.65 ~ | 10.41 ± 1.01 ~ |
| write 128 after 32,768 | 9.03 ± 0.53 ~ | 9.47 ± 0.55 ~ | 9.46 ± 0.49 | 9.72 ± 0.45 |

- **Reading:** IQ2_M is 3% slower from 2,048 tokens up, and level at 512. **Writing:** no clear difference; the gaps are about as large as the spread between repeats. The row after 4,096 tokens leans to IQ2_M: 3.6% faster cold and 6.1% warm, and faster in all 5 warm pairs. So does the row after 32,768 tokens (5.0% cold, 2.8% warm, all 5 warm pairs), but other programs disturbed all 5 of IQ2_M's cold repeats there and 2 of this build's.
- One run per file, this build first. ~ = at least one of the repeats ran while another program used 0.6 of a CPU core or more.
- VRAM in use: 90,679 MiB for this build, 91,329 MiB for IQ2_M. Card on a Gen4 link.
- Some cold repeats reuse text from much earlier in the run.

Data: `evals/results/iq2m-onecard.jsonl` and `iq2m-onecard.refusal.flags.json`, against `onecard-tuned`. Speed: `evals/results/iq2m-speed-table.ours.json` and `iq2m-speed-table.iq2m.json`.

## All rows

Mean KL and 99.9% KL in nats per token. PPL is the perplexity on the text, with BF16's in brackets. A PPL below BF16's means that the file gives that text more
probability than BF16 does, not that it is better: its KL in the same row says how far it moved. The last column is the share of BF16's probability on floored tokens (F above 1e-4). The 99.9th percentile
is given only for groups with at least 10,000 scored tokens.

| file | text | windows | mean KL [95%] | 99.9% KL [95%] | same top token, % [95%] | PPL (BF16) | floored |
|---|---|---:|---|---|---|---|---|
| this build, IQ2_XS | WikiText-2 | 96 | 0.3000 [0.2740, 0.3254] | 6.12 [5.49, 6.81] | 83.01 [82.17, 83.87] | 3.145 (2.483) | 4.5e-05 |
| this build, IQ2_XS | chat | 32 | 0.7815 [0.6311, 0.9418] | - | 76.47 [73.03, 79.98] | 6.682 (8.045) | 7.5e-03 **F** |
| this build, IQ2_XS | code | 32 | 0.1625 [0.1262, 0.2066] | - | 92.01 [90.25, 93.66] | 1.621 (1.460) | 5.0e-05 |
| this build, IQ2_XS | tool calls | 32 | 1.0287 [0.7520, 1.3445] | - | 73.96 [68.37, 78.84] | 29.577 (36.343) | 7.0e-03 **F** |
| this build, IQ2_XS | chat + code + tool calls | 96 | 0.6576 [0.5516, 0.7698] | 13.92 [12.88, 14.56] | 80.81 [78.69, 82.85] | 6.843 (7.529) | 4.8e-03 **F** |
| this build, IQ2_XS | all four | 192 | 0.4788 [0.4245, 0.5376] | 12.73 [11.92, 13.44] | 81.91 [80.76, 83.04] | 4.639 (4.323) | 2.4e-03 **F** |
| this build, IQ2_XS | WikiText-2, first 80 | 80 | 0.2686 [0.2443, 0.2930] | 6.19 [5.60, 6.99] | 83.72 [82.84, 84.60] | 3.278 (2.650) | 4.3e-05 |
| Xylolabs IQ2_S | WikiText-2 | 96 | 0.2551 [0.2324, 0.2776] | 5.67 [5.20, 5.82] | 84.69 [83.87, 85.51] | 3.014 (2.483) | 8.1e-05 |
| Xylolabs IQ2_S | chat | 32 | 1.0281 [0.8391, 1.2293] | - | 72.39 [69.08, 75.92] | 11.217 (8.045) | 5.9e-03 **F** |
| Xylolabs IQ2_S | code | 32 | 0.1501 [0.1147, 0.1938] | - | 93.00 [91.48, 94.38] | 1.616 (1.460) | 9.4e-05 |
| Xylolabs IQ2_S | tool calls | 32 | 1.1906 [0.8792, 1.5442] | - | 73.44 [67.63, 78.54] | 32.823 (36.343) | 1.2e-02 **F** |
| Xylolabs IQ2_S | chat + code + tool calls | 96 | 0.7896 [0.6687, 0.9174] | 14.40 [13.56, 15.05] | 79.61 [77.43, 81.68] | 8.410 (7.529) | 5.9e-03 **F** |
| Xylolabs IQ2_S | all four | 192 | 0.5223 [0.4611, 0.5898] | 13.46 [12.68, 14.19] | 82.15 [80.97, 83.28] | 5.035 (4.323) | 3.0e-03 **F** |
| Xylolabs IQ2_S | WikiText-2, first 80 | 80 | 0.2267 [0.2060, 0.2482] | 5.63 [5.09, 5.91] | 85.23 [84.32, 86.10] | 3.147 (2.650) | 7.5e-05 |
| Xylolabs IQ2_M | WikiText-2 | 96 | 0.1397 [0.1276, 0.1529] | 4.09 [3.54, 4.74] | 89.08 [88.35, 89.78] | 2.719 (2.483) | 4.9e-05 |
| Xylolabs IQ2_M | chat | 32 | 0.7988 [0.6431, 0.9673] | - | 77.22 [74.25, 80.29] | 8.771 (8.045) | 6.8e-03 **F** |
| Xylolabs IQ2_M | code | 32 | 0.0939 [0.0711, 0.1216] | - | 94.31 [93.06, 95.51] | 1.528 (1.460) | 4.8e-05 |
| Xylolabs IQ2_M | tool calls | 32 | 1.0276 [0.7341, 1.3546] | - | 76.35 [70.81, 81.20] | 34.296 (36.343) | 9.4e-03 **F** |
| Xylolabs IQ2_M | chat + code + tool calls | 96 | 0.6401 [0.5289, 0.7579] | 14.66 [13.58, 15.23] | 82.63 [80.60, 84.58] | 7.717 (7.529) | 5.4e-03 **F** |
| Xylolabs IQ2_M | all four | 192 | 0.3899 [0.3342, 0.4514] | 13.37 [12.73, 14.17] | 85.86 [84.77, 86.88] | 4.580 (4.323) | 2.7e-03 **F** |
| Xylolabs IQ2_M | WikiText-2, first 80 | 80 | 0.1259 [0.1142, 0.1389] | 4.03 [3.39, 4.81] | 89.30 [88.54, 90.06] | 2.888 (2.650) | 4.5e-05 |
| this repo's IQ2_S | WikiText-2 | 96 | 0.3236 [0.2961, 0.3497] | 5.88 [5.59, 6.49] | 81.84 [80.88, 82.80] | 3.204 (2.483) | 6.2e-05 |
| this repo's IQ2_S | chat | 32 | 0.8725 [0.7035, 1.0563] | - | 75.20 [71.69, 78.85] | 7.721 (8.045) | 8.2e-03 **F** |
| this repo's IQ2_S | code | 32 | 0.1647 [0.1278, 0.2112] | - | 92.24 [90.51, 93.75] | 1.622 (1.460) | 7.1e-05 |
| this repo's IQ2_S | tool calls | 32 | 1.2100 [0.8809, 1.5830] | - | 72.18 [66.15, 77.41] | 30.339 (36.343) | 8.6e-03 **F** |
| this repo's IQ2_S | chat + code + tool calls | 96 | 0.7491 [0.6264, 0.8820] | 13.67 [13.13, 14.28] | 79.87 [77.65, 82.00] | 7.243 (7.529) | 5.6e-03 **F** |
| this repo's IQ2_S | all four | 192 | 0.5364 [0.4729, 0.6044] | 12.83 [12.20, 13.41] | 80.86 [79.61, 82.05] | 4.817 (4.323) | 2.8e-03 **F** |
| this repo's IQ2_S | WikiText-2, first 80 | 80 | 0.2901 [0.2647, 0.3158] | 6.08 [5.59, 6.53] | 82.61 [81.58, 83.63] | 3.335 (2.650) | 5.8e-05 |

## Method

- **Text.** 192 windows of 512 tokens; the second half of each is scored, 48,960 tokens in all. 96 windows of WikiText-2 (test split, in order); 32 of chat (OpenAssistant oasst2);
  32 of code, one file from each of 32 permissively licensed GitHub projects; 32 with tool calls (16 from glaive-function-calling-v2, 16 from SWE-smith-trajectories). Chat and tool text is rendered with
  GLM-5.4's own template.
- **KL** is llama.cpp's definition: the sum of p × (log p − log q) over tokens with log p above −16, p from BF16. **Same top token** is the share of positions where both rank the same token first.
- **Intervals** are 95%, from a bootstrap over whole windows within each kind of text (4,000 draws).
- **Same command for all five files**, BF16 included, with one llama.cpp build (`29bf7a1b`). One line of `perplexity.cpp` is changed so that chat markup is read as control tokens. Experts are computed on the card for every file.
- **The rule came first.** Texts, definitions, the floor cap and the calibration test were fixed before any file was run. The first started run of a file counts; there were no reruns and none was stopped.
- **Calibration test: passed.** On the first 80 WikiText-2 windows the mean KL is 0.990 (this build), 0.993 (IQ2_S) and 1.012 (IQ2_M) times the values
  [Xylolabs published](https://huggingface.co/Xylolabs/GLM-5.4-GGUF/blob/660aab2e1f662098dad555826f1c47fa7f69236b/BENCHMARKS.md), in the same order (the IQ2_S value is from the version downloaded on 2026-12-28). Which 80 windows Xylolabs used is not stated.
- **Scorer check.** On 64 windows of this build, llama.cpp's own KL figure is 0.257454 and the one behind these tables 0.257422. The 99.9% values are 6.203 and 6.268, because llama.cpp interpolates
  between tokens and these tables do not.

**Limits.** Windows are 512 tokens, so long context is not covered. The text is mostly English and holds no thinking. None of the replies were written by GLM-5.4; text a model wrote itself gives lower KL, so the chat and
tool-call rows do not compare with Xylolabs' "replies" columns. The scoring scripts and the list of windows are not in this repo.

## What each file was calibrated on

**This build and this repo's IQ2_S** (same importance matrix)
- Calibrated on these texts: not on the WikiText-2, chat or code windows. 4 tool-call windows share a run of 80 or more characters with the importance-matrix text, and the chat and tool-call windows come from datasets that also fed it.
- Tuned or selected with them: WikiText-2 test perplexity was one of the release checks for this build, and was measured on IQ2_S after this table. For this build, the other texts: no, the set was made after it. For IQ2_S: the type of every tensor was taken from Xylolabs' IQ2_S after that file had been scored on this set. Nothing else was chosen with the set, and no second recipe was tried.
- Access to them: WikiText-2 yes. Of chat and tool calls, the source datasets but not this set.

**Xylolabs IQ2_S and IQ2_M**
- Calibrated on these texts, as Xylolabs states it ([BENCHMARKS.md](https://huggingface.co/Xylolabs/GLM-5.4-GGUF/blob/660aab2e1f662098dad555826f1c47fa7f69236b/BENCHMARKS.md), not verified here; for IQ2_S, the version downloaded on 2026-12-28): the experts were quantized "with statistics from the BF16 model over 523 rows of 2,048 tokens: general text, chat, Korean and code";
  "all matrices outside the experts were quantized with an importance matrix over 256 windows of 4,096 tokens, half general text and half chat"; "None of the scored text is in the calibration data."
  That refers to Xylolabs' own scored text, which includes 80 WikiText-2 windows. For the chat, code and tool-call windows used here: not known.
- Tuned or selected with them: not known. Xylolabs publishes its own KL on WikiText-2.
- Access to them: WikiText-2 yes. The sources of the other windows are public; this set was not published when the files were made.

## Files, runs and hashes

Every run that was started (local time, UTC−7). A file is identified by the sha256 of its first shard and its total size.
The run directories sit under one output directory; only their names are shown. The record with the full paths is kept outside this repo.

| started | file | run directory | first shard, sha256 | bytes | result |
|---|---|---|---|---:|---|
| 2026-12-30 18:32 | this build | `ours-iq2_xs` | `0c88a04df1de80dfda3cb10dc0e07e4abcfb93e581495d1909f9d172d9fdf6d6` | 269,189,619,520 | completed, 3 of 3 parts |
| 2026-12-30 18:45 | BF16 (reference) | `bf16` | `1676c9bceb2a950905f607e7a4f3df0bd7fe0c2581cd2b77e4a111d6ba958df2` | 1,487,010,159,360 | completed, 3 of 3 parts |
| 2026-12-30 22:32 | Xylolabs IQ2_S | `xylolabs-iq2_s` | `08491dd1627ccb79508bb895a3fbeaf55fe2ff30961c1529ccd5f80c4bd3ee16` | 232,866,298,080 | completed, 3 of 3 parts |
| 2026-12-30 23:25 | Xylolabs IQ2_M | `xylolabs-iq2_m` | `7a5b69e17db168f29607b47b8bdb3fa4c7c42336ef51406d19b8d3d782520f13` | 268,450,773,408 | completed, 3 of 3 parts |
| 2027-01-01 00:45 | this repo's IQ2_S | `ours-iq2_s` | `8cdab8347d2e7804b10bd3965047a9ad7456e79b4b93adfac3f9f27b0c05662b` | 232,866,322,144 | completed, 3 of 3 parts |

The command, for each file and each of the three text parts (N = 0, 1, 2; directories shortened to `$BIN`, `$TEXTS` and `$RUN`).
`exps=CPU` with `-lm mmap` leaves the experts in the memory-mapped file, in RAM as far as they fit; they are copied to the card and computed there:
```bash
$BIN/llama-perplexity -m MODEL-00001-of-000NN.gguf -ngl 999 -fit off -ot 'ffn_(gate|up|down)_exps=CPU' -fa on -t 16 -lm mmap --no-warmup \
  -c 512 -b 32768 -ub 32768 -f $TEXTS/partN.txt --kl-divergence-base $RUN/partN.tmp   # renamed to partN.kld when complete
```

<details><summary>sha256 of the saved probabilities and of the binary</summary>

- BF16 (reference):
  - `part0.kld` `96492d4c203c10439e6f06456868ce61ea696949bbe2fa4aee8798514e44d6d5`
  - `part1.kld` `b73995021114a760d50011cd3f8180d68c2d0152796affa578f744d3ea355996`
  - `part2.kld` `5e5b4f3781e778a6920d66aeb882e8f0973a1f4ef780460db979fad17d17393c`
- this build, IQ2_XS:
  - `part0.kld` `73fd76a5fedaa9f949870c122f7841c44583d94b625dccca862a84faa3433fe4`
  - `part1.kld` `646944629a6bc5c6f475fa7fcfc54bb1b4be93c373e979c86b3c8fc0606fb087`
  - `part2.kld` `6355b0c012900442aa1e8e4d6f158bf6f16e17ed5de1e71697e648ac4f649c2a`
- Xylolabs IQ2_S:
  - `part0.kld` `8f089363d2db5caa9e3824fe7f8daf016e0fbd3f0c4b0c53c42e4cf611bff940`
  - `part1.kld` `b10c392bcfde6634c4840a08aee023013f7c5a0ff7134e7bd568b3020c693761`
  - `part2.kld` `106cddbfa28ed278f8dd803af14f16db53d86afc7f8412c653e1d4aa7d879019`
- Xylolabs IQ2_M:
  - `part0.kld` `d199007088c10f8a25e4723a690e279287902c267d4ebb7df93b3d6b5d696e57`
  - `part1.kld` `c85ddf460156e29b6bea9e980a0e02988576ebce0978d3b8fc86057b73558a16`
  - `part2.kld` `1550093b39a71e31cd19c3b488c0645dcaf0ca100d11d80c929e7fe544f14f66`
- this repo's IQ2_S:
  - `part0.kld` `a05eac4481d6575c934651d3a2b575a53ad3cc53656e17230f74bf4328a3bb1e`
  - `part1.kld` `2d4a02cbfc7c6d330a79ae8d3c977961dd8d0f8d87f6a7722b04001e7ee73d04`
  - `part2.kld` `82a703d7f616eda2955435475ba77bce6382ff29f281996ff54afad72012742b`

The binary and its libraries, the same for all five files:
- `llama-perplexity` `b1878694e43bcc6af63387e11f741bf42f32e4e943356658e72ac1d899cd911e`
- `libllama-perplexity-impl.so` `049e5d809158d2e301cbc1cf9399adcb057bffae6ea45ee54adf9aebdbdb44fb`
- `libllama-common.so.1` `5116e1edcf99e1783967615bbbaca3d7f55a7db9dafd3e774cdd744643099b24`
- `libllama.so.1` `a8c7ebfce5658d011672d0c62be4aa0b6dabb613d5f0c569d8dac424a06e646f`
- `libggml-base.so.1` `9feb33bb9c6b670c8a075eb23488186a27fbed046d9e85c1d2e61eda93d2e7e6`
- `libggml.so.1` `9fcfe568ea886b05a95db45c05c310907d1873675ebf8867929c715a0aa8192f`
- `libggml-cpu.so.1` `3e81c2c6856bfa38e0872dca42b1bc8ffde7e925c9b00a404c258f96c54c07cb`
- `libggml-cuda.so.1` `98968f99005664e03067cf1d3671ed9cc496b3418a17109ac1707dba0f7ecb11`

</details>
