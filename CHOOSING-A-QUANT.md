# Reading quant numbers: which ones settle which decision

Quantized model cards publish very different numbers: perplexity, KL divergence, benchmark scores, answer-agreement rates, tokens per second. None of them alone answers the question a reader has, which is whether this file will do the job on this hardware. This page says what each number measures, what it leaves out, and which decision it settles. It is written for anyone picking a GGUF of a large model, not only for this repo's files.

Terms used below. **BF16** is the original, unquantized model. **KV cache** is the memory a running model uses for the context window, on top of the file. **Prefill** is the phase in which the model reads the prompt, before the first output token. A **draft model** or **draft head** is a small helper that proposes tokens for the big model to accept or reject; it is meant to change speed, not quality, though an occasional answer can differ.

## Four steps, in order

1. **What fits.** File size plus KV cache at the context length actually needed, in VRAM, or in VRAM plus system RAM with experts offloaded. Offload costs speed but is how a 250 GiB mixture-of-experts file runs on one 96 GB card.
2. **How close it is to the original**, on text like the intended use: KL divergence against BF16, from one publisher who scored every candidate the same way.
3. **Whether it still does the task**: a benchmark or a format check on the actual kind of input, compared with the original's answers where those exist.
4. **How fast**, on the same class of card, at the same context, with any draft model labelled.

## The numbers, one by one

| Number | What it measures | What it leaves out | Comparable across publishers? |
|---|---|---|---|
| **Perplexity (PPL)** | How well the quant predicts a text, on its own | How close the quant is to the original. A quant can score a lower PPL than BF16 and still answer differently. The value depends entirely on the text set and context length. | Only on the same text set, context length, scored positions and binary. Otherwise no. |
| **KL divergence vs BF16** | How far the quant's next-token distribution is from the original's, averaged over a text | Whether the differences land on tokens that matter. The mean hides the tail; a 99.9th-percentile figure shows it. A small mean can still flip an answer on a hard step. | Yes, when the text set, scored positions, probability floor and units match. One publisher's two scoring programs differed by at most 1.1% where both ran. Large gaps usually keep their order across text sets; close quants can swap places from one text to another. |
| **Top-1 agreement / token flips** | How often the quant's most likely token matches the original's | Weighted toward the easy tokens that make up most of any text | Same conditions as KL. |
| **Benchmark score (MMLU, GSM8K, HumanEval)** | Whether the quant gets the task right | Whether it got it right the same way the original did. A score within noise can hide offsetting losses and gains. On 250 items the interval is about ±4 points near 88% and about ±2 near 98%. | Only with the same prompt format, sampling, item set and scorer. Two quants on the same items should be compared pair by pair, not score to score. |
| **Same-answer rate vs a reference** | Of the items the reference answered, how many this file answered the same way | Probability shifts that never change the answer | Needs the reference's per-item answers. When the reference is another quant rather than BF16, the rate says how similar two quants are, not how faithful either is. |
| **Behaviour checks (refusals, chat template, tool calls)** | Whether the file still follows the template, declines what the original declines, emits valid tool calls | Reasoning quality | Only as pass/fail with the prompts published. These can break without any benchmark score moving. |
| **Decode tokens per second** | Generation speed at a stated context | Prefill. Which card, binary, batch settings, cache type, and whether a draft model was used. | Only on the same hardware class with every setting stated. A number without the card and the context is not comparable. |
| **Prefill tokens per second, time to first token** | How long a long prompt takes before output starts | Decode speed | Same caveats as decode, plus the prompt length. |
| **File size** | Whether the weights fit | Everything about quality. GB and GiB get mixed: one file can be listed as 269 GB and 251 GiB. VRAM at a context is not a property of the file; it depends on cache type, batch size and offload placement. | Bytes compare. "VRAM needed" compares only with the settings stated. |

## Which number settles which decision

**Choosing between two quants of the same model.** KL against BF16, scored by one publisher on one text set, then the smallest file whose KL is acceptable. PPL alone misleads here; two quants can share a PPL and differ in KL. If no one publisher has scored both candidates, the ranking is a guess. For "acceptable", look at the gap between candidates and at the tail, not at the mean alone. Worked example from this model, using Xylolabs' KL table (cited in [EVALS.md](https://github.com/HumanjavaEnterprises/glm54-upstream/blob/main/EVALS.md)): at about 269 GB, their IQ2_M is closer to BF16 than this repo's build on all five texts they scored. Their IQ2_S, 36 GB smaller, trades places with this build depending on the text, and decoded faster on one card; it stands here as a record, because its publisher removed the file on 2026-12-30. A file's name and size do not settle it either: this repo's own IQ2_S has the same size and the same type per tensor as that one, and on WikiText-2 it is 27% further from BF16 (mean KL 0.324 against 0.255; the cause was not tested). Speed and task scores are separate questions: for this build and IQ2_M both are in [KL-TABLE.md](https://github.com/HumanjavaEnterprises/glm54-upstream/blob/main/KL-TABLE.md#task-scores-xylolabs-iq2_m-on-one-96-gb-card).

**Deciding whether a quant is good enough for a task.** KL cannot answer this. Use a benchmark on the task's kind of input, and look for a same-answer rate against the original, not only a score. In this repo, two different quants whose MMLU scores showed no significant difference (433 and 438 of 500) still gave different answers on 6.8% of the questions, while this build's own setups differ on 0 to 2 of 500. A workflow that needs reproducible behaviour should treat that as a different model.

**Choosing for one card or one memory budget.** Start from what fits at the needed context, counting the KV cache and any RAM offload. Among those, take the best KL. A file that does not fit at the needed context is not a candidate, whatever its numbers.

**Choosing for an agent, a coding tool or anything that parses the output.** Add behaviour checks: template honoured, tool calls valid, refusals unchanged. Prefer a KL table that includes code and tool-call text, not only prose.

**Choosing for speed.** Read the hardware line first. Compare decode and prefill at the same context length, and check whether the context was filled or only allocated. A draft model or speculative setting must be labelled, because it changes what is being measured.

## Signs a number should not be trusted

- PPL compared across different text sets, context lengths or binaries.
- "Lossless" or "no quality loss" with no reference measurement.
- A KL or PPL from one run with no file hash, binary version or text-set source.
- A publisher's calibration text overlapping the test text. Any quant built with an importance matrix is flattered on text that fed the matrix.
- A speed number without the card, the context length and whether a draft model was used.
- A quality number with no number from the original, or from a shared reference, to compare against.

## What this repo measures, and what it does not

**Published here**

- **Same-answer rate and flips on GSM8K (250 items) and MMLU (500 items)** between this build's setups, and between this build and two IQ2_S files with a draft head: this repo's own, and another publisher's (since removed by that publisher). The reference is another quant, not BF16, so these rates show similarity between setups, not fidelity to the original. Pair-by-pair significance is reported for the comparisons between files.
- **A refusal check** on 20 prompts a stock model usually declines, as pass counts per setup, with no BF16 baseline.
- **Speed of this repo's IQ2_S against this build**, both with the draft head: 41% faster over 8 tasks, which compares two different files, and a reading and writing table up to 32,768 tokens ([EVALS.md](https://github.com/HumanjavaEnterprises/glm54-upstream/blob/main/EVALS.md#faster-option-iq2_s--the-draft-head)).
- **Decode speed** on the named card: short prompts, 256 generated tokens, 8k context allocated but not filled. Plain and with the draft head, each labelled. In a separate run without the draft head: 128 tokens written after prompts of up to 32,768 tokens ([KL-TABLE.md](https://github.com/HumanjavaEnterprises/glm54-upstream/blob/main/KL-TABLE.md#task-scores-xylolabs-iq2_m-on-one-96-gb-card)).
- **Prefill speed** of this build and Xylolabs' IQ2_M on one card, prompts of 512 to 32,768 tokens, one run per file with 5 repeats (same table).
- **Perplexity** on the first 150 WikiText-2 test chunks, with the caveats above: 3.237 for this build, 3.298 for this repo's IQ2_S.
- **KL divergence against BF16, measured here**, for this build, this repo's IQ2_S, and Xylolabs' IQ2_S (since removed) and IQ2_M: 192 windows of 512 tokens, half WikiText-2 test and the rest chat, code and tool-call text, with 95% intervals, every started run and all hashes ([KL-TABLE.md](https://github.com/HumanjavaEnterprises/glm54-upstream/blob/main/KL-TABLE.md)). The rule was fixed before the runs, and calibration against the other publisher's numbers passed. On WikiText-2 the mean KL is 0.140 for IQ2_M, 0.255 for Xylolabs' IQ2_S, 0.300 for this build and 0.324 for this repo's IQ2_S. Compare publishers on the WikiText-2 rows only: the chat and tool-call text shares dataset families with this build's calibration set, and 19.7% of that set was WikiText-103 training text.
- **KL divergence from another publisher**, Xylolabs, cited with their file revision, for their files and this one. Its WikiText-2 column was reproduced here within 1.2%, the other columns were not.

**Not measured here, yet or at all**

- **BF16 answers on GSM8K and MMLU.** The original does not fit in the test machine's memory, so no same-answer rate against it exists.
- **Time to first token.** Not measured.
- **Tool calls.** Not tested on this build.

