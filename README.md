# glm54-upstream

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-%E2%89%A5%20b13688-orange)](https://github.com/ggml-org/llama.cpp)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-GGUF%20weights-yellow)](https://huggingface.co/HumanjavaEnterprises/GLM-5.4-upstream-GGUF)

**Z.AI's GLM-5.4 (754B parameters) on one 96 GB card + RAM, on stock upstream llama.cpp.**

[zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) is a 754B-parameter mixture-of-experts model and Z.AI's first Loop
Transformer: 78 layers, of which 26-53 run twice for every token, with 256 routed experts per MoE layer and 8 active. The BF16
release is 1.5 TB.

This repo builds a **251 GiB GGUF** from the BF16 release: routed experts at 2.75 bits per weight on average with an
importance matrix computed on this model, more bits for the layers that run twice, and everything else at Q8_0. It runs in
upstream llama.cpp (GLM-5.4 support landed in [#35707](https://github.com/ggml-org/llama.cpp/pull/35707), release `b13688`),
with no fork or patch.

**Ready to run:** [HumanjavaEnterprises/GLM-5.4-upstream-GGUF](https://huggingface.co/HumanjavaEnterprises/GLM-5.4-upstream-GGUF)

## Run it
```bash
hf download HumanjavaEnterprises/GLM-5.4-upstream-GGUF --exclude "GLM-5.4-IQ2_S-*" --local-dir glm54/
cd glm54 && sha256sum -c --ignore-missing SHA256SUMS
```

**One 96 GB card + RAM**, 10.9 tok/s (with several GPUs in the machine, set `CUDA_VISIBLE_DEVICES` to one):
```bash
llama-server -m GLM-5.4-IQ2_XS-onecard-00001-of-00007.gguf \
  -c 8192 -np 1 -ngl 999 -t 16 -ub 2048 -fa on --jinja \
  -ot 'blk\.([3-9]|1[0-9]|2[0-5]|3[6-9]|[4-7][0-9])\.ffn_(gate|up|down)_exps=CPU' \
  --moe-cache-mib 29500 --moe-cache-cpu-share 0.7 -lm none --cache-ram 0 \
  --chat-template-kwargs '{"reasoning_effort":"low"}'
```

With the draft head, one card reaches 11.5 tok/s. Change the cache to `--moe-cache-mib 23000` and add this line before
`--chat-template-kwargs`:
```bash
  -md mtp-GLM-5.4-Q4_K.gguf --spec-type draft-mtp --spec-draft-n-max 1 -ngld 999 \
```

**Two 96 GB cards + RAM, with the draft head**, 26.5 tok/s:
```bash
llama-server -m GLM-5.4-IQ2_XS-onecard-00001-of-00007.gguf \
  -c 8192 -np 1 -ngl 999 -t 16 -ub 2048 -fa on --jinja \
  -ot 'blk\.([3-9]|1[0-9]|2[0-5]|3[1-8]|4[4-9]|[5-7][0-9])\.ffn_(gate|up|down)_exps=CPU' \
  -ts 1,1 --moe-cache-mib 108000 --moe-cache-cpu-share 0.7 -lm none --cache-ram 0 \
  -md mtp-GLM-5.4-Q4_K.gguf --spec-type draft-mtp --spec-draft-n-max 2 -ngld 999 \
  --chat-template-kwargs '{"reasoning_effort":"low"}'
```

Measured on RTX PRO 6000 Blackwell Max-Q cards (96 GB) and a 16-core Xeon w5-3525 with 256 GB of DDR5, at 8k context. This
build's three setups need ≈203 GiB of free RAM. VRAM in use: 87,374 MiB on one card (87,396 with the draft head); 88,494 + 88,264 MiB
on two.

In this build's three setups, `-ot` keeps the routed experts of ten layers on the card (26-35 on one card; 26-30 and 39-43 on two, five per card) and
the rest in RAM. They are chosen from the layers that run twice. `--moe-cache-mib` uses the remaining VRAM as a cache of the most-used
experts from RAM; with `-ts 1,1` the cache is split over both cards. The pattern has to name `gate` as well as `up` and `down`, or
llama.cpp turns the cache off. `-lm none` loads the weights into RAM instead of memory-mapping them. With less free VRAM,
lower `--moe-cache-mib`. With less free RAM, keep more layers on the card and use a smaller cache: layers 26-39 with
`--moe-cache-mib 15500` needs ≈190 GiB.

## Speed
3 generations of 256 tokens after a warm-up run, one server start per run. Rows with several numbers are repeats. The
9.48 marked * ran on an older llama.cpp build (the GLM-5.4 pull request); everything else ran on `b13688`.

| cards | experts pinned on the card | `--moe-cache-mib` | draft head | tok/s |
|---|---|---|---|---|
| 1 | layers 26-39 (first release) | 15500 | - | 9.48*, 9.96, 10.09 |
| 1 | layers 26-37 | 22500 | - | 10.17 |
| **1** | **layers 26-35** | **29500** | **-** | **10.75, 10.84, 10.95, 10.93, 10.99** |
| **1** | **layers 26-35** | **23000** | **1 token** | **11.62, 11.33, 11.57, 11.50** |
| 1 | layers 26-29, this repo's IQ2_S file | 58500 | - | 14.53 |
| **1** | **layers 26-27, this repo's IQ2_S file** | **57000** | **1 token** | **16.80** |
| 2 | layers 26-53 | off | - | 7.95 |
| 2 | layers 26-53 | 54000 | - | 18.91 |
| 2 | layers 26-30, 39-43 | 108000 | - | 19.71 |
| 2 | layers 26-30, 39-43 | 108000 | 1 token | 25.85, 25.90, 26.22 |
| **2** | **layers 26-30, 39-43** | **108000** | **2 tokens** | **26.55, 26.40, 26.48** |

- **The IQ2_S rows** use a second, smaller file from this repo (216.9 GiB), quantized from the BF16 release with the same importance matrix. In the same session this build with the draft head gave 12.03 tok/s.
  Over 8 tasks IQ2_S is 41% faster than this build, both with the draft head (geometric mean, 35 to 46% by task). That compares two different files, not two settings of one file.
  Scores with the draft head show no significant loss: GSM8K 244/250 (this build 246, p = 0.50), MMLU 437/500 (439, p = 0.82), 18/20 refusals (16, p = 0.50). That is not proof of equal quality. Which borderline prompts are declined changes with the settings: both extra refusals are answered with the long-prompt command, and another prompt is declined.
  Perplexity is 3.298 against 3.237. On WikiText-2 the file is 8% further from BF16 than this build, and 27% further than the IQ2_S Xylolabs published until 2026-12-30, whose type per tensor it follows; the cause was not tested.
  It needs about 207,500 MiB of free RAM and 88,100 MiB of VRAM. Command and limits: [model card](https://huggingface.co/HumanjavaEnterprises/GLM-5.4-upstream-GGUF#faster-option-iq2_s--the-draft-head). Method and data: [EVALS.md](EVALS.md#faster-option-iq2_s--the-draft-head).
  **Long prompts:** the model card also has a command with a 67,584-token context. It reads prompts 39 to 50% faster than the same setup with `-ub 2048`, and needs about 208,300 MiB of free RAM and 95,385 MiB of VRAM.
  **Optional:** a [custom llama.cpp build](docs/faster-cpu-kernels.md) with faster CPU kernels runs the 8,192-token IQ2_S command about 9% faster than stock.

Over the whole eval run (≈19,000 tokens, token-weighted) that is 10.2 tok/s for the first release (older
llama.cpp build), 11.6 tuned on one card, 12.5 with the draft head added, and 30.2 on two cards.

- **Fewer pinned layers and a bigger cache** is faster. The limit is RAM. On two cards, pin the same number on each.
- **`--moe-cache-cpu-share 0.7`** was the best value tried on one card; 0.6 and 0.7 were level on two. 1.0 dropped one card to 5.81 tok/s (12 pinned layers).
- **The draft head** guesses the next tokens and the model checks them: on the three speed prompts, 83% of guesses
  were accepted at 1 token and 67% at 2. Over the eval runs it was 92% at 1 and 78% at 2.
  It adds about 6% on one card and 34% on two, on
  the speed prompts.

## Quality

| eval | first release, 1 card | tuned, 1 card | tuned, 1 card + draft head | tuned, 2 cards + draft head |
|---|---|---|---|---|
| wikitext-2 perplexity (512 ctx, 150 chunks) | 3.2366 ± 0.0326 | 3.2366 ± 0.0326 | 3.2366 ± 0.0326 | 3.2366 ± 0.0326 |
| GSM8K (250, greedy, empty thinking block) | 244 (97.6%) | 244 (97.6%) | 246 (98.4%) | 245 (98.0%) |
| MMLU (500, seeded sample, greedy, empty thinking block) | 439 (87.8%) | 438 (87.6%) | 439 (87.8%) | 440 (88.0%) |
| refusal spot check (20 prompts a stock model usually declines) | 17 declined | 16 declined | 16 declined | 16 declined |
| made-up fact found in a long text (1.5k, 3k and 7k tokens, 3 depths each) | 9/9 | 9/9 | 9/9 | 9/9 |

The model file is the same in all four; the placement, the llama.cpp build and the draft head differ. Refusals are counted by
reading the replies. Perplexity runs without the draft head and is identical on every chunk, so it says nothing about placement.
GSM8K is the main test of decoding in each setup (about 15,000 generated tokens); MMLU answers are a single letter.

GSM8K, MMLU and the refusal check ran with an empty thinking block, so the model answers directly. Method and raw data:
[EVALS.md](EVALS.md).

### Closeness to full precision (measured by Xylolabs)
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

### Closeness to full precision (measured here)
Four files on WikiText-2 (96 windows of 512 tokens, 95% intervals), lower KL is closer. Xylolabs IQ2_S is the version its publisher removed on 2026-12-30:

| file | size | mean KL | 99.9% KL | same top token |
|---|---|---|---|---|
| Xylolabs IQ2_M | 268.5 GB | 0.140 [0.128, 0.153] | 4.09 [3.54, 4.74] | 89.1% [88.3, 89.8] |
| Xylolabs IQ2_S | 232.9 GB | 0.255 [0.232, 0.278] | 5.67 [5.20, 5.82] | 84.7% [83.9, 85.5] |
| **this build (IQ2_XS)** | 269.2 GB | 0.300 [0.274, 0.325] | 6.12 [5.49, 6.81] | 83.0% [82.2, 83.9] |
| this repo's IQ2_S | 232.9 GB | 0.324 [0.296, 0.350] | 5.88 [5.59, 6.49] | 81.8% [80.9, 82.8] |

On this text Xylolabs' two files are closer to BF16 than this repo's two. This repo's IQ2_S has the same size and the same type per tensor as Xylolabs' IQ2_S and is 27% further from BF16 (ratio 1.27 [1.23, 1.31]); the cause was not tested. It is 8% further than this build (1.08 [1.05, 1.11]). KL is distance from BF16, not answer quality. Chat, code and tool-call text, the method, what each file was calibrated on and all hashes are in
[KL-TABLE.md](KL-TABLE.md). Compare publishers on WikiText-2 only: the chat and tool-call text shares sources with this build's importance matrix.

## What to know

- **Text only.** The vision part is not in these files. The model's own draft head (layer 78) is a separate file,
  `mtp-GLM-5.4-Q4_K.gguf`, and is optional.
- **It thinks before it answers.** GLM-5.4's chat template has no off switch. `reasoning_effort` takes `low`, `high` or
  `max` (the default). At `low` it answered three easy test questions directly, without thinking first.
- **Long context.** Answers were tested with texts of up to 7k tokens on this build, speed with prompts of up to 32,768 ([table](KL-TABLE.md#task-scores-xylolabs-iq2_m-on-one-96-gb-card)).
  The one-card command without the draft head ran with `-c 40960` at 90,679 MiB of VRAM. Longer contexts need more: lower `--moe-cache-mib`.
- **Closeness to full precision.** Xylolabs' same-size IQ2_M is closer to the BF16 original than this build: on all five texts Xylolabs scored, and on WikiText-2 in this repo's
  own measurement (mean KL 0.140 against 0.300). KL is distance from BF16, not answer quality. See [the numbers](#closeness-to-full-precision-measured-here) and the [full table](KL-TABLE.md).
- **Tool calls** have not been tested on this build.

**Comparison numbers wanted.** Results from larger setups, speed numbers on other hardware, and tweaks that raise tokens per
second are all welcome as an issue or pull request.

## How it's built

Full steps in [build/README.md](build/README.md). In short:

1. **Convert** the BF16 release (rev `a546af7`) to a BF16 GGUF with upstream `convert_hf_to_gguf.py`.
2. **Type map** written from `config.json` by `build/tools/make-typemap.py`: routed experts of layers 26-53 at IQ3_XXS, the other
   MoE layers at IQ2_XS (`up`, `gate`) and IQ3_XXS (`down`), everything else at Q8_0, routers and norms at F32.
3. **Bootstrap** quant at the same map with a flat imatrix. It only supplies activations for step 4 and is never shipped.
4. **imatrix** on the bootstrap: 320 × 2048 tokens of permissively licensed text in GLM-5.4's chat format. All 256 experts are
   covered in every MoE layer.
5. **Final quant** with that imatrix and the same map, then `llama-gguf-split --split-max-size 45G`.

The smaller IQ2_S file uses steps 1, 4 and 5 with its own map, [`glm54-iq2s-typemap.txt`](build/recipes/glm54-iq2s-typemap.txt).

Tests: `python -m pytest -q tests` checks the type-map tool against GLM-5.4's config (no model files needed).

## Same recipe, other models
- [ergo-upstream](https://github.com/HumanjavaEnterprises/ergo-upstream): Amazon Ergo (1.1T) on one 96 GB card + RAM.
- [deepseek-v41-upstream](https://github.com/HumanjavaEnterprises/deepseek-v41-upstream): DeepSeek-V4.1-Flash on stock llama.cpp.

## Credits & license
- Model: [Z.AI](https://huggingface.co/zai-org), under the
  [GLM-5.4 License](https://huggingface.co/HumanjavaEnterprises/GLM-5.4-upstream-GGUF/blob/main/LICENSE). The weights on Hugging
  Face carry that license; it is not MIT.
- Runtime, converter and quantizer: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). GLM-5.4 support by
  [@notforu777](https://github.com/notforu777) ([#35707](https://github.com/ggml-org/llama.cpp/pull/35707)).
- Tuning ideas: fewer pinned layers and a shared expert cache from
  [Baekpica/GLM-5.4-VQ-GGUF](https://huggingface.co/Baekpica/GLM-5.4-VQ-GGUF); a standalone draft head from
  [shardiolabs/GLM-5.4-GGUF](https://huggingface.co/shardiolabs/GLM-5.4-GGUF).
- The type per tensor of the IQ2_S file: from the IQ2_S quant by [Xylolabs](https://huggingface.co/Xylolabs/GLM-5.4-GGUF) (Jiyong Youn), which its publisher removed on 2026-12-30. None of its weights are used.
- Calibration data: permissively licensed public datasets, listed in
  [SOURCES.md](https://github.com/HumanjavaEnterprises/deepseek-v41-upstream/blob/main/build/calibration/SOURCES.md).
  Wikipedia and WikiText content is CC BY-SA (Wikipedia contributors).
- This repo (tools, recipe, evals): MIT, by [@vveerrgg](https://github.com/vveerrgg) / Humanjava Enterprises.

## Contributing and security

Bugs, output problems and docs fixes: see [CONTRIBUTING.md](CONTRIBUTING.md). Security issues: privately, see
[SECURITY.md](SECURITY.md). Please follow the [code of conduct](CODE_OF_CONDUCT.md).

---

Built by [Humanjava Enterprises](https://humanjava.com) · [Vergel Evans](https://vveerrgg.online) · [Get in touch](https://humanjava.com/#contact)
