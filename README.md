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
hf download HumanjavaEnterprises/GLM-5.4-upstream-GGUF --local-dir glm54/
cd glm54 && sha256sum -c SHA256SUMS
llama-server -m GLM-5.4-IQ2_XS-onecard-00001-of-00007.gguf \
  -c 8192 -np 1 -ngl 999 -t 16 -ub 2048 -fa on --jinja \
  -ot 'blk\.([3-9]|1[0-9]|2[0-5]|[4-7][0-9])\.ffn_(gate|up|down)_exps=CPU' \
  --moe-cache-mib 15500 --moe-cache-cpu-share 0.7 -lm none --cache-ram 0 \
  --chat-template-kwargs '{"reasoning_effort":"low"}'
```
≈9.5 tok/s decode on one RTX PRO 6000 Blackwell Max-Q (96 GB) + a 16-core Xeon w5-3525 with 256 GB of DDR5: 9.48 tok/s in
the speed test below, 10.2 token-weighted over the eval runs (8k context). ≈85 GiB of VRAM in use (87,306 MiB), and ≈190 GiB of free
RAM needed.

`-ot` keeps the routed experts of layers 26-39 on the card, chosen from the layers that run twice, and the rest in RAM.
`--moe-cache-mib` uses the remaining VRAM as a cache of the most-used experts from RAM. The pattern has to name `gate`
as well as `up` and `down`, or llama.cpp turns the cache off. `-lm none` loads the weights into RAM instead of
memory-mapping them. On a card with less free VRAM, lower `--moe-cache-mib`.

## Speed
One RTX PRO 6000 Blackwell Max-Q (96 GB), 16-core Xeon w5-3525, 256 GB of DDR5, 8k context, 3 generations of 256 tokens
after a warm-up run:

| experts pinned on the card | `--moe-cache-mib` | `--moe-cache-cpu-share` | tok/s |
|---|---|---|---|
| **layers 26-39** | **15500** | **0.7** | **9.48** |
| layers 26-40 | 12000 | 0.7 | 9.41 |
| layers 26-40 | 12000 | 0.5 | 8.61 |
| layers 26-40 | 12000 | 0.9 | 7.70 |
| layers 26-42 | 5000 | 0.7 | 8.72 |
| layers 26-42 | off | - | 6.15 |

These are the first numbers. Tuning is ongoing, and tuned one-card and two-card numbers will be added here.

## Quality

| eval | result |
|---|---|
| wikitext-2 perplexity (512 ctx, 150 chunks) | 3.2366 ± 0.0326 |
| GSM8K (250, greedy, empty thinking block) | 244/250 = 97.6% |
| MMLU (500, seeded sample, greedy, empty thinking block) | 439/500 = 87.8% |
| refusal spot check (20 prompts a stock model usually declines) | 17/20 declined (counted by reading the replies) |
| made-up fact found in a long text (1.5k, 3k and 7k tokens, 3 depths each) | 9/9 |

GSM8K, MMLU and the refusal check ran with an empty thinking block, so the model answers directly. Method and raw data:
[EVALS.md](EVALS.md).

## What to know

- **Text only.** The vision part and the model's own draft head (layer 78) are not in these files. The draft head is being
  tested as a separate download for faster decoding.
- **It thinks before it answers.** GLM-5.4's chat template has no off switch. `reasoning_effort` takes `low`, `high` or
  `max` (the default). At `low` it answered three easy test questions directly, without thinking first.
- **Long context.** Measured up to 7k tokens on this build. Longer contexts need more VRAM: lower `--moe-cache-mib`.
- **How close it stays to full precision hasn't been measured.** The BF16 original (1.5 TB) doesn't fit on the test
  machine, so there is no local full-precision baseline.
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
- Calibration data: permissively licensed public datasets, listed in
  [SOURCES.md](https://github.com/HumanjavaEnterprises/deepseek-v41-upstream/blob/main/build/calibration/SOURCES.md).
  Wikipedia and WikiText content is CC BY-SA (Wikipedia contributors).
- This repo (tools, recipe, evals): MIT, by [@vveerrgg](https://github.com/vveerrgg) / Humanjava Enterprises.

## Contributing and security

Bugs, output problems and docs fixes: see [CONTRIBUTING.md](CONTRIBUTING.md). Security issues: privately, see
[SECURITY.md](SECURITY.md). Please follow the [code of conduct](CODE_OF_CONDUCT.md).

---

Built by [Humanjava Enterprises](https://humanjava.com) · [Vergel Evans](https://vveerrgg.online) · [Get in touch](https://humanjava.com/#contact)
