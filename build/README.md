# Build: GLM-5.4 BF16 → one-card GGUF

Takes [zai-org/GLM-5.4-BF16](https://huggingface.co/zai-org/GLM-5.4-BF16) to a 251 GiB GGUF that runs on one 96 GB card +
RAM. CPU steps run with `CUDA_VISIBLE_DEVICES=`. Disk: 1.5 TB for the safetensors, 1.5 TB for the BF16 GGUF, ≈270 GB per
quant.

| step | tool | runs on |
|---|---|---|
| 1. download BF16 (rev `a546af7`) | `hf download zai-org/GLM-5.4-BF16 --revision a546af7b525aac32187222e5fcff6a67ed960a08` | network |
| 2. convert → BF16 GGUF | `convert_hf_to_gguf.py --outtype bf16 --split-max-size 50G` | CPU |
| 3. type map | `tools/make-typemap.py config.json > typemap.txt`, then again with `--check BF16-00001-of-N.gguf` | CPU |
| 4. bootstrap quant | `tools/make-uniform-imatrix.py` → `llama-quantize --imatrix uniform` at the final map | CPU |
| 5. calibration text | `calibration/glm-calibration.py` | CPU |
| 6. imatrix | `run-imatrix.sh BOOT CALIB OUT` (`llama-imatrix --parse-special -c 2048`) | 2 GPUs + RAM (as run; adjust `-ot` for one) |
| 7. final quant | `run-final-quant.sh`, then `llama-gguf-split --split --split-max-size 45G` | CPU |
| 8. smoke + evals | `smoke.sh`, then `../evals/gate.sh` | 1 GPU + RAM |

`run-cpu-chain.sh` runs steps 2-4 back to back and checks first that the download is complete. `run-final-quant.sh` takes
`LLAMA` (llama.cpp tree), `W` (work dir with `bf16/` and `typemap.txt`), `Q` (output dir) and `IMAT` (the imatrix from step 6;
default `$W/imatrix/GLM-5.4.imatrix.gguf`).

## The type map (`recipes/glm54-onecard-typemap.txt`)
`make-typemap.py` writes the map from `config.json`:
- GLM-5.4 runs layers 26-53 twice for every token, so an error there is applied twice. Their routed experts get **IQ3_XXS**.
- Routed experts of the other MoE layers: `up` and `gate` **IQ2_XS**, `down` **IQ3_XXS**.
- Everything else with two or more dimensions is **Q8_0** (attention and its sparse-attention indexer, shared expert, dense layers 0-2,
  embeddings, output).
- Routers, loop gates and norms stay **F32**.

Total 250.7 GiB, 2.90 bits per weight; the routed experts average 2.75. Change it with `--loop` and `--outer`. Every line is
anchored (`^name$`), because `--tensor-type-file` patterns are regex searches. `--check` proves the map covers every tensor
of the real GGUF with two or more dimensions.

## The smaller file: IQ2_S (`recipes/glm54-iq2s-typemap.txt`)
The same BF16 GGUF and the same imatrix with another map, 216.9 GiB, 2.51 bits per weight. No new bootstrap or calibration run is needed:
```bash
llama-quantize --max-buffer-size 2048 --imatrix GLM-5.4.imatrix.gguf --tensor-type-file recipes/glm54-iq2s-typemap.txt \
  BF16-00001-of-00033.gguf GLM-5.4-IQ2_S-onecard.gguf IQ2_S 32
llama-gguf-split --split --split-max-size 45G GLM-5.4-IQ2_S-onecard.gguf GLM-5.4-IQ2_S-onecard
```
The type of every tensor follows the IQ2_S that [Xylolabs](https://huggingface.co/Xylolabs/GLM-5.4-GGUF) published until 2026-12-30; none of its weights are used.

## Bootstrap (step 4)
`llama-quantize` refuses the 2-bit IQ types without an imatrix. `make-uniform-imatrix.py` writes a flat all-ones imatrix (the
same as no weighting), so the bootstrap is made at the final map and runs in the same placement. It only supplies
activations for step 6. Don't ship it.

## imatrix (step 6)
320 chunks × 2048 tokens (655k tokens); all 256 experts are covered in every MoE layer. The run stopped at a time limit
with 320 of 337 chunks done, and the last 17 were left out.

**Counting chunks:** `llama-imatrix` counts each chunk twice for the layers that run twice, so `chunk_count` in the file reads
640. `run-imatrix.sh` counts from block 3, which runs once, when it resumes.

## Draft head (optional)
GLM-5.4 ships a layer that guesses the next tokens (layer 78). llama.cpp's converter refuses to export it for GLM-5.4, but the
layer is built like GLM-5.2's, which llama.cpp already runs. `convert-mtp.py` writes it as its own GGUF under that architecture
(`glm-dsa`), and `make-draft.sh OUT.gguf` runs the export and quantizes it (experts Q4_K, the rest Q8_0; 7.2 GiB). Stock llama.cpp
loads it with `-md OUT.gguf --spec-type draft-mtp`. `make-draft.sh` takes `PY` (Python with llama.cpp's converter requirements),
`LLAMA` (llama.cpp tree), `SRC` (the BF16 safetensors), `W` (work dir with `bf16/`) and `QUANT` (path to `llama-quantize`).

## Checking llama.cpp's GLM-5.4 against transformers
Before the download, a tiny random GLM-5.4 was converted and its output compared with transformers. Short prompts match. On
prompts long enough for the sparse attention to start choosing tokens, the outputs differ by 1.6% (median), up to 9.5%. The likely
cause is near-ties in random weights, which is not proven. On the real weights, long prompts were checked in two other ways:
see [EVALS.md](../EVALS.md#long-prompts). An exact match with transformers on the real weights has not been tested.
