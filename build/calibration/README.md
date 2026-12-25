# Calibration text for the GLM-5.4 imatrix

The calibration set from [`ergo-upstream`](https://github.com/HumanjavaEnterprises/ergo-upstream/tree/main/build/calibration)
(sources, revisions and licenses in the
[`SOURCES.md`](https://github.com/HumanjavaEnterprises/deepseek-v41-upstream/blob/main/build/calibration/SOURCES.md) of
`deepseek-v41-upstream`), re-rendered in GLM-5.4's chat format by `glm-calibration.py`. Same chunks in the same order; only
the role markup changes, and assistant turns carry an empty `<think></think>` block.

```bash
python3 -I glm-calibration.py ergo-calibration.txt glm-calibration.txt /path/to/GLM-5.4-BF16/tokenizer.json
```
Input md5 `4cb1b4bb751a25726be3c91db6bfd67a` (checked). Output md5 `9ec1d4b5ee28ef2cdb22c0b36af85a1f`. Run
`llama-imatrix` with `--parse-special` so the role markers become the real control tokens.

Attribution: Wikipedia and WikiText content is CC BY-SA (Wikipedia contributors); the calibration text and the imatrix
derived from it carry that notice. The other sources are MIT, Apache-2.0 or CC0/BSD/ISC/Unlicense at the row level.
