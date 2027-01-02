# Faster CPU experts: a custom llama.cpp build

**Optional and temporary.** The normal way to run GLM-5.4 is stock llama.cpp, as on the [model card](https://huggingface.co/HumanjavaEnterprises/GLM-5.4-upstream-GGUF). Once a llama.cpp release is as fast on these types, that release replaces this build and this page is retired.

This build is for the one-card option with [IQ2_S and the draft head](https://huggingface.co/HumanjavaEnterprises/GLM-5.4-upstream-GGUF#faster-option-iq2_s--the-draft-head). It runs the 8,192-token command there (`-c 8192`) about 9% faster. The other commands on the card have not been measured with it.

Most of the model's routed experts sit in RAM, and many are computed on the CPU. At the llama.cpp commit used here, x86 CPUs run these types with AVX2 code. Two patches add AVX-512 versions, and a small third one takes one of them out again:

| patch | what it does | status |
|---|---|---|
| [ggml-org/llama.cpp #33331](https://github.com/ggml-org/llama.cpp/pull/33331) by [@r4c00nmumbling](https://github.com/r4c00nmumbling) | AVX-512 for the IQ2 and IQ3 types | open pull request |
| [`patches/llama.cpp-iq1_m-avx512.patch`](../patches/llama.cpp-iq1_m-avx512.patch) | AVX-512 for IQ1_M | pending upstream: no pull request yet |
| [`patches/llama.cpp-iq2_s-keep-avx2.patch`](../patches/llama.cpp-iq2_s-keep-avx2.patch) | keeps stock's AVX2 code for IQ2_S, which was as fast or faster on the test machine; adds IQ2_S and both IQ3 types to the self-test | only here |

The weights and the output stay the same. In tests the kernels gave bit-identical results to stock for every type they touch, and the replies on all 8 test tasks were the same as stock's, in every run.

## What it gains

One RTX PRO 6000 Blackwell Max-Q + 16-core Xeon w5-3525 (DDR5), the 8,192-token IQ2_S + draft head command from the model card, 2027-01-01. The build was made with the steps on this page. Decode speed on the second run of each prompt, mean of two server starts per build, tok/s:

| task | stock | all three patches | gain |
|---|---|---|---|
| short explanation (256 tokens) | 17.0 | 18.4 | +8.5% |
| Python class with tests (256 tokens) | 16.4 | 17.8 | +8.9% |
| history summary (256 tokens) | 18.0 | 19.4 | +7.7% |
| rename a variable in a file | 14.7 | 16.1 | +9.0% |
| add docstrings to a file | 14.0 | 15.3 | +9.6% |
| quote a text word for word | 19.2 | 20.9 | +8.9% |
| fix a small function | 15.7 | 17.0 | +8.0% |
| short essay | 16.2 | 17.5 | +8.4% |
| geometric mean | | | **+8.6%** |

- **How it was measured:** one card, server starts in the order patched, stock, stock, patched. A stock run that opened the session was left out, as planned beforehand; it is in the data file. The first run of each prompt gained 9.4%. Other programs disturbed none of the runs.
- **Evals:** GSM8K, MMLU and the refusal check were run on stock llama.cpp, not on this build.
- **Card memory** is the same as on stock.
- **One machine.** Other CPUs have not been measured, and the third patch may not help on them. The more experts sit on the card, the less there is to gain.

Timings and counts per task: [`evals/results/iq2s-onecard-kernels.tasks.json`](../evals/results/iq2s-onecard-kernels.tasks.json).

### Record: the same test with Xylolabs' IQ2_S

Measured on 2026-12-30 with the IQ2_S file that its publisher removed that day, and an earlier build with the same patches:

| task | stock | without the third patch | all three | gain of all three |
|---|---|---|---|---|
| short explanation (256 tokens) | 18.0 | 19.2 | 19.5 | +8.5% |
| Python class with tests (256 tokens) | 16.8 | 18.1 | 18.6 | +10.2% |
| history summary (256 tokens) | 17.9 | 19.2 | 19.6 | +9.7% |
| rename a variable in a file | 14.9 | 15.9 | 16.3 | +9.7% |
| add docstrings to a file | 13.9 | 14.9 | 15.4 | +10.3% |
| quote a text word for word | 19.6 | 21.0 | 21.2 | +8.1% |
| fix a small function | 16.4 | 17.6 | 18.1 | +10.5% |
| short essay | 17.4 | 18.4 | 18.7 | +7.7% |
| geometric mean | 16.8 | 17.9 | **18.3** | **+9.3%** |

- **How it was measured:** one session on one card, in the order stock, all three patches, without the third patch, stock. A stock run that opened the session was left out, as planned beforehand; it is in the data file. The stock column is the mean of the two stock runs, which agree within 1% on geometric mean. Runs with 0.6 or more of a CPU core in use by other programs were left out. An earlier session gave +8.8 and +9.0% on the tasks that had undisturbed runs.
- **Shares of the two kernel patches:** not measured in this session; #33331 alone gave about 2 to 4% in separate runs. The figures in this record are for the whole build, unless a column says otherwise.

Timings and counts per task: [`evals/results/iq2s-kernels.tasks.json`](../evals/results/iq2s-kernels.tasks.json).

## Does the CPU support it?

This must print `ok` and nothing else:

```bash
ok=1; for f in avx512f avx512bw avx512vl avx512vbmi avx512_vnni bmi2; do grep -qw $f /proc/cpuinfo || { echo "missing $f"; ok=0; }; done; [ $ok = 1 ] && echo ok
```

Without these features the build still works, but it runs the same CPU code as stock.

## Build

Linux, with git, CMake, a C++ compiler and the CUDA toolkit:

```bash
git clone https://github.com/HumanjavaEnterprises/glm54-upstream
git clone https://github.com/ggml-org/llama.cpp llama.cpp-glm54
cd llama.cpp-glm54
git checkout 29bf7a1b2

# 1. IQ2 / IQ3 kernels, at the tested version of #33331
git fetch origin 019b57a447bddb810aee6ddf28c66f0e17cca01c
git diff HEAD...019b57a447bddb810aee6ddf28c66f0e17cca01c | git apply

# 2. IQ1_M kernel
git apply ../glm54-upstream/patches/llama.cpp-iq1_m-avx512.patch

# 3. keep stock's code for IQ2_S
git apply ../glm54-upstream/patches/llama.cpp-iq2_s-keep-avx2.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=ON
cmake --build build -j $(nproc) --target llama-server test-quantize-fns
```

`GGML_NATIVE=ON` compiles for the CPU of the machine that builds it, so build on the machine that runs it. Patch 3 needs patch 1.

## Check

```bash
build/bin/test-quantize-fns -v | grep "dot product error"
```

Every line must say `ok`. The seven types that the patches add to this test are listed last: `iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs` and `iq3_s`. (Stock's own test skips them; patches 2 and 3 add them. `iq1_s` is there for comparison, no patch changes it.) On a CPU without these AVX-512 features, `ok` means that the result is correct, not that the new kernels are in use.

## Run

Use the 8,192-token IQ2_S + draft head command on the [model card](https://huggingface.co/HumanjavaEnterprises/GLM-5.4-upstream-GGUF#faster-option-iq2_s--the-draft-head) with one change: it runs inside the `glm54-iq2s/` model folder, so replace `llama-server` with the full path to this build. To print it, run `echo "$PWD/build/bin/llama-server"` in the `llama.cpp-glm54` folder.

## Going back to stock

Delete the `llama.cpp-glm54` folder and use a llama.cpp release. The model files stay as they are.
