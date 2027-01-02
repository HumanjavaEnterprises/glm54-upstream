# Security Policy

This project publishes **build tools** (`build/`, `evals/`) and **model weights** on Hugging Face. People run them on
machines that hold API keys, SSH keys and private data, so integrity and supply-chain reports are handled with
priority.

> **Use the latest version of the tools, and verify every download** (`sha256sum -c SHA256SUMS`). Fixes ship on
> `main` and in the Hugging Face repo's history.

## Reporting a vulnerability

**Report security issues privately. Do not open a public GitHub issue.**

- GitHub's **private vulnerability reporting**: Security tab → "Report a vulnerability" (preferred), or
- email **security@humanjava.com** with details and reproduction steps.

Include:
- A clear description and the impact (what an attacker could do).
- Steps to reproduce, or a proof of concept.
- The tool commit, the Hugging Face revision, and the llama.cpp commit used.

## In scope
- **Tampered or mismatched weights:** a file on Hugging Face whose hash doesn't match `SHA256SUMS`, or a GGUF that
  differs from what this repo's recipe produces.
- **Embedded content:** anything in the GGUF metadata beyond the model (unexpected strings, payloads), including
  the chat template.
- **The tools:** code execution, path traversal, or unbounded resource use when they parse a crafted file; any
  network access beyond `evals/fetch_data.py` (Hugging Face datasets-server) and the local llama-server the eval
  scripts talk to.
- **Supply chain:** this repo's CI, dependencies, or release process.

## Out of scope
- Vulnerabilities in llama.cpp itself (report to [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/security))
  or in Z.AI's model.
- Model *behavior*: jailbreaks, harmful or incorrect output, prompt injection. These are properties of the base model.
- Reports generated solely by automated scanners without a demonstrated impact.

## Good-faith safe harbor
No legal action will be pursued or supported against researchers who act in good faith, avoid privacy violations and
service disruption, and allow reasonable time to remediate before public disclosure.

## What's in the box (verify it yourself)

**The tools are small.** Python scripts using the standard library, `numpy`, `tokenizers`
(optional, to count calibration tokens) and llama.cpp's own `gguf-py`, plus shell wrappers around llama.cpp binaries. They read the paths given and write only
the outputs named.

**The weights are data, not code.** GGUF has no pickle and no executable sections. Every tensor was produced by
`llama-quantize` from Z.AI's BF16 release, with the type map in `build/recipes/` and the published imatrix.

**Provenance chain:**
1. `zai-org/GLM-5.4-BF16`, revision `a546af7b525aac32187222e5fcff6a67ed960a08` (GLM-5.4 License)
2. → `convert_hf_to_gguf.py` → BF16 GGUF
3. → `llama-quantize --imatrix <published imatrix> --tensor-type-file build/recipes/glm54-onecard-typemap.txt` (the main file, IQ2_XS) or `build/recipes/glm54-iq2s-typemap.txt` (the smaller file, IQ2_S)
4. → `llama-gguf-split --split-max-size 45G`
5. → the Hugging Face files, with `SHA256SUMS` published beside them.

Steps 2-4 ran on llama.cpp PR #35707 at `24cc58d7`, except that the IQ2_S file was split with the merged version. The merged version (`29bf7a1b`, release `b13688`) differs from it only
in the order of two `case` lines. The published files were loaded and tested on the merged version.

The recipe in [build/README.md](build/README.md) reproduces the build from the BF16 release.

**No third-party inference engine.** The build runs on stock upstream llama.cpp, built from source.
