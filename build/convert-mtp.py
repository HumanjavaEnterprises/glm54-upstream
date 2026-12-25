"""convert-mtp.py SRC --mtp --outtype bf16 --outfile OUT.gguf: export GLM-5.4's draft head (layer 78) as its own GGUF.

llama.cpp's converter refuses --mtp for GLM-5.4. The head is a GLM-5.2-style block, which llama.cpp already runs, so this
writes it as that architecture (glm-dsa) without the loop settings. Set LLAMA to the llama.cpp tree.
"""
import os
import sys

sys.path.insert(0, os.environ["LLAMA"])
import convert_hf_to_gguf as convert  # noqa: E402
from conversion import glm  # noqa: E402

M, base = glm.GlmLoopModel, glm.GlmMoeDsaModel
M.model_arch = base.model_arch
M.no_mtp = False
M.supports_mtp_export = True
M.set_gguf_parameters = base.set_gguf_parameters
convert.main()
