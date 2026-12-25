#!/usr/bin/env python3
"""glm-calibration.py: Ergo's calibration set (sources and licences: deepseek-v41-upstream build/calibration/SOURCES.md)
re-rendered in GLM-5.4's chat format. Same chunks, same order.

  python3 -I glm-calibration.py ergo-calibration.txt OUT.txt [tokenizer.json]

Run llama-imatrix with --parse-special so the role markers become real control tokens.
"""
import hashlib, re, sys

SRC_MD5 = "4cb1b4bb751a25726be3c91db6bfd67a"
src, out = sys.argv[1:3]
raw = open(src, "rb").read()
if hashlib.md5(raw).hexdigest() != SRC_MD5:
    sys.exit(f"{src}: not the pinned Ergo calibration set")
s = raw.decode("utf-8")
s = re.sub(r"\n?Assistant<ctrl0><ctrl1><ctrl2>", "<|assistant|><think></think>", s)
s = re.sub(r"\n?CodeExecutor<ctrl0>(.*?)<ctrl100>\n?", r"<|observation|><tool_response>\1</tool_response>", s, flags=re.S)
s = re.sub(r"\n?User<ctrl0>", "<|user|>", s)
s = re.sub(r"\n?System<ctrl0>", "<|system|>", s)
s = re.sub(r"<ctrl100>\n(?=<\|)", "", s).replace("<ctrl100>", "")
left = re.findall(r"<ctrl\d+>", s)
assert not left, left[:5]
open(out, "w", encoding="utf-8").write(s)
print(f"{out}: {len(s.encode())} bytes, md5 {hashlib.md5(s.encode()).hexdigest()}")
print({k: s.count(k) for k in ("<|system|>", "<|user|>", "<|assistant|>", "<|observation|>")})
if len(sys.argv) > 3:
    from tokenizers import Tokenizer
    print("tokens", len(Tokenizer.from_file(sys.argv[3]).encode(s, add_special_tokens=False).ids))
