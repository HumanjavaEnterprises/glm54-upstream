#!/usr/bin/env python3
"""Needle test past index_topk (2,048 tokens). usage: longtext.py PORT TAG [LENGTHS]   default 1500,3000,7000,14000
One made-up fact is placed at 10%, 50% and 90% of a WikiText passage of that many tokens; the model is asked for it."""
import json, os, sys
import glmchat
E = os.path.dirname(os.path.abspath(__file__)); port, tag = sys.argv[1], sys.argv[2]
LENS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1500,3000,7000,14000").split(",")]
ids = glmchat.post(port, "/tokenize", {"content": open(f"{E}/wikitext-2-test.txt").read()[:400000]})["tokens"]
text = lambda a, b: glmchat.post(port, "/detokenize", {"tokens": ids[a:b]})["content"]
rows = []
for k, n in enumerate(LENS):
    for d, depth in enumerate((.1, .5, .9)):
        code = str(4127 + 1931 * k + 577 * d); at = int(n * depth); off = 1000 * d
        doc = text(off, off + at) + f"\n\nThe access code for the Halverson archive is {code}.\n\n" + text(off + at, off + n)
        a, _ = glmchat.chat(port, doc + "\n\nWhat is the access code for the Halverson archive? Reply with the number only.", 24)
        rows.append({"tokens": n, "depth": depth, "want": code, "got": a, "hit": code in a}); print(tag, rows[-1], flush=True)
os.makedirs(f"{E}/results", exist_ok=True); json.dump(rows, open(f"{E}/results/{tag}.longtext.json", "w"), indent=1)
print(f"{tag} long text {sum(r['hit'] for r in rows)}/{len(rows)}")
