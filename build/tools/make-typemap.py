#!/usr/bin/env python3
"""make-typemap.py: the GLM-5.4 one-card type map, written from config.json.

  make-typemap.py CONFIG.json [--loop IQ3_XXS,IQ3_XXS] [--outer IQ2_XS,IQ3_XXS] [--check MODEL-00001-of-N.gguf] > typemap.txt

--loop / --outer = GATEUP,DOWN types for the routed experts. The loop layers run twice per token, so their error counts
twice and they get more bits. Everything else with 2+ dimensions is Q8_0; routers, loop gates, norms stay F32.
Lines are anchored (`^name$=type`) because llama-quantize matches them as regex searches. Sizes go to stderr.
--check compares the map with a real GGUF: every 2-D+ tensor covered, no extra lines, same element counts.
"""
import argparse, glob, json, math, os, re, sys

BPW = {"F32": 32, "Q8_0": 8.5, "Q4_K": 4.5, "IQ4_XS": 4.25, "Q3_K": 3.4375, "IQ3_S": 3.4375, "IQ3_XXS": 3.0625,
       "Q2_K": 2.625, "IQ2_S": 2.5, "IQ2_XS": 2.3125, "IQ2_XXS": 2.0625, "IQ1_M": 1.75}


def plan(c, loop, outer):
    c = c.get("text_config", c)
    H, L, E, F, D = (c[k] for k in ("hidden_size", "num_hidden_layers", "n_routed_experts", "moe_intermediate_size", "intermediate_size"))
    A, kv, qr = c["num_attention_heads"], c["kv_lora_rank"], c["q_lora_rank"]
    nope, rope, v = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    ih, idim, S = c["index_n_heads"], c["index_head_dim"], F * c["n_shared_experts"]
    lo, hi = c["loop_prelude_layers"], c["loop_prelude_layers"] + c["loop_layers"]
    rows = [("token_embd.weight", "Q8_0", c["vocab_size"] * H, "embd"), ("output.weight", "Q8_0", c["vocab_size"] * H, "embd")]
    for i in range(L):
        def add(name, ty, n, grp):
            rows.append((f"blk.{i}.{name}.weight", ty, n, grp))
        add("attn_q_a", "Q8_0", H * qr, "attn"); add("attn_q_b", "Q8_0", qr * A * (nope + rope), "attn")
        add("attn_kv_a_mqa", "Q8_0", H * (kv + rope), "attn")
        add("attn_k_b", "Q8_0", nope * kv * A, "attn"); add("attn_v_b", "Q8_0", kv * v * A, "attn")
        add("attn_output", "Q8_0", A * v * H, "attn")
        if c["indexer_types"][i] == "full":
            add("indexer.proj", "Q8_0", H * ih, "attn"); add("indexer.attn_k", "Q8_0", H * idim, "attn")
            add("indexer.attn_q_b", "Q8_0", qr * ih * idim, "attn")
        if i < c["first_k_dense_replace"]:
            for n in ("gate", "up", "down"):
                add(f"ffn_{n}", "Q8_0", H * D, "dense")
            continue
        gu, down = loop if lo <= i < hi else outer
        for n, ty in (("gate", gu), ("up", gu), ("down", down)):
            add(f"ffn_{n}_exps", ty, E * H * F, "exps"); add(f"ffn_{n}_shexp", "Q8_0", H * S, "shexp")
        add("ffn_gate_inp", "F32", E * H, "router")
    return rows


def gguf_2d(first):
    if os.environ.get("GGUF_PY"):
        sys.path.insert(0, os.environ["GGUF_PY"])
    import gguf
    out = {}
    for f in sorted(glob.glob(re.sub(r"-\d{5}-of-(\d{5})\.gguf$", r"-*-of-\1.gguf", first))) or [first]:
        for t in gguf.GGUFReader(f).tensors:
            if sum(1 for x in t.shape if x > 1) >= 2:
                out[t.name] = math.prod(int(x) for x in t.shape)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config"); p.add_argument("--check")
    p.add_argument("--loop", default="IQ3_XXS,IQ3_XXS"); p.add_argument("--outer", default="IQ2_XS,IQ3_XXS")
    a = p.parse_args()
    loop, outer = (tuple(x.upper().split(",")) for x in (a.loop, a.outer))
    for t in loop + outer:
        assert t in BPW, f"unknown type {t}"
    rows = plan(json.load(open(a.config)), loop, outer)
    if a.check:
        want, have = {r[0]: r[2] for r in rows}, gguf_2d(a.check)
        bad = [f"NOT IN MAP: {n}" for n in sorted(have.keys() - want.keys())]
        bad += [f"NOT IN GGUF: {n}" for n in sorted(want.keys() - have.keys())]
        bad += [f"SIZE {n}: map {want[n]}, gguf {have[n]}" for n in sorted(want.keys() & have.keys()) if want[n] != have[n]]
        print("\n".join(bad[:40]) or f"check ok: {len(have)} tensors", file=sys.stderr)
        sys.exit(bool(bad))
    tot, pe = {}, sum(r[2] for r in rows if r[3] == "exps")
    for name, ty, n, grp in rows:
        print(f"^{re.escape(name)}$={ty.lower()}")
        tot[grp] = tot.get(grp, 0) + n * BPW[ty] / 8 / 2**30
    print(" | ".join(f"{g} {v:.1f}" for g, v in sorted(tot.items())) + " GiB", file=sys.stderr)
    print(f"total {sum(tot.values()):.1f} GiB; experts {tot['exps']:.1f} GiB at {tot['exps'] * 2**33 / pe:.3f} bpw", file=sys.stderr)


if __name__ == "__main__":
    main()
