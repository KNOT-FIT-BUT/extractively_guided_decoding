# GC check: EGD+fix compile time with Python cyclic GC on vs off, Qwen2.5-0.5B, 5 texts of the
# <=32k subset (5/25/50/75/100th length percentile), median of 3. Run: python gc_check.py "$PWD" (output: analysis/gc_check.txt)
import sys, gc, time, statistics as st
sys.path.insert(0, sys.argv[1]); import compile_benchmark as cb
from transformers import AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct"); eos = tok.eos_token_id
u2b = {v: k for k, v in cb.bytes_to_unicode().items()}
allt = cb.vocab_token_to_bytes(tokenizer=tok, token_id=list(range(len(tok))), unicode_to_byte_map=u2b)
tree = cb.PrefixTree(list(zip(allt, range(len(allt)))))
ds = load_dataset(cb.DATASET, "no_longer_than_32k", split="train")
texts = sorted((ex["text"] for ex in ds), key=lambda t: len(t.encode()))
gc.freeze()
picks = [texts[int(q * (len(texts) - 1))] for q in (0.05, 0.25, 0.5, 0.75, 1.0)]
print("bytes   gc_on_ms  gc_off_ms  gc_on us/B  gc_off us/B  nofix_after_gc_ms")
for t in picks:
    res = {}
    for mode in ("on", "off"):
        v = []
        for _ in range(3):
            gc.collect(); gc.enable() if mode == "on" else gc.disable()
            _, _, a, b = cb.build_fix(t, tree, eos); v.append(a + b)
            gc.enable(); gc.collect()
        res[mode] = st.median(v) * 1e3
    nf = []
    for _ in range(3):
        gc.collect(); nf.append(cb.build_nofix(t, tok, eos)[2] * 1e3)
    n = len(t.encode())
    print(f"{n:6d} {res['on']:9.1f} {res['off']:10.1f} {res['on']/n*1e3:11.1f} {res['off']/n*1e3:12.1f} {st.median(nf):10.1f}")
