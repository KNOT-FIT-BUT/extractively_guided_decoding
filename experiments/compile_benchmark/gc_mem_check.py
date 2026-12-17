# Memory check: can Python's GC or copy-on-write of the inherited prefix tree change EGD+fix peak RSS?
# Qwen2.5-0.5B, 4 texts of the <=32k subset (25/50/75/100th length percentile). Each number = rss_in_child as
# in the benchmark (fork, gc.collect, malloc_trim, VmHWM reset). Variants of the EGD+fix compile:
#   bench      : as in the benchmark (tree inherited from the parent, GC on)
#   gc_off     : same, gc.disable() during the build
#   cow_tree   : only touch every node of the inherited tree (refcount writes) -> upper bound of COW cost
#   own_tree   : tree built inside the child BEFORE the peak reset (no inherited pages), GC on
# Note: only bench vs gc_off is meaningful. RSS counts shared and private pages alike, so
# copy-on-write cannot change it (and cannot inflate the benchmark's peaks); cow_tree measures the walker's own set.
# Run: python gc_mem_check.py "$PWD"   (output: analysis/gc_mem_check.txt)
import sys, gc
sys.path.insert(0, sys.argv[1]); import compile_benchmark as cb
import numpy as np, torch
from transformers import AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct"); eos = tok.eos_token_id; V = len(tok)
u2b = {v: k for k, v in cb.bytes_to_unicode().items()}
mk_map = lambda: cb.vocab_token_to_bytes(tokenizer=tok, token_id=list(range(V)), unicode_to_byte_map=u2b)
mk_tree = lambda at: cb.PrefixTree(list(zip(at, range(len(at)))))
ds = load_dataset(cb.DATASET, "no_longer_than_32k", split="train")
texts = sorted((ex["text"] for ex in ds), key=lambda t: len(t.encode())); del ds
picks = [texts[int(q * (len(texts) - 1))] for q in (0.25, 0.5, 0.75, 1.0)]
def prewarm():
    m = torch.ones(V, dtype=torch.bool); m[torch.tensor([0, 1])] = False
    np.zeros((1, (V + 31) // 32), dtype=np.int32); tok.encode("warm up", add_special_tokens=False)
prewarm(); gc.collect(); gc.freeze()
tree = mk_tree(mk_map()); gc.collect(); gc.freeze()
def walk(node, seen):
    stack = [node]
    while stack:
        n = stack.pop()
        if id(n) in seen: continue
        seen.add(id(n))
        d = getattr(n, "__dict__", None)
        kids = list(d.values()) if d else []
        if isinstance(n, dict): kids = list(n.keys()) + list(n.values())
        elif isinstance(n, (list, tuple)): kids = list(n)
        stack.extend(k for k in kids if isinstance(k, (dict, list, tuple)) or hasattr(k, "__dict__"))
    return None
def gc_off_build(t):
    gc.disable()
    try: return cb.build_fix(t, tree, eos)[:2]
    finally: gc.enable()
print("bytes  bench_MiB  gc_off_MiB  cow_tree_MiB  own_tree_MiB")
for t in picks:
    bench = cb.rss_in_child(lambda: cb.build_fix(t, tree, eos)[:2], prewarm)[0]
    off = cb.rss_in_child(lambda: gc_off_build(t), prewarm)[0]
    cow = cb.rss_in_child(lambda: walk(tree, set()), prewarm)[0]
    holder = {}
    def pre_own():
        prewarm(); holder["tree"] = mk_tree(mk_map()); gc.collect()
    own = cb.rss_in_child(lambda: cb.build_fix(t, holder["tree"], eos)[:2], pre_own)[0]
    print(f"{len(t.encode()):6d} {bench:10.1f} {off:11.1f} {cow:13.1f} {own:13.1f}", flush=True)
