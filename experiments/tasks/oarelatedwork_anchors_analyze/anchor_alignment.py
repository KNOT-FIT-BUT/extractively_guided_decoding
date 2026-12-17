#!/usr/bin/env python3
"""OARelatedWork-anchors: gain of the misalignment fix by anchor alignment.

Splits the examples by whether the anchor starts / ends inside a word (the characters on both
sides of the edge are alphanumeric) and reports Hit (as in make_tables.py, pooled over the six
models) for greedy decoding: plain (config 2), ours without the fix (8) and with the fix (9).
The paper quotes the gain of 9 over 8 per group; the overall row reproduces the Hit values of
the main table. Copy behaviour: copy_behaviour.py.

    python anchor_alignment.py     # writes anchor_alignment.csv
"""
import csv
import unicodedata
from collections import defaultdict

import make_tables as mt

N = lambda x: unicodedata.normalize("NFC", x)
CFG = {mt.CONFIG_NUMBER[s]: s for s in mt.SELECTED}
CONFIGS = (2, 8, 9)
GROUPS = ["all", "both ends at word boundaries", "starts inside a word", "ends inside a word",
          "starts and ends inside a word"]


def group(text, anchor):
    text, anchor = N(text), N(anchor)
    a0 = text.find(anchor)
    a1 = a0 + len(anchor)
    s = a0 > 0 and text[a0 - 1].isalnum() and text[a0].isalnum()
    e = a1 < len(text) and text[a1 - 1].isalnum() and text[a1].isalnum()
    return GROUPS[1 + s + 2 * e]


def is_hit(pred, text, anchor):
    return (mt.safe_in(pred, text) and mt.safe_in(anchor, pred)
            and max(mt.side_words(pred, anchor)) <= mt.WINDOW)


rows = []
for skey, d in mt.load_runs().items():
    g = {i: group(*d["examples"][i]) for i in d["ids"]}
    hits = defaultdict(list)  # (group, config) -> [0/1], pooled over models and examples
    for c in CONFIGS:
        for m, _, _ in mt.MODELS:
            recs = d["runs"][(m, CFG[c])]
            for i in d["ids"]:
                text, anchor = d["examples"][i]
                h = is_hit(recs[i]["prediction"] or "", text, anchor)
                hits[(g[i], c)].append(h)
                hits[("all", c)].append(h)
    for gr in GROUPS:
        hit = {c: 100 * sum(hits[(gr, c)]) / len(hits[(gr, c)]) for c in CONFIGS}
        n = len(hits[(gr, 9)]) // len(mt.MODELS)
        rows.append({"subset": skey, "group": gr, "n_examples": n, "share_pct": round(100 * n / len(d["ids"]), 1),
                     **{f"hit_cfg{c}": round(hit[c], 2) for c in CONFIGS},
                     "fix_gain_9_vs_8": round(hit[9] - hit[8], 2)})
with open(mt.OUT_DIR / "anchor_alignment.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"{r['subset']:9s} {r['group']:30s} n={r['n_examples']:4d} ({r['share_pct']:4.1f}%)  "
          f"Hit plain {r['hit_cfg2']:5.2f}  no fix {r['hit_cfg8']:5.2f}  fix {r['hit_cfg9']:5.2f}  "
          f"gain {r['fix_gain_9_vs_8']:+6.2f}")
