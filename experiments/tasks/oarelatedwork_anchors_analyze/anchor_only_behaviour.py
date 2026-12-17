#!/usr/bin/env python3
"""OARelatedWork-anchors: what the Hit predictions look like, to explain the anchor-only share (AO)
and why ours without the fix (config 8) has the highest paragraph Hit>=3.

Per subset and configuration, pooled over the six models (so the AO here is hits-weighted and
differs slightly from the macro average over models in context_results.csv), over the Hit
predictions (original Hit, make_tables.py):
  hits_per_model     number of Hit predictions / 6
  whole_text_pct     the prediction is the whole text (whitespace-stripped; as copy_behaviour.py)
  from_start_pct     the prediction starts at the beginning of the text (its first 40 characters
                     are the first characters of the text; as copy_behaviour.py)
  anchor_only_pct    anchor-only (make_tables.py: no added word on either side although the
                     text has words there)
  exact_anchor_pct_of_ao  share of the anchor-only hits that are exactly the anchor string
                     (the rest only complete the words the anchor cuts)
  ctx3_whole_text_pct share of the Hit>=3 predictions that are the whole text
  ctx3_shortest_bin_pct share of the Hit>=3 predictions from the shortest length bin (quintile
                     edges as in length_analysis.py / context_length.py)
Per anchor-alignment group (as anchor_alignment.py: the anchor starts / ends inside a word):
  alignment_<group>_ao_pct_of_examples, alignment_<group>_ao_pct_of_hits

Explanation (see README): without the fix, the constraint allows only token sequences of the
source's own tokenization; echoing the anchor means copying its tokens from the prompt's
"Anchor:" line, which are tokenized separately and usually do not occur in the source's token
sequence, so the model cannot echo it and starts copying elsewhere (often at the text start),
overshooting. On the shortest paragraphs, copying the whole paragraph satisfies Hit>=3.
Per-bin Hit>=3 values: context_length_bins.csv (axis length, metric hit_ctx3).

    python anchor_only_behaviour.py   # writes anchor_only_behaviour.csv
"""
import csv
import unicodedata

import numpy as np

import make_tables as mt

N = lambda x: unicodedata.normalize("NFC", x)
CFG = {mt.CONFIG_NUMBER[s]: s for s in mt.SELECTED}
GROUPS = ["both ends at word boundaries", "starts inside a word", "ends inside a word",
          "starts and ends inside a word"]
N_BINS = 5


def group(text, anchor):  # as anchor_alignment.py
    text, anchor = N(text), N(anchor)
    a0 = text.find(anchor)
    a1 = a0 + len(anchor)
    s = a0 > 0 and text[a0 - 1].isalnum() and text[a0].isalnum()
    e = a1 < len(text) and text[a1 - 1].isalnum() and text[a1].isalnum()
    return GROUPS[s + 2 * e]


data = mt.load_runs()
rows = []
for skey, d in data.items():
    avail = {i: mt.side_words(*d["examples"][i]) for i in d["ids"]}
    grp = {i: group(*d["examples"][i]) for i in d["ids"]}
    length = np.array([len(d["examples"][i][0]) for i in d["ids"]])
    edges = np.quantile(length, np.linspace(0, 1, N_BINS + 1))
    bin_of = dict(zip(d["ids"], np.clip(np.searchsorted(edges, length, side="right") - 1, 0, N_BINS - 1)))
    for c, sel in CFG.items():
        st = dict(hits=0, whole=0, start=0, ao=0, exact=0, ctx3=0, ctx3_whole=0, ctx3_short=0)
        g_n = {g: 0 for g in GROUPS}
        g_hits = {g: 0 for g in GROUPS}
        g_ao = {g: 0 for g in GROUPS}
        for m, _, _ in mt.MODELS:
            recs = d["runs"][(m, sel)]
            for i in d["ids"]:
                text, anchor = d["examples"][i]
                g_n[grp[i]] += 1
                pred = recs[i]["prediction"] or ""
                if not (mt.safe_in(pred, text) and mt.safe_in(anchor, pred)):
                    continue
                lr = mt.side_words(pred, anchor)
                if max(lr) > mt.WINDOW:
                    continue
                p, t = N(pred).strip(), N(text).strip()
                whole = p == t
                st["hits"] += 1
                g_hits[grp[i]] += 1
                st["whole"] += whole
                st["start"] += t.startswith(p[:40])
                al, ar = avail[i]
                if lr == (0, 0) and (al or ar):
                    st["ao"] += 1
                    g_ao[grp[i]] += 1
                    st["exact"] += N(pred) == N(anchor)
                if lr[0] >= min(3, al) and lr[1] >= min(3, ar):
                    st["ctx3"] += 1
                    st["ctx3_whole"] += whole
                    st["ctx3_short"] += bin_of[i] == 0
        h = st["hits"]
        pct = lambda a, b: round(100 * a / b, 2) if b else ""
        row = {"subset": skey, "config": c, "hits_per_model": round(h / len(mt.MODELS), 1),
               "whole_text_pct": pct(st["whole"], h), "from_start_pct": pct(st["start"], h),
               "anchor_only_pct": pct(st["ao"], h), "exact_anchor_pct_of_ao": pct(st["exact"], st["ao"]),
               "ctx3_whole_text_pct": pct(st["ctx3_whole"], st["ctx3"]),
               "ctx3_shortest_bin_pct": pct(st["ctx3_short"], st["ctx3"]),
               "shortest_bin_max_chars": round(float(edges[1]), 1)}
        for g in GROUPS:
            key = g.replace(" ", "_")
            row[f"alignment_{key}_ao_pct_of_examples"] = pct(g_ao[g], g_n[g])
            row[f"alignment_{key}_ao_pct_of_hits"] = pct(g_ao[g], g_hits[g])
        rows.append(row)

with open(mt.OUT_DIR / "anchor_only_behaviour.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"{r['subset']:9s} cfg{r['config']:>2}  hits/model {r['hits_per_model']:6.1f}  whole {r['whole_text_pct']:5.1f}%  "
          f"from start {r['from_start_pct']:5.1f}%  AO {r['anchor_only_pct']:5.1f}% (exact {r['exact_anchor_pct_of_ao']}%)  "
          f"Hit>=3: whole {r['ctx3_whole_text_pct']}%, shortest bin {r['ctx3_shortest_bin_pct']}%")
    print("            AO % of hits by alignment: " + "; ".join(
        f"{g}: {r['alignment_' + g.replace(' ', '_') + '_ao_pct_of_hits']}" for g in GROUPS))
