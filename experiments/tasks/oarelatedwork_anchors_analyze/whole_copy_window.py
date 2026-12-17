#!/usr/bin/env python3
"""OARelatedWork-anchors: when does copying the WHOLE text count as a (context-aware) Hit?
Supports the explanation of why EGD without the fix (config 8) has a higher paragraph Hit>=3
than EGD with the fix (config 9).

A prediction equal to the whole text is a Hit iff the text has at most WINDOW (10) words on each
side of the Anchor (make_tables.side_words of the text itself); it then also satisfies Hit>=1 and
Hit>=3, because it contains all words the text has on both sides. This is a property of the
dataset alone ("fits"). Per subset and length bin (same equal-count quintiles of the text length
in characters as context_length.py / table_context_length.md), and for all examples of the subset:

  n                       examples in the bin
  fits_pct                % of the examples whose whole text is within the Hit window
  per config c in 2 (plain greedy), 8 (EGD greedy, no fix), 9 (EGD greedy, with fix),
  averaged over the six models (% of the bin's examples):
    c_whole_pct           the prediction is the whole text (NFC, whitespace-stripped, as
                          anchor_only_behaviour.py / copy_behaviour.py)
    c_whole_hit3_pct      ... and it is a Hit>=3 (= whole copy of a text that fits)
    c_hit3_pct            Hit>=3 (as make_tables.py; equals context_length_bins.csv)
    c_hit3_not_whole_pct  Hit>=3 by a prediction that is not the whole text
    c_whole_share_of_hit3 % of the Hit>=3 hits that are whole-text copies (pooled over models)

    python whole_copy_window.py   # writes whole_copy_window.csv (log: whole_copy_window.log)
"""
import csv
import unicodedata

import numpy as np

import make_tables as mt

N = lambda x: unicodedata.normalize("NFC", x)
CFG = {mt.CONFIG_NUMBER[s]: s for s in mt.SELECTED}
SHOW = [2, 8, 9]
N_BINS = 5  # as context_length.py

data = mt.load_runs()
scores = mt.score_runs(data)
rows = []
for skey, _, _ in mt.SUBSETS:
    d = data[skey]
    ids = d["ids"]
    texts = [d["examples"][i][0] for i in ids]
    anchors = [d["examples"][i][1] for i in ids]
    length = np.array([len(t) for t in texts])
    edges = np.quantile(length, np.linspace(0, 1, N_BINS + 1))  # as context_length.py
    bins = np.clip(np.searchsorted(edges, length, side="right") - 1, 0, N_BINS - 1)
    fits = np.array([max(mt.side_words(t, a)) <= mt.WINDOW for t, a in zip(texts, anchors)])
    whole, hit3 = {}, {}
    for c in SHOW:
        sel = CFG[c]
        whole[c] = np.stack([[N(d["runs"][(m, sel)][i]["prediction"] or "").strip() == N(t).strip()
                              for i, t in zip(ids, texts)] for m, _, _ in mt.MODELS])
        hit3[c] = np.stack([scores[(m, sel)][f"{skey}_hit_ctx3"][0] for m, _, _ in mt.MODELS]) > 0
        # consistency: a whole copy is a Hit>=3 exactly when the text fits the window, except when the
        # prediction differs from the text in leading / trailing whitespace that the text does not have
        # (equal after strip(), but not a substring, so not a hit by make_tables.py)
        bad = np.argwhere(whole[c] & (hit3[c] != fits[None, :]))
        for j, k in bad:
            pred = d["runs"][(mt.MODELS[j][0], sel)][ids[k]]["prediction"] or ""
            assert not mt.safe_in(pred, texts[k]), f"{skey} cfg {c} {mt.MODELS[j][0]} {ids[k]}: whole-copy check"
        mt.log(f"{skey} cfg {c}: {len(bad)} whole copies (after strip) that are not substrings of the text")
    for b in list(range(N_BINS)) + ["all"]:
        idx = np.arange(len(ids)) if b == "all" else np.where(bins == b)[0]
        row = {"subset": skey, "bin": b,
               "lo_chars": int(length[idx].min()), "hi_chars": int(length[idx].max()),
               "n": len(idx), "fits_pct": round(100 * fits[idx].mean(), 4)}
        for c in SHOW:
            w, h = whole[c][:, idx], hit3[c][:, idx]
            row[f"cfg{c}_whole_pct"] = round(100 * w.mean(), 4)
            row[f"cfg{c}_whole_hit3_pct"] = round(100 * (w & h).mean(), 4)
            row[f"cfg{c}_hit3_pct"] = round(100 * h.mean(), 4)
            row[f"cfg{c}_hit3_not_whole_pct"] = round(100 * (h & ~w).mean(), 4)
            row[f"cfg{c}_whole_share_of_hit3"] = round(100 * (w & h).sum() / h.sum(), 4) if h.sum() else ""
        rows.append(row)

with open(mt.OUT_DIR / "whole_copy_window.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
for r in rows:
    print(f"{r['subset']:18s} bin {str(r['bin']):3s} {r['lo_chars']:>6}-{r['hi_chars']:<6} n={r['n']:4d} "
          f"fits {r['fits_pct']:6.2f}% | " + " | ".join(
              f"cfg{c}: whole {r[f'cfg{c}_whole_pct']:5.1f} whole&Hit3 {r[f'cfg{c}_whole_hit3_pct']:5.1f} "
              f"Hit3 {r[f'cfg{c}_hit3_pct']:5.1f} Hit3 not whole {r[f'cfg{c}_hit3_not_whole_pct']:5.1f}"
              for c in SHOW))
