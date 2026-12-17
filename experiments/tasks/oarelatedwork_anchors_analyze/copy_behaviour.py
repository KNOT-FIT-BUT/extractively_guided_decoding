#!/usr/bin/env python3
"""OARelatedWork-anchors: how the configurations copy (explains the drop without the fix).

Per subset and configuration (pooled over the six models; non-empty predictions only):
  whole_text   the prediction is the whole text (whitespace-stripped)
  at_limit     generation stopped at the token limit (512 for Olmo-3.1-32B-Instruct on the long
               texts, 4,096 otherwise; see README)
  from_start   the prediction starts at the beginning of the text (its first 40 characters
               are the first characters of the text)
  away         the prediction is a substring of the text, but none of its occurrences overlaps
               the anchor (the model copied a different part of the text)
Uses make_tables.py's loading.

    python copy_behaviour.py     # writes copy_behaviour.csv
"""
import csv
import unicodedata

import make_tables as mt

N = lambda x: unicodedata.normalize("NFC", x)
LIMIT = {("long", "allenai_Olmo-3.1-32B-Instruct"): 512}
DEFAULT_LIMIT = 4096
CFG = {mt.CONFIG_NUMBER[s]: s for s in mt.SELECTED}

data = mt.load_runs()
rows = []
for skey, d in data.items():
    for c, sel in CFG.items():
        n = whole = limit = start = away = 0
        for m, _, _ in mt.MODELS:
            lim = LIMIT.get((skey, m), DEFAULT_LIMIT)
            for i in d["ids"]:
                text, _ = d["examples"][i]
                r = d["runs"][(m, sel)][i]
                p = N(r["prediction"] or "").strip()
                if not p:
                    continue
                t = N(text).strip()
                n += 1
                whole += p == t
                limit += r["tokens"] >= lim
                start += t.startswith(p[:40])
                tn, an = N(text), N(d["examples"][i][1])
                if p in tn:
                    a0 = tn.find(an); a1 = a0 + len(an); k = tn.find(p); overlap = False
                    while k >= 0 and not overlap:
                        overlap = k < a1 and k + len(p) > a0
                        k = tn.find(p, k + 1)
                    away += not overlap
        rows.append({"subset": skey, "config": c, "n_nonempty": n, "whole_text_pct": round(100 * whole / n, 4),
                     "at_limit_pct": round(100 * limit / n, 4), "from_start_pct": round(100 * start / n, 4), "away_pct": round(100 * away / n, 4)})
with open(mt.OUT_DIR / "copy_behaviour.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"{r['subset']:9s} cfg{r['config']:>2}  whole text {r['whole_text_pct']:5.1f}%  at limit {r['at_limit_pct']:5.1f}%  "
          f"from start {r['from_start_pct']:5.1f}%  away from anchor {r['away_pct']:5.1f}%  (n={r['n_nonempty']})")
