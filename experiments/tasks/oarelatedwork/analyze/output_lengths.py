#!/usr/bin/env python3
"""OARelatedWork: length of the generated sections per model and configuration.

Median number of words of the generated text (prediction), share of responses that reached the
4,096-token limit, and share of degenerate responses (more than 50 words, fewer than 15% of them
distinct: repetition loops). Used to check whether Guidance's early stopping (see
../../guidance_analysis) shortens its outputs.

    python output_lengths.py <merged results directory>   # writes output_lengths.csv
"""
import csv
import json
import os
import statistics
import sys
from pathlib import Path

import make_tables as mt

mt.MERGED = Path(sys.argv[1])  # merged results directory of configurations 0-16

LIMIT = 4096
rows = []
for mdir, display in mt.MODELS:
    for dp, _, fn in os.walk(mt.MERGED / mdir):
        if "output.jsonl" not in fn:
            continue
        c = mt.config_of_path(os.path.relpath(dp, mt.MERGED))
        if c is None:
            continue
        words, at_limit, degenerate = [], 0, 0
        with open(os.path.join(dp, "output.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                w = (r.get("prediction") or "").split()
                words.append(len(w))
                at_limit += r["tokens"] >= LIMIT
                degenerate += len(w) > 50 and len(set(w)) / len(w) < 0.15
        n = len(words)
        rows.append({"model": display, "config": c, "median_words": statistics.median(words),
                     "at_token_limit_pct": round(100 * at_limit / n, 2), "degenerate_pct": round(100 * degenerate / n, 2)})
rows.sort(key=lambda r: ([m[1] for m in mt.MODELS].index(r["model"]), r["config"]))
with open(mt.OUT_DIR / "output_lengths.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"{r['model']:24s} cfg{r['config']:>2}  median words {r['median_words']:7.0f}  at limit {r['at_token_limit_pct']:5.1f}%  degenerate {r['degenerate_pct']:5.1f}%")
