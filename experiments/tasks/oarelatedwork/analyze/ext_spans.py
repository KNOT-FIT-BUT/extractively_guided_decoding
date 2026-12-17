#!/usr/bin/env python3
"""OARelatedWork: are the <ext>...</ext> spans verbatim copies of the material?

For the configurations whose prompt asks for <ext> tags (our method 4, 5, 8, 9 and Guidance 16),
counts the closed spans in the generated text with tags (output_special_tokens) and the share
that is an exact substring of the extractive context (context_document). Spans that are not
substrings only because they contain U+FFFD (the span starts or ends inside a multi-byte
character, whose bytes alone decode to the replacement character) are counted separately, as
are unclosed spans (a response cut by the token limit). Also counts the responses without any
<ext> tag.

    python ext_spans.py <merged results directory>   # writes ext_spans.csv
"""
import csv
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import make_tables as mt

mt.MERGED = Path(sys.argv[1])  # merged results directory of configurations 0-16

N = lambda x: unicodedata.normalize("NFC", x)
SPAN = re.compile(r"<ext>(.*?)</ext>", re.S)
rows = []
for mdir, display in mt.MODELS:
    for dp, _, fn in os.walk(mt.MERGED / mdir):
        if "output.jsonl" not in fn:
            continue
        c = mt.config_of_path(os.path.relpath(dp, mt.MERGED))
        if c not in (4, 5, 8, 9, 16):
            continue
        spans = verbatim = broken_char = unclosed = responses_with_spans = responses = no_tag = 0
        with open(os.path.join(dp, "output.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out = r.get("output_special_tokens") or r.get("raw_prediction") or ""
                ctx = N(r["context_document"])
                found = SPAN.findall(out)
                responses_with_spans += bool(found)
                responses += 1
                no_tag += "<ext>" not in out
                unclosed += out.count("<ext>") - len(found)
                for s in found:
                    spans += 1
                    ok = N(s) in ctx
                    verbatim += ok
                    broken_char += (not ok) and "\ufffd" in s
        rows.append({"model": display, "config": c, "responses": responses, "responses_without_tag": no_tag, "responses_with_spans": responses_with_spans, "closed_spans": spans,
                     "verbatim_pct": round(100 * verbatim / spans, 2) if spans else "",
                     "not_verbatim_only_broken_char": broken_char, "unclosed_spans": unclosed})
rows.sort(key=lambda r: ([m[1] for m in mt.MODELS].index(r["model"]), r["config"]))
with open(mt.OUT_DIR / "ext_spans.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"{r['model']:24s} cfg{r['config']:>2}  responses with spans {r['responses_with_spans']:4d}  closed spans {r['closed_spans']:6d}  "
          f"verbatim {r['verbatim_pct']}%  (+{r['not_verbatim_only_broken_char']} with U+FFFD)  unclosed {r['unclosed_spans']}")
