"""Checks that the FactsGrounding judge verdicts used by make_tables.py / judge_agreement.py
cover all records of the six paper models and belong to the current responses: the grounding
judge quotes each sentence it evaluates, so the quoted sentences must occur in the response."""
import json, re, collections, sys
sys.argv = ["make_tables.py"]
import make_tables as mt
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"</?ext>", "", t)).strip().lower()
resp = {}
for l in open(mt.MERGED, encoding="utf-8"):
    if l.strip():
        d = json.loads(l); resp[str(d["id"])] = (d["model"], int(d["config_number"]), norm(d["prediction"] or ""))
paper = {m for m, _ in mt.MODELS}
for j, _ in mt.JUDGES:
    q = mt.quality_verdicts(mt.EVAL_DIR / "quality" / j / "api_results.jsonl")
    g = mt.grounding_verdicts(mt.EVAL_DIR / "grounding" / j / "api_results.jsonl")
    cont = mt.judge_contents(mt.EVAL_DIR / "grounding" / j / "api_results.jsonl")
    cov = collections.Counter(); tot = collections.Counter(); match = collections.Counter(); quoted = collections.Counter()
    for cid, (m, c, pred) in resp.items():
        if m not in paper: continue
        tot[(m, c)] += 1
        cov[(m, c, "q")] += cid in q; cov[(m, c, "g")] += cid in g
        try: ev = json.loads(cont.get(cid) or "")["evaluations"]
        except Exception: continue
        for e in ev:
            s = norm(e.get("sentence", ""))
            if len(s) < 20: continue
            quoted[(m, c)] += 1; match[(m, c)] += s in pred
    extra = {cid for cid in set(q) | set(g) if cid not in resp or resp[cid][0] not in paper}
    print(f"== judge {j}: verdicts for ids outside the six paper models/records (ignored): {len(extra)}")
    for (m, c) in sorted(tot):
        n = tot[(m, c)]
        print(f"  {m[:28]:28s} cfg {c:2d}: n={n} quality {cov[(m,c,'q')]:3d} grounding {cov[(m,c,'g')]:3d}  quoted sentences found in response {100*match[(m,c)]/max(1,quoted[(m,c)]):5.1f}% of {quoted[(m,c)]}")
