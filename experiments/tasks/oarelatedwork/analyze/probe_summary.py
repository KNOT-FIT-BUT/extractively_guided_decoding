#!/usr/bin/env python3
"""Summary of the OARelatedWork constraint probe (probe_runs/<model>_s<k>of<K>.{jsonl,stats.jsonl}).

Per model (shards combined; configuration 8 = greedy, no fix): share of the sampled
examples in which the constraint
  activated   applied a mask at least once,
  intervened  changed the model's top token at least once (only these outputs differ from
              what the model writes with the same prompt and no constraint),
and how often the re-run reproduces the stored paper output (configuration 8 in the merged
results directory). Re-runs on other GPUs or with another attention kernel can differ.

    python probe_summary.py <merged results directory>   # prints the table and writes probe_summary.csv
"""
import csv
import sys
import glob
import json
from pathlib import Path

DIR = Path(__file__).resolve().parent
STORED = Path(sys.argv[1])  # merged results directory of configurations 0-16
CFG8 = "ext_dec_True/disable_sampling_True/fix_misalignment_False/case_insensitive_False/case_fold_False/speculate_limit_0"
MODELS = [("Qwen2.5-0.5B", "Qwen_Qwen2.5-0.5B-Instruct"), ("Llama-3.2-3B", "meta-llama_Llama-3.2-3B-Instruct"),
          ("Qwen3.5-9B", "Qwen_Qwen3.5-9B"), ("GPT-OSS-20B", "openai_gpt-oss-20b"),
          ("Olmo-3.1-32B", "allenai_Olmo-3.1-32B-Instruct"), ("Llama-3.3-70B", "meta-llama_Llama-3.3-70B-Instruct")]


def stored_outputs(mdir):
    for p in (STORED / mdir / CFG8 / "guidance_False" / "output.jsonl", STORED / mdir / CFG8 / "output.jsonl"):
        if p.exists():
            return {int(json.loads(l)["record_number"]): json.loads(l)["raw_prediction"] or "" for l in open(p) if l.strip()}
    return {}


rows = []
print(f"{'model':14s}   n  activated  intervened  reproduced  (stats without record / errors)")
for name, mdir in MODELS:
    recs, stats = {}, {}
    for f in sorted(glob.glob(str(DIR / "probe_runs" / f"{name}_s*of*.jsonl"))):
        if f.endswith(".stats.jsonl"):
            continue
        for l in open(f):
            if l.strip():
                d = json.loads(l)
                recs[int(d["record_number"])] = d
        sf = f[:-len(".jsonl")] + ".stats.jsonl"
        for l in open(sf) if Path(sf).exists() else []:
            if l.strip():
                s = json.loads(l)
                stats[int(s["record_number"])] = s
    if not recs:
        print(f"{name:14s} (no results)")
        continue
    common = sorted(set(recs) & set(stats))
    stored = stored_outputs(mdir)
    n = len(common)
    act = sum(stats[r]["activated_steps"] > 0 for r in common)
    itv = sum(stats[r]["intervened_steps"] > 0 for r in common)
    rep = sum((recs[r]["raw_prediction"] or "") == stored.get(r) for r in common)
    steps_ok = sum(stats[r]["steps"] == int(recs[r]["tokens"]) for r in common)
    rows.append({"model": name, "n": n, "activated_pct": 100 * act / n, "intervened_pct": 100 * itv / n,
                 "reproduced_pct": 100 * rep / n, "stats_steps_match_tokens": steps_ok,
                 "records_without_stats": len(set(recs) - set(stats)), "stats_without_records": len(set(stats) - set(recs))})
    print(f"{name:14s} {n:3d}  {100*act/n:8.1f}%  {100*itv/n:9.1f}%  {100*rep/n:9.1f}%  "
          f"({len(set(stats) - set(recs))} / steps==tokens for {steps_ok}/{n})")
if rows:
    with open(DIR / "probe_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
