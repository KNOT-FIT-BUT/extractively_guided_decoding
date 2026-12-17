#!/usr/bin/env python3
"""Summary of constraint_probe.py runs (probe_runs/<model>_cfg8.{jsonl,stats.jsonl}; configuration 8 = greedy, no fix).

Per model and configuration: share of sampled examples in which the constraint
  activated   applied a mask at least once,
  intervened  changed the model's top token at least once (only these outputs differ
              from what the model writes with the same prompt and no constraint),
and how often the re-run reproduces the stored output of the paper run.

    python probe_summary.py      # prints the table and writes probe_summary.csv
"""
import csv
import json
from pathlib import Path

DIR = Path(__file__).resolve().parent
MERGED = DIR.parent / "results" / "merged_0_2_4_5_8_9_16.jsonl"
MODELS = [("Qwen2.5-0.5B", "Qwen_Qwen2.5-0.5B-Instruct"), ("Llama-3.2-3B", "meta-llama_Llama-3.2-3B-Instruct"),
          ("Qwen3.5-9B", "Qwen_Qwen3.5-9B"), ("GPT-OSS-20B", "openai_gpt-oss-20b"),
          ("Olmo-3.1-32B", "allenai_Olmo-3.1-32B-Instruct"), ("Llama-3.3-70B", "meta-llama_Llama-3.3-70B-Instruct")]

stored = {}
with open(MERGED) as fh:
    for line in fh:
        d = json.loads(line)
        if int(d["config_number"]) == 8:
            stored[(d["model"], int(d["config_number"]), int(d["record_number"]))] = d["raw_prediction"] or ""

rows = []
print(f"{'model':14s} cfg    n  activated  intervened  reproduced  mean intervened steps")
for name, mdir in MODELS:
    for cfg in (8,):
        base = str(DIR / "probe_runs" / f"{name}_cfg{cfg}")  # no Path.with_suffix: names contain dots
        if not Path(base + ".stats.jsonl").exists():
            print(f"{name:14s} {cfg:>3}  (missing)")
            continue
        recs = [json.loads(l) for l in open(base + ".jsonl") if l.strip()]
        stats = [json.loads(l) for l in open(base + ".stats.jsonl") if l.strip()]
        assert len(recs) == len(stats), f"{base}: {len(recs)} records vs {len(stats)} stats"
        n = len(recs)
        act = sum(s["activated_steps"] > 0 for s in stats)
        itv = sum(s["intervened_steps"] > 0 for s in stats)
        rep = sum((r["raw_prediction"] or "") == stored[(mdir, cfg, int(r["record_number"]))] for r in recs)
        mean_itv = sum(s["intervened_steps"] for s in stats) / n
        rows.append({"model": name, "config": cfg, "n": n, "activated_pct": 100 * act / n,
                     "intervened_pct": 100 * itv / n, "reproduced_pct": 100 * rep / n, "mean_intervened_steps": mean_itv})
        print(f"{name:14s} {cfg:>3} {n:4d}  {100*act/n:8.1f}%  {100*itv/n:9.1f}%  {100*rep/n:9.1f}%  {mean_itv:8.1f}")
with open(DIR / "probe_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
