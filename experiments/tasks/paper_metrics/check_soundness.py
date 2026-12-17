"""Paper claim: with the misalignment fix (configs 5, 9), every non-empty output on the extractive
tasks is a byte-level substring of the input. Checks raw UTF-8 bytes (no normalisation)."""
import json, sys
from pathlib import Path
MODELS = ["Qwen_Qwen2.5-0.5B-Instruct", "meta-llama_Llama-3.2-3B-Instruct", "Qwen_Qwen3.5-9B",
          "openai_gpt-oss-20b", "allenai_Olmo-3.1-32B-Instruct", "meta-llama_Llama-3.3-70B-Instruct"]
TASKS = {"squad": "context", "legalbench": "text", "universalner": "text",
         "oarelatedwork_anchors_paragraph": "text", "oarelatedwork_anchors_no_longer_than_32k": "text"}
def path(task, m, d):
    p = Path(task) / "results" / m / "ext_dec_True" / f"disable_sampling_{d}" / "fix_misalignment_True" / "case_insensitive_False" / "case_fold_False" / "speculate_limit_0"
    for q in [p / "few_shot_0" / "guidance_False", p / "few_shot_0", p / "guidance_False", p]:
        if (q / "output.jsonl").exists(): return q / "output.jsonl"
def spans(task, pred):
    if task != "universalner": return [pred]
    # every line with a comma: the text after the first comma is the constrained span
    return [l.split(",", 1)[1].strip() for l in pred.splitlines() if "," in l]
tot = {}
for task, ck in TASKS.items():
    n = ne = bad = 0; ex = []
    for m in MODELS:
        for d in (False, True):
            p = path(task, m, d)
            if p is None: print("MISSING", task, m, d); continue
            for line in open(p):
                if not line.strip(): continue
                r = json.loads(line); ctx = r[ck].encode("utf-8")
                for s in spans(task, r["prediction"] or ""):
                    n += 1
                    if not s: continue
                    ne += 1
                    if s.encode("utf-8") not in ctx:
                        bad += 1
                        if len(ex) < 5: ex.append((m, d, s[:80]))
    print(f"{task}: spans {n}, non-empty {ne}, NOT substring {bad}")
    for e in ex: print("   ", e)
