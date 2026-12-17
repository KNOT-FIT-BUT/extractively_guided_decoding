#!/usr/bin/env python3
"""Statistics of the guidance baseline's stored outputs that show its early stopping.

For every task (SQuAD, LegalBench, UniversalNER) and model, guidance (config 16) is
compared with plain greedy decoding (config 2) and our method, greedy + fix (config 9),
on the same examples:

  empty    share of examples with an empty output
  len      mean output length in characters
  prefix   share of examples where the output is a proper prefix of the plain greedy
           output (the plain output cut short: what stopping at the first disallowed
           token produces when the model's free choice was valid up to that point)
  ner      UniversalNER only: entities per sentence, share of entities with an empty
           name, and share of outputs whose last line is a bare "TYPE," (stop right
           after the type, where the empty name is accepting)

Reads only results/<model>/.../output.jsonl; no model is run. Self-contained on purpose
(no imports from the per-task analyze/ scripts).

    python output_stats.py            # writes output_stats.csv and table_guidance_outputs.tex
"""
import csv
import json
import sys
from pathlib import Path

TASKS_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

MODELS = [
    ("Qwen_Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
    ("meta-llama_Llama-3.2-3B-Instruct", "Llama-3.2-3B"),
    ("Qwen_Qwen3.5-9B", "Qwen3.5-9B"),
    ("openai_gpt-oss-20b", "GPT-OSS-20B"),
    ("allenai_Olmo-3.1-32B-Instruct", "Olmo-3.1-32B-Instruct"),
    ("meta-llama_Llama-3.3-70B-Instruct", "Llama-3.3-70B"),
]
TASKS = [("squad", "SQuAD"), ("legalbench", "LegalBench"), ("universalner", "UniversalNER")]
# (ext_dec, disable_sampling, fix_misalignment, guidance)
CONFIGS = {"plain": (False, True, False, False), "ours": (True, True, True, False),
           "guidance": (False, False, False, True)}
NER_TYPES = ("PER", "ORG", "LOC")


def output_path(task, mdir, cfg):
    e, d, f, g = cfg
    p = (TASKS_DIR / task / "results" / mdir / f"ext_dec_{e}" / f"disable_sampling_{d}"
         / f"fix_misalignment_{f}" / "case_insensitive_False" / "case_fold_False"
         / "speculate_limit_0" / "few_shot_0")
    if g:
        return p / "guidance_True" / "output.jsonl"
    q = p / "guidance_False" / "output.jsonl"
    return q if q.exists() else p / "output.jsonl"


def load(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def ner_entities(pred):
    """(type, name) records; same parsing as the package (unknown types skipped)."""
    out = []
    for line in pred.splitlines():
        if "," in line:
            t, name = line.split(",", 1)
            if t.strip().upper() in NER_TYPES:
                out.append((t.strip().upper(), name.strip()))
    return out


def is_proper_prefix(a, b):
    a = a.rstrip("\n")
    return len(a) < len(b.rstrip("\n")) and b.startswith(a)


def stats(task, runs):
    g, p = runs["guidance"], runs["plain"]
    n = len(g)
    assert all(len(r) == n for r in runs.values()), "runs differ in length"
    key = "context" if task == "squad" else "text"
    assert all(a[key] == b[key] for a, b in zip(g, p)), "runs are not aligned"
    row = {"n": n}
    for name, recs in runs.items():
        preds = [r["prediction"] or "" for r in recs]
        row[f"empty_{name}"] = 100 * sum(not x.strip() for x in preds) / n
        row[f"len_{name}"] = sum(len(x) for x in preds) / n
        if task == "universalner":
            ents = [ner_entities(x) for x in preds]
            ne = sum(len(e) for e in ents)
            row[f"ents_{name}"] = ne / n
            row[f"emptyname_{name}"] = 100 * sum(not nm for e in ents for _, nm in e) / max(ne, 1)
            row[f"baretype_{name}"] = 100 * sum(
                x.rstrip("\n").split("\n")[-1].strip() in {t + "," for t in NER_TYPES} for x in preds) / n
    row["prefix_guidance"] = 100 * sum(is_proper_prefix(a["prediction"] or "", b["prediction"] or "")
                                       for a, b in zip(g, p)) / n
    row["prefix_ours"] = 100 * sum(is_proper_prefix(a["prediction"] or "", b["prediction"] or "")
                                   for a, b in zip(runs["ours"], p)) / n
    return row


def fmt(v, d=1):
    return f"{v:.{d}f}"


def latex(rows):
    """One table*: per task and model, empty %, mean length, prefix %; NER extra columns."""
    lines = [r"% Requires: \usepackage{booktabs}, \usepackage{multirow}",
             r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{ll rrr rrr rr}", r"\toprule",
             r"& & \multicolumn{3}{c}{Empty output (\%)} & \multicolumn{3}{c}{Mean length (chars)}"
             r" & \multicolumn{2}{c}{Cut-off plain (\%)} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
             r"Task & Model & Plain & Ours & Gui. & Plain & Ours & Gui. & Ours & Gui. \\", r"\midrule"]
    for ti, (task, tname) in enumerate(TASKS):
        if ti:
            lines.append(r"\midrule")
        trows = [r for r in rows if r["task"] == task]
        for i, r in enumerate(trows):
            first = rf"\multirow{{{len(trows)}}}{{*}}{{{tname}}}" if i == 0 else ""
            lines.append(" & ".join([first, r["model"]]
                                    + [fmt(r[f"empty_{c}"]) for c in CONFIGS]
                                    + [fmt(r[f"len_{c}"]) for c in CONFIGS]
                                    + [fmt(r["prefix_ours"]), fmt(r["prefix_guidance"])]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Outputs of the Guidance baseline compared with unconstrained greedy decoding (Plain) "
              r"and our method with greedy decoding and the misalignment fix (Ours). \textit{Cut-off plain}: "
              r"share of examples whose output is a proper prefix of the plain greedy output, i.e., the "
              r"unconstrained answer cut short.}",
              r"\label{tab:guidance_outputs}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def main():
    rows = []
    for task, tname in TASKS:
        for mdir, mname in MODELS:
            try:
                runs = {c: load(output_path(task, mdir, cfg)) for c, cfg in CONFIGS.items()}
            except FileNotFoundError as e:
                print(f"[WARN] {task}/{mname}: {e}", file=sys.stderr)
                continue
            rows.append({"task": task, "model": mname, **stats(task, runs)})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT_DIR / "output_stats.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / "table_guidance_outputs.tex").write_text(latex(rows))
    for r in rows:
        extra = (f" | ents/sent P/O/G {r['ents_plain']:.2f}/{r['ents_ours']:.2f}/{r['ents_guidance']:.2f}"
                 f" emptyname G {r['emptyname_guidance']:.1f}% bareTYPE G {r['baretype_guidance']:.1f}%"
                 if r["task"] == "universalner" else "")
        print(f"{r['task']:12s} {r['model']:22s} empty P/O/G {r['empty_plain']:5.1f}/{r['empty_ours']:5.1f}/"
              f"{r['empty_guidance']:5.1f}  len {r['len_plain']:6.1f}/{r['len_ours']:6.1f}/{r['len_guidance']:6.1f}"
              f"  cut-off O/G {r['prefix_ours']:5.1f}/{r['prefix_guidance']:5.1f}{extra}")


if __name__ == "__main__":
    main()
