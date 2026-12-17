#!/usr/bin/env python3
"""Tables from the guidance stop probe (probe_<task>_<model>.jsonl, guidance_stop_probe.py).

Per task and model (random sample of 200 examples, seed 42):
  Repr.     re-run reproduces the stored guidance output (%)
  Forced    guidance stopped because the model's token was disallowed (%)
  Cont.     standard constrained decoding (mask + renormalise, greedy) would not have
            stopped there (%); counted over all examples
  P(EOS)    mean EOS probability at the stop step under the model (\textit{Model}), under guidance's
            effective rule (P(EOS) + P(disallowed)) and under standard constrained
            decoding (P(EOS) / P(allowed)); over stops that went through the EOS step
            (genuine or forced). Pooled over all accepting steps in probe_stats.csv.

    python probe_table.py        # writes probe_stats.csv and table_guidance_probe.tex
"""
import csv
import json
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent
TASKS = [("squad", "SQuAD"), ("legalbench", "LegalBench"), ("universalner", "UniversalNER")]
MODELS = [("Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"), ("Llama-3.2-3B-Instruct", "Llama-3.2-3B"),
          ("Qwen3.5-9B", "Qwen3.5-9B"), ("gpt-oss-20b", "GPT-OSS-20B"),
          ("Olmo-3.1-32B-Instruct", "Olmo-3.1-32B-Instruct"), ("Llama-3.3-70B-Instruct", "Llama-3.3-70B")]
EOS_KEYS = ("p_eos_model", "p_eos_guidance", "p_eos_masked")


def stats(rows):
    n = len(rows)
    stops = [r for r in rows if r["stop_type"] in ("genuine", "forced") and "stop_p_eos_model" in r]
    acc_w = [r for r in rows if r["accepting_steps"]]
    out = {"n": n,
           "reproduced": 100 * np.mean([r["reproduced"] for r in rows]),
           **{t: 100 * np.mean([r["stop_type"] == t for r in rows]) for t in ("genuine", "forced", "complete", "limit")},
           "would_continue": 100 * np.mean([r["stop_type"] in ("genuine", "forced") and r.get("would_continue", False)
                                            for r in rows]),
           "accepting_steps": sum(r["accepting_steps"] for r in rows)}
    for k in EOS_KEYS:
        out[f"stop_{k}"] = float(np.mean([r[f"stop_{k}"] for r in stops])) if stops else float("nan")
        out[f"steps_{k}"] = float(sum(r[f"mean_{k}"] * r["accepting_steps"] for r in acc_w)
                                  / sum(r["accepting_steps"] for r in acc_w)) if acc_w else float("nan")
    return out


def main():
    rows_out = []
    for task, tname in TASKS:
        for mfile, mname in MODELS:
            f = DIR / f"probe_{task}_{mfile}.jsonl"
            if not f.exists():
                print(f"[WARN] missing {f.name}")
                continue
            rows = [json.loads(l) for l in open(f) if l.strip()]
            rows_out.append({"task": task, "model": mname, **stats(rows)})
    with open(DIR / "probe_stats.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        for r in rows_out:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

        # a nonzero probability below the rounding threshold is shown as <0.01, not as 0.00
    prob = lambda v: "$<$0.01" if 0 < v < 0.005 else f"{v:.2f}"
    # paper table: only the EOS probability at the stop (other statistics: probe_stats.csv)
    lines = [r"% Requires: \usepackage{booktabs}",
             r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{l rrr}", r"\toprule",
             r"& \multicolumn{3}{c}{$P(\mathrm{EOS})$} \\", r"\cmidrule(lr){2-4}",
             r" & Model & Guid. & Constr. \\"]
    for ti, (task, tname) in enumerate(TASKS):
        trows = [r for r in rows_out if r["task"] == task]
        lines += [r"\midrule", rf"\multicolumn{{4}}{{l}}{{\textit{{{tname}}}}} \\"]
        for r in trows:
            lines.append(" & ".join([r["model"], prob(r["stop_p_eos_model"]), prob(r["stop_p_eos_guidance"]),
                                     prob(r["stop_p_eos_masked"])]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Mean probability of EOS at the step where Guidance stopped, under the model "
              r"(\textit{Model}), under Guidance's rule (\textit{Guid.}; $P(\mathrm{EOS})$ plus the probability "
              r"of all disallowed tokens) and under standard constrained decoding (\textit{Constr.}; "
              r"$P(\mathrm{EOS})$ divided by the probability of the allowed tokens). Obtained by re-running "
              r"Guidance on 200 random examples per task.}",
              r"\label{tab:guidance_probe}", r"\end{table}"]
    (DIR / "table_guidance_probe.tex").write_text("\n".join(lines) + "\n")
    for r in rows_out:
        print(f"{r['task']:12s} {r['model']:22s} repr {r['reproduced']:5.1f} forced {r['forced']:5.1f} "
              f"compl {r['complete']:4.1f} cont {r['would_continue']:5.1f} | stop {r['stop_p_eos_model']:.2f}/"
              f"{r['stop_p_eos_guidance']:.2f}/{r['stop_p_eos_masked']:.2f} | steps {r['steps_p_eos_model']:.3f}/"
              f"{r['steps_p_eos_guidance']:.3f}/{r['steps_p_eos_masked']:.3f}")


if __name__ == "__main__":
    main()
