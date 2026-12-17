#!/usr/bin/env python3
"""OARelatedWork: share of responses without any <ext> tag, per model and configuration.

Reads ext_spans.csv (ext_spans.py) and writes table_ext_tags.tex (tab:oarw_ext_tags): rows are
the six models and their average, columns the configurations whose prompt asks for <ext> tags
(our method 4, 5, 8, 9 and Guidance 16), in % of the 563 responses.

    python ext_tag_table.py    # after ext_spans.py
"""
import csv

import make_tables as mt

CONFIGS = [4, 5, 8, 9, 16]  # our method: default (no fix, fix), greedy (no fix, fix); Guidance

share = {}
for r in csv.DictReader(open(mt.OUT_DIR / "ext_spans.csv")):
    share[(r["model"], int(r["config"]))] = 100 * int(r["responses_without_tag"]) / int(r["responses"])
models = [d for _, d in mt.MODELS]
assert all((m, c) in share for m in models for c in CONFIGS)

lines = [mt.HEADER, "\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{lccccc}", "\\toprule",
         "Model & \\multicolumn{2}{c}{\\textsc{Egd}, default} & \\multicolumn{2}{c}{\\textsc{Egd}, greedy} & \\textsc{Gui} \\\\",
         "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-6}",
         "\\textsc{Fix} & \\xmark & \\cmark & \\xmark & \\cmark & \\xmark \\\\", "\\midrule"]
fmt = lambda vals: " & ".join(f"{mt.rnd(v, 1):.1f}" for v in vals)
for m in models:
    lines.append(f"{m} & " + fmt([share[(m, c)] for c in CONFIGS]) + " \\\\")
lines += ["\\midrule", "Average & " + fmt([sum(share[(m, c)] for m in models) / len(models) for c in CONFIGS]) + " \\\\",
          "\\bottomrule", "\\end{tabular}",
          "\\caption{OARelatedWork: share of responses without any \\texttt{<ext>} tag (\\%, 563 papers) for the "
          "configurations whose prompt asks the model to mark copied text: our method (\\textsc{Egd}) with default "
          "and greedy decoding, without (\\xmark) and with (\\cmark) the tokenization misalignment fix, and Guidance (\\textsc{Gui}, greedy).}",
          "\\label{tab:oarw_ext_tags}", "\\end{table}", ""]
(mt.OUT_DIR / "table_ext_tags.tex").write_text("\n".join(lines))
print("\n".join(lines[-17:]))
