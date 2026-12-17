#!/usr/bin/env python3
"""FactsGrounding grounding score per domain and per task type.

Uses make_tables.py's scoring (score_runs; grounding with both judges). For each category
(the dataset's `domain`, and its task types at both granularities, `high_level_type` and
`type`): number of examples and the grounding score averaged over the six models for every
configuration, with 95% bootstrap CIs (10,000 resamples of the category's examples, the
same examples for all models and configurations; seed 42). Also the gains of
configurations 8, 9 and 16 over plain greedy decoding (2) with paired bootstrap CIs
(by_category.csv only).

Prompt-only ablation (configuration 17, tagged prompt without constraint): the same
per-category scores for configurations 2, 17, 8, 9 and the paired gains 17-2, 8-17, 9-17, from
the same resamples, in separate outputs. Configuration 17 draws no extra random numbers and is
not added to the outputs above, so they do not depend on it.

    python by_category.py     # writes table_domains.tex, table_task_types.tex, by_category.csv,
                              # table_prompt_only_categories.tex, by_category_prompt_only.csv
"""
import csv
import json

import numpy as np

import make_tables as mt

N_BOOT = 10_000
DECIMALS = 1
GAINS = [(mt.SELECTED[4], mt.PLAIN_GREEDY), (mt.SELECTED[5], mt.PLAIN_GREEDY), (mt.SELECTED[6], mt.PLAIN_GREEDY)]
RUNS = mt.SELECTED + [mt.C17]  # configuration 17 only goes to the prompt-only outputs

scores, n = mt.score_runs()
meta = {}
with open(mt.MERGED, encoding="utf-8") as fh:
    for line in fh:
        d = json.loads(line)
        m = {c: d[c] for c in ("domain", "high_level_type", "type")}
        assert meta.setdefault(int(d["record_number"]), m) == m, d["record_number"]
records = sorted(meta)
assert len(records) == n
parent = {}
for r in records:  # every fine type belongs to exactly one high-level type
    assert parent.setdefault(meta[r]["type"], meta[r]["high_level_type"]) == meta[r]["high_level_type"]

rng = np.random.default_rng(42)


def evaluate(idx):
    """Average over models per configuration with CIs, and gains vs plain greedy, on examples idx."""
    k = len(idx)
    G = {s: np.stack([scores[(m, s)]["grounding"][0][idx] for m, _ in mt.MODELS]).mean(axis=0) for s in RUNS}
    W = rng.multinomial(k, np.full(k, 1 / k), size=N_BOOT)  # count weights = index resampling
    point = {s: 100 * G[s].mean() for s in RUNS}
    ci = {s: tuple(np.percentile(100 * (W @ G[s]) / k, [2.5, 97.5])) for s in RUNS}
    gains = {}
    for a, b in GAINS + mt.PROMPT_COMPARISONS:
        diff = G[a] - G[b]
        gains[(a, b)] = (100 * diff.mean(), *np.percentile(100 * (W @ diff) / k, [2.5, 97.5]))
    return k, point, ci, gains


def tex(s):
    return s.replace("&", "\\&")


HEADER_ROWS = [
    "& & \\multicolumn{2}{c}{Plain} & \\multicolumn{2}{c}{\\textsc{Egd}, default} "
    "& \\multicolumn{2}{c}{\\textsc{Egd}, greedy} & \\textsc{Gui} \\\\",
    "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-9}",
    "%s & $n$ & default & greedy & no fix & \\textsc{Fix} & no fix & \\textsc{Fix} & greedy \\\\",
]
CONFIG_NOTE = ("Columns are the configurations of Table~\\ref{tab:factsgrounding_main} (run configurations "
               "0, 2, 4, 5, 8, 9, 16): plain decoding with default or greedy decoding, \\textsc{Egd} with "
               "default or greedy decoding without and with the misalignment fix, and \\textsc{Gui}.")


def row_cells(label, k, point, ci):
    rounded = [mt.rnd(point[s], DECIMALS) for s in mt.SELECTED]
    best = max(rounded)
    cells = [label, str(k)]
    for s, v in zip(mt.SELECTED, rounded):
        c = f"{v:.{DECIMALS}f}"
        if v == best:
            c = f"\\textbf{{{c}}}"
        cells.append(c + f"\\ci{{{mt.rnd(ci[s][0], DECIMALS):.{DECIMALS}f}}}{{{mt.rnd(ci[s][1], DECIMALS):.{DECIMALS}f}}}")
    return " & ".join(cells) + " \\\\"


def table(first_col, body, caption, label):
    return "\n".join([mt.HEADER, "\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
                      "\\begin{tabular}{lrrrrrrrr}", "\\toprule", HEADER_ROWS[0], HEADER_ROWS[1],
                      HEADER_ROWS[2] % first_col, "\\midrule"] + body
                     + ["\\bottomrule", "\\end{tabular}", caption, f"\\label{{{label}}}", "\\end{table*}", ""])


CI_NOTE = (f"Grounding score (both judges) in \\%, averaged over the {len(mt.MODELS)} models; super- and "
           f"subscripts: 95\\% bootstrap confidence interval ({N_BOOT:,} resamples of the category's examples, "
           "the same for all models)".replace(",", "{,}") + ". Best value per row in bold.")

rows_csv = []
rows_prompt = []
prompt_tex = []  # (category, value, n, point, ci, gains) in table order


def add_csv(cat, value, k, point, ci, gains):
    row = {"category": cat, "value": value, "n": k}
    for s in mt.SELECTED:
        c = mt.CONFIG_NUMBER[s]
        row.update({f"cfg{c}": round(point[s], 2), f"cfg{c}_lo": round(ci[s][0], 2), f"cfg{c}_hi": round(ci[s][1], 2)})
    for a, b in GAINS:
        g, lo, hi = gains[(a, b)]
        tag = f"{mt.CONFIG_NUMBER[a]}-{mt.CONFIG_NUMBER[b]}"
        row.update({tag: round(g, 2), f"{tag}_lo": round(lo, 2), f"{tag}_hi": round(hi, 2)})
    rows_csv.append(row)
    # prompt-only ablation
    row = {"category": cat, "value": value, "n": k}
    for s in mt.PROMPT_ONLY:
        c = mt.CONFIG_NUMBER[s]
        row.update({f"cfg{c}": round(point[s], 2), f"cfg{c}_lo": round(ci[s][0], 2), f"cfg{c}_hi": round(ci[s][1], 2)})
    for a, b in mt.PROMPT_COMPARISONS:
        g, lo, hi = gains[(a, b)]
        tag = f"{mt.CONFIG_NUMBER[a]}-{mt.CONFIG_NUMBER[b]}"
        row.update({tag: round(g, 2), f"{tag}_lo": round(lo, 2), f"{tag}_hi": round(hi, 2)})
    rows_prompt.append(row)
    prompt_tex.append((cat, value, k, point, ci, gains))


def indices(pred):
    return np.array([i for i, r in enumerate(records) if pred(meta[r])])


# ---- domains
body = []
for v in sorted({meta[r]["domain"] for r in records}, key=lambda x: (x == "Unknown", x)):
    res = evaluate(indices(lambda m: m["domain"] == v))
    add_csv("domain", v, *res)
    body.append(row_cells(tex(v), *res[:3]))
res_all = evaluate(np.arange(n))
add_csv("all", "all", *res_all)
body += ["\\midrule", row_cells("All", *res_all[:3])]
n_unknown = sum(meta[r]["domain"] == "Unknown" for r in records)
caption = (f"\\caption{{FactsGrounding results per domain. {CI_NOTE} {CONFIG_NOTE} \\textit{{Unknown}}: "
           f"{n_unknown} examples without a domain label in the dataset. \\textit{{All}} equals "
           "Table~\\ref{tab:factsgrounding_main}.}")
open(mt.OUT_DIR / "table_domains.tex", "w").write(table("Domain", body, caption, "tab:factsgrounding_domains"))

# ---- task types, both granularities
body = []
for hi_type in sorted({meta[r]["high_level_type"] for r in records}):
    res = evaluate(indices(lambda m: m["high_level_type"] == hi_type))
    add_csv("high_level_type", hi_type, *res)
    if body:
        body.append("\\midrule")
    body.append(row_cells(f"\\textit{{{tex(hi_type)}}}", *res[:3]))
    for t in sorted(t for t, p in parent.items() if p == hi_type):
        res = evaluate(indices(lambda m: m["type"] == t))
        add_csv("type", t, *res)
        body.append(row_cells(f"\\quad {tex(t)}", *res[:3]))
caption = (f"\\caption{{FactsGrounding results per task type: the dataset's two high-level types "
           f"(italics) and the task types within them (indented). {CI_NOTE} {CONFIG_NOTE}}}")
open(mt.OUT_DIR / "table_task_types.tex", "w").write(table("Task type", body, caption, "tab:factsgrounding_task_types"))

with open(mt.OUT_DIR / "by_category.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_csv[0]))
    w.writeheader()
    w.writerows(rows_csv)
# ---- prompt-only ablation: domains and task types in one table
def prompt_row(lbl, k, point, ci, gains):
    rounded = [mt.rnd(point[s], DECIMALS) for s in mt.PROMPT_ONLY]
    best = max(rounded)
    cells = [lbl, str(k)]
    for s, v in zip(mt.PROMPT_ONLY, rounded):
        c = f"{v:.{DECIMALS}f}"
        if v == best:
            c = f"\\textbf{{{c}}}"
        cells.append(c + f"\\ci{{{mt.rnd(ci[s][0], DECIMALS):.{DECIMALS}f}}}{{{mt.rnd(ci[s][1], DECIMALS):.{DECIMALS}f}}}")
    for comp in mt.PROMPT_COMPARISONS:
        g, lo, hi = gains[comp]
        cells.append(mt.signed(g, DECIMALS) + f"\\ci{{{mt.signed(lo, DECIMALS)}}}{{{mt.signed(hi, DECIMALS)}}}")
    return " & ".join(cells) + " \\\\"


body = ["\\multicolumn{9}{l}{\\textit{Domain}} \\\\"]
for cat, value, k, point, ci, gains in prompt_tex:
    if cat == "domain":
        body.append(prompt_row("\\quad " + tex(value), k, point, ci, gains))
body += ["\\midrule", "\\multicolumn{9}{l}{\\textit{Task type}} \\\\"]
for cat, value, k, point, ci, gains in prompt_tex:
    if cat == "high_level_type":
        body.append(prompt_row("\\quad " + tex(value), k, point, ci, gains))
    elif cat == "type":
        body.append(prompt_row("\\qquad " + tex(value), k, point, ci, gains))
body += ["\\midrule"] + [prompt_row("All", k, point, ci, gains)
                          for cat, value, k, point, ci, gains in prompt_tex if cat == "all"]
caption = ("\\caption{FactsGrounding prompt-only ablation per domain and task type (high-level types, with their "
           "task types indented). Plain (2): plain prompt, greedy; Tagged (17): the tagged prompt of our method, "
           "greedy, no constraint; \\textsc{Egd} (8), \\textsc{Egd}+\\textsc{Fix} (9): our method, greedy, same "
           "prompt as 17. 17$-$2: effect of the prompt; 8$-$17, 9$-$17: effect of the constraint with the prompt held "
           "identical (percentage points, paired, from the same resamples). " + CI_NOTE + " The values of \\textit{All} "
           "equal the average of Table~\\ref{tab:factsgrounding_prompt_only} (its CIs come from other resamples).}")
open(mt.OUT_DIR / "table_prompt_only_categories.tex", "w").write("\n".join(
    [mt.HEADER, "\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
     "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
     "& & \\multicolumn{4}{c}{Grounding} & \\multicolumn{3}{c}{$\\Delta$} \\\\",
     "\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}",
     "Category & $n$ & Plain (2) & Tagged (17) & \\textsc{Egd} (8) & \\textsc{Egd}+\\textsc{Fix} (9) & 17$-$2 & 8$-$17 & 9$-$17 \\\\",
     "\\midrule"] + body
    + ["\\bottomrule", "\\end{tabular}", caption, "\\label{tab:factsgrounding_prompt_only_categories}", "\\end{table*}", ""]))
with open(mt.OUT_DIR / "by_category_prompt_only.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_prompt[0]))
    w.writeheader()
    w.writerows(rows_prompt)

print("\n".join(f"{r['category']:16s} {r['value'][:26]:26s} {r['n']:4d} " + " ".join(f"{r[f'cfg{c}']:5.1f}" for c in (0, 2, 4, 5, 8, 9, 16)) for r in rows_csv))
print("\nprompt-only ablation (2, 17, 8, 9 | 17-2, 8-17, 9-17):")
print("\n".join(f"{r['category']:16s} {r['value'][:26]:26s} {r['n']:4d} " + " ".join(f"{r[f'cfg{c}']:5.1f}" for c in (2, 17, 8, 9))
                + " | " + " ".join(f"{r[t]:+5.1f}" for t in ("17-2", "8-17", "9-17")) for r in rows_prompt))
