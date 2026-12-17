#!/usr/bin/env python3
"""Table: context-aware Hit by text length, with vs without the fix.

Reads context_length_bins.csv and context_length_diffs.csv (context_length.py) and writes
  table_context_length.tex  (tab:oarw_anchors_context_length): per subset and length bin
                            (quintiles of the text length in characters), Hit>=1 and Hit>=3 of
                            plain greedy decoding (2), ours greedy without (8) and with (9) the
                            fix, averaged over the six models, and the paired difference 9-8
                            with 95% bootstrap CI (single tests per bin, not corrected)
  table_context_length.md   the same as a Markdown table

    python context_length_table.py
"""
import csv
from collections import defaultdict
from pathlib import Path

DIR = Path(__file__).resolve().parent
CONFIGS = [(2, "Plain"), (8, "No fix"), (9, "Fix")]
METRICS = [("hit_ctx1", "Hit$_{\\geq 1}$", "Hit≥1"), ("hit_ctx3", "Hit$_{\\geq 3}$", "Hit≥3")]
SUBSETS = [("paragraph", "Paragraphs", "Paragraphs"), ("long", "$\\leq$32k", "≤32k")]
SIG = 0.05

val = {}
bins = defaultdict(dict)
for r in csv.DictReader(open(DIR / "context_length_bins.csv")):
    if r["axis"] == "length" and r["model"] == "AVERAGE" and r["metric"] in dict((m, 1) for m, _, _ in METRICS):
        val[(r["subset"], int(r["bin"]), r["metric"], int(r["config"]))] = float(r["score"])
        bins[r["subset"]][int(r["bin"])] = (float(r["lo"]), float(r["hi"]))
diff = {}
for r in csv.DictReader(open(DIR / "context_length_diffs.csv")):
    if r["comparison"] == "9-8":
        diff[(r["subset"], int(r["bin"]), r["metric"])] = (float(r["diff"]), float(r["ci_low"]), float(r["ci_high"]),
                                                          float(r["p"]))


def chars(v):
    return f"{v / 1000:.0f}k" if v >= 10_000 else f"{v:.0f}"


def f1(v):
    return f"{v:.1f}"


def sgn(v, tex):
    s = f"{v:+.1f}"
    return s.replace("-", "$-$") if tex and v < 0 else s


# LaTeX
lines = [r"% Requires: \usepackage{booktabs}",
         r"\providecommand{\ci}[2]{$^{\textrm{\tiny #2}}_{\textrm{\tiny #1}}$}",
         r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular}{l" + "rrrr" * len(METRICS) + "}", r"\toprule",
         " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{t}}}" for _, t, _ in METRICS) + r" \\",
         "".join(f"\\cmidrule(lr){{{2 + 4 * k}-{5 + 4 * k}}}" for k in range(len(METRICS))),
         "Length & " + " & ".join(" & ".join(n for _, n in CONFIGS) + r" & $\Delta$" for _ in METRICS) + r" \\"]
for skey, tex_name, _ in SUBSETS:
    lines += [r"\midrule", f"\\multicolumn{{{1 + 4 * len(METRICS)}}}{{c}}{{\\textit{{{tex_name}}}}} \\\\", r"\midrule"]
    for b in sorted(bins[skey]):
        lo, hi = bins[skey][b]
        cells = [f"{chars(lo)}--{chars(hi)}"]
        for m, _, _ in METRICS:
            vs = [val[(skey, b, m, c)] for c, _ in CONFIGS]
            best = max(round(v, 1) for v in vs)
            cells += [f"\\textbf{{{f1(v)}}}" if round(v, 1) == best else f1(v) for v in vs]
            d, lo_, hi_, p = diff[(skey, b, m)]
            s = sgn(d, True)
            cells.append((f"\\textbf{{{s}}}" if p < SIG else s) + f"\\ci{{{sgn(lo_, True)}}}{{{sgn(hi_, True)}}}")
        lines.append(" & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}",
          r"\caption{OARelatedWork-anchors: context-aware Hit by text length (quintiles of the text length in "
          r"characters, 240 examples each), averaged over the 6 models, for greedy decoding: plain decoding, "
          r"\textsc{Egd} without and with the fix. Hit$_{\geq k}$: as Hit, and the prediction adds at least $k$ "
          r"words on each side of the anchor (or all words the text has on that side if it has fewer). "
          r"$\Delta$: \textsc{Egd} with minus without the fix, in percentage points, with a 95\% paired bootstrap "
          r"confidence interval (10{,}000 resamples of the bin's examples); bold: $p<0.05$ (single test per bin, "
          r"not corrected for multiple comparisons). Best of the three configurations per bin and metric in bold.}",
          r"\label{tab:oarw_anchors_context_length}", r"\end{table}", ""]
(DIR / "table_context_length.tex").write_text("\n".join(lines))

# Markdown
md = ["| Subset | Length (chars) | " + " | ".join(
          f"{t} {n}" for _, _, t in METRICS for n in [n for _, n in CONFIGS] + ["Δ fix − no fix [95% CI]"]) + " |",
      "|:--|:--|" + "--:|" * (4 * len(METRICS))]
for skey, _, md_name in SUBSETS:
    for b in sorted(bins[skey]):
        lo, hi = bins[skey][b]
        cells = [md_name, f"{chars(lo)}-{chars(hi)}"]
        for m, _, _ in METRICS:
            vs = [val[(skey, b, m, c)] for c, _ in CONFIGS]
            best = max(round(v, 1) for v in vs)
            cells += [f"**{f1(v)}**" if round(v, 1) == best else f1(v) for v in vs]
            d, lo_, hi_, p = diff[(skey, b, m)]
            cells.append(f"{sgn(d, False)} [{sgn(lo_, False)}, {sgn(hi_, False)}]" + ("*" if p < SIG else ""))
        md.append("| " + " | ".join(cells) + " |")
(DIR / "table_context_length.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
