#!/usr/bin/env python3
"""Figure for the context-aware Hit by text length.

figure_context_length.pdf  (context_length_bins.csv, written by context_length.py)
    rows = subsets, columns = Hit>=1, Hit>=3 and AO (share of the Hit predictions that only
    repeat the anchor) by text length (equal-count bins, characters); averaged over the six
    models with a 95% bootstrap band; same lines and style as figure_length.pdf.
Also writes figure_context_length.tex (figure* with caption). Needs only matplotlib.

    python plot_context_length.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path(__file__).resolve().parent
LINES = [  # as plot_length.py
    (2, "Plain (greedy)", "#7f7f7f", "-", "o"),
    (8, "EGD (greedy)", "#1f77b4", "--", "s"),
    (9, "EGD (greedy) + fix", "#1f77b4", "-", "D"),
    (16, "Guidance", "#ff7f0e", "-", "^"),
]
SUBSETS = [("paragraph", "Paragraphs"), ("long", r"$\leq$32k characters")]
PANELS = [("hit_ctx1", r"Hit$_{\geq 1}$ (%)"), ("hit_ctx3", r"Hit$_{\geq 3}$ (%)"),
          ("anchor_only", "AO (% of Hit)")]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 7, "legend.fontsize": 7.5, "pdf.fonttype": 42})

data = defaultdict(list)
for r in csv.DictReader(open(DIR / "context_length_bins.csv")):
    if r["model"] == "AVERAGE" and r["axis"] == "length":
        data[(r["subset"], r["metric"], int(r["config"]))].append(r)


def chars(v):
    v = float(v)
    return f"{v / 1000:.0f}k" if v >= 10_000 else f"{v:.0f}"


fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.4))  # full text width
for i, (skey, stitle) in enumerate(SUBSETS):
    for j, (metric, ylabel) in enumerate(PANELS):
        ax = axes[i][j]
        for c, label, colour, ls, marker in LINES:
            rs = sorted(data[(skey, metric, c)], key=lambda r: int(r["bin"]))
            x = range(len(rs))
            ax.fill_between(x, [float(r["ci_low"]) for r in rs], [float(r["ci_high"]) for r in rs],
                            color=colour, alpha=0.12, linewidth=0)
            ax.plot(x, [float(r["score"]) for r in rs], ls=ls, marker=marker, color=colour, markersize=2.5,
                    linewidth=0.9, label=label)
        rs = sorted(data[(skey, metric, 2)], key=lambda r: int(r["bin"]))
        ax.set_xticks(range(len(rs)))
        ax.set_xticklabels([f"{chars(r['lo'])}–{chars(r['hi'])}" for r in rs], rotation=30, ha="right",
                           rotation_mode="anchor", fontsize=6)
        ax.tick_params(axis="y", labelsize=6.5)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        ax.set_title(f"{stitle}", fontsize=7.5, pad=3)
        ax.set_ylabel(ylabel, fontsize=7)
        if metric == "anchor_only":
            ax.set_ylim(0, 100)
        if i == 1:
            ax.set_xlabel("Text length (characters)", fontsize=7)
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.8, w_pad=0.8)
fig.savefig(DIR / "figure_context_length.pdf")
print("wrote", DIR / "figure_context_length.pdf")

(DIR / "figure_context_length.tex").write_text(r"""\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figure_context_length.pdf}
\caption{OARelatedWork-anchors: context-aware Hit and anchor-only predictions by text length, for paragraphs (top)
and texts of at most 32k characters (bottom), averaged over the 6 models. Hit$_{\geq k}$: as Hit, and the
prediction adds at least $k$ words on each side of the anchor (or all words the text has on that side if it has
fewer); share of all examples. AO: share of the Hit predictions that add no word on either side, i.e.\ only repeat
the anchor; computed per model within the bin and averaged over the models. Bands show 95\% bootstrap confidence
intervals. Length bins are quintiles of the text length. EGD (greedy) has few Hit predictions on long texts
(about 60 per model in total), so its AO is noisy there.}
\label{fig:oarw_anchors_context_length}
\end{figure*}
""")
print("wrote figure_context_length.tex")
