#!/usr/bin/env python3
"""Figures for the OARelatedWork-anchors length / position / window analysis.

figure_length.pdf  (length_bins.csv) Hit, averaged over the six models with a 95% bootstrap
                   band, per bin for plain greedy decoding, our method with greedy decoding
                   without and with the fix, and Guidance: rows = subsets, columns = text
                   length (equal-count bins, characters) and anchor position (equal-width bins
                   of the relative position, length-adjusted; see length_analysis.py).
figure_window.pdf  (window_curve.csv) Hit as a function of the window limit (maximum number
                   of extra words on each side), one panel per subset; the dotted line marks
                   the limit used in the tables.
Both CSV files are written by length_analysis.py. Also writes figure_length.tex and
figure_window.tex (figure environments with captions that explain the computation).
Needs only matplotlib.

    python plot_length.py      # writes figure_length.{pdf,tex} and figure_window.{pdf,tex}
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path(__file__).resolve().parent
LINES = [  # config, label, colour, line style, marker
    (2, "Plain (greedy)", "#7f7f7f", "-", "o"),
    (8, "EGD (greedy)", "#1f77b4", "--", "s"),
    (9, "EGD (greedy) + fix", "#1f77b4", "-", "D"),
    (16, "Guidance", "#ff7f0e", "-", "^"),
]
SUBSETS = [("paragraph", "Paragraphs"), ("long", r"$\leq$32k characters")]
AXES = [("length", "Text length (characters)"), ("position", "Relative anchor position")]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 7, "legend.fontsize": 7.5, "pdf.fonttype": 42})

WINDOW = 10  # make_tables.WINDOW
rows = [r for r in csv.DictReader(open(DIR / "length_bins.csv")) if r["model"] == "AVERAGE" and r["metric"] == "hit"]
data = defaultdict(list)
for r in rows:
    data[(r["subset"], r["axis"], int(r["config"]))].append(r)


def chars(v):
    v = float(v)
    return f"{v / 1000:.0f}k" if v >= 10_000 else f"{v:.0f}"


def tick_label(r, axis):
    if axis == "position":
        return f"{float(r['lo']):.1f}–{float(r['hi']):.1f}".replace("0.", ".")
    return f"{chars(r['lo'])}–{chars(r['hi'])}"


fig, axes = plt.subplots(2, 2, figsize=(3.15, 3.5), sharey="row")  # one column
for i, (skey, stitle) in enumerate(SUBSETS):
    for j, (axis, xlabel) in enumerate(AXES):
        ax = axes[i][j]
        for c, label, colour, ls, marker in LINES:
            rs = sorted(data[(skey, axis, c)], key=lambda r: int(r["bin"]))
            x = range(len(rs))
            y = [float(r["score"]) for r in rs]
            ax.fill_between(x, [float(r["ci_low"]) for r in rs], [float(r["ci_high"]) for r in rs],
                            color=colour, alpha=0.12, linewidth=0)
            ax.plot(x, y, ls=ls, marker=marker, color=colour, markersize=2.2, linewidth=0.9, label=label)
        rs = sorted(data[(skey, axis, 2)], key=lambda r: int(r["bin"]))
        ax.set_xticks(range(len(rs)))
        ax.set_xticklabels([tick_label(r, axis) for r in rs], rotation=40, ha="right", rotation_mode="anchor", fontsize=5.5)
        ax.tick_params(axis="y", labelsize=6)
        ax.tick_params(axis="x", pad=1.5)
        ax.set_title(stitle, fontsize=7, pad=3)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        if j == 0:
            ax.set_ylabel("Hit (%)", fontsize=7)
        if i == 1:
            ax.set_xlabel(xlabel, fontsize=7)
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=6,
           handlelength=2.2, columnspacing=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.6, w_pad=0.4)
fig.savefig(DIR / "figure_length.pdf")
print("wrote", DIR / "figure_length.pdf")

curve = defaultdict(list)
for r in csv.DictReader(open(DIR / "window_curve.csv")):
    if r["window"] != "inf":
        curve[(r["subset"], int(r["config"]))].append((int(r["window"]), float(r["hit"])))
fig, axes = plt.subplots(1, 2, figsize=(3.15, 1.9), sharey=False)
for ax, (skey, stitle) in zip(axes, SUBSETS):
    for c, label, colour, ls, marker in LINES:
        pts = sorted(curve[(skey, c)])
        ax.plot([w for w, _ in pts], [v for _, v in pts], ls=ls, color=colour, linewidth=1.1, label=label)
    ax.axvline(WINDOW, color="black", linestyle=":", linewidth=0.8)
    ax.set_title(stitle, fontsize=7.5)
    ax.set_xlabel("Words per side", fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
axes[0].set_ylabel("Hit (%)", fontsize=7)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=6.5)
fig.tight_layout(rect=(0, 0, 1, 0.82), w_pad=0.8)
fig.savefig(DIR / "figure_window.pdf")
print("wrote", DIR / "figure_window.pdf")


N_MODELS = 6
(DIR / "figure_length.tex").write_text(r"""\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figure_length.pdf}
\caption{OARelatedWork-anchors: Hit by text length (left) and by relative position of the anchor in the text (right),
for paragraphs (top) and texts of at most 32k characters (bottom), averaged over the %d models. Bands show 95\%%
bootstrap confidence intervals. Length bins are quintiles of the text length. Position bins are equal-width intervals
of the anchor centre's relative position. The position values are length-adjusted: every position bin is evaluated
with the same mix of lengths.}
\label{fig:oarw_anchors_length}
\end{figure}
""" % N_MODELS)
(DIR / "figure_window.tex").write_text(r"""\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figure_window.pdf}
\caption{OARelatedWork-anchors: Hit as a function of the length limit, i.e., the maximum number of words a
prediction may add on each side of the anchor (the task asks for about five), averaged over the %d models.
The dotted line marks the limit of %d words used in the tables.}
\label{fig:oarw_anchors_window}
\end{figure}
""" % (N_MODELS, WINDOW))
print("wrote figure_length.tex, figure_window.tex")
