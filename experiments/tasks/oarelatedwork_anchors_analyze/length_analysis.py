#!/usr/bin/env python3
"""OARelatedWork-anchors: Hit and Hit_inf by input length and by anchor position, and Hit by window limit.

Uses make_tables.py's loading and scoring (same examples, same metric definitions). For each
subset, the examples are split
  by text length   into N_BINS bins with equal numbers of examples (length in characters,
                   so the bins are the same for every tokenizer), and
  by anchor position  into N_BINS equal-width bins of the anchor's relative position in
                   the text (centre of the anchor / text length; 0 = start, 1 = end).
For every bin, metric (hit, hit_any) and configuration, the score is averaged over the six
models, with a 95% bootstrap CI (10,000 resamples of the bin's examples, the same for all
models and configurations). Per-model values are written too.

Position bins are length-adjusted (axis "position"; the unadjusted values are written as
axis "position_raw"): the position bins differ in their mix of text lengths (on paragraphs,
anchors in the middle sit in shorter texts, because a long anchor in a short text is
necessarily central), and Hit falls with length. So within each position bin the score is
computed separately for each length bin (cells with fewer than MIN_CELL examples are left
out) and these values are averaged with equal weights, i.e. every position bin is scored
as if it had the same mix of lengths. The bootstrap resamples the position bin's examples
and recomputes the adjusted value.

Trend test (Hit): for the gains over plain greedy decoding (8 - 2, 9 - 2, 16 - 2) and the
effect of the fix (9 - 8), the difference between the last and the first length bin, with a
95% bootstrap CI (the two bins resampled independently) and a two-sided bootstrap p-value.

Window robustness: Hit for window limits 0..MAX_WINDOW words per side (average over models).

    python length_analysis.py   # writes length_bins.csv, length_trend.csv and window_curve.csv;
                                # plot_length.py turns them into figure_length.pdf and figure_window.pdf
"""
import csv

import numpy as np

import make_tables as mt

N_BINS = 5
N_BOOT = 10_000
SEED = 42
CFG = {mt.CONFIG_NUMBER[s]: s for s in mt.SELECTED}
TREND = [(8, 2), (9, 2), (16, 2), (9, 8)]
METRICS = ["hit", "hit_any"]
MAX_WINDOW = 50
MIN_CELL = 10  # minimum number of examples of a (position bin, length bin) cell

data = mt.load_runs()
scores = mt.score_runs(data)
rng = np.random.default_rng(SEED)

bin_rows, trend_rows, curve_rows = [], [], []
for skey, sdisplay, _ in mt.SUBSETS:
    d = data[skey]
    texts = [d["examples"][i][0] for i in d["ids"]]
    anchors = [d["examples"][i][1] for i in d["ids"]]
    length = np.array([len(t) for t in texts])
    pos = []
    for t, a in zip(texts, anchors):
        start = t.find(a)
        assert start >= 0 and t.find(a, start + 1) < 0, "anchor must occur exactly once"
        pos.append((start + len(a) / 2) / len(t))
    pos = np.array(pos)
    # model x example score matrices per metric and configuration
    S = {(k, c): np.stack([scores[(m, s)][f"{skey}_{k}"][0] for m, _, _ in mt.MODELS]) for k in METRICS for c, s in CFG.items()}
    H = {c: S[("hit", c)] for c in CFG}  # trend test on Hit

    # window robustness: largest number of extra words on either side for every hit (inf otherwise)
    for c, s in CFG.items():
        widths = []
        for m, _, _ in mt.MODELS:
            recs = d["runs"][(m, s)]
            w = []
            for i, (t, a) in zip(d["ids"], zip(texts, anchors)):
                p = recs[i]["prediction"] or ""
                w.append(max(mt.side_words(p, a)) if mt.safe_in(p, t) and mt.safe_in(a, p) else np.inf)
            widths.append(w)
        widths = np.array(widths)
        assert np.array_equal((widths <= mt.WINDOW).astype(float), S[("hit", c)])
        for lim in range(MAX_WINDOW + 1):
            curve_rows.append({"subset": skey, "config": c, "window": lim,
                               "hit": round(100 * float((widths <= lim).mean()), 3)})
        curve_rows.append({"subset": skey, "config": c, "window": "inf", "hit": round(100 * float(np.isfinite(widths).mean()), 3)})

    edges_len = np.quantile(length, np.linspace(0, 1, N_BINS + 1))
    bin_len = np.clip(np.searchsorted(edges_len, length, side="right") - 1, 0, N_BINS - 1)
    edges_pos = np.linspace(0, 1, N_BINS + 1)
    bin_pos = np.clip(np.searchsorted(edges_pos, pos, side="right") - 1, 0, N_BINS - 1)

    axes = (("length", bin_len, edges_len, length, False), ("position_raw", bin_pos, edges_pos, pos, False),
            ("position", bin_pos, edges_pos, pos, True))
    for axis, bins, edges, values, adjust in axes:
        for b in range(N_BINS):
            idx = np.flatnonzero(bins == b)
            k = len(idx)
            W = rng.multinomial(k, np.full(k, 1 / k), size=N_BOOT).astype(np.float32)
            # length cells within this bin (a single cell = no adjustment)
            cells = [np.flatnonzero(bin_len[idx] == j) for j in range(N_BINS)] if adjust else [np.arange(k)]
            cells = [cl for cl in cells if len(cl) >= (MIN_CELL if adjust else 1)]

            def score(x):
                """x: values per example of the bin (or models x examples) -> adjusted mean."""
                return np.mean([x[..., cl].mean(axis=-1) for cl in cells], axis=0)

            def boot_score(x):
                means = []
                for cl in cells:
                    den = W[:, cl].sum(axis=1)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        means.append((W[:, cl] @ x[cl]) / den)  # nan if a resample has no example of the cell
                return np.nanmean(np.stack(means), axis=0)

            for metric, c in ((metric, c) for metric in METRICS for c in CFG):
                per_model = S[(metric, c)][:, idx]
                avg = per_model.mean(axis=0)
                boot = 100 * boot_score(avg)
                row = {"subset": skey, "axis": axis, "bin": b, "lo": round(float(edges[b]), 4),
                       "hi": round(float(edges[b + 1]), 4), "median": round(float(np.median(values[idx])), 4),
                       "n": k, "cells": len(cells), "metric": metric, "config": c, "model": "AVERAGE",
                       "score": round(100 * float(score(avg)), 3),
                       "ci_low": round(float(np.percentile(boot, 2.5)), 3),
                       "ci_high": round(float(np.percentile(boot, 97.5)), 3)}
                bin_rows.append(row)
                for (m, display, _), v in zip(mt.MODELS, per_model):
                    bin_rows.append({**row, "model": display, "score": round(100 * float(score(v)), 3),
                                     "ci_low": "", "ci_high": ""})

    # trend: gain in the longest vs the shortest length bin
    first, last = np.flatnonzero(bin_len == 0), np.flatnonzero(bin_len == N_BINS - 1)
    Wf = rng.multinomial(len(first), np.full(len(first), 1 / len(first)), size=N_BOOT).astype(np.float32)
    Wl = rng.multinomial(len(last), np.full(len(last), 1 / len(last)), size=N_BOOT).astype(np.float32)
    for a, b in TREND:
        g = (H[a] - H[b]).mean(axis=0)  # per example, averaged over models
        gf, gl = 100 * g[first].mean(), 100 * g[last].mean()
        boot = 100 * (Wl @ g[last]) / len(last) - 100 * (Wf @ g[first]) / len(first)
        p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
        trend_rows.append({"subset": skey, "comparison": f"{a}-{b}", "gain_shortest_bin": round(gf, 2),
                           "gain_longest_bin": round(gl, 2), "difference": round(gl - gf, 2),
                           "ci_low": round(float(np.percentile(boot, 2.5)), 2),
                           "ci_high": round(float(np.percentile(boot, 97.5)), 2), "p": p})

for name, rows in (("length_bins.csv", bin_rows), ("length_trend.csv", trend_rows), ("window_curve.csv", curve_rows)):
    with open(mt.OUT_DIR / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

for skey, _, _ in mt.SUBSETS:
    for axis in ("length", "position_raw", "position"):
        print(f"\n{skey} by {axis} (Hit):  bin [lo, hi) n | " + "  ".join(f"cfg{c:>2}" for c in CFG))
        for b in range(N_BINS):
            rs = [r for r in bin_rows if r["subset"] == skey and r["axis"] == axis and r["bin"] == b
                  and r["model"] == "AVERAGE" and r["metric"] == "hit"]
            print(f"  {b} [{rs[0]['lo']:>9}, {rs[0]['hi']:>9}) {rs[0]['n']:4d} {rs[0]['cells']}c | " + "  ".join(f"{r['score']:5.1f}" for r in rs))
    print(f"\n{skey} Hit by window limit: " + "  ".join(
        f"w={w}: " + "/".join(f"{r['hit']:.1f}" for r in curve_rows if r["subset"] == skey and r["window"] == w)
        for w in (0, 5, 10, 20, 50, "inf")) + "   (configs " + "/".join(map(str, CFG)) + ")")
print("\nTrend in Hit (gain in longest minus shortest length bin):")
for r in trend_rows:
    print(f"  {r['subset']:9s} {r['comparison']:5s} {r['gain_shortest_bin']:+6.1f} -> {r['gain_longest_bin']:+6.1f}: "
          f"{r['difference']:+6.1f} [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}] p={r['p']:.3g}")
