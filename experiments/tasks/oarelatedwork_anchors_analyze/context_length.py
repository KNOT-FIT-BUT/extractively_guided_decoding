#!/usr/bin/env python3
"""OARelatedWork-anchors: context-aware Hit (Hit>=1, Hit>=3) and anchor-only share (AO) by text
length and anchor position.

Same bins and the same procedure as length_analysis.py (which it does not change):
  length        N_BINS equal-count bins of the text length in characters
  position_raw  N_BINS equal-width bins of the anchor centre's relative position
  position      the same, length-adjusted (mean over the length bins within each position
                bin, cells with fewer than MIN_CELL examples left out); Hit>=k only
Metric definitions as in make_tables.py:
  hit_ctx1, hit_ctx3  share of all examples of the bin (%), averaged over the six models
  anchor_only         share of the Hit predictions of the bin (%) that only repeat the anchor;
                      computed per model as (anchor-only hits) / (hits) within the bin, then
                      averaged over the models that have a hit in the bin (nanmean).
                      length and position_raw only (a ratio has no simple length adjustment).
95% bootstrap CIs: 10,000 resamples of the bin's examples, the same for all models and
configurations; for AO, numerator and denominator come from the same resample.

Per-bin paired differences (axis length, hit_ctx1 / hit_ctx3): 9-8 (fix vs no fix), 9-2, 8-2,
averaged over models, 95% CI and two-sided p from the bin's resamples (single tests, not
corrected) -> context_length_diffs.csv; table: context_length_table.py.

Trend (longest minus shortest length bin, the two bins resampled independently):
  hit_ctx1 / hit_ctx3: gains 8-2, 9-2, 16-2, 9-8 (as length_analysis.py for Hit)
  anchor_only: AO itself for every plotted configuration

    python context_length.py   # writes context_length_bins.csv, context_length_trend.csv, context_length_diffs.csv;
                               # plot_context_length.py turns them into figure_context_length.pdf
"""
import csv
import warnings

import numpy as np

import make_tables as mt

N_BINS = 5
N_BOOT = 10_000
SEED = 4242  # independent of length_analysis.py
CFG = {mt.CONFIG_NUMBER[s]: s for s in mt.SELECTED}
TREND = [(8, 2), (9, 2), (16, 2), (9, 8)]
CTX = ["hit_ctx1", "hit_ctx3"]
MIN_CELL = 10

warnings.simplefilter("ignore", RuntimeWarning)  # nan-means over models / resamples without hits
data = mt.load_runs()
scores = mt.score_runs(data)
rng = np.random.default_rng(SEED)


def boot_weights(k):
    return rng.multinomial(k, np.full(k, 1 / k), size=N_BOOT).astype(np.float32)


def ratio_avg(num, den):
    """num, den: models x examples -> AO in %, nan-mean over models with hits."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * float(np.nanmean(num.sum(axis=1) / den.sum(axis=1)))


def ratio_boot(W, num, den):
    """W: resamples x examples -> AO per resample (%), nan-mean over models."""
    with np.errstate(invalid="ignore", divide="ignore"):
        per_model = (W @ num.T.astype(np.float32)) / (W @ den.T.astype(np.float32))  # resamples x models
    return 100 * np.nanmean(per_model, axis=1)


BIN_DIFFS = [(9, 8), (9, 2), (8, 2)]  # per-bin paired differences (axis length): fix vs no fix, vs plain greedy
bin_rows, trend_rows, diff_rows = [], [], []
for skey, _, _ in mt.SUBSETS:
    d = data[skey]
    texts = [d["examples"][i][0] for i in d["ids"]]
    anchors = [d["examples"][i][1] for i in d["ids"]]
    length = np.array([len(t) for t in texts])
    pos = np.array([(t.find(a) + len(a) / 2) / len(t) for t, a in zip(texts, anchors)])
    S = {(k, c): np.stack([scores[(m, s)][f"{skey}_{k}"][0] for m, _, _ in mt.MODELS]) for k in CTX + ["hit"]
         for c, s in CFG.items()}
    AO = {c: np.stack([scores[(m, s)][f"{skey}_anchor_only"][0] for m, _, _ in mt.MODELS]) for c, s in CFG.items()}
    for c in CFG:  # denominator of AO is the original Hit
        assert all(np.array_equal(scores[(m, CFG[c])][f"{skey}_anchor_only"][1], S[("hit", c)][j])
                   for j, (m, _, _) in enumerate(mt.MODELS))

    edges_len = np.quantile(length, np.linspace(0, 1, N_BINS + 1))
    bin_len = np.clip(np.searchsorted(edges_len, length, side="right") - 1, 0, N_BINS - 1)
    edges_pos = np.linspace(0, 1, N_BINS + 1)
    bin_pos = np.clip(np.searchsorted(edges_pos, pos, side="right") - 1, 0, N_BINS - 1)

    for axis, bins, edges, values, adjust in (("length", bin_len, edges_len, length, False),
                                              ("position_raw", bin_pos, edges_pos, pos, False),
                                              ("position", bin_pos, edges_pos, pos, True)):
        for b in range(N_BINS):
            idx = np.flatnonzero(bins == b)
            k = len(idx)
            W = boot_weights(k)
            cells = [np.flatnonzero(bin_len[idx] == j) for j in range(N_BINS)] if adjust else [np.arange(k)]
            cells = [cl for cl in cells if len(cl) >= (MIN_CELL if adjust else 1)]
            base = {"subset": skey, "axis": axis, "bin": b, "lo": round(float(edges[b]), 4),
                    "hi": round(float(edges[b + 1]), 4), "median": round(float(np.median(values[idx])), 4),
                    "n": k, "cells": len(cells)}

            for metric in CTX:
                for c in CFG:
                    per_model = S[(metric, c)][:, idx]
                    avg = per_model.mean(axis=0)
                    score = lambda x: np.mean([x[..., cl].mean(axis=-1) for cl in cells], axis=0)
                    means = []
                    for cl in cells:
                        with np.errstate(invalid="ignore", divide="ignore"):
                            means.append((W[:, cl] @ avg[cl]) / W[:, cl].sum(axis=1))
                    boot = 100 * np.nanmean(np.stack(means), axis=0)
                    row = {**base, "metric": metric, "config": c, "model": "AVERAGE", "n_hits": "",
                           "score": round(100 * float(score(avg)), 3),
                           "ci_low": round(float(np.percentile(boot, 2.5)), 3),
                           "ci_high": round(float(np.percentile(boot, 97.5)), 3)}
                    bin_rows.append(row)
                    for (m, display, _), v in zip(mt.MODELS, per_model):
                        bin_rows.append({**row, "model": display, "score": round(100 * float(score(v)), 3),
                                         "ci_low": "", "ci_high": ""})
                if axis == "length":  # paired differences within the bin (same resamples, no extra draws)
                    for a, b_ in BIN_DIFFS:
                        g = (S[(metric, a)] - S[(metric, b_)])[:, idx].mean(axis=0)
                        boot = 100 * (W @ g) / k
                        p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
                        diff_rows.append({**base, "metric": metric, "comparison": f"{a}-{b_}",
                                          "diff": round(100 * float(g.mean()), 3),
                                          "ci_low": round(float(np.percentile(boot, 2.5)), 3),
                                          "ci_high": round(float(np.percentile(boot, 97.5)), 3), "p": p})

            if adjust:
                continue
            for c in CFG:
                num, den = AO[c][:, idx], S[("hit", c)][:, idx]
                boot = ratio_boot(W, num, den)
                row = {**base, "metric": "anchor_only", "config": c, "model": "AVERAGE",
                       "n_hits": round(float(den.sum(axis=1).mean()), 1),  # hits per model, averaged
                       "score": round(ratio_avg(num, den), 3),
                       "ci_low": round(float(np.nanpercentile(boot, 2.5)), 3),
                       "ci_high": round(float(np.nanpercentile(boot, 97.5)), 3)}
                bin_rows.append(row)
                for (m, display, _), nm, dn in zip(mt.MODELS, num, den):
                    bin_rows.append({**row, "model": display, "n_hits": int(dn.sum()),
                                     "score": round(100 * nm.sum() / dn.sum(), 3) if dn.sum() else "",
                                     "ci_low": "", "ci_high": ""})

    first, last = np.flatnonzero(bin_len == 0), np.flatnonzero(bin_len == N_BINS - 1)
    Wf, Wl = boot_weights(len(first)), boot_weights(len(last))
    for metric in CTX:
        for a, b in TREND:
            g = (S[(metric, a)] - S[(metric, b)]).mean(axis=0)
            gf, gl = 100 * g[first].mean(), 100 * g[last].mean()
            boot = 100 * (Wl @ g[last]) / len(last) - 100 * (Wf @ g[first]) / len(first)
            p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
            trend_rows.append({"subset": skey, "metric": metric, "comparison": f"{a}-{b}",
                               "shortest_bin": round(gf, 2), "longest_bin": round(gl, 2),
                               "difference": round(gl - gf, 2), "ci_low": round(float(np.percentile(boot, 2.5)), 2),
                               "ci_high": round(float(np.percentile(boot, 97.5)), 2), "p": p})
    for c in CFG:
        f_ = ratio_avg(AO[c][:, first], S[("hit", c)][:, first])
        l_ = ratio_avg(AO[c][:, last], S[("hit", c)][:, last])
        boot = ratio_boot(Wl, AO[c][:, last], S[("hit", c)][:, last]) - ratio_boot(Wf, AO[c][:, first], S[("hit", c)][:, first])
        boot = boot[~np.isnan(boot)]
        p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
        trend_rows.append({"subset": skey, "metric": "anchor_only", "comparison": str(c),
                           "shortest_bin": round(f_, 2), "longest_bin": round(l_, 2), "difference": round(l_ - f_, 2),
                           "ci_low": round(float(np.percentile(boot, 2.5)), 2),
                           "ci_high": round(float(np.percentile(boot, 97.5)), 2), "p": p})

for name, rows in (("context_length_bins.csv", bin_rows), ("context_length_trend.csv", trend_rows),
                   ("context_length_diffs.csv", diff_rows)):
    with open(mt.OUT_DIR / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

for skey, _, _ in mt.SUBSETS:
    for metric in CTX + ["anchor_only"]:
        print(f"\n{skey} {metric} by length:  bin [lo, hi) n | " + "  ".join(f"cfg{c:>2}" for c in CFG))
        for b in range(N_BINS):
            rs = [r for r in bin_rows if r["subset"] == skey and r["axis"] == "length" and r["bin"] == b
                  and r["model"] == "AVERAGE" and r["metric"] == metric]
            print(f"  {b} [{rs[0]['lo']:>9}, {rs[0]['hi']:>9}) {rs[0]['n']:4d} | " + "  ".join(f"{r['score']:5.1f}" for r in rs))
print("\nTrends (longest minus shortest length bin):")
for r in trend_rows:
    print(f"  {r['subset']:9s} {r['metric']:11s} {r['comparison']:5s} {r['shortest_bin']:+6.1f} -> {r['longest_bin']:+6.1f}: "
          f"{r['difference']:+6.1f} [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}] p={r['p']:.3g}")
