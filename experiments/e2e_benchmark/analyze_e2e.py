#!/usr/bin/env python3
"""Analysis of the end-to-end benchmark (e2e_benchmark.py): within-loop constraint overhead.

Reads every results/<model>/<subset>/<mode>/examples.jsonl that exists. Per example and backend the
median over repetitions is taken; then for each pair (constrained, baseline) of the SAME generation loop
the per-example ratio constrained / baseline is computed:
  HF loop:       hf_egd_fix / hf_plain, hf_egd_nofix / hf_plain
  Guidance loop: guidance_constrained / guidance_unconstrained
and, labelled as cross-loop raw comparisons (they mix loop speed and constraint cost):
  guidance_constrained / hf_egd_fix, guidance_unconstrained / hf_plain.
Fixed mode: an example enters a pair only if both runs produced exactly N tokens (no dead end, no error).

Outputs (in --out):
  overhead.csv / .md / .tex          per model, subset, mode, pair, metric: n, medians of both sides, mean ratio
                                     with bootstrap 95% CI (resampling examples), median ratio with CI, geometric mean
  overhead_by_quintile.csv / .md / .tex   the same per byte-length quintile (tpot_s, step_s, ttft_s, total_s)
  memory_delta.*                     peak GPU / RSS memory above the start of the run: additive differences (MiB)
  guidance_healing.*                 how often token healing differs within the Guidance pair
  natural mode: total_s and gen_s are not reported as overheads (output lengths differ)
  across_models.csv / .md / .tex     geometric mean over models of the per-model geometric-mean ratios (headline)
                                     and of the per-model mean ratios
  absolute.csv / .md / .tex          per backend medians (incl. build_s, constraint_s, n_tokens, forward_calls)
  table_headline_e2e.csv / .md / .tex   compact headline tables (ratios and absolute medians)
  overhead_vs_length_<subset>_<mode>_<metric>.png   per-example ratio vs input length (needs matplotlib)

  python analyze_e2e.py [--results results] [--out analysis]
"""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = [
    ("hf_egd_fix", "hf_plain", "HF loop: EGD (fix) / plain"),
    ("hf_egd_nofix", "hf_plain", "HF loop: EGD (no fix) / plain"),
    ("guidance_constrained", "guidance_unconstrained", "Guidance loop: grammar / unconstrained"),
    ("guidance_constrained", "hf_egd_fix", "cross-loop raw: Guidance / EGD (fix)"),
    ("guidance_unconstrained", "hf_plain", "cross-loop raw: Guidance loop / HF loop (no constraint)"),
]
WITHIN = PAIRS[:3]
METRICS = ["tpot_s", "step_s", "ttft_s", "total_s", "gen_s", "total_per_token_s", "peak_gpu_mb"]  # ratios
NATURAL_EXCLUDED = {"total_s", "gen_s"}  # natural mode: output lengths differ, whole-run times are not comparable
DIFF_METRICS = ["peak_gpu_delta_mb", "rss_peak_delta_mb"]                    # additive differences (can be ~0)
Q_METRICS = ["tpot_s", "step_s", "ttft_s", "total_s"]
ABS_METRICS = ["total_s", "build_s", "ttft_s", "tpot_s", "step_s", "decode_s", "constraint_s", "n_tokens",
               "ff_tokens", "ff_share", "overshoot", "forward_calls", "healed_tokens", "peak_gpu_mb",
               "peak_gpu_delta_mb", "rss_peak_delta_mb"]
MODEL_ORDER = ["Qwen/Qwen2.5-0.5B-Instruct", "meta-llama/Llama-3.2-3B-Instruct", "Qwen/Qwen3.5-9B",
               "openai/gpt-oss-20b", "allenai/Olmo-3.1-32B-Instruct", "meta-llama/Llama-3.3-70B-Instruct"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def load(results):
    rows = []
    for p in sorted(Path(results).glob("*/*/*/examples.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def aggregate(rows):
    """(model, subset, mode) -> example_idx -> backend -> medians over reps (only successful runs)."""
    groups = defaultdict(list)
    for r in rows:
        if r.get("error") is None:
            groups[(r["model"], r["subset"], r["mode"], r["example_idx"], r["backend"])].append(r)
    agg = defaultdict(lambda: defaultdict(dict))
    for (model, subset, mode, idx, backend), rs in groups.items():
        d = {"text_bytes": rs[0]["text_bytes"], "quintile": rs[0]["quintile"], "reps": len(rs),
             "full": all(r.get("fixed_ok", True) and not r.get("dead_end") for r in rs)}
        for m in set(METRICS) | set(DIFF_METRICS) | set(ABS_METRICS):
            vals = [r[m] for r in rs if r.get(m) is not None]
            d[m] = statistics.median(vals) if vals else None
        agg[(model, subset, mode)][idx][backend] = d
    return agg


def boot_ci(x, stat, n_boot, rng):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        v = stat(x) if len(x) else float("nan")
        return v, v
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    s = np.array([stat(x[i]) for i in idx])
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def ratio_stats(a, b, n_boot, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0) & (a > 0)
    a, b = a[ok], b[ok]
    r = a / b
    out = {"n": int(len(r)), "median_a": float(np.median(a)) if len(a) else None,
           "median_b": float(np.median(b)) if len(b) else None}
    if len(r) == 0:
        return out | {k: None for k in ["mean_ratio", "mean_lo", "mean_hi", "median_ratio", "median_lo", "median_hi", "geomean_ratio"]}
    out["mean_ratio"] = float(r.mean())
    out["mean_lo"], out["mean_hi"] = boot_ci(r, np.mean, n_boot, rng)
    out["median_ratio"] = float(np.median(r))
    out["median_lo"], out["median_hi"] = boot_ci(r, np.median, n_boot, rng)
    out["geomean_ratio"] = float(np.exp(np.log(r).mean()))
    return out


def diff_stats(a, b, n_boot, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = a - b
    out = {"n": int(len(d)), "median_a": float(np.median(a)) if len(a) else None,
           "median_b": float(np.median(b)) if len(b) else None}
    if len(d) == 0:
        return out | {k: None for k in ["mean_diff", "mean_lo", "mean_hi", "median_diff", "median_lo", "median_hi"]}
    out["mean_diff"] = float(d.mean())
    out["mean_lo"], out["mean_hi"] = boot_ci(d, np.mean, n_boot, rng)
    out["median_diff"] = float(np.median(d))
    out["median_lo"], out["median_hi"] = boot_ci(d, np.median, n_boot, rng)
    return out


def pair_values(examples, a, b, metric, mode, quintile=None):
    xa, xb, lens = [], [], []
    for idx, bk in examples.items():
        if a not in bk or b not in bk:
            continue
        if mode == "fixed" and not (bk[a]["full"] and bk[b]["full"]):
            continue
        if quintile is not None and bk[a]["quintile"] != quintile:
            continue
        va, vb = bk[a].get(metric), bk[b].get(metric)
        if va is None or vb is None:
            continue
        xa.append(va)
        xb.append(vb)
        lens.append(bk[a]["text_bytes"])
    return xa, xb, lens


def fmt(v, d=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    return f"{v:.{d}g}" if abs(v) < 1e4 else f"{v:.0f}"


def write_tables(rows, cols, out, name, caption):
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})
    show = [c for c in cols if c not in ("mean_lo", "mean_hi", "median_lo", "median_hi")]
    def cell(r, c):
        if c == "mean_ratio" and r.get("mean_ratio") is not None:
            return f"{fmt(r['mean_ratio'])} [{fmt(r['mean_lo'])}, {fmt(r['mean_hi'])}]"
        if c == "median_ratio" and r.get("median_ratio") is not None and "median_lo" in r:
            return f"{fmt(r['median_ratio'])} [{fmt(r['median_lo'])}, {fmt(r['median_hi'])}]"
        if c == "mean_diff" and r.get("mean_diff") is not None:
            return f"{fmt(r['mean_diff'])} [{fmt(r['mean_lo'])}, {fmt(r['mean_hi'])}]"
        if c == "median_diff" and r.get("median_diff") is not None:
            return f"{fmt(r['median_diff'])} [{fmt(r['median_lo'])}, {fmt(r['median_hi'])}]"
        v = r.get(c)
        return fmt(v) if isinstance(v, float) else ("-" if v is None else str(v))
    md = [f"### {caption}", "", "| " + " | ".join(show) + " |", "|" + "---|" * len(show)]
    md += ["| " + " | ".join(cell(r, c) for c in show) + " |" for r in rows]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    tex = [r"\begin{table*}[t]", r"\centering", r"\small", r"\resizebox{\textwidth}{!}{%",
           r"\begin{tabular}{" + "l" * len(show) + "}", r"\toprule",
           " & ".join(esc(c) for c in show) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(cell(r, c)) for c in show) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{esc(caption)}}}", r"\end{table*}"]
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n")


def plot(agg, out, metric):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker
    except ImportError:
        print("matplotlib not available: plot skipped")
        return
    by_sm = defaultdict(list)
    for (model, subset, mode) in agg:
        by_sm[(subset, mode)].append(model)
    for (subset, mode), models in by_sm.items():
        if mode == "natural" and metric in NATURAL_EXCLUDED:
            continue
        models = sorted(models, key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)
        fig, axes = plt.subplots(1, len(WITHIN), figsize=(5 * len(WITHIN), 4), sharey=True, squeeze=False)
        for ax, (a, b, label) in zip(axes[0], WITHIN):
            for mi, model in enumerate(models):
                xa, xb, lens = pair_values(agg[(model, subset, mode)], a, b, metric, mode)
                if not xa:
                    continue
                xa, xb, lens = np.asarray(xa, float), np.asarray(xb, float), np.asarray(lens, float)
                ok = np.isfinite(xa) & np.isfinite(xb) & (xa > 0) & (xb > 0)
                if not ok.any():
                    continue
                r, lens = xa[ok] / xb[ok], lens[ok]
                color = COLORS[MODEL_ORDER.index(model) if model in MODEL_ORDER else mi % len(COLORS)]
                ax.scatter(lens, r, s=14, alpha=0.6, color=color, edgecolors="white", linewidths=0.5,
                           label=model.split("/")[-1])
                order = np.argsort(lens)
                lens_s, r_s = lens[order], r[order]
                if len(r_s) >= 5:  # running median over 5 length bins
                    bins = np.array_split(np.arange(len(r_s)), 5)
                    ax.plot([np.median(lens_s[i]) for i in bins], [np.median(r_s[i]) for i in bins], color=color, lw=2)
            ax.axhline(1.0, color="#666666", lw=1, ls="--")
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
            ax.set_title(label, fontsize=10)
            ax.set_xlabel("input text length (bytes)")
            ax.grid(True, which="major", color="#dddddd", lw=0.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[0][0].set_ylabel(f"{metric} ratio (constrained / baseline)")
        handles, labels = [], []
        for ax in axes[0]:
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in labels:
                    handles.append(h)
                    labels.append(l)
        if handles:
            fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)), frameon=False, fontsize=9)
        fig.suptitle(f"Constraint overhead within each loop vs input length ({subset}, {mode} stopping)", fontsize=11)
        fig.tight_layout(rect=(0, 0.08, 1, 0.95))
        path = out / f"overhead_vs_length_{subset}_{mode}_{metric}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"wrote {path}")


HEADLINE_RATIOS = [  # (column label, mode, pair label, metric)
    ("EGD+fix total", "fixed", "HF loop: EGD (fix) / plain", "total_s"),
    ("EGD+fix per token", "fixed", "HF loop: EGD (fix) / plain", "tpot_s"),
    ("EGD no fix total", "fixed", "HF loop: EGD (no fix) / plain", "total_s"),
    ("EGD no fix per token", "fixed", "HF loop: EGD (no fix) / plain", "tpot_s"),
    ("Guidance total", "fixed", "Guidance loop: grammar / unconstrained", "total_s"),
    ("Guidance per token", "fixed", "Guidance loop: grammar / unconstrained", "tpot_s"),
    ("EGD+fix per token, natural", "natural", "HF loop: EGD (fix) / plain", "tpot_s"),
    ("Guidance per token, natural", "natural", "Guidance loop: grammar / unconstrained", "tpot_s"),
]
HEADLINE_ABS = [  # (column label, backend, metric, scale): fixed mode, medians over texts
    ("plain total s", "hf_plain", "total_s", 1), ("EGD+fix total s", "hf_egd_fix", "total_s", 1),
    ("EGD+fix build s", "hf_egd_fix", "build_s", 1), ("Guidance build s", "guidance_constrained", "build_s", 1),
    ("plain ms/token", "hf_plain", "tpot_s", 1e3), ("EGD+fix ms/token", "hf_egd_fix", "tpot_s", 1e3),
    ("EGD no fix ms/token", "hf_egd_nofix", "tpot_s", 1e3),
    ("Guidance unconstr. ms/token", "guidance_unconstrained", "tpot_s", 1e3),
    ("Guidance constr. ms/token", "guidance_constrained", "tpot_s", 1e3),
]


def headline_e2e(overhead, absolute, out):
    """Compact headline tables (table_headline_e2e.{md,csv,tex}): per model the geometric-mean ratio over texts
    (constrained / baseline within the same loop), summary = geometric mean over the models [min-max]; plus the
    absolute medians (fixed mode) the ratios come from."""
    subsets = sorted({r["subset"] for r in overhead})
    md, tex_parts, csv_rows = [], [], []
    for subset in subsets:
        models = [m for m in MODEL_ORDER if any(r["model"] == m and r["subset"] == subset for r in overhead)]
        get = {(r["model"], r["mode"], r["pair"], r["metric"]): r for r in overhead if r["subset"] == subset}
        rows = []
        for m in models:
            row = {"model": m.split("/")[-1]}
            for lab, mode, pair, met in HEADLINE_RATIOS:
                r = get.get((m, mode, pair, met))
                row[lab] = r["geomean_ratio"] if r else None
                row[lab + " n"] = r["n"] if r else None
            rows.append(row)
        summ = {"model": f"geomean over {len(models)} models"}
        for lab, *_ in HEADLINE_RATIOS:
            v = [r[lab] for r in rows if r[lab]]
            summ[lab] = float(np.exp(np.mean(np.log(v)))) if v else None
            summ[lab + " min"], summ[lab + " max"] = (min(v), max(v)) if v else (None, None)
        labs = [l for l, *_ in HEADLINE_RATIOS]
        f2 = lambda v: "-" if v is None else f"{v:.2f}"
        md += [f"### End-to-end overhead, {subset}: ratio constrained / baseline within the same loop", "",
               "Per model: geometric mean over texts of the per-text ratio (each text: median of 3 repetitions). "
               "Summary: geometric mean over the models [min-max]. Fixed = exactly 64 output tokens (texts where a "
               "constrained run ended early are excluded, see absolute.md n_not_full); natural = the model stops "
               "itself (whole-run times not compared, output lengths differ). Baselines: EGD vs plain HF generate "
               "without any logits processor; Guidance constrained vs Guidance unconstrained (same loop, also "
               "parsed and masked by llguidance).", "",
               "| Model | " + " | ".join(labs) + " |", "|---|" + "---|" * len(labs)]
        md += ["| " + r["model"] + " | " + " | ".join(f2(r[l]) for l in labs) + " |" for r in rows]
        md += ["| **" + summ["model"] + "** | " + " | ".join(
            f"**{f2(summ[l])}** [{f2(summ[l + ' min'])}-{f2(summ[l + ' max'])}]" for l in labs) + " |", ""]
        for r in rows + [summ]:
            csv_rows.append({"table": "ratios", "subset": subset} | r)
        # absolute medians
        A = {(r["model"], r["backend"]): r for r in absolute if r["subset"] == subset and r["mode"] == "fixed"}
        alabs = [l for l, *_ in HEADLINE_ABS]
        arows = []
        for m in models:
            row = {"model": m.split("/")[-1]}
            for lab, b, met, sc in HEADLINE_ABS:
                v = A.get((m, b), {}).get(met)
                row[lab] = v * sc if v is not None else None
            arows.append(row)
        f3 = lambda v: "-" if v is None else (f"{v:.3g}" if v < 100 else f"{v:.1f}")
        md += [f"### End-to-end absolute medians, {subset}, fixed 64 tokens", "",
               "Median over texts (each text: median of 3 repetitions). build = constraint construction before the "
               "first token. Raw times of the two loops (HF / Guidance) are different programs: compare within a loop.",
               "", "| Model | " + " | ".join(alabs) + " |", "|---|" + "---|" * len(alabs)]
        md += ["| " + r["model"] + " | " + " | ".join(f3(r[l]) for l in alabs) + " |" for r in arows]
        md += [""]
        for r in arows:
            csv_rows.append({"table": "absolute_fixed", "subset": subset} | r)
        esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
        for title, cols, rr, fm in [(f"End-to-end overhead ({esc(subset)}), ratio constrained / baseline", labs,
                                     rows + [summ], f2),
                                    (f"End-to-end absolute medians ({esc(subset)}), fixed 64 tokens", alabs, arows, f3)]:
            tex_parts += [r"\begin{table*}[t]", r"\centering", r"\small", r"\resizebox{\textwidth}{!}{%",
                          r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
                          "Model & " + " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
            tex_parts += [esc(r["model"]) + " & " + " & ".join(fm(r.get(c)) for c in cols) + r" \\" for r in rr]
            tex_parts += [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{title}}}", r"\end{table*}", ""]
    (out / "table_headline_e2e.md").write_text("\n".join(md) + "\n")
    (out / "table_headline_e2e.tex").write_text("\n".join(tex_parts) + "\n")
    keys = []
    for r in csv_rows:
        keys += [k for k in r if k not in keys]
    with open(out / "table_headline_e2e.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(csv_rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--out", default=str(HERE / "analysis"))
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot_metrics", nargs="+", default=["total_s", "tpot_s"])
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = load(a.results)
    if not rows:
        print(f"no results under {a.results}")
        return
    agg = aggregate(rows)
    keys = sorted(agg, key=lambda k: (k[1], k[2], MODEL_ORDER.index(k[0]) if k[0] in MODEL_ORDER else 99, k[0]))

    overhead, by_q, absolute, memdiff, healing = [], [], [], [], []
    for (model, subset, mode) in keys:
        ex = agg[(model, subset, mode)]
        backends = sorted({b for bk in ex.values() for b in bk})
        for b in backends:
            r = {"model": model, "subset": subset, "mode": mode, "backend": b, "n_examples": sum(b in bk for bk in ex.values())}
            for m in ABS_METRICS:  # fixed mode: the same filtered (exactly-N) runs as the overhead tables
                vals = [bk[b][m] for bk in ex.values() if b in bk and bk[b].get(m) is not None
                        and (mode != "fixed" or bk[b]["full"])]
                r[m] = statistics.median(vals) if vals else None
            vals = [bk[b]["ff_share"] for bk in ex.values() if b in bk and bk[b].get("ff_share") is not None]
            r["ff_share_mean"] = float(np.mean(vals)) if vals else None
            if mode == "fixed":
                r["n_not_full"] = sum(1 for bk in ex.values() if b in bk and not bk[b]["full"])
                r["n_overshoot"] = sum(1 for bk in ex.values() if b in bk and (bk[b].get("overshoot") or 0) > 0)
            absolute.append(r)
        for a_, b_, label in PAIRS:
            for m in METRICS:
                if mode == "natural" and m in NATURAL_EXCLUDED:
                    continue
                xa, xb, _ = pair_values(ex, a_, b_, m, mode)
                if not xa:
                    continue
                overhead.append({"model": model, "subset": subset, "mode": mode, "pair": label, "metric": m}
                                | ratio_stats(xa, xb, a.n_boot, rng))
            for m in DIFF_METRICS:
                xa, xb, _ = pair_values(ex, a_, b_, m, mode)
                if xa:
                    memdiff.append({"model": model, "subset": subset, "mode": mode, "pair": label, "metric": m}
                                   | diff_stats(xa, xb, a.n_boot, rng))
            if (a_, b_, label) in WITHIN:
                for q in sorted({bk[a_]["quintile"] for bk in ex.values() if a_ in bk}):
                    for m in Q_METRICS:
                        if mode == "natural" and m in NATURAL_EXCLUDED:
                            continue
                        xa, xb, lens = pair_values(ex, a_, b_, m, mode, quintile=q)
                        if not xa:
                            continue
                        by_q.append({"model": model, "subset": subset, "mode": mode, "pair": label, "metric": m,
                                     "quintile": q, "bytes_min": min(lens), "bytes_max": max(lens)}
                                    | ratio_stats(xa, xb, a.n_boot, rng))

        # token healing within the Guidance pair: if only one side re-generates the prompt's last token, it does
        # 1-2 more forward calls, which biases TTFT / total time (not TPOT, which starts after the healed token)
        pairs = [bk for bk in ex.values() if "guidance_constrained" in bk and "guidance_unconstrained" in bk
                 and (mode != "fixed" or (bk["guidance_constrained"]["full"] and bk["guidance_unconstrained"]["full"]))]
        if pairs:
            hd = [bk["guidance_constrained"].get("healed_tokens") != bk["guidance_unconstrained"].get("healed_tokens")
                  for bk in pairs]
            fd = [(bk["guidance_constrained"].get("forward_calls") or 0) - (bk["guidance_constrained"].get("n_tokens") or 0)
                  - (bk["guidance_unconstrained"].get("forward_calls") or 0) + (bk["guidance_unconstrained"].get("n_tokens") or 0)
                  for bk in pairs]
            healing.append({"model": model, "subset": subset, "mode": mode, "n_pairs": len(pairs),
                            "healing_mismatch": sum(hd), "healing_mismatch_rate": sum(hd) / len(pairs),
                            "median_extra_forwards_constrained_minus_unconstrained": float(np.median(fd)),
                            "constrained_healed_median": statistics.median(
                                [bk["guidance_constrained"].get("healed_tokens") or 0 for bk in pairs]),
                            "unconstrained_healed_median": statistics.median(
                                [bk["guidance_unconstrained"].get("healed_tokens") or 0 for bk in pairs])})

    across = []
    groups = defaultdict(list)
    for r in overhead:
        if r["mean_ratio"] and r["geomean_ratio"]:
            groups[(r["subset"], r["mode"], r["pair"], r["metric"])].append(r)
    for (subset, mode, pair, m), rs in sorted(groups.items()):
        across.append({"subset": subset, "mode": mode, "pair": pair, "metric": m, "n_models": len(rs),
                       "models": " ".join(x["model"].split("/")[-1] for x in rs),
                       # headline: geometric mean over models of the per-model geometric-mean ratios (symmetric in
                       # constrained/baseline); the arithmetic-mean variant is kept for reference
                       "geomean_of_geomean_ratios": float(np.exp(np.mean(np.log([x["geomean_ratio"] for x in rs])))),
                       "geomean_of_mean_ratios": float(np.exp(np.mean(np.log([x["mean_ratio"] for x in rs])))),
                       "min_mean_ratio": min(x["mean_ratio"] for x in rs), "max_mean_ratio": max(x["mean_ratio"] for x in rs)})

    stat_cols = ["n", "median_a", "median_b", "mean_ratio", "mean_lo", "mean_hi", "median_ratio", "median_lo", "median_hi", "geomean_ratio"]
    write_tables(overhead, ["model", "subset", "mode", "pair", "metric"] + stat_cols, out, "overhead",
                 "Constraint overhead (ratio constrained / baseline, per-example; mean with bootstrap 95% CI)")
    write_tables(by_q, ["model", "subset", "mode", "pair", "metric", "quintile", "bytes_min", "bytes_max"] + stat_cols,
                 out, "overhead_by_quintile", "Constraint overhead by input-length quintile")
    write_tables(across, ["subset", "mode", "pair", "metric", "n_models", "models", "geomean_of_geomean_ratios",
                          "geomean_of_mean_ratios", "min_mean_ratio", "max_mean_ratio"], out, "across_models",
                 "Across models: geometric mean of the per-model geometric-mean ratios (headline) and of the mean ratios")
    write_tables(memdiff, ["model", "subset", "mode", "pair", "metric", "n", "median_a", "median_b", "mean_diff",
                           "mean_lo", "mean_hi", "median_diff", "median_lo", "median_hi"], out, "memory_delta",
                 "Memory above the start of the run: difference constrained - baseline in MiB (GPU primary, RSS secondary)")
    write_tables(healing, ["model", "subset", "mode", "n_pairs", "healing_mismatch", "healing_mismatch_rate",
                           "median_extra_forwards_constrained_minus_unconstrained", "constrained_healed_median",
                           "unconstrained_healed_median"], out, "guidance_healing",
                 "Token healing within the Guidance pair (affects TTFT / total time, not TPOT)")
    write_tables(absolute, ["model", "subset", "mode", "backend", "n_examples", "n_not_full", "n_overshoot",
                            "ff_share_mean"] + ABS_METRICS, out,
                 "absolute", "Absolute medians per backend (raw times of different loops are not comparable)")
    headline_e2e(overhead, absolute, out)
    for m in a.plot_metrics:
        plot(agg, out, m)
    print(f"{len(rows)} runs, {len(keys)} model/subset/mode groups -> {out}")
    print((out / "overhead.md").read_text())


if __name__ == "__main__":
    main()
