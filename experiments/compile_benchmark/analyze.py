#!/usr/bin/env python3
"""Analysis of the CPU constraint-compilation benchmark (compile_benchmark.py).

Reads    results/<model_dir>/<subset>/summary.json, examples.jsonl and (optional) total.jsonl
Writes   analysis/ (or --out)
Run      python3 analyze.py [--results results] [--out analysis]       (numpy + matplotlib only)

Only runs with a summary.json are analysed (a run writes it at its very end); every other
<model_dir>/<subset> directory is listed as skipped (on stdout and in summary.md). Fields that the run
did not record (e.g. egd_vocab_map_s, fix_sam_rss_peak_mb, total.jsonl) are left empty.

Methods: "EGD+fix" = EGD with the fix (fix_*), "EGD" = EGD without the fix (nofix_*, compilation only,
no forced output), "llg" = llguidance, the backend of Guidance (llg_*). Field definitions: docstring of
compile_benchmark.py and README.md.

llguidance does its work in two places: LLMatcher creation (llg_compile_s) parses the Lark grammar and
builds the regex AST of substring_chars of the text; the states of its derivative-based lexer DFA are
built lazily, during ALL masks (fill_next_token_bitmask), not only the first one -- so llguidance's
per-step time grows with the text, and llg_compile_first_ms is only the compile + first-mask part of it.
For symmetry EGD+fix is also reported as compile + first mask (its first mask is the most expensive
one: state 0 has the largest fan-out). The llg numbers are bare llguidance (LLMatcher + a preallocated
bitmask); Guidance 0.3.1 adds LLInterpreter, pydantic parsing of the JSON response and numpy work on
every step, so they are a LOWER BOUND on Guidance's constraint cost. Units in the outputs: times in ms (per-step times in µs),
memory in MiB (the benchmark's "MB" = 2**20 bytes), slopes in µs/byte and KiB/byte.

Outputs
-------
table_main.csv     one row per (model, subset). Columns:
    n_rows, n_summary         rows in examples.jsonl / n in summary.json (should be equal)
    vocab_size, llg_vocab_size   len(tokenizer) / llguidance's vocabulary size (summary.json)
    fork_baseline_mb          RSS noise floor of the fork-based memory measurement (summary.json)
    one-off (copied from summary.json, measured once per run, i.e. once per tokenizer and subset):
      egd_vocab_ms, egd_vocab_map_ms, egd_vocab_tree_ms, egd_vocab_rss_mb, egd_vocab_map_rss_mb,
      llg_vocab_ms, llg_vocab_rss_mb
    per text, "<metric>_median" and "<metric>_max" over the rows of examples.jsonl:
      fix_compile_ms            fix_compile_s (suffix automaton + token conversion)
      fix_compile_first_ms      fix_compile_s + fix_first_mask_s (derived)
      nofix_compile_ms          nofix_compile_s
      llg_compile_ms            llg_compile_s (grammar + LLMatcher)
      llg_first_mask_ms         llg_first_mask_s (includes llguidance's lazy lexer construction)
      llg_compile_first_ms      llg_compile_s + llg_first_mask_s (derived; llguidance's effective
                                compilation cost, since part of it is deferred to the first mask)
      fix_rss_peak_mb           peak RSS above start: compile + following the forced output (masks)
      fix_compile_rss_peak_mb   peak RSS of the EGD+fix automaton build alone (no masking), if recorded
      fix_sam_rss_peak_mb       peak RSS of the byte-level suffix automaton alone (before token conversion)
      llg_rss_peak_mb, nofix_rss_peak_mb   as fix_rss_peak_mb (nofix: compilation only)
      <m>_rss_retained_mb       only if it differs from <m>_rss_peak_mb in at least one row of the run
      fix_step_us, llg_step_us  fix_step_mean_s / llg_step_mean_s (mean per-step mask+advance time
                                over the forced output of one text; the median/max are over texts)
      steps                     forced-output length in tokens
    totals (total.jsonl, if present; fresh process, vocabulary structures not yet built), median/max:
      egd_total_ms, egd_total_vocab_ms, egd_total_automaton_ms, egd_total_path_ms, egd_total_rss_peak_mb,
      llg_total_ms, llg_total_vocab_ms, llg_total_matcher_ms, llg_total_path_ms, llg_total_rss_peak_mb,
      n_total   (the *_rss_peak_mb is the peak of the whole fresh-process run)
separate_vs_total.csv/.md   (only runs with total.jsonl) per (model, subset, method in EGD+fix, llg),
                   medians over the total.jsonl texts. Rows of total.jsonl are joined to examples.jsonl on
                   the dataset row index `idx` (if both files have it), else on `id`; n_matched = joined rows.
                   "_separate" (steady state): vocabulary one-off from summary.json (egd_vocab_s / llg_vocab_s,
                   egd_vocab_rss_mb / llg_vocab_rss_mb); constraint = fix_compile_s / llg_compile_s, path =
                   steps * *_step_mean_s, constraint RSS = fix_rss_peak_mb / llg_rss_peak_mb (peak of compile
                   + forced output) of the joined rows; sums = vocabulary + constraint (+ path), per text,
                   then median. "_total" (one fresh-process run, total.jsonl): times of the stages
                   *_total_vocab_s, egd_total_automaton_s / llg_total_matcher_s, *_total_path_s, *_total_s;
                   memory = RSS above the start AFTER each stage (*_total_rss_after_vocab_mb,
                   egd_total_rss_after_automaton_mb / llg_total_rss_after_matcher_mb,
                   *_total_rss_after_path_mb if recorded) -- these are levels, not peaks of the stages and
                   not per-stage increments (freed memory of one stage is reused by the next, and llguidance
                   builds its lexer only during the path) -- and the run's peak *_total_rss_peak_mb.
table_main.md      the same as readable Markdown ("median / max" cells, empty = not measured)
table_main.tex     booktabs, two tables: per-text costs (median, max in parentheses) per model and
                   subset; one-off costs per tokenizer (mean over the available subset runs of that
                   model, both runs measure the same thing; per-run values in the CSV)
scaling_fit.csv/.md   ordinary least squares y = a + b * bytes per (model, subset, metric), using all
                   rows of examples.jsonl (totals: rows of total.jsonl). slope b in µs/byte for times
                   (s * 1e6 / byte) and KiB/byte for memory (MiB * 1024 / byte); intercept a in ms or
                   MiB; R^2 = 1 - SS_res / SS_tot; n = rows. Column "role": "primary" = each subset
                   separately; "secondary" = "pooled" (both subsets together: the bimodal x distribution
                   gives the long texts high leverage and inflates R^2; do not quote it as the main fit).
                   Metrics that do not depend on the text (vocabulary stages of total.jsonl) are not fitted.
                   The Markdown shows the long subset (no_longer_than_32k); if not yet available, whatever is.
scaling_quintiles.csv/.md   per (model, subset): texts split into 5 groups by byte-length quintile
                   (numpy quantile edges at 0, .2, ..., 1; ties go to the lower group), for each group
                   the byte range, n, and the median of every metric (ms / µs / MiB as above).
fig_compile_time.{pdf,png}  (a) compile time vs text bytes; one panel per model; colours = methods
                   (EGD+fix compile + first mask, EGD compile, llg compile, llg compile + first mask); points =
                   texts (both subsets pooled), lines = medians in log-spaced byte bins; log-log axes.
fig_peak_rss.{pdf,png}      (b) peak RSS vs bytes, same layout (EGD+fix with masks, EGD+fix compile only
                   and suffix automaton only if recorded, EGD, llg); log x, linear y.
fig_step_time.{pdf,png}     (c) mean per-step mask+advance time vs bytes (EGD+fix, llg); log x.
fig_oneoff_vocab.{pdf,png}  (d) one-off vocabulary cost (time, RSS) vs vocabulary size, one point
                   per vocabulary size and method (mean over the subset runs of the models with that size;
                   Llama-3.2-3B and Llama-3.3-70B share one point and one label).
summary.md         short bullet summary of the key numbers (generated from the tables above).
table_headline.{csv,md,tex}, table_headline_oneoff.csv   headline table: per model the median over texts, then
                   the median over the models [range over models], and the maximum over all texts.
table_summary.{csv,md,tex}   reduced headline table (median over the models only, same numbers).
scaling_loglog.{csv,md}       log-log growth exponents per metric.
fig_compile_time_linear.{pdf,png}, fig_peak_rss_linear.{pdf,png}   as (a) and (b) on linear axes.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
SUBSETS = ["paragraphs", "no_longer_than_32k"]
LONG = "no_longer_than_32k"
MODEL_ORDER = ["Qwen_Qwen2.5-0.5B-Instruct", "meta-llama_Llama-3.2-3B-Instruct", "Qwen_Qwen3.5-9B",
               "openai_gpt-oss-20b", "allenai_Olmo-3.1-32B-Instruct", "meta-llama_Llama-3.3-70B-Instruct"]
SHORT = {"Qwen_Qwen2.5-0.5B-Instruct": "Qwen2.5-0.5B", "meta-llama_Llama-3.2-3B-Instruct": "Llama-3.2-3B",
         "Qwen_Qwen3.5-9B": "Qwen3.5-9B", "openai_gpt-oss-20b": "gpt-oss-20b",
         "allenai_Olmo-3.1-32B-Instruct": "Olmo-3.1-32B", "meta-llama_Llama-3.3-70B-Instruct": "Llama-3.3-70B"}

# Okabe-Ito (colour-blind safe)
C_FIX, C_NOFIX, C_LLG, C_LLG2, C_SAM, C_PURPLE = "#0072B2", "#009E73", "#D55E00", "#E69F00", "#56B4E9", "#CC79A7"

# derived per-text metrics: name -> (function of the column dict, unit kind); kind "ms", "us" or "mb"
PER_TEXT = {
    "fix_compile_ms": (lambda c: c["fix_compile_s"], "ms"),
    "fix_compile_first_ms": (lambda c: c["fix_compile_s"] + c["fix_first_mask_s"], "ms"),
    "nofix_compile_ms": (lambda c: c["nofix_compile_s"], "ms"),
    "fix_compile_gcoff_ms": (lambda c: c["fix_compile_gcoff_s"], "ms"),
    "llg_compile_ms": (lambda c: c["llg_compile_s"], "ms"),
    "llg_first_mask_ms": (lambda c: c["llg_first_mask_s"], "ms"),
    "llg_compile_first_ms": (lambda c: c["llg_compile_s"] + c["llg_first_mask_s"], "ms"),
    "fix_rss_peak_mb": (lambda c: c["fix_rss_peak_mb"], "mb"),
    "fix_compile_rss_peak_mb": (lambda c: c["fix_compile_rss_peak_mb"], "mb"),
    "fix_sam_rss_peak_mb": (lambda c: c["fix_sam_rss_peak_mb"], "mb"),
    "llg_rss_peak_mb": (lambda c: c["llg_rss_peak_mb"], "mb"),
    "nofix_rss_peak_mb": (lambda c: c["nofix_rss_peak_mb"], "mb"),
    "fix_step_us": (lambda c: c["fix_step_mean_s"], "us"),
    "llg_step_us": (lambda c: c["llg_step_mean_s"], "us"),
    "steps": (lambda c: c["steps"], "n"),
}
TOTALS = {k: (lambda c, k=k: c[k.replace("_ms", "_s")] if k.endswith("_ms") else c[k], "mb" if k.endswith("mb") else "ms")
          for k in ["egd_total_ms", "egd_total_vocab_ms", "egd_total_automaton_ms", "egd_total_path_ms",
                    "egd_total_rss_peak_mb", "llg_total_ms", "llg_total_vocab_ms", "llg_total_matcher_ms",
                    "llg_total_path_ms", "llg_total_rss_peak_mb"]}
TOTAL_FIT = ["egd_total_ms", "egd_total_automaton_ms", "egd_total_path_ms", "egd_total_rss_peak_mb",
             "llg_total_ms", "llg_total_matcher_ms", "llg_total_path_ms", "llg_total_rss_peak_mb"]
RETAINED = ["fix", "llg", "nofix"]
ONE_OFF = [("egd_vocab_ms", "egd_vocab_s"), ("egd_vocab_map_ms", "egd_vocab_map_s"),
           ("egd_vocab_tree_ms", "egd_vocab_tree_s"), ("egd_vocab_rss_mb", "egd_vocab_rss_mb"),
           ("egd_vocab_map_rss_mb", "egd_vocab_map_rss_mb"), ("llg_vocab_ms", "llg_vocab_s"),
           ("llg_vocab_rss_mb", "llg_vocab_rss_mb")]
SCALE = {"ms": 1e3, "us": 1e6, "mb": 1.0, "n": 1.0}       # stored value (s or MiB) -> display unit
SLOPE = {"ms": 1e6, "us": 1e6, "mb": 1024.0, "n": 1.0}    # per byte: µs/byte, KiB/byte, tokens/byte
SLOPE_UNIT = {"ms": "us/byte", "us": "us/byte", "mb": "KiB/byte", "n": "1/byte"}
INTERCEPT_UNIT = {"ms": "ms", "us": "us", "mb": "MiB", "n": ""}


# ----------------------------------------------------------------------------------------------- loading
def read_jsonl(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:  # a half-written last line
                    pass
    return rows


class Cols(dict):
    """Column dict: a missing column is an all-NaN array (so derived metrics become NaN, not errors)."""

    def __init__(self, rows):
        super().__init__()
        self.n = len(rows)
        self.ids = [r.get("id") for r in rows]
        for k in {k for r in rows for k in r}:
            # raw per-repetition lists (*_reps, *_step_times_s) and the "reps" dict of total.jsonl are not
            # columns; the scalar field next to them is the median over repetitions
            if k == "id" or any(isinstance(r.get(k), (list, dict)) for r in rows):
                continue
            self[k] = np.array([np.nan if r.get(k) is None else float(r[k]) for r in rows])

    def __missing__(self, key):
        return np.full(self.n, np.nan)


def load(results):
    runs, skipped = [], []
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    for mdir in sorted(Path(results).iterdir(), key=lambda p: (order.get(p.name, 99), p.name)):
        if not mdir.is_dir():
            continue
        for subset in SUBSETS:
            d = mdir / subset
            if not d.is_dir():
                continue
            if not (d / "summary.json").exists() or not (d / "examples.jsonl").exists():
                n = len(read_jsonl(d / "examples.jsonl")) if (d / "examples.jsonl").exists() else 0
                skipped.append(f"{mdir.name}/{subset} (no summary.json yet; {n} rows in examples.jsonl)")
                continue
            summ = json.loads((d / "summary.json").read_text())
            rows = read_jsonl(d / "examples.jsonl")
            tot = read_jsonl(d / "total.jsonl") if (d / "total.jsonl").exists() else []
            runs.append({"model": mdir.name, "short": SHORT.get(mdir.name, mdir.name), "subset": subset,
                         "summary": summ, "cols": Cols(rows), "tot": Cols(tot) if tot else None})
    return runs, skipped


def metric(cols, name, table=PER_TEXT):
    f, kind = table[name]
    return f(cols) * SCALE[kind]


def nanmed(x):
    x = x[~np.isnan(x)]
    return float(np.median(x)) if x.size else math.nan


def nanmax(x):
    x = x[~np.isnan(x)]
    return float(np.max(x)) if x.size else math.nan


# ------------------------------------------------------------------------------------------- formatting
def fmt(v, digits=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and v.is_integer() and abs(v) >= 1):
        return f"{int(v):,}"
    a = abs(v)
    if a >= 100:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}"
    if a >= 1:
        return f"{v:.2f}"
    return f"{v:.{digits}f}"


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if (isinstance(v, float) and math.isnan(v)) else v) for k, v in r.items()})


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def has(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


# ------------------------------------------------------------------------------------- headline table
# One cell = median over texts per tokenizer, then the median over the six tokenizers [range over tokenizers];
# "max" = largest value over all texts and tokenizers. Rows without data in the runs are left out.
HEADLINE_PER_TEXT = [  # label, field (s or MiB), display scale, unit
    ("Compile, EGD + fix", "fix_compile_s", 1e3, "ms"),
    ("Compile + 1st mask, EGD + fix", "fix_compile_first_s", 1e3, "ms"),
    ("Compile, EGD + fix, GC off", "fix_compile_gcoff_s", 1e3, "ms"),
    ("Compile, EGD (no fix)", "nofix_compile_s", 1e3, "ms"),
    ("Compile, EGD (no fix), GC off", "nofix_compile_gcoff_s", 1e3, "ms"),
    ("Compile, llguidance", "llg_compile_s", 1e3, "ms"),
    ("Compile + 1st mask, llguidance", "llg_compile_first_s", 1e3, "ms"),
    ("Free constraint, EGD + fix", "fix_free_s", 1e3, "ms"),
    ("Free constraint, EGD (no fix)", "nofix_free_s", 1e3, "ms"),
    ("Free constraint, llguidance", "llg_free_s", 1e3, "ms"),
    ("Peak memory, EGD + fix", "fix_rss_peak_mb", 1.0, "MiB"),
    ("Peak memory, EGD (no fix)", "nofix_rss_peak_mb", 1.0, "MiB"),
    ("Peak memory, llguidance", "llg_rss_peak_mb", 1.0, "MiB"),
    ("Per-step mask, EGD + fix", "fix_step_mean_s", 1e6, "µs"),
    ("Per-step mask, llguidance", "llg_step_mean_s", 1e6, "µs"),
]
HEADLINE_ONE_OFF = [  # label, summary.json key, scale, unit
    ("Vocabulary structures, EGD (map + prefix tree)", "egd_vocab_s", 1e3, "ms"),
    ("Vocabulary structures, llguidance (from_tokenizer)", "llg_vocab_s", 1e3, "ms"),
    ("Vocabulary memory, EGD", "egd_vocab_rss_mb", 1.0, "MiB"),
    ("Vocabulary memory, llguidance", "llg_vocab_rss_mb", 1.0, "MiB"),
]
SUBSET_LABEL = {"paragraphs": "Paragraphs", "no_longer_than_32k": "≤32k documents"}


def headline_table(runs):
    rows = []
    for label, field, scale, unit in HEADLINE_PER_TEXT:
        row = {"quantity": label, "unit": unit}
        for subset in SUBSETS:
            per_tok, mx = {}, []
            for r in runs:
                if r["subset"] != subset:
                    continue
                c = r["cols"]
                x = (sum(c[f] for f in field) if isinstance(field, tuple) else c[field]) * scale
                if np.isfinite(x).any():  # per model: median over texts
                    per_tok.setdefault(r["short"], []).append(nanmed(x))
                    mx.append(nanmax(x))
            meds = [float(np.mean(v)) for v in per_tok.values()]
            row[f"{subset}_median"] = float(np.median(meds)) if meds else math.nan
            row[f"{subset}_lo"] = min(meds) if meds else math.nan
            row[f"{subset}_hi"] = max(meds) if meds else math.nan
            row[f"{subset}_max"] = max(mx) if mx else math.nan
            row[f"{subset}_n_tokenizers"] = len(meds)
        if any(has(row[f"{s}_median"]) for s in SUBSETS):
            rows.append(row)
    one = []
    for label, key, scale, unit in HEADLINE_ONE_OFF:
        by_model = {}
        for r in runs:  # one value per model: mean over its two runs (subsets)
            v = r["summary"].get(key)
            if v is not None:
                by_model.setdefault(r["short"], []).append(v * scale)
        vals = [float(np.mean(v)) for v in by_model.values()]
        if vals:
            one.append({"quantity": label, "unit": unit, "median": float(np.median(vals)), "lo": min(vals),
                        "hi": max(vals), "n_tokenizers": len(vals)})
    return rows, one


def headline_markdown(rows, one):
    def cell(r, p=""):
        m = r[p + "median"]
        if not has(m):
            return "–"
        rng_ = f"{fmt(r[p + 'lo'])}–{fmt(r[p + 'hi'])}"
        return f"{fmt(m)} [{rng_}]" + (f", max {fmt(r[p + 'max'])}" if p + "max" in r and has(r[p + "max"]) else "")
    n_tok = max([r.get(f"{x}_n_tokenizers", 0) for r in rows for x in SUBSETS] + [0])
    s = ["### Headline: constraint cost per input text (CPU, single thread)\n",
         f"Median over texts per model (only the model's tokenizer is used), then median over the {n_tok} models "
         "[range over models]; Llama-3.2-3B and Llama-3.3-70B share the same tokenizer and both are included, "
         "as in the paper's model list; max = largest single text over all models. Timings: median of the repetitions per text. Memory: peak "
         "RSS above the start, forked child. Free = del + gc.collect() of the constraint after the forced output.\n"]
    hdr = ["Quantity", "Unit"] + [f"{SUBSET_LABEL[x]}" for x in SUBSETS]
    s.append(md_table(hdr, [[r["quantity"], r["unit"]] + [cell(r, f"{x}_") for x in SUBSETS] for r in rows]))
    s.append("\n### Headline: one-off cost per tokenizer (paid once per model)\n")
    s.append(f"Median over the {max([r['n_tokenizers'] for r in one] + [0])} models [range].\n")
    s.append(md_table(["Quantity", "Unit", "Value"], [[r["quantity"], r["unit"], cell(r)] for r in one]))
    return "\n".join(s)


def headline_latex(rows, one):
    def cell(r, p=""):
        m = r[p + "median"]
        if not has(m):
            return "--"
        out = f"{fmt(m)} [{fmt(r[p + 'lo'])}--{fmt(r[p + 'hi'])}]"
        return tex_escape(out) + (f" ({tex_escape(fmt(r[p + 'max']))})" if p + "max" in r and has(r[p + "max"]) else "")
    L = ["% generated by analyze.py: median over texts per model, median over the models [range], (max)",
         "\\begin{tabular}{llll}", "\\toprule",
         "Quantity & Unit & " + " & ".join(SUBSET_LABEL[x].replace("≤", "$\\le$") for x in SUBSETS) + " \\\\",
         "\\midrule"]
    for r in rows:
        L.append(f"{tex_escape(r['quantity'])} & {r['unit'].replace('µ', '$\\mu$')} & "
                 + " & ".join(cell(r, f"{x}_") for x in SUBSETS) + " \\\\")
    L.append("\\midrule")
    for r in one:
        L.append(f"{tex_escape(r['quantity'])} & {r['unit']} & \\multicolumn{{2}}{{l}}{{{cell(r)}}} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------- reduced table
# Reduced headline table (table_summary.*): compilation time, peak memory, decoding overhead, EGD vs
# llguidance, both input lengths, vocabulary-dependent cost; median over the models only
# (same numbers as table_headline, without ranges / maxima / diagnostic rows).
SUMMARY_ROWS = [  # label, EGD headline row, llguidance headline row (None: not applicable)
    ("Compilation time (ms)", "Compile, EGD + fix", "Compile, llguidance"),
    # effect of CPython's cyclic garbage collector on EGD (llguidance builds its structures in Rust: n/a)
    ("Compilation time, Python GC off (ms)", "Compile, EGD + fix, GC off", None),
    ("Peak memory (MiB)", "Peak memory, EGD + fix", "Peak memory, llguidance"),
    ("Mask per decoding step (µs)", "Per-step mask, EGD + fix", "Per-step mask, llguidance"),
]
SUMMARY_ONE_OFF = [  # label, EGD one-off row, llguidance one-off row, display scale, unit
    ("Vocabulary preprocessing, once per tokenizer", "Vocabulary structures, EGD (map + prefix tree)",
     "Vocabulary structures, llguidance (from_tokenizer)", 1e-3, "s"),
    ("", "Vocabulary memory, EGD", "Vocabulary memory, llguidance", 1.0, "MiB"),
]


def summary_table(hl_rows, hl_one):
    by = {r["quantity"]: r for r in hl_rows}
    one = {r["quantity"]: r for r in hl_one}
    rows = []
    for label, egd, llg in SUMMARY_ROWS:
        if egd in by and (llg is None or llg in by):
            rows.append({"quantity": label} | {f"{s}_{m}": by[k][f"{s}_median"] if k else math.nan for s in SUBSETS
                                                for m, k in (("egd", egd), ("llg", llg))})
    vocab = []
    for label, egd, llg, scale, unit in SUMMARY_ONE_OFF:
        if egd in one and llg in one:
            vocab.append({"quantity": label, "unit": unit, "egd": one[egd]["median"] * scale,
                          "llg": one[llg]["median"] * scale})
    return rows, vocab


def summary_markdown(rows, vocab):
    n = lambda v: fmt(v) if has(v) else "–"
    s = ["### Constraint cost, EGD / llguidance (CPU, single thread)\n",
         "Median over texts per model, then median over the six models (full table with ranges and maxima: "
         "table_headline.md).\n"]
    hdr = ["", "Paragraphs (EGD / llguidance)", "≤32k documents (EGD / llguidance)"]
    body = [[r["quantity"]] + [f"{n(r[f'{x}_egd'])} / {n(r[f'{x}_llg'])}" for x in SUBSETS] for r in rows]
    if vocab:
        body.append([vocab[0]["quantity"], "; ".join(f"{n(v['egd'])} / {n(v['llg'])} {v['unit']}" for v in vocab), ""])
    s.append(md_table(hdr, body))
    s.append("\nGC off: the same construction with CPython's cyclic garbage collector disabled (gc.disable()); "
             "llguidance builds its structures in Rust (–: not applicable).\n")
    return "\n".join(s)


def summary_latex(rows, vocab):
    n = lambda v: tex_escape(fmt(v)) if has(v) else "--"
    L = ["% generated by analyze.py (summary_table): median over texts per model, then median over the models",
         "\\begin{tabular}{lcc}", "\\toprule",
         " & " + " & ".join(SUBSET_LABEL[x].replace("≤", "$\\le$") for x in SUBSETS) + " \\\\",
         " & EGD / llguidance & EGD / llguidance \\\\", "\\midrule"]
    for r in rows:
        L.append(tex_escape(r["quantity"]).replace("µ", "$\\mu$") + " & "
                 + " & ".join(f"{n(r[f'{x}_egd'])} / {n(r[f'{x}_llg'])}" for x in SUBSETS) + " \\\\")
    if vocab:
        L.append("\\midrule")
        L.append(tex_escape(vocab[0]["quantity"]) + " & \\multicolumn{2}{c}{"
                 + "; ".join(f"{n(v['egd'])} / {n(v['llg'])} {v['unit']}" for v in vocab) + "} \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "% GC off: the same construction with CPython's cyclic garbage collector disabled; llguidance builds its "
          "structures in Rust (--: not applicable)"]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------- table 1
def main_table(runs):
    out = []
    for r in runs:
        s, c = r["summary"], r["cols"]
        row = {"model": r["short"], "subset": r["subset"], "n_rows": c.n, "n_summary": s.get("n"),
               "vocab_size": s.get("vocab_size"), "llg_vocab_size": s.get("llg_vocab_size"),
               "fork_baseline_mb": s.get("fork_baseline_mb", math.nan)}
        for name, key in ONE_OFF:
            v = s.get(key)
            row[name] = math.nan if v is None else (v * 1e3 if name.endswith("_ms") else v)
        for name in PER_TEXT:
            x = metric(c, name)
            row[name + "_median"], row[name + "_max"] = nanmed(x), nanmax(x)
        for m in RETAINED:
            pk, rt = c[m + "_rss_peak_mb"], c[m + "_rss_retained_mb"]
            if np.any(~np.isnan(rt) & (rt != pk)):
                row[m + "_rss_retained_mb_median"], row[m + "_rss_retained_mb_max"] = nanmed(rt), nanmax(rt)
        t = r["tot"]
        row["n_total"] = t.n if t is not None else 0
        for name in TOTALS:
            x = metric(t, name, TOTALS) if t is not None else np.array([np.nan])
            row[name + "_median"], row[name + "_max"] = nanmed(x), nanmax(x)
        out.append(row)
    return out


def main_markdown(tab):
    def mm(r, k):
        a, b = r[k + "_median"], r[k + "_max"]
        return "" if not has(a) else f"{fmt(a)} / {fmt(b)}"

    s = "### One-off cost per tokenizer (per run)\n\n"
    hdr = ["Model", "Subset", "\\|V\\|", "EGD vocab ms", "EGD map ms", "EGD tree ms", "EGD vocab MiB",
           "EGD map MiB", "llg vocab ms", "llg vocab MiB", "fork floor MiB"]
    s += md_table(hdr, [[r["model"], r["subset"], fmt(r["vocab_size"]), fmt(r["egd_vocab_ms"]),
                         fmt(r["egd_vocab_map_ms"]), fmt(r["egd_vocab_tree_ms"]), fmt(r["egd_vocab_rss_mb"]),
                         fmt(r["egd_vocab_map_rss_mb"]), fmt(r["llg_vocab_ms"]), fmt(r["llg_vocab_rss_mb"]),
                         fmt(r["fork_baseline_mb"])] for r in tab])
    s += ("\n### Per text: compile time in ms (median / max over texts)\n\n"
          "llg compile = grammar + regex AST (LLMatcher); its lexer DFA is built lazily during all masks, "
          "so '+1st mask' is only part of the deferred cost. llg = bare llguidance: a lower bound on "
          "Guidance 0.3.1's constraint cost.\n\n")
    hdr = ["Model", "Subset", "n", "EGD+fix", "EGD+fix +1st mask", "EGD (no fix)", "llg compile",
           "llg 1st mask", "llg compile+1st mask"]
    s += md_table(hdr, [[r["model"], r["subset"], r["n_rows"], mm(r, "fix_compile_ms"), mm(r, "fix_compile_first_ms"),
                         mm(r, "nofix_compile_ms"), mm(r, "llg_compile_ms"), mm(r, "llg_first_mask_ms"),
                         mm(r, "llg_compile_first_ms")] for r in tab])
    s += "\n### Per text: peak RSS in MiB and per-step mask time in µs (median / max over texts)\n\n"
    hdr = ["Model", "Subset", "RSS EGD+fix", "RSS EGD+fix compile only", "RSS EGD+fix SAM only", "RSS llg",
           "RSS EGD (no fix)", "step EGD+fix µs", "step llg µs", "steps"]
    s += md_table(hdr, [[r["model"], r["subset"], mm(r, "fix_rss_peak_mb"), mm(r, "fix_compile_rss_peak_mb"),
                         mm(r, "fix_sam_rss_peak_mb"), mm(r, "llg_rss_peak_mb"), mm(r, "nofix_rss_peak_mb"),
                         mm(r, "fix_step_us"), mm(r, "llg_step_us"), mm(r, "steps")] for r in tab])
    ret = [m for m in RETAINED if any(m + "_rss_retained_mb_median" in r for r in tab)]
    if ret:
        s += "\n### Retained RSS at the end, MiB (shown because it differs from the peak)\n\n"
        s += md_table(["Model", "Subset"] + [m for m in ret],
                      [[r["model"], r["subset"]] + [mm(r, m + "_rss_retained_mb") if m + "_rss_retained_mb_median" in r
                                                    else "" for m in ret] for r in tab])
    if any(r["n_total"] for r in tab):
        s += ("\n### Totals in a fresh process (vocabulary + one text), median / max over the total.jsonl sample\n\n"
              "peak = peak RSS of the whole run (for llg typically set by the tokenizer conversion).\n\n")
        hdr = ["Model", "Subset", "n", "EGD total ms", "EGD vocab ms", "EGD automaton ms", "EGD path ms",
               "EGD peak MiB", "llg total ms", "llg vocab ms", "llg matcher ms", "llg path ms", "llg peak MiB"]
        s += md_table(hdr, [[r["model"], r["subset"], r["n_total"]] + [mm(r, k) for k in TOTALS]
                            for r in tab if r["n_total"]])
    return s


def tex_escape(x):
    return str(x).replace("_", r"\_")


def main_latex(tab):
    def mm(r, k):
        a, b = r[k + "_median"], r[k + "_max"]
        return "--" if not has(a) else f"{fmt(a)} ({fmt(b)})"

    sub = {"paragraphs": "para", LONG: "long"}
    lines = [r"% generated by analyze.py; needs \usepackage{booktabs,graphicx}",
             r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{4pt}",
             r"\resizebox{\textwidth}{!}{\begin{tabular}{llrrrrrrrrr}\toprule",
             r" & & \multicolumn{5}{c}{Compile time (ms)} & \multicolumn{2}{c}{Peak RSS (MiB)} & "
             r"\multicolumn{2}{c}{Step ($\mu$s)}\\",
             r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
             r"Model & Subset & EGD+fix & EGD+fix+mask & EGD & llg & llg+mask & EGD+fix & llg & EGD+fix & llg\\\midrule"]
    prev = None
    for r in tab:
        name = tex_escape(r["model"]) if r["model"] != prev else ""
        if prev is not None and r["model"] != prev:
            lines.append(r"\addlinespace")
        prev = r["model"]
        lines.append(" & ".join([name, sub.get(r["subset"], tex_escape(r["subset"]))] +
                                [mm(r, k) for k in ["fix_compile_ms", "fix_compile_first_ms", "nofix_compile_ms", "llg_compile_ms",
                                                    "llg_compile_first_ms", "fix_rss_peak_mb", "llg_rss_peak_mb",
                                                    "fix_step_us", "llg_step_us"]]) + r"\\")
    lines += [r"\bottomrule\end{tabular}}",
              r"\caption{Per-text CPU cost of the constraint: median (max) over the texts of each subset "
              r"(para = paragraphs, long = no\_longer\_than\_32k). EGD = EGD without the fix (compilation only); "
              r"llg = llguidance, the backend of Guidance; its compilation builds the grammar and the regex AST, "
              r"while the states of its lexer are built lazily during all token masks, so its step time grows "
              r"with the text. +mask = compilation plus the first token mask. Bare llguidance is a lower bound "
              r"on the constraint cost of Guidance, which adds its own per-step processing. Peak RSS above the "
              r"process's starting RSS, including following the forced output. Step: mean time per decoding "
              r"step to compute the mask and advance.}",
              r"\label{tab:compile-benchmark}\end{table*}", ""]
    # one-off per model
    models = []
    for r in tab:
        if r["model"] not in models:
            models.append(r["model"])
    cols = ["egd_vocab_ms", "egd_vocab_rss_mb", "llg_vocab_ms", "llg_vocab_rss_mb"]
    split = any(has(r["egd_vocab_map_ms"]) for r in tab)
    if split:
        cols = ["egd_vocab_map_ms", "egd_vocab_tree_ms"] + cols
    hdr = {"egd_vocab_map_ms": "EGD map (ms)", "egd_vocab_tree_ms": "EGD tree (ms)", "egd_vocab_ms": "EGD (ms)",
           "egd_vocab_rss_mb": "EGD (MiB)", "llg_vocab_ms": "llg (ms)", "llg_vocab_rss_mb": "llg (MiB)"}
    lines += [r"\begin{table}[t]\centering\small",
              r"\resizebox{\columnwidth}{!}{\begin{tabular}{lr" + "r" * len(cols) + r"}\toprule",
              "Model & $|V|$ & " + " & ".join(hdr[c] for c in cols) + r"\\\midrule"]
    for m in models:
        rs = [r for r in tab if r["model"] == m]
        vals = []
        for c in cols:
            v = [r[c] for r in rs if has(r[c])]
            vals.append(fmt(float(np.mean(v))) if v else "--")
        lines.append(" & ".join([tex_escape(m), fmt(rs[0]["vocab_size"])] + vals) + r"\\")
    lines += [r"\bottomrule\end{tabular}}",
              r"\caption{One-off cost per tokenizer (paid once per model, not per input): building EGD's "
              r"token-to-bytes map and vocabulary prefix tree, and llguidance's tokenizer "
              r"(\texttt{llguidance.hf.from\_tokenizer}); time and peak RSS. Mean over the benchmark runs of "
              r"the model (one per subset).}",
              r"\label{tab:compile-benchmark-oneoff}\end{table}", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------- separate vs total
SVT_SPEC = {  # method -> field names (examples.jsonl / total.jsonl) and summary one-off keys
    "EGD+fix": dict(vocab_s="egd_vocab_s", vocab_rss="egd_vocab_rss_mb", compile="fix_compile_s",
                    step="fix_step_mean_s", peak="fix_rss_peak_mb", t_vocab="egd_total_vocab_s",
                    t_constraint="egd_total_automaton_s", t_path="egd_total_path_s", t_total="egd_total_s",
                    r_vocab="egd_total_rss_after_vocab_mb", r_constraint="egd_total_rss_after_automaton_mb",
                    r_path="egd_total_rss_after_path_mb", r_peak="egd_total_rss_peak_mb"),
    "llg": dict(vocab_s="llg_vocab_s", vocab_rss="llg_vocab_rss_mb", compile="llg_compile_s",
                step="llg_step_mean_s", peak="llg_rss_peak_mb", t_vocab="llg_total_vocab_s",
                t_constraint="llg_total_matcher_s", t_path="llg_total_path_s", t_total="llg_total_s",
                r_vocab="llg_total_rss_after_vocab_mb", r_constraint="llg_total_rss_after_matcher_mb",
                r_path="llg_total_rss_after_path_mb", r_peak="llg_total_rss_peak_mb"),
}


def separate_vs_total(runs):
    """Per (model, subset, method), over the texts of total.jsonl (medians over those texts):
    separate = the steady-state measurements (vocabulary from summary.json; constraint and path from the
    examples.jsonl rows of the same text ids), total = the fresh-process measurements of total.jsonl."""
    out = []
    for r in runs:
        t, c, s = r["tot"], r["cols"], r["summary"]
        if t is None:
            continue
        if not np.any(np.isnan(c["idx"])) and not np.any(np.isnan(t["idx"])):
            key_c, key_t, join = [int(v) for v in c["idx"]], [int(v) for v in t["idx"]], "idx"
        else:
            key_c, key_t, join = c.ids, t.ids, "id"
        pos = {i: k for k, i in enumerate(key_c)}
        idx = np.array([pos.get(i, -1) for i in key_t])
        ok = idx >= 0

        def ex(key):  # examples.jsonl values aligned to the total.jsonl rows (NaN if the id is missing)
            v = np.full(t.n, np.nan)
            v[ok] = c[key][idx[ok]]
            return v

        for meth, f in SVT_SPEC.items():
            vs, vr = s.get(f["vocab_s"]), s.get(f["vocab_rss"])
            vs = math.nan if vs is None else vs
            vr = math.nan if vr is None else vr
            sep_path = ex(f["step"]) * ex("steps")  # mean step time x steps = whole forced output
            row = {"model": r["short"], "subset": r["subset"], "method": meth, "n_total": t.n,
                   "n_matched": int(ok.sum()), "join": join,
                   "vocab_ms_separate": vs * 1e3, "vocab_ms_total": nanmed(t[f["t_vocab"]]) * 1e3,
                   "constraint_ms_separate": nanmed(ex(f["compile"])) * 1e3,
                   "constraint_ms_total": nanmed(t[f["t_constraint"]]) * 1e3,
                   "path_ms_separate": nanmed(sep_path) * 1e3, "path_ms_total": nanmed(t[f["t_path"]]) * 1e3,
                   "sum_ms_separate": nanmed(vs + ex(f["compile"]) + sep_path) * 1e3,
                   "total_ms": nanmed(t[f["t_total"]]) * 1e3,
                   "vocab_rss_mb_separate": vr, "constraint_rss_mb_separate": nanmed(ex(f["peak"])),
                   "sum_rss_mb_separate": nanmed(vr + ex(f["peak"])),
                   "rss_after_vocab_mb_total": nanmed(t[f["r_vocab"]]),
                   "rss_after_constraint_mb_total": nanmed(t[f["r_constraint"]]),
                   "rss_after_path_mb_total": nanmed(t[f["r_path"]]),
                   "peak_rss_mb_total": nanmed(t[f["r_peak"]])}
            out.append(row)
    return out


def svt_markdown(svt):
    s = ("### Separate vs total (fresh process): medians over the total.jsonl texts\n\n"
         "sep = steady-state measurement (one-off vocabulary from summary.json; constraint/path from the "
         "examples.jsonl rows of the same texts; path = steps x mean step time); tot = total.jsonl. "
         "Constraint = EGD automaton compile / llg grammar+matcher (llg builds its lexer states lazily during "
         "the masks, so its path includes that). Memory, sep: one-off vocabulary peak RSS, per-text constraint "
         "peak RSS (compile + forced output), and their sum. Memory, tot: RSS above the start AFTER each stage "
         "of the fresh-process run (levels, not stage peaks; freed memory is reused between stages) and the "
         "peak RSS of the whole run.\n\n")
    hdr = ["Model", "Subset", "Method", "n", "vocab ms sep/tot", "constraint ms sep/tot", "path ms sep/tot",
           "sum sep ms", "total ms", "vocab / constraint / sum sep MiB", "RSS after vocab / constraint / path tot MiB",
           "peak tot MiB"]

    def p(r, k):
        return f"{fmt(r[k + '_separate'])} / {fmt(r[k + '_total'])}"

    s += md_table(hdr, [[r["model"], r["subset"], r["method"], r["n_total"], p(r, "vocab_ms"), p(r, "constraint_ms"),
                         p(r, "path_ms"), fmt(r["sum_ms_separate"]), fmt(r["total_ms"]),
                         " / ".join(fmt(r[k]) or "–" for k in ["vocab_rss_mb_separate", "constraint_rss_mb_separate",
                                                               "sum_rss_mb_separate"]),
                         " / ".join(fmt(r[k]) or "–" for k in ["rss_after_vocab_mb_total", "rss_after_constraint_mb_total",
                                                               "rss_after_path_mb_total"]),
                         fmt(r["peak_rss_mb_total"])]
                        for r in svt])
    return s


# ---------------------------------------------------------------------------------------------- scaling
FIT_METRICS = ["fix_compile_ms", "fix_compile_first_ms", "nofix_compile_ms", "llg_compile_ms",
               "llg_compile_first_ms", "fix_rss_peak_mb", "fix_compile_rss_peak_mb", "fix_sam_rss_peak_mb", "llg_rss_peak_mb",
               "nofix_rss_peak_mb", "fix_step_us", "llg_step_us"]


def ols(x, y):
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if x.size < 3 or np.ptp(x) == 0:
        return None
    b, a = np.polyfit(x, y, 1)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - float(np.sum((y - (a + b * x)) ** 2)) / ss_tot if ss_tot > 0 else math.nan
    return a, b, r2, int(x.size)


def scaling(runs):
    fits, quint = [], []
    by_model = {}
    for r in runs:
        by_model.setdefault(r["short"], []).append(r)
    for model, rs in by_model.items():
        groups = [(r["subset"], [r]) for r in rs] + ([("pooled", rs)] if len(rs) > 1 else [])
        for subset, grp in groups:
            for src, names, table in [("examples", FIT_METRICS, PER_TEXT), ("total", TOTAL_FIT, TOTALS)]:
                cs = [g["cols"] if src == "examples" else g["tot"] for g in grp]
                if any(c is None for c in cs):
                    continue
                x = np.concatenate([c["bytes"] for c in cs])
                for name in names:
                    kind = table[name][1]
                    raw = np.concatenate([table[name][0](c) for c in cs])  # s or MiB
                    f = ols(x, raw)
                    if f is None:
                        continue
                    a, b, r2, n = f
                    fits.append({"model": model, "subset": subset,
                                 "role": "secondary" if subset == "pooled" else "primary",
                                 "source": src, "metric": name, "n": n,
                                 "slope": b * SLOPE[kind], "slope_unit": SLOPE_UNIT[kind],
                                 "intercept": a * SCALE[kind], "intercept_unit": INTERCEPT_UNIT[kind], "r2": r2,
                                 "bytes_min": float(np.nanmin(x)), "bytes_max": float(np.nanmax(x))})
        for r in rs:
            c = r["cols"]
            x = c["bytes"]
            edges = np.quantile(x, np.linspace(0, 1, 6))
            q = np.clip(np.searchsorted(edges, x, side="left") - 1, 0, 4)
            for i in range(5):
                sel = q == i
                if not sel.any():
                    continue
                row = {"model": model, "subset": r["subset"], "quintile": i + 1, "n": int(sel.sum()),
                       "bytes_min": int(x[sel].min()), "bytes_max": int(x[sel].max()),
                       "bytes_median": nanmed(x[sel])}
                for name in FIT_METRICS:
                    row[name] = nanmed(metric(c, name)[sel])
                quint.append(row)
    return fits, quint


LABEL = {"fix_compile_ms": "compile EGD+fix", "fix_compile_first_ms": "compile+1st mask EGD+fix",
         "nofix_compile_ms": "compile EGD (no fix)", "llg_compile_ms": "compile llg",
         "llg_compile_first_ms": "compile+1st mask llg", "fix_rss_peak_mb": "peak RSS EGD+fix",
         "fix_sam_rss_peak_mb": "peak RSS EGD+fix SAM only", "fix_compile_rss_peak_mb": "peak RSS EGD+fix compile only", "llg_rss_peak_mb": "peak RSS llg",
         "nofix_rss_peak_mb": "peak RSS EGD (no fix)", "fix_step_us": "step EGD+fix", "llg_step_us": "step llg"}
LABEL.update({k: k.replace("_ms", "").replace("_mb", "") for k in TOTALS})


EXP_METRICS = {  # label -> stored field (s or MiB); log-log exponent is unit-free
    "compile EGD+fix": "fix_compile_s", "  of which byte SAM": "fix_sam_s", "  of which token_conversion": "fix_conv_s",
    "compile EGD+fix, GC off": "fix_compile_gcoff_s", "  of which byte SAM, GC off": "fix_sam_gcoff_s",
    "  of which token_conversion, GC off": "fix_conv_gcoff_s", "free EGD+fix": "fix_free_s",
    "compile EGD (no fix)": "nofix_compile_s", "compile EGD (no fix), GC off": "nofix_compile_gcoff_s",
    "compile llg": "llg_compile_s",
    "peak RSS EGD+fix": "fix_rss_peak_mb", "peak RSS EGD+fix SAM only": "fix_sam_rss_peak_mb",
    "peak RSS llg": "llg_rss_peak_mb", "step EGD+fix": "fix_step_mean_s", "step llg": "llg_step_mean_s"}
EXP_BINS = [(1, 100), (100, 1000), (1000, 5000), (5000, math.inf), (1, math.inf)]


def loglog_exponents(runs):
    """Exponent k of y ~ bytes^k (OLS of log y on log x) per length range, both subsets pooled per model.
    k = 1 is linear; on the log-log figures this is the slope of the curve."""
    by_model = {}
    for r in runs:
        by_model.setdefault(r["short"], []).append(r["cols"])
    rows = []
    for model, cs in by_model.items():
        x = np.concatenate([c["bytes"] for c in cs])
        for label, field in EXP_METRICS.items():
            y = np.concatenate([c[field] for c in cs])
            row = {"model": model, "metric": label.strip()}
            for lo, hi in EXP_BINS:
                sel = (x >= lo) & (x < hi) & np.isfinite(y) & (y > 0)
                row[f"k_{lo}_{hi}"] = (float(np.polyfit(np.log(x[sel]), np.log(y[sel]), 1)[0])
                                       if sel.sum() >= 10 and np.ptp(x[sel]) > 0 else float("nan"))
            rows.append(row)
    return rows


def loglog_markdown(rows):
    keys = [f"k_{lo}_{hi}" for lo, hi in EXP_BINS]
    out = ["### Growth exponent k in y ~ bytes^k (log-log OLS per length range; both subsets pooled)\n",
           "k = 1 is linear, k > 1 super-linear. Range = min-max over the six models. Caveat: for y = b*x - c "
           "with c > 0 (e.g. peak RSS, where small allocations are absorbed by already mapped allocator arenas, "
           "visible as a negative intercept in scaling_fit.md) the log-log slope is b*x/(b*x - c) > 1 near the "
           "threshold, so a large k in a range where y is small does not mean super-linear growth.\n"]
    hdr = ["Metric"] + [f"{lo:,}-{'' if hi == math.inf else f'{hi:,}'} B" for lo, hi in EXP_BINS]
    body = []
    for label in EXP_METRICS:
        vals = [[r[k] for r in rows if r["metric"] == label.strip()] for k in keys]
        body.append([label.strip()] + [f"{np.nanmin(v):.2f}-{np.nanmax(v):.2f}" if np.isfinite(v).any() else "-"
                                       for v in vals])
    return "\n".join(out) + "\n" + md_table(hdr, body) + "\n"


def scaling_markdown(fits, quint):
    subsets = {f["subset"] for f in fits}
    show = LONG if LONG in subsets else (sorted(subsets)[0] if subsets else LONG)
    s = (f"### Linear fit y = a + b·bytes, subset `{show}` (every subset in scaling_fit.csv; the pooled fit "
         "there is secondary: bimodal lengths inflate R²)\n\n")
    s += md_table(["Model", "Metric", "n", "slope b", "intercept a", "R²", "bytes"],
                  [[f["model"], LABEL.get(f["metric"], f["metric"]) + (" (total.jsonl)" if f["source"] == "total" else ""),
                    f["n"], f"{fmt(f['slope'], 4)} {f['slope_unit']}", f"{fmt(f['intercept'])} {f['intercept_unit']}",
                    f"{f['r2']:.3f}" if has(f["r2"]) else "", f"{fmt(f['bytes_min'])}–{fmt(f['bytes_max'])}"]
                   for f in fits if f["subset"] == show])
    s += f"\n### Median per byte-length quintile, subset `{show}` (ms, MiB, µs)\n\n"
    cols = ["fix_compile_ms", "nofix_compile_ms", "llg_compile_ms", "llg_compile_first_ms", "fix_rss_peak_mb",
            "llg_rss_peak_mb", "nofix_rss_peak_mb", "fix_step_us", "llg_step_us"]
    for k in ["fix_sam_rss_peak_mb", "fix_compile_rss_peak_mb"]:
        if any(has(q.get(k)) for q in quint):
            cols.insert(5, k)
    s += md_table(["Model", "Q", "n", "bytes"] + [LABEL[c] for c in cols],
                  [[q["model"], q["quintile"], q["n"], f"{q['bytes_min']:,}–{q['bytes_max']:,}"] +
                   [fmt(q[c]) for c in cols] for q in quint if q["subset"] == show])
    return s


# ---------------------------------------------------------------------------------------------- figures
def style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                         "grid.linewidth": 0.5, "pdf.fonttype": 42, "savefig.dpi": 200})


def binned_median(x, y, nbins=16, log=True):
    ok = ~(np.isnan(x) | np.isnan(y)) & (x > 0)
    x, y = x[ok], y[ok]
    if x.size < 5:
        return np.array([]), np.array([])
    if not log:  # linear axes: equal-count chunks of the x-sorted points (ties handled, nothing dropped)
        o = np.argsort(x, kind="stable")
        chunks = [c for c in np.array_split(o, 2 * nbins) if c.size >= 5]
        return np.array([np.median(x[c]) for c in chunks]), np.array([np.median(y[c]) for c in chunks])
    edges = np.logspace(np.log10(x.min()), np.log10(x.max()) + 1e-9, nbins + 1)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (x >= lo) & (x < hi)
        if sel.sum() >= 5:
            xs.append(np.median(x[sel]))
            ys.append(np.median(y[sel]))
    return np.array(xs), np.array(ys)


def panel_figure(runs, series, ylabel, path, logy=False, logx=True, ymax=None):
    """series: list of (metric name, label, colour). One panel per model, both subsets pooled.

    ymax: upper limit of the y axis; points above it are not drawn (they still enter the binned medians),
    and their number is printed, so that the caption can report them."""
    by_model = {}
    for r in runs:
        by_model.setdefault(r["short"], []).append(r)
    models = list(by_model)
    series = [s for s in series if any(not np.all(np.isnan(metric(r["cols"], s[0]))) for r in runs)]
    if not models or not series:
        return False
    ncol = min(3, len(models))
    nrow = math.ceil(len(models) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 2.1 * nrow + 0.4), sharex=True, sharey=True,
                             squeeze=False)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    for ax, m in zip(axes.flat, models):
        for name, label, color in series:
            x = np.concatenate([r["cols"]["bytes"] for r in by_model[m]])
            y = np.concatenate([metric(r["cols"], name) for r in by_model[m]])
            if ymax is not None:
                for xi, yi in zip(x[y > ymax], y[y > ymax]):
                    print(f"{Path(path).name}: not drawn (above {ymax:g}): {label}, {m}, {xi:.0f} bytes, {yi:.1f}")
            ax.scatter(x, y, s=2, color=color, alpha=0.15, linewidths=0, rasterized=True)
            bx, by = binned_median(x, y, log=logx)
            ax.plot(bx, by, color=color, lw=1.6, label=label)
        if logx:
            ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        if ymax is not None:
            ax.set_ylim(top=ymax)
        ax.set_title(m + ("" if len(by_model[m]) == 2 else f"  ({by_model[m][0]['subset']} only)"))
    for ax in axes[-1]:
        ax.set_xlabel("text length (bytes)")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    handles, labels = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    order = [s[1] for s in series]
    hl = sorted(zip(handles, labels), key=lambda p: order.index(p[1]))
    handles, labels = [h for h, _ in hl], [l for _, l in hl]
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=len(series), frameon=False, bbox_to_anchor=(0.5, 0.99))
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight")
    plt.close(fig)
    return True


def oneoff_figure(tab, path):
    models = {}
    for r in tab:
        models.setdefault(r["model"], []).append(r)
    if not models:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    specs = [("time (s)", [("egd_vocab_ms", "EGD map+tree", C_FIX, "o"), ("egd_vocab_map_ms", "EGD map only", C_SAM, "s"),
                           ("llg_vocab_ms", "llg tokenizer", C_LLG, "^")], 1e-3),
             ("peak RSS (MiB)", [("egd_vocab_rss_mb", "EGD map+tree", C_FIX, "o"),
                                 ("egd_vocab_map_rss_mb", "EGD map only", C_SAM, "s"),
                                 ("llg_vocab_rss_mb", "llg tokenizer", C_LLG, "^")], 1.0)]
    for ax, (ylabel, ser, scale) in zip(axes, specs):
        for key, label, color, marker in ser:
            by_v = {}
            for m, rs in models.items():
                by_v.setdefault(rs[0]["vocab_size"], []).extend(r[key] for r in rs if has(r[key]))
            pts = sorted((v, float(np.mean(ys)) * scale) for v, ys in by_v.items() if ys)
            if pts:
                ax.plot(*zip(*pts), marker=marker, ls=":", lw=0.8, ms=4, color=color, label=label)
        names, tops = {}, {}
        for m, rs in models.items():
            v = rs[0]["vocab_size"]
            names.setdefault(v, []).append(m)
            ys = [r[k] * scale for r in rs for k, *_ in ser if has(r[k])]
            tops[v] = max(tops.get(v, 0), max(ys, default=0))
        for v, ms in names.items():
            ax.annotate("\n".join(ms), (v, tops[v]), xytext=(0, 5), textcoords="offset points", ha="center",
                        va="bottom", fontsize=6, color="0.35")
        ax.margins(x=0.12, y=0.25)
        ax.set_xlabel("vocabulary size")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight")
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------------------------- summary
def rng(vals, unit, digits=3):
    vals = [v for v in vals if has(v)]
    if not vals:
        return "n/a"
    lo, hi = min(vals), max(vals)
    return f"{fmt(lo, digits)} {unit}" if fmt(lo, digits) == fmt(hi, digits) else f"{fmt(lo, digits)}–{fmt(hi, digits)} {unit}"


def summary_md(runs, skipped, tab, fits, svt):
    s = ["# Compile benchmark: summary (generated by analyze.py)", ""]
    envs = {(r["summary"].get("environment") or {}).get("cpu") for r in runs}
    env = (runs[0]["summary"].get("environment") or {}) if runs else {}
    s.append(f"- Runs analysed: {len(runs)} ({', '.join(r['short'] + '/' + r['subset'] for r in runs) or 'none'}).")
    if skipped:
        s.append(f"- Not yet complete (skipped): {'; '.join(skipped)}.")
    if env:
        s.append(f"- CPU: {', '.join(sorted(e for e in envs if e))}; llguidance {env.get('llguidance')}, "
                 f"torch threads {env.get('torch_threads')}, Python {env.get('python')}.")
    for subset in SUBSETS:
        t = [r for r in tab if r["subset"] == subset]
        if not t:
            continue
        per = []
        for r in runs:
            if r["subset"] == subset:
                nb = r["cols"]["bytes"]
                per.append(f"{r['short']} {r['cols'].n} texts, {fmt(float(np.nanmin(nb)))}–{fmt(float(np.nanmax(nb)))} "
                           f"bytes, median {fmt(nanmed(nb))}")
        s.append(f"- **{subset}** ({'; '.join(per)}); ranges are across models:")
        for k, lab, unit in [("fix_compile_ms", "EGD+fix compile", "ms"), ("fix_compile_first_ms", "EGD+fix compile + first mask", "ms"),
                             ("nofix_compile_ms", "EGD (no fix) compile", "ms"),
                             ("llg_compile_ms", "llg compile", "ms"), ("llg_compile_first_ms", "llg compile + first mask", "ms"),
                             ("fix_rss_peak_mb", "EGD+fix peak RSS", "MiB"), ("fix_compile_rss_peak_mb", "EGD+fix compile-only peak RSS", "MiB"),
                             ("fix_sam_rss_peak_mb", "EGD+fix SAM-only peak RSS", "MiB"),
                             ("llg_rss_peak_mb", "llg peak RSS", "MiB"), ("nofix_rss_peak_mb", "EGD (no fix) peak RSS", "MiB"),
                             ("fix_step_us", "EGD+fix per-step mask+advance", "µs"), ("llg_step_us", "llg per-step mask+advance", "µs")]:
            if not any(has(r[k + "_median"]) for r in t):
                continue
            s.append(f"  - {lab}: median {rng([r[k + '_median'] for r in t], unit)}, "
                     f"max {rng([r[k + '_max'] for r in t], unit)}.")
        for k, lab, unit in [("egd_total_ms", "EGD total in a fresh process", "ms"), ("llg_total_ms", "llg total in a fresh process", "ms"),
                             ("egd_total_rss_peak_mb", "EGD fresh-process peak RSS", "MiB"), ("llg_total_rss_peak_mb", "llg fresh-process peak RSS", "MiB")]:
            if any(has(r[k + "_median"]) for r in t):
                s.append(f"  - {lab}: median {rng([r[k + '_median'] for r in t], unit)}, "
                         f"max {rng([r[k + '_max'] for r in t], unit)}.")
    one = {}
    for r in tab:
        one.setdefault(r["model"], []).append(r)
    if one:
        parts = []
        for m, rs in one.items():
            def mean(k):
                v = [r[k] for r in rs if has(r[k])]
                return float(np.mean(v)) if v else math.nan
            p = (f"{m} (|V|={rs[0]['vocab_size']:,}): EGD {fmt(mean('egd_vocab_ms') / 1e3)} s / "
                 f"{fmt(mean('egd_vocab_rss_mb'))} MiB")
            if has(mean("egd_vocab_map_ms")):
                p += f" (map {fmt(mean('egd_vocab_map_ms') / 1e3)} s, tree {fmt(mean('egd_vocab_tree_ms') / 1e3)} s)"
            p += f", llg {fmt(mean('llg_vocab_ms') / 1e3)} s / {fmt(mean('llg_vocab_rss_mb'))} MiB"
            parts.append(p)
        s.append("- One-off per tokenizer (time / peak RSS): " + "; ".join(parts) + ".")
    fl = [f for f in fits if f["subset"] == LONG and f["source"] == "examples"]
    if fl:
        s.append(f"- Scaling on `{LONG}` (OLS vs bytes on this subset alone, range across models):")
        for k in ["fix_compile_ms", "nofix_compile_ms", "llg_compile_ms", "llg_compile_first_ms", "fix_rss_peak_mb",
                  "fix_compile_rss_peak_mb", "llg_rss_peak_mb", "nofix_rss_peak_mb", "fix_step_us", "llg_step_us"]:
            ff = [f for f in fl if f["metric"] == k]
            if ff:
                s.append(f"  - {LABEL[k]}: slope {rng([f['slope'] for f in ff], ff[0]['slope_unit'], 4)}, "
                         f"R² {rng([f['r2'] for f in ff], '', 3).strip()}.")
    for r in svt:
        s.append(f"- Fresh process, {r['model']}/{r['subset']} {r['method']} (median over {r['n_total']} texts): "
                 f"total {fmt(r['total_ms'])} ms (vocabulary {fmt(r['vocab_ms_total'])} ms, constraint "
                 f"{fmt(r['constraint_ms_total'])} ms, forced output {fmt(r['path_ms_total'])} ms); whole-run peak RSS "
                 f"{fmt(r['peak_rss_mb_total'])} MiB (separate measurements summed: {fmt(r['sum_ms_separate'])} ms, "
                 f"{fmt(r['sum_rss_mb_separate'])} MiB).")
    s.append("- llg = bare llguidance (LLMatcher + preallocated bitmask): a lower bound on the constraint cost of "
             "Guidance 0.3.1, which adds LLInterpreter, pydantic parsing and numpy work on every step.")
    fb = [r["fork_baseline_mb"] for r in tab if has(r["fork_baseline_mb"])]
    if fb:
        s.append(f"- Noise floor of the memory measurement (no-op in a forked child): {rng(fb, 'MiB')}.")
    bad = [f"{r['model']}/{r['subset']} ({r['n_rows']} rows vs n={r['n_summary']})" for r in tab
           if r["n_summary"] is not None and r["n_rows"] != r["n_summary"]]
    if bad:
        s.append(f"- Row-count mismatch: {'; '.join(bad)}.")
    return "\n".join(s) + "\n"


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Analyse compile_benchmark.py results (see the module docstring).")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--out", default=str(HERE / "analysis"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs, skipped = load(args.results)
    for s in skipped:
        print("skipped:", s)
    if not runs:
        print("no complete run (summary.json) found; nothing to analyse")
        return
    print("analysed:", ", ".join(f"{r['short']}/{r['subset']} (n={r['cols'].n}"
                                 f"{', total ' + str(r['tot'].n) if r['tot'] is not None else ''})" for r in runs))

    hl_rows, hl_one = headline_table(runs)
    write_csv(out / "table_headline.csv", hl_rows)
    write_csv(out / "table_headline_oneoff.csv", hl_one)
    (out / "table_headline.md").write_text(headline_markdown(hl_rows, hl_one))
    (out / "table_headline.tex").write_text(headline_latex(hl_rows, hl_one))
    rb_rows, rb_vocab = summary_table(hl_rows, hl_one)
    write_csv(out / "table_summary.csv", rb_rows + [{"quantity": f"{v['quantity'] or 'Vocabulary'} ({v['unit']})",
                                                      "egd": v["egd"], "llg": v["llg"]} for v in rb_vocab])
    (out / "table_summary.md").write_text(summary_markdown(rb_rows, rb_vocab))
    (out / "table_summary.tex").write_text(summary_latex(rb_rows, rb_vocab))

    tab = main_table(runs)
    write_csv(out / "table_main.csv", tab)
    (out / "table_main.md").write_text(main_markdown(tab))
    (out / "table_main.tex").write_text(main_latex(tab))

    svt = separate_vs_total(runs)
    if svt:
        write_csv(out / "separate_vs_total.csv", svt)
        (out / "separate_vs_total.md").write_text(svt_markdown(svt))

    fits, quint = scaling(runs)
    write_csv(out / "scaling_fit.csv", fits)
    write_csv(out / "scaling_quintiles.csv", quint)
    (out / "scaling_fit.md").write_text(scaling_markdown(fits, quint))

    style()
    panel_figure(runs, [("fix_compile_first_ms", "EGD+fix compile + 1st mask", C_FIX), ("nofix_compile_ms", "EGD (no fix)", C_NOFIX),
                        ("llg_compile_ms", "llg compile", C_LLG), ("llg_compile_first_ms", "llg compile + 1st mask", C_LLG2)],
                 "compile time (ms)", out / "fig_compile_time", logy=True)
    panel_figure(runs, [("fix_rss_peak_mb", "EGD+fix", C_FIX), ("fix_compile_rss_peak_mb", "EGD+fix (compile only)", C_PURPLE),
                        ("fix_sam_rss_peak_mb", "EGD+fix (SAM only)", C_SAM),
                        ("nofix_rss_peak_mb", "EGD (no fix)", C_NOFIX), ("llg_rss_peak_mb", "llg", C_LLG)],
                 "peak RSS (MiB)", out / "fig_peak_rss")
    panel_figure(runs, [("fix_step_us", "EGD+fix", C_FIX), ("llg_step_us", "llg", C_LLG)],
                 "mean step time (µs)", out / "fig_step_time", ymax=500)
    oneoff_figure(tab, out / "fig_oneoff_vocab")
    # linear axes: a straight line here = linear growth (on the log-x figures above it would look convex)
    panel_figure(runs, [("fix_compile_first_ms", "EGD+fix compile + 1st mask", C_FIX),
                        ("fix_compile_gcoff_ms", "EGD+fix compile, GC off", C_PURPLE),
                        ("nofix_compile_ms", "EGD (no fix)", C_NOFIX),
                        ("llg_compile_first_ms", "llg compile + 1st mask", C_LLG2)],
                 "compile time (ms)", out / "fig_compile_time_linear", logx=False)
    panel_figure(runs, [("fix_rss_peak_mb", "EGD+fix", C_FIX), ("fix_sam_rss_peak_mb", "EGD+fix (SAM only)", C_SAM),
                        ("nofix_rss_peak_mb", "EGD (no fix)", C_NOFIX), ("llg_rss_peak_mb", "llg", C_LLG)],
                 "peak RSS (MiB)", out / "fig_peak_rss_linear", logx=False)
    exps = loglog_exponents(runs)
    write_csv(out / "scaling_loglog.csv", exps)
    (out / "scaling_loglog.md").write_text(loglog_markdown(exps))

    (out / "summary.md").write_text(summary_md(runs, skipped, tab, fits, svt))
    print(f"written to {out}/")


if __name__ == "__main__":
    main()
