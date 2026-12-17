#!/usr/bin/env python3
"""OARelatedWork result tables for the paper (LLM-judge evaluation).

Each generated related work section was judged by gemma-4-31B-it-AWQ
(../judge_results_final/judgements.jsonl; prompt and settings in ../eval/): the judge extracts the factual
statements of the section and classifies each against the paper and the cited papers as
"True", "True, but wrong citation", "Unverifiable" or "False".

Same table template as squad/analyze, legalbench/analyze, factsgroundingpublic/analyze and
oarelatedwork_anchors_analyze (configurations 0/2/4/5/8/9/16, Decoding column, bootstrap CIs
over the papers, paired tests with Holm-Bonferroni, half-up rounding).

Metrics, per response (= generated section), then averaged over responses (each paper
weighs the same) and over models:
  true        share of the response's statements classified "True"; a response without any
              statement scores 0 (almost all are failed generations: repetition loops, copies
              of the input, refusals, empty outputs; excluding them would reward failing)
  stmts       number of statements in the response
  true_judged as true, but only over responses with at least one statement
  wrong_cit   share of statements classified "True, but wrong citation" (responses with statements only)
  false       share of statements classified "False" (responses with statements only)
  unverif     share of statements classified "Unverifiable" (responses with statements only)
  zero        share of responses without any statement
Main table: true and stmts; appendix: all. The significance table covers true and stmts.

Inputs: ../judge_results_final/judgements.jsonl and the merged results directory (--merged)
(generated outputs; used to check that every judged response exists and every response is judged).

Prompt-only ablation, configuration 17 (tagged prompt of our method, greedy, no constraint),
judged separately with the same judge, prompt and settings:
  ../results/<model>/.../tagged_prompt_True/guidance_False/output.jsonl     responses
  ../judge_batch_c17/judgements_17.jsonl                                     judgements (same format)
Configuration 17 is kept out of the paper tables and their Holm family, so table_main.tex,
table_appendix.tex, table_significance.tex, results.csv, significance.csv, extra_comparisons.csv
and zero_statements.csv are the same as without it (the bootstrap resamples do not depend on the
set of runs). Its comparisons 17 vs 2 (effect of the prompt) and 8 / 9 vs 17 (effect of the
constraint with the prompt held identical) form their own Holm family (True and Stmts).

    python make_tables.py --merged <merged results directory>      # writes table_main.tex, table_appendix.tex, table_significance.tex,
                               # results.csv, significance.csv, extra_comparisons.csv, zero_statements.csv,
                               # table_prompt_only.tex, prompt_only.csv, prompt_only_significance.csv
"""
import argparse
import csv
import json
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
TASK_DIR = OUT_DIR.parent
TASK = "OARelatedWork"
LABEL = "oarw"
JUDGEMENTS = TASK_DIR / "judge_results_final" / "judgements.jsonl"
MERGED = None  # merged results directory of configurations 0-16, set by --merged
JUDGEMENTS_C17 = TASK_DIR / "judge_batch_c17" / "judgements_17.jsonl"
RESULTS_C17 = TASK_DIR / "results"  # only its tagged_prompt_True directories are read
MODELS = [
    ("Qwen_Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
    ("meta-llama_Llama-3.2-3B-Instruct", "Llama-3.2-3B"),
    ("Qwen_Qwen3.5-9B", "Qwen3.5-9B"),
    ("openai_gpt-oss-20b", "GPT-OSS-20B"),
    ("allenai_Olmo-3.1-32B-Instruct", "Olmo-3.1-32B-Instruct"),
    ("meta-llama_Llama-3.3-70B-Instruct", "Llama-3.3-70B"),
]
# (ext_dec, disable_sampling, fix_misalignment, guidance) -> run.py config number
SELECTED = [
    (False, False, False, False),  # 0
    (False, True, False, False),   # 2
    (True, False, False, False),   # 4
    (True, False, True, False),    # 5
    (True, True, False, False),    # 8
    (True, True, True, False),     # 9
    (False, False, False, True),   # 16
]
CONFIG_NUMBER = dict(zip(SELECTED, [0, 2, 4, 5, 8, 9, 16]))
# configuration 17: flags of plain greedy (2) + the tagged prompt (5th element marks --tagged_prompt)
C17 = (False, True, False, False, True)
CONFIG_NUMBER[C17] = 17
SEL_OF = {v: k for k, v in CONFIG_NUMBER.items()}
GROUP_BREAKS = {2, 6}
PLAIN, PLAIN_GREEDY = SELECTED[0], SELECTED[1]
COMPARISONS = [  # guidance is always greedy -> compared with plain greedy decoding
    (SELECTED[2], PLAIN), (SELECTED[3], PLAIN),
    (SELECTED[4], PLAIN_GREEDY), (SELECTED[5], PLAIN_GREEDY),
    (SELECTED[6], PLAIN_GREEDY),
]
# prompt-only ablation (own Holm family): prompt effect, then constraint effect with the same prompt
PROMPT_ONLY = [SELECTED[1], C17, SELECTED[4], SELECTED[5]]  # rows/columns of the prompt-only outputs
PROMPT_COMPARISONS = [(C17, PLAIN_GREEDY), (SELECTED[4], C17), (SELECTED[5], C17)]
# single paired tests, not in the Holm family: guidance vs our method (greedy, with / without
# fix) and the effect of the fix (with vs without, greedy and default decoding)
EXTRA_COMPARISONS = [(SELECTED[6], SELECTED[5]), (SELECTED[6], SELECTED[4]),
                     (SELECTED[5], SELECTED[4]), (SELECTED[3], SELECTED[2])]
CLASSES = ["True", "True, but wrong citation", "Unverifiable", "False"]
# key, column header, scale, better ("max" / "min" / None = no bold), decimals
METRICS = [
    ("true", "True", 100, "max", 1),
    ("stmts", "Stmts", 1, None, 1),
    ("true_judged", "True$_{\\textrm{j}}$", 100, "max", 1),
    ("wrong_cit", "Cit.", 100, "min", 1),
    ("false", "False", 100, "min", 1),
    ("unverif", "Unver.", 100, "min", 1),
    ("zero", "Fail", 100, "min", 1),
]
MAIN_METRICS = ["true", "stmts"]
SIG_METRICS = ["true", "stmts"]
EXTRA_METRICS = SIG_METRICS + ["true_judged", "zero"]  # metrics of the single tests (EXTRA_COMPARISONS)
SPEC = {m[0]: m for m in METRICS}
SIG_LEVEL = 0.05
N_EXAMPLES = None


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def config_of_path(path):
    f = dict(re.findall(r"(ext_dec|disable_sampling|fix_misalignment|case_insensitive|case_fold|guidance)_(True|False)", path))
    spec = re.search(r"speculate_limit_(\d+)", path)
    if f.get("case_insensitive", "False") != "False" or f.get("case_fold", "False") != "False" or (spec and spec.group(1) != "0"):
        return None
    sel = (f["ext_dec"] == "True", f["disable_sampling"] == "True", f["fix_misalignment"] == "True",
           f.get("guidance", "False") == "True")
    if "tagged_prompt_True" in path.split(os.sep):
        assert sel == C17[:4], path
        return CONFIG_NUMBER[C17]
    return CONFIG_NUMBER.get(sel)


def generated_ids():
    """custom ids {model}_{config}_{record} of all generated responses of the six models: the paper
    configurations from MERGED, configuration 17 from the tagged_prompt_True directories of RESULTS_C17."""
    ids = {}
    for mdir, _ in MODELS:
        walk = [(MERGED, dp, fn) for dp, _, fn in os.walk(MERGED / mdir)]
        walk += [(RESULTS_C17, dp, fn) for dp, _, fn in os.walk(RESULTS_C17 / mdir) if "tagged_prompt_True" in dp]
        for root, dp, fn in walk:
            if "output.jsonl" not in fn:
                continue
            c = config_of_path(os.path.relpath(dp, root))
            if c is None or (root == RESULTS_C17) != (c == CONFIG_NUMBER[C17]):
                continue
            with open(os.path.join(dp, "output.jsonl"), encoding="utf-8") as fh:
                recs = [json.loads(l)["record_number"] for l in fh if l.strip()]
            assert len(recs) == len(set(recs)), f"duplicate records in {dp}"
            for r in recs:
                assert f"{mdir}_{c}_{r}" not in ids, f"two output files for {mdir}_{c}_{r}"
                ids[f"{mdir}_{c}_{r}"] = dp
    return ids


def score_runs():
    """{(model, sel): {metric: (values[n], available[n])}} aligned by record number."""
    model_dirs = {m for m, _ in MODELS}
    runs, repaired = {}, set()
    sources = ((JUDGEMENTS, {CONFIG_NUMBER[s] for s in SELECTED}), (JUDGEMENTS_C17, {CONFIG_NUMBER[C17]}))
    with open(JUDGEMENTS, encoding="utf-8") as fh, open(JUDGEMENTS_C17, encoding="utf-8") as fh17:
        for path, configs, line in ((p, c, l) for (p, c), f in zip(sources, (fh, fh17)) for l in f):
            d = json.loads(line)
            if d["model"] not in model_dirs:
                continue
            c = int(d["config_number"])
            assert c in configs, (path, d["custom_id"])
            assert d["custom_id"] == f"{d['model']}_{c}_{d['record_number']}", d["custom_id"]
            cls = [s["classification"] for s in d["statements"]]
            assert all(x in CLASSES for x in cls), d["custom_id"]
            run = runs.setdefault((d["model"], SEL_OF[c]), {})
            assert int(d["record_number"]) not in run, f"duplicate judgement {d['custom_id']}"
            run[int(d["record_number"])] = cls
            if d.get("repaired"):
                repaired.add(d["custom_id"])
    judged = {f"{m}_{CONFIG_NUMBER[s]}_{r}" for (m, s), run in runs.items() for r in run}
    gen = generated_ids()
    assert judged == set(gen), (f"judged vs generated responses differ: {len(judged - set(gen))} judged without "
                                f"output, {len(set(gen) - judged)} outputs without judgement")
    missing = [(m, CONFIG_NUMBER[s]) for m, _ in MODELS for s in SELECTED + [C17] if (m, s) not in runs]
    assert not missing, f"missing runs: {missing}"
    records = None
    scores = {}
    for key, run in runs.items():
        keys = sorted(run)
        if records is None:
            records = keys
        assert keys == records, f"{key[0]} {CONFIG_NUMBER[key[1]]}: different paper set"
        cols = {m: ([], []) for m, *_ in METRICS}

        def add(metric, v, a):
            cols[metric][0].append(v)
            cols[metric][1].append(a)

        for r in keys:
            cls = run[r]
            n = len(cls)
            share = {c: (cls.count(c) / n if n else 0.0) for c in CLASSES}
            add("true", share["True"], 1.0)
            add("stmts", float(n), 1.0)
            add("true_judged", share["True"], float(n > 0))
            add("wrong_cit", share["True, but wrong citation"], float(n > 0))
            add("false", share["False"], float(n > 0))
            add("unverif", share["Unverifiable"], float(n > 0))
            add("zero", float(n == 0), 1.0)
        scores[key] = {m: (np.array(v), np.array(a)) for m, (v, a) in cols.items()}
    log(f"{len(scores)} runs x {len(records)} papers; {len(repaired)} repaired judgements; "
        f"every generated response is judged and vice versa")
    return scores, records, runs, repaired


def point(metric, va):
    v, a = va
    return float(SPEC[metric][2] * v.sum() / a.sum())


# ------------------------------------------------------------------ bootstrap
def rnd(v, decimals):
    """Round half away from zero, robust to float noise."""
    return float(Decimal(repr(round(float(v), 9))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def signed(v, decimals):
    s = f"{rnd(v, decimals):+.{decimals}f}"
    return s.replace("-", "$-$") if float(s) != 0 else f"{0:.{decimals}f}"


def weight_chunks(n, total, seed, chunk=50_000):
    """Standard bootstrap (n indices drawn with replacement per resample) as count weights."""
    rng = np.random.default_rng(seed)
    p = np.full(n, 1.0 / n)
    for start in range(0, total, chunk):
        yield rng.multinomial(n, p, size=min(chunk, total - start)).astype(np.float32)


def stat(W, metric, va):
    v, a = va
    return SPEC[metric][2] * (W @ v.astype(np.float32)) / (W @ a.astype(np.float32))


def holm(p_values):
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


# ------------------------------------------------------------------ LaTeX
CHECK, CROSS = "\\cmark", "\\xmark"
HEADER = r"""% Requires: \usepackage{booktabs}, \usepackage{pifont}
\providecommand{\cmark}{\ding{51}}
\providecommand{\xmark}{\ding{55}}
% \ci{lower}{upper}: bootstrap confidence interval as stacked super/subscript.
\providecommand{\ci}[2]{$^{\textrm{\tiny #2}}_{\textrm{\tiny #1}}$}
"""
FLAG_CELLS = "\\textsc{Egd} & Decoding & \\textsc{Fix} & \\textsc{Gui}"


def flag_header(metrics):
    return FLAG_CELLS + " & " + " & ".join(SPEC[m][1] for m in metrics) + " \\\\"


def flags_cells(sel):
    ext_dec, greedy, fix, guidance = sel[:4]
    decoding = "greedy" if greedy or guidance else "default"
    return [CHECK if ext_dec else CROSS, decoding, CHECK if fix else CROSS, CHECK if guidance else CROSS]


def format_column(metric, values, cis):
    d, better = SPEC[metric][4], SPEC[metric][3]
    rounded = [rnd(v, d) for v in values]
    best = max(rounded) if better == "max" else min(rounded) if better == "min" else None
    cells = []
    for v, ci in zip(rounded, cis):
        s = f"{v:.{d}f}"
        if v == best:
            s = f"\\textbf{{{s}}}"
        cells.append(s + f"\\ci{{{rnd(ci[0], d):.{d}f}}}{{{rnd(ci[1], d):.{d}f}}}")
    return cells


def ci_caption(args):
    return (f"Super- and subscripts: {args.ci_level:g}\\% bootstrap confidence interval "
            f"({args.n_boot:,} resamples of the papers)".replace(",", "{,}"))


METRIC_TEXT = {
    "true": ("True: share of the statements of a response that the judge classifies as true (correct and "
             "with the correct citation), in \\%, averaged over responses; a response without any statement "
             "scores 0"),
    "stmts": "Stmts: number of statements per response",
    "true_judged": "True$_{\\textrm{j}}$: as True, but only over responses with at least one statement",
    "wrong_cit": "Cit.: share of statements classified as true, but with a wrong citation",
    "false": "False: share of statements contradicted by the reference material",
    "unverif": "Unver.: share of statements the judge could not verify (Cit., False and Unver.\\ over responses with at least one statement)",
    "zero": "Fail: share of responses without any statement",
}


def metric_caption(metrics):
    return "; ".join(METRIC_TEXT[m] for m in metrics) + "."


def main_table(avg, avg_ci, args):
    cols = {m: format_column(m, [avg[s][m] for s in SELECTED], [avg_ci[s][m] for s in SELECTED]) for m in MAIN_METRICS}
    lines = [HEADER, "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{cccc" + "r" * len(MAIN_METRICS) + "}", "\\toprule", flag_header(MAIN_METRICS),
             "\\midrule"]
    for i, s in enumerate(SELECTED):
        if i in GROUP_BREAKS:
            lines.append("\\midrule")
        lines.append(" & ".join(flags_cells(s) + [cols[m][i] for m in MAIN_METRICS]) + " \\\\")
    caption = (f"\\caption{{{TASK} results averaged over {len(MODELS)} models (macro average of per-model "
               f"scores over {N_EXAMPLES} papers), judged by gemma-4-31B. " + ci_caption(args)
               + "; the same papers are resampled for all models. \\textsc{Egd}: extractively guided decoding; "
               "Decoding: \\textit{default} uses the model's own generation configuration (sampling for all "
               "models except Qwen3.5-9B, which ships none and decodes greedily), \\textit{greedy} disables "
               "sampling; \\textsc{Fix}: tokenization misalignment fix; \\textsc{Gui}: constrained decoding "
               "baseline with the \\texttt{guidance} library (always greedy). " + metric_caption(MAIN_METRICS)
               + " Best True in bold.}")
    lines += ["\\bottomrule", "\\end{tabular}", caption, f"\\label{{tab:{LABEL}_main}}", "\\end{table}", ""]
    return "\n".join(lines)


def block_table(blocks, metrics, colsep, caption, label, header=True, top=None):
    n_cols = 4 + len(metrics)
    lines = ([HEADER] if header else []) + ["\\begin{table*}[t]", "\\centering", "\\footnotesize",
                                            f"\\setlength{{\\tabcolsep}}{{{colsep}}}",
                                            "\\begin{tabular}{cccc" + "r" * len(metrics) + "}", "\\toprule"]
    lines += (top or []) + [flag_header(metrics)]
    for title, rows in blocks:
        lines += ["\\midrule", f"\\multicolumn{{{n_cols}}}{{c}}{{\\textit{{{title}}}}} \\\\", "\\midrule"] + rows
    lines += ["\\bottomrule", "\\end{tabular}", caption, f"\\label{{{label}}}", "\\end{table*}", ""]
    return "\n".join(lines)


def config_rows(cells_per_row, n_cols):
    lines = []
    for i, (s, cells) in enumerate(zip(SELECTED, cells_per_row)):
        if i in GROUP_BREAKS:
            lines.append("\\cmidrule(lr){1-%d}" % n_cols)
        lines.append(" & ".join(flags_cells(s) + cells) + " \\\\")
    return lines


def appendix_table(per_model, per_model_ci, args):
    metrics = [m for m, *_ in METRICS]
    blocks = []
    for m, display in MODELS:
        cols = {k: format_column(k, [per_model[(m, s)][k] for s in SELECTED], [per_model_ci[(m, s)][k] for s in SELECTED])
                for k in metrics}
        blocks.append((display, config_rows([[cols[k][i] for k in metrics] for i in range(len(SELECTED))], 4 + len(metrics))))
    label = f"tab:{LABEL}_per_model"
    caption = (f"\\caption{{{TASK} results per model ({N_EXAMPLES} papers; continued in "
               f"Table~\\ref{{{label}_cont}}). Columns as in Table~\\ref{{tab:{LABEL}_main}}. " + ci_caption(args) + ". "
               + metric_caption(metrics) + " Best value per model and column in bold (lowest for Cit., False, Unver.\\ and "
               "Fail). Qwen3.5-9B ships no generation config, so its \\textit{default} and \\textit{greedy} rows are "
               "identical.}")
    cont = f"\\caption{{Continuation of Table~\\ref{{{label}}}.}}"
    return (block_table(blocks[:3], metrics, "2pt", caption, label) + "\n"
            + block_table(blocks[3:], metrics, "2pt", cont, label + "_cont", header=False))


def significance_table(sig, args, n_tests):
    blocks = []
    for block, results in sig.items():
        rows = []
        for comp in COMPARISONS:
            cells = []
            for k in SIG_METRICS:
                diff, lo, hi, _, p_holm = results[comp][k]
                d = SPEC[k][4]
                s = signed(diff, d)
                if p_holm < SIG_LEVEL:
                    s = f"\\textbf{{{s}}}"
                cells.append(s + f"\\ci{{{signed(lo, d)}}}{{{signed(hi, d)}}}")
            rows.append(" & ".join(flags_cells(comp[0]) + cells) + " \\\\")
        blocks.append((block, rows))
    # two blocks side by side per row of the float: average + 6 models -> two tabulars
    half = (len(blocks) + 1) // 2
    n_cols = 4 + len(SIG_METRICS)

    def tabular(part):
        lines = ["\\begin{tabular}[t]{cccc" + "r" * len(SIG_METRICS) + "}", "\\toprule",
                 "& & & & \\multicolumn{%d}{c}{$\\Delta$} \\\\" % len(SIG_METRICS),
                 "\\cmidrule(lr){5-%d}" % n_cols, flag_header(SIG_METRICS)]
        for title, rows in part:
            lines += ["\\midrule", f"\\multicolumn{{{n_cols}}}{{c}}{{\\textit{{{title}}}}} \\\\", "\\midrule"] + rows
        return lines + ["\\bottomrule", "\\end{tabular}"]

    caption = (f"\\caption{{Paired bootstrap comparison on {TASK}. $\\Delta$: difference between the configuration "
               "and plain decoding with the same decoding (no \\textsc{Egd}, no \\textsc{Gui}, same Decoding), measured "
               "on the same papers (True in percentage points, Stmts in statements per response). "
               f"Super- and subscripts: {args.ci_level:g}\\% paired bootstrap confidence interval of the difference "
               f"({args.n_boot_sig:,} resamples of the papers; for the average, the same papers are resampled for "
               "all models)".replace(",", "{,}")
               + ". Bold: significant at $p<0.05$ after Holm--Bonferroni correction over all "
               f"{n_tests} tests in the table. Columns as in Table~\\ref{{tab:{LABEL}_main}}.}}")
    return "\n".join([HEADER, "\\begin{table*}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{2pt}"]
                     + tabular(blocks[:half]) + ["\\hfill"] + tabular(blocks[half:])
                     + [caption, f"\\label{{tab:{LABEL}_significance}}", "\\end{table*}", ""])


def prompt_only_table(avg, avg_ci, per_model, per_model_ci, results, p_holm, args, n_tests):
    """Prompt-only ablation: True of configurations 2, 17, 8, 9 and the paired differences 17-2 (prompt), 8-17 and
    9-17 (constraint, same prompt), per model and averaged."""
    k = "true"
    d = SPEC[k][4]
    value_cols = len(PROMPT_ONLY)
    lines = [HEADER, "\\begin{table*}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{l" + "r" * (value_cols + len(PROMPT_COMPARISONS)) + "}", "\\toprule",
             "& \\multicolumn{%d}{c}{True} & \\multicolumn{%d}{c}{$\\Delta$ (percentage points)} \\\\"
             % (value_cols, len(PROMPT_COMPARISONS)),
             "\\cmidrule(lr){2-%d}\\cmidrule(lr){%d-%d}" % (value_cols + 1, value_cols + 2,
                                                            value_cols + 1 + len(PROMPT_COMPARISONS)),
             "Model & Plain (2) & Tagged prompt (17) & \\textsc{Egd} (8) & \\textsc{Egd}+\\textsc{Fix} (9) & "
             "17$-$2 & 8$-$17 & 9$-$17 \\\\", "\\midrule"]
    blocks = [("Average", None)] + [(display, m) for m, display in MODELS]
    for b, m in blocks:
        vals = [avg[s][k] if m is None else per_model[(m, s)][k] for s in PROMPT_ONLY]
        cis = [avg_ci[s][k] if m is None else per_model_ci[(m, s)][k] for s in PROMPT_ONLY]
        cells = format_column(k, vals, cis)
        for comp in PROMPT_COMPARISONS:
            diff, lo, hi = results[(b, comp, k)][:3]
            s = signed(diff, d)
            if p_holm[(b, comp, k)] < SIG_LEVEL:
                s = f"\\textbf{{{s}}}"
            cells.append(s + f"\\ci{{{signed(lo, d)}}}{{{signed(hi, d)}}}")
        lines.append(" & ".join([b] + cells) + " \\\\")
        if m is None:
            lines.append("\\midrule")
    caption = (f"\\caption{{Prompt-only ablation on {TASK}. Configuration 17 uses the tagged prompt of our method "
               "(the \\texttt{<ext>} instructions, identical to configurations 8 and 9) with greedy decoding and no "
               "constraint; configuration 2 is plain greedy decoding with the plain prompt. 17$-$2: effect of the "
               "prompt; 8$-$17, 9$-$17: effect of enforcing the copies (without / with \\textsc{Fix}) with the prompt "
               "held identical. True as in Table~\\ref{tab:" + LABEL + "_main}; best value per row in bold. "
               + ci_caption(args) + "; $\\Delta$: paired bootstrap "
               f"({args.n_boot_sig:,} resamples)".replace(",", "{,}")
               + f", bold if significant at $p<0.05$ after Holm--Bonferroni correction over {n_tests} tests (the three "
               "differences, average and six models, True and Stmts; see \\texttt{prompt\\_only\\_significance.csv}).}")
    lines += ["\\bottomrule", "\\end{tabular}", caption, f"\\label{{tab:{LABEL}_prompt_only}}", "\\end{table*}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ main
def main():
    global N_EXAMPLES, MERGED
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", type=Path, required=True,
                    help="merged results directory of configurations 0-16 (<model>/<flag directories>/output.jsonl)")
    ap.add_argument("--n_boot", type=int, default=10_000)
    ap.add_argument("--n_boot_sig", type=int, default=1_000_000)
    ap.add_argument("--ci_level", type=float, default=95.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    MERGED = args.merged
    q_lo, q_hi = (100 - args.ci_level) / 2, 100 - (100 - args.ci_level) / 2

    scores, records, runs, repaired = score_runs()
    N_EXAMPLES = len(records)
    all_metrics = [m for m, *_ in METRICS]
    per_model = {key: {k: point(k, sc[k]) for k in all_metrics} for key, sc in scores.items()}
    avg = {s: {k: float(np.mean([per_model[(m, s)][k] for m, _ in MODELS])) for k in all_metrics}
           for s in SELECTED + [C17]}

    W = next(weight_chunks(N_EXAMPLES, args.n_boot, args.seed, chunk=args.n_boot))
    reps = {(key, k): stat(W, k, sc[k]) for key, sc in scores.items() for k in all_metrics}
    ci = lambda x: (float(np.nanpercentile(x, q_lo)), float(np.nanpercentile(x, q_hi)))
    per_model_ci = {key: {k: ci(reps[(key, k)]) for k in all_metrics} for key in scores}
    avg_ci = {s: {k: ci(np.mean([reps[((m, s), k)] for m, _ in MODELS], axis=0)) for k in all_metrics}
              for s in SELECTED + [C17]}
    del W, reps

    blocks = [("Average", None)] + [(display, m) for m, display in MODELS]
    tests = [(b, comp, k) for b, _ in blocks for comp in COMPARISONS for k in SIG_METRICS]
    all_comps = COMPARISONS + EXTRA_COMPARISONS + PROMPT_COMPARISONS
    mets = lambda comp: EXTRA_METRICS if comp in EXTRA_COMPARISONS + PROMPT_COMPARISONS else SIG_METRICS
    diffs = {(b, comp, k): [] for b, _ in blocks for comp in all_comps for k in mets(comp)}
    for Wc in weight_chunks(N_EXAMPLES, args.n_boot_sig, args.seed + 1):
        cache = {((m, s), k): stat(Wc, k, scores[(m, s)][k]) for (m, s) in scores for k in EXTRA_METRICS}
        for b, m in blocks:
            for comp in all_comps:
                for k in mets(comp):
                    if m is None:
                        d = np.mean([cache[((mm, comp[0]), k)] - cache[((mm, comp[1]), k)] for mm, _ in MODELS], axis=0)
                    else:
                        d = cache[((m, comp[0]), k)] - cache[((m, comp[1]), k)]
                    diffs[(b, comp, k)].append(d.astype(np.float32))
    results = {}
    for b, m in blocks:
        for comp in all_comps:
            for k in mets(comp):
                d = np.concatenate(diffs[(b, comp, k)])
                point_diff = (avg[comp[0]][k] - avg[comp[1]][k]) if m is None else (per_model[(m, comp[0])][k] - per_model[(m, comp[1])][k])
                lo, hi = ci(d)
                p = min(1.0, 2.0 * min((d <= 1e-6).mean(), (d >= -1e-6).mean()))
                results[(b, comp, k)] = [point_diff, lo, hi, float(p)]
    del diffs
    p_holm = holm([results[t][3] for t in tests])
    for t, ph in zip(tests, p_holm):
        results[t].append(ph)
    sig = {b: {comp: {k: tuple(results[(b, comp, k)]) for k in SIG_METRICS} for comp in COMPARISONS} for b, _ in blocks}
    # prompt-only ablation: its own Holm family over True and Stmts (kept apart, so the paper's p_holm values do not
    # change); True_j and Fail are reported uncorrected in prompt_only_significance.csv
    prompt_tests = [(b, comp, k) for b, _ in blocks for comp in PROMPT_COMPARISONS for k in SIG_METRICS]
    prompt_p_holm = dict(zip(prompt_tests, holm([results[t][3] for t in prompt_tests])))

    (OUT_DIR / "table_main.tex").write_text(main_table(avg, avg_ci, args))
    (OUT_DIR / "table_appendix.tex").write_text(appendix_table(per_model, per_model_ci, args))
    (OUT_DIR / "table_significance.tex").write_text(significance_table(sig, args, len(tests)))

    label = lambda s: str(CONFIG_NUMBER[s])
    with open(OUT_DIR / "results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "config"] + [f"{k}{x}" for k in all_metrics for x in ("", "_ci_low", "_ci_high")])
        for m, display in MODELS:
            for s in SELECTED:
                w.writerow([display, label(s)] + [f"{v:.4f}" for k in all_metrics for v in (per_model[(m, s)][k], *per_model_ci[(m, s)][k])])
        for s in SELECTED:
            w.writerow(["AVERAGE", label(s)] + [f"{v:.4f}" for k in all_metrics for v in (avg[s][k], *avg_ci[s][k])])
    with open(OUT_DIR / "significance.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["block", "config", "reference", "metric", "diff", "ci_low", "ci_high", "p", "p_holm", "significant"])
        for t in tests:
            r = results[t]
            b, comp, k = t
            w.writerow([b, label(comp[0]), label(comp[1]), k] + [f"{v:.8g}" for v in r] + [r[4] < SIG_LEVEL])
    with open(OUT_DIR / "extra_comparisons.csv", "w", newline="") as fh:  # uncorrected single tests
        w = csv.writer(fh)
        w.writerow(["block", "config", "reference", "metric", "diff", "ci_low", "ci_high", "p"])
        for b, _ in blocks:
            for comp in EXTRA_COMPARISONS:
                for k in EXTRA_METRICS:
                    w.writerow([b, label(comp[0]), label(comp[1]), k] + [f"{v:.8g}" for v in results[(b, comp, k)]])

    # sensitivity: average True without the repaired judgements (point estimates)
    sens = {}
    for s in SELECTED:
        vals = []
        for m, _ in MODELS:
            run = runs[(m, s)]
            v = [(cls.count("True") / len(cls) if cls else 0.0) for r, cls in run.items()
                 if f"{m}_{CONFIG_NUMBER[s]}_{r}" not in repaired]
            vals.append(100 * np.mean(v))
        sens[s] = float(np.mean(vals))
    with open(OUT_DIR / "zero_statements.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "config", "responses_without_statements", "true_without_repaired_judgements"])
        for m, display in MODELS:
            for s in SELECTED:
                w.writerow([display, label(s), int(scores[(m, s)]["zero"][0].sum()), ""])
        for s in SELECTED:
            w.writerow(["AVERAGE", label(s), sum(int(scores[(m, s)]["zero"][0].sum()) for m, _ in MODELS), f"{sens[s]:.4f}"])

    # prompt-only ablation outputs (configuration 17; not part of the paper outputs above)
    (OUT_DIR / "table_prompt_only.tex").write_text(
        prompt_only_table(avg, avg_ci, per_model, per_model_ci, results, prompt_p_holm, args, len(prompt_tests)))
    with open(OUT_DIR / "prompt_only.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "config"] + [f"{k}{x}" for k in all_metrics for x in ("", "_ci_low", "_ci_high")])
        for m, display in MODELS:
            for s in PROMPT_ONLY:
                w.writerow([display, label(s)] + [f"{v:.4f}" for k in all_metrics
                                                  for v in (per_model[(m, s)][k], *per_model_ci[(m, s)][k])])
        for s in PROMPT_ONLY:
            w.writerow(["AVERAGE", label(s)] + [f"{v:.4f}" for k in all_metrics for v in (avg[s][k], *avg_ci[s][k])])
    with open(OUT_DIR / "prompt_only_significance.csv", "w", newline="") as fh:
        w = csv.writer(fh)  # p_holm / significant only for the Holm family (True, Stmts); empty for the others
        w.writerow(["block", "config", "reference", "metric", "diff", "ci_low", "ci_high", "p", "p_holm", "significant"])
        for b, _ in blocks:
            for comp in PROMPT_COMPARISONS:
                for k in EXTRA_METRICS:
                    t = (b, comp, k)
                    r = [f"{v:.8g}" for v in results[t][:4]]
                    r += [f"{prompt_p_holm[t]:.8g}", prompt_p_holm[t] < SIG_LEVEL] if t in prompt_p_holm else ["", ""]
                    w.writerow([b, label(comp[0]), label(comp[1]), k] + r)
    vals = []
    for m, _ in MODELS:
        run = runs[(m, C17)]
        vals.append(100 * np.mean([(cls.count("True") / len(cls) if cls else 0.0) for r, cls in run.items()
                                   if f"{m}_{CONFIG_NUMBER[C17]}_{r}" not in repaired]))
    sens[C17] = float(np.mean(vals))

    log("\nAverage over models (" + " / ".join(all_metrics) + "):")
    for s in SELECTED + [C17]:
        log(f"  cfg {label(s):>2}: " + " / ".join(f"{avg[s][k]:6.2f}" for k in all_metrics) + f"   | True w/o repaired {sens[s]:6.2f}"
            + ("   (prompt-only ablation, not in the paper tables)" if s == C17 else ""))
    log("\nAverage, paired vs plain (Holm over %d tests):" % len(tests))
    for comp in COMPARISONS:
        log(f"  {label(comp[0])} vs {label(comp[1])}: " + "  ".join(
            f"{k}: {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}] p_holm={r[4]:.3g}" for k in SIG_METRICS for r in [sig['Average'][comp][k]]))
    log("\nGuidance vs our method, fix vs no fix (Average; single tests, uncorrected):")
    for comp in EXTRA_COMPARISONS:
        log(f"  {label(comp[0])} vs {label(comp[1])}: " + "  ".join(
            f"{k}: {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}] p={r[3]:.3g}" for k in EXTRA_METRICS for r in [results[('Average', comp, k)]]))
    log(f"\n{sum(results[t][4] < SIG_LEVEL for t in tests)} of {len(tests)} tests significant after Holm")
    log("\nPrompt-only ablation (Holm over its own %d tests):" % len(prompt_tests))
    for b, _ in blocks:
        log(f"  {b}: " + "  |  ".join(
            f"{label(comp[0])}-{label(comp[1])} " + " ".join(
                f"{k} {results[(b, comp, k)][0]:+.2f} [{results[(b, comp, k)][1]:+.2f},{results[(b, comp, k)][2]:+.2f}]"
                f"{'*' if prompt_p_holm[(b, comp, k)] < SIG_LEVEL else ''}" for k in SIG_METRICS)
            for comp in PROMPT_COMPARISONS))
    log(f"  (* significant after Holm; {sum(p < SIG_LEVEL for p in prompt_p_holm.values())} of {len(prompt_tests)})")


if __name__ == "__main__":
    main()
