#!/usr/bin/env python3
"""FactsGrounding (factsgroundingpublic) result tables for the paper.

Independent re-implementation of the judge-based scoring of
eval/grounding/evaluate.py (FACTS Grounding starter notebook semantics) from the raw
judge responses, followed by the same table template as squad/analyze and
legalbench/analyze (configurations 0/2/4/5/8/9/16, Decoding column, bootstrap CIs,
paired tests with Holm-Bonferroni, half-up rounding).

Scores per response (record), with the two judges gpt-oss-20b and gemma-4-31B-it-AWQ:
  quality      passes iff at least one judge with a usable quality verdict did not
               answer "Major Issue(s)" (Instruction Following)
  grounding    (combined, "Both") 0 if quality fails; otherwise the mean of the
               available grounding verdicts (True iff every sentence is labelled
               'supported' or 'no_rad'); 0 if no grounding verdict is available
  grounding_j  (per judge, "solo") only judge j: missing if j has no usable quality
               verdict; 0 if j fails quality; otherwise j's grounding verdict
               (missing if j gave none). Missing records are left out of j's score.
All metrics are therefore sum/count over records, which the bootstrap recomputes from
count weights (standard index resampling expressed as multinomial counts).

Inputs (relative to the task directory):
  results/merged_0_2_4_5_8_9_16.jsonl          responses (the judged file)
  eval/quality/<judge>/api_results.jsonl       raw quality judge responses
  eval/grounding/<judge>/api_results.jsonl     raw grounding judge responses
  eval/grounding/evaluation.csv                package aggregate, used as a cross-check
Prompt-only ablation, configuration 17 (tagged prompt of our method, greedy, no constraint),
judged separately with the same judges and pipeline:
  results/merged_17.jsonl                      responses (results/merge.py --config 17)
  eval/c17/{quality,grounding}/<judge>/api_results.jsonl, eval/c17/grounding/evaluation_17.csv
Configuration 17 is kept out of the main tables and their Holm family, so table_main.tex,
table_appendix.tex, table_significance.tex, results.csv, significance.csv and
extra_comparisons.csv are the same as without it (the bootstrap resamples do not depend on the
set of runs). Its comparisons 17 vs 2 (effect of the prompt) and 8 / 9 vs 17 (effect of the
constraint with the prompt held identical) form their own Holm family.

    python make_tables.py [--n_boot N] [--n_boot_sig N] [--ci_level P] [--seed S] [--decimals D]
                               # writes table_main.tex, table_appendix.tex,
                               # table_significance.tex, results.csv, significance.csv,
                               # extra_comparisons.csv, table_prompt_only.tex,
                               # prompt_only.csv, prompt_only_significance.csv
"""
import argparse
import csv
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

TASK_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
TASK = "FactsGrounding"
LABEL = "factsgrounding"
MERGED = TASK_DIR / "results" / "merged_0_2_4_5_8_9_16.jsonl"
EVAL_DIR = TASK_DIR / "eval"
MERGED_C17 = TASK_DIR / "results" / "merged_17.jsonl"
EVAL_DIR_C17 = EVAL_DIR / "c17"
JUDGES = [("gpt-oss-20b", "GPT-OSS"), ("gemma-4-31B-it-AWQ", "Gemma")]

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
GROUP_BREAKS = {2, 6}
PLAIN, PLAIN_GREEDY = SELECTED[0], SELECTED[1]
COMPARISONS = [  # guidance is always greedy -> compared with plain greedy decoding
    (SELECTED[2], PLAIN), (SELECTED[3], PLAIN),
    (SELECTED[4], PLAIN_GREEDY), (SELECTED[5], PLAIN_GREEDY),
    (SELECTED[6], PLAIN_GREEDY),
]
# single paired tests, not in the Holm family: guidance vs our method (greedy, with / without
# fix) and the effect of the fix (with vs without, greedy and default decoding)
EXTRA_COMPARISONS = [(SELECTED[6], SELECTED[5]), (SELECTED[6], SELECTED[4]),
                     (SELECTED[5], SELECTED[4]), (SELECTED[3], SELECTED[2])]
# prompt-only ablation (own Holm family): prompt effect, then constraint effect with the same prompt
PROMPT_ONLY = [SELECTED[1], C17, SELECTED[4], SELECTED[5]]  # rows/columns of the prompt-only outputs
PROMPT_COMPARISONS = [(C17, PLAIN_GREEDY), (SELECTED[4], C17), (SELECTED[5], C17)]
METRICS = [("grounding", "Both")] + [(f"grounding_{j}", short) for j, short in JUDGES]
EXTRA_METRICS = ["quality"] + [f"quality_{j}" for j, _ in JUDGES]  # results.csv only
SIG_LEVEL = 0.05
N_EXAMPLES = None


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------ judge parsing
def judge_contents(path):
    """{custom_id: message content} of the usable (non-error) responses."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = d.get("custom_id")
            if cid is None or d.get("error"):
                continue
            try:
                out[str(cid)] = d["response"]["body"]["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                continue
    return out


def quality_verdicts(path):
    """{custom_id: passes quality} (True unless the rating is 'Major Issue(s)')."""
    out = {}
    for cid, content in judge_contents(path).items():
        try:
            rating = json.loads(content)["Instruction Following"]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        out[cid] = rating != "Major Issue(s)"
    return out


def grounding_verdicts(path):
    """{custom_id: every evaluated sentence is 'supported' or 'no_rad'}; empty lists skipped."""
    out = {}
    for cid, content in judge_contents(path).items():
        try:
            evals = json.loads(content)["evaluations"]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if not evals:
            continue
        out[cid] = all(isinstance(e, dict) and e.get("label") in ("supported", "no_rad") for e in evals)
    return out


def config_flags(config_id):
    flag = lambda k: re.search(rf"{k}_(True|False)", config_id)
    vals = []
    for k in ("ext_dec", "disable_sampling", "fix_misalignment"):
        m = flag(k)
        vals.append(m is not None and m.group(1) == "True")
    m = flag("guidance")
    vals.append(m is not None and m.group(1) == "True")
    m = flag("tagged_prompt")
    if m is not None and m.group(1) == "True":
        assert tuple(vals) == C17[:4], config_id
        return C17
    for k in ("case_insensitive", "case_fold"):
        m = flag(k)
        assert m is None or m.group(1) == "False", config_id
    m = re.search(r"speculate_limit_(\d+)", config_id)
    assert m is None or m.group(1) == "0", config_id
    return tuple(vals)


# ------------------------------------------------------------------ scoring
def score_runs():
    """{(model, sel): {metric: (values[n], available[n])}} aligned by record_number."""
    def both_runs(parse, step, j):  # paper judge run + configuration-17 judge run (disjoint ids)
        out = parse(EVAL_DIR / step / j / "api_results.jsonl")
        c17 = parse(EVAL_DIR_C17 / step / j / "api_results.jsonl")
        assert not set(out) & set(c17), f"{step}/{j}: overlapping ids"
        out.update(c17)
        return out

    q = {j: both_runs(quality_verdicts, "quality", j) for j, _ in JUDGES}
    g = {j: both_runs(grounding_verdicts, "grounding", j) for j, _ in JUDGES}
    for j, _ in JUDGES:
        log(f"{j}: {len(q[j])} quality verdicts, {len(g[j])} grounding verdicts")
    by_run = {}
    model_dirs = {m for m, _ in MODELS}
    for line in (line for path in (MERGED, MERGED_C17) for line in path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        d = json.loads(line)
        if d["model"] not in model_dirs:
            continue
        sel = config_flags(d["config_id"])
        assert CONFIG_NUMBER.get(sel) == int(d["config_number"]), (d["config_id"], d["config_number"])
        cid = str(d["id"])
        assert cid == f"{d['model']}_{d['config_number']}_{d['record_number']}", cid
        qj = {j: q[j].get(cid) for j, _ in JUDGES}
        gj = {j: g[j].get(cid) for j, _ in JUDGES}
        q_avail = [v for v in qj.values() if v is not None]
        quality = any(q_avail)
        if quality:
            g_avail = [v for v in gj.values() if v is not None]
            grounding = sum(g_avail) / len(g_avail) if g_avail else 0.0
        else:
            grounding = 0.0
        row = {"quality": (float(quality), 1.0), "grounding": (grounding, 1.0)}
        for j, _ in JUDGES:
            row[f"quality_{j}"] = (float(bool(qj[j])), 0.0 if qj[j] is None else 1.0)
            if qj[j] is None:
                solo = (0.0, 0.0)
            elif qj[j] is False:
                solo = (0.0, 1.0)
            else:
                solo = (0.0, 0.0) if gj[j] is None else (float(gj[j]), 1.0)
            row[f"grounding_{j}"] = solo
        run = by_run.setdefault((d["model"], sel), {})
        rn = int(d["record_number"])
        assert rn not in run, f"duplicate record {cid}"
        run[rn] = row
    records = None
    out = {}
    for (model, sel), run in by_run.items():
        keys = sorted(run)
        if records is None:
            records = keys
        assert keys == records, f"{model} {CONFIG_NUMBER[sel]}: different record set"
        out[(model, sel)] = {m: (np.array([run[k][m][0] for k in keys]), np.array([run[k][m][1] for k in keys]))
                             for m in run[keys[0]]}
    missing = [(m, CONFIG_NUMBER[s]) for m, _ in MODELS for s in SELECTED + [C17] if (m, s) not in out]
    assert not missing, f"missing runs: {missing}"
    return out, len(records)


def point(vals_avail):
    v, a = vals_avail
    return float(100.0 * v.sum() / a.sum())


def cross_check(scores):
    """Compare with eval/grounding/evaluation.csv and eval/c17/grounding/evaluation_17.csv (written by the
    package's evaluate.py)."""
    paths = [EVAL_DIR / "grounding" / "evaluation.csv", EVAL_DIR_C17 / "grounding" / "evaluation_17.csv"]
    n_checked, bad = 0, 0
    for row in (row for path in paths for row in csv.DictReader(open(path))):
        sel = None
        for s, num in CONFIG_NUMBER.items():
            if num == int(row["config_number"]):
                sel = s
        key = (row["model"], sel)
        if key not in scores:
            continue
        sc = scores[key]
        checks = [("n", float(row["n"]), float(len(sc["grounding"][0]))),
                  ("quality_pass_rate", 100 * float(row["quality_pass_rate"]), point(sc["quality"])),
                  ("grounding_score", 100 * float(row["grounding_score"]), point(sc["grounding"]))]
        for j, _ in JUDGES:
            checks += [(f"quality_{j}_pass_rate", 100 * float(row[f"quality_{j}_pass_rate"]), point(sc[f"quality_{j}"])),
                       (f"quality_{j}_n", float(row[f"quality_{j}_n"]), float(sc[f"quality_{j}"][1].sum())),
                       (f"grounding_{j}_solo_score", 100 * float(row[f"grounding_{j}_solo_score"]),
                        point(sc[f"grounding_{j}"])),
                       (f"grounding_{j}_solo_n", float(row[f"grounding_{j}_solo_n"]),
                        float(sc[f"grounding_{j}"][1].sum()))]
        for name, expected, got in checks:
            n_checked += 1
            if abs(expected - got) > 1e-6:
                bad += 1
                log(f"[MISMATCH] {row['model']} cfg {row['config_number']} {name}: csv {expected} vs ours {got}")
    log(f"cross-check vs evaluation.csv: {n_checked} values, {bad} mismatches")
    assert bad == 0, "cross-check failed"


# ------------------------------------------------------------------ bootstrap
def weight_chunks(n, total, seed, chunk=50_000):
    """Standard bootstrap (n indices drawn with replacement per resample) as count weights."""
    rng = np.random.default_rng(seed)
    p = np.full(n, 1.0 / n)
    for start in range(0, total, chunk):
        yield rng.multinomial(n, p, size=min(chunk, total - start)).astype(np.float32)


def stat(W, va):
    v, a = va
    return 100.0 * (W @ v.astype(np.float32)) / (W @ a.astype(np.float32))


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
COLSPEC = "cccc" + "r" * len(METRICS)
N_COLS = 4 + len(METRICS)
GROUP_HEADER = ["& & & & \\multicolumn{%d}{c}{Grounding} \\\\" % len(METRICS), "\\cmidrule(lr){5-%d}" % N_COLS]
FLAG_HEADER = ("\\textsc{Egd} & Decoding & \\textsc{Fix} & \\textsc{Gui} & "
               + " & ".join(name for _, name in METRICS) + " \\\\")


def rnd(v, decimals):
    """Round half away from zero, robust to float noise."""
    return float(Decimal(repr(round(float(v), 9))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def signed(v, decimals):
    s = f"{rnd(v, decimals):+.{decimals}f}"
    return s.replace("-", "$-$") if float(s) != 0 else f"{0:.{decimals}f}"


def flags_cells(sel):
    ext_dec, greedy, fix, guidance = sel[:4]
    decoding = "greedy" if greedy or guidance else "default"
    return [CHECK if ext_dec else CROSS, decoding, CHECK if fix else CROSS, CHECK if guidance else CROSS]


def format_column(values, cis, decimals):
    rounded = [rnd(v, decimals) for v in values]
    best = max(rounded)
    cells = []
    for v, ci in zip(rounded, cis):
        s = f"{v:.{decimals}f}"
        if v == best:
            s = f"\\textbf{{{s}}}"
        s += f"\\ci{{{rnd(ci[0], decimals):.{decimals}f}}}{{{rnd(ci[1], decimals):.{decimals}f}}}"
        cells.append(s)
    return cells


def n_text():
    return f"{N_EXAMPLES:,}".replace(",", "{,}")


def ci_caption(args):
    return (f"Super- and subscripts: {args.ci_level:g}\\% bootstrap confidence interval "
            f"({args.n_boot:,} resamples of the examples)".replace(",", "{,}"))


METRIC_CAPTION = ("Grounding: FACTS Grounding score in \\%, i.e., the share of responses that pass the "
                  "quality (instruction following) check and whose sentences are all supported by the "
                  "context document or need no support; a response that fails the quality check scores "
                  "0. \\textit{Both}: combined judges (quality passes if either judge accepts the "
                  "response; grounding is the mean of the two judges' verdicts); \\textit{GPT-OSS}, "
                  "\\textit{Gemma}: the judges gpt-oss-20b and gemma-4-31B-it-AWQ alone.")


def main_table(avg, avg_ci, args):
    cols = {k: format_column([avg[s][k] for s in SELECTED], [avg_ci[s][k] for s in SELECTED], args.decimals)
            for k, _ in METRICS}
    lines = [HEADER, "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{2pt}",
             f"\\begin{{tabular}}{{{COLSPEC}}}", "\\toprule"] + GROUP_HEADER + [FLAG_HEADER, "\\midrule"]
    for i, s in enumerate(SELECTED):
        if i in GROUP_BREAKS:
            lines.append("\\midrule")
        lines.append(" & ".join(flags_cells(s) + [cols[k][i] for k, _ in METRICS]) + " \\\\")
    caption = (f"\\caption{{{TASK} results averaged over {len(MODELS)} models (macro average of per-model "
               f"scores over {n_text()} examples). " + ci_caption(args)
               + "; the same examples are resampled for all models. \\textsc{Egd}: extractively guided "
               "decoding; Decoding: \\textit{default} uses the model's own generation configuration "
               "(sampling for all models except Qwen3.5-9B, which ships none and decodes greedily), "
               "\\textit{greedy} disables sampling; \\textsc{Fix}: tokenization misalignment fix; "
               "\\textsc{Gui}: constrained decoding baseline with the \\texttt{guidance} library (always "
               "greedy). " + METRIC_CAPTION + " Best value per column in bold.}")
    lines += ["\\bottomrule", "\\end{tabular}", caption, f"\\label{{tab:{LABEL}_main}}", "\\end{table}", ""]
    return "\n".join(lines)


def two_halves_table(header, blocks, colsep, caption, label):
    half = (len(blocks) + 1) // 2

    def tabular(part):
        lines = [f"\\begin{{tabular}}[t]{{{COLSPEC}}}", "\\toprule"] + header
        for title, rows in part:
            lines += ["\\midrule", f"\\multicolumn{{{N_COLS}}}{{c}}{{\\textit{{{title}}}}} \\\\", "\\midrule"] + rows
        return lines + ["\\bottomrule", "\\end{tabular}"]

    return "\n".join([HEADER, "\\begin{table*}[t]", "\\centering", "\\footnotesize",
                      f"\\setlength{{\\tabcolsep}}{{{colsep}}}"]
                     + tabular(blocks[:half]) + ["\\hfill"] + tabular(blocks[half:])
                     + [caption, f"\\label{{{label}}}", "\\end{table*}", ""])


def block_rows(cells_per_row):
    lines = []
    for i, (s, cells) in enumerate(zip(SELECTED, cells_per_row)):
        if i in GROUP_BREAKS:
            lines.append("\\cmidrule(lr){1-%d}" % N_COLS)
        lines.append(" & ".join(flags_cells(s) + cells) + " \\\\")
    return lines


def appendix_table(per_model, per_model_ci, args):
    blocks = []
    for m, display in MODELS:
        cols = {k: format_column([per_model[(m, s)][k] for s in SELECTED],
                                 [per_model_ci[(m, s)][k] for s in SELECTED], args.decimals) for k, _ in METRICS}
        blocks.append((display, block_rows([[cols[k][i] for k, _ in METRICS] for i in range(len(SELECTED))])))
    caption = (f"\\caption{{{TASK} results per model ({n_text()} examples each). Columns as in "
               f"Table~\\ref{{tab:{LABEL}_main}}. " + ci_caption(args)
               + ". Best value per model and column in bold. Qwen3.5-9B ships no generation config, so its "
               "default decoding is greedy and the \\textit{default} and \\textit{greedy} rows are "
               "identical. GPT-OSS-20B is also one of the two judges.}")
    return two_halves_table(GROUP_HEADER + [FLAG_HEADER], blocks, "2.5pt", caption, f"tab:{LABEL}_per_model")


def significance_table(sig, args, n_tests):
    header = ["& & & & \\multicolumn{%d}{c}{$\\Delta$ Grounding (percentage points)} \\\\" % len(METRICS),
              "\\cmidrule(lr){5-%d}" % N_COLS, FLAG_HEADER]
    blocks = []
    for block, results in sig.items():
        rows = []
        for comp in COMPARISONS:
            cells = []
            for k, _ in METRICS:
                diff, lo, hi, _, p_holm = results[comp][k]
                s = signed(diff, args.decimals)
                if p_holm < SIG_LEVEL:
                    s = f"\\textbf{{{s}}}"
                cells.append(s + f"\\ci{{{signed(lo, args.decimals)}}}{{{signed(hi, args.decimals)}}}")
            rows.append(" & ".join(flags_cells(comp[0]) + cells) + " \\\\")
        blocks.append((block, rows))
    caption = (f"\\caption{{Paired bootstrap comparison on {TASK}. $\\Delta$: difference in percentage "
               "points between the configuration and plain decoding with the same decoding (no "
               "\\textsc{Egd}, no \\textsc{Gui}, same Decoding), measured on the same examples. "
               f"Super- and subscripts: {args.ci_level:g}\\% paired bootstrap confidence interval of the "
               f"difference ({args.n_boot_sig:,} resamples of the examples; for the average, the same "
               "examples are resampled for all models)".replace(",", "{,}")
               + ". Bold: significant at $p<0.05$ after Holm--Bonferroni correction over all "
               f"{n_tests} tests in the table. Columns as in Table~\\ref{{tab:{LABEL}_main}}.}}")
    return two_halves_table(header, blocks, "1.5pt", caption, f"tab:{LABEL}_significance")


def prompt_only_table(avg, avg_ci, per_model, per_model_ci, results, p_holm, args, n_tests):
    """Prompt-only ablation: grounding (both judges) of configurations 2, 17, 8, 9 and the paired differences
    17-2 (prompt), 8-17 and 9-17 (constraint, same prompt), per model and averaged."""
    k = "grounding"
    d = args.decimals
    value_cols = len(PROMPT_ONLY)
    lines = [HEADER, "\\begin{table*}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{l" + "r" * (value_cols + len(PROMPT_COMPARISONS)) + "}", "\\toprule",
             "& \\multicolumn{%d}{c}{Grounding (both judges)} & \\multicolumn{%d}{c}{$\\Delta$ (percentage points)} \\\\"
             % (value_cols, len(PROMPT_COMPARISONS)),
             "\\cmidrule(lr){2-%d}\\cmidrule(lr){%d-%d}" % (value_cols + 1, value_cols + 2,
                                                            value_cols + 1 + len(PROMPT_COMPARISONS)),
             "Model & Plain (2) & Tagged prompt (17) & \\textsc{Egd} (8) & \\textsc{Egd}+\\textsc{Fix} (9) & "
             "17$-$2 & 8$-$17 & 9$-$17 \\\\", "\\midrule"]
    blocks = [("Average", None)] + [(display, m) for m, display in MODELS]
    for b, m in blocks:
        vals = [avg[s][k] if m is None else per_model[(m, s)][k] for s in PROMPT_ONLY]
        cis = [avg_ci[s][k] if m is None else per_model_ci[(m, s)][k] for s in PROMPT_ONLY]
        cells = format_column(vals, cis, d)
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
               "held identical. Grounding as in Table~\\ref{tab:" + LABEL + "_main} (both judges); best value per row "
               "in bold. " + ci_caption(args) + "; $\\Delta$: paired bootstrap "
               f"({args.n_boot_sig:,} resamples)".replace(",", "{,}")
               + f", bold if significant at $p<0.05$ after Holm--Bonferroni correction over {n_tests} tests (the three "
               "differences, average and six models, both judges and each judge alone; see "
               "\\texttt{prompt\\_only\\_significance.csv}).}")
    lines += ["\\bottomrule", "\\end{tabular}", caption, f"\\label{{tab:{LABEL}_prompt_only}}", "\\end{table*}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ main
def main():
    global N_EXAMPLES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_boot", type=int, default=10_000)
    ap.add_argument("--n_boot_sig", type=int, default=1_000_000)
    ap.add_argument("--ci_level", type=float, default=95.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--decimals", type=int, default=1)
    args = ap.parse_args()
    q_lo, q_hi = (100 - args.ci_level) / 2, 100 - (100 - args.ci_level) / 2

    scores, N_EXAMPLES = score_runs()
    log(f"{len(scores)} runs, {N_EXAMPLES} examples each")
    cross_check(scores)

    all_metrics = [k for k, _ in METRICS] + EXTRA_METRICS
    per_model = {key: {k: point(sc[k]) for k in all_metrics} for key, sc in scores.items()}
    avg = {s: {k: float(np.mean([per_model[(m, s)][k] for m, _ in MODELS])) for k in all_metrics}
           for s in SELECTED + [C17]}

    # CIs (10k resamples, shared by all runs: the average resamples the same examples for all models)
    W = next(weight_chunks(N_EXAMPLES, args.n_boot, args.seed, chunk=args.n_boot))
    reps = {(key, k): stat(W, sc[k]) for key, sc in scores.items() for k in all_metrics}
    ci = lambda x: (float(np.percentile(x, q_lo)), float(np.percentile(x, q_hi)))
    per_model_ci = {key: {k: ci(reps[(key, k)]) for k in all_metrics} for key in scores}
    avg_ci = {s: {k: ci(np.mean([reps[((m, s), k)] for m, _ in MODELS], axis=0)) for k in all_metrics}
              for s in SELECTED + [C17]}
    del W, reps

    # paired tests (1M resamples, chunked; all tests share the resamples)
    blocks = [("Average", None)] + [(display, m) for m, display in MODELS]
    tests = [(b, comp, k) for b, _ in blocks for comp in COMPARISONS for k, _ in METRICS]
    all_comps = COMPARISONS + EXTRA_COMPARISONS + PROMPT_COMPARISONS
    diffs = {(b, comp, k): [] for b, _ in blocks for comp in all_comps for k, _ in METRICS}
    for Wc in weight_chunks(N_EXAMPLES, args.n_boot_sig, args.seed + 1):
        cache = {}
        for (m, s) in scores:
            for k, _ in METRICS:
                cache[((m, s), k)] = stat(Wc, scores[(m, s)][k])
        for b, m in blocks:
            for comp in all_comps:
                for k, _ in METRICS:
                    if m is None:
                        d = np.mean([cache[((mm, comp[0]), k)] - cache[((mm, comp[1]), k)] for mm, _ in MODELS], axis=0)
                    else:
                        d = cache[((m, comp[0]), k)] - cache[((m, comp[1]), k)]
                    diffs[(b, comp, k)].append(d.astype(np.float32))
    results = {}
    for b, m in blocks:
        for comp in all_comps:
            for k, _ in METRICS:
                d = np.concatenate(diffs[(b, comp, k)])
                if m is None:
                    point_diff = avg[comp[0]][k] - avg[comp[1]][k]
                else:
                    point_diff = per_model[(m, comp[0])][k] - per_model[(m, comp[1])][k]
                lo, hi = ci(d)
                p = min(1.0, 2.0 * min((d <= 1e-6).mean(), (d >= -1e-6).mean()))
                results[(b, comp, k)] = [point_diff, lo, hi, float(p)]
    del diffs
    p_holm = holm([results[t][3] for t in tests])
    for t, ph in zip(tests, p_holm):
        results[t].append(ph)
    sig = {b: {comp: {k: tuple(results[(b, comp, k)]) for k, _ in METRICS} for comp in COMPARISONS} for b, _ in blocks}
    # prompt-only ablation: its own Holm family (kept apart, so the paper's p_holm values do not change)
    prompt_tests = [(b, comp, k) for b, _ in blocks for comp in PROMPT_COMPARISONS for k, _ in METRICS]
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
                w.writerow([display, label(s)] + [f"{v:.4f}" for k in all_metrics
                                                  for v in (per_model[(m, s)][k], *per_model_ci[(m, s)][k])])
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
                for k, _ in METRICS:
                    w.writerow([b, label(comp[0]), label(comp[1]), k] + [f"{v:.8g}" for v in results[(b, comp, k)]])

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
        w = csv.writer(fh)
        w.writerow(["block", "config", "reference", "metric", "diff", "ci_low", "ci_high", "p", "p_holm", "significant"])
        for t in prompt_tests:
            b, comp, k = t
            r = results[t][:4] + [prompt_p_holm[t]]
            w.writerow([b, label(comp[0]), label(comp[1]), k] + [f"{v:.8g}" for v in r] + [r[4] < SIG_LEVEL])

    log("\nAverage over models (Both / GPT-OSS / Gemma | quality):")
    for s in SELECTED:
        log(f"  cfg {label(s):>2}: " + " / ".join(f"{avg[s][k]:5.1f}" for k, _ in METRICS) + f" | {avg[s]['quality']:5.1f}")
    log("\nAverage, paired vs plain (Holm over %d tests):" % len(tests))
    for comp in COMPARISONS:
        log(f"  {label(comp[0])} vs {label(comp[1])}: " + "  ".join(
            f"{k}: {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}] p_holm={r[4]:.3g}"
            for k, _ in METRICS for r in [sig['Average'][comp][k]]))
    log(f"  cfg 17: " + " / ".join(f"{avg[C17][k]:5.1f}" for k, _ in METRICS) + f" | {avg[C17]['quality']:5.1f}"
        + "   (prompt-only ablation, not in the paper tables)")
    log("\nPrompt-only ablation (Average; Holm over its own %d tests):" % len(prompt_tests))
    for comp in PROMPT_COMPARISONS:
        log(f"  {label(comp[0])} vs {label(comp[1])}: " + "  ".join(
            f"{k}: {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}] p_holm={prompt_p_holm[('Average', comp, k)]:.3g}"
            for k, _ in METRICS for r in [results[('Average', comp, k)]]))
    log("\nGuidance vs our method, fix vs no fix (Average; single tests, uncorrected):")
    for comp in EXTRA_COMPARISONS:
        log(f"  {label(comp[0])} vs {label(comp[1])}: " + "  ".join(
            f"{k}: {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}] p={r[3]:.3g}" for k, _ in METRICS for r in [results[('Average', comp, k)]]))


if __name__ == "__main__":
    main()
