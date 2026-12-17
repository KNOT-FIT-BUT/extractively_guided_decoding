#!/usr/bin/env python3
"""
Build the LegalBench (definition extraction) result tables for the paper directly from
the raw outputs. Adapted from experiments/tasks/squad/analyze/make_tables.py; the
method is the same.

  * Metrics (EM, normalised EM, is-substring) are recomputed from the
    per-example ``output.jsonl`` files (prediction / answers / context) with a
    local re-implementation of the metric definitions.
  * The recomputed values are compared against (a) the per-example flags stored
    in each record and (b) the aggregated ``../evaluation_*/*.csv`` files written
    by ``../run.py``. Any disagreement is reported on stderr.
  * If a configuration has no ``output.jsonl`` (but has a CSV row), the CSV
    value is used as a fall-back and this is reported as well.

Outputs (written to --out_dir, default: this directory):
  * table_main.tex                 - one-column table, metrics averaged over the models
  * table_main_without_qwen35.tex  - only if EXCLUDED_FROM_SUBSET_AVERAGE is not empty
  * table_appendix.tex             - the same table broken down per model
  * table_significance.tex         - paired bootstrap differences, Holm-corrected
  * results.csv                    - all per-model / per-configuration numbers
  * significance.csv               - every paired comparison with raw and Holm p-values

Usage:
    ./make_tables.py [--results_dir ../results] [--out_dir .]
"""
import argparse
import csv
import json
import re
import string
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from decimal import ROUND_HALF_UP, Decimal

TASK_DIR = Path(__file__).resolve().parent.parent
TASK = "LegalBench"          # name used in captions
LABEL = "legalbench"         # prefix of the LaTeX labels: tab:<LABEL>_main, ...
N_EXAMPLES = None            # set in main() from the data

# (directory name in results/, display name in the paper) - in paper order.
MODELS = [
    ("Qwen_Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
    ("meta-llama_Llama-3.2-3B-Instruct", "Llama-3.2-3B"),
    ("Qwen_Qwen3.5-9B", "Qwen3.5-9B"),
    ("openai_gpt-oss-20b", "GPT-OSS-20B"),
    ("allenai_Olmo-3.1-32B-Instruct", "Olmo-3.1-32B-Instruct"),
    ("meta-llama_Llama-3.3-70B-Instruct", "Llama-3.3-70B"),
]

CONFIG_KEYS = ["ext_dec", "disable_sampling", "fix_misalignment",
               "case_insensitive", "case_fold", "speculate_limit", "few_shot",
               "guidance"]
DEFAULT_CONFIG = {"ext_dec": False, "disable_sampling": False,
                  "fix_misalignment": False, "case_insensitive": False,
                  "case_fold": False, "speculate_limit": 0, "few_shot": 0,
                  "guidance": False}

# Configurations shown in the tables, in row order = configuration number in
# run.py's CONFIGURATIONS grid (comment): (ext_dec, disable_sampling,
# fix_misalignment, guidance); everything else (case folding, case
# insensitivity, speculation, few-shot) is off.
SELECTED = [
    (False, False, False, False),  # 0
    (False, True, False, False),   # 2
    (True, False, False, False),   # 4
    (True, False, True, False),    # 5
    (True, True, False, False),    # 8
    (True, True, True, False),     # 9
    (False, False, False, True),   # 16
]
# Row indices before which a \midrule is inserted (groups: plain decoding,
# extractively guided decoding, guidance baseline).
GROUP_BREAKS = {2, 6}

# Paired significance tests: (configuration, reference). Every method is
# compared with plain decoding that uses the same *effective* decoding. The
# guidance baseline always decodes greedily (guidance's lark() runs at
# temperature 0; --disable_sampling is never reached on that code path), so
# its reference is plain greedy decoding.
PLAIN, PLAIN_GREEDY = (False, False, False, False), (False, True, False, False)
COMPARISONS = [
    ((True, False, False, False), PLAIN),         # 4 vs 0
    ((True, False, True, False), PLAIN),          # 5 vs 0
    ((True, True, False, False), PLAIN_GREEDY),   # 8 vs 2
    ((True, True, True, False), PLAIN_GREEDY),    # 9 vs 2
    ((False, False, False, True), PLAIN_GREEDY),  # 16 vs 2
]
SIG_LEVEL = 0.05

# Models left out of the additional average table (table_main_without_qwen35.tex),
# by display name. Empty = no such table. On SQuAD, Qwen3.5-9B is excluded because its
# guidance result is anomalous; on LegalBench it is not anomalous (see README).
EXCLUDED_FROM_SUBSET_AVERAGE = []

METRICS = [("em", "EM"), ("em_norm", "EM\\textsubscript{norm}"),
           ("is_substring", "Sub.")]


def log(*args):
    print(*args, file=sys.stderr)


# --------------------------------------------------------------------------
# Metrics (re-implemented after extractivelyguidedgeneration/experiments/legalbench).
# Note: LegalBench's "normalised" exact match only case-folds (unlike SQuAD's
# normalisation, despite the docstring of its normalize_answer).
# --------------------------------------------------------------------------
_PUNCT = frozenset(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def legalbench_normalize(text):
    return text.casefold()


def is_substring(prediction, context):
    # An empty prediction does not count as an extracted span.
    if not prediction:
        return False
    return unicodedata.normalize("NFC", prediction) in unicodedata.normalize("NFC", context)


def score_record(rec):
    pred = rec["prediction"] or ""
    answers = rec["answers"]
    norm_pred = legalbench_normalize(pred)
    return {
        "em": any(pred == a for a in answers),
        "em_norm": any(norm_pred == legalbench_normalize(a) for a in answers),
        "is_substring": is_substring(pred, rec["text"]),
    }


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def parse_value(v):
    if v in ("True", "False"):
        return v == "True"
    return int(v)


def config_from_path(path, model_dir):
    """Derive the configuration from results/<model>/key_value/.../output.jsonl"""
    cfg = dict(DEFAULT_CONFIG)
    for part in path.parent.relative_to(model_dir).parts:
        key, _, value = part.rpartition("_")
        if key not in CONFIG_KEYS:
            raise ValueError(f"Unexpected path component {part!r} in {path}")
        cfg[key] = parse_value(value)
    return tuple(cfg[k] for k in CONFIG_KEYS)


def load_jsonl_results(results_dir, model_dir_name, check_flags):
    """Return {config tuple: {"metrics": {...}, "n": int, "questions": [...]}}."""
    model_dir = results_dir / model_dir_name
    out = {}
    for path in sorted(model_dir.rglob("output.jsonl")):
        cfg = config_from_path(path, model_dir)
        per_example = defaultdict(list)
        questions = []
        flag_mismatch = defaultdict(int)
        with open(path) as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    log(f"[WARN] {path}:{line_no}: invalid JSON line, skipped")
                    continue
                s = score_record(rec)
                for k, v in s.items():
                    per_example[k].append(v)
                    if check_flags:
                        stored_key = {"em": "is_correct", "em_norm": "is_correct_norm"}.get(k, k)
                        if stored_key in rec and bool(rec[stored_key]) != v:
                            flag_mismatch[k] += 1
                questions.append((rec["text"].casefold(), tuple(a.casefold() for a in rec["answers"])))
        n = len(questions)
        for k, c in flag_mismatch.items():
            log(f"[MISMATCH] {model_dir_name} {fmt_cfg(cfg)}: recomputed {k} "
                f"disagrees with stored flag in {c}/{n} records")
        if cfg in out:
            raise RuntimeError(f"Duplicate outputs for {model_dir_name} {fmt_cfg(cfg)}")
        vectors = {k: np.asarray(per_example[k], dtype=np.float64) for k, _ in METRICS}
        out[cfg] = {
            "metrics": {k: 100.0 * vectors[k].mean() for k, _ in METRICS} if n else None,
            "vectors": vectors,
            "n": n,
            "questions": questions,
            "source": "jsonl",
            "path": path,
        }
    return out


def load_csv_results(task_dir):
    """Return {(model_dir_name, config tuple): {metric: value}} from evaluation_*/*.csv."""
    out = {}
    for path in sorted(task_dir.glob("evaluation_*/*.csv")):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if not row.get("model"):
                    continue
                cfg = dict(DEFAULT_CONFIG)
                for k in CONFIG_KEYS:
                    if row.get(k) not in (None, ""):
                        cfg[k] = parse_value(row[k])
                key = (row["model"].replace("/", "_"), tuple(cfg[k] for k in CONFIG_KEYS))
                try:
                    out[key] = {k: float(row[k]) for k, _ in METRICS}
                except (ValueError, TypeError):
                    log(f"[WARN] {path}: non-numeric metrics for {key}, ignored")
    return out


def fmt_cfg(cfg):
    return ",".join(f"{k}={v}" for k, v in zip(CONFIG_KEYS, cfg)
                    if v != DEFAULT_CONFIG[k]) or "baseline"


def selected_to_full(sel):
    ext_dec, disable_sampling, fix_misalignment, guidance = sel
    cfg = dict(DEFAULT_CONFIG, ext_dec=ext_dec, disable_sampling=disable_sampling,
               fix_misalignment=fix_misalignment, guidance=guidance)
    return tuple(cfg[k] for k in CONFIG_KEYS)


# --------------------------------------------------------------------------
# Bootstrap confidence intervals
# --------------------------------------------------------------------------
class Bootstrap:
    """Percentile bootstrap over questions.

    One fixed set of resampling indices is shared by all runs, so all runs are
    resampled in the same (paired) way and the results are reproducible.
    """

    def __init__(self, n, n_boot, level, seed, n_boot_sig=1_000_000):
        self.n = n
        self.seed = seed
        self.n_boot_sig = n_boot_sig
        self.idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
        alpha = (100.0 - level) / 2
        self.q = (alpha, 100.0 - alpha)

    def ci(self, per_question):
        """CI (in %) of the mean of a per-question score vector of length n."""
        if per_question is None or len(per_question) != self.n:
            return None
        means = per_question[self.idx].mean(axis=1) * 100.0
        lo, hi = np.percentile(means, self.q)
        return float(lo), float(hi)

    def paired(self, a, b):
        """Paired bootstrap of mean(a - b) for per-question vectors of the same questions.

        Returns (difference in %, CI lower, CI upper, two-sided p-value). Both
        runs are evaluated on the same resampled questions; the p-value is
        2 * min(P(diff* <= 0), P(diff* >= 0)), i.e. it is < 1 - level/100
        exactly when the CI excludes 0.
        """
        # Holm multiplies small p-values by up to the number of tests, so the
        # p-values need many more resamples than the CIs. The per-question
        # difference takes only a few distinct values (-1/0/1 for one model,
        # multiples of 1/n_models for an average), so resampling questions is
        # exactly equivalent to drawing multinomial counts of those values,
        # which makes n_boot_sig (default 1,000,000) resamples cheap.
        d = np.round(a - b, 9)
        values, counts = np.unique(d, return_counts=True)
        rng = np.random.default_rng(self.seed + 1)
        reps = np.concatenate([
            rng.multinomial(self.n, counts / self.n, size=min(100_000, self.n_boot_sig - start)) @ values
            for start in range(0, self.n_boot_sig, 100_000)]) / self.n * 100.0
        lo, hi = np.percentile(reps, self.q)
        p = min(1.0, 2.0 * min((reps <= 1e-9).mean(), (reps >= -1e-9).mean()))
        return float(d.mean() * 100.0), float(lo), float(hi), float(p)


def holm(p_values):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


# --------------------------------------------------------------------------
# LaTeX
# --------------------------------------------------------------------------
CHECK, CROSS = "\\cmark", "\\xmark"


DEFAULT_DEC, GREEDY_DEC = "default", "greedy"


def rnd(v, decimals):
    """Round half away from zero (conventional rounding), robust to float noise.

    Per-model scores move in steps of 100/N pp (1 of N examples), so exact
    ties such as 1.65 are common; Python's round()/format would round them up or
    down depending on the binary representation.
    """
    exact = Decimal(repr(round(v, 9)))
    return float(exact.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def flags_cells(sel):
    ext_dec, greedy, fix, guidance = sel
    # Decoding column: "default" = the model's own generation config (no
    # --disable_sampling), "greedy" = --disable_sampling. The guidance baseline
    # is greedy regardless of --disable_sampling.
    decoding = GREEDY_DEC if greedy or guidance else DEFAULT_DEC
    return [CHECK if ext_dec else CROSS, decoding,
            CHECK if fix else CROSS, CHECK if guidance else CROSS]


def format_column(values, cis, decimals):
    """Format a column as value^{CI upper}_{CI lower}; bold the best value (ties all bold)."""
    rounded = [None if v is None else rnd(v, decimals) for v in values]
    present = [v for v in rounded if v is not None]
    best = max(present) if present else None
    cells = []
    for v, ci in zip(rounded, cis):
        if v is None:
            cells.append("--")
            continue
        s = f"{v:.{decimals}f}"
        if v == best:
            s = f"\\textbf{{{s}}}"
        if ci is not None:
            s += f"\\ci{{{rnd(ci[0], decimals):.{decimals}f}}}{{{rnd(ci[1], decimals):.{decimals}f}}}"
        cells.append(s)
    return cells


HEADER = r"""% Requires: \usepackage{booktabs}, \usepackage{pifont}
\providecommand{\cmark}{\ding{51}}
\providecommand{\xmark}{\ding{55}}
% \ci{lower}{upper}: bootstrap confidence interval as stacked super/subscript.
\providecommand{\ci}[2]{$^{\textrm{\tiny #2}}_{\textrm{\tiny #1}}$}
"""

COLSPEC = "cccc" + "r" * len(METRICS)
FLAG_HEADER = ("\\textsc{Egd} & Decoding & \\textsc{Fix} & \\textsc{Gui} & "
               + " & ".join(name for _, name in METRICS) + " \\\\")


def table_start(font):
    # 2.2pt (SQuAD: 2.5pt): LegalBench has more 100.0 values, which are wider.
    return ["\\begin{table}[t]", "\\centering", font,
            "\\setlength{\\tabcolsep}{2.2pt}",
            f"\\begin{{tabular}}{{{COLSPEC}}}", "\\toprule", FLAG_HEADER]


def n_text():
    return f"{N_EXAMPLES:,}".replace(",", "{,}")


def ci_caption(boot_args):
    return (f"Super- and subscripts: {boot_args.ci_level:g}\\% bootstrap confidence "
            f"interval ({boot_args.n_boot:,} resamples of the examples)".replace(",", "{,}"))


def main_table(avg, avg_ci, n_models, decimals, boot_args, label=None, caption=None):
    label = label or f"tab:{LABEL}_main"
    cols = {k: format_column([avg[sel][k] for sel in SELECTED],
                             [avg_ci[sel][k] for sel in SELECTED], decimals)
            for k, _ in METRICS}
    lines = [HEADER] + table_start("\\small") + ["\\midrule"]
    for i, sel in enumerate(SELECTED):
        if i in GROUP_BREAKS:
            lines.append("\\midrule")
        lines.append(" & ".join(flags_cells(sel) + [cols[k][i] for k, _ in METRICS]) + " \\\\")
    if caption is None:
        caption = (f"\\caption{{{TASK} results averaged over {n_models} models "
              f"(macro average of per-model scores over {n_text()} examples). "
              + ci_caption(boot_args)
              + "; the same examples are resampled for all models. "
              "\\textsc{Egd}: extractively guided decoding; Decoding: \\textit{default} "
              "uses the model's own generation configuration (sampling for all models "
              "except Qwen3.5-9B, which ships none and decodes greedily), "
              "\\textit{greedy} disables sampling; \\textsc{Fix}: tokenization misalignment "
              "fix; \\textsc{Gui}: constrained decoding baseline with the "
              "\\texttt{guidance} library (always greedy). EM\\textsubscript{norm}: "
              "case-insensitive exact match. Sub.: prediction is a substring of the "
              "context; empty predictions are not counted as substrings, which is why "
              "constrained decoding can score below 100. Best value per column in bold.}")
    lines += ["\\bottomrule", "\\end{tabular}", caption,
              f"\\label{{{label}}}", "\\end{table}", ""]
    return "\n".join(lines)


def two_halves_table(header, blocks, colsep, caption, label):
    """Full-width float (table*) with the blocks split into two tabulars side by side.

    header: list of tabular header lines (after \\toprule);
    blocks: list of (block title, list of row lines).
    """
    n_cols = 4 + len(METRICS)
    half = (len(blocks) + 1) // 2

    def tabular(part):
        lines = [f"\\begin{{tabular}}[t]{{{COLSPEC}}}", "\\toprule"] + header
        for title, rows in part:
            lines += ["\\midrule",
                      f"\\multicolumn{{{n_cols}}}{{c}}{{\\textit{{{title}}}}} \\\\",
                      "\\midrule"] + rows
        return lines + ["\\bottomrule", "\\end{tabular}"]

    return "\n".join(
        [HEADER, "\\begin{table*}[t]", "\\centering", "\\footnotesize",
         f"\\setlength{{\\tabcolsep}}{{{colsep}}}"]
        + tabular(blocks[:half]) + ["\\hfill"] + tabular(blocks[half:])
        + [caption, f"\\label{{{label}}}", "\\end{table*}", ""])


def block_rows(cells_per_row):
    """Row lines for one block; cells_per_row is aligned with SELECTED."""
    n_cols = 4 + len(METRICS)
    lines = []
    for i, (sel, cells) in enumerate(zip(SELECTED, cells_per_row)):
        if i in GROUP_BREAKS:
            lines.append("\\cmidrule(lr){1-%d}" % n_cols)
        lines.append(" & ".join(flags_cells(sel) + cells) + " \\\\")
    return lines


def appendix_table(per_model, decimals, boot_args):
    blocks = []
    for model_dir, display in MODELS:
        rows = [per_model[model_dir].get(sel) for sel in SELECTED]
        cols = {k: format_column([r[k] if r else None for r in rows],
                                 [r["ci"][k] if r else None for r in rows], decimals)
                for k, _ in METRICS}
        blocks.append((display, block_rows(
            [[cols[k][i] for k, _ in METRICS] for i in range(len(SELECTED))])))
    caption = (f"\\caption{{{TASK} results per model ({n_text()} examples each). Columns as in "
               f"Table~\\ref{{tab:{LABEL}_main}}. " + ci_caption(boot_args)
               + ". Best value per model and column in bold. Qwen3.5-9B ships no "
               "generation config, so its default decoding is greedy and the "
               "\\textit{default} and \\textit{greedy} rows are identical.}")
    return two_halves_table([FLAG_HEADER], blocks, "2.5pt", caption, f"tab:{LABEL}_per_model")


def signed(v, decimals):
    s = f"{rnd(v, decimals):+.{decimals}f}"
    return s.replace("-", "$-$") if float(s) != 0 else f"{0:.{decimals}f}"


def significance_table(sig, decimals, boot_args, n_tests):
    """sig: {block name: {(config, reference): {metric: (diff, lo, hi, p, p_holm)}}}"""
    n_cols = 4 + len(METRICS)
    header = ["& & & & \\multicolumn{%d}{c}{$\\Delta$ (percentage points)} \\\\" % len(METRICS),
              "\\cmidrule(lr){5-%d}" % n_cols, FLAG_HEADER]
    blocks = []
    for block, results in sig.items():
        rows = []
        for comp in COMPARISONS:
            cells = []
            for k, _ in METRICS:
                r = results.get(comp, {}).get(k)
                if r is None:
                    cells.append("--")
                    continue
                diff, lo, hi, _, p_holm = r
                s = signed(diff, decimals)
                if p_holm < SIG_LEVEL:
                    s = f"\\textbf{{{s}}}"
                cells.append(s + f"\\ci{{{signed(lo, decimals)}}}{{{signed(hi, decimals)}}}")
            rows.append(" & ".join(flags_cells(comp[0]) + cells) + " \\\\")
        blocks.append((block, rows))
    caption = (f"\\caption{{Paired bootstrap comparison on {TASK}. $\\Delta$: difference "
               "in percentage points between the configuration and plain decoding with "
               "the same decoding (no \\textsc{Egd}, no \\textsc{Gui}, same "
               "Decoding), measured on the same examples. "
               f"Super- and subscripts: {boot_args.ci_level:g}\\% paired bootstrap "
               f"confidence interval of the difference ({boot_args.n_boot_sig:,} resamples "
               "of the examples; for the average, the same examples are resampled for "
               "all models)".replace(",", "{,}")
               + ". Bold: significant at $p<0.05$ after Holm--Bonferroni correction "
               f"over all {n_tests} tests in the table. Columns as in "
               f"Table~\\ref{{tab:{LABEL}_main}}.}}")
    return two_halves_table(header, blocks, "1.5pt", caption, f"tab:{LABEL}_significance")


def macro_average(per_model, model_dirs, boot):
    """Macro average over the given models; only defined if every model has the config.

    Its CI resamples questions jointly for all models: the per-question score
    averaged over the models is bootstrapped (= mean of the per-model means).
    """
    avg, avg_ci = {}, {}
    for sel in SELECTED:
        rows = [per_model[m].get(sel) for m in model_dirs]
        if any(r is None for r in rows):
            avg[sel] = {k: None for k, _ in METRICS}
            avg_ci[sel] = {k: None for k, _ in METRICS}
            log(f"[WARN] {fmt_cfg(selected_to_full(sel))}: missing for some model, average omitted")
            continue
        avg[sel] = {k: mean(r[k] for r in rows) for k, _ in METRICS}
        if all(r["vectors"] for r in rows):
            avg_ci[sel] = {k: boot.ci(np.mean([r["vectors"][k] for r in rows], axis=0))
                           for k, _ in METRICS}
        else:
            avg_ci[sel] = {k: None for k, _ in METRICS}
    return avg, avg_ci


def compute_significance(per_model, boot):
    """Paired bootstrap for COMPARISONS, per model and for the model average."""
    sig = {}
    blocks = [("Average", [m for m, _ in MODELS])] + [(d, [m]) for m, d in MODELS]
    for block, model_dirs in blocks:
        sig[block] = {}
        for comp in COMPARISONS:
            rows = [(per_model[m].get(comp[0]), per_model[m].get(comp[1])) for m in model_dirs]
            if any(a is None or b is None or not a["vectors"] or not b["vectors"]
                   for a, b in rows):
                log(f"[WARN] {block} {fmt_cfg(selected_to_full(comp[0]))}: "
                    "no per-question data, comparison skipped")
                continue
            sig[block][comp] = {}
            for k, _ in METRICS:
                # Mean over models of per-question scores (= paired over questions).
                a = np.mean([r[0]["vectors"][k] for r in rows], axis=0)
                b = np.mean([r[1]["vectors"][k] for r in rows], axis=0)
                sig[block][comp][k] = boot.paired(a, b)
    # Holm-Bonferroni over every test in the table.
    keys = [(blk, comp, k) for blk in sig for comp in sig[blk] for k in sig[blk][comp]]
    adjusted = holm([sig[blk][comp][k][3] for blk, comp, k in keys])
    for (blk, comp, k), p_adj in zip(keys, adjusted):
        sig[blk][comp][k] = sig[blk][comp][k] + (p_adj,)
    return sig, len(keys)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", type=Path, default=TASK_DIR / "results")
    ap.add_argument("--out_dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--decimals", type=int, default=1)
    ap.add_argument("--csv_tolerance", type=float, default=0.051,
                    help="Max allowed |recomputed - CSV| (percentage points).")
    ap.add_argument("--n_boot", type=int, default=10000, help="Number of bootstrap resamples for CIs.")
    ap.add_argument("--n_boot_sig", type=int, default=1_000_000,
                    help="Number of bootstrap resamples for the paired significance tests.")
    ap.add_argument("--ci_level", type=float, default=95.0, help="Confidence level in %%.")
    ap.add_argument("--seed", type=int, default=42, help="Seed of the bootstrap resampling.")
    ap.add_argument("--no_flag_check", action="store_true",
                    help="Skip comparing recomputed metrics with per-record stored flags.")
    args = ap.parse_args()

    csv_results = load_csv_results(TASK_DIR)
    problems = 0
    per_model = {}
    reference_questions = None

    for model_dir, display in MODELS:
        jsonl = load_jsonl_results(args.results_dir, model_dir, not args.no_flag_check)
        per_model[model_dir] = {}
        for sel in SELECTED:
            cfg = selected_to_full(sel)
            csv_val = csv_results.get((model_dir, cfg))
            entry = jsonl.get(cfg)

            if entry is not None and entry["metrics"] is not None:
                # Sanity: the same examples, in the same order, for every run.
                # This also makes the paired bootstrap of the averages valid.
                vectors = entry["vectors"]
                if reference_questions is None:
                    reference_questions = entry["questions"]
                elif entry["questions"] != reference_questions:
                    log(f"[MISMATCH] {display} {fmt_cfg(cfg)}: question set/order differs "
                        f"from the reference run (n={entry['n']} vs {len(reference_questions)})")
                    problems += 1
                    vectors = None  # no CI for runs that cannot be paired
                metrics = entry["metrics"]
                if csv_val is not None:
                    for k, _ in METRICS:
                        if abs(metrics[k] - csv_val[k]) > args.csv_tolerance:
                            log(f"[MISMATCH] {display} {fmt_cfg(cfg)} {k}: "
                                f"recomputed {metrics[k]:.2f} vs CSV {csv_val[k]:.2f}")
                            problems += 1
                else:
                    log(f"[INFO] {display} {fmt_cfg(cfg)}: no CSV row to cross-check")
                per_model[model_dir][sel] = dict(metrics, n=entry["n"], source="jsonl",
                                                 vectors=vectors)
            elif csv_val is not None:
                log(f"[WARN] {display} {fmt_cfg(cfg)}: no output.jsonl, using CSV values "
                    "(not independently verified, no confidence interval)")
                per_model[model_dir][sel] = dict(csv_val, n=None, source="csv", vectors=None)
            else:
                log(f"[MISSING] {display} {fmt_cfg(cfg)}: no results at all")
                problems += 1

    if reference_questions is None:
        log("No output.jsonl found.")
        return 1
    global N_EXAMPLES
    N_EXAMPLES = len(reference_questions)
    boot = Bootstrap(len(reference_questions), args.n_boot, args.ci_level, args.seed, args.n_boot_sig)

    for model_dir, _ in MODELS:
        for r in per_model[model_dir].values():
            r["ci"] = {k: boot.ci(r["vectors"][k]) if r["vectors"] else None
                       for k, _ in METRICS}

    avg, avg_ci = macro_average(per_model, [m for m, _ in MODELS], boot)
    sub_models = [m for m, d in MODELS if d not in EXCLUDED_FROM_SUBSET_AVERAGE]
    if EXCLUDED_FROM_SUBSET_AVERAGE:
        avg_sub, avg_sub_ci = macro_average(per_model, sub_models, boot)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "table_main.tex").write_text(
        main_table(avg, avg_ci, len(MODELS), args.decimals, args))
    excluded = ", ".join(EXCLUDED_FROM_SUBSET_AVERAGE)
    averages = [("Average over all models", "AVERAGE", avg, avg_ci)]
    if EXCLUDED_FROM_SUBSET_AVERAGE:
        averages.append((f"Average without {excluded}",
                         "AVERAGE_WITHOUT_" + "_".join(EXCLUDED_FROM_SUBSET_AVERAGE), avg_sub, avg_sub_ci))
        (args.out_dir / "table_main_without_qwen35.tex").write_text(main_table(
            avg_sub, avg_sub_ci, len(sub_models), args.decimals, args,
            label=f"tab:{LABEL}_main_without_qwen35",
            caption=(f"\\caption{{{TASK} results averaged over the {len(sub_models)} models other "
                     f"than {excluded}, whose \\textsc{{Gui}} result is anomalous "
                     f"(see Table~\\ref{{tab:{LABEL}_per_model}}); otherwise as in "
                     f"Table~\\ref{{tab:{LABEL}_main}}. " + ci_caption(args)
                     + "; the same examples are resampled for all models. "
                     "Best value per column in bold.}")))
    (args.out_dir / "table_appendix.tex").write_text(
        appendix_table(per_model, args.decimals, args))

    sig, n_tests = compute_significance(per_model, boot)
    (args.out_dir / "table_significance.tex").write_text(
        significance_table(sig, args.decimals, args, n_tests))
    with open(args.out_dir / "significance.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "config", "reference", "metric", "diff", "ci_low", "ci_high",
                    "p", "p_holm", "significant"])
        for blk, results in sig.items():
            for (cfg, ref), per_metric in results.items():
                for k, (diff, lo, hi, p, p_holm) in per_metric.items():
                    w.writerow([blk, fmt_cfg(selected_to_full(cfg)), fmt_cfg(selected_to_full(ref)),
                                k, f"{diff:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{p:.8g}",
                                f"{p_holm:.8g}", p_holm < SIG_LEVEL])

    def ci_fields(ci):
        return [f"{ci[k][0]:.4f}" if ci[k] else "" for k, _ in METRICS] + \
               [f"{ci[k][1]:.4f}" if ci[k] else "" for k, _ in METRICS]

    with open(args.out_dir / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "ext_dec", "disable_sampling", "fix_misalignment", "guidance"]
                   + [k for k, _ in METRICS]
                   + [f"{k}_ci_low" for k, _ in METRICS] + [f"{k}_ci_high" for k, _ in METRICS]
                   + ["n", "source"])
        for model_dir, display in MODELS:
            for sel in SELECTED:
                r = per_model[model_dir].get(sel)
                if r:
                    w.writerow([display, *sel] + [f"{r[k]:.4f}" for k, _ in METRICS]
                               + ci_fields(r["ci"]) + [r["n"], r["source"]])
        for _, name, a, a_ci in averages:
            for sel in SELECTED:
                if a[sel]["em"] is not None:
                    w.writerow([name, *sel] + [f"{a[sel][k]:.4f}" for k, _ in METRICS]
                               + ci_fields(a_ci[sel]) + ["", ""])

    # Human-readable summary on stdout.
    for title, _, a, a_ci in averages:
        print(f"\n{title}")
        print(f"{'config':<55}" + "".join(f"{k:>22}" for k, _ in METRICS))
        for sel in SELECTED:
            name = fmt_cfg(selected_to_full(sel))
            cells = []
            for k, _ in METRICS:
                v, ci = a[sel][k], a_ci[sel][k]
                cell = "--" if v is None else f"{v:.2f}" + (f" [{ci[0]:.1f},{ci[1]:.1f}]" if ci else "")
                cells.append(f"{cell:>22}")
            print(f"{name:<55}" + "".join(cells))
    written = ["table_main.tex"] + (["table_main_without_qwen35.tex"] if EXCLUDED_FROM_SUBSET_AVERAGE else []) \
        + ["table_appendix.tex", "table_significance.tex", "results.csv", "significance.csv"]
    print(f"\nWrote {', '.join(written)} to {args.out_dir}")
    print(f"Sanity problems: {problems}" + (" (see stderr)" if problems else ""))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
