#!/usr/bin/env python3
"""
Build the UniversalNER result tables for the paper directly from the raw outputs.

Same template as ../../squad/analyze/make_tables.py (configurations, columns, styling,
bootstrap CIs, paired significance tests with Holm-Bonferroni, rounding); see its
README for the method. UniversalNER specifics:

  * Metrics are CORPUS-level, as in extractivelyguidedgeneration/experiments/universalner:
    entity-level micro precision / recall / F1 (seqeval, default mode) and the share of
    predicted entities that are substrings of the sentence ("Sub."). They are computed
    from per-sentence counts (true positives, predicted entities, gold entities,
    substring entities, parsed entities), so a bootstrap resample recomputes the ratios
    from resampled sums. This is the standard index bootstrap, implemented as
    resampling weights x per-sentence counts (one matrix product for all statistics).
  * The prediction -> BIO conversion is re-implemented and needs the dataset's word
    tokens; they are read from the cached Hugging Face dataset (Arrow files) and matched
    to the records by (language, text).
  * Per-language analysis: F1 per language (greedy decoding, averaged over models) with
    paired bootstrap differences, resampling within each language.

Inputs: ../results/<model>/.../output.jsonl and ../evaluation_*/*.csv written by
../run.py, and the cached dataset in ~/.cache/huggingface/datasets/mdocekal___universal_ner.

Outputs (written to --out_dir, default: this directory):
  table_main.tex, table_appendix.tex, table_significance.tex, table_languages.tex,
  results.csv, significance.csv, languages.csv

Usage:
    python make_tables.py [--out_dir .]
"""
import argparse
import csv
import glob
import json
import os
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

TASK_DIR = Path(__file__).resolve().parent.parent
TASK = "UniversalNER"
LABEL = "universalner"
DATASET_CACHE = Path.home() / ".cache/huggingface/datasets/mdocekal___universal_ner"

MODELS = [
    ("Qwen_Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
    ("meta-llama_Llama-3.2-3B-Instruct", "Llama-3.2-3B"),
    ("Qwen_Qwen3.5-9B", "Qwen3.5-9B"),
    ("openai_gpt-oss-20b", "GPT-OSS-20B"),
    ("allenai_Olmo-3.1-32B-Instruct", "Olmo-3.1-32B-Instruct"),
    ("meta-llama_Llama-3.3-70B-Instruct", "Llama-3.3-70B"),
]
LANGUAGES = {"en": "English", "sv": "Swedish", "pt": "Portuguese", "zh": "Chinese",
             "hr": "Croatian", "sk": "Slovak", "de": "German", "ru": "Russian",
             "da": "Danish", "sr": "Serbian", "tl": "Tagalog", "ceb": "Cebuano"}

# (ext_dec, disable_sampling, fix_misalignment, guidance), rows in run.py config order
SELECTED = [
    (False, False, False, False),  # 0
    (False, True, False, False),   # 2
    (True, False, False, False),   # 4
    (True, False, True, False),    # 5
    (True, True, False, False),    # 8
    (True, True, True, False),     # 9
    (False, False, False, True),   # 16
]
GROUP_BREAKS = {2, 6}
PLAIN, PLAIN_GREEDY = SELECTED[0], SELECTED[1]
COMPARISONS = [  # guidance is always greedy -> compared with plain greedy decoding
    (SELECTED[2], PLAIN), (SELECTED[3], PLAIN),
    (SELECTED[4], PLAIN_GREEDY), (SELECTED[5], PLAIN_GREEDY),
    (SELECTED[6], PLAIN_GREEDY),
]
# per-language analysis (greedy decoding)
# (column key, header, configuration, metric); grouped by metric in the table
LANG_CONFIGS = [("f1_plain", "Plain", SELECTED[1], "f1"), ("f1_nofix", "w/o fix", SELECTED[4], "f1"),
                ("f1_fix", "w/ fix", SELECTED[5], "f1"), ("f1_gui", "Gui", SELECTED[6], "f1"),
                ("f1s_plain", "Plain", SELECTED[1], "f1_strict"), ("f1s_fix", "w/ fix", SELECTED[5], "f1_strict"),
                ("f1s_gui", "Gui", SELECTED[6], "f1_strict")]
LANG_GROUPS = [("F1", "f1"), ("F1\\textsubscript{strict}", "f1_strict")]
# (key, header, configuration, reference, metric)
LANG_DELTAS = [("ours", "Ours", SELECTED[5], SELECTED[1], "f1"),
               ("ours_strict", "Ours\\textsubscript{strict}", SELECTED[5], SELECTED[1], "f1_strict")]
SIG_LEVEL = 0.05

ALL_METRICS = [("precision", "P"), ("recall", "R"), ("f1", "F1"), ("precision_strict", "P\\textsubscript{strict}"),
               ("f1_strict", "F1\\textsubscript{strict}"), ("sub", "Sub.")]
MAIN_METRICS = [("f1", "F1"), ("f1_strict", "F1\\textsubscript{strict}"), ("sub", "Sub.")]
# per (model, config); "ngold" per model. nunpl: distinct (type, text) predicted entities per sentence
# that cannot be placed in the sentence (empty name or not a substring); standard scoring drops them.
COUNTS = ["tp", "npred", "nsub", "nents", "nunpl"]
N_EXAMPLES = None


def log(*a):
    print(*a, file=sys.stderr)


# ------------------------------------------------------------------ metric re-implementation
def parse_entities(prediction):
    """(type, text) records of the 'TYPE,entity' output format (package semantics:
    unknown types and lines without a comma are skipped; empty entity texts are kept)."""
    out = []
    for line in (prediction or "").splitlines():
        if not line.strip() or "," not in line:
            continue
        etype, etext = line.split(",", 1)
        etype = etype.strip().upper()
        if etype in ("PER", "ORG", "LOC"):
            out.append((etype, etext.strip()))
    return out


def token_offsets(text, tokens):
    """Start offset of each word token, searched left to right (-1 if not found)."""
    offs, cur = [], 0
    for t in tokens:
        i = text.find(t, cur)
        offs.append(i)
        if i != -1:
            cur = i + len(t)
    return offs


def to_bio(entities, text, offs):
    """Tag every occurrence of every predicted entity; earlier tags are not overwritten."""
    tags = ["O"] * len(offs)
    for etype, etext in entities:
        if not etext:
            continue
        s = text.find(etext)
        while s != -1:
            e = s + len(etext)
            first = True
            for i, ts in enumerate(offs):
                te = offs[i + 1] if i < len(offs) - 1 else len(text)
                if ts >= e:
                    break
                if not (e <= ts or s >= te):
                    if tags[i] != "O":
                        break
                    tags[i] = ("B-" if first else "I-") + etype
                    first = False
            s = text.find(etext, e)
    return tags


def chunks(tags):
    """Entity spans (type, start, end) with conlleval/seqeval default (lenient IOB) rules."""
    out, start, prev_tag, prev_type = [], None, "O", ""
    for i, t in enumerate(list(tags) + ["O"]):
        tag, typ = (t[0], t[2:]) if t != "O" else ("O", "")
        end = (prev_tag in "BI" and (tag in "BO" or (tag == "I" and typ != prev_type)))
        if end and start is not None:
            out.append((prev_type, start, i - 1))
            start = None
        if tag == "B" or (tag == "I" and (prev_tag == "O" or typ != prev_type)):
            start = i
        prev_tag, prev_type = tag, typ
    return out


def sentence_counts(rec, tokens):
    ents = parse_entities(rec["prediction"])
    bio = to_bio(ents, rec["text"], token_offsets(rec["text"], tokens))
    pred, gold = set(chunks(bio)), set(chunks(rec["reference"]))
    return {"tp": len(pred & gold), "npred": len(pred), "ngold": len(gold),
            # Paper metric: an empty entity name is not a substring (same rule as safe_in in
            # the QA tasks). The package counts it ('' in text is True); kept for cross-checks.
            "nsub": sum(bool(et) and et in rec["text"] for _, et in ents), "nents": len(ents),
            "nsub_pkg": sum(et in rec["text"] for _, et in ents),
            # distinct per sentence: standard scoring also collapses repeated entities into one
            # span, and counting every repeat would let repetition loops dominate the metric
            "nunpl": len({(t, et) for t, et in ents if not (et and et in rec["text"])}),
            "correct": sum(a == b for a, b in zip(bio, rec["reference"])), "ntok": len(bio),
            "bio": bio}


def ratios(tp, npred, ngold, nsub, nents, nunpl):
    """Corpus metrics in % from (possibly resampled) sums; works on arrays.

    Strict variants count every predicted entity that cannot be placed in the sentence
    (nunpl) as an additional false positive; standard seqeval scoring drops them."""
    with np.errstate(divide="ignore", invalid="ignore"):
        safe = lambda num, den: np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
        p, r = safe(tp, npred), safe(tp, ngold)
        f = safe(2 * tp, npred + ngold)
        ps, fs = safe(tp, npred + nunpl), safe(2 * tp, npred + nunpl + ngold)
        s = safe(nsub, nents)
    return {"precision": 100 * p, "recall": 100 * r, "f1": 100 * f,
            "precision_strict": 100 * ps, "f1_strict": 100 * fs, "sub": 100 * s}


# ------------------------------------------------------------------ loading
def load_tokens():
    import pyarrow as pa
    tok = {}
    for f in sorted(glob.glob(str(DATASET_CACHE / "*/*/*/*-test*.arrow"))):
        cfg = Path(f).parts[-4]
        try:
            table = pa.ipc.open_stream(f).read_all()
        except Exception:
            table = pa.ipc.open_file(f).read_all()
        d = table.to_pydict()
        for text, toks, tags in zip(d["text"], d["tokens"], d["ner_tags_str"]):
            tok.setdefault((cfg.split("_")[0], text), set()).add((tuple(toks), tuple(tags)))
    return tok


def output_path(mdir, sel):
    e, d, f, g = sel
    p = (TASK_DIR / "results" / mdir / f"ext_dec_{e}" / f"disable_sampling_{d}" / f"fix_misalignment_{f}"
         / "case_insensitive_False" / "case_fold_False" / "speculate_limit_0" / "few_shot_0")
    if g:
        return p / "guidance_True" / "output.jsonl"
    q = p / "guidance_False" / "output.jsonl"
    return q if q.exists() else p / "output.jsonl"


def load_jsonl(path):
    out = []
    for line in open(path):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                log(f"[WARN] {path}: invalid JSON line skipped")
    return out


def load_csv(model_name, sel):
    """Corpus metrics (in %) from evaluation_*/<n>.csv for this model and configuration."""
    e, d, f, g = sel
    for path in sorted(TASK_DIR.glob("evaluation_*/*.csv")):
        for row in csv.DictReader(open(path)):
            if row.get("model") != model_name:
                continue
            if (row["ext_dec"], row["disable_sampling"], row["fix_misalignment"]) != (str(e), str(d), str(f)):
                continue
            if row["case_insensitive"] != "False" or row["case_fold"] != "False" or row["speculate_limit"] != "0" \
                    or row["few_shot"] != "0" or row.get("guidance", "False") != str(g):
                continue
            try:
                return {k: 100 * float(row[k]) for k in ("precision", "recall", "f1", "accuracy", "is_substring")}
            except ValueError:
                return None
    return None


# ------------------------------------------------------------------ bootstrap
def weights(rng, n, size):
    """Standard bootstrap: draw n indices with replacement per resample -> count weights."""
    idx = rng.integers(0, n, size=(size, n))
    w = np.bincount((idx + np.arange(size)[:, None] * n).ravel(), minlength=size * n)
    return w.reshape(size, n).astype(np.float32)


def holm(p_values):
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


class Counts:
    """Per-sentence count matrix: one column per (model, config, count) and per (model, 'ngold')."""

    def __init__(self, data, models):
        self.cols, mats = {}, []
        for m in models:
            self.cols[(m, "ngold")] = len(mats)
            mats.append(data[(m, SELECTED[0])]["ngold"])
            for sel in SELECTED:
                for c in COUNTS:
                    self.cols[(m, sel, c)] = len(mats)
                    mats.append(data[(m, sel)][c])
        self.C = np.stack(mats, axis=1).astype(np.float32)
        self.models = models

    def metrics(self, S, m, sel):
        """Metric arrays (%) for model m and config sel from a sums matrix S (rows = resamples)."""
        g = lambda c: S[:, self.cols[(m, sel, c)]].astype(np.float64)
        return ratios(g("tp"), g("npred"), S[:, self.cols[(m, "ngold")]].astype(np.float64), g("nsub"), g("nents"), g("nunpl"))

    def avg_metric(self, S, models, sel, k):
        return np.mean([self.metrics(S, m, sel)[k] for m in models], axis=0)


def stat(counts, S, block_models, sel, k):
    return counts.avg_metric(S, block_models, sel, k)


# ------------------------------------------------------------------ LaTeX helpers (as in SQuAD/LegalBench)
CHECK, CROSS = "\\cmark", "\\xmark"
HEADER = r"""% Requires: \usepackage{booktabs}, \usepackage{pifont}
\providecommand{\cmark}{\ding{51}}
\providecommand{\xmark}{\ding{55}}
% \ci{lower}{upper}: bootstrap confidence interval as stacked super/subscript.
\providecommand{\ci}[2]{$^{\textrm{\tiny #2}}_{\textrm{\tiny #1}}$}
"""


def rnd(v, decimals):
    exact = Decimal(repr(round(float(v), 9)))
    return float(exact.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def signed(v, decimals):
    s = f"{rnd(v, decimals):+.{decimals}f}"
    return s.replace("-", "$-$") if float(s) != 0 else f"{0:.{decimals}f}"


def flags_cells(sel):
    ext_dec, greedy, fix, guidance = sel
    return [CHECK if ext_dec else CROSS, "greedy" if greedy or guidance else "default",
            CHECK if fix else CROSS, CHECK if guidance else CROSS]


def format_column(values, cis, decimals):
    rounded = [None if v is None else rnd(v, decimals) for v in values]
    best = max(v for v in rounded if v is not None)
    cells = []
    for v, ci in zip(rounded, cis):
        s = f"{v:.{decimals}f}"
        if v == best:
            s = f"\\textbf{{{s}}}"
        if ci is not None:
            s += f"\\ci{{{rnd(ci[0], decimals):.{decimals}f}}}{{{rnd(ci[1], decimals):.{decimals}f}}}"
        cells.append(s)
    return cells


def flag_header(metrics):
    return ("\\textsc{Egd} & Decoding & \\textsc{Fix} & \\textsc{Gui} & "
            + " & ".join(name for _, name in metrics) + " \\\\")


def n_text():
    return f"{N_EXAMPLES:,}".replace(",", "{,}")


def ci_caption(args, n=None):
    return (f"Super- and subscripts: {args.ci_level:g}\\% bootstrap confidence interval "
            f"({n or args.n_boot:,} resamples of the sentences)").replace(",", "{,}")


STRICT_CAPTION = ("P\\textsubscript{strict}, F1\\textsubscript{strict}: as P and F1, but every distinct predicted "
                  "entity that cannot be placed in the sentence (its text is not a substring, or it is empty) "
                  "counts as a false positive; standard scoring silently drops such entities.")
METRIC_CAPTION = ("P, R, F1: entity-level micro precision, recall and F1 (seqeval). " + STRICT_CAPTION
                  + " Sub.: share of predicted entities whose text is a substring of the sentence (an empty "
                  "entity name does not count).")


def main_table(avg, avg_ci, args):
    cols = {k: format_column([avg[s][k] for s in SELECTED], [avg_ci[s][k] for s in SELECTED], args.decimals)
            for k, _ in MAIN_METRICS}
    lines = [HEADER, "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
             f"\\begin{{tabular}}{{cccc{'r' * len(MAIN_METRICS)}}}", "\\toprule", flag_header(MAIN_METRICS),
             "\\midrule"]
    for i, sel in enumerate(SELECTED):
        if i in GROUP_BREAKS:
            lines.append("\\midrule")
        lines.append(" & ".join(flags_cells(sel) + [cols[k][i] for k, _ in MAIN_METRICS]) + " \\\\")
    caption = (f"\\caption{{{TASK} results averaged over {len(MODELS)} models (macro average of per-model "
               f"scores over {n_text()} sentences in {len(LANGUAGES)} languages). " + ci_caption(args)
               + "; the same sentences are resampled for all models. \\textsc{Egd}: extractively guided "
               "decoding; Decoding: \\textit{default} uses the model's own generation configuration "
               "(sampling for all models except Qwen3.5-9B, which ships none and decodes greedily), "
               "\\textit{greedy} disables sampling; \\textsc{Fix}: tokenization misalignment fix; "
               "\\textsc{Gui}: constrained decoding baseline with the \\texttt{guidance} library (always "
               "greedy). F1: entity-level micro F1 (seqeval). F1\\textsubscript{strict}: F1 in which every distinct predicted "
               "entity that cannot be placed in the sentence (its text is not a substring, or it is empty) counts "
               "as a false positive; standard scoring silently drops such entities. Sub.: share of predicted "
               "entities whose text is a substring of the sentence (an empty entity name does not count). Best "
               "value per column in bold.}")
    lines += ["\\bottomrule", "\\end{tabular}", caption, f"\\label{{tab:{LABEL}_main}}", "\\end{table}", ""]
    return "\n".join(lines)


def two_halves_table(header, blocks, colspec, colsep, caption, label):
    n_cols = len(colspec)
    half = (len(blocks) + 1) // 2

    def tabular(part):
        lines = [f"\\begin{{tabular}}[t]{{{colspec}}}", "\\toprule"] + header
        for title, rows in part:
            lines += ["\\midrule", f"\\multicolumn{{{n_cols}}}{{c}}{{\\textit{{{title}}}}} \\\\", "\\midrule"] + rows
        return lines + ["\\bottomrule", "\\end{tabular}"]

    return "\n".join([HEADER, "\\begin{table*}[t]", "\\centering", "\\scriptsize",
                      f"\\setlength{{\\tabcolsep}}{{{colsep}}}"] + tabular(blocks[:half]) + ["\\hfill"]
                     + tabular(blocks[half:]) + [caption, f"\\label{{{label}}}", "\\end{table*}", ""])


def single_block_table(header, blocks, colspec, colsep, caption, label):
    """Full-width float (table*) with all blocks in one tabular (for many metric columns)."""
    n_cols = len(colspec)
    lines = [HEADER, "\\begin{table*}[t]", "\\centering", "\\scriptsize", f"\\setlength{{\\tabcolsep}}{{{colsep}}}",
             f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"] + header
    for title, rows in blocks:
        lines += ["\\midrule", f"\\multicolumn{{{n_cols}}}{{c}}{{\\textit{{{title}}}}} \\\\", "\\midrule"] + rows
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}", caption, f"\\label{{{label}}}", "\\end{table*}", ""])


def block_rows(cells_per_row):
    n_cols = 4 + len(ALL_METRICS)
    lines = []
    for i, (sel, cells) in enumerate(zip(SELECTED, cells_per_row)):
        if i in GROUP_BREAKS:
            lines.append("\\cmidrule(lr){1-%d}" % n_cols)
        lines.append(" & ".join(flags_cells(sel) + cells) + " \\\\")
    return lines


def appendix_table(per_model, per_model_ci, args):
    blocks = []
    for _, disp in MODELS:
        cols = {k: format_column([per_model[(disp, s)][k] for s in SELECTED],
                                 [per_model_ci[(disp, s)][k] for s in SELECTED], args.decimals)
                for k, _ in ALL_METRICS}
        blocks.append((disp, block_rows([[cols[k][i] for k, _ in ALL_METRICS] for i in range(len(SELECTED))])))
    caption = (f"\\caption{{{TASK} results per model ({n_text()} sentences each). Columns as in "
               f"Table~\\ref{{tab:{LABEL}_main}}. {METRIC_CAPTION} " + ci_caption(args)
               + ". Best value per model and column in bold. Qwen3.5-9B ships no generation config, so its "
               "default decoding is greedy and the \\textit{default} and \\textit{greedy} rows are identical.}")
    # Six models x six metrics do not fit on one page: split into two floats of three models.
    first = single_block_table([flag_header(ALL_METRICS)], blocks[:3], "cccc" + "r" * len(ALL_METRICS), "4pt",
                               caption, f"tab:{LABEL}_per_model")
    second = single_block_table([flag_header(ALL_METRICS)], blocks[3:], "cccc" + "r" * len(ALL_METRICS), "4pt",
                                f"\\caption{{{TASK} results per model, continued from "
                                f"Table~\\ref{{tab:{LABEL}_per_model}}.}}", f"tab:{LABEL}_per_model_cont")
    return first + "\n" + second.replace(HEADER, "", 1)


def significance_table(sig, args, n_tests):
    n_cols = 4 + len(ALL_METRICS)
    header = ["& & & & \\multicolumn{%d}{c}{$\\Delta$ (percentage points)} \\\\" % len(ALL_METRICS),
              "\\cmidrule(lr){5-%d}" % n_cols, flag_header(ALL_METRICS)]
    blocks = []
    for block, results in sig.items():
        rows = []
        for comp in COMPARISONS:
            cells = []
            for k, _ in ALL_METRICS:
                d, lo, hi, _, ph = results[comp][k]
                s = signed(d, args.decimals)
                if ph < SIG_LEVEL:
                    s = f"\\textbf{{{s}}}"
                cells.append(s + f"\\ci{{{signed(lo, args.decimals)}}}{{{signed(hi, args.decimals)}}}")
            rows.append(" & ".join(flags_cells(comp[0]) + cells) + " \\\\")
        blocks.append((block, rows))
    caption = (f"\\caption{{Paired bootstrap comparison on {TASK}. $\\Delta$: difference in percentage points "
               "between the configuration and plain decoding with the same decoding (no \\textsc{Egd}, no "
               "\\textsc{Gui}, same Decoding), measured on the same sentences. "
               f"Super- and subscripts: {args.ci_level:g}\\% paired bootstrap confidence interval of the "
               f"difference ({args.n_boot_sig:,} resamples of the sentences; for the average, the same "
               "sentences are resampled for all models)".replace(",", "{,}")
               + f". Bold: significant at $p<0.05$ after Holm--Bonferroni correction over all {n_tests} tests "
               f"in the table. Columns as in Table~\\ref{{tab:{LABEL}_per_model}}.}}")
    return single_block_table(header, blocks, "cccc" + "r" * len(ALL_METRICS), "4pt", caption,
                              f"tab:{LABEL}_significance")


def language_table(lang_rows, args, n_tests):
    n_cfg, n_d = len(LANG_CONFIGS), len(LANG_DELTAS)
    group_cols = [[c for c in LANG_CONFIGS if c[3] == metric] for _, metric in LANG_GROUPS]
    top = " & & " + " & ".join(f"\\multicolumn{{{len(cols)}}}{{c}}{{{title}}}" for (title, _), cols in zip(LANG_GROUPS, group_cols)) \
          + f" & \\multicolumn{{{n_d}}}{{c}}{{$\\Delta$}} \\\\"
    rules, col = [], 3
    for cols in group_cols + [LANG_DELTAS]:
        rules.append(f"\\cmidrule(lr){{{col}-{col + len(cols) - 1}}}")
        col += len(cols)
    lines = [HEADER, "\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3.5pt}",
             "\\begin{tabular}{lr" + "r" * (n_cfg + n_d) + "}", "\\toprule", top, "".join(rules),
             "Language & $n$ & " + " & ".join(h for _, h, _, _ in LANG_CONFIGS) + " & "
             + " & ".join(h for _, h, _, _, _ in LANG_DELTAS) + " \\\\", "\\midrule"]
    for r in lang_rows:
        if r["lang"] == "all":
            lines.append("\\midrule")
        cells = []
        for cols in group_cols:  # bold the best value per language within each metric group
            vals = [rnd(r[key], args.decimals) for key, _, _, _ in cols]
            cells += [(f"\\textbf{{{v:.{args.decimals}f}}}" if v == max(vals) else f"{v:.{args.decimals}f}") for v in vals]
        for key, _, _, _, _ in LANG_DELTAS:
            d, lo, hi, _, ph = r[f"delta_{key}"]
            s_ = signed(d, args.decimals)
            if ph < SIG_LEVEL:
                s_ = f"\\textbf{{{s_}}}"
            cells.append(s_ + f"\\ci{{{signed(lo, args.decimals)}}}{{{signed(hi, args.decimals)}}}")
        name = "All" if r["lang"] == "all" else LANGUAGES[r["lang"]]
        lines.append(" & ".join([name, f"{r['n']:,}".replace(",", "{,}")] + cells) + " \\\\")
    caption = (f"\\caption{{{TASK} per language (greedy decoding, macro average over {len(MODELS)} models). "
               "Plain: unconstrained decoding; w/o fix, w/ fix: our method without and with the misalignment "
               "fix; Gui: the \\texttt{guidance} baseline. F1\\textsubscript{strict} counts predicted entities "
               "that cannot be placed in the sentence as false positives. $\\Delta$ (percentage points, paired "
               f"bootstrap with {args.n_boot_sig:,} resamples of the sentences within each language): Ours = our "
               "method with the fix minus plain decoding (F1, F1\\textsubscript{strict}). Bold $\\Delta$: significant at $p<0.05$ after Holm--Bonferroni correction over the "
               f"{n_tests} per-language tests; bold score: best per language within each metric.}}".replace(",", "{,}"))
    lines += ["\\bottomrule", "\\end{tabular}", caption, f"\\label{{tab:{LABEL}_languages}}", "\\end{table*}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ main
def main():
    global N_EXAMPLES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--decimals", type=int, default=1)
    ap.add_argument("--n_boot", type=int, default=10_000, help="Resamples for CIs.")
    ap.add_argument("--n_boot_sig", type=int, default=1_000_000, help="Resamples for paired significance tests.")
    ap.add_argument("--ci_level", type=float, default=95.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--csv_tolerance", type=float, default=0.051)
    args = ap.parse_args()
    q = ((100 - args.ci_level) / 2, 100 - (100 - args.ci_level) / 2)

    tokens = load_tokens()
    problems = 0
    data, records_ref = {}, None
    for mdir, disp in MODELS:
        model_name = mdir.replace("_", "/", 1)
        for sel in SELECTED:
            path = output_path(mdir, sel)
            if not path.exists():
                log(f"[MISSING] {disp} {sel}: {path}")
                problems += 1
                continue
            recs = load_jsonl(path)
            key = [(r["lang_code"], r["text"]) for r in recs]
            if records_ref is None:
                records_ref = recs
            elif key != [(r["lang_code"], r["text"]) for r in records_ref]:
                log(f"[MISMATCH] {disp} {sel}: sentence set/order differs")
                problems += 1
            cnt = {c: [] for c in COUNTS + ["ngold", "correct", "ntok", "nsub_pkg"]}
            bad_bio = bad_flags = bad_ents = 0
            for r in recs:
                match = tokens.get((r["lang_code"], r["text"]))
                if not match or len(match) != 1:
                    log(f"[MISSING] tokens for {r['lang_code']} {r['text'][:40]!r}")
                    problems += 1
                    continue
                toks, gold = next(iter(match))
                if list(gold) != r["reference"]:
                    log(f"[MISMATCH] gold tags differ for {r['text'][:40]!r}")
                    problems += 1
                c = sentence_counts(r, toks)
                bad_bio += c["bio"] != r["prediction_bio"]
                bad_ents += (c["nents"] != len(r["all_entities"]) or c["nsub_pkg"] != len(r["entities_as_substring"]))
                p_ = c["tp"] / c["npred"] if c["npred"] else 0.0
                r_ = c["tp"] / c["ngold"] if c["ngold"] else 0.0
                f_ = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
                bad_flags += any(abs(a - float(b)) > 1e-9 for a, b in ((p_, r["precision"]), (r_, r["recall"]), (f_, r["f1"])))
                for k in cnt:
                    cnt[k].append(c[k])
            for what, n_bad in (("BIO tags", bad_bio), ("parsed entities", bad_ents), ("per-sentence P/R/F1", bad_flags)):
                if n_bad:
                    log(f"[MISMATCH] {disp} {sel}: recomputed {what} differ from the record in {n_bad} sentences")
                    problems += 1
            d = {k: np.asarray(v, float) for k, v in cnt.items()}
            m = {k: float(v[0]) for k, v in ratios(*(np.array([d[c].sum()]) for c in ("tp", "npred", "ngold", "nsub", "nents", "nunpl"))).items()}
            m["accuracy"] = 100 * d["correct"].sum() / d["ntok"].sum()
            m["sub_pkg"] = 100 * d["nsub_pkg"].sum() / d["nents"].sum() if d["nents"].sum() else 0.0
            ref = load_csv(model_name, sel)
            if ref is None:
                log(f"[INFO] {disp} {sel}: no CSV row to cross-check")
            else:
                for k, rk in (("precision", "precision"), ("recall", "recall"), ("f1", "f1"), ("accuracy", "accuracy"), ("sub_pkg", "is_substring")):
                    if abs(m[k] - ref[rk]) > args.csv_tolerance:
                        log(f"[MISMATCH] {disp} {sel} {k}: recomputed {m[k]:.3f} vs CSV {ref[rk]:.3f}")
                        problems += 1
            d["metrics"] = m
            data[(disp, sel)] = d
    if problems:
        log(f"{problems} problems while loading; aborting.")
        return 1

    N_EXAMPLES = len(records_ref)
    langs = np.array([r["lang_code"] for r in records_ref])
    disps = [d for _, d in MODELS]
    counts = Counts(data, disps)
    rng = np.random.default_rng(args.seed)

    # ---- CIs (n_boot resamples)
    S = weights(rng, N_EXAMPLES, args.n_boot) @ counts.C
    per_model, per_model_ci, avg, avg_ci = {}, {}, {}, {}
    for sel in SELECTED:
        for disp in disps:
            per_model[(disp, sel)] = data[(disp, sel)]["metrics"]
            reps = counts.metrics(S, disp, sel)
            per_model_ci[(disp, sel)] = {k: tuple(np.percentile(reps[k], q)) for k, _ in ALL_METRICS}
        avg[sel] = {k: float(np.mean([per_model[(d, sel)][k] for d in disps])) for k, _ in ALL_METRICS}
        avg_ci[sel] = {k: tuple(np.percentile(counts.avg_metric(S, disps, sel, k), q)) for k, _ in ALL_METRICS}

    # ---- paired significance (n_boot_sig resamples, shared by all tests)
    blocks = [("Average", disps)] + [(d, [d]) for d in disps]
    tests = [(b, ms, comp, k) for b, ms in blocks for comp in COMPARISONS for k, _ in ALL_METRICS]
    lang_codes = [l for l, _ in sorted(((l, (langs == l).sum()) for l in LANGUAGES), key=lambda x: -x[1])]
    reps = np.empty((len(tests), args.n_boot_sig), np.float32)
    rng_sig = np.random.default_rng(args.seed + 1)
    chunk = 10_000
    for start in range(0, args.n_boot_sig, chunk):
        size = min(chunk, args.n_boot_sig - start)
        S = weights(rng_sig, N_EXAMPLES, size) @ counts.C
        for t, (b, ms, (cfg, ref), k) in enumerate(tests):
            reps[t, start:start + size] = stat(counts, S, ms, cfg, k) - stat(counts, S, ms, ref, k)

    def summarize(arr):
        lo, hi = np.percentile(arr, q)
        p = min(1.0, 2 * min((arr <= 1e-9).mean(), (arr >= -1e-9).mean()))
        return float(lo), float(hi), float(p)

    sig, flat = {b: {} for b, _ in blocks}, []
    for t, (b, ms, comp, k) in enumerate(tests):
        point = float(np.mean([per_model[(m, comp[0])][k] - per_model[(m, comp[1])][k] for m in ms]))
        lo, hi, p = summarize(reps[t])
        sig[b].setdefault(comp, {})[k] = [point, lo, hi, p]
        flat.append((b, comp, k))
    del reps
    for (b, comp, k), ph in zip(flat, holm([sig[b][comp][k][3] for b, comp, k in flat])):
        sig[b][comp][k].append(ph)

    # ---- per-language analysis (greedy; resample within each language)
    lang_rows = []
    for lang in lang_codes + ["all"]:
        idx = np.arange(N_EXAMPLES) if lang == "all" else np.where(langs == lang)[0]
        sub_counts = Counts({key: {c: v[c][idx] for c in COUNTS + ["ngold"]} for key, v in data.items()}, disps)
        row = {"lang": lang, "n": len(idx)}
        full = np.ones((1, len(idx)), np.float32) @ sub_counts.C
        for key, _, sel, metric in LANG_CONFIGS:
            row[key] = float(sub_counts.avg_metric(full, disps, sel, metric)[0])
        lrng = np.random.default_rng(args.seed + 2)
        dreps = {key: [] for key, *_ in LANG_DELTAS}
        for start in range(0, args.n_boot_sig, chunk):
            size = min(chunk, args.n_boot_sig - start)
            S = weights(lrng, len(idx), size) @ sub_counts.C
            for key, _, a, b, metric in LANG_DELTAS:
                dreps[key].append(sub_counts.avg_metric(S, disps, a, metric) - sub_counts.avg_metric(S, disps, b, metric))
        for key, _, a, b, metric in LANG_DELTAS:
            point = float(sub_counts.avg_metric(full, disps, a, metric)[0] - sub_counts.avg_metric(full, disps, b, metric)[0])
            row[f"delta_{key}"] = [point, *summarize(np.concatenate(dreps[key]))]
        lang_rows.append(row)
    lang_tests = [(i, key) for i, r in enumerate(lang_rows) if r["lang"] != "all" for key, *_ in LANG_DELTAS]
    for (i, name), ph in zip(lang_tests, holm([lang_rows[i][f"delta_{name}"][3] for i, name in lang_tests])):
        lang_rows[i][f"delta_{name}"].append(ph)
    for key, *_ in LANG_DELTAS:  # "All" row is not part of the per-language family
        lang_rows[-1][f"delta_{key}"].append(lang_rows[-1][f"delta_{key}"][3])

    # ---- write
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "table_main.tex").write_text(main_table(avg, avg_ci, args))
    (out / "table_appendix.tex").write_text(appendix_table(per_model, per_model_ci, args))
    (out / "table_significance.tex").write_text(significance_table(sig, args, len(flat)))
    (out / "table_languages.tex").write_text(language_table(lang_rows, args, len(lang_tests)))
    fmt = lambda sel: ",".join(f"{k}={v}" for k, v in zip(("ext_dec", "disable_sampling", "fix_misalignment", "guidance"), sel) if v) or "baseline"
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "config"] + [k for k, _ in ALL_METRICS] + [f"{k}_ci_low" for k, _ in ALL_METRICS]
                   + [f"{k}_ci_high" for k, _ in ALL_METRICS] + ["accuracy"])
        for sel in SELECTED:
            for disp in disps:
                m, c = per_model[(disp, sel)], per_model_ci[(disp, sel)]
                w.writerow([disp, fmt(sel)] + [f"{m[k]:.4f}" for k, _ in ALL_METRICS] + [f"{c[k][0]:.4f}" for k, _ in ALL_METRICS]
                           + [f"{c[k][1]:.4f}" for k, _ in ALL_METRICS] + [f"{m['accuracy']:.4f}"])
            w.writerow(["AVERAGE", fmt(sel)] + [f"{avg[sel][k]:.4f}" for k, _ in ALL_METRICS]
                       + [f"{avg_ci[sel][k][0]:.4f}" for k, _ in ALL_METRICS] + [f"{avg_ci[sel][k][1]:.4f}" for k, _ in ALL_METRICS] + [""])
    with open(out / "significance.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "config", "reference", "metric", "diff", "ci_low", "ci_high", "p", "p_holm", "significant"])
        for b, comp, k in flat:
            d, lo, hi, p, ph = sig[b][comp][k]
            w.writerow([b, fmt(comp[0]), fmt(comp[1]), k, f"{d:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{p:.8g}", f"{ph:.8g}", ph < SIG_LEVEL])
    with open(out / "languages.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["language", "n"] + [key for key, *_ in LANG_CONFIGS]
                   + [f"delta_{k}_{x}" for k, *_ in LANG_DELTAS for x in ("diff", "ci_low", "ci_high", "p", "p_holm")])
        for r in lang_rows:
            w.writerow([r["lang"], r["n"]] + [f"{r[key]:.4f}" for key, *_ in LANG_CONFIGS]
                       + [f"{v:.8g}" for k, *_ in LANG_DELTAS for v in r[f"delta_{k}"]])

    print(f"{'config':<55}" + "".join(f"{k:>12}" for k, _ in ALL_METRICS))
    for sel in SELECTED:
        print(f"{fmt(sel):<55}" + "".join(f"{avg[sel][k]:>12.2f}" for k, _ in ALL_METRICS))
    print("\nPer language (greedy, avg over models): " + " / ".join(k for k, *_ in LANG_CONFIGS) + " | " + " | ".join(k for k, *_ in LANG_DELTAS))
    for r in lang_rows:
        print(f"  {r['lang']:<4} n={r['n']:<5}" + " ".join(f"{r[key]:6.1f}" for key, *_ in LANG_CONFIGS)
              + "".join(f" | {r[f'delta_{k}'][0]:+6.1f} [{r[f'delta_{k}'][1]:+.1f},{r[f'delta_{k}'][2]:+.1f}] p_holm={r[f'delta_{k}'][4]:.3g}" for k, *_ in LANG_DELTAS))
    print(f"\nWrote tables and CSVs to {out}\nSanity problems: {problems}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
