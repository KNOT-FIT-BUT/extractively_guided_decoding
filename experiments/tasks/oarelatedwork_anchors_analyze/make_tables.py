#!/usr/bin/env python3
"""OARelatedWork-anchors result tables for the paper (both subsets).

Task: given a Text and an Anchor (a unique substring of the Text, often starting or ending
mid-word), return the verbatim span around the Anchor, about five words on each side.
Two subsets of the dataset mdocekal/oarelatedwork_anchors, 1,200 examples each:
  paragraph            ../oarelatedwork_anchors_paragraph/results          (single paragraphs)
  no_longer_than_32k   ../oarelatedwork_anchors_no_longer_than_32k/results (texts of at most 32k characters)

Same table template as squad/analyze, legalbench/analyze and factsgroundingpublic/analyze
(configurations 0/2/4/5/8/9/16, Decoding column, bootstrap CIs, paired tests with
Holm-Bonferroni, half-up rounding).

Metrics, recomputed from the raw output.jsonl files (per example, in %):
  sub   the prediction is a non-empty substring of the Text (NFC-normalized, as
        extractivelyguidedgeneration.utils.safe_in; empty predictions do not count)
  hit_any  sub, and the Anchor is a substring of the prediction (the stored `hit` flag)
  hit      hit_any, and the prediction extends the Anchor by at most WINDOW (10) words on
           each side (the task asks for about five). The prediction is used as it is
           (nothing is cut); a longer one is simply not counted. Words are whitespace-
           separated; when the Anchor starts or ends inside a word, completing that word is
           not counted as an extra word.
  hit_ctx1, hit_ctx3  (context-aware Hit, Hit$_{\geq k}$) hit, and the prediction adds at
           least k words on each side of the Anchor, or all words the Text has on that side
           when it has fewer (anchor at the start / end of the Text). Same word counting as
           hit: completing a word cut by the Anchor is not an added word.
  anchor_only  share of the hit predictions that add no word on either side although the
           Text has words there (they only repeat the Anchor, possibly completing its cut
           words). A ratio over hits, not over all examples; not tested.
Main table: hit and sub; appendix tables: hit, hit_any (shown as Hit$_\infty$) and sub.
Context tables (separate outputs, so the tables above and their Holm family do not depend
on them): hit, hit_ctx1, hit_ctx3, anchor_only; their paired tests form their
own Holm family (hit_ctx1, hit_ctx3).
The stored per-record flags and the evaluation_<model>.csv aggregates are cross-checked.
Each subset is resampled separately (its examples are shared by all models and
configurations, so the average over models resamples the same examples for all models).

    python make_tables.py      # writes table_main.tex, table_appendix.tex, table_significance.tex,
                               # results.csv, significance.csv, extra_comparisons.csv,
                               # table_context.tex, table_context_per_model.tex,
                               # table_context_significance.tex, context_results.csv,
                               # context_significance.csv
"""
import argparse
import csv
import json
import os
import re
import sys
import unicodedata
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
TASKS_DIR = OUT_DIR.parent
TASK = "OARelatedWork-anchors"
LABEL = "oarw_anchors"
SUBSETS = [  # key, display name, task directory
    ("paragraph", "Paragraphs", TASKS_DIR / "oarelatedwork_anchors_paragraph"),
    ("long", "$\\leq$32k", TASKS_DIR / "oarelatedwork_anchors_no_longer_than_32k"),
]
MODELS = [  # results directory name, display name, evaluation CSV name
    ("Qwen_Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B", "Qwen2.5-0.5B-Instruct"),
    ("meta-llama_Llama-3.2-3B-Instruct", "Llama-3.2-3B", "Llama-3.2-3B-Instruct"),
    ("Qwen_Qwen3.5-9B", "Qwen3.5-9B", "Qwen3.5-9B"),
    ("openai_gpt-oss-20b", "GPT-OSS-20B", "gpt-oss-20b"),
    ("allenai_Olmo-3.1-32B-Instruct", "Olmo-3.1-32B-Instruct", "Olmo-3.1-32B-Instruct"),
    ("meta-llama_Llama-3.3-70B-Instruct", "Llama-3.3-70B", "Llama-3.3-70B-Instruct"),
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
WINDOW = 10  # maximum number of extra words on each side of the anchor for "hit"
KINDS = [("hit", "Hit"), ("hit_any", "Hit$_\\infty$"), ("sub", "Sub")]
MAIN_KINDS = ["hit", "sub"]
METRICS = [(f"{s}_{m}", s, name) for s, _, _ in SUBSETS for m, name in KINDS]  # (key, subset, column name)
MAIN_METRICS = [m for m in METRICS if m[0].split("_", 1)[1] in MAIN_KINDS]
CTX_MIN = {"hit_ctx1": 1, "hit_ctx3": 3}  # minimum number of added words on each side
CTX_KINDS = [("hit", "Hit"), ("hit_ctx1", "Hit$_{\\geq 1}$"), ("hit_ctx3", "Hit$_{\\geq 3}$"),
             ("anchor_only", "AO")]
CTX_METRICS = [(f"{s}_{m}", s, name) for s, _, _ in SUBSETS for m, name in CTX_KINDS]
# the averaged context table also shows Hit_inf and Sub, so that it replaces the averaged main appendix table
CTX_AVG_KINDS = CTX_KINDS[:1] + [("hit_any", "Hit$_\\infty$"), ("sub", "Sub")] + CTX_KINDS[1:]
CTX_AVG_METRICS = [(f"{s}_{m}", s, name) for s, _, _ in SUBSETS for m, name in CTX_AVG_KINDS]
CTX_TESTED = [m for m in CTX_METRICS if m[0].split("_", 1)[1] in CTX_MIN]
CTX_NEW = [m for m in CTX_METRICS if m[0].split("_", 1)[1] != "hit"]  # not already in METRICS
NO_BOLD = {"anchor_only"}  # descriptive, lower is not "worse"
SUBSET_OF = {k: s for k, s, _ in METRICS + CTX_METRICS}
SIG_LEVEL = 0.05
N_EXAMPLES = {}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def config_flags(path):
    f = dict(re.findall(r"(ext_dec|disable_sampling|fix_misalignment|case_insensitive|case_fold|guidance)_(True|False)", path))
    spec = re.search(r"speculate_limit_(\d+)", path)
    if f.get("case_insensitive", "False") != "False" or f.get("case_fold") != "False" or spec.group(1) != "0":
        return None
    sel = (f["ext_dec"] == "True", f["disable_sampling"] == "True", f["fix_misalignment"] == "True",
           f.get("guidance", "False") == "True")
    return sel if sel in CONFIG_NUMBER else None


def safe_in(sub, s):
    return bool(sub) and unicodedata.normalize("NFC", sub) in unicodedata.normalize("NFC", s)


def side_words(pred, anchor):
    """Number of words the prediction adds to the left and to the right of the anchor.

    Only for hits (pred is a substring of the text and contains the anchor, which occurs once
    in the text, so its place in pred is fixed). A word cut by the anchor's start or end and
    completed by the prediction is part of the anchor's own word, not an extra word."""
    pred, anchor = unicodedata.normalize("NFC", pred), unicodedata.normalize("NFC", anchor)
    off = pred.find(anchor)
    assert off >= 0
    left, right = pred[:off], pred[off + len(anchor):]
    lw, rw = left.split(), right.split()
    if lw and not left[-1].isspace() and not anchor[0].isspace():
        lw = lw[:-1]
    if rw and not right[0].isspace() and not anchor[-1].isspace():
        rw = rw[1:]
    return len(lw), len(rw)


def load_runs():
    """{subset: {"ids": [...], "examples": {id: (text, anchor)}, "runs": {(model, sel): {id: record}}}}."""
    data = {}
    for skey, _, tdir in SUBSETS:
        runs, examples = {}, {}
        for mdir, _, _ in MODELS:
            for dp, _, fn in os.walk(tdir / "results" / mdir):
                if "output.jsonl" not in fn:
                    continue
                sel = config_flags(os.path.relpath(dp, tdir / "results"))
                if sel is None:
                    continue
                assert (mdir, sel) not in runs, f"two runs for {skey} {mdir} {CONFIG_NUMBER[sel]}: {dp}"
                recs = {}
                with open(os.path.join(dp, "output.jsonl"), encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            r = json.loads(line)
                            assert r["id"] not in recs, f"duplicate id {r['id']} in {dp}"
                            recs[r["id"]] = r
                            ex = (r["text"], r["anchor"])
                            assert examples.setdefault(r["id"], ex) == ex, f"example {r['id']} differs in {dp}"
                runs[(mdir, sel)] = recs
        missing = [(m, CONFIG_NUMBER[s]) for m, _, _ in MODELS for s in SELECTED if (m, s) not in runs]
        assert not missing, f"{skey}: missing runs {missing}"
        ids = sorted(examples)
        for key, recs in runs.items():
            assert sorted(recs) == ids, f"{skey} {key[0]} {CONFIG_NUMBER[key[1]]}: different example set"
        data[skey] = {"ids": ids, "examples": examples, "runs": runs}
        log(f"{skey}: {len(runs)} runs, {len(ids)} examples each")
    return data


def score_runs(data):
    """{(model, sel): {metric: (values[n], ones[n])}} and per-record cross-checks."""
    scores = {}
    for skey, d in data.items():
        N_EXAMPLES[skey] = len(d["ids"])
        bad_hit, empty_sub = 0, 0
        # words the Text has on each side of the Anchor (the Anchor occurs once in the Text)
        avail = {i: side_words(*d["examples"][i]) for i in d["ids"]}
        for (mdir, sel), recs in d["runs"].items():
            hit_any, sub, hit, anchor_only = [], [], [], []
            ctx = {k: [] for k in CTX_MIN}
            for i in d["ids"]:
                r = recs[i]
                text, anchor = d["examples"][i]
                pred = r["prediction"] or ""
                s = safe_in(pred, text)
                h = s and safe_in(anchor, pred)
                sub.append(float(s))
                hit_any.append(float(h))
                lr = side_words(pred, anchor) if h else (0, 0)
                hw = h and max(lr) <= WINDOW
                hit.append(float(hw))
                al, ar = avail[i]
                for k, need in CTX_MIN.items():
                    ctx[k].append(float(hw and lr[0] >= min(need, al) and lr[1] >= min(need, ar)))
                anchor_only.append(float(hw and lr == (0, 0) and (al > 0 or ar > 0)))
                bad_hit += h != bool(r["hit"])
                if s != bool(r["is_substring"]):
                    # older runs counted an empty prediction as a substring; nothing else may differ
                    assert not pred, f"{skey} {mdir} {CONFIG_NUMBER[sel]} id {i}: is_substring differs"
                    empty_sub += 1
            ones = np.ones(len(hit))
            sc = scores.setdefault((mdir, sel), {})
            sc[f"{skey}_hit"] = (np.array(hit), ones)
            sc[f"{skey}_hit_any"] = (np.array(hit_any), ones)
            sc[f"{skey}_sub"] = (np.array(sub), ones)
            for k in CTX_MIN:
                sc[f"{skey}_{k}"] = (np.array(ctx[k]), ones)
            sc[f"{skey}_anchor_only"] = (np.array(anchor_only), np.array(hit))  # share of hits
        log(f"{skey}: stored hit flags differ for {bad_hit} records; "
            f"{empty_sub} empty predictions were stored as substrings (counted as not substrings here)")
        assert bad_hit == 0, "hit cross-check failed"
    return scores


def point(vals_avail):
    v, a = vals_avail
    return float(100.0 * v.sum() / a.sum()) if a.sum() else float("nan")


def cross_check_csv(scores):
    """Compare hit with the evaluation_<model>.csv aggregates written by run.py (where present)."""
    n_checked, bad = 0, 0
    for skey, _, tdir in SUBSETS:
        for mdir, _, csv_name in MODELS:
            path = tdir / f"evaluation_{csv_name}.csv"
            if not path.exists():
                log(f"  (no {path.name} in {tdir.name})")
                continue
            for row in csv.DictReader(open(path)):
                cfg = "/".join(f"{k}_{row[k]}" for k in ("ext_dec", "disable_sampling", "fix_misalignment",
                                                          "case_insensitive", "case_fold"))
                cfg += f"/speculate_limit_{row['speculate_limit']}/guidance_{row.get('guidance') or 'False'}"
                sel = config_flags(cfg)
                if sel is None or not re.fullmatch(r"[0-9.eE+-]+", row.get("hit") or ""):
                    continue  # other configuration, or a failed run logged as "ERROR"
                n_checked += 1
                ours = point(scores[(mdir, sel)][f"{skey}_hit_any"])  # the CSV's hit has no length limit
                if abs(float(row["hit"]) - ours) > 1e-6:
                    bad += 1
                    log(f"  [CSV differs] {skey} {mdir} cfg {CONFIG_NUMBER[sel]}: csv hit {float(row['hit']):.4f} vs ours {ours:.4f}")
    log(f"cross-check vs evaluation CSVs: {n_checked} hit values, {bad} differ")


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


def stat(W, va):
    v, a = va
    with np.errstate(invalid="ignore", divide="ignore"):  # anchor_only: a resample can have no hit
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
def colspec(metrics):
    return "cccc" + "r" * len(metrics)


def group_header(metrics):
    cells, rules, col = [], [], 5
    for skey, display, _ in SUBSETS:
        k = sum(1 for m in metrics if m[1] == skey)
        if k:
            cells.append("\\multicolumn{%d}{c}{%s}" % (k, display))
            rules.append("\\cmidrule(lr){%d-%d}" % (col, col + k - 1))
            col += k
    return ["& & & & " + " & ".join(cells) + " \\\\", "".join(rules)]


def flag_header(metrics):
    return ("\\textsc{Egd} & Decoding & \\textsc{Fix} & \\textsc{Gui} & "
            + " & ".join(name for _, _, name in metrics) + " \\\\")


def flags_cells(sel):
    ext_dec, greedy, fix, guidance = sel
    decoding = "greedy" if greedy or guidance else "default"
    return [CHECK if ext_dec else CROSS, decoding, CHECK if fix else CROSS, CHECK if guidance else CROSS]


def format_column(values, cis, decimals, bold=True):
    rounded = [rnd(v, decimals) if not np.isnan(v) else v for v in values]
    best = max((v for v in rounded if not np.isnan(v)), default=None)
    cells = []
    for v, ci in zip(rounded, cis):
        if np.isnan(v):
            cells.append("--")
            continue
        s = f"{v:.{decimals}f}"
        if bold and v == best:
            s = f"\\textbf{{{s}}}"
        s += f"\\ci{{{rnd(ci[0], decimals):.{decimals}f}}}{{{rnd(ci[1], decimals):.{decimals}f}}}"
        cells.append(s)
    return cells


def n_text():
    n = sorted(set(N_EXAMPLES.values()))
    assert len(n) == 1
    return f"{n[0]:,}".replace(",", "{,}")


def ci_caption(args):
    return (f"Super- and subscripts: {args.ci_level:g}\\% bootstrap confidence interval "
            f"({args.n_boot:,} resamples of the examples of each subset)".replace(",", "{,}"))


def metric_caption(kinds):
    parts = {
        "hit": (f"Hit: share of predictions (\\%) that are a verbatim substring of the text, contain the "
                f"anchor and extend it by at most {WINDOW} words on each side (the task asks for about "
                "five; longer predictions are not counted, nothing is cut)"),
        "hit_any": "Hit$_\\infty$: as Hit, but without the length limit",
        "sub": "Sub: share of predictions that are a verbatim substring of the text",
        "hit_ctx": ("Hit$_{\\geq k}$: as Hit, and the prediction also adds at least $k$ words on each side "
                    "of the anchor, or all the words the text has on that side if it has fewer (completing "
                    "a word cut by the anchor does not count as an added word)"),
        "anchor_only": ("AO: share of the Hit predictions (\\%, not of all predictions) that add no word on "
                        "either side although the text has words there, i.e.\\ only repeat the anchor "
                        "(possibly completing its cut words)"),
    }
    return ("; ".join(parts[k] for k in kinds) + "; empty predictions count as none of them. "
            "\\textit{Paragraphs}: the text is a single paragraph; \\textit{$\\leq$32k}: the text has at "
            "most 32{,}000 characters.")


def config_caption():
    """Description of the configuration columns."""
    return ("\\textsc{Egd}: extractively guided decoding; Decoding: \\textit{default} uses the model's own "
            "generation configuration (sampling for all models except Qwen3.5-9B, which ships none and decodes "
            "greedily), \\textit{greedy} disables sampling; \\textsc{Fix}: tokenization misalignment fix; "
            "\\textsc{Gui}: constrained decoding baseline with the \\texttt{guidance} library (always greedy).")


def main_table(avg, avg_ci, args):
    cols = {k: format_column([avg[s][k] for s in SELECTED], [avg_ci[s][k] for s in SELECTED], args.decimals)
            for k, _, _ in MAIN_METRICS}
    lines = [HEADER, "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{1pt}",
             f"\\begin{{tabular}}{{{colspec(MAIN_METRICS)}}}", "\\toprule"] + group_header(MAIN_METRICS) \
        + [flag_header(MAIN_METRICS), "\\midrule"]
    for i, s in enumerate(SELECTED):
        if i in GROUP_BREAKS:
            lines.append("\\midrule")
        lines.append(" & ".join(flags_cells(s) + [cols[k][i] for k, _, _ in MAIN_METRICS]) + " \\\\")
    caption = (f"\\caption{{{TASK} results averaged over {len(MODELS)} models (macro average of per-model "
               f"scores over {n_text()} examples per subset). " + ci_caption(args)
               + "; the same examples are resampled for all models. " + config_caption()
               + " " + metric_caption(MAIN_KINDS) + " Best value per column in bold.}")
    lines += ["\\bottomrule", "\\end{tabular}", caption, f"\\label{{tab:{LABEL}_main}}", "\\end{table}", ""]
    return "\n".join(lines)


def block_rows(cells_per_row, n_cols, rows=None):
    lines = []
    for i, (s, cells) in enumerate(zip(rows or SELECTED, cells_per_row)):
        if rows is None and i in GROUP_BREAKS:
            lines.append("\\cmidrule(lr){1-%d}" % n_cols)
        lines.append(" & ".join(flags_cells(s) + cells) + " \\\\")
    return lines


def split_tables(top_header, blocks_per_subset, colsep, caption, label, first_part, all_metrics=None):
    """Two floats (the first first_part blocks, then the rest), so that each fits on a page."""
    head = {k: v[:first_part] for k, v in blocks_per_subset.items()}
    tail = {k: v[first_part:] for k, v in blocks_per_subset.items()}
    cont = (f"\\caption{{Continuation of Table~\\ref{{{label}}}.}}")
    return (subset_halves_table(top_header, head, colsep, caption, label, all_metrics=all_metrics) + "\n"
            + subset_halves_table(top_header, tail, colsep, cont, label + "_cont", header=False,
                                  all_metrics=all_metrics))


def subset_halves_table(top_header, blocks_per_subset, colsep, caption, label, header=True, all_metrics=None):
    """One tabular per subset (side by side), each with one block per model / average."""
    tabulars = []
    for skey, _, _ in SUBSETS:
        metrics = [m for m in (all_metrics or METRICS) if m[1] == skey]
        n_cols = 4 + len(metrics)
        lines = [f"\\begin{{tabular}}[t]{{{colspec(metrics)}}}", "\\toprule"] + top_header(metrics) \
            + group_header(metrics) + [flag_header(metrics)]
        for title, rows in blocks_per_subset[skey]:
            lines += ["\\midrule", f"\\multicolumn{{{n_cols}}}{{c}}{{\\textit{{{title}}}}} \\\\", "\\midrule"] + rows
        tabulars.append(lines + ["\\bottomrule", "\\end{tabular}"])
    return "\n".join(([HEADER] if header else []) + ["\\begin{table*}[t]", "\\centering", "\\footnotesize",
                      f"\\setlength{{\\tabcolsep}}{{{colsep}}}"] + tabulars[0] + ["\\hfill"] + tabulars[1]
                     + [caption, f"\\label{{{label}}}", "\\end{table*}", ""])


def appendix_table(per_model, per_model_ci, args):
    blocks = {}
    for skey, _, _ in SUBSETS:
        metrics = [m for m in METRICS if m[1] == skey]
        blocks[skey] = []
        for m, display, _ in MODELS:
            cols = {k: format_column([per_model[(m, s)][k] for s in SELECTED],
                                     [per_model_ci[(m, s)][k] for s in SELECTED], args.decimals) for k, _, _ in metrics}
            blocks[skey].append((display, block_rows([[cols[k][i] for k, _, _ in metrics] for i in range(len(SELECTED))],
                                                     4 + len(metrics))))
    caption = (f"\\caption{{{TASK} results per model ({n_text()} examples per subset; left: Paragraphs, right: "
               f"$\\leq$32k; continued in Table~\\ref{{tab:{LABEL}_per_model_cont}}). Configuration columns as in "
               f"Table~\\ref{{tab:{LABEL}_context}}. " + ci_caption(args)
               + ". " + metric_caption([k for k, _ in KINDS]) + " Best value per model and column in bold. "
               "Qwen3.5-9B ships no generation config, so its default decoding is greedy and the "
               "\\textit{default} and \\textit{greedy} rows are identical. On $\\leq$32k, Olmo-3.1-32B-Instruct "
               "was run with at most 512 new tokens, the other models with 4{,}096. This can cut long outputs and "
               "thus affect Hit$_\\infty$, but not Hit: no Hit prediction needs more than 512 tokens, except for reasoning "
               "tokens of GPT-OSS-20B.}")
    return split_tables(lambda metrics: [], blocks, "1.5pt", caption, f"tab:{LABEL}_per_model", 3)


def significance_table(sig, args, n_tests, all_metrics=None, label=f"tab:{LABEL}_significance",
                       columns_ref=f"tab:{LABEL}_per_model"):
    blocks = {}
    for skey, _, _ in SUBSETS:
        metrics = [m for m in (all_metrics or METRICS) if m[1] == skey]
        blocks[skey] = []
        for block, results in sig.items():
            rows = []
            for comp in COMPARISONS:
                cells = []
                for k, _, _ in metrics:
                    diff, lo, hi, _, p_holm = results[comp][k]
                    s = signed(diff, args.decimals)
                    if p_holm < SIG_LEVEL:
                        s = f"\\textbf{{{s}}}"
                    cells.append(s + f"\\ci{{{signed(lo, args.decimals)}}}{{{signed(hi, args.decimals)}}}")
                rows.append(" & ".join(flags_cells(comp[0]) + cells) + " \\\\")
            blocks[skey].append((block, rows))
    top = lambda metrics: ["& & & & \\multicolumn{%d}{c}{$\\Delta$ (percentage points)} \\\\" % len(metrics),
                           "\\cmidrule(lr){5-%d}" % (4 + len(metrics))]
    caption = (f"\\caption{{Paired bootstrap comparison on {TASK} (left: Paragraphs, right: $\\leq$32k; "
               f"continued in Table~\\ref{{{label}_cont}}). "
               "$\\Delta$: difference in percentage points between the configuration and plain decoding with "
               "the same decoding (no \\textsc{Egd}, no \\textsc{Gui}, same Decoding), measured on the same "
               f"examples. Super- and subscripts: {args.ci_level:g}\\% paired bootstrap confidence interval of "
               f"the difference ({args.n_boot_sig:,} resamples of the examples of each subset; for the average, "
               "the same examples are resampled for all models)".replace(",", "{,}")
               + ". Bold: significant at $p<0.05$ after Holm--Bonferroni correction over all "
               f"{n_tests} tests in the table. Columns as in Table~\\ref{{{columns_ref}}}.}}")
    return split_tables(top, blocks, "1.5pt", caption, label, 4, all_metrics=all_metrics)


def context_main_table(avg, avg_ci, args):
    """Average over models: Hit, Hit_inf, Sub, Hit_{>=1}, Hit_{>=3} and AO per subset."""
    cols = {k: format_column([avg[s][k] for s in SELECTED], [avg_ci[s][k] for s in SELECTED], args.decimals,
                             bold=k.split("_", 1)[1] not in NO_BOLD) for k, _, _ in CTX_AVG_METRICS}
    lines = [HEADER, "\\begin{table*}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{1.8pt}",
             f"\\begin{{tabular}}{{{colspec(CTX_AVG_METRICS)}}}", "\\toprule"] + group_header(CTX_AVG_METRICS) \
        + [flag_header(CTX_AVG_METRICS), "\\midrule"]
    for i, s in enumerate(SELECTED):
        if i in GROUP_BREAKS:
            lines.append("\\midrule")
        lines.append(" & ".join(flags_cells(s) + [cols[k][i] for k, _, _ in CTX_AVG_METRICS]) + " \\\\")
    caption = (f"\\caption{{{TASK} results averaged over {len(MODELS)} models (macro average of per-model "
               f"scores over {n_text()} examples per subset). " + ci_caption(args)
               + "; the same examples are resampled for all models. " + config_caption() + " "
               + metric_caption(["hit", "hit_any", "sub", "hit_ctx", "anchor_only"])
               + " Best value per column in bold (not for AO).}")
    lines += ["\\bottomrule", "\\end{tabular}", caption, f"\\label{{tab:{LABEL}_context}}", "\\end{table*}", ""]
    return "\n".join(lines)


def context_per_model_table(per_model, per_model_ci, args):
    blocks = {}
    for skey, _, _ in SUBSETS:
        metrics = [m for m in CTX_METRICS if m[1] == skey]
        blocks[skey] = []
        for m, display, _ in MODELS:
            cols = {k: format_column([per_model[(m, s)][k] for s in SELECTED],
                                     [per_model_ci[(m, s)][k] for s in SELECTED], args.decimals,
                                     bold=k.split("_", 1)[1] not in NO_BOLD) for k, _, _ in metrics}
            blocks[skey].append((display, block_rows([[cols[k][i] for k, _, _ in metrics] for i in range(len(SELECTED))],
                                                     4 + len(metrics))))
    caption = (f"\\caption{{{TASK} with context-aware Hit per model ({n_text()} examples per subset; left: "
               f"Paragraphs, right: $\\leq$32k; continued in Table~\\ref{{tab:{LABEL}_context_per_model_cont}}). "
               + ci_caption(args) + ". " + metric_caption(["hit", "hit_ctx", "anchor_only"])
               + " --: no Hit prediction. Best value per model and column in bold (not for AO).}")
    return split_tables(lambda metrics: [], blocks, "1.5pt", caption, f"tab:{LABEL}_context_per_model", 3,
                        all_metrics=CTX_METRICS)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_boot", type=int, default=10_000)
    ap.add_argument("--n_boot_sig", type=int, default=1_000_000)
    ap.add_argument("--ci_level", type=float, default=95.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--decimals", type=int, default=1)
    args = ap.parse_args()
    q_lo, q_hi = (100 - args.ci_level) / 2, 100 - (100 - args.ci_level) / 2

    scores = score_runs(load_runs())
    cross_check_csv(scores)
    all_metrics = [k for k, _, _ in METRICS]
    ctx_new = [k for k, _, _ in CTX_NEW]
    ctx_tested = [k for k, _, _ in CTX_TESTED]
    ext_metrics = all_metrics + ctx_new  # everything with point values and CIs
    diff_metrics = all_metrics + ctx_tested  # everything with paired tests
    # anchor_only is a ratio over hits: undefined for a run (or resample) without hits -> nan-aware mean
    mean_over = lambda k: np.nanmean if k.endswith("anchor_only") else np.mean
    per_model = {key: {k: point(sc[k]) for k in ext_metrics} for key, sc in scores.items()}
    avg = {s: {k: float(mean_over(k)([per_model[(m, s)][k] for m, _, _ in MODELS])) for k in ext_metrics}
           for s in SELECTED}

    # CIs (10k resamples per subset, shared by all runs: the average resamples the same examples for all models)
    subset_keys = [s for s, _, _ in SUBSETS]
    W = {s: next(weight_chunks(N_EXAMPLES[s], args.n_boot, args.seed + 10 * j, chunk=args.n_boot))
         for j, s in enumerate(subset_keys)}
    reps = {(key, k): stat(W[SUBSET_OF[k]], sc[k]) for key, sc in scores.items() for k in ext_metrics}
    ci = lambda x: (float(np.percentile(x, q_lo)), float(np.percentile(x, q_hi)))
    ci_nan = lambda x: (float(np.nanpercentile(x, q_lo)), float(np.nanpercentile(x, q_hi))) \
        if not np.isnan(x).all() else (float("nan"), float("nan"))
    ci_of = lambda k: ci_nan if k.endswith("anchor_only") else ci
    per_model_ci = {key: {k: ci_of(k)(reps[(key, k)]) for k in ext_metrics} for key in scores}
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)  # all-nan slices of anchor_only
        avg_ci = {s: {k: ci_of(k)(mean_over(k)([reps[((m, s), k)] for m, _, _ in MODELS], axis=0))
                      for k in ext_metrics} for s in SELECTED}
    del W, reps

    # paired tests (1M resamples per subset, chunked; all tests of a subset share the resamples)
    blocks = [("Average", None)] + [(display, m) for m, display, _ in MODELS]
    tests = [(b, comp, k) for b, _ in blocks for comp in COMPARISONS for k in all_metrics]
    ctx_tests = [(b, comp, k) for b, _ in blocks for comp in COMPARISONS for k in ctx_tested]  # own Holm family
    all_comps = COMPARISONS + EXTRA_COMPARISONS
    diffs = {(b, comp, k): [] for b, _ in blocks for comp in all_comps for k in diff_metrics}
    gens = {s: weight_chunks(N_EXAMPLES[s], args.n_boot_sig, args.seed + 1 + 10 * j) for j, s in enumerate(subset_keys)}
    for chunks in zip(*(gens[s] for s in subset_keys)):
        Wc = dict(zip(subset_keys, chunks))
        cache = {((m, s), k): stat(Wc[SUBSET_OF[k]], scores[(m, s)][k]) for (m, s) in scores for k in diff_metrics}
        for b, m in blocks:
            for comp in all_comps:
                for k in diff_metrics:
                    if m is None:
                        d = np.mean([cache[((mm, comp[0]), k)] - cache[((mm, comp[1]), k)] for mm, _, _ in MODELS], axis=0)
                    else:
                        d = cache[((m, comp[0]), k)] - cache[((m, comp[1]), k)]
                    diffs[(b, comp, k)].append(d.astype(np.float32))
    results = {}
    for b, m in blocks:
        for comp in all_comps:
            for k in diff_metrics:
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
    ctx_p_holm = holm([results[t][3] for t in ctx_tests])
    for t, ph in zip(ctx_tests, ctx_p_holm):
        results[t].append(ph)
    sig = {b: {comp: {k: tuple(results[(b, comp, k)]) for k in all_metrics} for comp in COMPARISONS} for b, _ in blocks}
    ctx_sig = {b: {comp: {k: tuple(results[(b, comp, k)]) for k in ctx_tested} for comp in COMPARISONS}
               for b, _ in blocks}

    (OUT_DIR / "table_main.tex").write_text(main_table(avg, avg_ci, args))
    (OUT_DIR / "table_appendix.tex").write_text(appendix_table(per_model, per_model_ci, args))
    (OUT_DIR / "table_significance.tex").write_text(significance_table(sig, args, len(tests)))
    (OUT_DIR / "table_context.tex").write_text(context_main_table(avg, avg_ci, args))
    (OUT_DIR / "table_context_per_model.tex").write_text(context_per_model_table(per_model, per_model_ci, args))
    (OUT_DIR / "table_context_significance.tex").write_text(significance_table(
        ctx_sig, args, len(ctx_tests), all_metrics=CTX_TESTED, label=f"tab:{LABEL}_context_significance",
        columns_ref=f"tab:{LABEL}_context_per_model"))

    label = lambda s: str(CONFIG_NUMBER[s])
    with open(OUT_DIR / "results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "config"] + [f"{k}{x}" for k in all_metrics for x in ("", "_ci_low", "_ci_high")])
        for m, display, _ in MODELS:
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
                for k in all_metrics:
                    w.writerow([b, label(comp[0]), label(comp[1]), k] + [f"{v:.8g}" for v in results[(b, comp, k)]])

    ctx_cols = [k for k, _, _ in CTX_METRICS]
    with open(OUT_DIR / "context_results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "config"] + [f"{k}{x}" for k in ctx_cols for x in ("", "_ci_low", "_ci_high")])
        for m, display, _ in MODELS:
            for s in SELECTED:
                w.writerow([display, label(s)] + [f"{v:.4f}" for k in ctx_cols
                                                  for v in (per_model[(m, s)][k], *per_model_ci[(m, s)][k])])
        for s in SELECTED:
            w.writerow(["AVERAGE", label(s)] + [f"{v:.4f}" for k in ctx_cols for v in (avg[s][k], *avg_ci[s][k])])
    with open(OUT_DIR / "context_significance.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["block", "config", "reference", "metric", "diff", "ci_low", "ci_high", "p", "p_holm",
                    "significant", "family"])
        for t in ctx_tests:
            r = results[t]
            b, comp, k = t
            w.writerow([b, label(comp[0]), label(comp[1]), k] + [f"{v:.8g}" for v in r] + [r[4] < SIG_LEVEL, "holm"])
        for b, _ in blocks:  # single tests, uncorrected (as extra_comparisons.csv)
            for comp in EXTRA_COMPARISONS:
                for k in ctx_tested:
                    r = results[(b, comp, k)]
                    w.writerow([b, label(comp[0]), label(comp[1]), k] + [f"{v:.8g}" for v in r[:4]]
                               + ["", r[3] < SIG_LEVEL, "single"])

    log("\nContext-aware Hit, average over models (" + " / ".join(ctx_cols) + "):")
    for s in SELECTED:
        log(f"  cfg {label(s):>2}: " + " / ".join(f"{avg[s][k]:5.1f}" for k in ctx_cols))
    log("\nContext-aware Hit, average, paired vs plain (Holm over %d tests):" % len(ctx_tests))
    for comp in COMPARISONS:
        log(f"  {label(comp[0])} vs {label(comp[1])}: " + "  ".join(
            f"{k}: {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}] p_holm={r[4]:.3g}"
            for k in ctx_tested for r in [ctx_sig['Average'][comp][k]]))
    log("\nContext-aware Hit, Guidance vs ours, fix vs no fix (Average; single tests, uncorrected):")
    for comp in EXTRA_COMPARISONS:
        log(f"  {label(comp[0])} vs {label(comp[1])}: " + "  ".join(
            f"{k}: {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}] p={r[3]:.3g}" for k in ctx_tested
            for r in [results[('Average', comp, k)]]))
    log(f"{sum(results[t][4] < SIG_LEVEL for t in ctx_tests)} of {len(ctx_tests)} context tests significant after Holm")

    log("\nAverage over models (" + " / ".join(all_metrics) + "):")
    for s in SELECTED:
        log(f"  cfg {label(s):>2}: " + " / ".join(f"{avg[s][k]:5.1f}" for k in all_metrics))
    log("\nAverage, paired vs plain (Holm over %d tests):" % len(tests))
    for comp in COMPARISONS:
        log(f"  {label(comp[0])} vs {label(comp[1])}: " + "  ".join(
            f"{k}: {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}] p_holm={r[4]:.3g}"
            for k in all_metrics for r in [sig['Average'][comp][k]]))
    log("\nGuidance vs our method, fix vs no fix (Average; single tests, uncorrected):")
    for comp in EXTRA_COMPARISONS:
        log(f"  {label(comp[0])} vs {label(comp[1])}: " + "  ".join(
            f"{k}: {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}] p={r[3]:.3g}" for k in all_metrics
            for r in [results[('Average', comp, k)]]))
    n_sig = sum(results[t][4] < SIG_LEVEL for t in tests)
    log(f"\n{n_sig} of {len(tests)} tests significant after Holm")


if __name__ == "__main__":
    main()
