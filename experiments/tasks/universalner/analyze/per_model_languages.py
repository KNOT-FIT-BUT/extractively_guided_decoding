"""UniversalNER: F1 and strict F1 per model and language (greedy decoding), and the header-line
artifact that explains the decreases for Danish, Tagalog and Cebuano.

Point estimates (no bootstrap) for plain greedy decoding (config 2) and our method with
greedy decoding and the fix (config 9), with the difference ours - plain, and the rank of
each language within each model (1 = highest plain score). Uses the metric code of
make_tables.py.

Header artifact: some models start the output with a header line "type,entity", which the
prompt forbids (Llama-3.2-3B directly, Qwen2.5-0.5B after a "```csv" code fence). Under our
constraint the comma opens a constrained span, so the header becomes "type,<copied text>", and
the model often keeps a non-entity label ("type", "name", ...) on the following lines, which
the parser skips. Code-fence lines are ignored. Per configuration we count
  * header      -- % of outputs whose first line starts with "type,";
  * header_lost -- % of outputs with the header AND a later line of the form "<label>,<text>"
                   whose label is not PER, ORG or LOC (its entity is lost).

Groups: every language, "other" (the nine languages other than Danish, Tagalog and Cebuano,
pooled at corpus level) and "all".

    python per_model_languages.py
Writes per_model_languages.csv and table_header_artifact.tex.
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_tables as mt  # noqa: E402

CONFIGS = {"plain": mt.SELECTED[1], "ours": mt.SELECTED[5]}
FOCUS = ("da", "tl", "ceb")
KEYS = mt.COUNTS + ["ngold", "n", "header", "header_lost"]


def main():
    tokens = mt.load_tokens()
    groups = {l: [l] for l in mt.LANGUAGES}
    groups["other"] = [l for l in mt.LANGUAGES if l not in FOCUS]
    groups["all"] = list(mt.LANGUAGES)
    rows = []
    for mdir, disp in mt.MODELS:
        per_lang = {}
        for name, sel in CONFIGS.items():
            for r in mt.load_jsonl(mt.output_path(mdir, sel)):
                toks, gold = next(iter(tokens[(r["lang_code"], r["text"])]))
                assert list(gold) == r["reference"]
                c = mt.sentence_counts(r, toks)
                acc = per_lang.setdefault(r["lang_code"], {}).setdefault(name, {k: 0 for k in KEYS})
                for k in mt.COUNTS + ["ngold"]:
                    acc[k] += c[k]
                lines = [l.strip() for l in (r["prediction"] or "").splitlines()
                         if l.strip() and not l.strip().startswith("```")]
                header = bool(lines) and lines[0].lower().startswith("type,")
                lost = any("," in l and l.split(",", 1)[0].strip().upper() not in ("PER", "ORG", "LOC")
                           for l in lines[1:])
                acc["n"] += 1
                acc["header"] += header
                acc["header_lost"] += header and lost
        model_rows = []
        for g, langs in groups.items():
            row = {"model": disp, "group": g, "n_sent":
                   sum(per_lang[l]["plain"]["n"] for l in langs),
                   "n_gold": sum(per_lang[l]["plain"]["ngold"] for l in langs)}
            for name in CONFIGS:
                d = {k: sum(per_lang[l][name][k] for l in langs) for k in KEYS}
                m = mt.ratios(*(float(d[k]) for k in ("tp", "npred", "ngold", "nsub", "nents", "nunpl")))
                row[f"p_{name}"] = round(float(m["precision"]), 1)
                row[f"r_{name}"] = round(float(m["recall"]), 1)
                row[f"ps_{name}"] = round(float(m["precision_strict"]), 1)
                row[f"tp_{name}"] = d["tp"]
                row[f"npred_{name}"] = d["npred"]
                row[f"f1_{name}"] = round(float(m["f1"]), 1)
                row[f"f1s_{name}"] = round(float(m["f1_strict"]), 1)
                row[f"fp_placed_{name}"] = d["npred"] - d["tp"]
                row[f"unplaceable_{name}"] = d["nunpl"]
                row[f"header_{name}"] = round(100 * d["header"] / d["n"], 1)
                row[f"header_lost_{name}"] = round(100 * d["header_lost"] / d["n"], 1)
            row["d_f1"] = round(row["f1_ours"] - row["f1_plain"], 1)
            row["d_f1s"] = round(row["f1s_ours"] - row["f1s_plain"], 1)
            model_rows.append(row)
        langs_only = [r for r in model_rows if r["group"] in mt.LANGUAGES]
        for key in ("f1_plain", "f1s_plain"):
            for rank, row in enumerate(sorted(langs_only, key=lambda x: -x[key]), 1):
                row[f"rank_{key}"] = rank
        rows += model_rows
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(HERE / "per_model_languages.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    write_table(rows)


def fmt(x, signed=False):
    x = round(x, 1) + 0.0  # avoid "-0.0"
    s = f"{x:+.1f}" if signed and x != 0 else f"{x:.1f}"
    return s.replace("-", "$-$")


def write_table(rows):
    cols = list(FOCUS) + ["other"]
    names = {"da": "Da", "tl": "Tl", "ceb": "Ceb", "other": "Oth."}
    get = {(r["model"], r["group"]): r for r in rows}
    gold = {g: next(r["n_gold"] for r in rows if r["group"] == g) for g in cols}
    head = " & ".join(names[c] for c in cols)
    lines = [
        "% Generated by per_model_languages.py",
        "\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{l" + "rrrr" * 4 + "}", "\\toprule",
        " & \\multicolumn{4}{c}{Header, plain (\\%)} & \\multicolumn{4}{c}{Header + wrong labels, ours (\\%)}"
        " & \\multicolumn{4}{c}{$\\Delta$ F1} & \\multicolumn{4}{c}{$\\Delta$ F1\\textsubscript{s}} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}\\cmidrule(lr){14-17}",
        "Model & " + " & ".join([head] * 4) + " \\\\", "\\midrule",
    ]
    for _, disp in mt.MODELS:
        cells = [fmt(get[(disp, c)]["header_plain"]) for c in cols]
        cells += [fmt(get[(disp, c)]["header_lost_ours"]) for c in cols]
        cells += [fmt(get[(disp, c)]["d_f1"], True) for c in cols]
        cells += [fmt(get[(disp, c)]["d_f1s"], True) for c in cols]
        lines.append(f"{disp} & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule", "\\end{tabular}",
        "\\caption{UniversalNER, greedy decoding: the header-line artifact per model for Danish (Da), Tagalog (Tl), "
        "Cebuano (Ceb) and the other nine languages pooled (Oth.). \\textit{Header, plain}: share of unconstrained "
        "outputs that start with the header line \\texttt{type,entity}, which the prompt forbids (possibly after a "
        "Markdown code fence). \\textit{Header + wrong labels, ours}: share of outputs of our method (with the fix) that "
        "start with the header and in which later lines carry a label other than PER, ORG or LOC, e.g., "
        "\\texttt{type,Herod} instead of \\texttt{PER,Herod}; the evaluation reads entities only from lines labelled "
        "PER, ORG or LOC, so these entities count as missed. The same share for unconstrained outputs is at most "
        + fmt(max(r["header_lost_plain"] for r in rows if r["group"] in cols))
        + "\\% (maximum over the models and the four language groups). "
        "$\\Delta$: our method (with the fix) minus plain decoding (point estimates). "
        "Gold entities: "
        + ", ".join(f"{names[c]} {gold[c]:,}".replace(",", "{,}") for c in cols) + ".}",
        "\\label{tab:universalner_header}", "\\end{table*}", "",
    ]
    (HERE / "table_header_artifact.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
