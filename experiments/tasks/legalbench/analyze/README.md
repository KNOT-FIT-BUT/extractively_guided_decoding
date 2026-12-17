# LegalBench result tables for the paper

`make_tables.py` builds the LegalBench (definition extraction) result tables for
the paper from the raw per-example outputs that `../run.py` writes to
`../results/`. It is adapted from `../../squad/analyze/make_tables.py`. The
method (configurations, columns, sanity checks, bootstrap CIs, paired
significance tests, Holm–Bonferroni, rounding) is the same, and
`../../squad/analyze/README.md` documents it in detail. This file lists only
what is specific to LegalBench.

```bash
cd experiments/tasks/legalbench/analyze
./make_tables.py                 # writes the .tex tables and .csv files listed below
./make_tables.py --help          # all options
python misalignment_evidence.py  # misalignment analysis, see below
```

## Outputs

| File | LaTeX label | Content |
|---|---|---|
| `table_main.tex` | `tab:legalbench_main` | One-column table: metrics averaged over the 6 models, with 95% bootstrap CIs. |
| `table_appendix.tex` | `tab:legalbench_per_model` | Appendix: per-model results, full-width `table*` with two halves. |
| `table_significance.tex` | `tab:legalbench_significance` | Appendix: paired bootstrap differences against plain decoding, Holm-corrected significance in bold. |
| `results.csv`, `significance.csv` | – | All numbers in machine-readable form. |
| `table_misalignment.tex` | `tab:misalignment_evidence` | Appendix: written by `misalignment_evidence.py` (see below). |
| `misalignment_evidence.csv` | – | All numbers computed by `misalignment_evidence.py`. |

Unlike SQuAD, there is **no** `table_main_without_qwen35.tex`: Qwen3.5-9B's
guidance result is not anomalous on LegalBench.
`EXCLUDED_FROM_SUBSET_AVERAGE = []` disables that table.

## LegalBench specifics

- **Data:** the `definition_extraction_cleaned` subset of `mdocekal/legalbench`,
  test split, 603 examples. All runs must contain the same examples in the
  same order (checked by the script).
- **Context field:** `text` (SQuAD: `context`).
- **EM<sub>norm</sub> is case-insensitive exact match** (`str.casefold()`
  only). This follows `normalize_answer` in
  `extractivelyguidedgeneration/experiments/legalbench/legalbench.py`, which
  only case-folds (unlike the SQuAD normalisation). EM and EM<sub>norm</sub>
  are therefore almost the same here.
- **Guidance grammar:** a pure "substring of the context" regex, the same as
  SQuAD.
- Per-model scores move in steps of 100/603 ≈ 0.166 pp.
- The main table uses `\tabcolsep` 2.2pt (SQuAD 2.5pt), because LegalBench has
  more 100.0 values, which are wider.
- Qwen3.5-9B has no `generation_config.json`, so its *default* and *greedy*
  runs are the same (see the SQuAD README).

## Misalignment analysis (`misalignment_evidence.py`)

This script explains why EGD **without** the misalignment fix collapses on
SQuAD but not on LegalBench. Without the fix, the suffix automaton is built
over the token IDs of the tokenized context, so an answer can be produced only
if it starts and ends on a token boundary of that tokenization. The script
reads the SQuAD and LegalBench outputs of plain decoding and EGD with and
without the fix (`../../squad/results/` and `../results/`) and tests four
claims (C1–C4, listed in its docstring): answer reachability per tokenizer,
how much of the EM difference comes from unreachable answers, where words can
start without a leading space, and whether the no-fix gains on LegalBench come
from quoted spans. Paired bootstrap: 1,000,000 resamples, seed 42.

It needs the tokenizers of the six models in a local Hugging Face hub cache
(default `~/.cache/huggingface/hub`; set `EGD_HF_HUB_CACHES` to a list of
directories separated by `os.pathsep` to search others). For each model the
first cached snapshot (in sorted order) that contains `tokenizer.json` is used.

## Other script

`../check_bias.py <output.jsonl>` checks how much of EM<sub>norm</sub> comes
from the capitalisation of the first letter of the prediction, and prints the
share of gold answers starting with a lower-case letter in the original and
the cleaned dataset subset. It is not used for any table.
