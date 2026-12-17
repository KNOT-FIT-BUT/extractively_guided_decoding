# SQuAD result tables for the paper

`make_tables.py` builds the SQuAD result tables for the paper directly from the
raw per-example outputs that `../run.py` writes to `../results/`.

```bash
cd experiments/tasks/squad/analyze
./make_tables.py                 # writes the .tex tables and .csv files listed below
./make_tables.py --help          # all options
```

Inputs:

- `--results_dir` (default `../results`): one `output.jsonl` per model and
  configuration, in the directory layout written by `../run.py`
  (`<model>/ext_dec_<bool>/.../guidance_<bool>/output.jsonl`).
- `../evaluation_*/*.csv`: the summary CSVs printed by `../run.py`
  (redirected stdout). They are used only for the cross-check described in
  [Sanity checks](#sanity-checks).

The script exits with a non-zero code if any sanity check fails (details are
printed to stderr).

## Outputs

| File | LaTeX label | Content |
|---|---|---|
| `table_main.tex` | `tab:squad_main` | One-column table: metrics averaged over the 6 models, with 95% bootstrap CIs. |
| `table_main_without_qwen35.tex` | `tab:squad_main_without_qwen35` | Appendix: the main table averaged over the 5 models without Qwen3.5-9B (whose guidance result is anomalous, see the last section). The excluded models are set by `EXCLUDED_FROM_SUBSET_AVERAGE`. |
| `table_appendix.tex` | `tab:squad_per_model` | Appendix: the same table broken down per model, with 95% bootstrap CIs. Full-width `table*` with two halves of three models side by side. |
| `table_significance.tex` | `tab:squad_significance` | Appendix: paired bootstrap differences against plain decoding, per model and averaged, Holm-corrected significance in bold. Full-width `table*`, two halves side by side. |
| `results.csv` | – | All numbers in machine-readable form: value, CI lower/upper bound, number of examples and data source for each model × configuration, plus the `AVERAGE` and `AVERAGE_WITHOUT_Qwen3.5-9B` rows. |
| `significance.csv` | – | Every paired comparison: difference, CI, raw and Holm-adjusted p-value. |

The `.tex` files need `booktabs` and `pifont` in the preamble. They define
`\cmark`, `\xmark` and `\ci{lower}{upper}` with `\providecommand`, so the
look of the intervals can be changed in one place by defining `\ci` in the
paper preamble before the tables are included.

## What is in the tables

**Models** (in this order): Qwen2.5-0.5B, Llama-3.2-3B, Qwen3.5-9B,
GPT-OSS-20B, Olmo-3.1-32B-Instruct, Llama-3.3-70B. Each is evaluated on the
same 2000 SQuAD validation questions (`--limit 2000`, the default of
`../run.py`).

**Configurations.** Rows are sorted by the configuration number, i.e. the
index in the grid in `../run.py` (`CONFIGURATIONS`). Case folding,
case-insensitive matching, speculation and few-shot prompting are off in all
of them.

| # | EGD | Decoding | Fix | Guidance | Meaning |
|---|---|---|---|---|---|
| 0 | ✗ | default | ✗ | ✗ | Plain decoding with the model's default generation config |
| 2 | ✗ | greedy | ✗ | ✗ | Plain greedy decoding (`--disable_sampling`) |
| 4 | ✓ | default | ✗ | ✗ | Extractively guided decoding (`--ext_dec`) |
| 5 | ✓ | default | ✓ | ✗ | EGD + tokenization misalignment fix (`--fix_misalignment`) |
| 8 | ✓ | greedy | ✗ | ✗ | EGD, greedy |
| 9 | ✓ | greedy | ✓ | ✗ | EGD, greedy + misalignment fix |
| 16 | ✗ | greedy | ✗ | ✓ | Constrained decoding baseline with the `guidance` library (`--guidance`); always greedy, see below |

To show a different set of configurations, edit `SELECTED` (and
`GROUP_BREAKS`, which places the horizontal rules) at the top of the script.

### Decoding column: *default* vs. *greedy*

*default* means the model's own generation configuration (no
`--disable_sampling`). This is the intended "out-of-the-box" setting, not
"sampling". *greedy* means `--disable_sampling`.

### What *default* means per model

Without `--disable_sampling`,
`extractivelyguidedgeneration/experiments/squad/squad.py` calls
`generate(do_sample=model.generation_config.do_sample)`, so the decoding comes
from each model's `generation_config.json` on the Hugging Face Hub. At the
time of the experiments these were:

| Model | `do_sample` | Sampling parameters |
|---|---|---|
| Qwen2.5-0.5B-Instruct | true | T=0.7, top-p=0.8, top-k=20, repetition penalty 1.1 |
| Llama-3.2-3B-Instruct | true | T=0.6, top-p=0.9 |
| **Qwen3.5-9B** | **— (no `generation_config.json` in the repo)** | **greedy** (Transformers default `do_sample=False`) |
| gpt-oss-20b | true | none set → Transformers defaults T=1.0, top-p=1.0, top-k=50 |
| Olmo-3.1-32B-Instruct | true | T=0.6, top-p=0.95 |
| Llama-3.3-70B-Instruct | true | T=0.6, top-p=0.9 |

As a consequence, configurations that differ only in `--disable_sampling`
(0 vs 2, 4 vs 8, 5 vs 9) give identical predictions for Qwen3.5-9B. **For
Qwen3.5-9B the "default" rows are greedy runs** (noted in the appendix table
caption).

The **guidance baseline (configuration 16) is always greedy**: `squad.py`
calls guidance's `lark()` without a temperature, so it runs at temperature 0,
and `--disable_sampling` is not used on that code path. The tables therefore
show *greedy* in the Decoding column for it, and its paired reference is plain
greedy decoding (configuration 2).

### Metrics

All metrics are in %, recomputed from `prediction`, `answers` and `context`
of every record:

- **EM** – the prediction is exactly equal to one of the gold answers.
- **EM<sub>norm</sub>** – exact match after the official SQuAD v1.1
  normalisation (lower-casing, removing punctuation, the articles
  *a/an/the* and extra whitespace).
- **Sub.** – the prediction is a substring of the context (after NFC unicode
  normalisation; an empty prediction does not count). Because empty
  predictions do not count, constrained decoding (EGD and guidance) can score
  below 100.

**Averages** in the main table are macro averages: the mean of the six per-model
scores. Every model has the same number of questions, so this equals the mean
over all model × question pairs.

**Bold** marks the best value in each column (in the appendix, per model and
column). Ties are all bold.

## Sanity checks

For every model × configuration the script:

1. Recomputes the three metrics with its own implementation of the metric
   definitions (see `squad_normalize`, `is_substring`, `score_record`).
2. Compares the recomputed per-example values with the flags stored in each
   record (`is_correct`, `is_correct_norm`, `is_substring`). Disable with
   `--no_flag_check`.
3. Compares the recomputed aggregate with the corresponding row in
   `../evaluation_*/*.csv` (tolerance 0.051 percentage points,
   `--csv_tolerance`).
4. Checks that every run contains the same questions in the same order.
   This is also required for the paired bootstrap (below).

If a configuration has no `output.jsonl` but has a CSV row, the CSV value is
used, a warning is printed, and no confidence interval is shown for it.
Lines of an `output.jsonl` that are not valid JSON are skipped with a warning.

## Confidence intervals (bootstrap)

The super- and subscripts are the upper and lower bound of a **95% percentile
bootstrap confidence interval**:

1. Draw 2000 question indices with replacement (one bootstrap resample of the
   test set).
2. Compute the metric on that resample.
3. Repeat 10,000 times (`--n_boot`) and take the 2.5th and 97.5th percentiles
   (`--ci_level`).

A single fixed set of resampling indices (`--seed`, default 42) is used for
all runs, so the intervals are reproducible.

- **Per-model CIs** (appendix) resample that model's 2000 questions.
- **Averaged CIs** (main table) resample the questions *jointly* for all
  models: for each question the score is averaged over the six models, and that
  per-question vector is bootstrapped. This measures uncertainty from *which
  questions were sampled*, with the set of six models held fixed. It does not
  measure uncertainty from *which models were chosen*, so these intervals are
  narrower than the per-model ones.

### How to read overlapping intervals

These CIs describe each number on its own. Overlapping CIs of two
configurations do **not** mean the difference between them is insignificant.
Both configurations are evaluated on the same questions with the same model,
so their errors are strongly correlated, and the uncertainty of the
*difference* is much smaller than the separate intervals suggest. Answering
"is configuration A better than B?" needs a paired test, described next.

## Paired bootstrap (comparing two configurations)

### Toy example

Take one model, two configurations A (e.g. EGD + fix) and B (plain
decoding), and a test set of only 6 questions. 1 = correct, 0 = wrong:

| Question | A | B | d = A − B |
|---|---|---|---|
| q1 (easy) | 1 | 1 | 0 |
| q2 (easy) | 1 | 1 | 0 |
| q3 (hard) | 0 | 0 | 0 |
| q4 (hard) | 0 | 0 | 0 |
| q5 | 1 | 0 | **+1** |
| q6 (easy) | 1 | 1 | 0 |
| **Accuracy** | 66.7% | 50.0% | **+16.7** |

A bootstrap resample draws 6 questions *with replacement*. "Paired" means
that **A and B are scored on the same drawn questions**:

| Resample | Drawn questions | A | B | A − B |
|---|---|---|---|---|
| 1 | q1, q3, q3, q4, q5, q6 | 50.0% | 33.3% | +16.7 |
| 2 | q1, q2, q2, q6, q6, q3 | 83.3% | 83.3% | 0.0 |
| 3 | q5, q5, q4, q1, q2, q3 | 66.7% | 33.3% | +33.3 |

Two things to notice:

1. **A and B each swing a lot** (A goes from 50% to 83%) because each
   resample has a different mix of easy and hard questions. This swing is
   what the separate intervals in the main and appendix tables show.
2. **The difference barely depends on that mix.** Easy questions (both right)
   and hard questions (both wrong) contribute 0 to `d`. The difference depends
   only on how many copies of q5, the one question where the two
   configurations *disagree*, were drawn. It can never be negative, because
   there is no question where B wins.

If A and B were resampled *independently* (unpaired), A could get resample 1
(50%) and B resample 2 (83%), giving A − B = −33. That would suggest A might be
worse, but only because A was evaluated on harder questions than B. Pairing
removes this artefact.

Repeat this many times and collect the differences:

- **95% CI of the difference** = their 2.5th and 97.5th percentiles. If it
  excludes 0, the difference is significant at the 5% level.
- **Two-sided p-value** = `2 · min(P(diff ≤ 0), P(diff ≥ 0))` over the
  resamples.

In the toy example, a resample has difference 0 whenever q5 is not drawn,
which happens with probability (5/6)^6 ≈ 33%. So p ≈ 0.67, not significant,
and rightly so: the whole +16.7 point advantage rests on a single question.
On real data with 2000 questions, a consistent advantage on many disagreeing
questions gives a narrow interval away from 0.

**Average over models.** For the averaged comparison, `d` of each question is
first averaged over the six models, e.g. A − B = (+1, 0, 0, 0, +1, 0) on
one question gives d = 2/6. That per-question vector is then resampled the
same way. It answers whether A beats B on average over these six models,
accounting for which questions happened to be in the test set.

### Significance table (`table_significance.tex`)

Each method is compared with plain decoding that uses the same effective
decoding (default or greedy), so the comparison isolates the effect of the
method:

| Configuration | Reference |
|---|---|
| 4: EGD | 0: plain decoding |
| 5: EGD + fix | 0: plain decoding |
| 8: EGD, greedy | 2: plain greedy decoding |
| 9: EGD, greedy + fix | 2: plain greedy decoding |
| 16: guidance (greedy) | 2: plain greedy decoding |

For each of the 7 blocks (average + 6 models), the 5 comparisons and the
3 metrics, the table reports the difference in percentage points with its
95% paired bootstrap CI. That makes 105 tests. The p-values are corrected
with **Holm–Bonferroni** over all 105 tests, and a difference is **bold** if
its corrected p < 0.05. Raw and corrected p-values are in `significance.csv`
(at full precision). To change the comparisons, edit `COMPARISONS` at the top
of the script.

The p-value is the "CI inversion" one, so a raw p < 0.05 corresponds exactly
to a 95% CI that excludes 0.

**Resamples for the significance tests: 1,000,000** (`--n_boot_sig`; the CIs
in the other tables use 10,000). Holm multiplies small raw p-values by up to
105. With 10,000 resamples, a raw p of about 0.0005 rests on only about 5
resamples, so decisions near the threshold could flip between seeds; 1,000,000
resamples make them stable. This is cheap because the per-question difference
takes only a few distinct values (−1/0/1 for one model, multiples of 1/6 for
the average). Resampling questions is therefore exactly equivalent to drawing
multinomial counts of those values (`Bootstrap.paired`).

## Known anomaly: Qwen3.5-9B guidance baseline

With Qwen3.5-9B, the guidance baseline scores far below plain greedy decoding
on EM. On questions where the model's free greedy answer is already a
substring of the context, guidance reproduces that answer much less often
than for the other models, and its answers are longer.

A likely cause, not proven: guidance reuses its KV cache by cropping it to the
shared token prefix, but Transformers' `crop()` leaves linear-attention layers
untouched (`cache_utils.py`: "We don't crop the linear attention cache"), and
Qwen3.5-9B has 24 such layers out of 32.

guidance is used as an off-the-shelf baseline, so the result is reported as
it is. `table_main_without_qwen35.tex` gives the model average without
Qwen3.5-9B.
