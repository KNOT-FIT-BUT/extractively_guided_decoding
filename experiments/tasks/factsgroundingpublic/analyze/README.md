# FactsGrounding result tables

`make_tables.py` builds the FactsGrounding tables of the paper from the raw judge responses.
It uses the same template as `../../squad/analyze/` (configurations 0/2/4/5/8/9/16, the
Decoding column, bootstrap CIs, paired tests with Holm–Bonferroni, half-up rounding); see
`../../squad/analyze/README.md` for these details. This file covers only what is specific to
FactsGrounding.

```bash
cd experiments/tasks/factsgroundingpublic/analyze
python make_tables.py     # numpy only; a few minutes
python by_category.py     # per domain and task type
```

`make_tables.py` options: `--n_boot` (CI resamples, default 10,000), `--n_boot_sig` (paired-test
resamples, default 1,000,000), `--ci_level` (default 95), `--seed` (default 42), `--decimals` (default 1).

## Inputs

Paths are relative to `factsgroundingpublic/`. They are produced by `run.py`, `results/merge.py`
and the judging pipeline in `eval/` (see `../eval/README.md`).

| File | Content |
|---|---|
| `results/merged_0_2_4_5_8_9_16.jsonl` | The judged responses (`merge.py --config 0 2 4 5 8 9 16`) |
| `eval/{quality,grounding}/<judge>/api_results.jsonl` | Raw judge responses |
| `eval/grounding/evaluation.csv` | Scores of `eval/grounding/evaluate.py`, used as a cross-check |
| `results/merged_17.jsonl` | Responses of configuration 17 (`merge.py --config 17`) |
| `eval/c17/{quality,grounding}/<judge>/api_results.jsonl`, `eval/c17/grounding/evaluation_17.csv` | The same for configuration 17, judged separately with the same pipeline |

The data set has 856 examples (FACTS Grounding public set); every run covers the same records.
The judges are gpt-oss-20b and gemma-4-31B-it-AWQ. The script checks that all values of both
`evaluation.csv` files are reproduced exactly and stops otherwise.

## Outputs

| File | Content | Label |
|---|---|---|
| `table_main.tex` | Grounding score (both judges, each judge alone), average of the 6 models | `tab:factsgrounding_main` |
| `table_appendix.tex` | The same per model (`table*`, two halves) | `tab:factsgrounding_per_model` |
| `table_significance.tex` | Paired bootstrap Δ vs plain decoding with the same Decoding, Holm over 105 tests | `tab:factsgrounding_significance` |
| `table_prompt_only.tex` | Prompt-only ablation: configurations 2, 17, 8, 9 and Δ 17−2, 8−17, 9−17, average and per model | `tab:factsgrounding_prompt_only` |
| `results.csv` | All scores with CIs, including quality pass rates (not in the tables) | |
| `significance.csv` | The 105 tests of the significance table | |
| `extra_comparisons.csv` | Single uncorrected paired tests: guidance vs our method (greedy, with / without fix), fix vs no fix | |
| `prompt_only.csv` | Configurations 2, 17, 8, 9: all scores with CIs | |
| `prompt_only_significance.csv` | The 63 tests of the prompt-only ablation (own Holm family) | |

Configuration 17 is kept out of the main tables and their Holm family. The bootstrap resamples
do not depend on the set of runs, so adding it does not change the other outputs.

## Metrics

Re-implemented from the raw judge responses with the semantics of `../eval/grounding/evaluate.py`
(FACTS Grounding starter notebook):

- **Quality**: passes iff at least one judge with a usable verdict did not rate Instruction
  Following as "Major Issue(s)".
- **Grounding (Both)**: 0 if quality fails; otherwise the mean of the available grounding
  verdicts (a verdict is True iff every sentence is labelled `supported` or `no_rad`), so 0, 0.5
  or 1 per response; 0 if no grounding verdict exists.
- **Grounding (GPT-OSS / Gemma)**: that judge alone: 0 if it fails quality, otherwise its
  grounding verdict. A response is left out if this judge has no usable verdict.

## Bootstrap

All metrics are sums over counts, so each resample recomputes them from count weights: n examples
drawn with replacement, expressed as multinomial counts (equivalent to index resampling). All runs
share the resamples, and the average over models resamples the same examples for all models.

## Per domain and task type

`by_category.py` uses the scoring of `make_tables.py` (grounding, both judges, averaged over the
six models) per dataset `domain` and per task type (`high_level_type` and `type`), with 95% CIs
from 10,000 resamples of the category's examples (seed 42).

| File | Content | Label |
|---|---|---|
| `table_domains.tex` | Per domain | `tab:factsgrounding_domains` |
| `table_task_types.tex` | Per `high_level_type`, with its `type`s indented | `tab:factsgrounding_task_types` |
| `by_category.csv` | All categories; also gains of 8, 9, 16 over plain greedy (2) with paired CIs | |
| `table_prompt_only_categories.tex` | Prompt-only ablation per category (2, 17, 8, 9 and paired Δ); not in the paper | `tab:factsgrounding_prompt_only_categories` |
| `by_category_prompt_only.csv` | The same as CSV | |

The *All* row has the same point values as the main table. Its CIs come from the script's own
resamples and can differ from `make_tables.py` in the last digit.

## Prompt-only ablation (configuration 17)

Configuration 17 uses the tagged prompt of our method (the `<ext>` instructions of configurations
4/5/8/9) but decodes greedily without any constraint. Compared with configuration 2 (plain prompt,
greedy) it measures the effect of the prompt; configurations 8 and 9 against 17 measure the effect
of the constraint with the prompt held identical. It is configuration 17 of `../run.py`
(`--from_configuration 17 --to_configuration 18`), which passes `--tagged_prompt` to the generation
script. Its outputs get an extra `tagged_prompt_True/` level in the result path, and `merge.py`
maps them to configuration 17.

## Constraint probe (configuration 8 without the fix)

Without the fix, the `<ext>` start tag is recognized only when the model emits it as the tag's own
token sequence, so the constraint may never switch on. `constraint_probe.py` re-runs configuration 8
(greedy, no fix) with the generation script, arguments and model loading of the paper runs, on the
script's random sample (`--limit 100`, i.e. `dataset.shuffle(seed=42)`), with a recording hook on the
logits processor. Per example: *activated* = a mask was applied at least once; *intervened* = the
model's top token was masked out at least once. With greedy decoding, a response that was never
intervened equals what the model writes with the same prompt and no constraint.

```bash
./run_constraint_probes.sh [model ...]   # all six models by default; writes probe_runs/
python probe_summary.py                  # prints the table, writes probe_summary.csv
```

`run_constraint_probes.sh` runs one model per GPU (Llama-3.3-70B on two) and waits until the GPUs
are free; set the GPUs with the `GPUS` environment variable (see the script). `probe_summary.py` also
reports how often the re-run reproduces the stored output. Re-runs on other GPUs or attention
kernels can differ from the stored outputs; the counts describe the re-run, not the stored
responses. The activation rates are reported in the FactsGrounding appendix of the paper.

## Other scripts

- `judge_agreement.py`: agreement of the two judges (per-response agreement, Cohen's kappa,
  per-run Pearson r, Kendall tau of the configuration ranking). Needs scipy.
- `judge_coverage_check.py`: checks that the judge verdicts cover all records of the six models
  and that the sentences quoted by the grounding judge occur in the judged responses.
