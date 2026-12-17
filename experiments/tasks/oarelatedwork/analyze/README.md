# OARelatedWork: result tables and analyses

Scripts that turn the OARelatedWork generations and their LLM-judge evaluations into the
paper's tables. They cover configurations 0, 2, 4, 5, 8, 9 and 16 of `../run.py`, the six
paper models and 563 papers, plus the prompt-only ablation (configuration 17). The table
template is the same as in `squad/analyze`, `legalbench/analyze`, `factsgroundingpublic/analyze`
and `oarelatedwork_anchors_analyze`.

## Outputs

| script | outputs |
|---|---|
| `make_tables.py` | `table_main.tex` (`tab:oarw_main`: True, Stmts), `table_appendix.tex` (`tab:oarw_per_model` + `_cont`: all metrics per model), `table_significance.tex` (`tab:oarw_significance`: True and Stmts vs plain decoding, 70 tests, Holm), `results.csv`, `significance.csv`, `extra_comparisons.csv` (single tests: Guidance vs ours 9 / 8, fix vs no fix), `zero_statements.csv` (responses without statements; True without the repaired judgements) |
| `make_tables.py` (configuration 17) | `table_prompt_only.tex` (`tab:oarw_prompt_only`: True of 2 / 17 / 8 / 9 and the differences 17-2, 8-17, 9-17), `prompt_only.csv` (all metrics of 2 / 17 / 8 / 9 with CIs), `prompt_only_significance.csv` (the three differences: True and Stmts with Holm, True_j and Fail uncorrected) |
| `ext_spans.py` | `ext_spans.csv`: closed `<ext>` spans per run, the share that is verbatim in the material, and the responses without any `<ext>` tag |
| `ext_tag_table.py` | `table_ext_tags.tex` (`tab:oarw_ext_tags`): share of responses without any `<ext>` tag, per model and configuration (reads `ext_spans.csv`) |
| `output_lengths.py` | `output_lengths.csv`: median words, share at the 4,096-token limit, share of degenerate responses |
| `constraint_probe.py`, `probe_summary.py` | constraint probe (see below), `probe_summary.csv` |

Run from this directory:

    python make_tables.py --merged <merged results directory> > make_tables.log 2>&1   # bootstrap with 1M resamples; a few minutes
    python ext_spans.py <merged results directory>
    python ext_tag_table.py                        # after ext_spans.py
    python output_lengths.py <merged results directory>

`make_tables.py` options: `--merged` (required, see Inputs), `--n_boot` (CI resamples, default 10,000), `--n_boot_sig` (test
resamples, default 1,000,000), `--ci_level` (default 95), `--seed` (default 42).

## Inputs

- Generated sections of configurations 0-16: the merged results directory given by `--merged`
  (`<model>/<flag directories>/output.jsonl`, the layout `../run.py` writes).
- Generated sections of configuration 17: the `tagged_prompt_True` directories of `../results`.
- Judgements: `../judge_results_final/judgements.jsonl` (configurations 0-16) and
  `../judge_batch_c17/judgements_17.jsonl` (configuration 17). One JSON object per line with
  `custom_id` (`{model}_{config_number}_{record_number}`), `model`, `config_number`,
  `record_number`, `statements` (each with a `classification`) and an optional `repaired` flag.
  The judge prompt and settings are in `../eval/` (judge model gemma-4-31B-it-AWQ). The judge
  extracts the factual statements of a section and classifies each against the paper and the
  cited papers as True, True but wrong citation, Unverifiable or False.

`make_tables.py` asserts that every generated response is judged, every judgement belongs to
a generated response, and all runs cover the same papers. Judgements marked `repaired` are
judge outputs that ended in a repetition loop and were parsed from their valid prefix. They
are kept; `zero_statements.csv` reports True without them as a sensitivity check.

The prompt of our method (4, 5, 8, 9) and of Guidance (16) additionally asks the model to wrap
verbatim text in `<ext>` tags. Plain decoding (0, 2) uses the original prompt, i.e. the model
without any extractive tooling. Configuration 17 uses the tagged prompt with plain greedy
decoding and no constraint (`run.py` flag `tagged_prompt`; results in an extra
`tagged_prompt_True` directory level).

## Metrics

Per response, then averaged over responses (each paper weighs the same) and over models:

- **True** (main): share of the response's statements classified True. A response without any
  statement scores 0. Such responses are almost always failed generations (repetition loops,
  copies of the input, refusals, empty outputs); excluding them would reward failing.
- **Stmts**: number of statements per response.
- **True_j**: True over responses with at least one statement only.
- **Cit.**, **False**, **Unver.**: shares classified True but wrong citation, False,
  Unverifiable (responses with statements only).
- **Fail**: share of responses without any statement.

Bootstrap as in the other tasks: count-weight resampling of the papers, with the same
resamples for all models and configurations. CIs use 10,000 resamples, tests 1,000,000.
Holm-Bonferroni covers the 70 tests of the significance table. Configuration 17 is kept out
of that family; its three comparisons (17 vs 2: effect of the prompt; 8 and 9 vs 17: effect
of the constraint with the prompt held fixed) form their own Holm family over True and Stmts.
Because the resamples do not depend on the set of runs, adding configuration 17 does not
change the other outputs.

## Constraint probe (configuration 8, no fix)

Without the misalignment fix, the `<ext>` start tag is recognized only when the model emits it
as the tag's own token sequence, so the constraint may never switch on. The probe measures how
often it does (same analysis as `../../factsgroundingpublic/analyze/README.md`).

`constraint_probe.py MODEL OUT_PREFIX [--limit 100] [--shard k --num_shards K] [--sdpa_chunked]`
runs the experiment's generation script (`oa_related_work.py`, unchanged) with the arguments
`run.py` builds for configuration 8 (4-bit loading for Olmo-3.1-32B-Instruct and Llama-3.3-70B;
`device_map="auto"` over the visible GPUs for the 70B model) on the script's own random sample
(the first `--limit` indices of `random.Random(42).shuffle`). A hook on the logits processor
records per example:

- **activated**: the processor applied a mask at least once;
- **intervened**: the model's top token was masked out at least once. With greedy decoding, an
  example that was never intervened equals the output of the same prompt without a constraint.

`--sdpa_chunked` adds `--disable_flash_attention --prefill_chunk_size 8192` for long prompts that
fail with flash attention; such stats lines carry `"sdpa_chunked": true`. Runs resume from
`OUT_PREFIX.jsonl`, and stats are appended to `OUT_PREFIX.stats.jsonl`.

`probe_summary.py` combines the shards in `probe_runs/<model>_s<k>of<K>.{jsonl,stats.jsonl}`
(last stats line per record), checks that the hook saw one step per generated token, and
compares the outputs with the stored configuration-8 outputs. Output: `probe_summary.csv`.
Re-generated outputs can differ from the stored ones when they are produced on different GPUs
or with a different attention kernel, so the reproduction share is not expected to be 100%.

Launch scripts (start them from this directory; all jobs resume from `probe_runs/`):

| script | purpose |
|---|---|
| `run_constraint_probes.sh` | fresh start: clears `probe_runs/`, runs the 70B model as two shards on two GPU pairs and the other models from a queue on single GPUs |
| `dispatch.sh "<pids>"` | starts the single-GPU jobs on whichever GPU of `GPUS` is free; optionally waits for the given PIDs |
| `retry_failed.sh` | re-runs the shards listed in its `ALL_JOBS` (Llama-3.3-70B, Olmo-3.1-32B, Llama-3.2-3B) until they finish, up to `MAX_RETRIES` times; edit `ALL_JOBS` for other models |

GPU indices come from environment variables: `GPUS` (default `0 1 2 3 4 5 6`) for
`dispatch.sh` and `retry_failed.sh`; `PAIR_GPUS` (default `0,1 2,3`) and `WORKER_GPUS`
(default `4 5 6`) for `run_constraint_probes.sh`. A GPU counts as free when it uses less than
2 GB. `retry_failed.sh` also reads `MAX_RETRIES` (default 20), `PROBE_FLAGS` (e.g.
`--sdpa_chunked`), `LOG` and `SELECT` (names of the models to run). Then:

    python probe_summary.py <merged results directory>
