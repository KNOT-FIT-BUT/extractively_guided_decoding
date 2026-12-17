# OARelatedWork-anchors: result tables and figures

Analysis of both subsets of the OARelatedWork-anchors task
(`../oarelatedwork_anchors_paragraph`, `../oarelatedwork_anchors_no_longer_than_32k`).
The table template is the same as in `squad/analyze`, `legalbench/analyze` and
`factsgroundingpublic/analyze`. The scripts read the `results/` directories and the
`evaluation_<model>.csv` files of the two task folders, so those runs must exist first.

## Task

Given a Text and an Anchor (a unique substring of the Text, often starting or ending in the
middle of a word), the model returns the verbatim span of the Text around the Anchor, extended
by about five words on each side (prompt in
`extractivelyguidedgeneration/experiments/oarelatedwork_anchors/`). Dataset
`mdocekal/oarelatedwork_anchors`, 1,200 examples per subset (`run.py` `DEFAULT_LIMIT`, after
`dataset.shuffle(seed=42)`):

| subset | text |
|---|---|
| `paragraphs` | a single paragraph |
| `no_longer_than_32k` | a document of at most 32,000 characters |

## Outputs

| script | outputs |
|---|---|
| `make_tables.py` | `table_main.tex` (`tab:oarw_anchors_main`: average over the six models, Hit and Sub per subset), `table_appendix.tex` (`tab:oarw_anchors_per_model` + `_cont`: Hit / Hit∞ / Sub per model), `table_significance.tex` (`tab:oarw_anchors_significance` + `_cont`: paired bootstrap vs plain decoding, 210 tests, Holm), `results.csv`, `significance.csv`, `extra_comparisons.csv` (single tests: Guidance vs ours 9 / 8, fix vs no fix 9 vs 8 and 5 vs 4) |
| `make_tables.py` (context tables) | `table_context.tex` (`tab:oarw_anchors_context`: Hit / Hit≥1 / Hit≥3 / AO), `table_context_per_model.tex` (`tab:oarw_anchors_context_per_model` + `_cont`), `table_context_significance.tex` (`tab:oarw_anchors_context_significance` + `_cont`: Hit≥1 / Hit≥3 vs plain decoding, 140 tests, own Holm family), `context_results.csv`, `context_significance.csv` (single tests have `family` = `single`) |
| `length_analysis.py` | `length_bins.csv`, `length_trend.csv`, `window_curve.csv` |
| `plot_length.py` | `figure_length.{pdf,tex}` (`fig:oarw_anchors_length`: Hit by text length and length-adjusted anchor position), `figure_window.{pdf,tex}` (`fig:oarw_anchors_window`: Hit by window limit) |
| `context_length.py` | `context_length_bins.csv`, `context_length_trend.csv`, `context_length_diffs.csv`: Hit≥1 / Hit≥3 / AO by text length and anchor position; per-bin paired differences |
| `plot_context_length.py` | `figure_context_length.{pdf,tex}` (`fig:oarw_anchors_context_length`): Hit≥1, Hit≥3 and AO by text length |
| `context_length_table.py` | `table_context_length.{tex,md}` (`tab:oarw_anchors_context_length`): Hit≥1 / Hit≥3 per length bin for configs 2, 8, 9 and the paired difference 9−8 (single tests, uncorrected) |
| `copy_behaviour.py` | `copy_behaviour.csv`: whole-text copies, token-limit stops, copies from the text start and copies away from the anchor |
| `anchor_alignment.py` | `anchor_alignment.csv`: Hit of configs 2, 8, 9 by whether the anchor starts / ends inside a word |
| `anchor_only_behaviour.py` | `anchor_only_behaviour.csv`: what the Hit predictions look like (whole-text copies, copies from the start, AO, exact-anchor share of AO) |
| `whole_copy_window.py` | `whole_copy_window.csv`: per length bin, share of texts whose whole text fits the Hit window, and whole-text copies / Hit≥3 of configs 2, 8, 9 |
| `whole_copy_table.py` | `table_whole_copy.{md,tex,csv}` (`tab:oarw_anchors_whole_copy`) and `table_whole_copy_by_length.{md,tex,csv}` (paragraph-only detailed version with the 9−8 differences) |
| `anchor_reachability.py` | `anchor_reachability.csv`: per model tokenizer, whether the Anchor, an anchor-only answer or a Hit can be produced without the fix (token-aligned), and AO / Hit of configs 2, 8, 9 split by that |

Run from this directory. Dependencies are numpy (and matplotlib for the plots);
`whole_copy_table.py` needs only the standard library; `anchor_reachability.py` needs the
project environment (`transformers` and the package) and the six tokenizers in the Hugging
Face cache (`~/.cache/huggingface/hub`; `EGD_HF_HUB_CACHES` replaces it with a list of cache directories
separated by `os.pathsep`).

    python make_tables.py              # 1M test resamples per subset; tens of minutes
    python length_analysis.py && python plot_length.py
    python context_length.py && python plot_context_length.py && python context_length_table.py
    python copy_behaviour.py; python anchor_alignment.py; python anchor_only_behaviour.py
    python whole_copy_window.py && python whole_copy_table.py   # after make_tables.py and context_length.py
    python anchor_reachability.py

`make_tables.py` options: `--n_boot` (default 10,000), `--n_boot_sig` (default 1,000,000),
`--ci_level` (default 95), `--seed` (default 42), `--decimals` (default 1).

## Data

- Configurations 0, 2, 4, 5, 8, 9 and 16 of `run.py`; six paper models; 1,200 examples per run,
  the same examples in every run.
- Some plain-decoding runs use a directory layout without the `guidance_False` level;
  `make_tables.py` reads the configuration from the flags in the path.
- **Token limits differ on `no_longer_than_32k`:** Olmo-3.1-32B-Instruct was run with that
  `run.py`'s default of 512 new tokens, the other five models with `--max_new_tokens 4096`.
  The limit can cut long outputs and thus affect Hit∞ and Sub, but not Hit: across all runs,
  the only Hit predictions generated with 512 or more tokens are GPT-OSS-20B responses whose
  extra tokens are reasoning.
- `make_tables.py` checks that the recomputed Hit∞ equals the stored per-record `hit` flag and
  the `hit` values in `evaluation_<model>.csv` (rows not marked `ERROR`).

## Metrics

Per example, in %, from the raw `prediction` (NFC-normalized substring tests as
`extractivelyguidedgeneration.utils.safe_in`; empty predictions count as nothing):

- **Sub**: the prediction is a non-empty substring of the Text.
- **Hit∞** (`hit_any`): Sub, and the prediction contains the Anchor (the stored `hit` flag).
- **Hit** (main metric): Hit∞, and the prediction extends the Anchor by at most 10 words on
  each side (`WINDOW`). The prediction is not cut; a longer one is not counted. Words are
  whitespace-separated; completing a word cut by the Anchor is not an extra word (`side_words`).
- **Hit≥k** (`hit_ctx1`, `hit_ctx3`; context-aware Hit): Hit, and the prediction adds at least
  k words on each side of the Anchor, or all words the Text has on that side when it has fewer.
- **AO** (`anchor_only`): share of the Hit predictions (not of all examples) that add no word on
  either side although the Text has words there. Descriptive, not tested; averaged over models
  with `nanmean`.

Hit has an upper limit on the added context but no lower one, so returning the Anchor alone
counts as a hit; Hit≥k and AO measure this. Hit∞ has no upper limit, so copying the whole Text
counts as a hit; `copy_behaviour.py` and `whole_copy_window.py` show how often this happens.
A whole-text copy is a Hit≥3 exactly when the Text has at most 10 words on each side of the
Anchor, which holds mostly for the shortest paragraphs. `figure_window.pdf` shows Hit for
window limits from 0 to 50 words per side.

Without the fix, the constraint allows only token sequences of the Text's own tokenization.
`anchor_reachability.py` checks per tokenizer whether the shortest token-aligned span that
contains the Anchor is the Anchor itself, adds no word, or stays within the Hit window.

Some anchors start or end with whitespace that predictions usually omit; such an echo does not
contain the Anchor and is not a hit, in every configuration.

## Bootstrap

Count-weight (multinomial) resampling of the examples, which equals index resampling. Each
subset is resampled separately, with the same resamples for all models and configurations.
CIs: 10,000 resamples; paired tests: 1,000,000; Holm-Bonferroni over the 210 tests of the
significance table. The context tables form their own Holm family (140 tests), so the main
tables do not depend on them. Length bins: 10,000 resamples within each bin.

## Length and position analysis

`length_analysis.py` splits each subset into five equal-count bins of text length (in
characters, so the same for all tokenizers) and five equal-width bins of the relative anchor
position (centre of the anchor / text length), and averages Hit and Hit∞ over the models per
bin. Trend test: gain in the longest minus the shortest length bin, with a bootstrap CI.

Position bins are length-adjusted (raw values: axis `position_raw` in `length_bins.csv`).
Hit falls with text length, and anchors in the middle of a paragraph tend to sit in shorter
texts, so a raw position curve partly shows the length effect. Within each position bin, Hit
is computed for each length bin (cells with fewer than 10 examples are left out) and these
values are averaged with equal weights. The bootstrap resamples the position bin's examples
and recomputes the adjusted value. `context_length.py` uses the same bins for Hit≥k and AO.
