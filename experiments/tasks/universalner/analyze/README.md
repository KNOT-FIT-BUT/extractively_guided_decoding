# UniversalNER result tables for the paper

`make_tables.py` builds the UniversalNER tables from the raw per-sentence outputs
that `../run.py` writes to `../results/`. It follows the template of
`../../squad/analyze/` (configurations 0/2/4/5/8/9/16, the Decoding column,
styling, bootstrap CIs, paired tests with Holm–Bonferroni, half-up rounding).
See `../../squad/analyze/README.md` for those details. This file lists only what
is specific to UniversalNER.

```bash
cd experiments/tasks/universalner/analyze
python make_tables.py              # main, appendix, significance and per-language tables
python per_model_languages.py      # header-artifact table (see below)
python inflection_analysis.py ../results ~/.cache/huggingface/datasets/mdocekal___universal_ner .
```

`make_tables.py` needs `numpy` and `pyarrow`, and the Hugging Face dataset
cache `~/.cache/huggingface/datasets/mdocekal___universal_ner` (filled when
`../run.py` is run), for the word tokens. The tokens are read directly from the
cached Arrow files, not through `datasets`, and matched to the output records by
(language, text). It also reads `../evaluation_*/*.csv` (the summary CSVs
printed by `../run.py`) for the cross-checks and exits with a non-zero code if
a check fails.

## Outputs

| File | Written by | Content | LaTeX label |
|---|---|---|---|
| `table_main.tex` | `make_tables.py` | One column: F1, F1<sub>strict</sub> and Sub., averaged over the 6 models | `tab:universalner_main` |
| `table_appendix.tex` | `make_tables.py` | Per model: P, R, F1, P<sub>strict</sub>, F1<sub>strict</sub>, Sub.; two `table*` floats (3 models each) | `tab:universalner_per_model`, `tab:universalner_per_model_cont` |
| `table_significance.tex` | `make_tables.py` | Paired bootstrap Δ of all six metrics vs. plain decoding with the same Decoding, Holm over 210 tests | `tab:universalner_significance` |
| `table_languages.tex` | `make_tables.py` | F1 and F1<sub>strict</sub> per language (greedy, average over models), Δ (ours − plain) with CIs, Holm over 24 tests (`table*`) | `tab:universalner_languages` |
| `results.csv`, `significance.csv`, `languages.csv` | `make_tables.py` | All numbers. `results.csv` also has token accuracy, which is not in the tables | – |
| `table_header_artifact.tex` | `per_model_languages.py` | Greedy decoding, per model, for Danish, Tagalog, Cebuano and the other languages pooled: header-line shares (see below) and Δ F1 / Δ F1<sub>strict</sub> (ours − plain) | `tab:universalner_header` |
| `per_model_languages.csv` | `per_model_languages.py` | All numbers of that script, per model and language group, including F1, F1<sub>strict</sub> and language ranks | – |
| `inflection.csv`, `inflection_examples.txt` | `inflection_analysis.py` | Classification of unconstrained entities that are not substrings | – |

## Data

- 2000 test sentences in 12 languages: en 406, sv 293, pt 286, zh 264, hr 150,
  sk 140, de 132, ru 132, da 74, sr 69, tl 29, ceb 25. About half contain no
  gold entity.
- Output format: one `TYPE,entity` line per entity; types PER, ORG, LOC.

## Metrics (corpus level)

They follow `extractivelyguidedgeneration/experiments/universalner`:

- **P, R, F1**: entity-level micro precision, recall and F1 (seqeval, default
  lenient IOB mode), computed over all sentences at once.
- **Sub.**: share of all predicted entities whose text is a substring of the
  sentence. **Deviation from the package:** an entity with an *empty name*
  (e.g. a bare `PER,` line) is **not** counted as a substring. This is the same
  rule as in the QA tasks (`safe_in`). The package uses `entity_text in text`,
  which is true for `""`, so the evaluation CSVs count empty names as
  substrings. Sub. as the package counts it is still computed and checked
  against the CSVs. P/R/F1 are unaffected, because an empty name produces no
  BIO tag.
- **P<sub>strict</sub>, F1<sub>strict</sub>** (our addition): standard scoring
  converts predicted entities to BIO tags by locating their text in the sentence.
  An entity that cannot be placed (text not in the sentence, or empty) produces
  no tag and is silently dropped, so it never counts as a false positive. That
  favours unconstrained decoding. The strict variants count each **distinct**
  (type, text) unplaceable entity once per sentence as an additional false
  positive; recall is unchanged. "Distinct" matters: standard scoring also
  collapses repeated placeable entities into one span, and counting every
  repeat would let a few repetition loops dominate the metric.

Every step is re-implemented and cross-checked against the stored outputs:

1. Parse the prediction.
2. Convert it to BIO tags using the dataset's word tokens.
3. seqeval-style entity matching.

The script checks that the rebuilt BIO tags equal the stored `prediction_bio`,
and that the corpus P/R/F1/accuracy/Sub. (package version) equal the
evaluation CSVs.

## Bootstrap with corpus-level metrics

The metrics are ratios of sums, so each resample recomputes them from resampled
per-sentence counts (TP, predicted entities, gold entities, substring entities,
parsed entities). This is the standard index bootstrap: n sentences drawn with
replacement. Each resample is turned into a count-weight vector, and one matrix
product gives the sums for all models and configurations, so all tests share the
same resamples. CIs use 10,000 resamples (`--n_boot`); the paired tests use
1,000,000 (`--n_boot_sig`). The averaged metrics are the mean of the six
per-model metrics. The per-language analysis resamples within each language.

## Notes for interpreting the results

### Standard vs. strict F1

Standard F1 drops unplaceable entities, which unconstrained decoding produces
often and constrained decoding cannot produce. Standard and strict F1 can
therefore rank plain decoding and EGD differently. Both are reported.

### Per-language results and the header artifact (`per_model_languages.py`)

Some models start the output with a header line `type,entity`, which the prompt
forbids (Llama-3.2-3B directly, Qwen2.5-0.5B after a ```` ```csv ```` code
fence). Under the EGD constraint the comma opens a constrained span, so the
header becomes `type,<copied text>`, and the model often keeps a non-entity
label on the following lines, which the parser skips. `per_model_languages.py`
gives point estimates (no bootstrap) of F1 and F1<sub>strict</sub> per model
and language for plain greedy decoding (configuration 2) and EGD, greedy + fix
(configuration 9), and counts outputs with this header (`header`) and outputs
whose entities are lost because of it (`header_lost`). The groups are each
language, "other" (all languages except Danish, Tagalog and Cebuano) and "all".

### Inflection analysis (`inflection_analysis.py`)

Tests the explanation of the per-language results: in inflected languages,
unconstrained models often write a name in a form that is not in the sentence
(e.g. the base form), while constrained decoding has to copy the surface form.
For plain greedy decoding (configuration 2), each distinct non-empty predicted
entity per sentence that is not a substring is classified as case-only,
another form of a gold entity (same number of words as a gold entity; each
word, or its Stanza lemma, equals the lemma of the gold word), another form of
a non-entity span, or other. For entities of the second kind it also reports
how often EGD, greedy + fix (configuration 9) predicts the gold entity in the
form used in the text.

- Lemmas come from Stanza (install the `analysis` extra of the package; the
  paper used Stanza 1.15). The sentence is lemmatized in context on its gold
  tokens, an entity on its own. Tagalog and Cebuano have no Stanza model, so
  the casefolded word is used as its own lemma.
- Shares are macro-averaged over the 6 models.
- Arguments: results directory, dataset cache directory, output directory
  (see `--help`). A GPU is recommended for Stanza; on CPU it is slow.
- The shares count distinct entities per sentence and exclude empty names, so
  they are not the Sub. of the paper tables.

### Why the guidance baseline is weaker here

guidance (v0.3.1, `guidance/models/_engine/_engine.py`) samples from the
*unmasked* distribution when the parser is in an accepting state, and replaces
an illegal token with EOS ("we will treat any 'illegal' tokens as EOS"). It
masks only in non-accepting states. The NER grammar
(`start: [record ("\n" record)* "\n"?]`, with a substring regex that also
accepts the empty string) is accepting at the very start, right after every
`TYPE,`, and after every token of an entity name. So guidance does not pick the
best allowed token, as EGD does. It ends the output where the model first wants
a non-extractive or off-format token. Consequences visible in the outputs:

- **Empty outputs.** If the model's first unconstrained token is not allowed
  (e.g. Llama-3.2-3B starts with the header `type`), the output is empty.
- **`PER,`-only outputs.** After `PER,` the empty name is accepting; if the
  model's top token is not in the sentence, generation stops.
- **Qwen2.5-0.5B** is the one model where this truncation can help: it stops
  the repetition loops early, while EGD keeps them going with extractive text.
- The same mechanism explains why guidance's empty outputs are its only
  non-substring answers on SQuAD and LegalBench: the pure substring grammar
  also accepts the empty string.
- Qwen3.5-9B with guidance reproduces its own valid greedy outputs far less
  often than the other models, which matches the SQuAD anomaly (see
  `../../squad/analyze/README.md`); not proven.

This is guidance's documented behaviour, not a crash, so the baseline is
reported as it is.

### Double BOS for Llama models (all tasks)

The task scripts build the prompt with the chat template (which already
contains `<|begin_of_text|>`) and then call `tokenizer(prompt)`, which adds a
second BOS for the Llama tokenizers (Llama-3.2-3B and Llama-3.3-70B; the Qwen
and Olmo tokenizers add none). This applies to plain decoding and EGD alike, so
their comparison is unaffected. guidance tokenizes the text itself, so its
Llama inputs probably differ from the others by one token. The same code is in
`squad.py` and `legalbench.py`.
