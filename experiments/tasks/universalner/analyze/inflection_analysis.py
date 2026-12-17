"""
Why do unconstrained entities fail to be substrings of the sentence? (UniversalNER)

Tests the inflection explanation of the per-language results: in inflected languages, unconstrained
models write a name in a form that does not occur in the sentence (e.g. its base form), whereas
constrained decoding has to copy the form used in the text.

For plain greedy decoding (config 2), every distinct non-empty predicted entity of a sentence that
is not a substring of it is put into the first category that applies:

    case             -- a substring after casefolding
    inflection_gold  -- another form of a gold entity: it has as many words as a gold entity of the
                        sentence, and each of its words, or its lemma, equals the lemma of the
                        corresponding gold word (casefolded)
    inflection_other -- the same, but for a span of the sentence that is not a gold entity
    other            -- anything else (a translated, normalized or invented name, ...)

Lemmas come from Stanza (package extra `analysis`). The sentence is lemmatized in context on its gold
tokens, a predicted entity on its own (split on whitespace). Stanza has no model for Tagalog and
Cebuano, there the lemma is the casefolded word itself.

For inflection_gold entities we also report egd_copy: the share for which our method (greedy + fix,
config 9) predicts, for the same sentence, the gold entity in the form used in the text.

Entities are counted once per sentence (distinct texts), as in the strict metric of make_tables.py,
so that repetition loops do not dominate. Shares are computed per model and language group and
macro-averaged over the models.

Usage:
    python inflection_analysis.py RESULTS_DIR DATASET_DIR OUTPUT_DIR

    RESULTS_DIR  results of run.py, one directory per model (e.g. ../results)
    DATASET_DIR  Hugging Face cache of the dataset with the gold tokens
                 (e.g. ~/.cache/huggingface/datasets/mdocekal___universal_ner)
    OUTPUT_DIR   where inflection.csv and inflection_examples.txt are written
"""
import argparse
import csv
import glob
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))
import make_tables as mt  # noqa: E402

PLAIN_GREEDY = mt.SELECTED[1]
EGD_FIX_GREEDY = mt.SELECTED[5]

CATEGORIES = ("case", "inflection_gold", "inflection_other", "other")
SLAVIC_LANGUAGES = ("hr", "sk", "ru", "sr")

# Stanza model names of the UniversalNER languages; Tagalog and Cebuano have no Stanza model
STANZA_LANGUAGES = {"en": "en", "sv": "sv", "pt": "pt", "zh": "zh-hans", "hr": "hr", "sk": "sk",
                    "de": "de", "ru": "ru", "da": "da", "sr": "sr"}
STANZA_BATCH = 2000

MAX_EXAMPLES = {"inflection_gold": 25, "inflection_other": 15, "other": 15}


def get_args():
    parser = argparse.ArgumentParser(description="Classify unconstrained UniversalNER entities that are not substrings of the sentence.")
    parser.add_argument("results_dir", type=Path, help="Results of run.py, one directory per model.")
    parser.add_argument("dataset_dir", type=Path, help="Hugging Face cache directory of the UniversalNER dataset (gold tokens).")
    parser.add_argument("output_dir", type=Path, help="Directory for inflection.csv and inflection_examples.txt.")
    return parser.parse_args()


def load_gold_tokens(dataset_dir: Path) -> dict[tuple[str, str], set[tuple[tuple[str, ...], tuple[str, ...]]]]:
    """
    Loads the gold tokens and tags of the test sentences from the cached dataset.

    The arrow files are read directly, because the installed datasets version cannot load the dataset's metadata.

    :param dataset_dir: Hugging Face cache directory of the dataset (contains one directory per configuration).
    :return: (language, sentence text) -> set of (tokens, tags) variants.
    """
    import pyarrow as pa

    gold = {}
    for path in sorted(glob.glob(str(dataset_dir / "*/*/*/*-test*.arrow"))):
        lang = Path(path).parts[-4].split("_")[0]
        try:
            table = pa.ipc.open_stream(path).read_all()
        except Exception:
            table = pa.ipc.open_file(path).read_all()
        data = table.to_pydict()
        for text, tokens, tags in zip(data["text"], data["tokens"], data["ner_tags_str"]):
            gold.setdefault((lang, text), set()).add((tuple(tokens), tuple(tags)))
    return gold


def output_file(results_dir: Path, model_dir: str, config: tuple) -> Path:
    """
    Path of the outputs of one model and configuration, in the directory layout of run.py.

    :param results_dir: Results of run.py.
    :param model_dir: Directory of the model.
    :param config: (ext_dec, disable_sampling, fix_misalignment, guidance) as in make_tables.SELECTED.
    :return: Path to output.jsonl.
    """
    ext_dec, disable_sampling, fix_misalignment, guidance = config
    path = (results_dir / model_dir / f"ext_dec_{ext_dec}" / f"disable_sampling_{disable_sampling}"
            / f"fix_misalignment_{fix_misalignment}" / "case_insensitive_False" / "case_fold_False"
            / "speculate_limit_0" / "few_shot_0")
    if guidance:
        return path / "guidance_True" / "output.jsonl"
    with_guidance_flag = path / "guidance_False" / "output.jsonl"
    return with_guidance_flag if with_guidance_flag.exists() else path / "output.jsonl"


def lemmatize(lang: str, sentences: list[list[str]]) -> list[list[str]]:
    """
    Lemmatizes pre-tokenized sentences.

    :param lang: Language code of the sentences.
    :param sentences: Sentences as lists of words.
    :return: Casefolded lemma of every word. For languages without a Stanza model, the casefolded word itself.
    """
    if lang not in STANZA_LANGUAGES or not sentences:
        return [[word.casefold() for word in sentence] for sentence in sentences]

    import stanza
    pipeline = stanza.Pipeline(STANZA_LANGUAGES[lang], processors="tokenize,pos,lemma", tokenize_pretokenized=True,
                               verbose=False, download_method=None)
    lemmas = []
    for start in range(0, len(sentences), STANZA_BATCH):
        doc = pipeline([list(sentence) for sentence in sentences[start:start + STANZA_BATCH]])
        for sentence in doc.sentences:
            lemmas.append([(word.lemma or word.text).casefold() for word in sentence.words])

    assert len(lemmas) == len(sentences)
    assert all(len(sentence_lemmas) == len(sentence) for sentence_lemmas, sentence in zip(lemmas, sentences))
    return lemmas


def entity_texts(prediction: str) -> list[str]:
    """
    Distinct entity texts of a model output, in order of appearance.

    :param prediction: Model output in the 'TYPE,entity' format.
    :return: Distinct entity texts (may contain the empty string).
    """
    return list(dict.fromkeys(text for _, text in mt.parse_entities(prediction)))


def matches_span(entity: str, entity_lemmas: list[str], sentence_lemmas: list[str], start: int, end: int) -> bool:
    """
    Checks whether the entity is another form of the sentence span [start, end].

    :param entity: Predicted entity text.
    :param entity_lemmas: Casefolded lemmas of the entity words.
    :param sentence_lemmas: Casefolded lemmas of the sentence words.
    :param start: First word of the span.
    :param end: Last word of the span (inclusive).
    :return: True if the entity has as many words as the span and each entity word, or its lemma, equals the lemma of the span word.
    """
    words = entity.split()
    span_lemmas = sentence_lemmas[start:end + 1]
    if len(words) != len(span_lemmas):
        return False
    return all(span_lemma in (word.casefold(), lemma) for word, lemma, span_lemma in zip(words, entity_lemmas, span_lemmas))


class Sentence:
    """
    One UniversalNER sentence with its gold tokens, gold entity spans and lemmas.
    """

    def __init__(self, record: dict, tokens: dict):
        """
        :param record: Output record of the sentence (any model and configuration).
        :param tokens: Gold tokens from load_gold_tokens.
        """
        self.text = record["text"]
        self.lang = record["lang_code"]
        gold_tokens, _ = next(iter(tokens[(self.lang, self.text)]))
        self.tokens = list(gold_tokens)
        self.gold_spans = [(start, end) for _, start, end in mt.chunks(record["reference"])]
        self.lemmas = None  # filled by lemmatize_sentences


def load_outputs(results_dir: Path, config: tuple) -> dict[str, list[dict]]:
    """
    Loads the outputs of all models for one configuration.

    :param results_dir: Results of run.py.
    :param config: Configuration as in make_tables.SELECTED.
    :return: Model display name -> output records.
    """
    return {name: mt.load_jsonl(output_file(results_dir, model_dir, config)) for model_dir, name in mt.MODELS}


def lemmatize_sentences(sentences: list[Sentence]):
    """
    Fills the lemmas of all sentences, one Stanza pipeline per language.

    :param sentences: Sentences to lemmatize.
    """
    for lang in mt.LANGUAGES:
        lang_sentences = [sentence for sentence in sentences if sentence.lang == lang]
        for sentence, lemmas in zip(lang_sentences, lemmatize(lang, [sentence.tokens for sentence in lang_sentences])):
            sentence.lemmas = lemmas


def lemmatize_entities(plain_outputs: dict[str, list[dict]], max_words: int) -> dict[tuple[str, str], list[str]]:
    """
    Lemmatizes the unconstrained entities that can be inflected forms: non-empty, not a substring even
    after casefolding, and not longer than the longest sentence (repetition loops produce entities with
    thousands of words, which cannot match a span of the sentence).

    :param plain_outputs: Model display name -> output records of plain greedy decoding.
    :param max_words: Number of words of the longest sentence.
    :return: (language, entity text) -> casefolded lemmas of its words.
    """
    to_lemmatize = defaultdict(set)
    for records in plain_outputs.values():
        for record in records:
            for _, entity in mt.parse_entities(record["prediction"]):
                if 0 < len(entity.split()) <= max_words and entity.casefold() not in record["text"].casefold():
                    to_lemmatize[record["lang_code"]].add(entity)

    entity_lemmas = {}
    for lang in mt.LANGUAGES:
        entities = sorted(to_lemmatize[lang])
        for entity, lemmas in zip(entities, lemmatize(lang, [entity.split() for entity in entities])):
            entity_lemmas[(lang, entity)] = lemmas
        mt.log(f"{lang}: {len(entities)} entities lemmatized")
    return entity_lemmas


def classify(entity: str, sentence: Sentence, entity_lemmas: dict[tuple[str, str], list[str]]) -> tuple[str, tuple[int, int] | None]:
    """
    Classifies a non-empty entity that is not a substring of the sentence.

    :param entity: Predicted entity text.
    :param sentence: The sentence.
    :param entity_lemmas: Lemmas from lemmatize_entities.
    :return: Category (one of CATEGORIES) and, for inflection_gold, the matched gold span.
    """
    if entity.casefold() in sentence.text.casefold():
        return "case", None

    lemmas = entity_lemmas.get((sentence.lang, entity))
    if lemmas is None:  # longer than any sentence
        return "other", None

    for start, end in sentence.gold_spans:
        if matches_span(entity, lemmas, sentence.lemmas, start, end):
            return "inflection_gold", (start, end)

    length = len(entity.split())
    for start in range(len(sentence.tokens) - length + 1):
        if matches_span(entity, lemmas, sentence.lemmas, start, start + length - 1):
            return "inflection_other", None

    return "other", None


def count_categories(sentences: list[Sentence], plain_outputs: dict[str, list[dict]], egd_outputs: dict[str, list[dict]],
                     entity_lemmas: dict[tuple[str, str], list[str]]) -> tuple[dict[tuple[str, str], Counter], dict[tuple[str, str], list[str]]]:
    """
    Counts the categories of the unconstrained entities per model and language.

    :param sentences: All sentences, in the order of the output records.
    :param plain_outputs: Model display name -> output records of plain greedy decoding.
    :param egd_outputs: Model display name -> output records of our method (greedy + fix).
    :param entity_lemmas: Lemmas from lemmatize_entities.
    :return: (model, language) -> counts, and (language, category) -> example lines.
    """
    counts = defaultdict(Counter)
    examples = defaultdict(list)

    for model, plain_records in plain_outputs.items():
        for sentence, plain_record, egd_record in zip(sentences, plain_records, egd_outputs[model]):
            counter = counts[(model, sentence.lang)]
            egd_entities = {entity for _, entity in mt.parse_entities(egd_record["prediction"])}

            for entity in entity_texts(plain_record["prediction"]):
                if not entity:
                    continue
                counter["nonempty"] += 1
                if entity in sentence.text:
                    counter["sub"] += 1
                    continue
                counter["nonsub"] += 1

                category, gold_span = classify(entity, sentence, entity_lemmas)
                counter[category] += 1

                if category == "case":
                    continue
                if category == "inflection_gold":
                    gold_words = sentence.tokens[gold_span[0]:gold_span[1] + 1]
                    if any(egd_entity.split() == gold_words for egd_entity in egd_entities):
                        counter["egd_copy"] += 1
                    example = f"{model}: {entity!r} -> {' '.join(gold_words)!r}"
                else:
                    example = f"{model}: {entity!r} | {sentence.text[:100]!r}"

                if len(examples[(sentence.lang, category)]) < MAX_EXAMPLES[category]:
                    examples[(sentence.lang, category)].append(example)

    return counts, examples


def share(counter: Counter, numerator: str, denominator: str) -> float:
    """
    :return: numerator / denominator in %, NaN if the denominator is zero.
    """
    return 100 * counter[numerator] / counter[denominator] if counter[denominator] else math.nan


def group_row(group: str, languages: list[str], counts: dict[tuple[str, str], Counter]) -> dict:
    """
    Computes the shares of one language group, macro-averaged over the models.

    :param group: Name of the group.
    :param languages: Languages of the group.
    :param counts: Counts from count_categories.
    :return: CSV row.
    """
    per_model = []
    for _, model in mt.MODELS:
        counter = sum((counts[(model, lang)] for lang in languages), Counter())
        values = {"nonsub": share(counter, "nonsub", "nonempty")}
        for category in CATEGORIES:
            values[f"{category}_of_nonsub"] = share(counter, category, "nonsub")
        values["egd_copy_of_inflection_gold"] = share(counter, "egd_copy", "inflection_gold")
        values["n_nonsub"] = counter["nonsub"]
        values["n_inflection_gold"] = counter["inflection_gold"]
        per_model.append(values)

    row = {"group": group}
    for key in per_model[0]:
        if key.startswith("n_"):
            row[key] = sum(values[key] for values in per_model)
            continue
        defined = [values[key] for values in per_model if not math.isnan(values[key])]
        row[key] = round(sum(defined) / len(defined), 1) if defined else ""
    return row


def main():
    args = get_args()
    tokens = load_gold_tokens(args.dataset_dir)
    plain_outputs = load_outputs(args.results_dir, PLAIN_GREEDY)
    egd_outputs = load_outputs(args.results_dir, EGD_FIX_GREEDY)

    reference = next(iter(plain_outputs.values()))
    for records in list(plain_outputs.values()) + list(egd_outputs.values()):
        assert [(r["lang_code"], r["text"]) for r in records] == [(r["lang_code"], r["text"]) for r in reference]

    sentences = [Sentence(record, tokens) for record in reference]
    lemmatize_sentences(sentences)
    entity_lemmas = lemmatize_entities(plain_outputs, max(len(sentence.tokens) for sentence in sentences))
    counts, examples = count_categories(sentences, plain_outputs, egd_outputs, entity_lemmas)

    groups = [(lang, [lang]) for lang in mt.LANGUAGES]
    groups.append(("slavic", list(SLAVIC_LANGUAGES)))
    groups.append(("non-slavic", [lang for lang in mt.LANGUAGES if lang not in SLAVIC_LANGUAGES]))
    groups.append(("all", list(mt.LANGUAGES)))
    rows = [group_row(group, languages, counts) for group, languages in groups]

    with open(args.output_dir / "inflection.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with open(args.output_dir / "inflection_examples.txt", "w") as f:
        for (lang, category), lines in sorted(examples.items()):
            f.write(f"== {lang} {category}\n" + "\n".join(lines) + "\n")

    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
