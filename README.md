# Extractively Guided Decoding

Extractively guided decoding (EGD) constrains a language model to copy text verbatim from its input. During
decoding, a logits processor masks every token that would make the output stop being a substring of the source
text, so the output is guaranteed to be an exact copy of a span of the source.

The constraint works on bytes rather than on the tokenization of the source. The source is compiled into a
byte-level suffix automaton, and the automaton is converted to token transitions using a prefix tree of the
vocabulary. Every tokenization of every substring is therefore allowed, including tokens that span a boundary
between tokens of the source's own tokenization. Without this *misalignment fix*, the model can produce only
substrings that start and end on token boundaries of the source and are tokenized in the same way as the source.

This is the code for the paper [Copying Verbatim Is Not Trivial: Token Misalignment in Substring-Constrained
Decoding](https://arxiv.org/abs/2612.28536). The repository contains:

- the `extractivelyguidedgeneration` package with the implementation,
- the experiments on SQuAD, LegalBench, UniversalNER, FACTS Grounding, OARelatedWork and OARelatedWork-anchors,
- the analysis scripts that create the tables and figures of the paper,
- speed benchmarks of the constraint.

## Installation

Python 3.12 or newer is required. We use [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/KNOT-FIT-BUT/extractively_guided_decoding.git
cd extractively_guided_decoding
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e . --torch-backend=auto   # torch built for the CUDA version of your driver
uv pip install -e ".[analysis]"            # optional: Stanza for the UniversalNER inflection analysis
```

`--load_in_4bit` (used for the largest models) needs bitsandbytes, whose builds go up to CUDA 13.0. If your driver
supports a newer CUDA, `--torch-backend=auto` installs a torch for it and 4-bit loading fails; install with
`--torch-backend=cu130` instead (the CUDA version of the paper's experiments).

## Usage

The constraint is a Hugging Face `LogitsProcessor`. The prefix tree of the vocabulary is built once per
tokenizer; the automaton is built for each source text.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from extractivelyguidedgeneration.decoding_state import DecodingState
from extractivelyguidedgeneration.logits_processor import ExtractivelyGuidedLogitsProcessor
from extractivelyguidedgeneration.prefix_tree import PrefixTree
from extractivelyguidedgeneration.suffix_automaton import SuffixAutomaton, ExtractiveGuidanceAutomatonManager
from extractivelyguidedgeneration.tokens import vocab_token_to_bytes
from extractivelyguidedgeneration.utils import bytes_to_unicode

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Byte-level prefix tree of the vocabulary; build it once per tokenizer.
unicode_to_byte = {v: k for k, v in bytes_to_unicode().items()}
token_bytes = vocab_token_to_bytes(tokenizer=tokenizer, token_id=list(range(len(tokenizer))),
                                   unicode_to_byte_map=unicode_to_byte)
prefix_tree = PrefixTree(list(zip(token_bytes, range(len(token_bytes)))))

source = "The Eiffel Tower was completed in 1889 for the World's Fair in Paris."
question = "When was the Eiffel Tower completed? Answer with a span copied from the text."

# Constraint for this source: any tokenization of any substring of the source, then end of sequence.
suffix_automaton = SuffixAutomaton(source.encode())
automaton = ExtractiveGuidanceAutomatonManager(suffix_automaton)
automaton.token_conversion(prefix_tree)
suffix_automaton.add_ending([tokenizer.eos_token_id])
state = DecodingState(automaton_state={automaton.start_state})
processor = ExtractivelyGuidedLogitsProcessor(state, automaton)

messages = [{"role": "user", "content": f"{source}\n\n{question}"}]
input_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
output = model.generate(input_ids, logits_processor=LogitsProcessorList([processor]), do_sample=False,
                        max_new_tokens=32, eos_token_id=tokenizer.eos_token_id)
answer = tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True)
assert answer in source
print(answer)
```

For reasoning models, pass a `trigger` to `ExtractivelyGuidedLogitsProcessor` so that the constraint starts only
after the reasoning; `extractivelyguidedgeneration.trigger.get_default_trigger(tokenizer)` returns the trigger for the
supported models. The experiment modules in `extractivelyguidedgeneration/experiments/` show further options: the
constraint without the fix, case-insensitive matching, speculative copying and decoding that switches to copying
inside `<ext>`...`</ext>` tags.

## Experiments

Each experiment is a subcommand of the `extractivelyguidedgeneration` command, which evaluates one model in one
configuration:

```bash
extractivelyguidedgeneration squad Qwen/Qwen2.5-0.5B-Instruct output.jsonl --ext_dec --fix_misalignment --disable_sampling
extractivelyguidedgeneration squad --help
```

| Subcommand | Dataset |
|---|---|
| `squad` | [rajpurkar/squad](https://huggingface.co/datasets/rajpurkar/squad) |
| `legalbench` | [mdocekal/legalbench](https://huggingface.co/datasets/mdocekal/legalbench) (`definition_extraction_cleaned`) |
| `universalner` | [mdocekal/universal_ner](https://huggingface.co/datasets/mdocekal/universal_ner) |
| `factsgroundingpublic` | [mdocekal/FACTS-grounding-public](https://huggingface.co/datasets/mdocekal/FACTS-grounding-public) |
| `oarelatedwork` | [BUT-FIT/OARelatedWork](https://huggingface.co/datasets/BUT-FIT/OARelatedWork) |
| `oarelatedwork_anchors` | [mdocekal/oarelatedwork_anchors](https://huggingface.co/datasets/mdocekal/oarelatedwork_anchors) |

The main options are `--ext_dec` (use EGD), `--fix_misalignment` (the misalignment fix), `--disable_sampling`
(greedy decoding instead of the model's generation configuration) and `--guidance` (the baseline that expresses the
constraint as a grammar for the [guidance](https://github.com/guidance-ai/guidance) library).

The experiments use FlashAttention 2 by default. Install `flash-attn` built for your torch version (building it
needs the CUDA toolkit; see the
[flash-attention installation guide](https://github.com/Dao-AILab/flash-attention#installation-and-features)), or
pass `--disable_flash_attention` (also accepted by `run.py`) to use the default attention implementation of
transformers, in which case the outputs can differ slightly. The experiments of the paper ran with torch 2.13.0
(CUDA 13.0), flash-attn 2.8.3.post1, transformers 5.8.1, kernels 0.12.0 and guidance 0.3.1.

`experiments/tasks/<task>/run.py` runs the whole grid of configurations for one model and writes the results to
`experiments/tasks/<task>/results/` and a CSV with the metrics to standard output:

```bash
cd experiments/tasks/squad
mkdir -p evaluation_Qwen2.5-0.5B-Instruct
./run.py Qwen/Qwen2.5-0.5B-Instruct > evaluation_Qwen2.5-0.5B-Instruct/all.csv
./run.py --help  # e.g., --from_configuration/--to_configuration to run a part of the grid
```

The analysis scripts in `experiments/tasks/<task>/analyze/` read these results and create the tables and figures
of the paper; their READMEs describe the outputs and the metrics.

| Directory | Content |
|---|---|
| `experiments/tasks/squad`, `legalbench`, `universalner` | Extractive tasks. |
| `experiments/tasks/oarelatedwork_anchors_paragraph`, `oarelatedwork_anchors_no_longer_than_32k` | OARelatedWork-anchors, the two subsets. |
| `experiments/tasks/oarelatedwork_anchors_analyze` | Analysis of both OARelatedWork-anchors subsets. |
| `experiments/tasks/factsgroundingpublic`, `oarelatedwork` | Generation tasks with `<ext>` tags; `eval/` contains the LLM judge pipeline. |
| `experiments/tasks/guidance_analysis` | Analysis of the outputs of the guidance baseline. |
| `experiments/tasks/paper_metrics` | Checks of claims made in the paper. |
| `experiments/compile_benchmark` | Speed of compiling the constraint and of computing the masks (CPU). |
| `experiments/e2e_benchmark` | End-to-end decoding speed with and without the constraints (GPU). |
| `oarelatedwork_anchors` | Creation of the OARelatedWork-anchors dataset. |

The LLM judges of FACTS Grounding and OARelatedWork are served by an OpenAI-compatible server (vLLM), and the
requests are sent with [ai_caller](https://github.com/mdocekal/ai_caller); `eval/` of both tasks contains the
configuration of the requests and the response format, and
[`experiments/tasks/factsgroundingpublic/eval/README.md`](experiments/tasks/factsgroundingpublic/eval/README.md)
describes the FACTS Grounding judging step by step.

## Tests

```bash
python -m unittest discover -s tests -t .
```

## Citation

```bibtex
@misc{docekal2026copyingverbatimtrivialtoken,
      title={Copying Verbatim Is Not Trivial: Token Misalignment in Substring-Constrained Decoding}, 
      author={Martin Docekal and Martin Fajcik and Pavel Smrz},
      year={2026},
      eprint={2612.28536},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.28536}, 
}
```

## License

The code is released into the public domain under [The Unlicense](LICENSE). The datasets used in the experiments
have their own licenses; see their dataset cards.

`extractivelyguidedgeneration/experiments/factsgroundingpublic/greedy_reasoning/greedy_reasoning.json` is not
covered by The Unlicense: it contains the prompts and context documents of
[FACTS Grounding](https://huggingface.co/datasets/google/FACTS-grounding-public) (with the reasoning of
gpt-oss-20b for them) and keeps the license of that dataset.
