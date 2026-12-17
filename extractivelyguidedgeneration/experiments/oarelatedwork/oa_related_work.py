import argparse
import contextlib
import copy
import json
import logging
import os
import sys
import time
from pathlib import Path

import jinja2
import torch
from guidance import lark
from guidance.models import Transformers
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer, LogitsProcessorList

from extractivelyguidedgeneration.candidate_generator import ExtractiveSpeculation
from extractivelyguidedgeneration.decoding_state import DecodingState
from extractivelyguidedgeneration.logits_processor import ExtractivelyGuidedLogitsProcessor
from extractivelyguidedgeneration.method_call_counter import MethodCallCounter
from extractivelyguidedgeneration.prefix_tree import PrefixTree
from extractivelyguidedgeneration.process_output import OutputProcessor
from extractivelyguidedgeneration.suffix_automaton import SuffixAutomaton, ExtractiveGuidanceAutomatonManager, \
    InitAutomaton
from extractivelyguidedgeneration.tokens import vocab_token_to_bytes
from extractivelyguidedgeneration.utils import bytes_to_unicode, extractive_speculation_generate_kwargs, select_flash_attention, turn_off_chat_template_reasoning_variables, prompt_compare_for_resume, TokenBudgetTruncate

# Kept in sync with dataset/related_work_prompt.jinja2 and dataset/related_work_response.jinja2 (used
# to build dataset/prompt_response/*.jsonl), inlined here so this script has no external template
# dependency. If those files change, mirror the change here too.
#
# The only intentional difference from dataset/related_work_prompt.jinja2 is the `truncate` filter
# (extractivelyguidedgeneration.utils.TokenBudgetTruncate), which allows truncation done by parts:
# the target paper body and the cited papers each get their own token budget
# (--target_paper_tokens / --cited_papers_tokens), and the citation budget is distributed equally
# among all cited papers. With the budgets unset (the default) the filter is a no-op and the
# rendered prompt stays byte-identical to the canonical dataset prompt.
PROMPT_TEMPLATE = """Write the related work section for the paper described bellow and given references.

Format instructions:
    The related work section should have around {{ rw_words_count }} words.
    Write paragraphs on separate lines.
    Use in-text citations for references using following format: <cite>ID<sep>TITLE<sep>FIRST_AUTHOR</cite>.
    {% if structured %}Use subsections for different topics. Every subsection has a title on a separate line with a # prefix.
    For the first subsection, use ##, for the second, ###, etc.{% else %}Do not use subsections.{% endif %},

# Title
{{ title }}

# Authors
{{ authors | join(', ') if authors else 'Unknown' }}

# Year
{{ year }}

# Abstract
{{ abstract }}

# Paper Body Context
{{ hierarchy | truncate(tokenizer_name=truncate_tokenizer, number_of_tokens=target_paper_tokens, direction=truncate_direction, backend=truncate_backend) }}

# Papers Referenced in Related Work Section
{% if referenced %}{% set ref_contexts = referenced | map(attribute='hierarchy') | list | truncate(tokenizer_name=truncate_tokenizer, number_of_tokens=cited_papers_tokens, direction=truncate_direction, backend=truncate_backend) %}
{% for ref in referenced %}
## Reference: {{ ref.title }}
Id: {{ ref.id }}
Authors: {{ ref.authors | join(', ') if ref.authors else 'Unknown' }}
Year: {{ ref.year }}
Context:
{{ ref_contexts[loop.index0] }}
{% endfor %}
{% endif %}
"""

RESPONSE_TEMPLATE = """{{ related_work }}
"""

# The rendered PROMPT_TEMPLATE is "<format/citation instructions>\n\n# Title\n...".
# We split on this marker to recover the paper/reference material as the extractive context document,
# without changing a single character of the canonical prompt itself.
CONTEXT_MARKER = "\n\n# Title\n"

GROUNDING_CONSTRAINTS = """### SPECIAL INSTRUCTION: GROUNDING CONSTRAINTS
You must adhere to the following strict grounding rules when generating your response:

1.  **Verbatim Constraint:** Any factual claim derived from the paper/reference material below (the "# Title" section onward) MUST be generated using the exact substring from that material.
2.  **Tagging Syntax:** Enclose these verbatim substrings within `<ext>` and `</ext>` tags.
    * Valid: <ext>exact text from context</ext>
    * Invalid: <ext>paraphrased text</ext>
3.  **Invisible Tags (Fluency):** Write your response as if the tags do not exist. Do not alter your sentence structure to accommodate the tags. The tags will be removed during post-processing, so the remaining text must be fluent and coherent on its own.
4.  **Citations Are Exempt:** The `<cite>ID<sep>TITLE<sep>FIRST_AUTHOR</cite>` citation markers requested below are not part of the grounding constraint and do not need to be wrapped in `<ext>` tags."""

# Same rules as GROUNDING_CONSTRAINTS, worded for placement after the material (at the end of the user message).
# With long contexts, models tend to forget the system-prompt instruction, so this is repeated close to generation.
GROUNDING_CONSTRAINTS_REMINDER = """### REMINDER: GROUNDING CONSTRAINTS
You must adhere to the following strict grounding rules when generating your response:

1.  **Verbatim Constraint:** Any factual claim derived from the paper/reference material above (the "# Title" section onward) MUST be generated using the exact substring from that material.
2.  **Tagging Syntax:** Enclose these verbatim substrings within `<ext>` and `</ext>` tags.
    * Valid: <ext>exact text from context</ext>
    * Invalid: <ext>paraphrased text</ext>
3.  **Invisible Tags (Fluency):** Write your response as if the tags do not exist. Do not alter your sentence structure to accommodate the tags. The tags will be removed during post-processing, so the remaining text must be fluent and coherent on its own.
4.  **Citations Are Exempt:** The `<cite>ID<sep>TITLE<sep>FIRST_AUTHOR</cite>` citation markers requested above are not part of the grounding constraint and do not need to be wrapped in `<ext>` tags."""


def get_args():
    parser = argparse.ArgumentParser(description="Evaluate HF model on OARelatedWork related work generation")
    parser.add_argument("model_name", type=str, help="Hugging Face model name or path")
    parser.add_argument("output_file", type=str, help="Path to output file with results")
    parser.add_argument("--dataset_name", type=str, default="BUT-FIT/OARelatedWork", help="HuggingFace dataset name")
    parser.add_argument("--dataset_config", type=str, default="markdown", help="Dataset configuration to load (e.g., 'markdown', 'plaintext').")
    parser.add_argument("--structure_config", type=str, default="oa_related_work", help="Config to safely extract JSON structure from (e.g. 'oa_related_work').")
    parser.add_argument("--split", type=str, default="test", help="Dataset split to process.")
    parser.add_argument("--ext_dec", help="Use extractively guided decoding", action="store_true")
    parser.add_argument("--guidance", help="Use guidance library for generation", action="store_true")
    parser.add_argument("--tagged_prompt", action="store_true",
                        help="Use the prompt with the <ext> grounding instructions (as with --ext_dec / --guidance) but decode without any constraint (no masking). Prompt-only ablation: separates the effect of the prompt from the effect of enforcing the copies.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of examples for testing")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Data type for model")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer name or path (if different from model)")
    parser.add_argument("--disable_sampling", action="store_true", help="Disable sampling in generation")
    parser.add_argument("--fix_misalignment", action="store_true", help="Fix tokenization misalignment issues during extractive decoding.")
    parser.add_argument("--case_insensitive", action="store_true", help="Use case insensitive matching for extractive decoding. Only relevant with --fix_misalignment.")
    parser.add_argument("--case_fold", action="store_true",
                        help="It is working on case folded variants of strings this is not the same as case insensitive as this is not changing the tokenizer vocab used during suffix automata generation.")
    parser.add_argument("--speculate_limit", type=int, default=0, help="Maximum number of speculative tokens to generate. Default 0 means no speculation.")
    parser.add_argument("--log_file", type=str, default=None, help="Path to a file where the logs will be stored. If not set, logs will be printed to stdout.")
    parser.add_argument("--enable_reasoning", action="store_true",
                        help="By default reasoning/thinking is disabled in the chat template for models that support toggling it. Set this flag to skip the disabling step and use the model's own default reasoning behavior instead (typically reasoning enabled). Has no effect for models without a known reasoning toggle.")
    parser.add_argument("--device_map_auto", action="store_true", help="Use device_map='auto' (HF model sharding across visible GPUs) instead of tp_plan='auto' (tensor parallelism). Useful as a workaround for models whose TP path returns full-sequence logits (e.g. Gemma 4).")
    parser.add_argument("--max_new_tokens", type=int, default=4096, help="Maximum number of new tokens to generate.")
    parser.add_argument("--disable_flash_attention", action="store_true", help="Disable flash attention and use the default attention implementation.")
    parser.add_argument("--target_paper_tokens", type=int, default=None,
                        help="Token budget for the body context of the paper the related work section is written for. Not set means no truncation.")
    parser.add_argument("--cited_papers_tokens", type=int, default=None,
                        help="Token budget shared by the contexts of all cited papers. It is distributed equally among them, whereas tokens not needed by a shorter one are given to the longer ones. Not set means no truncation.")
    parser.add_argument("--truncate_tokenizer", type=str, default=None,
                        help="Tokenizer used for counting tokens during truncation. Defaults to the tokenizer used for generation.")
    parser.add_argument("--truncate_direction", type=str, default="right", choices=["right", "left"],
                        help="Which side is cut off during truncation. 'right' keeps the beginning of a part, 'left' keeps its end.")
    parser.add_argument("--truncate_backend", type=str, default="transformers", help="Tokenizer backend used during truncation.")
    parser.add_argument("--max_prompt_tokens", type=int, default=None,
                        help="Skip (without writing a result) examples whose prompt has more tokens. Lets the short "
                             "prompts run on fewer GPUs; a later run without the limit resumes the skipped ones.")
    parser.add_argument("--min_prompt_tokens", type=int, default=None,
                        help="Skip (without writing a result) examples whose prompt has fewer tokens. Counterpart of "
                             "--max_prompt_tokens: lets the long prompts run on a machine with more memory while "
                             "another one runs the rest with --max_prompt_tokens.")
    parser.add_argument("--prefill_chunk_size", type=int, default=None,
                        help="Process the prompt in chunks of this many tokens (transformers generate() "
                             "prefill_chunk_size) to lower the peak memory of very long prompts. Default: the "
                             "whole prompt at once. Not used by --guidance.")

    return parser.parse_args()


def get_json_hierarchy_depth(node):
    """Calculates the maximum depth of nested 'content' levels in the JSON."""
    if isinstance(node, dict):
        content = node.get("content")
        if isinstance(content, list):
            return 1 + max((get_json_hierarchy_depth(child) for child in content), default=0)
        elif content is not None:
            # Reached the leaf level (e.g., sentence level dict)
            return 1
    elif isinstance(node, list):
        return max((get_json_hierarchy_depth(child) for child in node), default=0)
    return 0


def remove_ext_tags(text: str) -> str:
    """
    Remove <ext> and </ext> tags from the text.

    :param text: The input text containing <ext> and </ext> tags
    :return: The text with <ext> and </ext> tags removed
    """
    return text.replace("<ext>", "").replace("</ext>", "")


def main():
    start_init = time.time()
    args = get_args()

    logging.basicConfig(filename=args.log_file, level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer if args.tokenizer else args.model_name)
    output_processor = OutputProcessor(tokenizer)
    # Ensure pad token is set for generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    main_process = world_size == 1 or rank == 0

    if getattr(args, "load_in_4bit", False):
        if main_process and world_size > 1 and not getattr(args, "device_map_auto", False):
            print("WARNING: load_in_4bit is enabled. Forcing device_map=\"auto\" (Accelerate) instead of tensor parallelism.", file=sys.stderr)
        tp_plan = None
        device_map = "auto"
    elif getattr(args, "device_map_auto", False):
        tp_plan = None
        device_map = "auto"
    elif world_size > 1:
        tp_plan, device_map = "auto", None  # multi-GPU tensor parallelism
    else:
        tp_plan = None
        device_map = "cuda" if torch.cuda.is_available() else None  # single GPU

    if main_process:
        print(f"Loading model {args.model_name} with dtype {args.dtype} on device map {device_map} and tp_plan {tp_plan}", file=sys.stderr)

    if args.dtype.lower().strip() == "default":
        dtype = None
    else:
        dtype = getattr(torch, args.dtype)

    kwargs = {}
    if not args.disable_flash_attention:
        kwargs["attn_implementation"] = select_flash_attention(args.model_name)
    if dtype is not None:
        kwargs["dtype"] = dtype
    if tp_plan is not None:
        kwargs["tp_plan"] = tp_plan
    if device_map is not None:
        kwargs["device_map"] = device_map
    if getattr(args, "load_in_4bit", False):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype or torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        **kwargs
    )

    if tp_plan is not None and torch.distributed.is_initialized():
        # Sync the sampling seed across ranks. This is required for correctness, not
        # just reproducibility: under TP with do_sample=True, ranks that hold
        # different RNG states sample different tokens, diverge, and hit EOS at
        # different steps -- at which point one rank leaves generate() while the
        # others block forever in the next collective. Done after model load so the
        # process group is initialized (by tp_plan="auto") and the local device is
        # set. broadcast is in-place and returns None; the tensor must live on the
        # local-rank GPU for the NCCL backend.
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        seed_tensor = torch.randint(0, 2**63 - 1, (1,), dtype=torch.long,
                                    device=f"cuda:{local_rank}")
        torch.distributed.broadcast(seed_tensor, src=0)
        torch.manual_seed(seed_tensor.item())

    forward_call_counter = MethodCallCounter(model, "forward")

    # Load the raw dataset and render prompts/responses with the exact same templates used to
    # build dataset/prompt_response/*.jsonl, so the plain (non ext_dec/guidance) prompt is
    # byte-identical to the canonical dataset prompt regardless of these script's flags.
    if main_process:
        print(f"Loading primary dataset {args.dataset_name} ({args.dataset_config}), split: {args.split}", file=sys.stderr)
    dataset_main = load_dataset(args.dataset_name, args.dataset_config, split=args.split)
    dataset_main = dataset_main.add_column("original_index", range(len(dataset_main)))

    if main_process:
        print(f"Loading structure dataset {args.dataset_name} ({args.structure_config}), split: {args.split}", file=sys.stderr)
    dataset_struct = load_dataset(args.dataset_name, args.structure_config, split=args.split)

    if args.limit:
        import random
        indices = list(range(len(dataset_main)))
        random.Random(42).shuffle(indices)
        indices = indices[:args.limit]
        dataset_main = dataset_main.select(indices)
        dataset_struct = dataset_struct.select(indices)

    truncate_tokenizer_name = args.truncate_tokenizer if args.truncate_tokenizer else (args.tokenizer if args.tokenizer else args.model_name)
    truncation_vars = {
        "truncate_tokenizer": truncate_tokenizer_name,
        "truncate_direction": args.truncate_direction,
        "truncate_backend": args.truncate_backend,
        "target_paper_tokens": args.target_paper_tokens,
        "cited_papers_tokens": args.cited_papers_tokens,
    }

    if main_process:
        if args.target_paper_tokens is None and args.cited_papers_tokens is None:
            logging.info("Prompt truncation disabled, neither --target_paper_tokens nor --cited_papers_tokens is set.")
        else:
            logging.info(
                "Prompt truncation by parts: target paper body budget %s tokens, cited papers shared budget %s tokens "
                "distributed equally among all cited papers of an example, the %s side of a part is cut off, "
                "tokenizer %s, backend %s.",
                args.target_paper_tokens if args.target_paper_tokens is not None else "unlimited",
                args.cited_papers_tokens if args.cited_papers_tokens is not None else "unlimited",
                args.truncate_direction,
                truncate_tokenizer_name,
                args.truncate_backend
            )
            if truncate_tokenizer_name != (args.tokenizer if args.tokenizer else args.model_name):
                logging.warning(
                    "Truncation tokenizer %s differs from the generation tokenizer %s, thus the token budgets are "
                    "counted with a different tokenization than the one the model sees.",
                    truncate_tokenizer_name,
                    args.tokenizer if args.tokenizer else args.model_name
                )

    template_env = jinja2.Environment()
    # Overrides the jinja2 built-in truncate (character based) with the token budget one, which
    # makes the truncation of the prompt parts independent of each other.
    template_env.filters["truncate"] = TokenBudgetTruncate({truncate_tokenizer_name: tokenizer})
    prompt_template = template_env.from_string(PROMPT_TEMPLATE)
    response_template = template_env.from_string(RESPONSE_TEMPLATE)

    total = 0

    if args.ext_dec and args.guidance:
        raise ValueError("Cannot use both --ext_dec and --guidance")

    if args.guidance:
        lm = Transformers(model, tokenizer=tokenizer, echo=False)

    ext_start_tag = "<ext>"
    ext_end_tag = "</ext>"

    if args.ext_dec:
        #all_tokens = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
        bpe_map = bytes_to_unicode()
        unicode_to_byte = {v: k for k, v in bpe_map.items()}

        all_tokens = vocab_token_to_bytes(tokenizer=tokenizer, token_id=list(range(len(tokenizer))),
                                          unicode_to_byte_map=unicode_to_byte,
                                          casefold=args.case_insensitive)
        token_prefix_tree = PrefixTree(
            list(zip(all_tokens, range(len(all_tokens))))
        )

    total_number_of_tokens_generated = 0
    total_number_of_proposed_speculative_tokens = 0
    total_number_of_accepted_speculative_tokens = 0

    if args.ext_dec:
        if args.fix_misalignment:
            init_automaton_to_copy = InitAutomaton(ext_start_tag.encode())
            init_automaton_to_copy.prepare_for_token_conversion(token_prefix_tree, track_direct=args.speculate_limit > 0)
        else:
            ext_start_tag_tokens = tokenizer.encode(ext_start_tag, add_special_tokens=False)
            init_automaton_to_copy = InitAutomaton(ext_start_tag_tokens)

    processed_indices = set()
    processed_prompts = {}
    output_path = Path(args.output_file)
    if output_path.exists():
        # Resume logic: ALL ranks must compute the same processed_indices so they
        # skip the same examples in the loop.  Under tensor parallelism every
        # rank must participate in every model.generate() call; if only rank 0
        # skipped, the other ranks would enter generate() alone and deadlock on
        # the collective communication.
        if main_process:
            print(f"Output file {args.output_file} already exists. Resuming state", file=sys.stderr)

        last_valid_byte = 0  # byte position of the end of the last valid JSON line
        with open(args.output_file, 'r', encoding='utf-8') as f:
            while True:
                line = f.readline()
                if not line:
                    break
                if not line.strip():
                    last_valid_byte = f.tell()
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    # Partial/corrupt line (e.g. from a mid-write crash).
                    # Don't count it — we will truncate the file here and
                    # re-process this example.
                    if main_process:
                        print(f"Warning: Truncating invalid JSON line at end of {args.output_file}: {line.strip()[:120]}...", file=sys.stderr)
                    break

                if "record_number" in data:
                    processed_indices.add(data["record_number"])
                    processed_prompts[data["record_number"]] = data.get("prompt", "")
                last_valid_byte = f.tell()
                if main_process:
                    total_number_of_tokens_generated += data.get("tokens", 0)
                    total_number_of_proposed_speculative_tokens += data.get("proposed_speculative_tokens", 0)
                    total_number_of_accepted_speculative_tokens += data.get("accepted_speculative_tokens", 0)
                    forward_call_counter.call_count += data.get("forward_cnt", 0)

        # Truncate any trailing partial line so that appending starts cleanly.
        if main_process and output_path.stat().st_size > last_valid_byte:
            with open(args.output_file, 'r+b') as f:
                f.truncate(last_valid_byte)

    total += len(processed_indices)
    skipped_too_long = 0
    skipped_too_short = 0
    # Under tensor parallelism every rank runs the identical (collective) forward
    # pass and produces the same output, so only rank 0 records results. The other
    # ranks must still execute the loop to participate in the collective generate.
    output_ctx = (open(args.output_file, 'a', newline='', encoding='utf-8')
                  if main_process else contextlib.nullcontext())
    with output_ctx as f:
        end_init = time.time()
        for item_main, item_struct in tqdm(zip(dataset_main, dataset_struct), disable=not main_process, total=len(dataset_main)):
            example_idx = item_main["original_index"]
            try:
                if item_main.get("id") != item_struct.get("id"):
                    raise ValueError(f"Dataset mismatch at example {example_idx}: {item_main.get('id')} != {item_struct.get('id')}")

                # Calculate raw structural depth based on nested 'content' levels, exactly like
                # dataset/create_prompt_response_format.py, to pick the correct subsection wording.
                struct_json = item_struct.get('related_work')
                if isinstance(struct_json, str):
                    try:
                        struct_json = json.loads(struct_json)
                    except json.JSONDecodeError:
                        pass
                max_depth = get_json_hierarchy_depth(struct_json)
                is_structured = max_depth >= 4

                reference_related_work = response_template.render(**item_main, structured=is_structured).strip()
                rw_words_count = len(reference_related_work.split())

                base_prompt = prompt_template.render(**item_main, structured=is_structured, rw_words_count=rw_words_count, **truncation_vars).strip()

                marker_idx = base_prompt.index(CONTEXT_MARKER)
                instructions_part = base_prompt[:marker_idx]
                context_document = base_prompt[marker_idx + 2:]  # skip the marker's leading "\n\n", keep "# Title\n..."

                if args.case_fold:
                    context_document = context_document.casefold()

                # Reconstructing keeps the plain (no ext_dec/guidance) prompt byte-identical to the
                # canonical dataset prompt when case_fold is off, since instructions_part + "\n\n" +
                # context_document == base_prompt.
                user_content = instructions_part + "\n\n" + context_document

                messages = []
                if args.ext_dec or args.guidance or args.tagged_prompt:
                    messages.append({"role": "system", "content": GROUNDING_CONSTRAINTS})
                    # Repeated after the material, as with long contexts models tend to forget the system-prompt
                    # instruction. Only the user message grows; the extractive context stays context_document alone.
                    user_content += "\n\n" + GROUNDING_CONSTRAINTS_REMINDER

                messages.append({"role": "user", "content": user_content})

                turn_of_reasoning_vars = {}
                if not args.enable_reasoning:
                    turn_of_reasoning_vars = turn_off_chat_template_reasoning_variables(args.model_name)

                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **turn_of_reasoning_vars
                )

                if example_idx in processed_indices:
                    expected_prompt = processed_prompts.get(example_idx, "")
                    assert prompt_compare_for_resume(prompt, expected_prompt, args.model_name), \
                        f"Prompt mismatch at resumed example {example_idx}.\n" \
                        f"Expected (from file):\n{repr(expected_prompt)}\n" \
                        f"Actual (generated):\n{repr(prompt)}\n" \
                        f"Dataset or arguments may have changed since the previous run."
                    continue

                if args.max_prompt_tokens is not None or args.min_prompt_tokens is not None:
                    # Same tokenization as the generation below. Skipped examples are not written,
                    # so a later run without the limit (e.g. on more GPUs) picks them up on resume.
                    prompt_tokens = len(tokenizer(prompt)["input_ids"])
                    if args.max_prompt_tokens is not None and prompt_tokens > args.max_prompt_tokens:
                        skipped_too_long += 1
                        logging.info(f"Skipping example {example_idx}: {prompt_tokens} prompt tokens > --max_prompt_tokens {args.max_prompt_tokens}")
                        continue
                    if args.min_prompt_tokens is not None and prompt_tokens < args.min_prompt_tokens:
                        skipped_too_short += 1
                        logging.info(f"Skipping example {example_idx}: {prompt_tokens} prompt tokens < --min_prompt_tokens {args.min_prompt_tokens}")
                        continue

                forward_cnt_before = forward_call_counter.call_count
                gen_start_time = time.time()

                logits_processor = None
                candidate_generator = None
                ext_dec_log_proc = None

                if args.guidance:
                    text_json = json.dumps(context_document)
                    grammar = f"""
        start: ( substring_match )* f_end
        f_end: TEXT
        TEXT: /(.|\\n)+/
        substring_hd[lazy]: TEXT "<ext>"
        substring_match: substring_hd substring "</ext>"
        substring: %regex {{ "substring_chars": {text_json} }}
        """
                    try:
                        if "gpt-oss" in args.model_name.lower():
                            thinking_grammar = f"""
        start: ( substring_match )* f_end <|end|>
        f_end: TEXT
        TEXT: /(.|\\n)+/
        substring_hd[lazy]: TEXT "<ext>"
        substring_match: substring_hd substring "</ext>"
        substring: %regex {{ "substring_chars": {text_json} }}
        """
                            lm_current = lm + prompt + "<|channel|>analysis<|message|>"  # 3 tokens
                            lm_current += lark(thinking_grammar, name="thinking", max_tokens=args.max_new_tokens)
                            thinking = lm_current["thinking"]
                            thinking_tokens_cnt = lm_current._get_usage().output_tokens
                            remaining_tokens = args.max_new_tokens - thinking_tokens_cnt - 8
                            if remaining_tokens > 0:
                                lm_current += "<|start|>assistant<|channel|>final<|message|>"  # 5 tokens
                                lm_current += lark(grammar, name="extracted_substring", max_tokens=remaining_tokens)
                                prediction = lm_current["extracted_substring"]
                            else:
                                # reasoning exhausted the whole token budget -> empty answer
                                prediction = ""

                        else:
                            lm_current = lm + prompt + lark(grammar, name="extracted_substring", max_tokens=args.max_new_tokens)
                            prediction = lm_current["extracted_substring"]

                            thinking = ""

                        if not prediction:
                            prediction = ""
                        prediction_tokens_cnt = lm_current._get_usage().output_tokens
                        output_special_tokens = ""
                        raw_prediction = prediction

                    except ValueError as e:
                        if "(grammar) too big" in str(e):
                            if main_process:
                                print(f"Guidance failed on doc of length {len(context_document)} due to lexer limits.",
                                      file=sys.stderr)
                            # Fallback or record as failure
                            prediction = ""
                            raw_prediction = ""
                            output_special_tokens = ""
                            thinking = ""
                            prediction_tokens_cnt = 0
                            # Optionally `continue` here if you want to skip the example entirely
                        else:
                            raise e

                else:
                    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

                    # Generate
                    if args.ext_dec:
                        init_automaton = copy.deepcopy(init_automaton_to_copy)

                        if args.fix_misalignment:
                            suffix_automaton = SuffixAutomaton((context_document.casefold() if args.case_insensitive else context_document).encode(),
                                                               ending=ext_end_tag.encode())
                            automaton = ExtractiveGuidanceAutomatonManager(suffix_automaton, init=init_automaton,
                                                                           connect_ending=True)
                            automaton.token_conversion(token_prefix_tree, track_direct=args.speculate_limit > 0)
                        else:
                            context_tokens = tokenizer.encode(context_document, add_special_tokens=False)

                            ext_end_tag_tokens = tokenizer.encode(ext_end_tag, add_special_tokens=False)
                            suffix_automaton = SuffixAutomaton(context_tokens, ending=ext_end_tag_tokens)
                            automaton = ExtractiveGuidanceAutomatonManager(suffix_automaton, init=init_automaton,
                                                                           connect_on_init=True, connect_ending=True)

                        decoding_state = DecodingState(
                            automaton_state={automaton.start_state}
                        )

                        # we don't skip the thinking part in this experiment, like in the others

                        ext_dec_log_proc = ExtractivelyGuidedLogitsProcessor(decoding_state, automaton)
                        logits_processor = LogitsProcessorList([ext_dec_log_proc])

                        if args.speculate_limit > 0:
                            candidate_generator = ExtractiveSpeculation(
                                decoding_state=decoding_state,
                                a=automaton,
                                max_speculative_tokens=args.speculate_limit
                            )

                            # dirty hack to set candidate generator
                            model._get_candidate_generator = lambda *args, **kwargs: candidate_generator

                    # Some multimodal Gemma variants return logits as (batch, 1, seq, vocab);
                    # generate()/_sample expects (batch, seq, vocab). Squeeze the spurious axis.
                    def _fix_logits_shape(module, args_, kwargs_, output):
                        logits = getattr(output, "logits", None)
                        if logits is not None and logits.dim() == 4 and logits.shape[1] == 1:
                            output.logits = logits.squeeze(1)
                        return output

                    _fix_h = model.register_forward_hook(_fix_logits_shape, with_kwargs=True)
                    try:
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False if args.disable_sampling else model.generation_config.do_sample,
                            logits_processor=logits_processor,
                            prefill_chunk_size=args.prefill_chunk_size,
                            # Assisted decoding needs a croppable (non sliding window) KV cache; see the helper.
                            **extractive_speculation_generate_kwargs(model, args.ext_dec, args.speculate_limit),
                        )
                    finally:
                        _fix_h.remove()

                if main_process:
                    if not args.guidance:
                        prediction_tokens = outputs[0][inputs['input_ids'].shape[1]:]
                        output_special_tokens, raw_prediction, thinking = output_processor(prediction_tokens)

                        if not raw_prediction:
                            raw_prediction = ""
                        prediction_tokens_cnt = prediction_tokens.shape[0]

                    prediction_without_tags = remove_ext_tags(raw_prediction)

                    total_number_of_tokens_generated += prediction_tokens_cnt

                    if args.case_fold:
                        raw_prediction = raw_prediction.casefold()

                    total += 1

                    if ext_dec_log_proc is not None:
                        total_number_of_proposed_speculative_tokens += ext_dec_log_proc.proposed_speculative_tokens_cnt
                        total_number_of_accepted_speculative_tokens += ext_dec_log_proc.accepted_speculative_tokens_cnt

                    print(
                        json.dumps({
                            "record_number": example_idx,
                            "id": item_main["id"],
                            "prompt": prompt,
                            "context_document": context_document,
                            "reference_related_work": reference_related_work,
                            "is_structured": is_structured,
                            "rw_words_count": rw_words_count,
                            "prediction": prediction_without_tags,
                            "raw_prediction": raw_prediction,
                            "thinking": thinking,
                            "output_special_tokens": output_special_tokens,
                            "tokens": prediction_tokens_cnt,
                            "forward_cnt": forward_call_counter.call_count - forward_cnt_before,
                            "proposed_speculative_tokens": ext_dec_log_proc.proposed_speculative_tokens_cnt if ext_dec_log_proc is not None else 0,
                            "accepted_speculative_tokens": ext_dec_log_proc.accepted_speculative_tokens_cnt if ext_dec_log_proc is not None else 0,
                            "speculative_acceptance_rate": ext_dec_log_proc.accepted_speculative_tokens_cnt / ext_dec_log_proc.proposed_speculative_tokens_cnt if ext_dec_log_proc is not None and ext_dec_log_proc.proposed_speculative_tokens_cnt > 0 else 0,
                            "gen_time": time.time() - gen_start_time
                        }, ensure_ascii=False),
                        file=f,
                        flush=True
                    )
            except Exception as e:
                if main_process:
                    logging.error(f"Error processing example {example_idx}: {e}")
                    print(f"Error processing example {example_idx}: {e}", file=sys.stderr)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

    if main_process:
        if args.max_prompt_tokens is not None:
            print(f"Skipped {skipped_too_long} examples with more than {args.max_prompt_tokens} prompt tokens "
                  f"(--max_prompt_tokens); they are left for a later run.", file=sys.stderr)
        if args.min_prompt_tokens is not None:
            print(f"Skipped {skipped_too_short} examples with fewer than {args.min_prompt_tokens} prompt tokens "
                  f"(--min_prompt_tokens); they are left for a later run.", file=sys.stderr)
        avg_tokens = total_number_of_tokens_generated / total if total > 0 else 0
        avg_forward_cnt = forward_call_counter.call_count / total if total > 0 else 0
        total_speculative_acceptance_rate = total_number_of_accepted_speculative_tokens / total_number_of_proposed_speculative_tokens if total_number_of_proposed_speculative_tokens > 0 else 0

        print(f"{avg_tokens},{avg_forward_cnt},{total_speculative_acceptance_rate},{end_init - start_init},{time.time() - end_init}")


if __name__ == "__main__":
    main()
