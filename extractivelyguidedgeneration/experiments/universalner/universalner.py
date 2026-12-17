import argparse
import contextlib
import json
import logging
import os
import sys
import time
import copy
from pathlib import Path
import uuid
import evaluate
import jinja2
import torch
from guidance import gen, lark
from guidance.models import Transformers
from datasets import load_dataset, concatenate_datasets, get_dataset_config_names, Dataset, get_dataset_split_names
from tqdm import tqdm
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer, LogitsProcessorList, PreTrainedModel, PreTrainedTokenizerBase

from extractivelyguidedgeneration.candidate_generator import ExtractiveSpeculation
from extractivelyguidedgeneration.decoding_state import DecodingState
from extractivelyguidedgeneration.logits_processor import ExtractivelyGuidedLogitsProcessor
from extractivelyguidedgeneration.method_call_counter import MethodCallCounter
from extractivelyguidedgeneration.prefix_tree import PrefixTree
from extractivelyguidedgeneration.process_output import OutputProcessor
from extractivelyguidedgeneration.suffix_automaton import SuffixAutomaton, ExtractiveGuidanceAutomatonManager, \
    InitAutomaton
from extractivelyguidedgeneration.tokens import vocab_token_to_bytes
from extractivelyguidedgeneration.trigger import get_default_trigger
from extractivelyguidedgeneration.utils import bytes_to_unicode, extractive_speculation_generate_kwargs, normalize_for_resume_comparison, prompt_compare_for_resume, resolve_generation_eos_token, select_flash_attention, turn_off_chat_template_reasoning_variables

SCRIPT_DIR = Path(__file__).parent.resolve()

def get_args():
    parser = argparse.ArgumentParser(description="Evaluate HF model on Universal NER")
    parser.add_argument("model_name", type=str, help="Hugging Face model name or path")
    parser.add_argument("output_file", type=str, help="Path to output file with results")
    parser.add_argument("--ext_dec", help="Use extractively guided decoding", action="store_true")
    parser.add_argument("--guidance", help="Use guidance library for generation", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of examples for testing")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Data type for model")
    parser.add_argument("--few-shot", type=int, default=0, help="Number of few-shot examples to include")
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

    return parser.parse_args()


def obtain_dataset(split: str) -> Dataset:
    """
    Load the Universal NER dataset and concatenate all sub-datasets into a single Dataset object.

    :param split: The dataset split to load (e.g., "train", "test", "validation"). If given configurations do not have the specified split, it will be skipped.
    :return: A concatenated Dataset object containing all examples from the Universal NER dataset.
    """
    all_configs = get_dataset_config_names("mdocekal/universal_ner")

    all_sub_datasets = []
    for config in all_configs:
        splits = get_dataset_split_names("mdocekal/universal_ner", config_name=config)
        if split not in splits:
            continue
        ds = load_dataset("mdocekal/universal_ner", config, split=split)
        ds = ds.add_column("config", [config] * len(ds))  # Add a column to identify the config for each example
        ds = ds.add_column("lang_code", [config.split("_")[0]] * len(ds))  # Extract language code from config name
        all_sub_datasets.append(ds)

    dataset = concatenate_datasets(all_sub_datasets)
    return dataset


def convert_prediction_to_bio(prediction: str, text: str, token_offsets: list[int]) -> tuple[list[str], list[str], list[str]]:
    """
    Convert the model's prediction into BIO format tags aligned with the original text tokens.

    :param prediction: The raw string output from the model containing extracted entities marked with special tags.
    :param text: The original input text from which entities were extracted.
    :param token_offsets: A list of start character positions of the tokens in the original text.
    :return:
        A list of BIO tags corresponding to each token in the original text.
        List of entities
        List of entities that are substrings of text
    """
    bio_tags = ["O"] * len(token_offsets)
    entities = []
    entities_in_text = []

    if not prediction:
        return bio_tags, entities, entities_in_text

    for record in prediction.splitlines():
        if not record.strip():
            continue

        try:
            entity_type, entity_text = record.split(",", 1)
        except ValueError:
            continue

        entity_type = entity_type.strip().upper()
        if entity_type not in {"PER", "ORG", "LOC"}:
            continue

        entity_text = entity_text.strip()
        entities.append((entity_type, entity_text))

        if entity_text in text:
            entities_in_text.append((entity_type, entity_text))

        if len(entity_text) == 0:
            continue

        start_idx = 0
        while (start_idx := text.find(entity_text, start_idx)) != -1:
            end_idx = start_idx + len(entity_text)
            begin = True
            for i, token_start in enumerate(token_offsets):
                token_end = token_offsets[i + 1] if i < len(token_offsets) - 1 else len(text)
                if token_start >= end_idx:
                    break
                if not (end_idx <= token_start or start_idx >= token_end):  # intersection
                    if bio_tags[i] != "O":  # Only tag if it hasn't been tagged already (in case of overlapping entities)
                        break
                    bio_tags[i] = f"B-{entity_type}" if begin else f"I-{entity_type}"
                    begin = False

            start_idx = end_idx

    return bio_tags, entities, entities_in_text


def align_tokens_to_text(text: str, tokens: list[str]) -> list[int]:
    """
    Aligns tokens to the text.

    :param text: The text to align tokens to.
    :param tokens: Tokenized text.
    :return: A list of start character positions of the tokens in the text.
    """

    positions = []
    current_pos = 0
    for token in tokens:
        start_idx = text.find(token, current_pos)
        positions.append(start_idx)
        if start_idx != -1:
            current_pos = start_idx + len(token)
    return positions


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

    # Token that the model actually stops generation on; the automaton always
    # allows it so the model can terminate. It must be a real generation stop
    # token, otherwise the model cannot end while inside an extractive span.
    generation_eos_token_id = resolve_generation_eos_token(model, tokenizer)
    if main_process and generation_eos_token_id != tokenizer.eos_token_id:
        print(
            f"allways_allow eos set to generation eos {generation_eos_token_id} "
            f"(tokenizer.eos_token_id={tokenizer.eos_token_id} is not a generation stop token)",
            file=sys.stderr,
        )

    forward_call_counter = MethodCallCounter(model, "forward")

    dataset = obtain_dataset(split="test")
    
    dataset = dataset.add_column("original_index", range(len(dataset)))

    if args.limit and args.limit < len(dataset):
        # Stratified subsample preserving the per-config distribution.
        # stratify_by_column requires the column to be a ClassLabel feature.
        dataset = dataset.class_encode_column("config")
        dataset = dataset.train_test_split(
            train_size=args.limit, stratify_by_column="config", seed=42
        )["train"]

    total = 0

    environment = jinja2.Environment()

    ext_start_tag = ","
    ext_end_tag = "\n"

    system_message = f"""You are a highly accurate Named Entity Recognition (NER) system. Your task is to extract specific named entities from the text provided by the user. 

**Extraction Rules:**
1. Extract only entities belonging to the following categories:
   - **PER** (Person): Names of people (e.g., historical figures, fictional characters, individuals).
   - **ORG** (Organization): Companies, institutions, agencies, or other formal groups.
   - **LOC** (Location): Physical places, cities, countries, geographical regions, etc.
2. The user will provide a language code (e.g., en, sv, tl). Use this code to accurately identify entities within the linguistic context of that specific language.
3. Output the extracted entities in CSV format, where each line contains the entity type and the entity text, separated by a comma.
4. If a specific entity type is not found in the text, do not generate any rows for it.

**Output Format Rules:**
- Output strictly in CSV format. 
- Do not include any conversational text, explanations, or markdown formatting (like ```csv) outside of the data itself.
- Do not generate a header row. Each line of output must represent one extracted entity in the format: `type,entity`.
- Each subsequent line must represent one extracted entity. If there are multiple entities of the same type, each must be on a separate line.

**Examples:**
PER,Alan Mathison Turing
ORG,United Nations
LOC,Prague
"""

    user_template = environment.from_string(
        "Please extract named entities from the following text\n"
        "Language Code: {{ lang_code }}\n"
        "Text: {{ text }}\n"
    )
    few_shot_messages = []

    if args.few_shot > 0:
        dataset_train = obtain_dataset(split="train")

        few_shot_examples = dataset_train.shuffle(seed=42).select(range(args.few_shot))

        for ex in few_shot_examples:
            text = ex["text"]
            if args.case_fold:
                text = text.casefold()

            few_shot_messages.append(
                {"role": "user", "content": user_template.render(text=text, lang_code=ex["lang_code"])},
            )
            entities = ex["entities"]
            content = ""
            if len(entities) > 0:
                if args.case_fold:
                    for ent in entities:
                        ent["text"] = ent["text"].casefold()

                content = "\n".join(f"{ent['type']},{ent['text']}" for ent in entities)

            few_shot_messages.append(
                {"role": "assistant", "content": content}
            )

    if args.ext_dec and args.guidance:
        raise ValueError("Cannot use both --ext_dec and --guidance")

    if args.guidance:
        lm = Transformers(model, tokenizer=tokenizer, echo=False)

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

    predictions, references = [], []

    experiment_id = str(uuid.uuid4())
    seqeval = evaluate.load("seqeval", experiment_id=experiment_id)

    if args.ext_dec:
        if args.fix_misalignment:
            init_automaton_to_copy = InitAutomaton(ext_start_tag.encode())
            init_automaton_to_copy.prepare_for_token_conversion(token_prefix_tree, track_direct=args.speculate_limit > 0)
        else:
            ext_start_tag_tokens = tokenizer.encode(ext_start_tag, add_special_tokens=False)
            init_automaton_to_copy = InitAutomaton(ext_start_tag_tokens)

    allways_allow = torch.tensor([generation_eos_token_id], device=model.device)

    entities_cnt, entities_in_text_cnt = 0, 0

    start_offset = 0
    resumed_prompts = []
    output_path = Path(args.output_file)
    if output_path.exists():
        # Resume logic: ALL ranks must compute the same start_offset so they
        # skip the same examples in the loop.  Under tensor parallelism every
        # rank must participate in every model.generate() call; if only rank 0
        # skipped, the other ranks would enter generate() alone and deadlock on
        # the collective communication.
        if main_process:
            print(f"Output file {args.output_file} already exists. Resuming state", file=sys.stderr)

        last_valid_byte = 0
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
                    if main_process:
                        print(f"Warning: Truncating invalid JSON line at end of {args.output_file}: {line.strip()[:120]}...", file=sys.stderr)
                    break

                start_offset += 1
                last_valid_byte = f.tell()
                resumed_prompts.append(data.get("prompt", ""))
                if main_process:
                    total_number_of_tokens_generated += data.get("tokens", 0)
                    total_number_of_proposed_speculative_tokens += data.get("proposed_speculative_tokens", 0)
                    total_number_of_accepted_speculative_tokens += data.get("accepted_speculative_tokens", 0)
                    forward_call_counter.call_count += data.get("forward_cnt", 0)
                    entities_cnt += len(data.get("all_entities", []))
                    entities_in_text_cnt += len(data.get("entities_as_substring", []))
                    predictions.append(data.get("prediction_bio", []))
                    references.append(data.get("reference", []))

        # Truncate any trailing partial line so that appending starts cleanly.
        if main_process and output_path.stat().st_size > last_valid_byte:
            with open(args.output_file, 'r+b') as f:
                f.truncate(last_valid_byte)

    total += start_offset
    # Under tensor parallelism every rank runs the identical (collective) forward
    # pass and produces the same output, so only rank 0 records results. The other
    # ranks must still execute the loop to participate in the collective generate.
    output_ctx = (open(args.output_file, 'a', newline='', encoding='utf-8')
                  if main_process else contextlib.nullcontext())
    with output_ctx as f:
        end_init = time.time()
        for example in tqdm(dataset, disable=not main_process):
            text = example["text"]

            if args.case_fold:
                text = text.casefold()

            messages = [
                {"role": "system", "content": system_message},
            ]

            messages.extend(few_shot_messages)

            messages.append(
                {"role": "user", "content": user_template.render(text=text, lang_code=example["lang_code"])},
            )

            turn_of_reasoning_vars = {}
            if not args.enable_reasoning:
                turn_of_reasoning_vars = turn_off_chat_template_reasoning_variables(args.model_name)

            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **turn_of_reasoning_vars
            )

            if start_offset > 0:
                assert prompt_compare_for_resume(prompt, resumed_prompts[len(resumed_prompts) - start_offset], args.model_name), \
                    f"Prompt mismatch at resumed example {len(resumed_prompts) - start_offset}.\n" \
                    f"Expected (from file):\n{repr(resumed_prompts[len(resumed_prompts) - start_offset])}\n" \
                    f"Actual (generated):\n{repr(prompt)}\n" \
                    f"Dataset or arguments may have changed since the previous run."
                start_offset -= 1
                continue

            forward_cnt_before = forward_call_counter.call_count
            gen_start_time = time.time()

            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

            logits_processor = None
            candidate_generator = None
            ext_dec_log_proc = None
            
            if args.guidance:
                text_json = json.dumps(text)
                grammar = f"""
start: [record ("\\n" record)* "\\n"?]
record: entity_type "," substring
entity_type: "PER" | "ORG" | "LOC"
substring: %regex {{ "substring_chars": {text_json} }}
"""
                if "gpt-oss" in args.model_name.lower():
                    thinking_grammar = """
        start: TEXT <|end|>
        TEXT: /(.|\\n)+/
        """
                    lm_current = lm + prompt + "<|channel|>analysis<|message|>"
                    lm_current += lark(thinking_grammar, name="thinking", max_tokens=args.max_new_tokens)
                    thinking = lm_current["thinking"]
                    thinking_tokens_cnt = lm_current._get_usage().output_tokens

                    lm_current += "<|start|>assistant<|channel|>final<|message|>"
                    lm_current += lark(grammar, name="extracted_substring", max_tokens=max(1, args.max_new_tokens - thinking_tokens_cnt - 8))
                    prediction = lm_current["extracted_substring"]
                else:
                    lm_current = lm + prompt + lark(grammar, name="extracted_substring", max_tokens=args.max_new_tokens)
                    prediction = lm_current["extracted_substring"]
                    thinking = ""

                if not prediction:
                    prediction = ""
                prediction_tokens_cnt = lm_current._get_usage().output_tokens
                output_special_tokens = ""
            else:
                # Generate
                if args.ext_dec:
                    init_automaton = copy.deepcopy(init_automaton_to_copy)
                    if args.fix_misalignment:
                        suffix_automaton = SuffixAutomaton((text.casefold() if args.case_insensitive else text).encode(),
                                                           ending=ext_end_tag.encode())
    
                        automaton = ExtractiveGuidanceAutomatonManager(suffix_automaton, init=init_automaton,
                                                                       connect_ending=True)
                        automaton.token_conversion(token_prefix_tree, track_direct=args.speculate_limit > 0)
    
                    else:
                        context_tokens = tokenizer.encode(text, add_special_tokens=False)
    
                        ext_end_tag_tokens = tokenizer.encode(ext_end_tag, add_special_tokens=False)
                        suffix_automaton = SuffixAutomaton(context_tokens, ending=ext_end_tag_tokens)
                        automaton = ExtractiveGuidanceAutomatonManager(suffix_automaton, init=init_automaton,
                                                                       connect_on_init=True, connect_ending=True)
    
                    decoding_state = DecodingState(
                        automaton_state={automaton.start_state}
                    )
                    trigger = get_default_trigger(tokenizer)  # to skip potential thinking block
                    ext_dec_log_proc = ExtractivelyGuidedLogitsProcessor(
                        decoding_state, automaton, allways_allow=allways_allow, trigger=trigger
                    )
                    logits_processor = LogitsProcessorList([ext_dec_log_proc])
    
                    if args.speculate_limit > 0:
                        candidate_generator = ExtractiveSpeculation(
                            decoding_state=decoding_state,
                            a=automaton,
                            max_speculative_tokens=args.speculate_limit,
                            trigger=trigger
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
                        eos_token_id=generation_eos_token_id,
                        # Assisted decoding needs a croppable (non sliding window) KV cache; see the helper.
                        **extractive_speculation_generate_kwargs(model, args.ext_dec, args.speculate_limit),
                    )
                finally:
                    _fix_h.remove()
                    
            if main_process:
                if not args.guidance:
                    prediction_tokens = outputs[0, inputs['input_ids'].shape[1]:]
                    output_special_tokens, prediction, thinking = output_processor(prediction_tokens)
                    prediction_tokens_cnt = prediction_tokens.shape[0]
                    if not prediction:
                        prediction = ""

                total_number_of_tokens_generated += prediction_tokens_cnt

                if args.case_fold:
                    prediction = prediction.casefold()

                token_offsets = align_tokens_to_text(text, example["tokens"])

                bio_prediction, all_entities, entities_as_substring = convert_prediction_to_bio(prediction, text, token_offsets)
                entities_cnt += len(all_entities)
                entities_in_text_cnt += len(entities_as_substring)

                predictions.append(bio_prediction)
                references.append(example["ner_tags_str"])
                total += 1

                if ext_dec_log_proc is not None:
                    total_number_of_proposed_speculative_tokens += ext_dec_log_proc.proposed_speculative_tokens_cnt
                    total_number_of_accepted_speculative_tokens += ext_dec_log_proc.accepted_speculative_tokens_cnt

                res = seqeval.compute(predictions=[bio_prediction], references=[example["ner_tags_str"]])

                print(
                    json.dumps({
                        "prompt": prompt,
                        "text": text,
                        "lang_code": example["lang_code"],
                        "reference": example["ner_tags_str"],
                        "prediction_bio": bio_prediction,
                        "prediction": prediction,
                        "thinking": thinking,
                        "output_special_tokens": output_special_tokens,
                        "precision": res['overall_precision'],
                        "recall": res['overall_recall'],
                        "f1": res['overall_f1'],
                        "accuracy": res['overall_accuracy'],
                        "is_substring": len(entities_as_substring) / len(all_entities) if len(all_entities) > 0 else 0,
                        "all_entities": all_entities,
                        "entities_as_substring": entities_as_substring,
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

    if main_process:
        results = seqeval.compute(predictions=predictions, references=references)

        avg_tokens = total_number_of_tokens_generated / total if total > 0 else 0
        avg_forward_cnt = forward_call_counter.call_count / total if total > 0 else 0
        total_speculative_acceptance_rate = total_number_of_accepted_speculative_tokens / total_number_of_proposed_speculative_tokens if total_number_of_proposed_speculative_tokens > 0 else 0
        is_substring_score = entities_in_text_cnt / entities_cnt if entities_cnt > 0 else 0

        print(f"{results['overall_precision']},{results['overall_recall']},{results['overall_f1']},{results['overall_accuracy']},{is_substring_score},{avg_tokens},{avg_forward_cnt},{total_speculative_acceptance_rate},{end_init - start_init},{time.time() - end_init}")


if __name__ == "__main__":
    main()
