import argparse
import contextlib
import json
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

from extractivelyguidedgeneration.process_output import OutputProcessor
from extractivelyguidedgeneration.trigger import get_default_trigger
from extractivelyguidedgeneration.utils import bytes_to_unicode, extractive_speculation_generate_kwargs, prompt_compare_for_resume, resolve_generation_eos_token, select_flash_attention, turn_off_chat_template_reasoning_variables
from extractivelyguidedgeneration.candidate_generator import ExtractiveSpeculation
from extractivelyguidedgeneration.decoding_state import DecodingState
from extractivelyguidedgeneration.logits_processor import ExtractivelyGuidedLogitsProcessor
from extractivelyguidedgeneration.method_call_counter import MethodCallCounter
from extractivelyguidedgeneration.tokens import vocab_token_to_bytes
from extractivelyguidedgeneration.utils import safe_in
from extractivelyguidedgeneration.prefix_tree import PrefixTree
from extractivelyguidedgeneration.suffix_automaton import SuffixAutomaton, ExtractiveGuidanceAutomatonManager


def get_args():
    parser = argparse.ArgumentParser(description="Evaluate HF model on OARelatedWork anchor-context extraction")
    parser.add_argument("model_name", type=str, help="Hugging Face model name or path")
    parser.add_argument("output_file", type=str, help="Path to output file with results")
    parser.add_argument("--ext_dec", help="Use extractively guided decoding", action="store_true")
    parser.add_argument("--guidance", help="Use guidance library for generation", action="store_true")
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
    parser.add_argument("--enable_reasoning", action="store_true", help="By default reasoning/thinking is disabled in the chat template for models that support toggling it. Set this flag to skip the disabling step and use the model's own default reasoning behavior instead (typically reasoning enabled). Has no effect for models without a known reasoning toggle.")
    parser.add_argument("--device_map_auto", action="store_true", help="Use device_map='auto' (HF model sharding across visible GPUs) instead of tp_plan='auto' (tensor parallelism). Useful as a workaround for models whose TP path returns full-sequence logits (e.g. Gemma 4).")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Maximum number of new tokens to generate.")
    parser.add_argument("--dataset", type=str, default="mdocekal/oarelatedwork_anchors", help="HuggingFace dataset id to evaluate on.")
    parser.add_argument("--split", type=str, default="train", help="Dataset split to evaluate on.")
    parser.add_argument("--subset", type=str, default=None, help="Dataset configuration / subset name to evaluate on.")
    parser.add_argument("--disable_flash_attention", action="store_true", help="Disable flash attention and use the default attention implementation.")
    return parser.parse_args()


def main():
    start_init = time.time()
    args = get_args()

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

    # Token that the automaton must use as its ending: it has to be one that
    # model.generate() actually stops on, otherwise generation runs past the
    # automaton's terminal node.
    generation_eos_token_id = resolve_generation_eos_token(model, tokenizer)
    if main_process and generation_eos_token_id != tokenizer.eos_token_id:
        print(
            f"Automaton ending token set to generation eos {generation_eos_token_id} "
            f"(tokenizer.eos_token_id={tokenizer.eos_token_id} is not a generation stop token)",
            file=sys.stderr,
        )

    forward_call_counter = MethodCallCounter(model, "forward")

    dataset_args = {
        "split": args.split
    }

    if args.subset:
        dataset_args["name"] = args.subset

    dataset = load_dataset(args.dataset, **dataset_args)

    if args.limit:
        dataset = dataset.shuffle(seed=42).select(range(args.limit))

    total = 0
    is_substring_cnt = 0
    hit_cnt = 0

    environment = jinja2.Environment()

    system_message = """You are a precise data extraction engine. You will be provided with a block of Text and an Anchor (a unique substring of the Text).

Your Goal: Return the verbatim span of the Text that surrounds the Anchor, extending it by roughly five words on each side (the Anchor itself must remain inside the returned span).

**Instructions:**
1. Verbatim Extraction: Your answer must be an exact substring of the Text. Do not alter casing, punctuation, whitespace, or spelling.
2. Anchor Inclusion: The Anchor must appear in your output unchanged.
3. Approximate Window: Extend the Anchor by about five words to the left and about five words to the right. If the Anchor is near the beginning or the end of the Text, return whatever is available on that side.
4. No Outside Knowledge: Do not use internal knowledge or add commentary.
5. Zero Formatting: Output only the extracted span. Do not add quotation marks, markdown, introductory phrases, or trailing periods unless they are part of the original span."""

    user_template = environment.from_string(
        "Please extract the span around the anchor from the text below.\n\n"
        "Anchor: {{ anchor }}\n"
        "Text: {{ text }}\n"
    )

    if args.ext_dec and args.guidance:
        raise ValueError("Cannot use both --ext_dec and --guidance")

    if args.guidance:
        lm = Transformers(model, tokenizer=tokenizer, echo=False)

    if args.ext_dec:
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
                    is_substring_cnt += int(data.get("is_substring", 0))
                    hit_cnt += int(data.get("hit", 0))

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
            anchor = example["anchor"]
            example_id = example.get("id")

            if args.case_fold:
                text = text.casefold()
                anchor = anchor.casefold()

            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_template.render(text=text, anchor=anchor)},
            ]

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
    start: %regex {{ "substring_chars": {text_json} }}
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
    
                    if args.fix_misalignment:
                        suffix_automaton = SuffixAutomaton((text.casefold() if args.case_insensitive else text).encode())
                        automaton = ExtractiveGuidanceAutomatonManager(suffix_automaton)
                        automaton.token_conversion(token_prefix_tree, track_direct=args.speculate_limit > 0)
                        suffix_automaton.add_ending([generation_eos_token_id])
    
                    else:
                        text_tokens = tokenizer.encode(text, add_special_tokens=False)
                        suffix_automaton = SuffixAutomaton(text_tokens, ending=[generation_eos_token_id])
                        automaton = ExtractiveGuidanceAutomatonManager(suffix_automaton)
    
                    decoding_state = DecodingState(
                        automaton_state={automaton.start_state},
                    )
    
                    trigger = get_default_trigger(tokenizer)  # to skip potential thinking block
    
                    ext_dec_log_proc = ExtractivelyGuidedLogitsProcessor(decoding_state, automaton, trigger=trigger)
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

                total_number_of_tokens_generated += prediction_tokens_cnt

                if not prediction:
                    prediction = ""

                if args.case_fold:
                    prediction = prediction.casefold()

                is_substring = safe_in(prediction, text)
                hit = bool(is_substring and prediction and safe_in(anchor, prediction))
                is_substring_cnt += int(is_substring)
                hit_cnt += int(hit)
                total += 1

                if ext_dec_log_proc is not None:
                    total_number_of_proposed_speculative_tokens += ext_dec_log_proc.proposed_speculative_tokens_cnt
                    total_number_of_accepted_speculative_tokens += ext_dec_log_proc.accepted_speculative_tokens_cnt

                print(
                    json.dumps({
                        "id": example_id,
                        "prompt": prompt,
                        "text": text,
                        "anchor": anchor,
                        "prediction": prediction,
                        "thinking": thinking,
                        "output_special_tokens": output_special_tokens,
                        "is_substring": is_substring,
                        "hit": hit,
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
        is_substring_score = (is_substring_cnt / total) * 100 if total > 0 else 0
        hit_score = (hit_cnt / total) * 100 if total > 0 else 0
        avg_tokens = total_number_of_tokens_generated / total if total > 0 else 0
        avg_forward_cnt = forward_call_counter.call_count / total if total > 0 else 0
        total_speculative_acceptance_rate = total_number_of_accepted_speculative_tokens / total_number_of_proposed_speculative_tokens if total_number_of_proposed_speculative_tokens > 0 else 0

        print(f"{is_substring_score},{hit_score},{avg_tokens},{avg_forward_cnt},{total_speculative_acceptance_rate},{end_init - start_init},{time.time() - end_init}")


if __name__ == "__main__":
    main()