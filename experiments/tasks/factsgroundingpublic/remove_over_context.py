#!/usr/bin/env python3
"""
Removes records whose prompt no longer matches the one facts_grounding_public.py generates now
that it truncates the context document to fit prompt + max_new_tokens into the context window.

A record is affected exactly when its stored (untruncated) prompt is longer than the prompt token
budget, which is the very condition under which the generation script truncates. After the
removal the generation script regenerates those examples on resume, with truncation.

Dry run by default, --apply rewrites the files and keeps the original as <file>.bak.

Example:

    ./remove_over_context.py Qwen/Qwen2.5-0.5B-Instruct results/Qwen_Qwen2.5-0.5B-Instruct/*/*/*/*/*/*/guidance_True/output.jsonl
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

from extractivelyguidedgeneration.utils import CONTEXT_RESERVE_TOKENS, model_context_window, prompt_token_budget


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_name", help="Model (and tokenizer) the outputs were generated with.")
    parser.add_argument("files", nargs="+", type=Path, help="output.jsonl files to clean.")
    parser.add_argument("--tokenizer", default=None, help="Tokenizer, if different from the model.")
    parser.add_argument("--max_new_tokens", type=int, default=4096, help="Must match the generation run.")
    parser.add_argument("--max_context_len", type=int, default=None, help="Defaults to the model config, as in the generation script.")
    parser.add_argument("--apply", action="store_true", help="Rewrite the files. Without it only reports.")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer if args.tokenizer else args.model_name)
    max_context_len = args.max_context_len if args.max_context_len is not None \
        else model_context_window(AutoConfig.from_pretrained(args.model_name))
    budget = prompt_token_budget(max_context_len, args.max_new_tokens)
    print(f"Context window {max_context_len}, max_new_tokens {args.max_new_tokens}, reserve {CONTEXT_RESERVE_TOKENS} "
          f"-> prompt budget {budget} tokens", file=sys.stderr)
    if budget is None:
        print("Context window unknown, nothing is truncated, thus nothing to remove.", file=sys.stderr)
        return 0

    for path in args.files:
        kept, removed = [], []
        with open(path, encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                if not line.strip():
                    continue
                record = json.loads(line)
                prompt_len = len(tokenizer(record["prompt"])["input_ids"])
                if prompt_len > budget:
                    removed.append((record.get("record_number", f"line {line_idx}"), prompt_len))
                else:
                    kept.append(line if line.endswith("\n") else line + "\n")

        print(f"{path}: {len(kept) + len(removed)} records, {len(removed)} affected {removed}", file=sys.stderr)
        if args.apply and removed:
            shutil.copy2(path, path.with_name(path.name + ".bak"))
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(kept)
            print(f"  rewritten, original kept in {path.name}.bak", file=sys.stderr)

    if not args.apply:
        print("Dry run, use --apply to rewrite the files.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
