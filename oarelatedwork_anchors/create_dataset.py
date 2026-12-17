# -*- coding: UTF-8 -*-
"""
Creates an anchor-extraction dataset from the BUT-FIT/OARelatedWork (markdown
subset) train split. For each randomly selected sample we pick a unique
substring (the anchor) of a randomly chosen length from its ``hierarchy``
field and emit a record with fields ``id``, ``anchor`` and ``text``.

:author:     Martin Dočekal
"""
import argparse
import random
import sys

from datasets import load_dataset, Dataset
from typing import cast


def find_unique_anchor(text: str, length: int, rng: random.Random, max_attempts: int = 100) -> str | None:
    """
    Picks a substring of ``text`` of the given length that occurs exactly once.
    Tries up to ``max_attempts`` random starting positions before giving up.
    """
    if length <= 0 or len(text) < length:
        return None

    max_start = len(text) - length
    tried: set[int] = set()
    attempts = min(max_attempts, max_start + 1)
    for _ in range(attempts):
        start = rng.randint(0, max_start)
        if start in tried:
            continue
        tried.add(start)
        candidate = text[start:start + length]
        if text.count(candidate) == 1:
            return candidate
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an anchor-extraction dataset from BUT-FIT/OARelatedWork (markdown subset).",
    )
    parser.add_argument("--output", "-o", required=True,
                        help="Output path. Directory for save_to_disk or .jsonl/.json file when --format is given.")
    parser.add_argument("--format", choices=["arrow", "jsonl"], default="jsonl",
                        help="Output format. 'arrow' uses Dataset.save_to_disk, 'jsonl' writes line-delimited JSON.")
    parser.add_argument("-n", "--num-samples", type=int, default=1200,
                        help="Number of samples to produce.")
    parser.add_argument("--min-anchor-length", type=int, default=5,
                        help="Minimum anchor length in characters.")
    parser.add_argument("--max-anchor-length", type=int, default=200,
                        help="Maximum anchor length in characters.")
    parser.add_argument("--max-attempts-per-sample", type=int, default=50,
                        help="Maximum random starting positions tried when searching for a unique anchor in a sample.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--dataset", default="BUT-FIT/OARelatedWork",
                        help="HuggingFace dataset repo to load.")
    parser.add_argument("--subset", default="markdown", help="Dataset configuration / subset name.")
    parser.add_argument("--config", choices=["default", "no_longer_than_32k", "no_langer_than_32k", "paragraphs"], default="default",
                        help="Configuration/subset to generate. 'default' keeps the original document hierarchy, "
                             "'no_longer_than_32k' (or 'no_langer_than_32k') works only with documents having <= 32k characters, "
                             "and 'paragraphs' works on paragraph granularity.")
    parser.add_argument("--split", default="train", help="Split to draw samples from.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.min_anchor_length < 1 or args.max_anchor_length < args.min_anchor_length:
        print("Invalid anchor length range.", file=sys.stderr)
        return 1

    rng = random.Random(args.seed)

    subset_to_load = args.subset
    if args.config == "paragraphs" and args.subset == "markdown":
        subset_to_load = "flattened_sections"
        print("Automatically switching subset from 'markdown' to 'flattened_sections' for paragraphs config.", flush=True)

    print(f"Loading {args.dataset} ({subset_to_load}, split={args.split})...", flush=True)
    ds = load_dataset(args.dataset, subset_to_load, split=args.split)
    if "hierarchy" not in ds.column_names:
        print(f"Expected 'hierarchy' column not found. Available: {ds.column_names}", file=sys.stderr)
        return 1

    indices = list(range(len(ds)))
    rng.shuffle(indices)

    selected: list[dict] = []
    skipped_no_anchor = 0
    skipped_too_short = 0
    skipped_too_long = 0

    for idx in indices:
        if len(selected) >= args.num_samples:
            break

        text = ds[idx]["hierarchy"]
        if not text:
            skipped_too_short += 1
            continue

        sample_id = ds[idx]["id"] if "id" in ds.column_names else idx

        if args.config in ("no_longer_than_32k", "no_langer_than_32k"):
            text_str = text if isinstance(text, str) else str(text)
            if len(text_str) > 32000:
                skipped_too_long += 1
                continue
        elif args.config == "paragraphs":
            paragraphs = []
            if isinstance(text, list):
                # flattened_sections structure: list of sections
                for section in text:
                    if not isinstance(section, dict):
                        continue
                    section_paras = section.get("paragraphs")
                    if not section_paras or not isinstance(section_paras, list):
                        continue
                    for para in section_paras:
                        if isinstance(para, list):
                            # Each paragraph is a list of sentences (each sentence is a dict with 'text')
                            para_text = " ".join(s["text"] for s in para if isinstance(s, dict) and "text" in s).strip()
                            if para_text:
                                paragraphs.append(para_text)
                        elif isinstance(para, str):
                            p_str = para.strip()
                            if p_str:
                                paragraphs.append(p_str)
            else:
                # Fallback for plain string / markdown format
                paragraphs = [p.strip() for p in str(text).split("\n") if p.strip()]

            valid_paragraphs = [p for p in paragraphs if len(p) >= args.min_anchor_length]
            if not valid_paragraphs:
                skipped_too_short += 1
                continue

            # Select a random paragraph
            text = rng.choice(valid_paragraphs)
            p_idx = paragraphs.index(text)
            sample_id = f"{sample_id}_{p_idx}"

        # Ensure text is a string for anchor extraction
        if not isinstance(text, str):
            text = str(text)

        upper = min(args.max_anchor_length, len(text))
        if upper < args.min_anchor_length:
            skipped_too_short += 1
            continue

        length = rng.randint(args.min_anchor_length, upper)
        anchor = find_unique_anchor(text, length, rng, max_attempts=args.max_attempts_per_sample)
        if anchor is None:
            skipped_no_anchor += 1
            continue

        selected.append({
            "id": sample_id,
            "anchor": anchor,
            "text": text,
        })

    print(
        f"Collected {len(selected)} samples "
        f"(skipped: {skipped_too_short} too short, {skipped_too_long} too long, {skipped_no_anchor} no unique anchor found).",
        flush=True,
    )
    if len(selected) < args.num_samples:
        print(
            f"Warning: requested {args.num_samples} samples but only {len(selected)} could be created.",
            file=sys.stderr,
        )

    out_ds = Dataset.from_list(selected)

    if args.format == "jsonl":
        out_ds.to_json(args.output, force_ascii=False)
    else:
        out_ds.save_to_disk(args.output)
    print(f"Saved dataset to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
