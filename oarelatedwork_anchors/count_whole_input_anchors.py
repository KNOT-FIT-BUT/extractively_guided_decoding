# -*- coding: UTF-8 -*-
"""
Counts samples of the anchor-extraction datasets produced by :mod:`create_dataset`
in which the anchor covers the whole input text.

:author:     Martin Dočekal
"""
import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_FILES = [
    os.path.join(SCRIPT_DIR, "oarelatedwork_anchors_paragraphs.jsonl"),
    os.path.join(SCRIPT_DIR, "oarelatedwork_anchors_no_longer_than_32k.jsonl"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count samples where the anchor covers the whole input text.")
    parser.add_argument("files", nargs="*", default=DEFAULT_FILES, help="Dataset jsonl files.")
    parser.add_argument("--show", action="store_true", help="Print the matching samples.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for path in args.files:
        with open(path, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        whole = [r for r in records if r["anchor"] == r["text"]]
        print(f"{os.path.basename(path)}: {len(whole)} of {len(records)} samples "
              f"({100 * len(whole) / len(records):.1f}%) have the anchor equal to the whole input; "
              f"shortest input has {min(len(r['text']) for r in records)} characters")
        if args.show:
            for r in whole:
                print(f"\t{r['id']}\t{r['text']!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
