#!/usr/bin/env python3
"""
Compare two SQuAD output files (output.jsonl written by run.py) record by record.

Prints every example whose ``is_correct`` flag differs between the two files,
with both predictions, the gold answers, the question and the context.
Both files must contain the same examples in the same order.

Usage:
    ./diff.py <output.jsonl of run A> <output.jsonl of run B>
"""
import sys
from pathlib import Path
import os
import json
import csv


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="Compare results.")
    parser.add_argument("file1", type=Path, help="Path to the first evaluation jsonl file.")
    parser.add_argument("file2", type=Path, help="Path to the second evaluation jsonl file.")
    return parser.parse_args()


def load_results(file_path):
    results = {}
    with open(file_path, "r") as f:
        for i, line in enumerate(f):
            data = json.loads(line)
            results[i] = data
    return results


def compare_results(results1, results2):
    diffs = []
    assert len(results1) == len(results2)
    for i in range(len(results1)):
        if results1[i]["is_correct"] != results2[i]["is_correct"]:
            diffs.append((i, results1[i], results2[i]))
    return diffs


def main():
    args = parse_args()
    results1 = load_results(args.file1)
    results2 = load_results(args.file2)

    diffs = compare_results(results1, results2)

    if not diffs:
        print("No differences found.")
    else:
        print(f"Differences found in {len(diffs)} cases:")
        for idx, res1, res2 in diffs:
            print(f"Index: {idx}")
            print(f"File 1 - Prediction: {res1['prediction_special_tokens']}, Is Correct: {res1['is_correct']}, Is Substring: {res1['is_substring']}")
            print(f"File 2 - Prediction: {res2['prediction_special_tokens']}, Is Correct: {res2['is_correct']}, Is Substring: {res2['is_substring']}")
            print(f"Ground Truth: {res1['answers']}")
            print(f"Question: {res1['question']}")
            print(f"Context: {res1['context']}")
            print("-" * 40)


if __name__ == "__main__":
    main()
