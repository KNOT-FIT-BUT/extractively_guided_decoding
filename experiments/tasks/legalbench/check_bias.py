#!/usr/bin/env python3
"""
Check how much of the case-insensitive exact match (EM_norm) on LegalBench comes
from the capitalisation of the first letter.

Input: one LegalBench output.jsonl written by run.py (records of the
`definition_extraction_cleaned` test split, in dataset order).

For every record with ``is_correct`` False, the script counts whether it is
correct after normalisation (``is_correct_norm``) and whether the prediction is
one of the answers of the corresponding example in the original
`definition_extraction` subset, split by the case of the first letter of the
prediction. It also prints the share of gold answers that start with a lower-case
letter in both dataset subsets.

Usage:
    ./check_bias.py <results dir>/<model>/.../output.jsonl
"""
from pathlib import Path
import json
from datasets import load_dataset


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="Checks case-form bias in results.")
    parser.add_argument("file", type=Path, help="Path to results file.")
    return parser.parse_args()


def load_results(file_path):
    results = []
    with open(file_path, "r") as f:
        for i, line in enumerate(f):
            data = json.loads(line)
            results.append(data)
    return results


def compare_results(results1, results2):
    diffs = []
    assert len(results1) == len(results2)
    for i in range(len(results1)):
        if results1[i]["is_correct_norm"] != results2[i]["is_correct_norm"]:
            diffs.append((i, results1[i], results2[i]))
    return diffs


def main():
    args = parse_args()
    results = load_results(args.file)

    dataset = load_dataset("mdocekal/legalbench", name="definition_extraction", trust_remote_code=True, split="test")
    dataset_cleaned = load_dataset("mdocekal/legalbench", name="definition_extraction_cleaned", trust_remote_code=True, split="test")

    suitable_samples = 0
    ok_normalization = 0
    ok_normalization_start_lower = 0
    ok_normalization_start_upper = 0
    ok_in_orig = 0
    ok_in_orig_start_lower = 0
    ok_in_orig_start_upper = 0
    for i, r in enumerate(results):
        if r["is_correct"] is False:
            suitable_samples += 1
            idx = int(dataset_cleaned[i]["index"])
            orig_sample = dataset[idx]
            ok_normalization += r["is_correct_norm"]
            if r["is_correct_norm"]:
                if r["prediction"][0].islower():
                    ok_normalization_start_lower += 1
                else:
                    ok_normalization_start_upper += 1

            if r["prediction"] in orig_sample["answer"]:
                ok_in_orig += 1
                if r["prediction"][0].islower():
                    ok_in_orig_start_lower += 1
                else:
                    ok_in_orig_start_upper += 1

    print("Total samples:", len(results))
    print(f"Suitable samples: {suitable_samples} ({suitable_samples / len(results) * 100:.2f}%)")
    print(f"Correct after normalization: {ok_normalization} ({ok_normalization / suitable_samples * 100:.2f}% our of suitable samples) ({ok_normalization / len(results) * 100:.2f}% out of all samples)")
    print(f"\tCorrect after normalization starting with lowercase: {ok_normalization_start_lower} ({ok_normalization_start_lower / ok_normalization * 100:.2f}% out of correct after normalization) ({ok_normalization_start_lower / len(results) * 100:.2f}% out of all samples)")
    print(f"\tCorrect after normalization starting with uppercase: {ok_normalization_start_upper} ({ok_normalization_start_upper / ok_normalization * 100:.2f}% out of correct after normalization) ({ok_normalization_start_upper / len(results) * 100:.2f}% out of all samples)")
    print(f"Correct in original: {ok_in_orig} ({ok_in_orig / suitable_samples * 100:.2f}% our of suitable samples) ({ok_in_orig / len(results) * 100:.2f}% out of all samples) ({ok_in_orig / ok_normalization * 100:.2f}% out of correct after normalization)")
    print(f"\tCorrect in original starting with lowercase: {ok_in_orig_start_lower} ({ok_in_orig_start_lower / ok_in_orig * 100:.2f}% out of correct in original) ({ok_in_orig_start_lower / len(results) * 100:.2f}% out of all samples)")
    print(f"\tCorrect in original starting with uppercase: {ok_in_orig_start_upper} ({ok_in_orig_start_upper / ok_in_orig * 100:.2f}% out of correct in original) ({ok_in_orig_start_upper / len(results) * 100:.2f}% out of all samples)")

    # calculate lower case and upper case bias in original dataset
    total = 0
    total_lower = 0
    total_upper = 0
    for sample in dataset:
        for ans in sample["answer"]:
            total += 1
            if ans[0].islower():
                total_lower += 1
            else:
                total_upper += 1
    print(f"Original dataset bias: {total_lower} lowercase answers ({total_lower / total * 100:.2f}%), {total_upper} uppercase answers ({total_upper / total * 100:.2f}%)")

    # calculate lower case and upper case bias in cleaned dataset
    total = 0
    total_lower = 0
    total_upper = 0
    for sample in dataset_cleaned:
        for ans in sample["answer"]:
            total += 1
            if ans[0].islower():
                total_lower += 1
            else:
                total_upper += 1
    print(f"Cleaned dataset bias: {total_lower} lowercase answers ({total_lower / total * 100:.2f}%), {total_upper} uppercase answers ({total_upper / total * 100:.2f}%)")


if __name__ == "__main__":
    main()
