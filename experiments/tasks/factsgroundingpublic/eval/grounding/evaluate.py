#!/usr/bin/env python3
"""
End-to-end evaluation script for the grounding step, analogous to running the
`facts-grounding-v2-benchmark-starter.ipynb` notebook's
`facts_grounding_v2_task` + `calculate_accuracy_and_ci` over the whole
dataset, but for batch-processed local judges (gpt-oss-20b,
gemma-4-31B-it-AWQ) and multiple decoding configurations / models at once.

For every record in the merged predictions file it recomputes:
  - quality_bool: True iff at least one quality judge with a usable response
    said something other than "Major Issue(s)" (same OR-semantics as the
    notebook's judge loop, robust to a judge missing a record - see
    filter_quality.py).
  - grounding_score: 0.0 if quality_bool is False (matching the notebook's
    `outputs["grounding_score"] = 0`), otherwise the mean of the per-judge
    grounding booleans (all sentences 'supported'/'no_rad') across whichever
    grounding judges answered for that record (see parse_grounding.py).

It then groups records by (model, decoding configuration - parsed out of
config_id) and writes one aggregated row per group to a CSV, in the spirit of
../squad/evaluation.csv / ../legalbench/evaluation.csv. Unlike those tasks,
this dataset has no separate generation-time wall-clock log (no run_time /
init_time), so the CSV instead reports the per-record generation stats
(tokens, forward_cnt, gen_time, speculative_acceptance_rate) that are already
present in the merged predictions file, averaged per group.

Besides the combined `quality_pass_rate` / `grounding_score` (ensembled over
whichever judges answered, as above), the CSV also reports what the score
would look like using ONLY that single judge for the whole pipeline
(`quality_{judge}_pass_rate` and `grounding_{judge}_solo_score`), so a judge
is directly comparable to the ensemble on the same 0-gated scale: that
judge's own quality verdict decides pass/fail for a record (independent of
the other judge), a record that judge fails contributes 0.0 to its solo
grounding score (mirroring the notebook's per-judge gate, just not OR'd with
another judge), and a record it passes contributes that judge's own
grounding verdict. The `*_n` columns are each judge's own response coverage
(how many records it actually produced a usable quality verdict for).
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict

from filter_quality import load_quality_verdicts
from parse_grounding import load_grounding_verdicts

CONFIG_BOOL_FLAGS = [
    "ext_dec",
    "disable_sampling",
    "fix_misalignment",
    "case_insensitive",
    "case_fold",
]


def parse_config_flags(config_id: str) -> dict:
    """Parses the decoding-configuration flags embedded in a config_id string.

    e.g. "Qwen_Qwen2.5-0.5B-Instruct/ext_dec_True/disable_sampling_False/
    fix_misalignment_True/case_insensitive_False/case_fold_False/
    speculate_limit_0/guidance_True"
    """
    flags = {}
    for key in CONFIG_BOOL_FLAGS:
        m = re.search(rf"{key}_(True|False)", config_id)
        flags[key] = (m.group(1) == "True") if m else None

    m = re.search(r"speculate_limit_(\d+)", config_id)
    flags["speculate_limit"] = int(m.group(1)) if m else 0

    # "guidance" is only present in config_id for some models/configs; when
    # absent it means guidance was not used.
    m = re.search(r"guidance_(True|False)", config_id)
    flags["guidance"] = (m.group(1) == "True") if m else False

    return flags


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def count_answered(values):
    return sum(1 for v in values if v is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--merged_file", type=str, required=True, help="Path to merged predictions JSONL (e.g. ../merged_0_2_4_5_8_9_16.jsonl)")
    parser.add_argument(
        "--quality_results", type=str, nargs="+", required=True,
        help="One or more judge=path pairs for quality api_results.jsonl files, e.g. gpt-oss-20b=../quality/gpt-oss-20b/api_results.jsonl",
    )
    parser.add_argument(
        "--grounding_results", type=str, nargs="+", required=True,
        help="One or more judge=path pairs for grounding api_results.jsonl files, e.g. gpt-oss-20b=gpt-oss-20b/api_results.jsonl",
    )
    parser.add_argument("--output_file", type=str, default="evaluation.csv", help="Path to write the aggregated per-model/config CSV")
    parser.add_argument("--per_record_output", type=str, default=None, help="Optional path to also write the per-record scores as JSONL")

    args = parser.parse_args()

    quality_judges = {}
    for pair in args.quality_results:
        judge, path = pair.split("=", 1)
        print(f"Loading quality verdicts for judge '{judge}' from {path}...", file=sys.stderr)
        quality_judges[judge] = load_quality_verdicts(path)

    grounding_judges = {}
    for pair in args.grounding_results:
        judge, path = pair.split("=", 1)
        print(f"Loading grounding verdicts for judge '{judge}' from {path}...", file=sys.stderr)
        grounding_judges[judge] = load_grounding_verdicts(path)

    quality_judge_names = list(quality_judges.keys())
    grounding_judge_names = list(grounding_judges.keys())

    def new_group():
        return {
            "config_id": None,
            "quality_bool": [],
            "grounding_score": [],
            "tokens": [],
            "forward_cnt": [],
            "gen_time": [],
            "speculative_acceptance_rate": [],
            "quality_by_judge": {j: [] for j in quality_judge_names},
            "grounding_by_judge": {j: [] for j in grounding_judge_names},
        }

    groups = defaultdict(new_group)

    per_record_out = open(args.per_record_output, "w", encoding="utf-8") if args.per_record_output else None

    n_records = 0
    with open(args.merged_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            n_records += 1
            custom_id = str(data["id"])
            model = data["model"]
            config_number = data["config_number"]

            quality_by_judge = {
                judge: (verdicts[custom_id] != "Major Issue(s)") if custom_id in verdicts else None
                for judge, verdicts in quality_judges.items()
            }
            available_quality = {j: v for j, v in quality_by_judge.items() if v is not None}
            quality_bool = any(available_quality.values())

            # The actual recorded grounding verdicts (as produced by the real,
            # ensemble-quality-gated pipeline), used for the combined score.
            actual_grounding_by_judge = {
                judge: verdicts.get(custom_id)
                for judge, verdicts in grounding_judges.items()
            }
            if quality_bool:
                available_grounding = {j: v for j, v in actual_grounding_by_judge.items() if v is not None}
                grounding_score = mean(list(available_grounding.values())) if available_grounding else 0.0
            else:
                grounding_score = 0.0

            # What the score would look like using ONLY that judge, end to
            # end: this judge's own quality verdict gates its own grounding
            # score (0.0 if this judge alone would have failed quality),
            # independent of what the other judge said.
            solo_grounding_by_judge = {}
            for judge in grounding_judge_names:
                qj = quality_by_judge.get(judge)
                if qj is None:
                    solo_grounding_by_judge[judge] = None
                elif qj is False:
                    solo_grounding_by_judge[judge] = 0.0
                else:
                    solo_grounding_by_judge[judge] = actual_grounding_by_judge.get(judge)

            key = (model, config_number)
            g = groups[key]
            if g["config_id"] is None:
                g["config_id"] = data["config_id"]
            g["quality_bool"].append(quality_bool)
            g["grounding_score"].append(grounding_score)
            g["tokens"].append(data.get("tokens"))
            g["forward_cnt"].append(data.get("forward_cnt"))
            g["gen_time"].append(data.get("gen_time"))
            g["speculative_acceptance_rate"].append(data.get("speculative_acceptance_rate"))
            for judge in quality_judge_names:
                g["quality_by_judge"][judge].append(quality_by_judge[judge])
            for judge in grounding_judge_names:
                g["grounding_by_judge"][judge].append(solo_grounding_by_judge[judge])

            if per_record_out is not None:
                per_record_out.write(json.dumps({
                    "id": custom_id,
                    "model": model,
                    "config_number": config_number,
                    "quality": quality_bool,
                    "grounding_score": grounding_score,
                }) + "\n")

    if per_record_out is not None:
        per_record_out.close()

    fieldnames = [
        "model", "config_number",
        *CONFIG_BOOL_FLAGS, "speculate_limit", "guidance",
        "n", "quality_pass_rate", "grounding_score",
        *[f"quality_{j}_pass_rate" for j in quality_judge_names],
        *[f"quality_{j}_n" for j in quality_judge_names],
        *[f"grounding_{j}_solo_score" for j in grounding_judge_names],
        *[f"grounding_{j}_solo_n" for j in grounding_judge_names],
        "avg_tokens", "avg_forward_cnt", "avg_gen_time", "total_speculative_acceptance_rate",
    ]

    with open(args.output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for (model, config_number) in sorted(groups.keys()):
            g = groups[(model, config_number)]
            flags = parse_config_flags(g["config_id"])
            row = {
                "model": model,
                "config_number": config_number,
                **flags,
                "n": len(g["quality_bool"]),
                "quality_pass_rate": mean(g["quality_bool"]),
                "grounding_score": mean(g["grounding_score"]),
                "avg_tokens": mean(g["tokens"]),
                "avg_forward_cnt": mean(g["forward_cnt"]),
                "avg_gen_time": mean(g["gen_time"]),
                "total_speculative_acceptance_rate": mean(g["speculative_acceptance_rate"]),
            }
            for judge in quality_judge_names:
                row[f"quality_{judge}_pass_rate"] = mean(g["quality_by_judge"][judge])
                row[f"quality_{judge}_n"] = count_answered(g["quality_by_judge"][judge])
            for judge in grounding_judge_names:
                row[f"grounding_{judge}_solo_score"] = mean(g["grounding_by_judge"][judge])
                row[f"grounding_{judge}_solo_n"] = count_answered(g["grounding_by_judge"][judge])
            writer.writerow(row)

    print(f"Processed {n_records} records into {len(groups)} (model, config) groups.", file=sys.stderr)
    print(f"Wrote {args.output_file}.", file=sys.stderr)


if __name__ == "__main__":
    main()
