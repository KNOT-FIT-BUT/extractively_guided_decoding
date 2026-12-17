import json
import argparse
import sys
from collections import defaultdict, Counter


def load_grounding_verdicts(path: str) -> dict:
    """Loads {custom_id: bool_ans} from a grounding api_results.jsonl file.

    bool_ans mirrors the notebook's parse_ufg_rev21_verdict: True iff every
    evaluated sentence is labeled 'supported' or 'no_rad' (i.e. none are
    'not_supported'). Records with a missing/errored/unparsable response are
    omitted (treated as "no verdict available"), so callers can be robust to
    partial judge coverage.
    """
    verdicts = {}
    for line_num, line in enumerate(_read_lines(path), start=1):
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            print(f"Warning: could not parse JSON on line {line_num} of {path}", file=sys.stderr)
            continue

        custom_id = data.get("custom_id")
        if custom_id is None:
            continue

        if data.get("error"):
            continue

        try:
            content = data["response"]["body"]["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            evaluations = parsed["evaluations"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError):
            print(f"Warning: could not extract evaluations for custom_id {custom_id} in {path}", file=sys.stderr)
            continue

        if not evaluations:
            print(f"Warning: empty evaluations for custom_id {custom_id} in {path}", file=sys.stderr)
            continue

        bool_ans = all(ev.get("label") in ("supported", "no_rad") for ev in evaluations)
        verdicts[str(custom_id)] = bool_ans

    return verdicts


def _read_lines(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield line


def main():
    parser = argparse.ArgumentParser(
        description="Combine per-judge grounding verdicts into a per-record grounding_score, "
        "and aggregate into an overall mean over all records in the merged predictions file "
        "(records that failed or lack a quality verdict score 0, matching the notebook)."
    )
    parser.add_argument("--merged_file", type=str, required=True, help="Path to merged predictions JSONL (defines the full universe of records)")
    parser.add_argument("--filtered_file", type=str, required=True, help="Path to filtered_quality_passed.jsonl produced by filter_quality.py")
    parser.add_argument(
        "--grounding_results",
        type=str,
        nargs="+",
        required=True,
        help="One or more judge=path pairs, e.g. gpt-oss-20b=gpt-oss-20b/api_results.jsonl gemma-4-31B-it-AWQ=gemma-4-31B-it-AWQ/api_results.jsonl",
    )
    parser.add_argument("--output_file", type=str, default="grounding_results.jsonl", help="Path to write per-record grounding results")

    args = parser.parse_args()

    judges = {}
    for pair in args.grounding_results:
        if "=" not in pair:
            parser.error(f"--grounding_results entries must be judge=path, got: {pair}")
        judge, path = pair.split("=", 1)
        print(f"Loading grounding verdicts for judge '{judge}' from {path}...")
        judges[judge] = load_grounding_verdicts(path)
        print(f"  Loaded {len(judges[judge])} verdicts.")

    quality_passed = set()
    with open(args.filtered_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            quality_passed.add(str(json.loads(line)["id"]))

    per_model_scores = defaultdict(list)
    all_scores = []
    stats = Counter()

    with open(args.merged_file, "r", encoding="utf-8") as f_in, \
         open(args.output_file, "w", encoding="utf-8") as f_out:
        for line in f_in:
            if not line.strip():
                continue
            data = json.loads(line)
            custom_id = str(data.get("id"))
            model = data.get("model")

            if custom_id not in quality_passed:
                grounding_score = 0.0
                per_judge = {}
                stats["quality_failed"] += 1
            else:
                per_judge = {judge: verdicts[custom_id] for judge, verdicts in judges.items() if custom_id in verdicts}
                if per_judge:
                    grounding_score = sum(per_judge.values()) / len(per_judge)
                    stats["scored"] += 1
                else:
                    grounding_score = 0.0
                    stats["quality_passed_no_grounding_verdict"] += 1
                    print(f"Warning: {custom_id} passed quality but has no grounding verdict from any judge. Scoring 0.", file=sys.stderr)

            all_scores.append(grounding_score)
            per_model_scores[model].append(grounding_score)

            f_out.write(json.dumps({
                "id": custom_id,
                "model": model,
                "config_number": data.get("config_number"),
                "record_number": data.get("record_number"),
                "quality_passed": custom_id in quality_passed,
                "grounding_per_judge": per_judge,
                "grounding_score": grounding_score,
            }) + "\n")

    print(f"\nWrote {len(all_scores)} records to {args.output_file}.")
    print(
        f"scored={stats['scored']} quality_failed={stats['quality_failed']} "
        f"quality_passed_no_grounding_verdict={stats['quality_passed_no_grounding_verdict']}"
    )

    overall_mean = sum(all_scores) / len(all_scores) if all_scores else 0.0
    print(f"\nOverall grounding score (mean over all {len(all_scores)} records): {overall_mean:.4f}")

    print("\nPer response-generation model:")
    for model, scores in sorted(per_model_scores.items()):
        print(f"  {model}: n={len(scores)} mean={sum(scores) / len(scores):.4f}")


if __name__ == "__main__":
    main()
