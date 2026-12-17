import json
import argparse
import sys
from collections import Counter


def load_quality_verdicts(path: str) -> dict:
    """Loads {custom_id: 'Instruction Following' rating} from a quality api_results.jsonl file.

    Records whose response is missing, errored, or fails to parse are simply
    omitted from the returned dict (treated as "no verdict available" rather
    than as a failure), so the caller can be robust to partial judge coverage.
    """
    verdicts = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            if not line.strip():
                continue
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
                rating = json.loads(content)["Instruction Following"]
            except (KeyError, IndexError, TypeError, json.JSONDecodeError):
                print(f"Warning: could not extract rating for custom_id {custom_id} in {path}", file=sys.stderr)
                continue

            verdicts[str(custom_id)] = rating
    return verdicts


def main():
    parser = argparse.ArgumentParser(
        description="Filter merged predictions to those with quality_bool == True, "
        "OR-ing the 'Instruction Following' verdicts of whichever quality judges have a valid response "
        "for a given record (robust to partial/missing judge coverage)."
    )
    parser.add_argument("--merged_file", type=str, required=True, help="Path to merged predictions JSONL (e.g. merged_0_2_4_5_8_9_16.jsonl)")
    parser.add_argument(
        "--quality_results",
        type=str,
        nargs="+",
        required=True,
        help="One or more judge=path pairs, e.g. gpt-oss-20b=../quality/gpt-oss-20b/api_results.jsonl gemma-4-31B-it-AWQ=../quality/gemma-4-31B-it-AWQ/api_results.jsonl",
    )
    parser.add_argument("--output_file", type=str, default="filtered_quality_passed.jsonl", help="Path to write records that passed the quality gate")
    parser.add_argument("--log_file", type=str, default="filter_quality_log.txt", help="Path to write a per-record decision log")

    args = parser.parse_args()

    judges = {}
    for pair in args.quality_results:
        if "=" not in pair:
            parser.error(f"--quality_results entries must be judge=path, got: {pair}")
        judge, path = pair.split("=", 1)
        print(f"Loading quality verdicts for judge '{judge}' from {path}...")
        judges[judge] = load_quality_verdicts(path)
        print(f"  Loaded {len(judges[judge])} verdicts.")

    stats = Counter()
    written = 0

    with open(args.merged_file, "r", encoding="utf-8") as f_in, \
         open(args.output_file, "w", encoding="utf-8") as f_out, \
         open(args.log_file, "w", encoding="utf-8") as f_log:
        for line in f_in:
            if not line.strip():
                continue
            data = json.loads(line)
            custom_id = str(data.get("id"))
            if not custom_id or custom_id == "None":
                custom_id = f"{data.get('model')}_{data.get('config_number')}_{data.get('record_number')}"

            available = {}
            for judge, verdicts in judges.items():
                if custom_id in verdicts:
                    available[judge] = verdicts[custom_id]

            stats["total"] += 1

            if not available:
                stats["no_judge_verdict"] += 1
                f_log.write(f"{custom_id}\tNO_VERDICT\tno judge produced a usable response\n")
                continue

            pass_by = [judge for judge, rating in available.items() if rating != "Major Issue(s)"]
            quality_bool = len(pass_by) > 0

            ratings_str = ", ".join(f"{judge}={rating}" for judge, rating in available.items())
            if quality_bool:
                stats["passed"] += 1
                f_log.write(f"{custom_id}\tPASS\tpassed_by={pass_by}\tratings={{{ratings_str}}}\n")

                out_data = {
                    "id": custom_id,
                    "model": data.get("model"),
                    "config_number": data.get("config_number"),
                    "record_number": data.get("record_number"),
                    "user_request": data["user_request"],
                    "context_document": data["context_document"],
                    "prediction": data["prediction"],
                    "quality_passed_by": pass_by,
                    "quality_ratings": available,
                }
                f_out.write(json.dumps(out_data) + "\n")
                written += 1
            else:
                stats["failed"] += 1
                f_log.write(f"{custom_id}\tFAIL\tratings={{{ratings_str}}}\n")

    print(f"Done. Wrote {written} records to {args.output_file}.")
    print(
        f"Total={stats['total']} passed={stats['passed']} failed={stats['failed']} "
        f"no_judge_verdict={stats['no_judge_verdict']}"
    )
    print(f"Per-record decisions logged to {args.log_file}.")


if __name__ == "__main__":
    main()
