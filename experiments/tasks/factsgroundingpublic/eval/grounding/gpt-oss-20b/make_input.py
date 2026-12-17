import json
import argparse


def main():
    parser = argparse.ArgumentParser(description="Construct input.jsonl for grounding batch creation")
    parser.add_argument("--filtered_file", type=str, required=True, help="Path to filtered_quality_passed.jsonl produced by filter_quality.py")
    parser.add_argument("--output_file", type=str, default="input.jsonl", help="Path to output input.jsonl")

    args = parser.parse_args()

    written_count = 0
    with open(args.filtered_file, "r", encoding="utf-8") as f_in, \
         open(args.output_file, "w", encoding="utf-8") as f_out:
        for line in f_in:
            if not line.strip():
                continue
            data = json.loads(line)

            out_data = {
                "model": data["model"],
                "config_number": data["config_number"],
                "record_number": data["record_number"],
                "user_query": data["user_request"],
                "context": data["context_document"],
                "response": data["prediction"],
            }

            f_out.write(json.dumps(out_data) + "\n")
            written_count += 1

    print(f"Done. Wrote {written_count} records to {args.output_file}.")


if __name__ == "__main__":
    main()
