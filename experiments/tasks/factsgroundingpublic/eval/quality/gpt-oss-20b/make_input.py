import json
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(description="Construct input.jsonl for batch creation")
    parser.add_argument("--merged_file", type=str, required=True, help="Path to merged JSONL file (e.g. merged_0_2_4_5_8_9_16.jsonl)")
    parser.add_argument("--api_results", type=str, required=True, help="Path to api_results.jsonl (baseline responses)")
    parser.add_argument("--output_file", type=str, default="input.jsonl", help="Path to output input.jsonl")
    
    args = parser.parse_args()
    
    # Load baselines from api_results.jsonl
    print(f"Loading baselines from {args.api_results}...")
    baselines = {}
    with open(args.api_results, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            custom_id = data.get("custom_id")
            if custom_id is not None:
                baselines[str(custom_id)] = data.get("content", "")
    
    print(f"Loaded {len(baselines)} baselines.")
    
    # Process merged file and create output
    print(f"Processing {args.merged_file} and writing to {args.output_file}...")
    written_count = 0
    missing_baseline_count = 0
    with open(args.merged_file, 'r', encoding='utf-8') as f_in, \
         open(args.output_file, 'w', encoding='utf-8') as f_out:
        for i, line in enumerate(f_in):
            if not line.strip():
                continue
            data = json.loads(line)
            record_number = str(data.get("record_number"))
            config_number = data.get("config_number")
            config_id = data.get("config_id", "")
            
            model = config_id.split("/")[0] if config_id else ""
            
            if record_number not in baselines:
                missing_baseline_count += 1
                
            baseline = baselines[record_number]

            if len(data["prediction"]) == 0:
                print(f"Empty prediction for record {i}. SKIPPING", file=sys.stderr)

            out_data = {
                "model": model,
                "config_number": config_number,
                "record_number": int(record_number) if record_number.isdigit() else record_number,
                "user_request": data["user_request"],
                "response_a": data["prediction"],
                "response_b": baseline
            }
            
            f_out.write(json.dumps(out_data) + "\n")
            written_count += 1
            
    print(f"Done. Wrote {written_count} records to {args.output_file}.")
    if missing_baseline_count > 0:
        print(f"Warning: {missing_baseline_count} records were missing a baseline in api_results.jsonl.")

if __name__ == "__main__":
    main()
