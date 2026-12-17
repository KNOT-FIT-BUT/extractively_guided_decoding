import json
import argparse

from extractivelyguidedgeneration.utils import normalize_for_resume_comparison

def extract_reasoning(input_file, output_file, model_name):
    print(f"Reading from {input_file}...")
    reasoning_traces = {}
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            prompt = normalize_for_resume_comparison(data['prompt'], model_name)
            if prompt in reasoning_traces and reasoning_traces[prompt] != data['thinking']:
                print(f"Warning: Duplicate prompt with different reasoning found for prompt: {prompt}. Overwriting previous reasoning.")
            reasoning_traces[prompt] = data['thinking']
                    
    print(f"Extracted {len(reasoning_traces)} thinking traces.")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(reasoning_traces, f, indent=4, ensure_ascii=False)
        
    print(f"Successfully saved reasoning traces to {output_file}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract thinking traces from greedy_res.jsonl")
    parser.add_argument("--input", "-i", type=str, default="greedy_res.jsonl", help="Input JSONL file")
    parser.add_argument("--output", "-o", type=str, default="greedy_reasoning.json", help="Output JSON file")
    parser.add_argument("--model", "-m", type=str, default="openai/gpt-oss-20b", help="Model name for normalization")
    
    args = parser.parse_args()
    extract_reasoning(args.input, args.output, args.model)
