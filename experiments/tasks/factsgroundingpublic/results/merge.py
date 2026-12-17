import os
import json
import glob
import argparse
import sys
from datasets import load_dataset
from tqdm import tqdm

def log(*args):
    print(*args, file=sys.stderr, flush=True)

import importlib.util
run_py_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "run.py")
try:
    spec = importlib.util.spec_from_file_location("run", run_py_path)
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
except Exception as e:
    log(f"Warning: Could not load run.py from {run_py_path}: {e}")
    run = None

def get_config_path_fragments(config):
    base_frag = os.path.join(
        f"ext_dec_{config['ext_dec']}",
        f"disable_sampling_{config['disable_sampling']}",
        f"fix_misalignment_{config['fix_misalignment']}",
        f"case_insensitive_{config['case_insensitive']}",
        f"case_fold_{config['case_fold']}",
        f"speculate_limit_{config['speculate_limit']}"
    )
    if config.get('tagged_prompt', False):
        # prompt-only ablation (configuration 17): run.py adds this level before guidance_*;
        # without it configuration 17 would share the fragments of configuration 2 and override them
        base_frag = os.path.join(base_frag, "tagged_prompt_True")
    guidance_val = config.get('guidance', False)
    frag_with_guidance = os.path.join(base_frag, f"guidance_{guidance_val}")
    
    if not guidance_val:
        return [frag_with_guidance, base_frag]
    else:
        return [frag_with_guidance]

def main():
    parser = argparse.ArgumentParser(description="Merge JSONL results.")
    parser.add_argument("--config", type=int, nargs="+", help="Config numbers to merge (index of config in run.py CONFIGURATIONS)")
    args = parser.parse_args()

    log("Loading mdocekal/FACTS-grounding-public dataset...")
    # Load the dataset
    dataset = load_dataset("mdocekal/FACTS-grounding-public", name="examples", split="public")
    
    # Store records for faster lookup
    hf_records = []
    
    ordinal = 0
    for row in dataset:
        hf_records.append({
            'record_number': ordinal,
            'system_instruction': row['system_instruction'],
            'user_request': row['user_request'],
            'context_document': row['context_document']
        })
        ordinal += 1
            
    # Function to find record based on fields
    def find_record_number(sys_inst, u_req, ctx_doc):
        for record in hf_records:
            if record['system_instruction'] == sys_inst and record['user_request'] == u_req and record['context_document'] == ctx_doc:
                return record['record_number']
        return None

    # Get all jsonl files in subdirectories (exclude files in the root directory)
    all_jsonl_files = [f for f in glob.glob("**/*.jsonl", recursive=True) if os.path.dirname(f)]
    
    path_frag_to_config_num = {}
    if run:
        for c_idx, cfg in enumerate(run.CONFIGURATIONS):
            for frag in get_config_path_fragments(cfg):
                path_frag_to_config_num[frag] = c_idx

    if args.config and run:
        valid_fragments = []
        for c_idx in args.config:
            if c_idx < 0 or c_idx >= len(run.CONFIGURATIONS):
                log(f"Warning: Config index {c_idx} is out of bounds.")
                continue
            valid_fragments.extend(get_config_path_fragments(run.CONFIGURATIONS[c_idx]))
            
        filtered_files = []
        for filepath in all_jsonl_files:
            file_dir = os.path.dirname(filepath)
            for frag in valid_fragments:
                if file_dir.endswith(frag):
                    filtered_files.append(filepath)
                    break
        all_jsonl_files = filtered_files
        log(f"Filtered files to {len(all_jsonl_files)} based on --config argument.")

    if not all_jsonl_files:
        log("No JSONL files found in subdirectories matching criteria.")
        return

    log(f"Found {len(all_jsonl_files)} JSONL files. Merging...")
    
    records_processed = 0
    records_missing_number = 0
    records_found_number = 0
    seen_ids = set()
    duplicates_found = 0
    config_counts = {}
    
    for filepath in tqdm(all_jsonl_files, desc="Processing files", file=sys.stderr):
        # The directory structure is the config identifier
        config_id = os.path.dirname(filepath)
        
        config_number = None
        for frag, c_idx in path_frag_to_config_num.items():
            if config_id.endswith(frag):
                config_number = c_idx
                break
        
        with open(filepath, 'r', encoding='utf-8') as infile:
            for line in infile:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    log(f"Skipping invalid JSON line in {filepath}")
                    continue
                    
                data['config_id'] = config_id
                if config_number is not None:
                    data['config_number'] = config_number
                
                if 'record_number' not in data:
                    records_missing_number += 1
                    
                    sys_inst = data.get('system_instruction', '')
                    u_req = data.get('user_request', '')
                    ctx_doc = data.get('context_document', '')
                    
                    rec_num = find_record_number(sys_inst, u_req, ctx_doc)
                    if rec_num is not None:
                        data['record_number'] = rec_num
                        records_found_number += 1
                    else:
                        raise RuntimeError(f"Could not find record_number in {filepath}")
                        
                path_parts = os.path.normpath(filepath).split(os.sep)
                model_name = "unknown"
                for i, part in enumerate(path_parts):
                    if part.startswith("ext_dec_") and i > 0:
                        model_name = path_parts[i-1]
                        break
                        
                data['model'] = model_name
                record_id = f"{model_name}_{config_number}_{data['record_number']}"
                if record_id in seen_ids:
                    duplicates_found += 1
                    continue
                
                seen_ids.add(record_id)
                data['id'] = record_id
                        
                sys.stdout.write(json.dumps(data) + '\n')
                records_processed += 1
                
                config_key = f"{model_name}_{config_number}"
                config_counts[config_key] = config_counts.get(config_key, 0) + 1
                
    sys.stdout.flush()

    log("\n--- Summary ---")
    log(f"Total records processed: {records_processed}")
    if duplicates_found > 0:
        log(f"Total duplicates removed: {duplicates_found}")
    if records_missing_number > 0:
        log(f"Records initially missing 'record_number': {records_missing_number}")
        log(f"Successfully recovered 'record_number' for: {records_found_number} records")
        if records_missing_number > records_found_number:
            log(f"Could not find 'record_number' for {records_missing_number - records_found_number} records.")

    log("\n--- Configuration Counts ---")
    counts_set = set()
    for config_key, count in sorted(config_counts.items()):
        log(f"{config_key}: {count}")
        counts_set.add(count)
        
    log("\n--- Sanity Check ---")
    if len(counts_set) == 1:
        log(f"SUCCESS: All configurations have exactly {counts_set.pop()} examples.")
    elif len(counts_set) == 0:
        log("WARNING: No configurations processed.")
    else:
        log("WARNING: Configurations have different numbers of examples!")

if __name__ == "__main__":
    main()
