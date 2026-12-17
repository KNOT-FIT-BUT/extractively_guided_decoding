import argparse
import json
from tqdm import tqdm
from pathlib import Path
from datasets import load_dataset
from jinja2 import Environment, FileSystemLoader

def get_json_hierarchy_depth(node):
    """Calculates the maximum depth of nested 'content' levels in the JSON."""
    if isinstance(node, dict):
        content = node.get("content")
        if isinstance(content, list):
            return 1 + max((get_json_hierarchy_depth(child) for child in content), default=0)
        elif content is not None:
            # Reached the leaf level (e.g., sentence level dict)
            return 1
    elif isinstance(node, list):
        return max((get_json_hierarchy_depth(child) for child in node), default=0)
    return 0

def parse_args():
    parser = argparse.ArgumentParser(description="Format BUT-FIT/OARelatedWork dataset into prompt-response format.")
    parser.add_argument("--dataset_name", type=str, default="BUT-FIT/OARelatedWork", help="HuggingFace dataset name")
    parser.add_argument("--dataset_config", type=str, default="markdown", help="Dataset configuration to load (e.g., 'markdown', 'plaintext').")
    parser.add_argument("--structure_config", type=str, default="oa_related_work", help="Config to safely extract JSON structure from (e.g. 'oa_related_work').")
    parser.add_argument("--split", type=str, default="train", help="Dataset split to process.")
    parser.add_argument("--prompt_template", type=str, default="related_work_prompt.jinja2", help="Path to Jinja2 prompt template.")
    parser.add_argument("--response_template", type=str, default="related_work_response.jinja2", help="Path to Jinja2 response template.")
    parser.add_argument("--output_file", type=str, default="prompt_response_dataset.jsonl", help="Output JSONL file path.")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load primary dataset
    print(f"Loading primary dataset {args.dataset_name} ({args.dataset_config}), split: {args.split}")
    dataset_main = load_dataset(args.dataset_name, args.dataset_config, split=args.split)
    
    # Load structure dataset
    print(f"Loading structure dataset {args.dataset_name} ({args.structure_config}), split: {args.split}")
    dataset_struct = load_dataset(args.dataset_name, args.structure_config, split=args.split)
    
    # Setup Jinja2 environment
    prompt_path = Path(args.prompt_template).resolve()
    response_path = Path(args.response_template).resolve()
    
    # Create an environment that can load from both template directories
    env = Environment(loader=FileSystemLoader([str(prompt_path.parent), str(response_path.parent)]))
    
    prompt_template = env.get_template(prompt_path.name)
    response_template = env.get_template(response_path.name)
    
    # Process dataset
    print(f"Formatting dataset into {args.output_file}")
    with open(args.output_file, 'w', encoding='utf-8') as f:
        for i, (item_main, item_struct) in tqdm(enumerate(zip(dataset_main, dataset_struct)), total=len(dataset_main)):
            # Ensure we are aligning the correct rows
            if item_main.get("id") != item_struct.get("id"):
                raise ValueError(f"Dataset mismatch at index {i}: {item_main.get('id')} != {item_struct.get('id')}")
            
            # Calculate raw structural depth based on nested 'content' levels
            struct_json = item_struct.get('related_work')
            if isinstance(struct_json, str):
                try:
                    struct_json = json.loads(struct_json)
                except json.JSONDecodeError:
                    pass
                    
            max_depth = get_json_hierarchy_depth(struct_json)
            # Depth 4 indicates: Root -> Subsection -> Paragraph -> Sentence
            # Depth 3 indicates: Root -> Paragraph -> Sentence
            is_structured = max_depth >= 4

            # Render templates using dataset item fields
            response = response_template.render(**item_main, structured=is_structured).strip()
            rw_words_count = len(response.split())

            prompt = prompt_template.render(**item_main, structured=is_structured, rw_words_count=rw_words_count).strip()
            
            output_record = {
                "id": item_main.get("id"),
                "prompt": prompt,
                "response": response
            }
            f.write(json.dumps(output_record, ensure_ascii=False) + '\n')
                
    print("Done!")

if __name__ == "__main__":
    main()
