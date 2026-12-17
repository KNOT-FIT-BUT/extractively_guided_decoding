# -*- coding: UTF-8 -*-
"""
Uploads a jsonl dataset produced by :mod:`create_dataset` to the HuggingFace
Hub.

:author:     Martin Dočekal
"""
import argparse
import os
import sys

from datasets import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload a jsonl dataset to the HuggingFace Hub.")
    parser.add_argument("data_files", nargs="*", default=[], help="One or more jsonl files to upload (will auto-detect configurations based on name).")
    parser.add_argument("--default", default=None, help="JSONL file(s) for the 'default' configuration.")
    parser.add_argument("--no-longer-than-32k", default=None, help="JSONL file(s) for the 'no_longer_than_32k' configuration.")
    parser.add_argument("--no-langer-than-32k", default=None, help="Alias for --no-longer-than-32k.")
    parser.add_argument("--paragraphs", default=None, help="JSONL file(s) for the 'paragraphs' configuration.")
    parser.add_argument("--repo-id", default="mdocekal/oarelatedwork_anchors", help="Target repository id on the Hub, e.g. 'username/my-dataset'.")
    parser.add_argument("--split", default="train", help="Split name to assign to the uploaded data.")
    parser.add_argument("--private", action="store_true", help="Create/keep the repository as private.")
    parser.add_argument("--token", default=None,
                        help="HuggingFace token. If omitted, the token cached via `huggingface-cli login` is used.")
    parser.add_argument("--commit-message", default=None, help="Optional commit message for the upload.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))

    configs = {
        "default": [],
        "no_longer_than_32k": [],
        "paragraphs": []
    }

    # 1. If explicit configurations are passed via command-line options
    has_explicit_configs = any([
        args.default is not None,
        args.no_longer_than_32k is not None,
        args.no_langer_than_32k is not None,
        args.paragraphs is not None
    ])

    if has_explicit_configs:
        if args.default is not None:
            configs["default"].append(args.default)
        if args.no_longer_than_32k is not None or args.no_langer_than_32k is not None:
            configs["no_longer_than_32k"].append(args.no_longer_than_32k or args.no_langer_than_32k)
        if args.paragraphs is not None:
            configs["paragraphs"].append(args.paragraphs)

    # 2. Else, if positional files are provided, classify them
    elif args.data_files:
        for file_path in args.data_files:
            if "no_longer_than_32k" in file_path or "no_langer_than_32k" in file_path:
                configs["no_longer_than_32k"].append(file_path)
            elif "paragraphs" in file_path:
                configs["paragraphs"].append(file_path)
            elif "default" in file_path:
                configs["default"].append(file_path)
            else:
                configs["default"].append(file_path)

    # 3. Else, fall back to default files in the script directory if they exist
    else:
        default_file = os.path.join(script_dir, "oarelatedwork_anchors_default.jsonl")
        if os.path.exists(default_file):
            configs["default"].append(default_file)

        no_longer_than_32k_file = os.path.join(script_dir, "oarelatedwork_anchors_no_longer_than_32k.jsonl")
        if os.path.exists(no_longer_than_32k_file):
            configs["no_longer_than_32k"].append(no_longer_than_32k_file)

        paragraphs_file = os.path.join(script_dir, "oarelatedwork_anchors_paragraphs.jsonl")
        if os.path.exists(paragraphs_file):
            configs["paragraphs"].append(paragraphs_file)

    uploaded_any = False
    for config_name, files in configs.items():
        if not files:
            continue
        print(f"Loading {files} for configuration '{config_name}' as split '{args.split}'...", flush=True)
        dataset = load_dataset("json", data_files={args.split: files})

        print(f"Pushing configuration '{config_name}' to '{args.repo_id}' (private={args.private})...", flush=True)
        push_kwargs = {"private": args.private, "config_name": config_name}
        if args.token is not None:
            push_kwargs["token"] = args.token
        if args.commit_message is not None:
            push_kwargs["commit_message"] = args.commit_message

        dataset.push_to_hub(args.repo_id, **push_kwargs)
        print(f"Upload of configuration '{config_name}' complete.")
        uploaded_any = True

    if not uploaded_any:
        print("No files specified or detected for upload.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())