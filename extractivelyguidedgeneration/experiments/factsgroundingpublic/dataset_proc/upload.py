#!/usr/bin/env python
"""
Script to upload FACTS-grounding-public dataset to Hugging Face Hub.

This script loads examples.csv and data/evaluation_prompts.csv and uploads them
as a private dataset to the Hugging Face Hub with two configurations:
- examples
- evaluation_prompts

Each configuration has one split called 'public'.

:author: Martin Dočekal
"""

from pathlib import Path
from datasets import load_dataset
from huggingface_hub import login


def load_csv_as_dataset(csv_path: str) -> object:
    """
    Load a CSV file as a Hugging Face Dataset.

    Args:
        csv_path: Path to the CSV file

    Returns:
        Hugging Face Dataset
    """
    dataset = load_dataset("csv", data_files=csv_path, split="train")
    return dataset


def create_dataset_dict() -> dict:
    """
    Create a DatasetDict with two configurations: examples and evaluation_prompts.
    Each configuration has one split called 'public'.

    Returns:
        DatasetDict with two configurations
    """
    script_dir = Path(__file__).parent
    data_dir = script_dir / "data"

    # Load the datasets
    examples_path = data_dir / "examples.csv"
    evaluation_prompts_path = data_dir / "evaluation_prompts.csv"

    if not examples_path.exists():
        raise FileNotFoundError(f"examples.csv not found at {examples_path}")
    if not evaluation_prompts_path.exists():
        raise FileNotFoundError(f"evaluation_prompts.csv not found at {evaluation_prompts_path}")

    examples_dataset = load_csv_as_dataset(str(examples_path))
    evaluation_prompts_dataset = load_csv_as_dataset(str(evaluation_prompts_path))

    # Create a DatasetDict with two splits (one per configuration)
    # The push_to_hub method will handle the configuration based on config_name parameter
    dataset_dict = {
        "examples": examples_dataset,
        "evaluation_prompts": evaluation_prompts_dataset
    }

    return dataset_dict


def upload_to_hub(dataset_dict: dict, repo_id: str = "mdocekal/FACTS-grounding-public", private: bool = True) -> None:
    """
    Upload the dataset to Hugging Face Hub.

    Args:
        dataset_dict: Dictionary mapping config_name to Dataset
        repo_id: Repository ID on the Hub (default: "mdocekal/FACTS-grounding-public")
        private: Whether to create a private repository (default: True)
    """
    print(f"Uploading dataset to {repo_id}...")

    # Push each configuration as a separate dataset
    for config_name, dataset in dataset_dict.items():
        print(f"  Uploading configuration: {config_name}")
        dataset.push_to_hub(
            repo_id=repo_id,
            config_name=config_name,
            split="public",
            private=private
        )

    print(f"Dataset successfully uploaded to {repo_id}")


def create_readme(repo_id: str = "mdocekal/FACTS-grounding-public") -> str:
    """
    Create a README for the dataset.

    Args:
        repo_id: Repository ID on the Hub

    Returns:
        README content as string
    """
    readme_content = f"""---
license: cc-by-4.0
dataset_info:
  configs:
  - config_name: examples
    data_files:
    - split: public
      path: examples/public-*
  - config_name: evaluation_prompts
    data_files:
    - split: public
      path: evaluation_prompts/public-*
---

# FACTS-grounding-public

A reupload of the original [google/FACTS-grounding-public](https://huggingface.co/datasets/google/FACTS-grounding-public) dataset.

## Dataset Description

This dataset contains the FACTS (Factuality Assessment and Correction for Text Summarization) grounding data, originally released by Google.

### Dataset Features

Compared to the original HF upload, this version contains additional fields:
- `domain`: The domain classification of the example
- `type`: The type classification
- `high_level_type`: The high-level type classification

## Configurations

The dataset has two configurations:

### `examples`
The examples configuration with a single `public` split containing the example data.

### `evaluation_prompts`
The evaluation prompts configuration with a single `public` split containing the evaluation prompt data.

## Citation

Original dataset from [google/FACTS-grounding-public](https://huggingface.co/datasets/google/FACTS-grounding-public).

## License

The dataset uses the original dataset license.
"""
    return readme_content


def main():
    """Main function to load, create, and upload the dataset."""
    # Ensure we're logged in to Hugging Face
    try:
        login()
    except Exception as e:
        print(f"Warning: Could not login to Hugging Face: {e}")
        print("Make sure you have your HF token set up or use `huggingface-cli login`")

    # Create the dataset dictionary
    print("Creating dataset dictionary...")
    dataset_dict = create_dataset_dict()

    print("Dataset created with the following structure:")
    for config_name, dataset in dataset_dict.items():
        print(f"  {config_name}: {len(dataset)} examples (split: public)")

    # Upload to Hub
    upload_to_hub(dataset_dict)

    # Create and print README
    print("\nCreating README...")
    readme_content = create_readme()
    print("\nGenerated README:\n")
    print(readme_content)

    # Save README locally
    script_dir = Path(__file__).parent
    readme_path = script_dir.parent / "README.md"
    with open(readme_path, "w") as f:
        f.write(readme_content)
    print(f"\nREADME saved to {readme_path}")


if __name__ == "__main__":
    main()








