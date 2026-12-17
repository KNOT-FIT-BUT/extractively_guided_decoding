#!/bin/bash

# Create the output directory if it doesn't exist
mkdir -p prompt_response

echo "Starting dataset generation..."

# Process the train split
echo "Processing 'train' split..."
python create_prompt_response_format.py \
    --split train \
    --output_file prompt_response/train.jsonl

# Process the validation split
echo "Processing 'validation' split..."
python create_prompt_response_format.py \
    --split validation \
    --output_file prompt_response/validation.jsonl

# Process the test split
echo "Processing 'test' split..."
python create_prompt_response_format.py \
    --split test \
    --output_file prompt_response/test.jsonl

echo "All jobs finished! Results saved in the 'prompt_response' folder."
