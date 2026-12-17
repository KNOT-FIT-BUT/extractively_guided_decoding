#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

OUTPUT="${OUTPUT:-${SCRIPT_DIR}/oarelatedwork_anchors.jsonl}"
NUM_SAMPLES="${NUM_SAMPLES:-1200}"
SEED="${SEED:-42}"
MIN_LEN="${MIN_LEN:-5}"
MAX_LEN="${MAX_LEN:-50}"
FORMAT="${FORMAT:-jsonl}"

if [ "${FORMAT}" = "jsonl" ]; then
    if [[ "${OUTPUT}" == *.jsonl ]]; then
        BASE_OUTPUT="${OUTPUT%.jsonl}"
        OUT_DEFAULT="${BASE_OUTPUT}_default.jsonl"
        OUT_32K="${BASE_OUTPUT}_no_longer_than_32k.jsonl"
        OUT_PARAGRAPHS="${BASE_OUTPUT}_paragraphs.jsonl"
    else
        OUT_DEFAULT="${OUTPUT}_default.jsonl"
        OUT_32K="${OUTPUT}_no_longer_than_32k.jsonl"
        OUT_PARAGRAPHS="${OUTPUT}_paragraphs.jsonl"
    fi
else
    # Arrow format (directories)
    OUT_DEFAULT="${OUTPUT}_default"
    OUT_32K="${OUTPUT}_no_longer_than_32k"
    OUT_PARAGRAPHS="${OUTPUT}_paragraphs"
fi

echo "Creating 'default' configuration..."
python "${SCRIPT_DIR}/create_dataset.py" \
    --output "${OUT_DEFAULT}" \
    --config default \
    --num-samples "${NUM_SAMPLES}" \
    --min-anchor-length "${MIN_LEN}" \
    --max-anchor-length "${MAX_LEN}" \
    --seed "${SEED}" \
    --format "${FORMAT}" \
    "$@"

echo "Creating 'no_longer_than_32k' configuration..."
python "${SCRIPT_DIR}/create_dataset.py" \
    --output "${OUT_32K}" \
    --config no_longer_than_32k \
    --num-samples "${NUM_SAMPLES}" \
    --min-anchor-length "${MIN_LEN}" \
    --max-anchor-length "${MAX_LEN}" \
    --seed "${SEED}" \
    --format "${FORMAT}" \
    "$@"

echo "Creating 'paragraphs' configuration..."
python "${SCRIPT_DIR}/create_dataset.py" \
    --output "${OUT_PARAGRAPHS}" \
    --config paragraphs \
    --num-samples "${NUM_SAMPLES}" \
    --min-anchor-length "${MIN_LEN}" \
    --max-anchor-length "${MAX_LEN}" \
    --seed "${SEED}" \
    --format "${FORMAT}" \
    "$@"