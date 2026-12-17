#!/usr/bin/env bash
# End-to-end benchmark for ONE model (both stopping modes), on idle GPUs only.
#
#   MODEL=Qwen/Qwen2.5-0.5B-Instruct GPUS=3 ./run_model.sh
#   MODEL=meta-llama/Llama-3.3-70B-Instruct GPUS=auto NGPUS=1 ./run_model.sh
#
# Environment variables (defaults in brackets):
#   MODEL       HF model id (required)
#   GPUS        comma-separated nvidia-smi indices, or "auto" = first NGPUS idle GPUs [auto]
#   NGPUS       GPUs to pick with GPUS=auto [model preset]
#   FORCE=1     start even if the chosen GPUs are not idle (timings will be contaminated)
#   MODES       stopping modes to run ["fixed natural"]
#   N_TOKENS    fixed mode length [64]
#   SAMPLE      examples (stratified by length quintile) [100]
#   REPS        repetitions [3]
#   SUBSET      no_longer_than_32k | paragraphs [no_longer_than_32k]
#   BACKENDS    subset of the five backends [all]
#   PYTHON      interpreter [python]
#   EXTRA       extra arguments for e2e_benchmark.py (e.g. "--limit 5")
# Per-model presets follow the paper's setup: Olmo-3.1-32B in nf4 (--load_in_4bit), Llama-3.3-70B in nf4 with
# device_map=auto (--load_in_4bit --device_map_auto); gpt-oss max_new_tokens 4096 (set inside e2e_benchmark.py).
# To wrap in SLURM etc., set GPUS to the allocated devices (or FORCE=1 when the scheduler isolates them).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL:?set MODEL}"
PYTHON="${PYTHON:-python}"
MODES="${MODES:-fixed natural}"
N_TOKENS="${N_TOKENS:-64}"
SAMPLE="${SAMPLE:-100}"
REPS="${REPS:-3}"
SUBSET="${SUBSET:-no_longer_than_32k}"
BACKENDS="${BACKENDS:-hf_plain hf_egd_fix hf_egd_nofix guidance_unconstrained guidance_constrained}"
EXTRA="${EXTRA:-}"

MODEL_ARGS=()
PRESET_NGPUS=1
case "$MODEL" in
  allenai/Olmo-3.1-32B-Instruct)     MODEL_ARGS=(--load_in_4bit) ;;
  meta-llama/Llama-3.3-70B-Instruct) MODEL_ARGS=(--load_in_4bit --device_map_auto) ;;
esac
NGPUS="${NGPUS:-$PRESET_NGPUS}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID   # same numbering as nvidia-smi
GPUS="${GPUS:-auto}"
if [[ "$GPUS" == "auto" ]]; then
  GPUS="$("$PYTHON" "$HERE/free_gpus.py" --need "$NGPUS")" || { echo "not enough idle GPUs" >&2; exit 2; }
elif [[ "${FORCE:-0}" != "1" ]]; then
  "$PYTHON" "$HERE/free_gpus.py" --check "$GPUS" >/dev/null || { echo "GPUs $GPUS are busy (FORCE=1 to override)" >&2; exit 2; }
fi
export CUDA_VISIBLE_DEVICES="$GPUS"
# as in the paper's launch scripts for the large models
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

LOG_DIR="$HERE/logs"
mkdir -p "$LOG_DIR"
SLUG="${MODEL//\//_}"
echo "model $MODEL on GPUs $CUDA_VISIBLE_DEVICES, modes: $MODES" >&2

for MODE in $MODES; do
  LOG="$LOG_DIR/${SLUG}_${SUBSET}_${MODE}_$(date +%Y%m%d_%H%M%S).log"
  echo "== $MODE -> $LOG" >&2
  # shellcheck disable=SC2086
  "$PYTHON" "$HERE/e2e_benchmark.py" "$MODEL" "${MODEL_ARGS[@]}" \
      --mode "$MODE" --n_tokens "$N_TOKENS" --sample "$SAMPLE" --reps "$REPS" --subset "$SUBSET" \
      --backends $BACKENDS --resume $EXTRA 2> "$LOG"
done
"$PYTHON" "$HERE/analyze_e2e.py" > "$LOG_DIR/analysis_$(date +%Y%m%d_%H%M%S).log" 2>&1 || true
