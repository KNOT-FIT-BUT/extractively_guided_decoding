#!/bin/bash
# Constraint probe (constraint_probe.py) for configuration 8 (greedy, no fix): 6 models, the
# generation script's random sample of 100 examples (seed 42), with the same model-loading
# flags as the paper runs: Olmo --load_in_4bit, Llama-3.3-70B --load_in_4bit --device_map_auto. One model per GPU (Llama-3.3-70B on two); each job waits
# until its GPUs use less than 2 GB. Run it in the environment of the experiment scripts.
# GPUs: set GPUS to six space-separated entries, in the order Llama-3.3-70B (two GPUs,
# comma-separated), Olmo-3.1-32B, GPT-OSS-20B, Qwen3.5-9B, Llama-3.2-3B, Qwen2.5-0.5B.
# Usage: [GPUS="0,1 2 3 4 5 6"] ./run_constraint_probes.sh [model names...]   (default: all six)
# Model names: Llama-3.3-70B Olmo-3.1-32B GPT-OSS-20B Qwen3.5-9B Llama-3.2-3B Qwen2.5-0.5B
# Output: probe_runs/<model>_cfg8.{jsonl,stats.jsonl,log}
set -u
cd "$(dirname "$0")"
GPUS="${GPUS:-0,1 2 3 4 5 6}"
read -r -a G <<< "$GPUS"
mkdir -p probe_runs
wait_free() { # wait until all given GPUs use < 2 GB
  while true; do
    busy=0
    for g in ${1//,/ }; do
      [ "$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ] && busy=1
    done
    [ $busy = 0 ] && return
    sleep 60
  done
}
run() { # gpus hf_model name [extra args]
  wait_free "$1"
  rm -f "probe_runs/$3_cfg8".*
  CUDA_VISIBLE_DEVICES=$1 python constraint_probe.py "$2" "probe_runs/$3_cfg8" --limit 100 ${4:-} > "probe_runs/$3_cfg8.log" 2>&1
}
want() { [ -z "$SELECTED" ] || [[ " $SELECTED " == *" $1 "* ]]; }
SELECTED="${*:-}"
want Llama-3.3-70B && run ${G[0]} meta-llama/Llama-3.3-70B-Instruct Llama-3.3-70B "--load_in_4bit --device_map_auto" &
want Olmo-3.1-32B && run ${G[1]} allenai/Olmo-3.1-32B-Instruct Olmo-3.1-32B --load_in_4bit &
want GPT-OSS-20B && run ${G[2]} openai/gpt-oss-20b GPT-OSS-20B &
want Qwen3.5-9B && run ${G[3]} Qwen/Qwen3.5-9B Qwen3.5-9B &
want Llama-3.2-3B && run ${G[4]} meta-llama/Llama-3.2-3B-Instruct Llama-3.2-3B &
want Qwen2.5-0.5B && run ${G[5]} Qwen/Qwen2.5-0.5B-Instruct Qwen2.5-0.5B &
wait
echo done
