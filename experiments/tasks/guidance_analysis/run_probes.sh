#!/bin/bash
# Guidance stop probe for the paper: random sample of 200 examples per task (seed 42, same
# for all models), all six models. Run it in the environment of the experiment scripts.
# Usage: ./run_probes.sh <gpu A> <gpu B> <gpu C> <two gpus, e.g. 4,5>   (defaults: 2 3 6 4,5)
# A: Qwen2.5-0.5B and Llama-3.2-3B, B: Qwen3.5-9B and gpt-oss-20b, C: Olmo-3.1-32B,
# last argument: Llama-3.3-70B. Logs go to log_a.txt, log_b.txt, log_c.txt, log_big.txt.
set -u
cd "$(dirname "$0")"
# run inside the project environment (python with the package and its requirements)
A=${1:-2}; B=${2:-3}; C=${3:-6}; BIG=${4:-4,5}
probe() { CUDA_VISIBLE_DEVICES=$1 python guidance_stop_probe.py --task $2 --model $3 --sample 200; }
TASKS="squad legalbench universalner"
(for m in Qwen/Qwen2.5-0.5B-Instruct meta-llama/Llama-3.2-3B-Instruct; do for t in $TASKS; do probe $A $t $m; done; done) > log_a.txt 2>&1 &
(for m in Qwen/Qwen3.5-9B openai/gpt-oss-20b; do for t in $TASKS; do probe $B $t $m; done; done) > log_b.txt 2>&1 &
(for t in $TASKS; do probe $C $t allenai/Olmo-3.1-32B-Instruct; done) > log_c.txt 2>&1 &
(for t in $TASKS; do probe $BIG $t meta-llama/Llama-3.3-70B-Instruct; done) > log_big.txt 2>&1 &
wait
echo done
