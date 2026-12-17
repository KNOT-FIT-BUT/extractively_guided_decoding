#!/bin/bash
# Constraint probe (constraint_probe.py) on OARelatedWork, configuration 8 (greedy, no fix):
# 6 models, the generation script's random sample of 100 examples (random.Random(42)).
# Llama-3.3-70B (4-bit, 2 GPUs per shard) runs as two shards of 50 on the GPU pairs of
# PAIR_GPUS; the other models are split into shards and pulled from a queue by one worker
# per GPU of WORKER_GPUS. Clears probe_runs/ first. If the FactsGrounding probe log exists,
# waits until that probe has finished; each job also waits until its GPUs are free (< 2 GB used).
#   [PAIR_GPUS="0,1 2,3"] [WORKER_GPUS="4 5 6"] ./run_constraint_probes.sh
set -u
cd "$(dirname "$0")"
# run inside the project environment (python with the package and its requirements)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PAIR_GPUS="${PAIR_GPUS:-0,1 2,3}"   # two comma-separated GPU pairs, one per Llama-3.3-70B shard
WORKER_GPUS="${WORKER_GPUS:-4 5 6}"   # single GPUs for the queue of the other models
FG_LOG=../../factsgroundingpublic/analyze/probe_runs_main.log
mkdir -p probe_runs
rm -f probe_runs/*
while [ -f "$FG_LOG" ] && ! grep -q "^done" "$FG_LOG"; do sleep 60; done

wait_free() { # wait until all given GPUs use < 2 GB
  while true; do
    busy=0
    for g in ${1//,/ }; do
      used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
      [ "$used" -gt 2000 ] && busy=1
    done
    [ $busy = 0 ] && return
    sleep 60
  done
}
job() { # gpus model name shard num_shards
  wait_free "$1"
  echo "$(date) start $3 shard $4/$5 on GPUs $1"
  CUDA_VISIBLE_DEVICES=$1 python constraint_probe.py "$2" "probe_runs/$3_s$4of$5" --limit 100 --shard "$4" --num_shards "$5" \
    > "probe_runs/$3_s$4of$5.log" 2>&1
  echo "$(date) end $3 shard $4/$5 (exit $?)"
}

read -r PAIR0 PAIR1 <<< "$PAIR_GPUS"
job "$PAIR0" meta-llama/Llama-3.3-70B-Instruct Llama-3.3-70B 0 2 &
job "$PAIR1" meta-llama/Llama-3.3-70B-Instruct Llama-3.3-70B 1 2 &

# queue of single-GPU jobs, longest first
QUEUE=probe_runs/queue.txt
cat > $QUEUE <<Q
allenai/Olmo-3.1-32B-Instruct Olmo-3.1-32B 0 2
allenai/Olmo-3.1-32B-Instruct Olmo-3.1-32B 1 2
openai/gpt-oss-20b GPT-OSS-20B 0 2
openai/gpt-oss-20b GPT-OSS-20B 1 2
Qwen/Qwen3.5-9B Qwen3.5-9B 0 2
Qwen/Qwen3.5-9B Qwen3.5-9B 1 2
meta-llama/Llama-3.2-3B-Instruct Llama-3.2-3B 0 1
Qwen/Qwen2.5-0.5B-Instruct Qwen2.5-0.5B 0 1
Q
worker() { # argument: gpu
  local GPU=$1
  while true; do
    line=$(flock $QUEUE.lock -c "head -1 $QUEUE; sed -i 1d $QUEUE")
    [ -z "$line" ] && return
    set -- $line
    job "$GPU" "$1" "$2" "$3" "$4"
  done
}
for g in $WORKER_GPUS; do worker $g & done
wait
echo done
