#!/bin/bash
# Dispatcher for the OARelatedWork constraint probe: starts each single-GPU job of
# JOBS on whichever GPU of GPUS is free (< 2 GB used and not running one of these jobs),
# so GPUs used by other processes are skipped. Optionally waits for already running PIDs
# (e.g. the Llama-3.3-70B shards) and then writes "done" to probe_runs_main.log.
#   [GPUS="0 1 2 3"] ./dispatch.sh "<pid> <pid>"      (pids to wait for; may be empty)
set -u
cd "$(dirname "$0")"
# run inside the project environment (python with the package and its requirements)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WAIT_PIDS="${1:-}"
GPUS="${GPUS:-0 1 2 3 4 5 6}"   # GPU indices the jobs may use
JOBS=(
  "allenai/Olmo-3.1-32B-Instruct Olmo-3.1-32B 0 2"
  "allenai/Olmo-3.1-32B-Instruct Olmo-3.1-32B 1 2"
  "openai/gpt-oss-20b GPT-OSS-20B 0 2"
  "openai/gpt-oss-20b GPT-OSS-20B 1 2"
  "Qwen/Qwen3.5-9B Qwen3.5-9B 0 2"
  "Qwen/Qwen3.5-9B Qwen3.5-9B 1 2"
  "meta-llama/Llama-3.2-3B-Instruct Llama-3.2-3B 0 1"
  "Qwen/Qwen2.5-0.5B-Instruct Qwen2.5-0.5B 0 1"
)
declare -A RUNNING   # gpu -> pid
log() { echo "$(date) $*" >> probe_runs_main.log; }
free_gpu() {
  for g in $GPUS; do
    if [ -n "${RUNNING[$g]:-}" ]; then
      kill -0 "${RUNNING[$g]}" 2>/dev/null && continue
      unset "RUNNING[$g]"
    fi
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$used" -lt 2000 ] && { echo "$g"; return; }
  done
}
i=0
while [ $i -lt ${#JOBS[@]} ]; do
  g=$(free_gpu)
  if [ -z "$g" ]; then sleep 60; continue; fi
  set -- ${JOBS[$i]}
  log "start $2 shard $3/$4 on GPU $g"
  (CUDA_VISIBLE_DEVICES=$g python constraint_probe.py "$1" "probe_runs/$2_s$3of$4" --limit 100 --shard "$3" --num_shards "$4" \
     > "probe_runs/$2_s$3of$4.log" 2>&1; log "end $2 shard $3/$4 (exit $?)") &
  RUNNING[$g]=$!
  i=$((i + 1))
  sleep 90   # let the model load before probing the next GPU's memory
done
wait
for p in $WAIT_PIDS; do while kill -0 "$p" 2>/dev/null; do sleep 60; done; done
log "all jobs finished"
echo done >> probe_runs_main.log
