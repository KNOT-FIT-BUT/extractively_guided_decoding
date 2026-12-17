#!/bin/bash
# Re-runs probe jobs that exit with an error (e.g. "CUDA error: the launch timed out" on
# very long prompts). Each job resumes from its probe_runs/<name>.jsonl. A job that exits with an error is
# queued again, at most MAX_RETRIES times. Jobs start on any free GPUs of GPUS (< 2 GB used
# and not running one of these jobs). Writes "done" to probe_runs_retry.log at the end.
#   [GPUS="0 1 2 3"] [MAX_RETRIES=n] [PROBE_FLAGS=--sdpa_chunked] [LOG=file] [SELECT="Llama-3.2-3B Llama-3.3-70B"] ./retry_failed.sh
set -u
cd "$(dirname "$0")"
# run inside the project environment (python with the package and its requirements)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS="${GPUS:-0 1 2 3 4 5 6}"   # GPU indices the jobs may use
MAX_RETRIES=${MAX_RETRIES:-20}
PROBE_FLAGS="${PROBE_FLAGS:-}"   # e.g. --sdpa_chunked
LOG=${LOG:-probe_runs_retry.log}
# model, name, shard, num_shards, number of GPUs
ALL_JOBS=(
  "meta-llama/Llama-3.3-70B-Instruct Llama-3.3-70B 0 2 2"
  "meta-llama/Llama-3.3-70B-Instruct Llama-3.3-70B 1 2 2"
  "allenai/Olmo-3.1-32B-Instruct Olmo-3.1-32B 0 2 1"
  "allenai/Olmo-3.1-32B-Instruct Olmo-3.1-32B 1 2 1"
  "meta-llama/Llama-3.2-3B-Instruct Llama-3.2-3B 0 1 1"
)
# SELECT: names of the models to run (default: all of ALL_JOBS)
JOBS=()
for job in "${ALL_JOBS[@]}"; do
  set -- $job
  if [ $# -gt 0 ] && { [ -z "${SELECT:-}" ] || [[ " $SELECT " == *" $2 "* ]]; }; then JOBS+=("$job"); fi
done
log() { echo "$(date) $*" >> $LOG; }
mkdir -p probe_runs/status
declare -A BUSY TRIES   # gpu -> pid ; job index -> tries
free_gpus() {   # prints up to $1 free GPUs
  local out=()
  for g in $GPUS; do
    if [ -n "${BUSY[$g]:-}" ]; then kill -0 "${BUSY[$g]}" 2>/dev/null && continue; unset "BUSY[$g]"; fi
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$used" -lt 2000 ] && out+=("$g")
    [ ${#out[@]} -eq "$1" ] && { echo "${out[*]}"; return; }
  done
}
QUEUE=($(seq 0 $(( ${#JOBS[@]} - 1 ))))
declare -A PID   # job index -> pid of running job
while [ ${#QUEUE[@]} -gt 0 ] || [ ${#PID[@]} -gt 0 ]; do
  for j in "${!PID[@]}"; do   # collect finished jobs
    kill -0 "${PID[$j]}" 2>/dev/null && continue
    unset "PID[$j]"
    set -- ${JOBS[$j]}; st=$(cat "probe_runs/status/$2_s$3of$4" 2>/dev/null || echo 1)
    if [ "$st" != 0 ] && [ "${TRIES[$j]}" -lt $MAX_RETRIES ]; then QUEUE+=("$j"); log "requeue $2 shard $3/$4"; fi
  done
  if [ ${#QUEUE[@]} -gt 0 ]; then
    j=${QUEUE[0]}; set -- ${JOBS[$j]}
    gs=$(free_gpus "$5")
    if [ -n "$gs" ] && [ $(echo $gs | wc -w) -eq "$5" ]; then
      QUEUE=("${QUEUE[@]:1}")
      TRIES[$j]=$(( ${TRIES[$j]:-0} + 1 ))
      log "start $2 shard $3/$4 on GPUs ${gs// /,} (try ${TRIES[$j]})"
      (CUDA_VISIBLE_DEVICES=${gs// /,} python constraint_probe.py "$1" "probe_runs/$2_s$3of$4" --limit 100 --shard "$3" --num_shards "$4" $PROBE_FLAGS \
         >> "probe_runs/$2_s$3of$4.log" 2>&1; st=$?; echo $st > "probe_runs/status/$2_s$3of$4"; log "end $2 shard $3/$4 (exit $st)") &
      PID[$j]=$!
      for g in $gs; do BUSY[$g]=$!; done
      sleep 90; continue
    fi
  fi
  sleep 60
done
log "all jobs finished"
echo done >> $LOG
