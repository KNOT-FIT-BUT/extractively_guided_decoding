#!/bin/bash
# Runs compile_benchmark.py for the six models of the paper on both subsets.
#  1. memory phase: three lanes in parallel, each pinned to two CPU cores (taskset); memory numbers are
#     not affected by the parallel lanes.
#  2. time phase: one run at a time, pinned to two cores, so timings are not disturbed by other runs.
# Single-threaded OpenMP/MKL/rayon/tokenizers is set inside the script. Logs: logs/<model>_<subset>_<phase>.{log,err}
cd "$(dirname "$0")"
PY="${PY:-python}"  # Python of the project environment
MODELS=(Qwen/Qwen2.5-0.5B-Instruct meta-llama/Llama-3.2-3B-Instruct Qwen/Qwen3.5-9B openai/gpt-oss-20b
        allenai/Olmo-3.1-32B-Instruct meta-llama/Llama-3.3-70B-Instruct)
SUBSETS=(paragraphs no_longer_than_32k)
mkdir -p logs
run() {  # cores model subset phase
  local name="${2//\//_}_$3_$4"
  taskset -c "$1" $PY compile_benchmark.py "$2" --subset "$3" --phase "$4" > "logs/$name.log" 2> "logs/$name.err" \
    || echo "FAILED: $name (see logs/$name.err)"
}
lane() {  # cores model...
  local cores=$1; shift
  for s in "${SUBSETS[@]}"; do for m in "$@"; do run "$cores" "$m" "$s" memory; done; done
}
lane 0,1 "${MODELS[0]}" "${MODELS[1]}" &
lane 2,3 "${MODELS[2]}" "${MODELS[3]}" &
lane 4,5 "${MODELS[4]}" "${MODELS[5]}" &
wait
echo "memory phase done $(date)"
for s in "${SUBSETS[@]}"; do for m in "${MODELS[@]}"; do run 2,3 "$m" "$s" time; done; done
echo "time phase done $(date)"
