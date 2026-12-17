#!/bin/bash
# Re-runs only the time phase for the six models of the paper x 2 subsets, one at a time, pinned to cores 2,3.
# The existing memory phase results (results/*/*/memory.jsonl) are kept and merged into examples.jsonl by idx.
# Logs: logs/<model>_<subset>_time.{log,err}; progress and failures are appended to logs_rerun_time.txt.
# MODELS / SUBSETS can be overridden (space-separated), e.g. SUBSETS=no_longer_than_32k ./rerun_time.sh
cd "$(dirname "$0")"
PY="${PY:-python}"  # Python of the project environment
MODELS=(${MODELS:-Qwen/Qwen2.5-0.5B-Instruct meta-llama/Llama-3.2-3B-Instruct Qwen/Qwen3.5-9B openai/gpt-oss-20b
        allenai/Olmo-3.1-32B-Instruct meta-llama/Llama-3.3-70B-Instruct})
SUBSETS=(${SUBSETS:-paragraphs no_longer_than_32k})
for s in "${SUBSETS[@]}"; do for m in "${MODELS[@]}"; do
  name="${m//\//_}_${s}_time"
  taskset -c 2,3 $PY compile_benchmark.py "$m" --subset "$s" --phase time > "logs/$name.log" 2> "logs/$name.err" \
    || echo "FAILED: $name (see logs/$name.err)" >> logs_rerun_time.txt
  echo "done $name $(date '+%F %T')" >> logs_rerun_time.txt
done; done
echo "time rerun done $(date '+%F %T') (${MODELS[*]} / ${SUBSETS[*]})" >> logs_rerun_time.txt
