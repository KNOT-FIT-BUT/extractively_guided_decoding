#!/bin/bash
# Sends batch.jsonl (create_batch.sh) to the OpenAI-compatible server configured in api.yaml
# using the aicaller tool (adjust the path to its run.py); answers go to api_results.jsonl.

~/ai_caller/run.py batch_request batch.jsonl -r api_results.jsonl -c api.yaml --cont -a --lpf > api_request.txt
