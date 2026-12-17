#!/bin/bash

~/ai_caller/run.py batch_request batch.jsonl -r api_results.jsonl -c api.yaml --cont --only_output -a > api_request.txt
