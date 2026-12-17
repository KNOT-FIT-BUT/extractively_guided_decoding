# FACTS Grounding judging

The responses are judged in two steps, as in FACTS Grounding: the *quality* step checks whether a response answers
the request, and the *grounding* step checks, for the responses that pass, whether every sentence is supported by
the context document. Both steps use two judges, `gpt-oss-20b` (`openai/gpt-oss-20b`) and `gemma-4-31B-it-AWQ`
(`QuantTrio/gemma-4-31B-it-AWQ`), each served by an OpenAI-compatible server (we used vLLM).

The requests are created and sent with [ai_caller](https://github.com/mdocekal/ai_caller). The `create_batch*.sh`
and `send_to_api.sh` scripts expect it in `~/ai_caller`; the server address is `base_url` in each `api.yaml`.

| Directory | Content |
|---|---|
| `judge_responses/<judge>/` | Baseline: the judge's own response to every request, used by the quality step. |
| `quality/<judge>/` | Quality step: prompt (`create_batch.yaml`) and input preparation (`make_input.py`). |
| `grounding/<judge>/` | Grounding step: prompt (`create_batch.yaml`) and input preparation (`make_input.py`). |
| `quality/output_format.py`, `grounding/output_format.py` | Schemas of the judge responses (structured output). |
| `grounding/filter_quality.py` | Selects the responses that passed the quality step (at least one judge without "Major Issue(s)"). |
| `grounding/parse_grounding.py`, `grounding/evaluate.py` | Grounding score per record and per model and configuration. |

## Steps

Run every step for both judges (shown for `gpt-oss-20b`).

```bash
# 0. responses to judge: configurations 0 2 4 5 8 9 16 of ../run.py
cd ../results && python merge.py --config 0 2 4 5 8 9 16 > merged_0_2_4_5_8_9_16.jsonl && cd ../eval

# 1. baseline responses of the judge
cd judge_responses/gpt-oss-20b && ./create_batch.sh && ./send_to_api.sh && cd ../..

# 2. quality step
cd quality/gpt-oss-20b
python make_input.py --merged_file ../../../results/merged_0_2_4_5_8_9_16.jsonl \
    --api_results ../../judge_responses/gpt-oss-20b/api_results.jsonl
./create_batch.sh && ./send_to_api.sh && cd ../..

# 3. grounding step for the responses that passed the quality step
cd grounding
python filter_quality.py --merged_file ../../results/merged_0_2_4_5_8_9_16.jsonl \
    --quality_results gpt-oss-20b=../quality/gpt-oss-20b/api_results.jsonl \
                      gemma-4-31B-it-AWQ=../quality/gemma-4-31B-it-AWQ/api_results.jsonl \
    --output_file filtered_quality_passed.jsonl
cd gpt-oss-20b && python make_input.py --filtered_file ../filtered_quality_passed.jsonl \
    && ./create_batch.sh && ./send_to_api.sh && cd ..

# 4. scores (evaluation.csv is read by ../../analyze/make_tables.py)
python evaluate.py --merged_file ../../results/merged_0_2_4_5_8_9_16.jsonl \
    --quality_results gpt-oss-20b=../quality/gpt-oss-20b/api_results.jsonl \
                      gemma-4-31B-it-AWQ=../quality/gemma-4-31B-it-AWQ/api_results.jsonl \
    --grounding_results gpt-oss-20b=gpt-oss-20b/api_results.jsonl \
                        gemma-4-31B-it-AWQ=gemma-4-31B-it-AWQ/api_results.jsonl \
    --output_file evaluation.csv
```

`send_to_api.sh` continues an interrupted run (`--cont`), so it can be rerun until all requests are answered.

The prompt-only configuration 17 is judged in the same way in a separate run: its responses come from
`python merge.py --config 17 > merged_17.jsonl` in `../results/`, and its judge results go to
`c17/{quality,grounding}/<judge>/api_results.jsonl` and `c17/grounding/evaluation_17.csv`, where
`../analyze/make_tables.py` reads them.
