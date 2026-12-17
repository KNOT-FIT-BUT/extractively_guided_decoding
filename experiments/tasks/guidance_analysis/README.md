# Why the guidance baseline stops early (all three tasks)

guidance 0.3.1 (`guidance/models/_engine/_engine.py`, ~l. 500–533) masks the vocabulary
only while the output cannot end yet. In an **accepting state**, where the output may
already end, it takes the model's unconstrained choice, and a disallowed token is
**replaced by EOS** ("we will treat any 'illegal' tokens as EOS"). The probability of the
disallowed tokens therefore goes to EOS, while standard constrained decoding (our method)
drops those tokens and renormalises over the allowed ones:

| | P'(EOS) |
|---|---|
| model | P(EOS) |
| guidance (accepting state) | P(EOS) + P(disallowed) |
| standard constrained decoding | P(EOS) / P(allowed) |

The output stays valid (EOS is allowed there), but generation is cut at the first token
the grammar forbids. All three grammars accept the empty output and every prefix of an
entity/answer, so this applies almost everywhere: SQuAD/LegalBench (substring of the
context) and UniversalNER (`TYPE,substring` lines).

## Scripts

| Script | Needs | Output |
|---|---|---|
| `output_stats.py` | stored outputs only, all examples | `output_stats.csv`, `table_guidance_outputs.tex` (`tab:guidance_outputs`) |
| `guidance_stop_probe.py` | GPU; re-runs guidance | `probe_<task>_<model>.jsonl`, `probe_<task>_<model>.summary.json` |
| `run_probes.sh` | GPUs; the environment of the experiment scripts | runs the probe for 6 models × 3 tasks |
| `probe_table.py` | probe jsonl files | `probe_stats.csv`, `table_guidance_probe.tex` (`tab:guidance_probe`) |

```bash
python output_stats.py
./run_probes.sh <gpu A> <gpu B> <gpu C> <two gpus, e.g. 4,5>
python probe_table.py
```

`run_probes.sh` runs four parallel streams (small models on A and B, Olmo-3.1-32B on C,
Llama-3.3-70B on the two GPUs of the last argument) and writes their logs to `log_*.txt`.

### `output_stats.py`
For guidance (config 16), plain greedy (config 2) and ours greedy + fix (config 9):
empty outputs, mean length in characters, and **cut-off**: the output is a proper
prefix of the plain greedy output, i.e. the unconstrained answer cut short. NER also has
entities per sentence, the share of empty names and outputs ending with a bare `TYPE,`.
Reads `../<task>/results/<model>/.../output.jsonl`; no model is run.

**Cut-off for our method** is not a contradiction: EOS is always allowed, so our method
also ends where the plain answer continues when EOS is the *most probable allowed*
token, i.e. the model's next plain token is not extractive (e.g. it is not in the
context). Guidance stops whenever the model's *top* token is disallowed, however small
P(EOS) is; the probe separates the two cases.

### `guidance_stop_probe.py`
Options: `--task {squad,legalbench,universalner}`, `--model <HF id>`, `--sample` (default
200), `--seed` (default 42).

Re-runs guidance with the experiments' code path (stored prompts, verbatim grammars,
model loading, GPT-OSS analysis channel) on a random sample of examples per task (the
same examples for every model), and records guidance's own decisions, so there is no
re-tokenization. Two hooks exist only in the probe process and do not change behaviour:
- a wrapper around `Engine.get_next_token_with_top_k` keeps the model's chosen token.
  Guidance overwrites that token id with EOS in place when it substitutes, which
  identifies a **forced** stop exactly;
- `Engine.__call__` is re-compiled from its source with one added line that keeps the
  grammar mask in accepting states, so the EOS masses above and the choice of standard
  constrained decoding are computed from guidance's real mask.

Stop types: *genuine* (the model chose EOS), *forced* (disallowed token replaced by EOS),
*complete* (the grammar cannot be extended), *limit* (token budget).

### `probe_table.py`
Per task and model: **Repr.** (the re-run equals the stored output), **Forced** (share of
forced stops), **Cont.** (standard constrained decoding would have continued) and the
mean P(EOS) at the stop step under the model, guidance and standard constrained decoding.
`probe_stats.csv` also has P(EOS) pooled over all accepting steps, including those where
generation went on.

## Reproduction of the stored outputs

Re-runs on other GPUs, attention kernels or multi-GPU sharding can differ from the stored
outputs, and Qwen3.5-9B has a known cache issue with guidance (see
`../squad/analyze/README.md`). The stop mechanism is read from the re-run itself, so it is
exact for the re-run outputs; the Repr. column shows how often they equal the stored ones.
