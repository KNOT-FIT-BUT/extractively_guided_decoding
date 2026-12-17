# CPU compilation / masking benchmark

Measures the cost of the **constraint** alone: compilation time, peak memory and per-step masking time,
for EGD (extractively guided decoding) and llguidance (the backend of Guidance), across input lengths and
vocabularies. It runs on the CPU and loads only the tokenizer: no model, no GPU.

Guidance and EGD use different generation loops, so their end-to-end times mix the cost of the
constraint with the speed of the loop. Here both constraints do the same work: compile the constraint
for the text, then follow the same forced output token by token. End-to-end costs on GPU are measured
in `../e2e_benchmark`.

## Setup

- Data: OARelatedWork-anchors (`mdocekal/oarelatedwork_anchors`, split `train`), subsets `paragraphs`
  and `no_longer_than_32k`, all 1,200 texts each (the texts of the paper's experiments).
- Tokenizers of the six models of the paper. Llama-3.2-3B and Llama-3.3-70B share the same tokenizer;
  both are measured, as in the paper's model list.
- Constraints are built as in `extractivelyguidedgeneration/experiments/oarelatedwork_anchors/oarelatedwork_anchors.py`
  for the paper's configurations 8 (EGD without the fix), 9 (EGD with the fix, `track_direct=False`) and
  16 (Guidance: Lark grammar `%regex {"substring_chars": text}`, compiled by llguidance with the raised
  parser limits of `patch_guidance.py`).
- Forced output (stopping held fixed): the anchor extended by 5 words on each side, tokenized by the
  model's tokenizer, then EOS. The run fails if a constraint rejects a forced token. EGD without the fix
  is only compiled: the forced output is generally not a token sequence of the source's tokenization,
  so it cannot follow it.
- Some tokenizers normalize text before tokenizing (Qwen2.5 and Qwen3.5: NFC, e.g. U+00B5 MICRO SIGN ->
  U+03BC), so their tokens do not reproduce the source bytes. For such texts the reference is tokenized
  greedily (longest match) over the vocabulary's byte strings; `path_byte_fallback` marks them.

## Method

- **Time phase** (`--phase time`): one unrecorded warm-up, then `--reps` (default 3) repetitions per
  text. The method order is a seeded shuffle per text and repetition (`method_order_reps`); every method
  starts after `gc.collect()`. Long-lived objects are frozen (`gc.freeze`) and results are streamed to
  disk, so garbage collections inside a timing do not traverse earlier results. Timer: `time.perf_counter`.
- **Memory phase** (`--phase memory`): each measurement runs in a forked child that runs the same
  pre-warm for every method, returns freed heap to the OS (`malloc_trim`), resets the peak-RSS counter
  (`/proc/self/clear_refs`), builds the constraint, follows the forced output and reports peak RSS
  (`VmHWM`) and retained RSS above its start. This counts Python (EGD) and Rust (llguidance) memory
  alike. `fork_baseline_mb` (a no-op) is the noise floor. The memory phase runs in its own process,
  before the time phase: freed but still resident memory of earlier compilations in the parent would
  otherwise be reused by the children and hide part of the peak.
- Peak RSS counts shared and private pages alike, so copy-on-write of pages inherited from the parent
  cannot inflate it.
- OpenMP/MKL/OpenBLAS/rayon and tokenizers are limited to one thread inside the script.

## Running

Linux only (`/proc`, `malloc_trim`, `taskset`). Requires the project package `extractivelyguidedgeneration`,
`llguidance`, `guidance`, `transformers`, `datasets`, `torch`, `numpy` and `tqdm`; `analyze.py` needs Python 3.12+, `numpy`
and `matplotlib`. Library versions are recorded in each `summary.json` (`environment`).

```bash
cd experiments/compile_benchmark
python compile_benchmark.py MODEL --subset paragraphs|no_longer_than_32k [--phase memory|time|all] [--reps 3] [--limit N]
./run_all.sh                       # all six models x both subsets; PY=<python> selects the interpreter
python analyze.py [--results results] [--out analysis]
```

`run_all.sh` runs the memory phase in three parallel lanes, each pinned to two cores (cores 0-5), then
the time phase one run at a time on cores 2,3. Run the time phase on an otherwise idle machine.
`rerun_time.sh` reruns only the time phase and keeps the existing memory results (`MODELS`, `SUBSETS`
and `PY` can be overridden).

## Files

| File | What |
|---|---|
| `compile_benchmark.py` | benchmark for one model and subset; its docstring defines every measured field |
| `run_all.sh` | all six models x both subsets; logs in `logs/` |
| `rerun_time.sh` | time phase only; progress in `logs_rerun_time.txt` |
| `analyze.py` | tables, scaling fits, log-log exponents and figures in `analysis/` (listed in its docstring) |
| `gc_check.py` | EGD+fix compile time with the GC on vs off, 5 texts: `python gc_check.py "$PWD" > analysis/gc_check.txt` |
| `gc_mem_check.py` | EGD+fix peak RSS with the GC on vs off: `python gc_mem_check.py "$PWD" > analysis/gc_mem_check.txt` (only the `bench` and `gc_off` columns are meaningful) |

Outputs per run in `results/<model>/<subset>/`: `memory.jsonl` and `memory_summary.json` (memory phase);
`examples.jsonl` (one row per text, timings merged with memory by `idx`), `total.jsonl` (the whole pipeline
of a fresh process, for 20 texts spread over the length ranks) and `summary.json` (one-off costs per
tokenizer, statistics of every field, environment). Scalars are medians over repetitions; every
repetition is kept in `*_reps`, `*_step_times_s`, `reps` (total.jsonl) and `oneoff_reps` (summary.json).

Aggregated tables: `analysis/table_headline.{md,tex,csv}` and `table_headline_oneoff.csv` (per model the
median over texts, then the median over the six models [range], and the maximum over all texts).
`analysis/table_summary.{md,tex,csv}` is a reduced version with the same numbers (compilation time, peak
memory, per-step mask, vocabulary preprocessing; median over the models only).

## Interpreting the numbers

- `llg` is bare llguidance (`LLMatcher`, `fill_next_token_bitmask`, `consume_token`). Guidance adds work
  on top (token healing, per-step Python processing), so the llguidance numbers are a **lower bound** on
  Guidance's constraint cost.
- llguidance builds its lexer lazily during the masks, so part of its compilation moves into the
  per-step time; compare "compile + first mask" (`*_compile_first_s`).
- Neither per-step time includes applying the mask to the logits or the host-to-GPU transfer.
- The main fields keep CPython's cyclic garbage collector on, as in the paper's runs. `*_gcoff_s` repeat
  the construction with `gc.disable()` to show the collector's share of EGD's compile time.
- `<m>_free_s` is the teardown cost (delete the constraint, then `gc.collect()`). EGD's automaton is
  cyclic, so in a real run this cost falls at a later, uncontrolled point.
- One-off vocabulary costs (`egd_vocab_*`, `llg_vocab_*`) are paid once per model, not per input.
