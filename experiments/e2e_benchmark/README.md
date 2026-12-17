# End-to-end decoding benchmark

Decoding speed and memory of EGD (extractively guided decoding with a suffix automaton) vs Guidance,
across input lengths, with stopping behaviour held fixed, on the real models on GPU. Companion of
`../compile_benchmark/`, which measures constraint compilation and per-step masking in isolation on CPU.

## Design

**Within-loop overhead.** Guidance decodes with its own loop (`guidance.models.Transformers`), EGD runs
inside HF `model.generate`. A raw time comparison would mix the speed of the two loops with the cost of
the constraints, so each constrained backend is compared with an unconstrained run of the same loop:

| loop | baseline | constrained | paper configuration |
|---|---|---|---|
| HF `generate`, greedy | `hf_plain` | `hf_egd_fix` (byte SuffixAutomaton + `token_conversion(track_direct=False)` + `add_ending`) | 2 / 9 |
| | | `hf_egd_nofix` (SuffixAutomaton over `tokenizer.encode(text)`) | 8 |
| Guidance (`echo=False`, greedy) | `guidance_unconstrained` (`gen()`) | `guidance_constrained` (`lark('start: %regex {"substring_chars": text}')`) | 16 |

Overhead = constrained / baseline per example. Prompt, chat template, model loading (dtype, `device_map`,
nf4, attention implementation), EOS handling and the gpt-oss analysis-channel handling follow
`extractivelyguidedgeneration/experiments/oarelatedwork_anchors/oarelatedwork_anchors.py`; the prompt is
checked against that file at start-up. No speculation.

**Stopping held fixed** (`--mode fixed`, default N = 64): every run generates exactly N tokens.
- HF: `min_new_tokens = max_new_tokens = N`; after the EGD mask, `DeadEndGuard` allows EOS only if no other
  token is left (the output reached the end of the source text).
- Guidance: `max_tokens=N`; `TokenParser.is_accepting` is patched to return False and the EOS bit of the
  mask is cleared unless EOS is the only allowed token. Both Guidance backends get the same patches.
- gpt-oss: an empty analysis channel is appended to the prompt of all backends, so the N tokens are
  final-channel (constrained) tokens.
- Runs that reach the end of the source text early are flagged (`dead_end`, `fixed_ok=False`); fixed-mode
  pairs use only examples where both runs produced N tokens. `--strict` aborts if a run produced a
  different count without a dead end.
- llguidance can fast-forward forced tokens without sampling them, which may overshoot N (`overshoot`).
  The per-token metric is therefore time per output token incl. fast-forwarded tokens (`tpot_s`), next to
  time per sampling step (`step_s`) and the fast-forward share (`ff_share`).

**Natural stopping** (`--mode natural`): as in the paper (EOS or 512 tokens; 4096 for gpt-oss). Output
lengths differ between backends, so only per-token metrics and TTFT are compared, not whole-run times.

**Protocol.** Data: `mdocekal/oarelatedwork_anchors`, split `train`, subset `no_longer_than_32k` (default)
or `paragraphs`. `--sample` examples (default 100) stratified by byte-length quintile with a fixed seed,
interleaved so that `--limit` stays stratified. Prompts that do not fit the context with the token budget
are skipped and logged. One warm-up example per backend, not recorded. `--reps` repetitions (default 3);
backend order rotated per example and repetition. Guidance's KV cache is cleared before every run. CUDA is
synchronized at the start and end of each run. GPU `max_memory_allocated` is the primary memory metric;
process RSS is secondary (one long-lived process keeps its heap across runs; host memory of the
constraints is measured in `../compile_benchmark`).

## Running

GPUs must be idle: other jobs on the same GPU distort the timings. `run_model.sh` picks idle GPUs with
`free_gpus.py` (`GPUS=auto`, default) or refuses busy ones unless `FORCE=1`.

```bash
cd experiments/e2e_benchmark
python free_gpus.py                                    # list GPUs and which are idle
MODEL=Qwen/Qwen2.5-0.5B-Instruct ./run_model.sh        # likewise for the other five models
python analyze_e2e.py [--results results] [--out analysis]
```

`run_model.sh` runs both modes with `--resume` and logs to `logs/`. Variables: `MODEL`, `GPUS`, `NGPUS`,
`FORCE`, `MODES`, `N_TOKENS`, `SAMPLE`, `REPS`, `SUBSET`, `BACKENDS`, `PYTHON`, `EXTRA` (see its header).
Olmo-3.1-32B and Llama-3.3-70B are loaded in nf4 (Llama-3.3-70B also with `device_map=auto`), as in the paper.
Direct call:

```bash
python e2e_benchmark.py MODEL [--backends ...] [--mode fixed|natural] [--n_tokens 64] [--max_new_tokens M] \
   [--sample 100] [--reps 3] [--warmup 1] [--seed 42] [--subset no_longer_than_32k|paragraphs] [--limit K] \
   [--device cuda|cpu] [--dtype bfloat16] [--load_in_4bit] [--device_map_auto] [--attn paper|default|sdpa|...] \
   [--out results] [--resume|--overwrite] [--strict]
```

Quick functional check on CPU (small model, a few tokens):

```bash
CUDA_VISIBLE_DEVICES="" python e2e_benchmark.py Qwen/Qwen2.5-0.5B-Instruct --device cpu --dtype float32 \
   --attn sdpa --sample 10 --limit 2 --n_tokens 8 --reps 2 --out results_cpu_check --overwrite --strict
```

Requirements: the project package `extractivelyguidedgeneration`, `transformers`, `torch`, `datasets`,
`numpy`, `jinja2`, bitsandbytes for nf4, and guidance 0.3.1 patched with the repository's `patch_guidance.py`.
The script checks the patches at start-up and applies the delayed-bytes patch at runtime if it is
missing; `summary.json` (`one_off.guidance_patches`) records which. The PNG figures of `analyze_e2e.py`
need `matplotlib`.

## Outputs

- `results/<model>/<subset>/<mode>/examples.jsonl`: one row per example x backend x repetition. The
  fields (times, token counts, constraint time, dead-end flags, GPU and RSS memory, prediction and task
  metrics) are defined in the docstring of `e2e_benchmark.py`.
- `results/<model>/<subset>/<mode>/summary.json`: arguments, environment (GPU names, driver, library
  versions, git commit), one-off costs (`model_load_s`, `egd_vocab_s`, `guidance_init_s`), sample and
  warm-up indices, quintile edges, per-backend medians.
- `analysis/` (from `analyze_e2e.py`): `overhead.*` (per model: medians, mean ratio with bootstrap 95% CI,
  median ratio, geometric mean ratio), `overhead_by_quintile.*`, `memory_delta.*` (additive memory
  differences in MiB), `across_models.*` (geometric mean over models of the per-model geometric-mean
  ratios), `guidance_healing.*`, `absolute.*` (per-backend medians), `table_headline_e2e.{md,csv,tex}`
  (compact headline tables) and `overhead_vs_length_<subset>_<mode>_<metric>.png`.

## Interpreting the numbers

- Only the within-loop ratios isolate the constraint. Raw times of the two loops (cross-loop rows in
  `absolute.*`) are not a head-to-head comparison. We measure Guidance as used in the paper.
- The Guidance baseline (`guidance_unconstrained`) also runs llguidance's parser and masking, so the
  Guidance ratio is not "constraint vs no constraint". The EGD ratio is against plain HF without any
  logits processor.
- EGD's per-step cost in the HF loop comes mostly from the logits-processor integration (reading the last
  token from the GPU each step, building and copying the token-id tensor), which runs serially with the
  forward pass; llguidance computes its mask concurrently with the forward pass.
- EGD + fix pays its constraint construction (`build_s`) once per input before the first token; its share
  of total time falls with model size and output length. `ttft_s` excludes `build_s`.
- Do not use `constraint_s` of EGD as its overhead: it includes waiting for the forward pass (the
  processor's `.item()` call), so it grows with model size. Use the `tpot_s` difference.
- Guidance token-heals the prompt's last token, so a Guidance run makes about 2 more forward calls than
  `n_tokens`; the re-generated token is counted in `healed_tokens`, not in `n_tokens`. If only one of the
  two Guidance backends heals, its TTFT / total-time ratio is biased by about one step; `guidance_healing.*`
  reports how often that happens. Guidance tokenizes the prompt itself, so its prompt length can differ by
  a few tokens from HF's `prompt_tokens`.
- Fixed mode changes Guidance's control flow slightly (mask always applied, EOS bit cleared); natural mode
  is untouched.
- Use `rss_peak_delta_mb`, not absolute RSS (which includes model-loading leftovers). GPU memory of 4-bit
  models includes bitsandbytes workspaces.
- gpt-oss natural mode: the analysis channel is free text, and EGD's trigger decodes the whole sequence
  every step until the final-channel header appears, as in the paper.
