#!/usr/bin/env python3
"""
Run the OARelatedWork extractively-guided-decoding evaluation for a
SINGLE model over a slice of the configuration grid.

Same structure as experiments/tasks/factsgroundingpublic/run.py, with the
``oarelatedwork`` sub-command (related-work section generation). The metrics
printed by the underlying extractivelyguidedgeneration sub-command are the same
in both tasks (avg_tokens, avg_forward_cnt, total_speculative_acceptance_rate,
init_time, gen_time), and so are the CSV columns. Behaviour:
  * Takes the model as a positional argument.
  * Takes --from_configuration / --to_configuration to evaluate only a slice
    configurations[from:to] (to is exclusive, Python-slice semantics), so the
    configuration grid can be split across several jobs.
  * Writes the result CSV to STDOUT (so it can be redirected with `>`), while
    all progress / sub-process logs go to STDERR.
  * For multi-GPU models the underlying `extractivelyguidedgeneration` command
    is launched through `torchrun` for tensor parallelism. The number of GPUs
    (= torchrun --nproc_per_node = tensor-parallel world size) is auto-detected
    from the SLURM allocation and can be overridden with --gpus.

Outputs go to
<results_dir>/<model>/ext_dec_*/disable_sampling_*/fix_misalignment_*/case_insensitive_*/
case_fold_*/speculate_limit_*/[tagged_prompt_True/]guidance_*/output.jsonl. The
tagged_prompt_True level exists only for configuration 17 (prompt-only ablation: the
tagged prompt of our method, greedy decoding, no constraint).

Example (as used from a SLURM script):

    ./run.py meta-llama/Llama-3.3-70B-Instruct \
        --from_configuration 0 --to_configuration 16 \
        > evaluation_Llama-3.3-70B-Instruct.csv
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_LIMIT = 563

# Recommended GPU (= tensor-parallel) allocation per model. Only used as a
# fall-back when the GPU count cannot be detected from the environment; under
# SLURM the count is taken from the allocation instead.
MODEL_GPU_HINT = {
    "Qwen/Qwen2.5-0.5B-Instruct": 1,
    "meta-llama/Llama-3.2-3B-Instruct": 1,
    "Qwen/Qwen3.5-9B": 1,
    "openai/gpt-oss-20b": 2,
    "google/gemma-4-31B-it": 2,
    # Olmo 3.1 32B is run in 4-bit nf4 (~16GB of weights against ~64GB in bfloat16),
    # so one GPU per configuration is enough on 40GB cards. Raise this only if you
    # run it without quantisation on cards too small to hold the bfloat16 weights.
    "allenai/Olmo-3.1-32B-Instruct": 1,
    "allenai/Olmo-3.1-32B-Think": 1,
    "allenai/Olmo-3.1-7B-Instruct": 1,
    "meta-llama/Llama-3.3-70B-Instruct": 4,
    "openai/gpt-oss-120b": 8,
}

# Prompt token budgets. The prompt template splits the truncatable part of the
# prompt in two: ``target_paper_tokens`` (the body hierarchy of the paper whose
# related work is being written) and ``cited_papers_tokens`` (the *total*
# budget shared by all referenced papers' hierarchies). Rather than hard-coding
# both, they are derived from the model's context window so that the whole
# prompt plus --max_new_tokens fits:
#
#     budget = context_window - max_new_tokens - RESERVE_TOKENS
#     target_paper_tokens = min(TARGET_PAPER_CAP, TARGET_PAPER_SHARE * budget)
#     cited_papers_tokens = budget - target_paper_tokens
#
# The target paper's share is capped because a single paper body rarely exceeds
# ~16k tokens; everything left over is better spent on the references, which
# share their budget across all of them.
#
# Context windows are ``max_position_embeddings`` from each model's config.json.
MODEL_CONTEXT_WINDOW = {
    "Qwen/Qwen2.5-0.5B-Instruct": 32_768,
    "meta-llama/Llama-3.2-3B-Instruct": 131_072,
    # 40960 is the Qwen3-8B window, used for the paper runs; check
    # max_position_embeddings in the model's config.json.
    "Qwen/Qwen3.5-9B": 40_960,
    "openai/gpt-oss-20b": 131_072,
    # Gemma 4 advertises 262144, but it is capped here to keep prompt lengths
    # comparable with the other models and to bound the KV cache (its global
    # attention layers have 16 KV heads x 256 head_dim).
    "google/gemma-4-31B-it-qat-q4_0-unquantized": 131_072,
    # Check against the checkpoint's config.json (max_position_embeddings) before
    # launching a grid: an underestimate only truncates the prompt, an overestimate
    # crashes the run. Olmo 3.1's window is well below the 131072 the other large
    # models get, so its cited-papers budget is correspondingly smaller -- which is
    # a property of the model, not a misconfiguration, and should be reported as such.
    "allenai/Olmo-3.1-32B-Instruct": 65_536,
    "allenai/Olmo-3.1-32B-Think": 65_536,
    "allenai/Olmo-3.1-7B-Instruct": 65_536,
    "meta-llama/Llama-3.3-70B-Instruct": 131_072,
    "openai/gpt-oss-120b": 131_072,
}

# Window assumed for models missing from the table above. Deliberately small:
# an underestimate only truncates the prompt, an overestimate crashes the run.
DEFAULT_CONTEXT_WINDOW = 32_768

# Room left for the non-truncatable prompt scaffolding: the instructions, the
# title / authors / year / abstract of the target paper and the metadata lines
# of every reference, plus the chat template.
RESERVE_TOKENS = 4_096
TARGET_PAPER_SHARE = 0.25
TARGET_PAPER_CAP = 16_384


def token_budgets(model_name: str, max_new_tokens: int, target_override: int,
                  cited_override: int) -> tuple:
    """Resolve (target_paper_tokens, cited_papers_tokens) for a model.

    Command-line overrides win over the values derived from the model's
    context window.
    """
    window = MODEL_CONTEXT_WINDOW.get(model_name, DEFAULT_CONTEXT_WINDOW)
    budget = window - max_new_tokens - RESERVE_TOKENS
    if budget <= 0:
        raise ValueError(
            f"--max_new_tokens {max_new_tokens} leaves no room for the prompt "
            f"in the {window} token context window of {model_name}."
        )
    target = min(TARGET_PAPER_CAP, int(budget * TARGET_PAPER_SHARE))
    target -= target % 256  # keep the numbers tidy / reproducible
    cited = budget - target

    if target_override is not None:
        target = target_override
    if cited_override is not None:
        cited = cited_override
    return target, cited


# Active configuration grid (the same as in factsgroundingpublic/run.py).
CONFIGURATIONS = [
    {"ext_dec": False, "disable_sampling": False, "fix_misalignment": False, "case_insensitive": False, "case_fold": False, "speculate_limit": 0, "guidance": False},
    {"ext_dec": False, "disable_sampling": False, "fix_misalignment": False, "case_insensitive": False, "case_fold": True, "speculate_limit": 0, "guidance": False},
    {"ext_dec": False, "disable_sampling": True, "fix_misalignment": False, "case_insensitive": False, "case_fold": False, "speculate_limit": 0, "guidance": False},
    {"ext_dec": False, "disable_sampling": True, "fix_misalignment": False, "case_insensitive": False, "case_fold": True, "speculate_limit": 0, "guidance": False},

    {"ext_dec": True, "disable_sampling": False, "fix_misalignment": False, "case_insensitive": False, "case_fold": False, "speculate_limit": 0, "guidance": False},
    {"ext_dec": True, "disable_sampling": False, "fix_misalignment": True, "case_insensitive": False, "case_fold": False, "speculate_limit": 0, "guidance": False},
    {"ext_dec": True, "disable_sampling": False, "fix_misalignment": True, "case_insensitive": True, "case_fold": False, "speculate_limit": 0, "guidance": False},
    {"ext_dec": True, "disable_sampling": False, "fix_misalignment": True, "case_insensitive": False, "case_fold": True, "speculate_limit": 0, "guidance": False},

    {"ext_dec": True, "disable_sampling": True, "fix_misalignment": False, "case_insensitive": False, "case_fold": False, "speculate_limit": 0, "guidance": False},
    {"ext_dec": True, "disable_sampling": True, "fix_misalignment": True, "case_insensitive": False, "case_fold": False, "speculate_limit": 0, "guidance": False},
    {"ext_dec": True, "disable_sampling": True, "fix_misalignment": True, "case_insensitive": True, "case_fold": False, "speculate_limit": 0, "guidance": False},
    {"ext_dec": True, "disable_sampling": True, "fix_misalignment": True, "case_insensitive": False, "case_fold": True, "speculate_limit": 0, "guidance": False},

    {"ext_dec": True, "disable_sampling": True, "fix_misalignment": False, "case_insensitive": False, "case_fold": False, "speculate_limit": 5, "guidance": False},
    {"ext_dec": True, "disable_sampling": True, "fix_misalignment": True, "case_insensitive": False, "case_fold": False, "speculate_limit": 5, "guidance": False},
    {"ext_dec": True, "disable_sampling": True, "fix_misalignment": True, "case_insensitive": True, "case_fold": False, "speculate_limit": 5, "guidance": False},
    {"ext_dec": True, "disable_sampling": True, "fix_misalignment": True, "case_insensitive": False, "case_fold": True, "speculate_limit": 5, "guidance": False},
    {"ext_dec": False, "disable_sampling": False, "fix_misalignment": False, "case_insensitive": False, "case_fold": False, "speculate_limit": 0, "guidance": True},
    # 17: prompt-only ablation: the tagged prompt of 4/5/8/9 without any masking, greedy
    {"ext_dec": False, "disable_sampling": True, "fix_misalignment": False, "case_insensitive": False, "case_fold": False, "speculate_limit": 0, "guidance": False, "tagged_prompt": True},
]

# Order in which the 5 metric values appear on the sub-process' last stdout
# line (same parsing as factsgroundingpublic/run.py).
PARSED_FIELDS = [
    "avg_tokens", "avg_forward_cnt", "total_speculative_acceptance_rate",
    "init_time", "gen_time",
]

# CSV column order of the metric columns, as in factsgroundingpublic/run.py
# (the model and configuration columns come first). "run_time" is the wrapper-measured wall-clock time (not part of
# PARSED_FIELDS).
CSV_FIELDS = [
    "run_time", "init_time", "gen_time", "avg_tokens", "avg_forward_cnt",
    "total_speculative_acceptance_rate",
]


def log(*args):
    """Print progress to stderr so stdout stays a clean CSV."""
    print(*args, file=sys.stderr, flush=True)


def detect_gpu_count() -> int:
    """Best-effort detection of the number of GPUs available to this job."""
    for var in ("SLURM_GPUS_ON_NODE", "SLURM_GPUS_PER_NODE", "SLURM_GPUS"):
        val = os.environ.get(var)
        if val:
            # Values may look like "4" or "a100:4".
            num = val.split(":")[-1].split(",")[0]
            try:
                n = int(num)
                if n > 0:
                    return n
            except ValueError:
                pass

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        return len([x for x in cvd.split(",") if x.strip() != ""])

    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(
                [smi, "-L"], text=True, capture_output=True, check=True
            ).stdout
            n = len([ln for ln in out.splitlines() if ln.strip()])
            if n > 0:
                return n
        except (subprocess.SubprocessError, OSError):
            pass

    return 0


def build_command(model_name: str, output_file: Path, log_file: Path, config: dict,
                   limit: int, gpus: int, torchrun_mode: str, device_map_auto: bool, single_gpu: bool,
                   max_new_tokens: int, dtype: str, target_paper_tokens: int,
                   cited_papers_tokens: int) -> list:
    """Build the evaluation command, wrapping it in torchrun when needed."""
    base = [
        "extractivelyguidedgeneration",
        "oarelatedwork",
        model_name,
        str(output_file),
    ]
    if limit is not None:
        base += ["--limit", str(limit)]
    if config.get("guidance", False):
        base += ["--guidance"]
    if config.get("tagged_prompt", False):
        base += ["--tagged_prompt"]
    if config["ext_dec"]:
        base += ["--ext_dec"]
    if config["disable_sampling"]:
        base += ["--disable_sampling"]
    if config["fix_misalignment"]:
        base += ["--fix_misalignment"]
    if config["case_insensitive"]:
        base += ["--case_insensitive"]
    if config["case_fold"]:
        base += ["--case_fold"]
    if config["speculate_limit"] > 0:
        base += ["--speculate_limit", str(config["speculate_limit"])]
    if device_map_auto:
        base += ["--device_map_auto"]
    base += ["--max_new_tokens", str(max_new_tokens)]
    base += ["--target_paper_tokens", str(target_paper_tokens)]
    base += ["--cited_papers_tokens", str(cited_papers_tokens)]
    base += ["--dtype", dtype]
    base += ["--log_file", str(log_file)]

    use_torchrun = (
        torchrun_mode == "always"
        or (torchrun_mode == "auto" and gpus > 1)
    )
    if not use_torchrun:
        return base

    if device_map_auto:
        log("WARNING: --device_map_auto is enabled; torchrun will not be used to "
            "launch the command but the model will be sharded across GPUs using "
            "HF Accelerate's device_map='auto' instead of tensor parallelism. "
            "This is a workaround for models whose TP path returns full-sequence ")

        return base
    elif single_gpu:
        log("WARNING: --single_gpu is enabled; torchrun will not be used to launch "
            "the command even if multiple GPUs are available. This is useful for "
            "debugging or for models that do not work well with tensor parallelism.")
        return base
    else:
        egd_bin = shutil.which("extractivelyguidedgeneration")
        if egd_bin is None:
            raise FileNotFoundError(
                "Could not locate the 'extractivelyguidedgeneration' executable on "
                "PATH; cannot launch it through torchrun. Activate the conda "
                "environment first, or use --torchrun never."
            )
        torchrun_bin = shutil.which("torchrun")
        launcher = [torchrun_bin] if torchrun_bin else [sys.executable, "-m", "torch.distributed.run"]
        master_port = os.environ.get("MASTER_PORT", "29500")
        return launcher + [
            "--nnodes=1",
            f"--nproc_per_node={gpus}",
            "--rdzv_backend=c10d",
            f"--rdzv_endpoint=localhost:{master_port}",
            egd_bin,
        ] + base[1:]


def parse_metrics(stdout: str):
    """Return the last line that looks like the 5-field metrics line."""
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    for line in reversed(lines):
        parts = line.split(",")
        if len(parts) == len(PARSED_FIELDS):
            return parts
    return None


def gpu_preflight(gpus: int, allow_cpu: bool) -> bool:
    """Log GPU/CUDA visibility and return False if a GPU job has no usable CUDA.

    Catches the common failure where the conda env has a CPU-only PyTorch
    build (or CUDA is otherwise unavailable): without this the job would
    silently run on CPU for hours.
    """
    log(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "-L"], text=True, capture_output=True,
                                  check=True).stdout.strip()
            log("nvidia-smi -L:\n" + (out or "<no GPUs listed>"))
        except (subprocess.SubprocessError, OSError) as exc:
            log(f"nvidia-smi -L failed: {exc}")
    else:
        log("nvidia-smi not found on PATH.")

    try:
        import torch  # noqa: PLC0415  (lazy: uses the conda env's torch)
        cuda_ok = torch.cuda.is_available()
        log(f"torch {torch.__version__} (cuda build: {torch.version.cuda}) "
            f"cuda.is_available()={cuda_ok} "
            f"device_count={torch.cuda.device_count() if cuda_ok else 0}")
        if gpus > 0 and not cuda_ok:
            log("ERROR: GPUs were requested but torch.cuda.is_available() is "
                "False. The model would run on CPU. Most likely the "
                "'extractively_guided_decoding' env has a CPU-only PyTorch "
                "build, or CUDA libraries are not loadable. Fix the env (or "
                "pass --allow-cpu to run on CPU anyway).")
            return allow_cpu
    except ImportError:
        log("WARNING: could not import torch for the preflight CUDA check; "
            "skipping (the sub-process may still place the model correctly).")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the OARelatedWork EGD evaluation for one "
                    "model over a configuration slice; CSV is written to stdout.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("model", help="Model to evaluate, e.g. "
                                      "meta-llama/Llama-3.3-70B-Instruct")
    parser.add_argument("--from_configuration", type=int, default=0,
                        help="First configuration index (inclusive).")
    parser.add_argument("--to_configuration", type=int, default=len(CONFIGURATIONS),
                        help="Last configuration index (exclusive).")
    parser.add_argument("--gpus", type=int, default=None,
                        help="Number of GPUs / tensor-parallel size / torchrun "
                             "nproc_per_node. Auto-detected from the SLURM "
                             "allocation when omitted.")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT,
                        help="Per-configuration example limit (--limit passed "
                             "to extractivelyguidedgeneration).")
    parser.add_argument("--torchrun", choices=["auto", "always", "never"],
                        default="auto",
                        help="When to wrap the command in torchrun. 'auto' uses "
                             "torchrun only when more than one GPU is used.")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Do not abort when GPUs are requested but CUDA is "
                             "unavailable (i.e. permit running on CPU).")
    parser.add_argument("--device_map_auto", action="store_true", help="Use device_map='auto' (HF model sharding across visible GPUs) instead of tp_plan='auto' (tensor parallelism). Useful as a workaround for models whose TP path returns full-sequence logits (e.g. Gemma 4).")
    parser.add_argument("--single_gpu", action="store_true", help="Force single-GPU execution even when multiple GPUs are available. This is useful for debugging or for models that do not work well with tensor parallelism.")
    parser.add_argument("--max_new_tokens", type=int, default=4096,
                        help="Maximum number of new tokens to generate "
                             "(--max_new_tokens passed to extractivelyguidedgeneration).")
    parser.add_argument("--target_paper_tokens", type=int, default=None,
                        help="Token budget for the target paper's body context "
                             "in the prompt. Derived from the model's context "
                             "window when omitted.")
    parser.add_argument("--cited_papers_tokens", type=int, default=None,
                        help="Total token budget shared by all cited papers' "
                             "contexts in the prompt. Derived from the model's "
                             "context window when omitted.")
    parser.add_argument("--max_prompt_tokens", type=int, default=None,
                        help="Skip examples whose prompt has more tokens (--max_prompt_tokens passed to "
                             "extractivelyguidedgeneration); a later run without the limit resumes them.")
    parser.add_argument("--min_prompt_tokens", type=int, default=None,
                        help="Skip examples whose prompt has fewer tokens (--min_prompt_tokens passed to "
                             "extractivelyguidedgeneration); a later run without the limit resumes them.")
    parser.add_argument("--prefill_chunk_size", type=int, default=None,
                        help="Process the prompt in chunks of this many tokens (--prefill_chunk_size passed to "
                             "extractivelyguidedgeneration) to lower the peak memory of very long prompts.")
    parser.add_argument("--load_in_4bit", action="store_true", help="Load in 4-bit")
    parser.add_argument("--disable_flash_attention", action="store_true", help="Disable flash attention")
    parser.add_argument("--dtype", default="bfloat16",
                        help="Torch dtype to load the model in "
                             "(--dtype passed to extractivelyguidedgeneration).")
    parser.add_argument("--results_dir", default="results",
                        help="Directory to save the results in.")

    args = parser.parse_args()


    total = len(CONFIGURATIONS)
    lo = max(0, args.from_configuration)
    hi = min(total, args.to_configuration)
    if lo >= hi:
        log(f"ERROR: empty configuration slice [{lo}:{hi}] (total {total}).")
        return 2
    selected = CONFIGURATIONS[lo:hi]

    gpus = args.gpus
    if gpus is None:
        gpus = detect_gpu_count()
        if gpus <= 0:
            gpus = MODEL_GPU_HINT.get(args.model, 1)
            log(f"WARNING: could not detect GPU count, falling back to {gpus} "
                f"(hint for {args.model}).")
    log(f"Model: {args.model}")
    log(f"Configurations: [{lo}:{hi}] -> {len(selected)} of {total}")
    log(f"GPUs / tensor-parallel size: {gpus} (torchrun mode: {args.torchrun})")

    if args.model not in MODEL_CONTEXT_WINDOW:
        log(f"WARNING: no context window known for {args.model}, assuming "
            f"{DEFAULT_CONTEXT_WINDOW} tokens. Add it to MODEL_CONTEXT_WINDOW "
            f"to use the full window.")
    target_paper_tokens, cited_papers_tokens = token_budgets(
        args.model, args.max_new_tokens, args.target_paper_tokens,
        args.cited_papers_tokens)
    log(f"Context window: "
        f"{MODEL_CONTEXT_WINDOW.get(args.model, DEFAULT_CONTEXT_WINDOW)} -> "
        f"token budgets: target_paper_tokens={target_paper_tokens} "
        f"cited_papers_tokens={cited_papers_tokens}")

    if not gpu_preflight(gpus, args.allow_cpu):
        log("Aborting before launch (use --allow-cpu to override).")
        return 3

    results_dir_path = Path(args.results_dir)
    if not results_dir_path.is_absolute():
        results_dir_path = SCRIPT_DIR / results_dir_path
    results_dir_path.mkdir(parents=True, exist_ok=True)

    fieldnames = ["model"] + list(dict.fromkeys(k for c in CONFIGURATIONS for k in c)) + CSV_FIELDS
    csv_writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
    csv_writer.writeheader()
    sys.stdout.flush()

    exit_code = 0
    for offset, config in enumerate(selected):
        idx = lo + offset
        output_file = results_dir_path / args.model.replace("/", "_")
        output_file /= f"ext_dec_{config['ext_dec']}"
        output_file /= f"disable_sampling_{config['disable_sampling']}"
        output_file /= f"fix_misalignment_{config['fix_misalignment']}"
        output_file /= f"case_insensitive_{config['case_insensitive']}"
        output_file /= f"case_fold_{config['case_fold']}"
        output_file /= f"speculate_limit_{config['speculate_limit']}"
        if config.get("tagged_prompt", False):
            output_file /= "tagged_prompt_True"
        log_file = output_file / "log.txt"
        output_file /= f"guidance_{config.get('guidance', False)}"
        output_file /= "output.jsonl"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.unlink(missing_ok=True)

        cmd = build_command(args.model, output_file, log_file, config,
                            args.limit, gpus, args.torchrun, args.device_map_auto, args.single_gpu,
                            args.max_new_tokens, args.dtype,
                            target_paper_tokens, cited_papers_tokens)

        if args.load_in_4bit:
            cmd.append("--load_in_4bit")
        if args.disable_flash_attention:
            cmd.append("--disable_flash_attention")
        if args.max_prompt_tokens is not None:
            cmd += ["--max_prompt_tokens", str(args.max_prompt_tokens)]
        if args.min_prompt_tokens is not None:
            cmd += ["--min_prompt_tokens", str(args.min_prompt_tokens)]
        if args.prefill_chunk_size is not None:
            cmd += ["--prefill_chunk_size", str(args.prefill_chunk_size)]



        log(f"[{idx}] Running: {' '.join(cmd)}")
        start_time = time.time()
        result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                                 stderr=sys.stderr)
        run_time = time.time() - start_time

        row = {"model": args.model, **{k: config.get(k, False) for k in fieldnames[1:-len(CSV_FIELDS)]}, "run_time": run_time}
        metrics = parse_metrics(result.stdout) if result.returncode == 0 else None
        if result.returncode != 0:
            log(f"[{idx}] ERROR: command exited with code {result.returncode}.")
            exit_code = 1
        elif metrics is None:
            log(f"[{idx}] ERROR: could not parse metrics from sub-process output.")
            exit_code = 1

        if metrics is not None:
            row.update(dict(zip(PARSED_FIELDS, metrics)))
        else:
            row.update({f: "ERROR" for f in PARSED_FIELDS})

        csv_writer.writerow(row)
        sys.stdout.flush()
        log(f"[{idx}] Done in {run_time:.1f}s")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
