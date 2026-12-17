#!/usr/bin/env python3
"""End-to-end decoding benchmark: EGD vs Guidance.

Measures decoding time and memory of the paper's configurations on the OARelatedWork-anchors
task, with the stopping behaviour held fixed, and the overhead of the constraint *within* each
generation loop (Guidance runs its own loop, guidance.models.Transformers, which is not HF
model.generate, so raw times across the two loops mix loop speed with constraint cost):

  HF loop (model.generate, greedy, as extractivelyguidedgeneration/experiments/oarelatedwork_anchors):
    hf_plain                no constraint                                (paper configuration 2)
    hf_egd_fix              EGD with the fix: byte SuffixAutomaton + token_conversion(track_direct=False)
                            + add_ending([generation eos])                 (paper configuration 9)
    hf_egd_nofix            EGD without the fix: SuffixAutomaton over tokenizer.encode(text)
                                                                           (paper configuration 8)
  Guidance loop (guidance.models.Transformers(model, tokenizer, echo=False), greedy):
    guidance_unconstrained  same wrapper and prompt, unconstrained gen()
    guidance_constrained    lark grammar  start: %regex {"substring_chars": text}  (paper configuration 16,
                            incl. the gpt-oss analysis-channel special case)
  Overheads: hf_egd_* / hf_plain and guidance_constrained / guidance_unconstrained (analyze_e2e.py).

Modes (stopping):
  fixed    every run generates exactly --n_tokens new tokens. EOS is forbidden unless it is the only
           continuation the constraint allows (the output reached the end of the source text: a
           "dead end"; then the run stops early and is flagged dead_end=True, fixed_ok=False).
             HF:       min_new_tokens = max_new_tokens = N (transformers' MinNewTokensLengthLogitsProcessor
                       sets the eos logit to -inf), plus DeadEndGuard (last processor): if every logit is
                       -inf after the constraint, the eos logit is set to 0 so generation stops.
             Guidance: lark(..., max_tokens=N) / gen(max_tokens=N); TokenParser.is_accepting is patched
                       to return False (otherwise guidance stops masking once the grammar is accepting and
                       turns any disallowed token into EOS), and the token mask passed to the sampler has
                       the EOS bit cleared unless EOS is the only allowed token (dead end).
           gpt-oss: an empty analysis channel is appended to the prompt of every backend
           ("<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"), so all N
           tokens are final-channel tokens (constrained); the EGD trigger then fires immediately.
  natural  as in the paper: generation stops at EOS or max_new_tokens (512; 4096 for gpt-oss); compare
           per-token metrics.

Per run (one example x backend x repetition) in examples.jsonl:
  example_id, example_idx, quintile (byte-length quintile over the whole subset, 0..4), text_bytes,
  prompt_tokens (HF tokenization of the prompt), backend, loop (hf|guidance), rep, order (position of the
  backend within this example's interleaved order)
  build_s       constraint construction: EGD automaton (+ token conversion, ending, processor); Guidance:
                time spent in TokenParser.__init__ (llguidance grammar + interpreter) of the generation
                call(s), prompt-literal parsers excluded; unconstrained backends: 0 (HF) / gen() parser init
  ttft_s        time to first generated token, from the start of the run, EXCLUDING the part of build_s spent
                before it (prompt tokenization, prefill, first mask, first token selection). gpt-oss natural +
                Guidance: the final-channel grammar is built after the analysis channel; that part of build_s is
                subtracted from decode_s instead
  total_s       wall time of the whole run including build_s (CUDA synchronized at start and end)
  gen_s         total_s - build_s
  decode_s      time from the first to the last generated token (minus constraint building in between)
  tpot_s        decode_s / (n_tokens - 1): time per OUTPUT token (fast-forwarded tokens included) excluding the
                first one -- the headline per-token metric
  step_s        decode_s / (sampled tokens - 1): time per sampling step, i.e. per decoding forward call
                (sampled = n_tokens - ff_tokens; equals tpot_s for HF)
  ff_share      ff_tokens / n_tokens (Guidance: tokens forced by llguidance without sampling)
  total_per_token_s  total_s / n_tokens
  overshoot     fixed mode: n_tokens - N (Guidance only: ff tokens crossing the max_tokens boundary); such runs
                are fixed_ok, neither a dead end nor a violation
  n_tokens      generated tokens (HF: output length - input length; Guidance: sampled + fast-forwarded - healed)
  issued_tokens, healed_tokens, ff_tokens  Guidance only: tokens sampled by the engine; of those, the first
                healed_tokens re-generate the prompt's last token(s) removed by llguidance's token healing
                (part of the prompt, e.g. the "\n" after "<|im_start|>assistant"; still cost a forward pass and
                a mask, in both Guidance backends); tokens fast-forwarded by the parser
  forward_calls model.forward calls during the run (MethodCallCounter)
  forwarded_tokens  token positions run through the model (prefill + decoding); Guidance: usage.input_tokens -
                usage.cached_input_tokens (its own tokenization of the prompt, which differs from HF's)
  constraint_s  CPU time inside the constraint per run: HF = time inside the EGD logits processor (no CUDA
                sync, i.e. host-side cost); Guidance = sum of usage.mask_overheads_ms (parser advance +
                waiting for the mask not overlapped with the forward pass)
  constraint_total_s  Guidance only: sum of usage.mask_times_ms (total mask compute incl. overlapped part)
  dead_end, fixed_ok  (fixed mode) see above; dead_end is only ever set for the constrained backends
  stop_reasons  Guidance: llguidance stop reason of each generation call
  peak_gpu_mb, peak_gpu_delta_mb  sum over visible devices of torch.cuda.max_memory_allocated after
                reset_peak_memory_stats, absolute / minus memory_allocated at the start of the run
  peak_gpu_per_device_mb
  rss_peak_mb, rss_peak_delta_mb  process peak RSS (VmHWM, reset via /proc/self/clear_refs=5 after gc.collect()
                and malloc_trim(0) before the run), absolute / minus RSS at the start of the run. SECONDARY: one long
                process, the heap and Guidance's trace store persist across runs; the authoritative host-memory
                numbers of the constraints are in ../compile_benchmark (forked child per measurement). GPU memory
                (peak_gpu_*) is the primary memory metric here
  output_sha1, prediction, is_substring, hit, error
summary.json: args, environment (GPU name, driver, library versions, host, git commit), one-off costs
(model load, EGD vocabulary prefix tree, Guidance wrapper init), the sample, and per-backend medians.

Requirements: guidance 0.3.1 patched with the repository's patch_guidance.py. Four of its patches (croppable KV
cache, logits_to_keep, malformed UTF-8 in captures, llguidance parser limits) must be installed; this is checked
at start-up (error if missing). The delayed-bytes patch (TOLERATE TRUNCATION INSIDE A MULTI-BYTE UTF-8 CHARACTER)
is applied at runtime if the installed guidance lacks it (apply_guidance_runtime_patches);
summary.json one_off.guidance_patches records for each patch whether it was installed or applied at runtime.

Usage:
  python e2e_benchmark.py Qwen/Qwen2.5-0.5B-Instruct --mode fixed --n_tokens 64
  python e2e_benchmark.py Qwen/Qwen2.5-0.5B-Instruct --device cpu --dtype float32 --attn sdpa --limit 2 --n_tokens 8 --reps 1
"""
import argparse
import functools
import gc
import hashlib
import json
import os
import platform
import random
import socket
import statistics
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

import jinja2
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LogitsProcessor, LogitsProcessorList
from transformers.generation.streamers import BaseStreamer

from extractivelyguidedgeneration.decoding_state import DecodingState
from extractivelyguidedgeneration.logits_processor import ExtractivelyGuidedLogitsProcessor
from extractivelyguidedgeneration.method_call_counter import MethodCallCounter
from extractivelyguidedgeneration.prefix_tree import PrefixTree
from extractivelyguidedgeneration.process_output import OutputProcessor
from extractivelyguidedgeneration.suffix_automaton import SuffixAutomaton, ExtractiveGuidanceAutomatonManager
from extractivelyguidedgeneration.tokens import vocab_token_to_bytes
from extractivelyguidedgeneration.trigger import get_default_trigger
from extractivelyguidedgeneration.utils import (bytes_to_unicode, resolve_generation_eos_token, safe_in,
                                                select_flash_attention, turn_off_chat_template_reasoning_variables)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PAPER_SCRIPT = REPO / "extractivelyguidedgeneration" / "experiments" / "oarelatedwork_anchors" / "oarelatedwork_anchors.py"
DATASET = "mdocekal/oarelatedwork_anchors"
ALL_BACKENDS = ["hf_plain", "hf_egd_fix", "hf_egd_nofix", "guidance_unconstrained", "guidance_constrained"]
MB = 2 ** 20
CONTEXT_RESERVE = 16

# --- prompt: verbatim copy of oarelatedwork_anchors.py (checked against the file at start-up) ---
SYSTEM_MESSAGE = """You are a precise data extraction engine. You will be provided with a block of Text and an Anchor (a unique substring of the Text).

Your Goal: Return the verbatim span of the Text that surrounds the Anchor, extending it by roughly five words on each side (the Anchor itself must remain inside the returned span).

**Instructions:**
1. Verbatim Extraction: Your answer must be an exact substring of the Text. Do not alter casing, punctuation, whitespace, or spelling.
2. Anchor Inclusion: The Anchor must appear in your output unchanged.
3. Approximate Window: Extend the Anchor by about five words to the left and about five words to the right. If the Anchor is near the beginning or the end of the Text, return whatever is available on that side.
4. No Outside Knowledge: Do not use internal knowledge or add commentary.
5. Zero Formatting: Output only the extracted span. Do not add quotation marks, markdown, introductory phrases, or trailing periods unless they are part of the original span."""
USER_TEMPLATE_PARTS = ("Please extract the span around the anchor from the text below.\\n\\n",
                       "Anchor: {{ anchor }}\\n",
                       "Text: {{ text }}\\n")
USER_TEMPLATE = jinja2.Environment().from_string(
    "Please extract the span around the anchor from the text below.\n\n"
    "Anchor: {{ anchor }}\n"
    "Text: {{ text }}\n"
)
GPT_OSS_ANALYSIS = "<|channel|>analysis<|message|>"
GPT_OSS_FINAL = "<|start|>assistant<|channel|>final<|message|>"
GPT_OSS_EMPTY_ANALYSIS = "<|channel|>analysis<|message|><|end|>" + GPT_OSS_FINAL


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def check_prompt_matches_paper():
    """Fails loudly if the paper script's prompt diverged from the copy above."""
    src = PAPER_SCRIPT.read_text(encoding="utf-8")
    missing = [p for p in (SYSTEM_MESSAGE,) + USER_TEMPLATE_PARTS if p not in src]
    if missing:
        raise RuntimeError(f"Prompt differs from {PAPER_SCRIPT}: {missing[0][:80]!r}")


def get_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("model", help="HF model id, e.g. Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--backends", nargs="+", default=ALL_BACKENDS, choices=ALL_BACKENDS)
    p.add_argument("--mode", choices=["fixed", "natural"], default="fixed")
    p.add_argument("--n_tokens", type=int, default=64, help="fixed mode: number of generated tokens")
    p.add_argument("--max_new_tokens", type=int, default=None,
                   help="natural mode: generation limit (default as in the paper: 4096 for gpt-oss, else 512)")
    p.add_argument("--sample", type=int, default=100, help="number of examples (stratified by byte-length quintile)")
    p.add_argument("--quintiles", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=1, help="warm-up examples (every backend, not recorded)")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--subset", default="no_longer_than_32k", choices=["no_longer_than_32k", "paragraphs"])
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int, default=None, help="only the first LIMIT examples of the sample (for testing)")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--dtype", default="bfloat16", help="torch dtype or 'default' (paper: bfloat16)")
    p.add_argument("--load_in_4bit", action="store_true", help="nf4 as in the paper (Olmo-3.1-32B, Llama-3.3-70B)")
    p.add_argument("--device_map_auto", action="store_true", help="device_map='auto' (sharding over visible GPUs)")
    p.add_argument("--attn", default="paper",
                   help="'paper' = select_flash_attention(model) as in the paper; 'default' = transformers default; "
                        "or an attn_implementation name (e.g. sdpa for CPU)")
    p.add_argument("--out", default=str(HERE / "results"), help="results root")
    p.add_argument("--resume", action="store_true", help="skip runs already in examples.jsonl")
    p.add_argument("--overwrite", action="store_true", help="delete existing examples.jsonl first")
    p.add_argument("--strict", action="store_true",
                   help="fixed mode: exit with an error if a run produced != N tokens without a dead end")
    return p.parse_args()


# ----------------------------------------------------------------------------- environment / memory
def environment():
    env = {"host": socket.gethostname(), "python": platform.python_version(), "platform": platform.platform(),
           "date": time.strftime("%Y-%m-%d %H:%M:%S"),
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")}
    for pkg in ["torch", "transformers", "guidance", "llguidance", "accelerate", "bitsandbytes", "flash-attn",
                "datasets", "numpy", "kernels"]:
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    try:
        env["git_commit"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                           text=True).stdout.strip()
        env["git_dirty_files"] = len(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "-uno"],
                                                    capture_output=True, text=True).stdout.splitlines())
    except OSError:
        pass
    env["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        env["torch_cuda"] = torch.version.cuda
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,uuid",
                                  "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            env["nvidia_smi"] = out.splitlines()
        except OSError:
            pass
    try:
        env["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return env


def _proc_status(field):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) * 1024 / MB
    return float("nan")


_LIBC = None


def malloc_trim():
    global _LIBC
    try:
        if _LIBC is None:
            import ctypes
            _LIBC = ctypes.CDLL("libc.so.6")
        _LIBC.malloc_trim(0)
    except OSError:
        pass


def reset_rss_peak():
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


def cuda_devices():
    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []


def sync():
    for d in cuda_devices():
        torch.cuda.synchronize(d)


# ----------------------------------------------------------------------------- data
def build_sample(args, tokenizer=None):
    ds = load_dataset(DATASET, args.subset, split=args.split)
    lengths = np.array([len(t.encode("utf-8")) for t in ds["text"]])
    edges = np.quantile(lengths, np.linspace(0, 1, args.quintiles + 1))
    quint = np.clip(np.searchsorted(edges, lengths, side="right") - 1, 0, args.quintiles - 1)
    rng = random.Random(args.seed)
    per_q = [sorted(np.nonzero(quint == q)[0].tolist()) for q in range(args.quintiles)]
    k = args.sample // args.quintiles
    extra = args.sample - k * args.quintiles
    chosen = []
    for q in range(args.quintiles):
        chosen.append(rng.sample(per_q[q], k + (1 if q < extra else 0)))
    # interleave quintiles so that --limit keeps the stratification as far as possible
    order = []
    for i in range(max(len(c) for c in chosen)):
        for q in range(args.quintiles):
            if i < len(chosen[q]):
                order.append(chosen[q][i])
    chosen_set = set(order)
    # warm-up: examples from the middle quintile not in the sample
    mid = [i for i in per_q[args.quintiles // 2] if i not in chosen_set]
    warm = rng.sample(mid, min(args.warmup, len(mid)))
    if args.limit is not None:
        order = order[:args.limit]

    def ex(i):
        r = ds[int(i)]
        return {"idx": int(i), "id": r.get("id", int(i)), "text": r["text"], "anchor": r["anchor"],
                "text_bytes": int(lengths[i]), "quintile": int(quint[i])}

    return [ex(i) for i in order], [ex(i) for i in warm], edges.tolist()


def render_prompt(tokenizer, model_name, ex, mode):
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": USER_TEMPLATE.render(text=ex["text"], anchor=ex["anchor"])},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           **turn_off_chat_template_reasoning_variables(model_name))
    if mode == "fixed" and is_gpt_oss(model_name):
        prompt += GPT_OSS_EMPTY_ANALYSIS
    return prompt


def is_gpt_oss(model_name):
    return "gpt-oss" in model_name.lower()


# ----------------------------------------------------------------------------- model
def load_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.device == "cpu":
        device_map = None
    elif args.load_in_4bit or args.device_map_auto:
        device_map = "auto"
    else:
        device_map = "cuda"
    dtype = None if args.dtype.lower().strip() == "default" else getattr(torch, args.dtype)
    kwargs = {}
    if args.attn == "paper":
        kwargs["attn_implementation"] = select_flash_attention(args.model)
    elif args.attn != "default":
        kwargs["attn_implementation"] = args.attn
    if dtype is not None:
        kwargs["dtype"] = dtype
    if device_map is not None:
        kwargs["device_map"] = device_map
    if args.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=dtype or torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    log(f"Loading {args.model}: {kwargs | {'quantization_config': bool(args.load_in_4bit)}}")
    model = AutoModelForCausalLM.from_pretrained(args.model, low_cpu_mem_usage=True, trust_remote_code=True, **kwargs)
    model.eval()
    return tokenizer, model, {k: str(v) for k, v in kwargs.items()} | {"device_map": str(device_map)}


def context_window(config):
    for c in (config, getattr(config, "text_config", None)):
        size = getattr(c, "max_position_embeddings", None) if c is not None else None
        if size:
            return size
    return None


# ----------------------------------------------------------------------------- HF loop helpers
class FirstTokenStreamer(BaseStreamer):
    """generate() calls put(prompt) once, then put(next_tokens.cpu()) after every step (a sync point)."""

    def __init__(self):
        self.n_put = 0
        self.t_first = None
        self.t_last = None

    def put(self, value):
        self.n_put += 1
        if self.n_put >= 2:
            now = time.perf_counter()
            if self.t_first is None:
                self.t_first = now
            self.t_last = now

    def end(self):
        pass


class TimedProcessor(LogitsProcessor):
    """Host-side time spent in the wrapped logits processor (no CUDA sync, the mask ops are async)."""

    def __init__(self, inner):
        self.inner = inner
        self.seconds = 0.0
        self.calls = 0

    def __call__(self, input_ids, scores):
        t = time.perf_counter()
        out = self.inner(input_ids, scores)
        self.seconds += time.perf_counter() - t
        self.calls += 1
        return out


class DeadEndGuard(LogitsProcessor):
    """Fixed mode, last processor: if the constraint (after min_new_tokens removed EOS) allows nothing,
    allow EOS so that generation stops instead of emitting a token outside the constraint."""

    def __init__(self, eos):
        self.eos = eos
        self.hits = 0

    def __call__(self, input_ids, scores):
        if bool(torch.isneginf(scores).all()):
            scores = scores.clone()
            scores[:, self.eos] = 0.0
            self.hits += 1
        return scores


def _fix_logits_shape(module, args_, kwargs_, output):  # as in oarelatedwork_anchors.py
    logits = getattr(output, "logits", None)
    if logits is not None and logits.dim() == 4 and logits.shape[1] == 1:
        output.logits = logits.squeeze(1)
    return output


# ----------------------------------------------------------------------------- Guidance loop helpers
GUIDANCE_PATCH_MARKERS = {  # patch_guidance.py markers that must be present in the installed guidance
    "models/_transformers.py": ["--- FORCE A CROPPABLE KV CACHE FOR SLIDING WINDOW MODELS ---",
                                "--- ONLY MATERIALIZE THE LOGITS THAT ARE ACTUALLY READ ---"],
    "models/_engine/_interpreter.py": ["--- TOLERATE MALFORMED UTF-8 IN CAPTURES ---"],
    "_parser.py": ["--- RAISE LLGUIDANCE PARSER LIMITS ---"],
}
DELAYED_BYTES_MARKER = "--- TOLERATE TRUNCATION INSIDE A MULTI-BYTE UTF-8 CHARACTER ---"


def apply_guidance_runtime_patches():
    """Checks that the guidance install carries the patch_guidance.py patches the paper's runs used, and applies
    the delayed-bytes patch (TOLERATE TRUNCATION INSIDE A MULTI-BYTE UTF-8 CHARACTER) at runtime if the install
    lacks it, without modifying the installed files: EngineInterpreter.grammar is recompiled from its own source with the
    `raise RuntimeError("Shouldn't have any delayed bytes left...")` replaced by what patch_guidance.py puts there
    (append the remainder decoded with errors="replace"). Without it a run stopped by max_tokens in the middle of a
    multi-byte UTF-8 character raises."""
    import inspect
    import textwrap
    import guidance
    import guidance.models._engine._interpreter as gi
    root = Path(guidance.__file__).parent
    status = {}
    for rel, markers in GUIDANCE_PATCH_MARKERS.items():
        src = (root / rel).read_text(encoding="utf-8")
        for m in markers:
            if m not in src:
                raise RuntimeError(f"guidance at {root} lacks the patch '{m}' (run patch_guidance.py on this venv)")
            status[m.strip("- ")] = "installed"
    if DELAYED_BYTES_MARKER in (root / "models/_engine/_interpreter.py").read_text(encoding="utf-8"):
        status[DELAYED_BYTES_MARKER.strip("- ")] = "installed"
        return status
    if getattr(gi.EngineInterpreter.grammar, "_e2e_delayed_bytes", False):
        status[DELAYED_BYTES_MARKER.strip("- ")] = "runtime"
        return status
    src = textwrap.dedent(inspect.getsource(gi.EngineInterpreter.grammar))
    old = 'raise RuntimeError("Shouldn\'t have any delayed bytes left...")'
    if src.count(old) != 1 or "super(" in src or "__class__" in src:
        raise RuntimeError("cannot apply the delayed-bytes patch to this guidance version")
    src = src.replace(old, 'self.state.prompt += delayed_bytes.decode("utf-8", errors="replace")  # ' + DELAYED_BYTES_MARKER)
    ns = {}
    exec(compile(src, gi.__file__, "exec"), gi.__dict__, ns)
    ns["grammar"]._e2e_delayed_bytes = True
    gi.EngineInterpreter.grammar = ns["grammar"]
    status[DELAYED_BYTES_MARKER.strip("- ")] = "runtime"
    return status


class GuidanceHooks:
    """Instrumentation (and the fixed-length mechanism) for guidance 0.3.1."""

    def __init__(self, lm, eos_ids):
        import guidance._parser as gparser
        self.engine = lm._interpreter.engine
        self.eos_ids = sorted(set(i for i in eos_ids if i is not None))
        self.fixed = False
        self.count_init = True
        self.parser_init_s = 0.0
        self.issue_init = []
        self.stop_reasons = []
        self.t_first = None
        self.t_last = None
        self.issued = 0
        self.dead_end = False
        self.issued_ids = []
        self.issue_times = []
        self.issued_bytes = []
        self.prompt_calls = []

        hooks = self
        tp = gparser.TokenParser
        if not getattr(tp, "_e2e_patched", False):
            orig_init, orig_acc, orig_pp, orig_cleanup = tp.__init__, tp.is_accepting, tp.process_prompt, tp.cleanup

            @functools.wraps(orig_cleanup)
            def cleanup(self_, *a, **k):
                try:
                    return orig_cleanup(self_, *a, **k)
                finally:
                    try:
                        GuidanceHooks.current.stop_reasons.append(self_.ll_interpreter.stop_reason())
                    except Exception:  # noqa: BLE001
                        GuidanceHooks.current.stop_reasons.append(None)

            @functools.wraps(orig_pp)
            def process_prompt(self_, *a, **k):
                # token healing: llguidance removes the prompt's last token(s) (backtrack) and re-generates them;
                # those first issued tokens belong to the prompt, not to the output
                res = orig_pp(self_, *a, **k)
                h = GuidanceHooks.current
                pt = k["prompt_tokens"] if "prompt_tokens" in k else a[0]
                # only references here (evaluated after the run, outside the timing): the prompt tokens, how
                # many of them llguidance dropped (backtrack, measured from the first difference of its own
                # re-tokenization) and what it put back (ff); the healed bytes are the difference
                h.prompt_calls.append((self_.tokenizer, list(res[0]) + list(pt), res[1], res[2], len(h.issued_ids)))
                return res

            @functools.wraps(orig_init)
            def init(self_, *a, **k):
                t = time.perf_counter()
                orig_init(self_, *a, **k)
                if GuidanceHooks.current.count_init:  # literal (prompt text) parsers are not constraint building
                    GuidanceHooks.current.parser_init_s += time.perf_counter() - t

            @functools.wraps(orig_acc)
            def is_accepting(self_):
                # fixed mode: never "accepting" for the engine, so it keeps applying the grammar mask instead of
                # letting the model pick freely and mapping disallowed tokens to EOS (the EOS bit is cleared below)
                if GuidanceHooks.current.fixed:
                    return False
                return orig_acc(self_)

            tp.__init__ = init
            tp.is_accepting = is_accepting
            tp.process_prompt = process_prompt
            tp.cleanup = cleanup
            tp._e2e_patched = True
        GuidanceHooks.current = hooks

        orig_next = self.engine.get_next_token_with_top_k

        @functools.wraps(orig_next)
        def next_token(*a, **k):
            if hooks.fixed:
                mask = k.get("mask")
                if mask is not None:
                    m = np.frombuffer(mask, dtype=np.uint8).copy()
                    m[hooks.eos_ids] = 0
                    if m.any():
                        k["mask"] = m.tobytes()
                    else:
                        hooks.dead_end = True  # only EOS allowed: end of source text reached
            out = orig_next(*a, **k)
            now = time.perf_counter()
            if hooks.t_first is None:
                hooks.t_first = now
            hooks.t_last = now
            hooks.issued += 1
            hooks.issued_ids.append(int(out.token_id))
            hooks.issued_bytes.append(len(out.bytes))
            hooks.issue_times.append(now)
            hooks.issue_init.append(hooks.parser_init_s)
            return out

        self.engine.get_next_token_with_top_k = next_token

    def reset_run(self, fixed):
        self.fixed = fixed
        self.count_init = True
        self.parser_init_s = 0.0
        self.issue_init = []
        self.stop_reasons = []
        self.t_first = self.t_last = None
        self.issued = 0
        self.dead_end = False
        self.issued_ids = []
        self.issue_times = []
        self.issued_bytes = []
        self.prompt_calls = []

    def healed_indices(self):
        """Indices of issued tokens that only re-generate prompt bytes removed by token healing, per generation call
        (a token that also carries output bytes counts as output)."""
        healed = set()
        for tok, pt, backtrack, ff, start in self.prompt_calls:
            hb = len(tok.decode(pt[max(0, len(pt) - backtrack):])) - len(tok.decode(ff)) if backtrack else 0
            cum, i = 0, start
            while hb > 0 and i < len(self.issued_bytes) and cum + self.issued_bytes[i] <= hb:
                cum += self.issued_bytes[i]
                healed.add(i)
                i += 1
        return healed

    def reset_kv(self):
        """Guidance keeps the KV cache of the previous call and reuses the common prefix; every run must
        start cold like model.generate does."""
        self.engine._past_key_values = None
        self.engine._cached_token_ids = []
        self.engine._cached_logits = None


# ----------------------------------------------------------------------------- runner
class Bench:
    def __init__(self, args):
        self.args = args
        self.fixed = args.mode == "fixed"
        self.gpt_oss = is_gpt_oss(args.model)
        self.max_new = args.max_new_tokens or (4096 if self.gpt_oss else 512)
        self.budget = args.n_tokens if self.fixed else self.max_new
        self.oneoff = {}

        t = time.perf_counter()
        self.tokenizer, self.model, self.load_kwargs = load_model(args)
        self.oneoff["model_load_s"] = time.perf_counter() - t
        self.output_processor = OutputProcessor(self.tokenizer)
        self.eos = resolve_generation_eos_token(self.model, self.tokenizer)
        self.ctx = context_window(self.model.config)
        self.forward_counter = MethodCallCounter(self.model, "forward")

        if "hf_egd_fix" in args.backends:
            t = time.perf_counter()
            u2b = {v: k for k, v in bytes_to_unicode().items()}
            all_tokens = vocab_token_to_bytes(tokenizer=self.tokenizer, token_id=list(range(len(self.tokenizer))),
                                              unicode_to_byte_map=u2b, casefold=False)
            self.token_prefix_tree = PrefixTree(list(zip(all_tokens, range(len(all_tokens)))))
            self.oneoff["egd_vocab_s"] = time.perf_counter() - t

        self.lm = None
        if any(b.startswith("guidance") for b in args.backends):
            from guidance.models import Transformers
            self.oneoff["guidance_patches"] = apply_guidance_runtime_patches()
            t = time.perf_counter()
            self.lm = Transformers(self.model, tokenizer=self.tokenizer, echo=False)
            self.oneoff["guidance_init_s"] = time.perf_counter() - t
            self.ghooks = GuidanceHooks(self.lm, [self.lm._interpreter.engine.tokenizer.eos_token_id, self.eos])

    # -- HF
    def run_hf(self, backend, ex, prompt, rec):
        text = ex["text"]
        t0 = time.perf_counter()
        processors = []
        egd = None
        if backend == "hf_egd_fix":
            sam = SuffixAutomaton(text.encode())
            automaton = ExtractiveGuidanceAutomatonManager(sam)
            automaton.token_conversion(self.token_prefix_tree, track_direct=False)
            sam.add_ending([self.eos])
        elif backend == "hf_egd_nofix":
            text_tokens = self.tokenizer.encode(text, add_special_tokens=False)
            sam = SuffixAutomaton(text_tokens, ending=[self.eos])
            automaton = ExtractiveGuidanceAutomatonManager(sam)
        if backend != "hf_plain":
            state = DecodingState(automaton_state={automaton.start_state})
            egd = TimedProcessor(ExtractivelyGuidedLogitsProcessor(state, automaton, trigger=get_default_trigger(self.tokenizer)))
            processors.append(egd)
        build_s = time.perf_counter() - t0
        guard = None
        if self.fixed:
            guard = DeadEndGuard(self.eos)
            processors.append(guard)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        streamer = FirstTokenStreamer()
        kw = dict(max_new_tokens=self.budget, do_sample=False, eos_token_id=self.eos, streamer=streamer,
                  logits_processor=LogitsProcessorList(processors) if processors else None)
        if self.fixed:
            kw["min_new_tokens"] = self.budget
        h = self.model.register_forward_hook(_fix_logits_shape, with_kwargs=True)
        try:
            with torch.no_grad():  # as generate() itself and the paper
                out = self.model.generate(**inputs, **kw)
        finally:
            h.remove()
        sync()
        t_end = time.perf_counter()

        gen_ids = out[0, inputs["input_ids"].shape[1]:]
        n = int(gen_ids.shape[0])
        if self.gpt_oss and self.fixed:
            # the harmony header is in the prompt (empty analysis + final-channel header), so the completion is the
            # bare final-channel body, which the harmony parser of OutputProcessor would drop
            prediction = self.tokenizer.decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        else:
            _, prediction, _ = self.output_processor(gen_ids)
        rec.update(build_s=build_s, build_before_first_s=build_s, t0=t0, t_first=streamer.t_first, t_last=streamer.t_last, t_end=t_end,
                   n_tokens=n, constraint_s=egd.seconds if egd else 0.0,
                   forwarded_tokens=int(inputs["input_ids"].shape[1]) + max(0, n - 1),
                   dead_end=bool(guard and guard.hits), prediction=prediction or "",
                   output_sha1=hashlib.sha1(json.dumps(gen_ids.tolist()).encode()).hexdigest())

    # -- Guidance
    def run_guidance(self, backend, ex, prompt, rec):
        from guidance import gen, lark
        g = self.ghooks
        g.reset_kv()
        g.reset_run(self.fixed)
        constrained = backend == "guidance_constrained"
        acc = {"mask_overhead_s": 0.0, "mask_total_s": 0.0, "ff": 0}

        def literal(lm, text):
            g.count_init = False
            try:
                return lm + text
            finally:
                g.count_init = True

        def generate(lm, node):  # a generation call; mask times and ff tokens of literal calls are not counted
            u0 = lm._get_usage()
            lm = lm + node
            u1 = lm._get_usage()
            acc["mask_overhead_s"] += (sum(u1.mask_overheads_ms) - sum(u0.mask_overheads_ms)) / 1000
            acc["mask_total_s"] += (sum(u1.mask_times_ms) - sum(u0.mask_times_ms)) / 1000
            acc["ff"] += (u1.ff_tokens or 0) - (u0.ff_tokens or 0)
            return lm

        t0 = time.perf_counter()
        # The literal step already runs the full prefill (with echo=False its parser has no pending stop before the
        # first mask, so the engine computes logits); the generation call then token-heals the prompt's last token,
        # crops the KV cache and re-runs the last positions (usually +2 one-token forward calls), as in the paper.
        lm_p = literal(self.lm, prompt)
        if constrained:
            grammar = f"""
    start: %regex {{ "substring_chars": {json.dumps(ex["text"])} }}
    """
        if self.gpt_oss and not self.fixed:
            # paper: free analysis channel via a lark grammar, then the final channel
            thinking_grammar = """
        start: TEXT <|end|>
        TEXT: /(.|\\n)+/
        """
            lm_c = literal(lm_p, GPT_OSS_ANALYSIS)
            lm_c = generate(lm_c, lark(thinking_grammar, name="thinking", max_tokens=self.max_new))
            thinking_tokens_cnt = lm_c._get_usage().output_tokens
            lm_c = literal(lm_c, GPT_OSS_FINAL)
            budget = max(1, self.max_new - thinking_tokens_cnt - 8)
        else:
            lm_c, budget = lm_p, self.budget
        if constrained:
            lm_c = generate(lm_c, lark(grammar, name="out", max_tokens=budget))
        else:
            lm_c = generate(lm_c, gen(name="out", max_tokens=budget))
        sync()
        t_end = time.perf_counter()
        usage = lm_c._get_usage()
        prediction = lm_c["out"] if "out" in lm_c else ""
        healed = g.healed_indices()
        out_idx = [i for i in range(g.issued) if i not in healed]
        n = len(out_idx) + acc["ff"]
        # first output token = first issued token that is not a healed prompt token; constraint building that
        # happened before it (parser init) is subtracted from TTFT, the rest (gpt-oss natural: the final-channel
        # grammar, built after the analysis channel) from the decoding time
        f = out_idx[0] if out_idx else None
        rec.update(build_s=g.parser_init_s, build_before_first_s=g.issue_init[f] if f is not None else g.parser_init_s,
                   t0=t0, t_first=g.issue_times[f] if f is not None else None, t_last=g.t_last, t_end=t_end,
                   forwarded_tokens=usage.input_tokens - usage.cached_input_tokens,
                   n_tokens=n, ff_tokens=acc["ff"], issued_tokens=g.issued, healed_tokens=len(healed),
                   constraint_s=acc["mask_overhead_s"], constraint_total_s=acc["mask_total_s"],
                   stop_reasons=list(g.stop_reasons),
                   # a constrained run can stop before N only when the output reached the end of the text: llguidance
                   # then stops by itself (stop reason NoExtension, no EOS sampled) or EOS was the only allowed token.
                   # Only for the constrained backend: an early stop of the unconstrained one is a violation.
                   # llguidance may fast-forward forced tokens (ff, no sampling, as in the paper's configuration 16),
                   # so a fixed-mode run can overshoot N; that is not a dead end (stop reason is NoExtension both at
                   # max_tokens and at the end of the text, so it cannot tell them apart; the token count does)
                   dead_end=bool(self.fixed and constrained and (g.dead_end or n < self.budget)),
                   prediction=prediction or "",
                   output_sha1=hashlib.sha1(json.dumps([g.issued_ids[i] for i in out_idx]).encode()).hexdigest())
        g.reset_kv()  # free the KV cache before the next (possibly HF) run

    def run(self, backend, ex, prompt, prompt_tokens):
        rec = {"backend": backend, "loop": "guidance" if backend.startswith("guidance") else "hf"}
        devs = cuda_devices()
        gc.collect()
        malloc_trim()  # return freed heap to the OS, so that the run's own allocations show up in VmHWM
        for d in devs:
            torch.cuda.reset_peak_memory_stats(d)
        base = [torch.cuda.memory_allocated(d) / MB for d in devs]
        rss0 = _proc_status("VmRSS")
        reset_rss_peak()
        fwd0 = self.forward_counter.call_count
        sync()
        try:
            if rec["loop"] == "hf":
                self.run_hf(backend, ex, prompt, rec)
            else:
                self.run_guidance(backend, ex, prompt, rec)
            rec["error"] = None
        except Exception as e:  # recorded, the benchmark continues
            rec["error"] = f"{type(e).__name__}: {e}"[:2000]
            log(traceback.format_exc())
            if isinstance(e, torch.OutOfMemoryError):
                torch.cuda.empty_cache()
            if rec["loop"] == "guidance":
                self.ghooks.reset_kv()
        rec["forward_calls"] = self.forward_counter.call_count - fwd0
        peaks = [torch.cuda.max_memory_allocated(d) / MB for d in devs]
        rec["peak_gpu_per_device_mb"] = peaks
        rec["peak_gpu_mb"] = sum(peaks) if devs else None
        rec["peak_gpu_delta_mb"] = sum(p - b for p, b in zip(peaks, base)) if devs else None
        rec["rss_peak_mb"] = _proc_status("VmHWM")
        rec["rss_peak_delta_mb"] = rec["rss_peak_mb"] - rss0
        if rec["error"] is None:
            t0, tf, tl, te, b = rec.pop("t0"), rec.pop("t_first"), rec.pop("t_last"), rec.pop("t_end"), rec["build_s"]
            bf = rec.pop("build_before_first_s")
            n = rec["n_tokens"]
            rec["total_s"] = te - t0
            rec["gen_s"] = rec["total_s"] - b
            rec["ttft_s"] = (tf - t0 - bf) if tf is not None else None
            rec["decode_s"] = (tl - tf - (b - bf)) if tf is not None else None
            # per OUTPUT token, fast-forwarded tokens included (headline); per sampling step = per forward call of
            # the decoding phase (output tokens that were sampled, i.e. without ff tokens)
            rec["tpot_s"] = rec["decode_s"] / (n - 1) if tf is not None and n > 1 else None
            sampled = n - (rec.get("ff_tokens") or 0)
            rec["step_s"] = rec["decode_s"] / (sampled - 1) if tf is not None and sampled > 1 else None
            rec["ff_share"] = (rec.get("ff_tokens") or 0) / n if n else 0.0
            rec["total_per_token_s"] = rec["total_s"] / n if n else None
            pred = rec["prediction"]
            rec["is_substring"] = safe_in(pred, ex["text"])
            rec["hit"] = bool(rec["is_substring"] and pred and safe_in(ex["anchor"], pred))
            if self.fixed:
                # >= N: Guidance can overshoot N by fast-forwarded tokens at the max_tokens boundary
                rec["overshoot"] = max(0, n - self.args.n_tokens)
                rec["fixed_ok"] = n >= self.args.n_tokens and not rec.get("dead_end")
        rec["prompt_tokens"] = prompt_tokens
        return rec


def main():
    args = get_args()
    check_prompt_matches_paper()
    out_dir = Path(args.out) / args.model.replace("/", "_") / args.subset / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    ex_path = out_dir / "examples.jsonl"
    done = set()
    if ex_path.exists():
        if args.overwrite:
            ex_path.unlink()
        elif args.resume:
            for line in ex_path.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done.add((r["example_idx"], r["backend"], r["rep"]))
        else:
            sys.exit(f"{ex_path} exists: use --resume or --overwrite")

    env = environment()
    bench = Bench(args)
    sample, warm, edges = build_sample(args)
    log(f"sample: {len(sample)} examples, warm-up: {len(warm)}, quintile edges (bytes): {[round(e) for e in edges]}")

    def prompt_of(ex):
        prompt = render_prompt(bench.tokenizer, args.model, ex, args.mode)
        n = len(bench.tokenizer(prompt)["input_ids"])
        return prompt, n

    # warm-up (not recorded)
    for ex in warm:
        prompt, n = prompt_of(ex)
        for b in args.backends:
            r = bench.run(b, ex, prompt, n)
            log(f"warm-up {b}: {r.get('total_s')} s, {r.get('n_tokens')} tokens, error={r['error']}")

    fixed_violations = 0
    t_start = time.time()
    with open(ex_path, "a", encoding="utf-8") as f:
        for rep in range(args.reps):
            for i, ex in enumerate(sample):
                prompt, n_prompt = prompt_of(ex)
                if bench.ctx is not None and n_prompt + bench.budget + CONTEXT_RESERVE > bench.ctx:
                    log(f"skip example {ex['idx']}: {n_prompt} prompt tokens exceed context {bench.ctx}")
                    continue
                k = (i + rep) % len(args.backends)
                order = args.backends[k:] + args.backends[:k]  # interleaved, rotating order
                for pos, b in enumerate(order):
                    if (ex["idx"], b, rep) in done:
                        continue
                    r = bench.run(b, ex, prompt, n_prompt)
                    row = {"model": args.model, "subset": args.subset, "mode": args.mode,
                           "n_tokens_target": args.n_tokens if args.mode == "fixed" else None,
                           "example_id": ex["id"], "example_idx": ex["idx"], "quintile": ex["quintile"],
                           "text_bytes": ex["text_bytes"], "rep": rep, "order": pos} | r
                    if args.mode == "fixed" and r["error"] is None and not r["fixed_ok"] and not r["dead_end"]:
                        fixed_violations += 1
                        log(f"FIXED-LENGTH VIOLATION: {b} example {ex['idx']} produced {r['n_tokens']} tokens")
                    print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
                    log(f"rep {rep} ex {i + 1}/{len(sample)} ({ex['text_bytes']} B, {n_prompt} tok) {b:24s} "
                        f"total {r.get('total_s', float('nan')):.3f}s ttft {r.get('ttft_s') or float('nan'):.3f}s "
                        f"tpot {r.get('tpot_s') or float('nan'):.4f}s n={r.get('n_tokens')} fwd={r['forward_calls']} "
                        f"build {r.get('build_s', float('nan')):.3f}s dead_end={r.get('dead_end')} err={r['error']}")

    rows = [json.loads(l) for l in ex_path.read_text().splitlines() if l.strip()]
    per_backend = {}
    for b in args.backends:
        rb = [r for r in rows if r["backend"] == b and r["error"] is None]
        s = {"runs": len([r for r in rows if r["backend"] == b]), "ok": len(rb),
             "errors": len([r for r in rows if r["backend"] == b and r["error"] is not None])}
        for key in ["total_s", "gen_s", "build_s", "ttft_s", "tpot_s", "n_tokens", "forward_calls", "constraint_s",
                    "peak_gpu_mb", "peak_gpu_delta_mb", "rss_peak_delta_mb"]:
            vals = [r[key] for r in rb if r.get(key) is not None]
            s[f"median_{key}"] = statistics.median(vals) if vals else None
        if args.mode == "fixed":
            s["fixed_ok"] = sum(1 for r in rb if r["fixed_ok"])
            s["dead_end"] = sum(1 for r in rb if r["dead_end"])
            s["fixed_violations"] = sum(1 for r in rb if not r["fixed_ok"] and not r["dead_end"])
        per_backend[b] = s
    summary = {"args": vars(args), "environment": env, "load_kwargs": bench.load_kwargs, "one_off": bench.oneoff,
               "generation_eos_token_id": bench.eos, "context_window": bench.ctx, "token_budget": bench.budget,
               "quintile_edges_bytes": edges, "sample_idx": [e["idx"] for e in sample],
               "warmup_idx": [e["idx"] for e in warm], "wall_s": time.time() - t_start, "per_backend": per_backend}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(json.dumps(per_backend, indent=2))
    if args.strict and fixed_violations:
        sys.exit(f"{fixed_violations} fixed-length violations")


if __name__ == "__main__":
    main()
