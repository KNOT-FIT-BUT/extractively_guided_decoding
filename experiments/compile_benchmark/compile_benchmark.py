#!/usr/bin/env python3
"""CPU benchmark: constraint compilation and per-step masking cost, EGD vs llguidance (backend of Guidance).
Measures compilation time, peak memory and per-step decoding overhead of the constraint.

No model and no GPU: only the tokenizer of the given model is loaded, so the cost of the constraint
is measured in isolation from the generation loop (Guidance and our method use different loops).

What "llg" is: the bare llguidance 1.5.0 API (LLMatcher + fill_next_token_bitmask + consume_token) on the
grammar Guidance 0.3.1 builds for configuration 16 (`%regex {"substring_chars": text}`), with the raised
parser limits of the paper's patched Guidance (patch_guidance.py). Guidance itself adds work on top
(LLInterpreter with token healing, JSON/pydantic responses per step, numpy masking in Python), so the llg
numbers here are a LOWER BOUND on Guidance's constraint cost; end-to-end costs: ../e2e_benchmark.

Data: OARelatedWork-anchors (mdocekal/oarelatedwork_anchors, split train), subset `paragraphs` or
`no_longer_than_32k`, all 1,200 texts each (the paper's runs use the same 1,200 texts). `idx` = row index.

Phases (--phase): `memory` (forked-child RSS measurements; may run in parallel lanes) and `time`
(timings; run one at a time on an otherwise idle machine). `all` = memory then time in one process.
Repetitions (phase time, --reps, default 3) after an unrecorded warm-up: every timing is repeated per
text (method order rotated across repetitions; totals alternate EGD / llguidance; one-off vocabulary
timings repeated in the parent). Every repetition is stored: `<field>_reps` (list) next to `<field>`
(= median over repetitions, for convenience), every step of every repetition in `fix_step_times_s` /
`llg_step_times_s` (repetitions x steps), `reps` (dict of lists) in total.jsonl, `oneoff_reps` in summary.json,
so the aggregation can be chosen afterwards. Memory is measured once per text (deterministic up to pages).

One-off costs per tokenizer (paid once per model, not per input), phase time / memory:
  egd_vocab_map_s, egd_vocab_map_rss_mb   token -> bytes mapping (vocab_token_to_bytes)
  egd_vocab_tree_s                        vocabulary prefix tree (PrefixTree) over those bytes
  egd_vocab_s, egd_vocab_rss_mb           both (the mapping is kept alive, as in oarelatedwork_anchors.py)
  llg_vocab_s, llg_vocab_rss_mb           llguidance.hf.from_tokenizer: the Rust LLTokenizer: token bytes,
                                          token trie (TokTrie) and the eagerly built mask slicer
                                          (SlicedBiasComputer, extra filtered tries); built once per model
                                          by guidance.models.Transformers
Per text, timings (constraint construction exactly as in oarelatedwork_anchors.py, configs 8 / 9):
  fix_sam_s          byte-level suffix automaton of the text (EGD with the fix)
  fix_conv_s         token conversion + ending (EGD with the fix)
  fix_compile_s      fix_sam_s + fix_conv_s;  fix_states, fix_token_edges: size of the compiled automaton
  nofix_compile_s    tokenizer.encode + token-level suffix automaton (EGD without the fix); nofix_states
  llg_compile_s      LLMatcher(tokenizer, grammar): parses the Lark grammar and builds the grammar / regex
                     representation of `substring_chars`; the lexer's derivative-automaton states are
                     built lazily during the masks (over ALL steps, not only the first), so llg per-step
                     time grows with the text while EGD's does not
  fix_first_mask_s, llg_first_mask_s   first mask (+ advance) of each
  <m>_free_s         teardown after the forced output: del the constraint + gc.collect() (m = fix, nofix, llg);
                     the automaton is cyclic, so CPython frees it only in a collection; in a real run this
                     cost falls at an uncontrolled later point (typically inside the next input's build)
  fix_{sam,conv,compile}_gcoff_s, nofix_compile_gcoff_s   the same construction with gc.disable() (diagnostic:
                     separates CPython's cyclic-GC cost from the algorithm; the main fields keep the GC on, as
                     in the paper's runs)
  fix_compile_first_s, llg_compile_first_s   compile + first mask, summed per repetition
  Every method starts after gc.collect() (no garbage of the previous method is collected inside the next
  timing); the method order is a seeded shuffle per text and repetition (method_order_reps). All long-lived
  objects are frozen (gc.freeze) after loading and the loop keeps no growing state, so collections inside a
  timing never traverse earlier results (otherwise timings would drift with idx).
Per-step overhead with the output held fixed (same forced token sequence for both methods): the reference
answer = the anchor extended by WORDS words on each side (the task's instruction), tokenized by the model's
tokenizer (byte-exact fallback, see forced_path), then EOS. Per step:
  fix_step_mean_s    EGD: next_tokens_mask (CPU bool mask of |V|, as the logits processor) + step
  llg_step_mean_s    llguidance: fill_next_token_bitmask (preallocated packed bitmask) + consume_token
  steps, path_byte_fallback
  (mask application to the logits and host->GPU transfer are not included for either: see e2e benchmark)
Memory (phase memory), the same for all constraints, counting Python (EGD) and Rust (llguidance) alike:
each measurement runs in a forked child that (1) runs the same pre-warm for every method (a |V| torch
bool mask, a packed bitmask, a tokenizer call), so that lazy runtime arenas are not charged to one method,
(2) returns freed heap memory to the OS (malloc_trim) and resets the kernel's peak RSS (/proc/self/clear_refs
5), (3) runs the work, and reports
  <m>_rss_peak_mb      peak resident memory (VmHWM) above the start
  <m>_rss_retained_mb  resident memory still held after gc + malloc_trim with the constraint kept alive
with <m> = fix (compile + forced output), fix_compile (compile only), fix_sam (byte suffix automaton only),
llg (matcher + forced output), nofix (compile only). fork_baseline_mb: the same for a no-op.
Totals (phase time; total.jsonl): TOTAL_N texts spread evenly over the length ranks; each in a child forked
while the parent holds no vocabulary structure (a fresh process with its first input); stage times and
"RSS after stage" (current RSS above the start, NOT per-stage peaks; only *_rss_peak_mb is a peak):
  egd_total_{vocab_map,vocab_tree,vocab,automaton,path}_s, egd_total_s,
  egd_total_rss_after_{map,vocab,automaton,path}_mb, egd_total_rss_peak_mb
  llg_total_{vocab,matcher,path}_s, llg_total_s, llg_total_rss_after_{vocab,matcher,path}_mb, llg_total_rss_peak_mb
  (llguidance's transient peak of from_tokenizer can exceed the later matcher + lexer memory, so for it the
  total peak is dominated by the one-off structure)
The EOS used is tokenizer.eos_token_id (one token id: no effect on cost).

Usage (project environment):
  python compile_benchmark.py MODEL --subset paragraphs|no_longer_than_32k [--phase memory|time|all]
Writes results/<model>/<subset>/: memory.jsonl + memory_summary.json (phase memory),
examples.jsonl (timings merged with memory.jsonl by idx), total.jsonl, summary.json (phase time).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # single-threaded: fewer threads to fork from, no CPU oversubscription
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import ctypes  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import select  # noqa: E402
import signal  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

import llguidance  # noqa: E402
import llguidance.hf  # noqa: E402
import llguidance.numpy as llg_np  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from extractivelyguidedgeneration.prefix_tree import PrefixTree  # noqa: E402
from extractivelyguidedgeneration.suffix_automaton import SuffixAutomaton, ExtractiveGuidanceAutomatonManager  # noqa: E402
from extractivelyguidedgeneration.tokens import vocab_token_to_bytes  # noqa: E402
from extractivelyguidedgeneration.utils import bytes_to_unicode  # noqa: E402

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

HERE = Path(__file__).resolve().parent
DATASET = "mdocekal/oarelatedwork_anchors"
WORDS = 5
TOTAL_N = 20
CHILD_TIMEOUT_S = 900
CPU = torch.device("cpu")
# the raised parser limits of the paper's patched Guidance (patch_guidance.py)
LLG_LIMITS = dict(initial_lexer_fuel=100_000_000, step_lexer_fuel=10_000_000, max_lexer_states=2_000_000,
                  max_grammar_size=5_000_000)
LIBC = ctypes.CDLL("libc.so.6")


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def n_threads():
    return int(open("/proc/self/status").read().split("Threads:")[1].split()[0])


def reference_answer(text, anchor):
    """The anchor extended by WORDS whitespace-separated words on each side (fewer near the edges)."""
    a0 = text.find(anchor)
    if a0 < 0:
        raise ValueError("anchor not found in the text")
    a1 = a0 + len(anchor)
    starts = [m.start() for m in re.finditer(r"\S+", text[:a0])]
    ends = [m.end() for m in re.finditer(r"\S+", text[a1:])]
    s = starts[-WORDS] if len(starts) >= WORDS else 0
    e = a1 + (ends[WORDS - 1] if len(ends) >= WORDS else len(text) - a1)
    return text[s:e]


def build_fix(text, tree, eos):
    t0 = time.perf_counter()
    sam = SuffixAutomaton(text.encode())
    t1 = time.perf_counter()
    manager = ExtractiveGuidanceAutomatonManager(sam)
    manager.token_conversion(tree, track_direct=False)
    sam.add_ending([eos])
    t2 = time.perf_counter()
    return sam, manager, t1 - t0, t2 - t1


def build_nofix(text, tok, eos):
    t0 = time.perf_counter()
    ids = tok.encode(text, add_special_tokens=False)
    sam = SuffixAutomaton(ids, ending=[eos])
    manager = ExtractiveGuidanceAutomatonManager(sam)
    return sam, manager, time.perf_counter() - t0


def llg_grammar(text):
    return 'start: %regex { "substring_chars": ' + json.dumps(text) + " }"


def llg_matcher(ti, text):
    m = llguidance.LLMatcher(ti, llg_grammar(text), limits=llguidance.LLParserLimits(**LLG_LIMITS))
    if m.is_error():
        raise RuntimeError(f"llguidance: {m.get_error()}")
    return m


def llg_follow(m, bitmask, path):
    for t in path:
        llg_np.fill_next_token_bitmask(m, bitmask, 0)
        if not m.consume_token(t) or m.is_error():
            raise RuntimeError(f"llguidance rejects the forced token {t}: {m.get_error()}")


def egd_follow(manager, path, vocab_size):
    st = {manager.start_state}
    for t in path:
        manager.next_tokens_mask(st, vocab_size, CPU)
        st = manager.step(st, t)
        if not st:
            raise RuntimeError(f"EGD rejects the forced token {t}")
    return st


def _rss():
    d = {}
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(("VmRSS:", "VmHWM:")):
                k, v = line.split(":")
                d[k] = int(v.split()[0]) / 1024  # kB -> MB
    return d


def in_child(fn):
    """Run fn() in a forked child and return its JSON-serialisable result (errors are re-raised here)."""
    gc.collect()
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child
        try:
            os.close(r)
            out = json.dumps({"ok": fn()}).encode()
        except BaseException:
            out = json.dumps({"error": traceback.format_exc()}).encode()
        try:
            while out:
                out = out[os.write(w, out):]
        finally:
            os._exit(0)
    os.close(w)
    data, deadline = b"", time.monotonic() + CHILD_TIMEOUT_S
    while True:
        ready, _, _ = select.select([r], [], [], max(0.0, deadline - time.monotonic()))
        if not ready:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            os.close(r)
            raise TimeoutError(f"child process did not finish in {CHILD_TIMEOUT_S} s")
        chunk = os.read(r, 1 << 16)
        if not chunk:
            break
        data += chunk
    os.close(r)
    os.waitpid(pid, 0)
    if not data:
        raise RuntimeError("child process failed without output")
    res = json.loads(data)
    if "error" in res:
        raise RuntimeError("child process failed:\n" + res["error"])
    return res["ok"]


def rss_in_child(fn, prewarm, info=False):
    """Peak and retained RSS (MB above the start) of fn in a forked child; with info=True fn receives a
    callable returning the current RSS above the start and returns (objects to keep, dict), and the dict
    is returned as a third element."""
    def child():
        prewarm()
        gc.collect()
        LIBC.malloc_trim(0)
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")  # reset the peak RSS (VmHWM) to the current RSS
        base = _rss()["VmRSS"]
        if info:
            keep, extra = fn(lambda: _rss()["VmRSS"] - base)
        else:
            keep, extra = fn(), None
        peak = _rss()["VmHWM"] - base
        gc.collect()
        LIBC.malloc_trim(0)
        retained = _rss()["VmRSS"] - base
        del keep
        return [peak, retained] + ([extra] if info else [])
    return tuple(in_child(child))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", help="Hugging Face model id (only its tokenizer is loaded)")
    ap.add_argument("--subset", required=True, choices=["paragraphs", "no_longer_than_32k"])
    ap.add_argument("--phase", default="all", choices=["memory", "time", "all"])
    ap.add_argument("--limit", type=int, default=None, help="first N texts only (for testing)")
    ap.add_argument("--reps", type=int, default=3, help="timing repetitions per text (phase time)")
    args = ap.parse_args()
    if args.reps < 1:
        ap.error("--reps must be >= 1")
    if args.phase == "all":  # memory phase in its own process: the time phase's totals need a clean parent
        import subprocess
        cmd = [sys.executable, str(Path(__file__).resolve()), args.model, "--subset", args.subset, "--phase", "memory"]
        subprocess.run(cmd + (["--limit", str(args.limit)] if args.limit else []), check=True)
    do_memory, do_time = args.phase == "memory", args.phase in ("time", "all")

    out_dir = HERE / "results" / args.model.replace("/", "_") / args.subset
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    eos = tok.eos_token_id
    vocab_size = len(tok)
    special = set(tok.all_special_ids)
    u2b = {v: k for k, v in bytes_to_unicode().items()}

    ds = load_dataset(DATASET, args.subset, split="train")
    if args.limit:
        ds = ds.select(range(args.limit))
    rows = [{"idx": i, "id": ex.get("id"), "text": ex["text"], "anchor": ex["anchor"]} for i, ex in enumerate(ds)]
    del ds

    def vocab_map():
        return vocab_token_to_bytes(tokenizer=tok, token_id=list(range(vocab_size)), unicode_to_byte_map=u2b)

    def vocab_tree(all_tokens):
        return PrefixTree(list(zip(all_tokens, range(len(all_tokens)))))

    def forced_paths():
        """Forced outputs for all texts: the reference answer tokenized by the model's tokenizer + EOS. Some
        tokenizers normalize the text (e.g. Qwen: NFC turns U+00B5 MICRO SIGN into U+03BC), so their tokens
        do not reproduce the source bytes and no substring constraint can accept them; then (or if a
        special token appears) the reference is tokenized greedily (longest match) over the vocabulary's
        own byte strings, special tokens excluded. Runs in a child so the parent's heap stays clean."""
        id_to_bytes = vocab_map()
        bytes_to_id = {}
        for i, b in enumerate(id_to_bytes):
            if b and i not in special and b not in bytes_to_id:
                bytes_to_id[b] = i
        max_len = max(map(len, bytes_to_id))
        out = []
        for row in rows:
            ref_text = reference_answer(row["text"], row["anchor"])
            ref = ref_text.encode()
            ids = tok.encode(ref_text, add_special_tokens=False)
            exact = b"".join(id_to_bytes[t] for t in ids) == ref and not special.intersection(ids)
            if not exact:
                ids, i = [], 0
                while i < len(ref):
                    for ln in range(min(max_len, len(ref) - i), 0, -1):
                        t = bytes_to_id.get(ref[i:i + ln])
                        if t is not None:
                            ids.append(t)
                            i += ln
                            break
                    else:
                        raise RuntimeError(f"byte {ref[i:i + 1]!r} is not a token")
            out.append([ids + [eos], not exact])
        return out

    paths = in_child(forced_paths)
    for row, (p, fb) in zip(rows, paths):
        row["path"], row["fallback"] = p, fb

    def prewarm():  # identical for every memory measurement (lazy torch / numpy / tokenizer arenas)
        m = torch.ones(vocab_size, dtype=torch.bool)
        m[torch.tensor([0, 1])] = False
        np.zeros((1, (vocab_size + 31) // 32), dtype=np.int32)
        tok.encode("warm up", add_special_tokens=False)

    prewarm()
    gc.collect()
    gc.freeze()  # tokenizer, dataset rows, paths: skipped by later collections, no copy-on-write in children

    env = {"cpu": cpu_name(), "python": platform.python_version(), "torch": torch.__version__,
           "llguidance": metadata.version("llguidance"), "guidance": metadata.version("guidance"),
           "transformers": metadata.version("transformers"), "torch_threads": torch.get_num_threads(),
           "process_threads_before_fork": n_threads(), "host": platform.node(),
           "date": time.strftime("%Y-%m-%d %H:%M:%S"), "llg_limits": LLG_LIMITS}

    if do_memory:
        # one-off structures, measured while the parent holds none of them
        oneoff = {
            "egd_vocab_map_rss_mb": rss_in_child(vocab_map, prewarm)[0],
            "egd_vocab_rss_mb": rss_in_child(lambda: (lambda at: (at, vocab_tree(at)))(vocab_map()), prewarm)[0],
            "llg_vocab_rss_mb": rss_in_child(lambda: llguidance.hf.from_tokenizer(tok), prewarm)[0],
            "fork_baseline_mb": statistics.fmean(rss_in_child(lambda: None, prewarm)[0] for _ in range(5)),
        }
        all_tokens = vocab_map()
        tree = vocab_tree(all_tokens)
        ti = llguidance.hf.from_tokenizer(tok)
        gc.collect()
        gc.freeze()
        with open(out_dir / "memory.jsonl", "w") as fh:
            for row in tqdm(rows, desc=f"memory {args.model} {args.subset}", file=sys.stderr):
                text, path = row["text"], row["path"]
                llg_path = path[:-1] + [ti.eos_token]

                def fix_run():
                    sam_, man_, _, _ = build_fix(text, tree, eos)
                    return sam_, man_, egd_follow(man_, path, vocab_size)

                def llg_run():
                    m = llg_matcher(ti, text)
                    bm = llg_np.allocate_token_bitmask(1, ti.vocab_size)
                    llg_follow(m, bm, llg_path)
                    return m, bm

                m = {"idx": row["idx"]}
                m["fix_rss_peak_mb"], m["fix_rss_retained_mb"] = rss_in_child(fix_run, prewarm)
                m["fix_compile_rss_peak_mb"], m["fix_compile_rss_retained_mb"] = rss_in_child(
                    lambda: build_fix(text, tree, eos)[:2], prewarm)
                m["fix_sam_rss_peak_mb"] = rss_in_child(lambda: SuffixAutomaton(text.encode()), prewarm)[0]
                m["llg_rss_peak_mb"], m["llg_rss_retained_mb"] = rss_in_child(llg_run, prewarm)
                m["nofix_rss_peak_mb"], m["nofix_rss_retained_mb"] = rss_in_child(
                    lambda: build_nofix(text, tok, eos)[:2], prewarm)
                fh.write(json.dumps(m) + "\n")
                fh.flush()
        (out_dir / "memory_summary.json").write_text(json.dumps(
            {"model": args.model, "subset": args.subset, "n": len(rows), **oneoff, "environment": env}, indent=2))
        del all_tokens, tree, ti
        if not do_time:
            print(f"{args.model} {args.subset} memory phase done: {json.dumps(oneoff)}")
            return

    # ---- phase time ----
    # totals first, while the parent holds no vocabulary structure
    by_len = sorted(range(len(rows)), key=lambda j: len(rows[j]["text"].encode()))
    picks = sorted({by_len[round(k * (len(rows) - 1) / max(TOTAL_N - 1, 1))] for k in range(TOTAL_N)})
    totals = []
    for j in tqdm(picks, desc=f"total {args.model} {args.subset}", file=sys.stderr):
        text, path = rows[j]["text"], rows[j]["path"]

        def egd_total(rss_now):
            d = {}
            t0 = time.perf_counter()
            at = vocab_map()
            t1 = time.perf_counter()
            d["egd_total_rss_after_map_mb"] = rss_now()
            t1b = time.perf_counter()
            tree_ = vocab_tree(at)
            t2 = time.perf_counter()
            d["egd_total_rss_after_vocab_mb"] = rss_now()
            t2b = time.perf_counter()
            sam_, man_, _, _ = build_fix(text, tree_, eos)
            t3 = time.perf_counter()
            d["egd_total_rss_after_automaton_mb"] = rss_now()
            t3b = time.perf_counter()
            st = egd_follow(man_, path, vocab_size)
            t4 = time.perf_counter()
            d["egd_total_rss_after_path_mb"] = rss_now()
            d.update(egd_total_vocab_map_s=t1 - t0, egd_total_vocab_tree_s=t2 - t1b,
                     egd_total_vocab_s=(t1 - t0) + (t2 - t1b), egd_total_automaton_s=t3 - t2b,
                     egd_total_path_s=t4 - t3b)
            d["egd_total_s"] = d["egd_total_vocab_s"] + d["egd_total_automaton_s"] + d["egd_total_path_s"]
            return (at, tree_, sam_, man_, st), d

        def llg_total(rss_now):
            d = {}
            t0 = time.perf_counter()
            ti_ = llguidance.hf.from_tokenizer(tok)
            t1 = time.perf_counter()
            d["llg_total_rss_after_vocab_mb"] = rss_now()
            t1b = time.perf_counter()
            m = llg_matcher(ti_, text)
            t2 = time.perf_counter()
            d["llg_total_rss_after_matcher_mb"] = rss_now()
            t2b = time.perf_counter()
            bm = llg_np.allocate_token_bitmask(1, ti_.vocab_size)
            llg_follow(m, bm, path[:-1] + [ti_.eos_token])
            t3 = time.perf_counter()
            d["llg_total_rss_after_path_mb"] = rss_now()
            d.update(llg_total_vocab_s=t1 - t0, llg_total_matcher_s=t2 - t1b, llg_total_path_s=t3 - t2b)
            d["llg_total_s"] = d["llg_total_vocab_s"] + d["llg_total_matcher_s"] + d["llg_total_path_s"]
            return (ti_, m, bm), d

        row = {"idx": rows[j]["idx"], "id": rows[j]["id"], "chars": len(text), "bytes": len(text.encode()),
               "steps": len(path)}
        per_rep = []
        for k in range(args.reps):  # alternate which method goes first
            d_rep = {}
            for name, fn in ((("egd", egd_total), ("llg", llg_total)) if k % 2 == 0 else
                             (("llg", llg_total), ("egd", egd_total))):
                d_rep[f"{name}_total_rss_peak_mb"], _, d = rss_in_child(fn, prewarm, info=True)
                d_rep.update(d)
            per_rep.append(d_rep)
        row.update({k: statistics.median(d[k] for d in per_rep) for k in per_rep[0]})  # scalar = median over reps
        row["reps"] = {k: [d[k] for d in per_rep] for k in per_rep[0]}  # every repetition
        totals.append(row)
    with open(out_dir / "total.jsonl", "w") as fh:
        for row in totals:
            fh.write(json.dumps(row) + "\n")

    oneoff_reps = {"egd_vocab_map_s": [], "egd_vocab_tree_s": [], "egd_vocab_s": [], "llg_vocab_s": []}
    for k in range(args.reps):  # the last repetition's structures are kept; EGD / llguidance alternate first
        all_tokens = tree = ti = None
        gc.collect()

        def egd_oneoff():
            global_ = {}
            gc.collect()
            t0 = time.perf_counter()
            global_["all_tokens"] = vocab_map()
            t1 = time.perf_counter()
            global_["tree"] = vocab_tree(global_["all_tokens"])  # all_tokens stays alive, as in oarelatedwork_anchors.py
            t2 = time.perf_counter()
            oneoff_reps["egd_vocab_map_s"].append(t1 - t0)
            oneoff_reps["egd_vocab_tree_s"].append(t2 - t1)
            oneoff_reps["egd_vocab_s"].append(t2 - t0)
            return global_

        def llg_oneoff():
            gc.collect()
            t0 = time.perf_counter()
            ti_ = llguidance.hf.from_tokenizer(tok)
            oneoff_reps["llg_vocab_s"].append(time.perf_counter() - t0)
            return ti_

        if k % 2 == 0:
            g = egd_oneoff()
            ti = llg_oneoff()
        else:
            ti = llg_oneoff()
            g = egd_oneoff()
        all_tokens, tree = g["all_tokens"], g["tree"]
        del g
    egd_vocab_map_s, egd_vocab_tree_s, egd_vocab_s, llg_vocab_s = (statistics.median(oneoff_reps[k]) for k in
        ("egd_vocab_map_s", "egd_vocab_tree_s", "egd_vocab_s", "llg_vocab_s"))
    bitmask = llg_np.allocate_token_bitmask(1, ti.vocab_size)

    # warm-up (not recorded): first torch / llguidance / tokenizer calls carry one-off initialisation costs
    w_text, w_anchor = "A short warm-up text for the constraint, a little longer than one word.", "warm-up"
    w_path = tok.encode(reference_answer(w_text, w_anchor), add_special_tokens=False) + [eos]
    for _ in range(3):
        _, w_manager, _, _ = build_fix(w_text, tree, eos)
        egd_follow(w_manager, w_path, vocab_size)
        llg_follow(llg_matcher(ti, w_text), bitmask, w_path[:-1] + [ti.eos_token])
        build_nofix(w_text, tok, eos)

    memory = {}
    if (out_dir / "memory.jsonl").exists():
        for line in open(out_dir / "memory.jsonl"):
            m = json.loads(line)
            memory[m["idx"]] = m
    # Freeze everything long-lived (vocabulary structures, rows, totals, memory) so that no collection during a
    # timing has to traverse it; and keep NO growing state in the loop below (rows are streamed to disk and
    # read back afterwards). Otherwise every collection scans all earlier results and timings drift with idx.
    gc.collect()
    gc.freeze()
    with open(out_dir / "examples.jsonl", "w") as fh:
        for row in tqdm(rows, desc=f"time {args.model} {args.subset}", file=sys.stderr):
            text, path = row["text"], row["path"]
            r = {"idx": row["idx"], "id": row["id"], "chars": len(text), "bytes": len(text.encode()),
                 "steps": len(path), "path_byte_fallback": row["fallback"]}

            def time_fix():
                d = {}
                sam, manager, d["fix_sam_s"], d["fix_conv_s"] = build_fix(text, tree, eos)
                d["fix_compile_s"] = d["fix_sam_s"] + d["fix_conv_s"]
                d["fix_states"] = len(sam.nodes)
                d["fix_token_edges"] = sum(len(n["next"]) for n in sam.nodes)
                state = {manager.start_state}
                times = []
                for t in path:
                    s0 = time.perf_counter()
                    mask = manager.next_tokens_mask(state, vocab_size, CPU)
                    state = manager.step(state, t)
                    times.append(time.perf_counter() - s0)
                    if (mask is not None and mask[0, t]) or not state:
                        raise RuntimeError(f"{r['id']}: EGD rejects the forced token {t}")
                d["fix_first_mask_s"], d["fix_step_mean_s"], d["fix_step_times_s"] = times[0], statistics.fmean(times), times
                d["fix_compile_first_s"] = d["fix_compile_s"] + times[0]
                s0 = time.perf_counter()  # teardown: drop the constraint and collect its (cyclic) garbage
                del sam, manager, state, mask
                gc.collect()
                d["fix_free_s"] = time.perf_counter() - s0
                return d

            def time_fix_gcoff():  # the same construction with Python's cyclic GC disabled (diagnostic variant)
                gc.disable()
                try:
                    sam, manager, sam_s, conv_s = build_fix(text, tree, eos)
                finally:
                    gc.enable()
                del sam, manager
                return {"fix_sam_gcoff_s": sam_s, "fix_conv_gcoff_s": conv_s, "fix_compile_gcoff_s": sam_s + conv_s}

            def time_nofix():  # compilation only (its forced output would need the source tokenization)
                sam, manager, nofix_s = build_nofix(text, tok, eos)
                d = {"nofix_compile_s": nofix_s, "nofix_states": len(sam.nodes)}
                s0 = time.perf_counter()
                del sam, manager
                gc.collect()
                d["nofix_free_s"] = time.perf_counter() - s0
                return d

            def time_nofix_gcoff():
                gc.disable()
                try:
                    sam, manager, nofix_s = build_nofix(text, tok, eos)
                finally:
                    gc.enable()
                del sam, manager
                return {"nofix_compile_gcoff_s": nofix_s}

            def time_llg():
                d = {}
                s0 = time.perf_counter()
                matcher = llg_matcher(ti, text)
                d["llg_compile_s"] = time.perf_counter() - s0
                times = []
                for t in path[:-1] + [ti.eos_token]:
                    s0 = time.perf_counter()
                    llg_np.fill_next_token_bitmask(matcher, bitmask, 0)
                    ok = matcher.consume_token(t)
                    times.append(time.perf_counter() - s0)
                    if not ok or matcher.is_error():
                        raise RuntimeError(f"{r['id']}: llguidance rejects the forced token {t}: {matcher.get_error()}")
                d["llg_first_mask_s"], d["llg_step_mean_s"], d["llg_step_times_s"] = times[0], statistics.fmean(times), times
                d["llg_compile_first_s"] = d["llg_compile_s"] + times[0]
                s0 = time.perf_counter()  # teardown, as for EGD (Rust frees on drop; gc.collect for symmetry)
                del matcher
                gc.collect()
                d["llg_free_s"] = time.perf_counter() - s0
                return d

            methods = [time_fix, time_nofix, time_llg, time_fix_gcoff, time_nofix_gcoff]
            per_rep = []
            for k in range(args.reps):  # method order: seeded shuffle per text and repetition (reproducible)
                order = list(methods)
                random.Random(row["idx"] * 1000 + k).shuffle(order)
                d_rep = {"order": [fn.__name__ for fn in order]}
                for fn in order:
                    gc.collect()  # else the previous method's garbage (EGD+fix: ~100 MB of objects) is collected inside the next timing
                    d_rep.update(fn())
                per_rep.append(d_rep)
            for key in per_rep[0]:
                vals = [d[key] for d in per_rep]
                if key == "order":
                    r["method_order_reps"] = vals
                elif key.endswith("_step_times_s"):
                    r[key] = vals  # every step of every repetition
                elif key in ("fix_states", "fix_token_edges", "nofix_states"):
                    r[key] = vals[0]  # deterministic
                else:
                    r[key] = statistics.median(vals)  # scalar = median over repetitions ...
                    r[key + "_reps"] = vals  # ... and every repetition

            r.update({k: v for k, v in memory.get(row["idx"], {}).items() if k != "idx"})
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            del r, per_rep
    gc.unfreeze()
    out = [json.loads(line) for line in open(out_dir / "examples.jsonl")]

    def summ(vals):
        v = [x for x in vals if x is not None]
        return {"mean": statistics.fmean(v), "median": statistics.median(v), "max": max(v)} if v else None

    mem_summary = {}
    if (out_dir / "memory_summary.json").exists():
        mem_summary = json.loads((out_dir / "memory_summary.json").read_text())
    summary = {
        "model": args.model, "subset": args.subset, "n": len(out), "vocab_size": vocab_size,
        "llg_vocab_size": ti.vocab_size, "reference_words_per_side": WORDS,
        "egd_vocab_map_s": egd_vocab_map_s, "egd_vocab_tree_s": egd_vocab_tree_s, "egd_vocab_s": egd_vocab_s,
        "llg_vocab_s": llg_vocab_s,
        **{k: mem_summary.get(k) for k in ("egd_vocab_map_rss_mb", "egd_vocab_rss_mb", "llg_vocab_rss_mb",
                                            "fork_baseline_mb")},
        "memory_n": len(memory),
        "reps": args.reps, "oneoff_reps": oneoff_reps,
        "per_example": {k: summ(r.get(k) for r in out) for k in dict.fromkeys(k for r in out for k in r)
                        if k not in ("id", "idx") and not any(isinstance(r.get(k), (list, dict)) for r in out)},
        "total_n": len(totals),
        "total": {k: summ(r[k] for r in totals) for k in totals[0] if k not in ("id", "idx", "reps")} if totals else {},
        "environment": env, "memory_environment": mem_summary.get("environment"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    pe = summary["per_example"]
    print(f"{args.model} {args.subset} n={len(out)} |V|={vocab_size}  one-off: EGD vocab {egd_vocab_s:.2f}s "
          f"{summary['egd_vocab_rss_mb']} MB, llg vocab {llg_vocab_s:.2f}s {summary['llg_vocab_rss_mb']} MB, "
          f"fork baseline {summary['fork_baseline_mb']} MB, fallback paths {sum(r['path_byte_fallback'] for r in out)}")
    for k in ("fix_compile_s", "nofix_compile_s", "llg_compile_s", "fix_first_mask_s", "llg_first_mask_s",
              "fix_step_mean_s", "llg_step_mean_s", "fix_rss_peak_mb", "fix_compile_rss_peak_mb", "llg_rss_peak_mb",
              "nofix_rss_peak_mb", "fix_rss_retained_mb", "llg_rss_retained_mb"):
        if pe.get(k):
            print(f"  {k:24s} mean {pe[k]['mean']:.5f}  median {pe[k]['median']:.5f}  max {pe[k]['max']:.5f}")


if __name__ == "__main__":
    main()
