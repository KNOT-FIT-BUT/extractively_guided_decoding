#!/usr/bin/env python3
"""How often does our method WITHOUT the misalignment fix actually constrain the output on OARelatedWork?

Configuration 8 (greedy, no fix): without the fix, the <ext> start tag is recognized only
when the model emits it as the tag's own token sequence, so the constraint may never
switch on (see ../../factsgroundingpublic/analyze/README.md). This runs the experiment's
own generation script (oa_related_work.py, unchanged) with exactly the arguments run.py
builds for configuration 8 (token budgets, 4-bit loading for Olmo / Llama-3.3-70B as in
the run scripts), on the script's own random sample (--limit N: the first N indices of
random.Random(42).shuffle), with a recording hook on ExtractivelyGuidedLogitsProcessor
that exists only in this process. Per example it records whether

  activated    the processor applied a mask at least once, and
  intervened   the model's own top token was masked out at least once, so greedy decoding
               chose a different token than it would have without the constraint.

With greedy decoding, an example that was never intervened produces exactly the output
the model writes with the same prompt and no constraint. The model's own tokens are used.

--shard k --num_shards K splits the N sampled examples into K parts (the k-th, (k+K)-th,
... example of the sample) so that slow models can run on several GPUs in parallel; the
union of all shards is the same N examples.

    python constraint_probe.py MODEL OUT_PREFIX [--limit 100] [--shard 0 --num_shards 1]

writes OUT_PREFIX.jsonl (the script's normal records) and OUT_PREFIX.stats.jsonl (one
line per generated example with its record_number). A crashed run (e.g. "CUDA error: the
launch timed out" on a very long prompt) can simply be restarted: the script resumes from
OUT_PREFIX.jsonl and the stats are appended; probe_summary.py uses the last stats line
per record and only records that are in OUT_PREFIX.jsonl.

--sdpa_chunked adds --disable_flash_attention --prefill_chunk_size 8192, the fallback the
generation runs use for prompts that fail with flash attention. Stats lines written with it
carry "sdpa_chunked": true.
"""
import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import torch

from extractivelyguidedgeneration import logits_processor as lp_module
from extractivelyguidedgeneration.experiments.oarelatedwork import oa_related_work as oa

TASK_DIR = Path(__file__).resolve().parent.parent
CONFIG_INDEX = 8          # run.py CONFIGURATIONS[8]: ext_dec, greedy, no fix
FOUR_BIT = {"allenai/Olmo-3.1-32B-Instruct", "meta-llama/Llama-3.3-70B-Instruct"}  # as in the run scripts
TWO_GPUS = {"meta-llama/Llama-3.3-70B-Instruct"}  # device_map="auto" over the visible GPUs, as in the run script

STATS = []
SDPA_CHUNKED = False
_orig_init = lp_module.ExtractivelyGuidedLogitsProcessor.__init__
_orig_call = lp_module.ExtractivelyGuidedLogitsProcessor.__call__


def _init(self, *a, **kw):
    _orig_init(self, *a, **kw)
    # the processor is created inside the generation loop of main(); take its example index
    self.probe = {"record_number": sys._getframe(1).f_locals.get("example_idx"),
                  "steps": 0, "activated_steps": 0, "intervened_steps": 0}
    if SDPA_CHUNKED:
        self.probe["sdpa_chunked"] = True
    STATS.append(self.probe)


def _call(self, input_ids, scores):
    top_before = int(torch.argmax(scores[0]).item())
    out = _orig_call(self, input_ids, scores.clone())
    p = self.probe
    p["steps"] += 1
    if not torch.equal(torch.isinf(out), torch.isinf(scores)):
        p["activated_steps"] += 1
        if int(torch.argmax(out[0]).item()) != top_before:
            p["intervened_steps"] += 1
    return out


oa.ExtractivelyGuidedLogitsProcessor.__init__ = _init
oa.ExtractivelyGuidedLogitsProcessor.__call__ = _call


def install_sharding(limit, shard, num_shards):
    """Reorder the script's shuffled indices so that this shard's part of the sample comes first."""
    base = random.Random

    class ShardedRandom(base):
        def shuffle(self, x, *a, **kw):
            identity = isinstance(x, list) and x == list(range(len(x)))
            super().shuffle(x, *a, **kw)
            if identity and len(x) >= limit:
                sample = x[:limit]
                mine = sample[shard::num_shards]
                taken = set(mine)
                rest = [i for i in x if i not in taken]
                x[:] = mine + rest

    random.Random = ShardedRandom
    return len(range(shard, limit, num_shards))


def build_argv(model, out_file, limit, sdpa_chunked=False):
    spec = importlib.util.spec_from_file_location("oarw_run", TASK_DIR / "run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    config = run.CONFIGURATIONS[CONFIG_INDEX]
    assert config["ext_dec"] and config["disable_sampling"] and not config["fix_misalignment"] \
        and not config["case_insensitive"] and not config["case_fold"] and config["speculate_limit"] == 0, config
    target, cited = run.token_budgets(model, 4096, None, None)
    cmd = run.build_command(model, Path(out_file), Path(out_file + ".log_file"), config, limit, 1, "never",
                            model in TWO_GPUS, False, 4096, "bfloat16", target, cited)
    assert cmd[:2] == ["extractivelyguidedgeneration", "oarelatedwork"], cmd
    argv = ["oa_related_work.py"] + cmd[2:]
    if model in FOUR_BIT:
        argv.append("--load_in_4bit")
    if sdpa_chunked:
        argv += ["--disable_flash_attention", "--prefill_chunk_size", "8192"]
    return argv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("out_prefix")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--sdpa_chunked", action="store_true")
    args = ap.parse_args()
    global SDPA_CHUNKED
    SDPA_CHUNKED = args.sdpa_chunked
    n_mine = install_sharding(args.limit, args.shard, args.num_shards)
    sys.argv = build_argv(args.model, args.out_prefix + ".jsonl", n_mine, args.sdpa_chunked)
    print("running:", " ".join(sys.argv), file=sys.stderr, flush=True)
    try:
        oa.main()
    finally:
        with open(args.out_prefix + ".stats.jsonl", "a") as fh:
            for p in STATS:
                fh.write(json.dumps(p) + "\n")


if __name__ == "__main__":
    main()
