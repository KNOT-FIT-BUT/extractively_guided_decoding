#!/usr/bin/env python3
"""How often does our method WITHOUT the misalignment fix actually constrain the output on FactsGrounding?

Configuration 8 (--ext_dec --disable_sampling, no --fix_misalignment). Without the fix,
the <ext> start tag is recognized only when the model emits it as the tag's own token
sequence, so the constraint may never switch on. Runs the experiment's own generation
script (facts_grounding_public.py, unchanged) on its built-in random sample (--limit N = dataset.shuffle(seed=42).select(range(N))), with
a recording hook on ExtractivelyGuidedLogitsProcessor that exists only in this process.
Per example and decoding step it records whether

  activated    the processor applied a mask (the constraint was switched on), and
  intervened   the model's own top token was masked out, so greedy decoding chose a
               different token than it would have without the constraint.

With greedy decoding, an example that was never *intervened* produces exactly the output
the model writes with the same prompt and no constraint. The model's own tokens are used,
so no re-tokenization is involved.

    python constraint_probe.py MODEL OUT_PREFIX [--limit 100] [--device_map_auto] [--load_in_4bit]

writes OUT_PREFIX.jsonl (the script's normal output records) and OUT_PREFIX.stats.jsonl
(one line per example, in the same order).
"""
import argparse
import json
import sys

import torch

from extractivelyguidedgeneration import logits_processor as lp_module
from extractivelyguidedgeneration.experiments.factsgroundingpublic import facts_grounding_public as fg

PROCESSORS = []  # one processor per generated example, in generation order
_orig_init = lp_module.ExtractivelyGuidedLogitsProcessor.__init__
_orig_call = lp_module.ExtractivelyGuidedLogitsProcessor.__call__


def _init(self, *a, **kw):
    _orig_init(self, *a, **kw)
    self.probe = {"steps": 0, "activated_steps": 0, "intervened_steps": 0}
    PROCESSORS.append(self)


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


fg.ExtractivelyGuidedLogitsProcessor.__init__ = _init
fg.ExtractivelyGuidedLogitsProcessor.__call__ = _call


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("out_prefix")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--device_map_auto", action="store_true")
    ap.add_argument("--load_in_4bit", action="store_true", help="as in the run scripts for Olmo and Llama-3.3-70B")
    args = ap.parse_args()
    argv = ["facts_grounding_public.py", args.model, args.out_prefix + ".jsonl", "--ext_dec", "--disable_sampling",
            "--limit", str(args.limit), "--max_new_tokens", "4096", "--dtype", "bfloat16"]
    if args.device_map_auto:
        argv.append("--device_map_auto")
    if args.load_in_4bit:
        argv.append("--load_in_4bit")
    sys.argv = argv
    try:
        fg.main()
    finally:
        with open(args.out_prefix + ".stats.jsonl", "w") as fh:
            for p in PROCESSORS:
                fh.write(json.dumps(p.probe) + "\n")


if __name__ == "__main__":
    main()
